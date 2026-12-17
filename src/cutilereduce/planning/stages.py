"""Executable stage contracts, identity and compatibility-aware sequential composition.

Value dependencies permit independent tuning when artifact contracts stay fixed.
Backends expose actual callable/fused units; tensor-region boundaries are not used
as a proxy for launch boundaries. Shared storage/placement choices must be encoded
in artifact representations or explicit coupling bindings.
"""

from dataclasses import dataclass
from functools import cached_property
import hashlib
import math

from .analysis import ScheduleCandidate
from .parametric import parameter_values
from .tuning import program_fingerprint, target_fingerprint


@dataclass(frozen=True)
class ExecutionRepresentation:
    carrier: tuple
    checkpoint_partitions: int | None = None
    checkpoint_boundaries: tuple[int, ...] | None = None

    @property
    def requires_checkpoints(self) -> bool:
        return self.checkpoint_partitions is not None


@dataclass(frozen=True)
class Artifact:
    name: str
    representation: tuple | ExecutionRepresentation

    @property
    def requires_checkpoints(self) -> bool:
        return (
            isinstance(self.representation, ExecutionRepresentation)
            and self.representation.requires_checkpoints
        )


@dataclass(frozen=True)
class Stage:
    slot: str
    direction: str
    identity: tuple
    requires: tuple[Artifact, ...]
    produces: tuple[Artifact, ...]
    parameters: tuple[tuple[str, int], ...]
    representative: ScheduleCandidate
    cost_names: tuple[str, ...] = ()
    couplings: tuple[tuple[str, object], ...] = ()

    @cached_property
    def key(self):
        return hashlib.sha256(
            repr((self.identity, self.requires, self.produces, self.couplings)).encode()
        ).hexdigest()


@dataclass(frozen=True)
class StagedPlan:
    stages: tuple[Stage, ...]
    external: tuple[Artifact, ...]
    execution_order: str = "sequential"

    def check(self):
        if self.execution_order != "sequential":
            raise NotImplementedError("overlapping stages require a joint tuning unit")
        available = {a.name: a for a in self.external}
        if len(available) != len(self.external):
            raise ValueError("external artifact names must be unique")
        seen, bindings = set(), {}
        backward = False
        for stage in self.stages:
            if stage.direction not in ("forward", "backward"):
                raise ValueError("invalid stage direction")
            if stage.slot in seen:
                raise ValueError("stage slots must be unique within a staged plan")
            seen.add(stage.slot)
            if stage.direction == "backward":
                backward = True
            elif backward:
                raise ValueError("forward stages cannot follow backward stages")
            for artifact in stage.requires:
                if available.get(artifact.name) != artifact:
                    raise ValueError(f"incompatible/missing artifact {artifact.name!r}")
                if stage.direction == "forward" and artifact.name == "cotangents":
                    raise ValueError("forward execution cannot consume cotangents")
            for name, value in stage.couplings:
                if name in bindings and bindings[name] != value:
                    raise ValueError(f"incompatible coupling {name!r}")
                bindings[name] = value
            for artifact in stage.produces:
                if artifact.name in available:
                    raise ValueError(
                        "artifact writes need distinct versioned names; aliasing stages must be fused"
                    )
                available[artifact.name] = artifact
        return self


def namespace(prepared):
    # BackendProgram caches this once; neither kernel identity nor compatibility
    # depends on unrelated stage parameters.
    return (
        program_fingerprint(prepared.program),
        target_fingerprint(prepared.analytical_target),
        prepared.sizes,
    )


def standard_plan(prepared, candidate, *, namespace_key, embed_tiled, layout):
    """Describe the callable units shared by the current CPU/cuTile runtimes."""
    from .analysis import forward_chunked_frontier_inner_axes, tilable_inner_axes

    sizes, program = dict(prepared.sizes), prepared.program
    fwd_inner, bwd_inner = (
        tilable_inner_axes(program)
        if prepared.analytical_target.tile_inner_axes
        else ((), ())
    )
    fwd_cf_inner = (
        forward_chunked_frontier_inner_axes(program)
        if (
            prepared.analytical_target.tile_inner_axes
            and prepared.analytical_target.supports_chunked_frontier
        )
        else ()
    )
    p = parameter_values_from_sizes(
        program,
        sizes,
        candidate,
        fwd_inner=fwd_inner,
        bwd_inner=bwd_inner,
        fwd_cf_inner=fwd_cf_inner,
    )
    axes = (*program.spec.batch_axes, *program.spec.fold_axes)

    def signature(region, results=True):
        items = region.results if results else region.arguments
        return tuple(
            (
                n,
                region.nodes[i].axes,
                region.nodes[i].dtype,
                tuple(sizes[a] for a in region.nodes[i].axes),
            )
            for n, i in items
        )

    inputs = Artifact(
        "inputs",
        tuple(
            (n, s.axes, s.dtype, tuple(sizes[a] for a in s.axes))
            for n, s in program.spec.inputs.items()
        ),
    )
    outputs = Artifact("outputs", signature(program.project_output))
    cotangents = Artifact("cotangents", outputs.representation)
    is_fwd_chunked = p.get("forward_frontier", 1) == 2
    forward_params = tuple((f"tile.{a}", p[f"tile.{a}"]) for a in axes) + tuple(
        (f"tile.{a}", p[f"tile.{a}"])
        for a in (fwd_cf_inner if is_fwd_chunked else fwd_inner)
        if is_fwd_chunked or p[f"tile.{a}"] < sizes[a]
    )
    if is_fwd_chunked:
        forward_params += (("forward_frontier", 2),) + tuple(
            (f"forward_chunk.{a}", p[f"forward_chunk.{a}"])
            for a in axes
            if p[f"forward_chunk.{a}"] < sizes[a]
        )
    elif candidate.family.startswith("partial"):
        forward_params += (("partition_count", p["partition_count"]),)
    fwd_mode_id = "chunked_frontier" if is_fwd_chunked else candidate.family
    forward = Stage(
        "forward",
        "forward",
        (namespace_key, "forward", fwd_mode_id, forward_params),
        (inputs,),
        (outputs,),
        forward_params,
        candidate,
    )
    if not candidate.backward:
        return StagedPlan((forward,), (inputs,)).check()
    accumulator = Artifact("accumulator", (layout, signature(program.embed_output_vjp)))
    gradients = Artifact(
        "gradients",
        tuple(
            (n, s.axes, s.dtype)
            for n, s in program.spec.inputs.items()
            if s.differentiable
        ),
    )
    # Embed does not consume checkpoints; declare the carrier-only contract so
    # checkpoint layout cannot unnecessarily multiply embed implementations.
    carrier_repr = (layout, signature(program.map_fold))
    carrier = Artifact("carrier", carrier_repr)
    if program.requires_prefix:
        from .ssa import AxisPartition

        fold_axis = program.spec.fold_axes[0]
        fold_extent = sizes[fold_axis]
        part_count = p["partition_count"]
        if prepared.analytical_target.power_of_two_tiles:
            fwd_bounds = AxisPartition(
                fold_axis, fold_extent, p[f"tile.{fold_axis}"], part_count
            ).checkpoint_boundaries
            bwd_bounds = AxisPartition(
                fold_axis, fold_extent, p[f"backward_tile.{fold_axis}"], part_count
            ).checkpoint_boundaries
        else:
            grain = (fold_extent + part_count - 1) // part_count
            fwd_bounds = tuple(
                min(fold_extent, i * grain) for i in range(part_count)
            )
            bwd_bounds = fwd_bounds
        fwd_execution = Artifact(
            "execution",
            ExecutionRepresentation(carrier_repr, part_count, fwd_bounds),
        )
        bwd_execution = Artifact(
            "execution",
            ExecutionRepresentation(carrier_repr, part_count, bwd_bounds),
        )
    else:
        fwd_execution = Artifact("execution", ExecutionRepresentation(carrier_repr, None))
        bwd_execution = fwd_execution
    forward = Stage(
        forward.slot,
        forward.direction,
        forward.identity,
        forward.requires,
        (outputs, carrier, fwd_execution),
        forward.parameters,
        candidate,
    )
    embed_params = (
        tuple(
            (f"embed_tile.{a}", p[f"embed_tile.{a}"]) for a in program.spec.batch_axes
        )
        if embed_tiled
        else ()
    )
    embed = Stage(
        "embed",
        "backward",
        (namespace_key, "embed", embed_params),
        (carrier, cotangents),
        (accumulator,),
        embed_params,
        candidate,
        ("embed_output_vjp",),
    )
    is_chunked_frontier = p.get("backward_frontier", 1) == 2
    final_params = tuple((f"backward_tile.{a}", p[f"backward_tile.{a}"]) for a in axes) + tuple(
        (f"backward_tile.{a}", p[f"backward_tile.{a}"])
        for a in bwd_inner
        if is_chunked_frontier or p[f"backward_tile.{a}"] < sizes[a]
    )
    if is_chunked_frontier:
        from cutilereduce.ir.facts import build_chunked_frontier_plan

        final_params += (("backward_frontier", 2),) + tuple(
            (f"chunk.{a}", p[f"chunk.{a}"])
            for a in axes
            if p[f"chunk.{a}"] < sizes[a]
        )
        raw_bwd = program.map_finalize_map_vjp
        bwd_globals = frozenset(
            name for name, _ in raw_bwd.arguments if not name.startswith("prefix.")
        )
        cf_plan = build_chunked_frontier_plan(
            raw_bwd, axes, bwd_inner, global_arguments=bwd_globals
        )
        cost_names = ("map_finalize_frontier", *(g.name for g in cf_plan.stage2_groups))
        finalize_identity = (namespace_key, "finalize", "chunked_frontier", final_params)
    else:
        final_params += (
            (
                "loop_programs",
                p["partition_count"] if program.requires_prefix else p["loop_programs"],
            ),
        )
        cost_names = ("map_finalize_map_vjp",)
        finalize_identity = (namespace_key, "finalize", candidate.loop_axis, final_params)
    finalize = Stage(
        "finalize",
        "backward",
        finalize_identity,
        (inputs, bwd_execution, accumulator, cotangents),
        (gradients,),
        final_params,
        candidate,
        cost_names,
    )
    return StagedPlan((forward, embed, finalize), (inputs, cotangents)).check()


def parameter_values_from_sizes(
    program, sizes, candidate, *, fwd_inner=(), bwd_inner=(), fwd_cf_inner=()
):
    # Reuse canonical fallback semantics without constructing another planner.
    from types import SimpleNamespace

    return parameter_values(
        SimpleNamespace(
            program=program,
            sizes=sizes,
            forward_tilable_inner_axes=fwd_inner,
            forward_chunked_frontier_inner_axes=fwd_cf_inner,
            backward_tilable_inner_axes=bwd_inner,
        ),
        candidate,
    )


def stage_candidates(problem, parameter_domains=None):
    """Union independent parameter sweeps, rather than their Cartesian product."""
    domains = dict(problem.target.extra_parameter_domains) | dict(
        parameter_domains or {}
    )
    axes = (*problem.program.spec.batch_axes, *problem.program.spec.fold_axes)
    fwd_inner = problem.forward_tilable_inner_axes
    fwd_cf_only_inner = tuple(
        a for a in problem.forward_chunked_frontier_inner_axes if a not in fwd_inner
    )
    bwd_inner = problem.backward_tilable_inner_axes
    fwd_axes = (*axes, *fwd_inner)
    full = {f"tile.{a}": (problem.sizes[a],) for a in fwd_axes}
    backward_domains = {
        k: v
        for k, v in domains.items()
        if not k.startswith(("embed_tile.", "forward_chunk."))
        and k != "forward_frontier"
        and k not in {f"tile.{a}" for a in fwd_cf_only_inner}
    }
    if problem.supports_forward_chunked_frontier:
        backward_domains["forward_frontier"] = (1,)
    forward_domains = {
        k: v
        for k, v in domains.items()
        if not k.startswith(("backward_tile.", "embed_tile.", "chunk."))
        and k not in {"loop_programs", "backward_frontier"}
    }
    # Obtain the backend's standard tile domains from its forward generator.
    # This visits forward geometry once and does not repeat backward domains.
    tile_domains = {a: set() for a in fwd_axes}
    for c in problem.candidates(backward=False, parameter_domains=forward_domains):
        c_params = dict(c.parameters)
        for a in fwd_axes:
            if f"tile.{a}" in c_params:
                tile_domains[a].add(c_params[f"tile.{a}"])
        if (
            not problem.program.requires_prefix
            or c.family == "partial_scan_checkpoints"
        ):
            baseline = dict(c.parameters)
            for name, choices in domains.items():
                if (
                    name.startswith(("backward_tile.", "embed_tile."))
                    or name == "loop_programs"
                ):
                    baseline[name] = choices[0]
            loop = problem.program.spec.fold_axes[0]
            if not problem.program.requires_prefix:
                loop = next(
                    (
                        a
                        for a in reversed(axes)
                        if problem.sizes[a] >= baseline.get("loop_programs", 1)
                    ),
                    loop,
                )
            yield ScheduleCandidate(
                c.family, tuple(sorted(baseline.items())), True, loop
            )
    for a in fwd_axes:
        if problem.program.requires_prefix and a == problem.program.spec.fold_axes[0]:
            # Keep all legal forward fold tiles in backward_domains for prefix
            # schedules so each checkpoint boundary family gets matching backward
            # tile candidates (including decoupled backward_tile.r != tile.r).
            backward_domains[f"tile.{a}"] = (
                tuple(sorted(tile_domains[a])) if tile_domains[a] else full[f"tile.{a}"]
            )
        else:
            backward_domains[f"tile.{a}"] = (
                (max(tile_domains[a]),) if tile_domains[a] else full[f"tile.{a}"]
            )
        if a in axes or a in bwd_inner:
            backward_domains.setdefault(
                f"backward_tile.{a}",
                tuple(sorted(tile_domains[a])) if tile_domains[a] else full[f"tile.{a}"],
            )
    for a in bwd_inner:
        if a not in fwd_axes:
            backward_domains.setdefault(
                f"backward_tile.{a}", problem._default_inner_tile_domain(a)
            )
    for a in problem.program.spec.batch_axes:
        backward_domains[f"embed_tile.{a}"] = (
            (domains[f"embed_tile.{a}"][0],)
            if f"embed_tile.{a}" in domains
            else backward_domains[f"tile.{a}"]
        )
    if not problem.program.requires_prefix and "partition_count" not in backward_domains:
        backward_domains["partition_count"] = (1,)
    yield from problem.candidates(backward=True, parameter_domains=backward_domains)
    if not problem.target.embed_full_extent:
        embed_domains = {
            f"tile.{a}": (max(tile_domains[a]),)
            if tile_domains[a]
            else full[f"tile.{a}"]
            for a in fwd_axes
        }
        for a in (*axes, *bwd_inner):
            embed_domains[f"backward_tile.{a}"] = (
                (max(tile_domains[a]),)
                if a in tile_domains and tile_domains[a]
                else (problem._default_inner_tile_domain(a)[0],)
                if a in bwd_inner
                else full[f"tile.{a}"]
            )
        for name, choices in domains.items():
            if name.startswith("embed_tile."):
                embed_domains[name] = choices
            elif name.startswith("backward_tile.") or name in (
                "loop_programs",
                "partition_count",
            ):
                embed_domains[name] = (choices[0],)
        if problem.supports_chunked_frontier:
            embed_domains["backward_frontier"] = (1,)
        if problem.supports_forward_chunked_frontier:
            embed_domains["forward_frontier"] = (1,)
        for a in problem.program.spec.batch_axes:
            embed_domains.setdefault(f"embed_tile.{a}", tuple(sorted(tile_domains[a])))
        yield from problem.candidates(backward=True, parameter_domains=embed_domains)


def _numeric_seconds(value) -> float:
    from cutilereduce.core import symbolic as sym

    if isinstance(value, sym.Expr):
        raise ValueError(
            "stage ranking requires bound numeric hardware rates; "
            "pass throughput rates to the hardware target or supply an explicit candidate="
        )
    return float(value)


def estimated_time(cost, stage):
    if not stage.cost_names:
        return _numeric_seconds(cost.forward_seconds)
    template = getattr(getattr(cost, "batch", None), "template", cost)
    indices = [i for i, s in enumerate(template.stages) if s.name in stage.cost_names]
    if len(indices) != len(stage.cost_names):
        raise ValueError("stage cost selector does not match analytical execution")
    if hasattr(cost, "stage_seconds"):
        return _numeric_seconds(cost.stage_seconds(indices))
    return sum(_numeric_seconds(cost.stages[i].estimated_seconds) for i in indices)


def collect_stage_estimates(backend, program, sweep):
    """Deduplicate accepted stages across a sweep and keep each stage's lowest estimated time."""
    import math

    unique, plan_shapes, estimates = {}, {}, {}
    for estimate in sweep.estimates:
        if not estimate.accepted:
            continue
        plan = backend.stage_plan(program, estimate.candidate).check()
        shape = tuple((s.slot, s.direction) for s in plan.stages)
        plan_shapes.setdefault(shape, plan)
        for stage in plan.stages:
            score = estimated_time(estimate.cost, stage)
            if not math.isfinite(score) or score < 0:
                raise ValueError("stage ranking requires finite bound estimates")
            if stage.key not in unique or score < estimates[stage.key]:
                unique[stage.key], estimates[stage.key] = stage, score
    return unique, plan_shapes, estimates


def best_compatible(plans, pools, times, excluded=()):
    """Dynamic programming over artifact contracts, not validated plan products."""
    best = None
    width = len(excluded) + 1
    for plan in plans:
        states = {(tuple(sorted(plan.external, key=lambda a: a.name)), ()): [(0.0, ())]}
        for slot in plan.stages:
            updated = {}
            for (available_tuple, coupling_tuple), paths in states.items():
                for total, selected in paths:
                    available, bindings = (
                        {a.name: a for a in available_tuple},
                        dict(coupling_tuple),
                    )
                    for option in pools[slot.slot]:
                        if option.direction != slot.direction or any(
                            a.name in available for a in option.produces
                        ):
                            continue
                        if option.key not in times or any(
                            available.get(a.name) != a for a in option.requires
                        ):
                            continue
                        if any(
                            k in bindings and bindings[k] != v
                            for k, v in option.couplings
                        ):
                            continue
                        values = available | {a.name: a for a in option.produces}
                        shared = bindings | dict(option.couplings)
                        key = (
                            tuple(sorted(values.values(), key=lambda a: a.name)),
                            tuple(sorted(shared.items())),
                        )
                        value = (total + times[option.key], (*selected, option))
                        paths_for_key = updated.setdefault(key, [])
                        paths_for_key.append(value)
                        paths_for_key.sort(key=lambda item: item[0])
                        del paths_for_key[width:]
            states = updated
        for paths in states.values():
            for value in paths:
                if tuple(s.key for s in value[1]) in excluded:
                    continue
                if best is None or value[0] < best[0]:
                    best = value
    if best is None or not math.isfinite(best[0]):
        raise RuntimeError("no compatible measured stage plan")
    return best[1]
