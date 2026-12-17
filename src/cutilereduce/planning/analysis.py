"""Symbolic analytical planning shared by CPU and cuTile search.

All counts are dense padded-tile upper bounds. Traffic models explicit region
arguments/commits with loop-invariant inputs resident; it is not cache traffic.
Time and occupancy are heuristics. No device discovery or compilation occurs.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, fields, replace
from itertools import product as cartesian_product
from functools import cached_property
import json
import math
from pathlib import Path
from typing import Any, TYPE_CHECKING

from cutilereduce.core import symbolic as sym
from cutilereduce.compiler.operator import FoldProgram
from cutilereduce.ir.cost import (
    DTYPE_BYTES, OperationCost, RegionCost, analyze_region, bind, product,
)
from cutilereduce.planning.templates import build_schedule_space
from cutilereduce.planning.accounting import ScheduleDomain


if TYPE_CHECKING:
    from .batched import CostView


@dataclass(frozen=True)
class BackendModel:
    """Explicit backend limits and rates; rates default to named symbols.

    Resident bytes are a conservative SSA capacity proxy, not a prediction of
    physical register/shared-memory allocation. Limits are opt-in for that reason.
    """

    backend: str
    workers: int = 1
    contraction_flops_per_second: Any = None
    scalar_ops_per_second: Any = None
    transcendental_ops_per_second: Any = None
    bytes_per_second: Any = None
    launch_seconds: Any = 0
    max_resident_bytes: int | None = None
    max_auxiliary_bytes: int | None = None
    atomic_weight: float = 2.0
    tile_choices: tuple[int, ...] = (16, 32, 64, 128)
    region_analyzer: Callable | None = field(default=None, repr=False, compare=False)
    stage_estimator: Callable | None = field(default=None, repr=False, compare=False)
    model_metadata: Mapping[str, Any] = field(default_factory=dict)
    hardware_identity: Mapping[str, Any] = field(default_factory=dict)
    supported_forward_families: tuple[str, ...] = ("online", "fused_tree", "partial_fold", "partial_scan_checkpoints")
    power_of_two_tiles: bool = False
    supports_prefix: bool = True
    fuse_online_projection: bool = False
    embed_full_extent: bool = True
    max_partitions: int | None = None
    tile_inner_axes: bool = False
    supports_chunked_frontier: bool = False
    region_transform: Callable | None = field(default=None, repr=False, compare=False)
    realization_factory: Callable | None = field(default=None, repr=False, compare=False)
    extra_parameter_domains: Mapping[str, tuple[int, ...]] = field(default_factory=dict)
    batch_key: Callable | None = field(default=None, repr=False, compare=False)

    def __post_init__(self):
        if not self.backend:
            raise ValueError("analytical backend identity must be nonempty")
        if type(self.workers) is not int or self.workers <= 0:
            raise ValueError("workers must be a positive integer")
        if not self.tile_choices or any(type(t) is not int or t <= 0 for t in self.tile_choices):
            raise ValueError("tile choices must be positive integers")
        if self.atomic_weight < 1:
            raise ValueError("atomic weight must be at least one")
        for name in ("max_resident_bytes", "max_auxiliary_bytes"):
            value = getattr(self, name)
            if value is not None and value <= 0:
                raise ValueError(f"{name} must be positive")
        for name in ("contraction_flops_per_second", "scalar_ops_per_second",
                     "transcendental_ops_per_second", "bytes_per_second"):
            value = getattr(self, name)
            if value is None:
                object.__setattr__(self, name, sym.Symbol(name))
            elif isinstance(value, (int, float)) and (value <= 0 or not math.isfinite(value)):
                raise ValueError(f"{name} must be finite and positive")
        if isinstance(self.launch_seconds, (int, float)) and self.launch_seconds < 0:
            raise ValueError("launch_seconds must be nonnegative")

    @property
    def forward_families(self):
        return self.supported_forward_families

    @property
    def unbound_rate_names(self) -> tuple[str, ...]:
        return tuple(
            name
            for name in (
                "contraction_flops_per_second",
                "scalar_ops_per_second",
                "transcendental_ops_per_second",
                "bytes_per_second",
                "launch_seconds",
            )
            if isinstance(getattr(self, name), sym.Expr)
        )


@dataclass(frozen=True)
class RegionInvocation:
    name: str
    cost: RegionCost
    count: Any
    parallel_tasks: Any = 1

    def subs(self, values):
        return RegionInvocation(self.name, self.cost.subs(values), bind(self.count, values),
                                bind(self.parallel_tasks, values))


@dataclass(frozen=True)
class StageCost:
    name: str
    direction: str
    work: OperationCost
    read_bytes: Any = 0
    write_bytes: Any = 0
    atomic_bytes: Any = 0
    resident_bytes_upper_bound: Any = 0
    allocated_bytes: Any = 0
    parallel_tasks: Any = 1
    serial_steps: Any = 1
    estimated_seconds: Any = 0
    kernel_calls: Any = 0
    realization_read_bytes: Any = 0
    realization_write_bytes: Any = 0
    realization_allocated_bytes: Any = 0
    compute_seconds: Any = 0
    memory_seconds: Any = 0
    dispatch_seconds: Any = 0
    cache_penalty_seconds: Any = 0
    streamed_read_bytes: Any = 0
    streamed_tile_bytes: Any = 0
    persistent_tile_bytes: Any = 0
    unique_read_bytes: Any = 0
    unique_write_bytes: Any = 0
    scratch_bytes: Any = 0
    invocations: tuple[RegionInvocation, ...] = ()
    accounting_domain: ScheduleDomain | None = None

    def subs(self, values):
        return replace(self, work=self.work.subs(values),
                       invocations=tuple(i.subs(values) for i in self.invocations),
                       accounting_domain=self.accounting_domain.subs(values) if self.accounting_domain else None, **{
            f.name: bind(getattr(self, f.name), values) for f in fields(self)
            if f.name not in {"name", "direction", "work", "invocations", "accounting_domain"}
        })


@dataclass(frozen=True)
class ScheduleCost:
    stages: tuple[StageCost, ...]
    auxiliary_peak_bytes: Any
    saved_bytes: Any
    convention: str = "padded dense upper bounds; heuristic roofline timing; no cache model"

    @property
    def work(self):
        return sum((stage.work for stage in self.stages), OperationCost())

    @property
    def estimated_seconds(self):
        return sum(stage.estimated_seconds for stage in self.stages)

    @property
    def forward_seconds(self):
        return sum(s.estimated_seconds for s in self.stages if s.direction == "forward")

    @property
    def backward_seconds(self):
        return sum(s.estimated_seconds for s in self.stages if s.direction == "backward")

    @property
    def resident_bytes_upper_bound(self):
        return sym.Max(*(s.resident_bytes_upper_bound for s in self.stages))

    def subs(self, values):
        return replace(self, stages=tuple(s.subs(values) for s in self.stages),
                       auxiliary_peak_bytes=bind(self.auxiliary_peak_bytes, values),
                       saved_bytes=bind(self.saved_bytes, values))


@dataclass(frozen=True)
class ScheduleCandidate:
    family: str
    parameters: tuple[tuple[str, int], ...]
    backward: bool = False
    loop_axis: str | None = None

    def __post_init__(self):
        if len(dict(self.parameters)) != len(self.parameters):
            raise ValueError("candidate parameter names must be unique")
        if any(type(v) is not int or v <= 0 for _, v in self.parameters):
            raise ValueError("candidate parameters must be positive integers")

    @property
    def key(self):
        return (self.family, tuple(sorted(self.parameters)), self.backward, self.loop_axis)

    def to_dict(self):
        return {"family": self.family, "parameters": dict(self.parameters),
                "backward": self.backward, "loop_axis": self.loop_axis}

    @classmethod
    def from_dict(cls, value):
        return cls(value["family"], tuple(sorted(value["parameters"].items())),
                   value["backward"], value["loop_axis"])


@dataclass(frozen=True)
class CandidateEstimate:
    candidate: ScheduleCandidate
    cost: ScheduleCost | CostView | None
    rejection_reasons: tuple[str, ...] = ()
    implementation: Any = field(default=None, repr=False, compare=False)

    @property
    def accepted(self):
        return not self.rejection_reasons


@dataclass(frozen=True)
class AnalyticalSweep:
    estimates: tuple[CandidateEstimate, ...]
    truncated: bool = False
    model_metadata: Mapping[str, Any] = field(default_factory=dict)
    evaluation_metadata: Mapping[str, Any] = field(default_factory=dict)

    def shortlist(self, count: int = 20, *, per_family: int = 1):
        if count <= 0 or per_family < 0:
            raise ValueError("count must be positive and per_family nonnegative")
        def score(estimate):
            value = estimate.cost.estimated_seconds
            if isinstance(value, sym.Expr) and value.free_symbols:
                raise ValueError("ranking requires bound sizes, schedule parameters, and hardware rates")
            result = float(value)
            if not math.isfinite(result) or result < 0:
                raise ValueError("analytical score must be finite and nonnegative")
            return result
        ranked = sorted((e for e in self.estimates if e.accepted), key=score)
        selected = []
        families = dict.fromkeys(e.candidate.family for e in ranked)
        for i in range(per_family):
            for family in families:
                matching = [e for e in ranked if e.candidate.family == family]
                if i < len(matching) and len(selected) < count:
                    selected.append(matching[i])
        keys = {e.candidate.key for e in selected}
        selected.extend(e for e in ranked if e.candidate.key not in keys)
        return tuple(selected[:count])

    def to_dict(self):
        def scalar(value):
            if isinstance(value, sym.Expr):
                return str(value)
            return float(value)
        return {"version": 1, "truncated": self.truncated, "model": dict(self.model_metadata), "evaluation": dict(self.evaluation_metadata), "estimates": [
            {"candidate": e.candidate.to_dict(), "rejection_reasons": list(e.rejection_reasons),
             "metrics": None if e.cost is None else {
                 "estimated_seconds": scalar(e.cost.estimated_seconds),
                 "forward_seconds": scalar(e.cost.forward_seconds),
                 "backward_seconds": scalar(e.cost.backward_seconds),
                 "auxiliary_peak_bytes": scalar(e.cost.auxiliary_peak_bytes),
                 "resident_bytes_upper_bound": scalar(e.cost.resident_bytes_upper_bound),
                 "work": {f.name: scalar(getattr(e.cost.work, f.name)) for f in fields(OperationCost)},
                 "stages": [{f.name: (s.work.total if f.name == "work" else getattr(s, f.name))
                             if f.name in {"name", "direction"} else
                             scalar(s.work.total if f.name == "work" else getattr(s, f.name))
                             for f in fields(StageCost) if f.name not in {"invocations", "accounting_domain"}} | {
                     "domain": s.accounting_domain.to_dict() if s.accounting_domain else None,
                     "regions": [{"name": inv.name, "count": scalar(inv.count),
                                  "kernel_count": len(inv.cost.realization.kernels) if inv.cost.realization else None,
                                  "convention": inv.cost.convention} for inv in s.invocations]
                 } for s in e.cost.stages],
                 "convention": e.cost.convention,
             }} for e in self.estimates]}

    def save(self, path):
        Path(path).write_text(json.dumps(self.to_dict(), indent=2) + "\n")


def estimate_execution_stage(target, name, direction, work, reads=0, writes=0, atomics=0,
                             resident=0, allocated=0, tasks=1, steps=1,
                             invocations=(), domain=None, *,
                             streamed_reads=0, streamed_tile_bytes=0, persistent_tile_bytes=0,
                             unique_read_bytes=0, unique_write_bytes=0, scratch_bytes=0):
    """Apply shared throughput rules and optional physical-stage refinements."""
    scalar = work.arithmetic + work.comparisons + work.conversions + work.reduction_ops + work.scan_ops
    utilization = sym.Min(1, sym.sympify(tasks) / target.workers)
    compute = (work.contraction_flops / target.contraction_flops_per_second
               + scalar / target.scalar_ops_per_second
               + work.transcendentals / target.transcendental_ops_per_second)
    memory = (reads + writes + atomics * target.atomic_weight) / target.bytes_per_second
    time = sym.Max(compute, memory) / utilization + target.launch_seconds
    stage = StageCost(name, direction, work, reads, writes, atomics,
                      resident, allocated, tasks, steps, time,
                      streamed_read_bytes=streamed_reads,
                      streamed_tile_bytes=streamed_tile_bytes,
                      persistent_tile_bytes=persistent_tile_bytes,
                      unique_read_bytes=unique_read_bytes,
                      unique_write_bytes=unique_write_bytes,
                      scratch_bytes=scratch_bytes,
                      invocations=invocations, accounting_domain=domain)
    if target.stage_estimator is not None:
        stage = target.stage_estimator(stage)
    return stage


def tilable_inner_axes(program: FoldProgram) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Return ``(forward_inner_axes, backward_inner_axes)`` eligible for Phase-1 tiling."""
    from cutilereduce.ir.facts import inner_axis_roles

    inner = program.spec.resolved_inner_axes
    if not inner:
        return (), ()
    fwd_globals = frozenset(program.spec.inputs)
    fwd_combine_roles = inner_axis_roles(
        program.map_fold_combine, inner, global_arguments=fwd_globals
    )
    fwd_full_roles = inner_axis_roles(
        program.map_fold, inner, global_arguments=fwd_globals
    )
    fwd_inner = tuple(
        a
        for a in inner
        if fwd_combine_roles.get(a) == "reduce_only"
        and fwd_full_roles.get(a) == "reduce_only"
    )
    bwd_region = (
        program.map_finalize_map_vjp_accumulate
        if program.requires_prefix
        else program.map_finalize_map_vjp
    )
    if bwd_region is None:
        return fwd_inner, ()
    bwd_globals = frozenset(
        name for name, _ in bwd_region.arguments if not name.startswith("prefix.")
    )
    bwd_roles = inner_axis_roles(bwd_region, inner, global_arguments=bwd_globals)
    bwd_inner = tuple(
        a for a in inner if bwd_roles.get(a) in {"reduce_only", "reduce_and_free"}
    )
    return fwd_inner, bwd_inner


def forward_chunked_frontier_inner_axes(program: FoldProgram) -> tuple[str, ...]:
    """Return inner axes eligible for 2-stage chunked-frontier forward tiling."""
    from cutilereduce.ir.facts import inner_axis_roles

    inner = program.spec.resolved_inner_axes
    if not inner:
        return ()
    fwd_globals = frozenset(program.spec.inputs)
    roles = inner_axis_roles(program.map_fold, inner, global_arguments=fwd_globals)
    if not any(roles.get(a) in {"free_only", "reduce_and_free"} for a in inner):
        return ()
    return tuple(
        a
        for a in inner
        if roles.get(a) in {"reduce_only", "reduce_and_free", "free_only"}
    )


def supports_forward_chunked_frontier(program: FoldProgram) -> bool:
    """Return True if ``program`` can lower forward to a 2-stage chunked-frontier schedule."""
    fwd_cf_inner = forward_chunked_frontier_inner_axes(program)
    if not fwd_cf_inner:
        return False
    from cutilereduce.ir.facts import build_forward_chunked_frontier_plan

    try:
        build_forward_chunked_frontier_plan(
            program.map_fold,
            program.execution_combine,
            program.project_output,
            program.spec.batch_axes,
            program.spec.fold_axes,
            fwd_cf_inner,
            global_arguments=frozenset(program.spec.inputs),
        )
    except ValueError:
        return False
    return True


def supports_chunked_frontier(program: FoldProgram) -> bool:
    """Return True if ``program`` can lower backward to a 2-stage chunked-frontier schedule."""
    if program.requires_prefix or program.map_finalize_map_vjp is None:
        return False
    _, bwd_inner = tilable_inner_axes(program)
    if not bwd_inner:
        return False
    from cutilereduce.ir.facts import build_chunked_frontier_plan

    region = program.map_finalize_map_vjp
    outer_axes = (*program.spec.batch_axes, *program.spec.fold_axes)
    bwd_globals = frozenset(
        name for name, _ in region.arguments if not name.startswith("prefix.")
    )
    try:
        build_chunked_frontier_plan(
            region, outer_axes, bwd_inner, global_arguments=bwd_globals
        )
    except ValueError:
        return False
    return True


@dataclass(frozen=True)
class PlanningProblem:
    program: FoldProgram
    target: BackendModel
    sizes: Mapping[str, int] = field(default_factory=dict)
    schedule_space_override: Any = field(default=None, repr=False, compare=False)

    def __post_init__(self):
        if len(self.program.spec.fold_axes) != 1:
            raise NotImplementedError("analytical schedule planning currently requires one fold axis")
        supplied = dict(self.sizes or {})
        if set(supplied) - set(self.program.spec.axes):
            raise ValueError("unknown logical sizes")
        if any(type(v) is not int or v <= 0 for v in supplied.values()):
            raise ValueError("sizes must be positive integers")
        object.__setattr__(self, "sizes", supplied)

    @property
    def facts(self):
        return self.program.region_facts

    @cached_property
    def schedule_space(self):
        return self.schedule_space_override or build_schedule_space(self.program)

    @cached_property
    def regions(self) -> dict[str, RegionCost]:
        from cutilereduce.ir.core import TensorRegion
        if self.target.region_analyzer is None and self.target.region_transform is None:
            return {name: facts.cost for name, facts in self.facts.items()}
        analyzer = self.target.region_analyzer or analyze_region
        return {f.name: analyzer(self.target.region_transform(value)
                                if self.target.region_transform is not None else value)
                for f in fields(self.program)
                if isinstance(value := getattr(self.program, f.name), TensorRegion)}

    @cached_property
    def _region_bindings(self):
        return {}

    def bound_region(self, name, dimensions):
        key = (name, tuple((a, dimensions[a]) for a in self.program.spec.axes))
        try:
            hash(key)
        except TypeError:
            return self.regions[name].subs(dimensions)
        if key not in self._region_bindings:
            self._region_bindings[key] = self.regions[name].subs(dimensions)
        return self._region_bindings[key]

    @cached_property
    def _tilable_inner(self) -> tuple[tuple[str, ...], tuple[str, ...]]:
        if not self.target.tile_inner_axes:
            return (), ()
        return tilable_inner_axes(self.program)

    @property
    def forward_tilable_inner_axes(self) -> tuple[str, ...]:
        return self._tilable_inner[0]

    @property
    def backward_tilable_inner_axes(self) -> tuple[str, ...]:
        return self._tilable_inner[1]

    @cached_property
    def forward_chunked_frontier_inner_axes(self) -> tuple[str, ...]:
        if not (
            self.target.supports_chunked_frontier and self.target.tile_inner_axes
        ):
            return ()
        return forward_chunked_frontier_inner_axes(self.program)

    @cached_property
    def supports_forward_chunked_frontier(self) -> bool:
        return (
            self.target.supports_chunked_frontier
            and self.target.tile_inner_axes
            and supports_forward_chunked_frontier(self.program)
        )

    @cached_property
    def supports_chunked_frontier(self) -> bool:
        return (
            self.target.supports_chunked_frontier
            and self.target.tile_inner_axes
            and supports_chunked_frontier(self.program)
        )

    @cached_property
    def _chunked_frontier_cache(self):
        return {}

    def chunked_frontier_bundle(self, region_name: str, tiled_inner: tuple[str, ...]):
        """Return cached ``(plan, p1_region, s2_regions, p1_cost, s2_costs, p1_facts, s2_facts)``."""
        key = (region_name, tiled_inner)
        if key not in self._chunked_frontier_cache:
            from cutilereduce.ir.facts import (
                analyze_region_facts,
                build_chunked_frontier_plan,
                build_forward_chunked_frontier_plan,
                extract_chunked_frontier_subregions,
            )

            raw_region = getattr(self.program, region_name)
            region = (
                self.target.region_transform(raw_region)
                if self.target.region_transform is not None
                else raw_region
            )
            outer_axes = (*self.program.spec.batch_axes, *self.program.spec.fold_axes)
            if region_name == "map_fold":
                combine_reg = (
                    self.target.region_transform(self.program.execution_combine)
                    if self.target.region_transform is not None
                    else self.program.execution_combine
                )
                project_reg = (
                    self.target.region_transform(self.program.project_output)
                    if self.target.region_transform is not None
                    else self.program.project_output
                )
                plan = build_forward_chunked_frontier_plan(
                    region,
                    combine_reg,
                    project_reg,
                    self.program.spec.batch_axes,
                    self.program.spec.fold_axes,
                    tiled_inner,
                    global_arguments=frozenset(self.program.spec.inputs),
                )
            else:
                globals_set = frozenset(
                    name
                    for name, _ in region.arguments
                    if not name.startswith("prefix.")
                )
                plan = build_chunked_frontier_plan(
                    region, outer_axes, tiled_inner, global_arguments=globals_set
                )
            p1_region, s2_regions = extract_chunked_frontier_subregions(region, plan)
            analyzer = self.target.region_analyzer or analyze_region
            p1_cost = analyzer(p1_region)
            s2_costs = {name: analyzer(reg) for name, reg in s2_regions.items()}
            p1_facts = analyze_region_facts(p1_region)
            s2_facts = {name: analyze_region_facts(reg) for name, reg in s2_regions.items()}
            self._chunked_frontier_cache[key] = (
                plan,
                p1_region,
                s2_regions,
                p1_cost,
                s2_costs,
                p1_facts,
                s2_facts,
            )
        return self._chunked_frontier_cache[key]

    def validate_candidate(self, candidate):
        candidate = self.canonical_candidate(candidate)
        self._validate_schedule(candidate.family, dict(candidate.parameters),
                                candidate.backward, candidate.loop_axis)
        return candidate

    def _validate_schedule(self, family, parameters, backward, loop_axis):
        space = self.schedule_space
        available = {p.name: p for p in space.forward}
        if family not in available or family not in self.target.forward_families:
            raise NotImplementedError(f"{self.target.backend} does not support {family!r}")
        if backward:
            if not space.backward:
                raise ValueError("program has no backward regions")
            space.compose(available[family], space.backward[0])
            if not self.target.supports_prefix and self.program.requires_prefix:
                raise NotImplementedError("backend does not support ordered prefixes")
        axis = self.program.spec.fold_axes[0]
        loop_axis = loop_axis or axis
        if loop_axis not in (*self.program.spec.batch_axes, axis):
            raise ValueError("backward loop axis must be a batch or fold axis")
        if self.program.requires_prefix and loop_axis != axis:
            raise ValueError("prefix backward must loop over the ordered fold axis")
        p = dict(parameters or {})
        allowed = ({"partition_count", "loop_programs"}
                   | {f"{prefix}.{a}" for prefix in ("tile", "backward_tile")
                      for a in (*self.program.spec.batch_axes, axis)}
                   | {f"tile.{a}" for a in self.forward_tilable_inner_axes}
                   | {f"backward_tile.{a}" for a in self.backward_tilable_inner_axes}
                   | {f"embed_tile.{a}" for a in self.program.spec.batch_axes}
                   | set(self.target.extra_parameter_domains))
        if self.supports_chunked_frontier:
            allowed |= {"backward_frontier"} | {
                f"chunk.{a}" for a in (*self.program.spec.batch_axes, axis)
            }
        if self.supports_forward_chunked_frontier:
            allowed |= (
                {"forward_frontier"}
                | {f"forward_chunk.{a}" for a in (*self.program.spec.batch_axes, axis)}
                | {f"tile.{a}" for a in self.forward_chunked_frontier_inner_axes}
            )
        if set(p) - allowed:
            raise ValueError(f"unknown schedule parameters: {sorted(set(p) - allowed)}")
        if any(isinstance(v, (int, float)) and (v <= 0 or not math.isfinite(v)) for v in p.values()):
            raise ValueError("schedule parameters must be positive")
        fwd_frontier = p.get("forward_frontier", 1)
        if isinstance(fwd_frontier, int) and fwd_frontier not in (1, 2):
            raise ValueError("forward_frontier must be 1 (single-kernel) or 2 (chunked-frontier)")
        if fwd_frontier == 2:
            if family != "online":
                raise ValueError("forward_frontier=2 requires family='online'")
            if p.get("fold_mode") == 1:
                raise ValueError("forward_frontier=2 cannot be combined with FoldMode.FULL")
        else:
            if any(k.startswith("forward_chunk.") for k in p):
                raise ValueError("forward_chunk.<axis> parameters require forward_frontier=2")
            fwd_only_inner = set(self.forward_chunked_frontier_inner_axes) - set(
                self.forward_tilable_inner_axes
            )
            for d in fwd_only_inner:
                if f"tile.{d}" in p and (d not in self.sizes or p[f"tile.{d}"] != self.sizes[d]):
                    raise ValueError(
                        f"tiling free inner axis tile.{d} requires forward_frontier=2"
                    )
        bwd_frontier = p.get("backward_frontier", 1)
        if isinstance(bwd_frontier, int) and bwd_frontier not in (1, 2):
            raise ValueError("backward_frontier must be 1 (single-kernel) or 2 (chunked-frontier)")
        if bwd_frontier == 2:
            if not backward:
                raise ValueError("backward_frontier=2 requires backward=True")
            if self.program.requires_prefix:
                raise NotImplementedError("chunked-frontier backward does not support ordered prefixes")
            if isinstance(p.get("loop_programs"), int) and p["loop_programs"] != 1:
                raise ValueError("chunked-frontier backward does not use loop_programs > 1")
        elif any(k.startswith("chunk.") for k in p):
            raise ValueError("chunk.<axis> parameters require backward_frontier=2")
        if self.target.power_of_two_tiles:
            for name, value in p.items():
                if name.startswith(("tile.", "backward_tile.", "embed_tile.")) and isinstance(value, int):
                    if value & (value - 1):
                        raise ValueError("physical tiles must be powers of two")
                    logical = name.split(".", 1)[1]
                    if logical in self.sizes and value > self.sizes[logical]:
                        raise ValueError("physical tile exceeds logical extent")
        if fwd_frontier == 2:
            for a in (*self.program.spec.batch_axes, axis):
                cval = p.get(f"forward_chunk.{a}")
                if isinstance(cval, int):
                    if a in self.sizes and cval > self.sizes[a]:
                        raise ValueError(f"forward_chunk.{a} exceeds logical extent")
                    ft_val = p.get(f"tile.{a}")
                    if isinstance(ft_val, int):
                        if cval < ft_val:
                            raise ValueError(f"forward_chunk.{a} must be at least tile.{a}")
                        if (a not in self.sizes or cval < self.sizes[a]) and cval % ft_val != 0:
                            raise ValueError(f"forward_chunk.{a} must be a multiple of tile.{a}")
        if bwd_frontier == 2:
            for a in (*self.program.spec.batch_axes, axis):
                cval = p.get(f"chunk.{a}")
                if isinstance(cval, int):
                    if a in self.sizes and cval > self.sizes[a]:
                        raise ValueError(f"chunk.{a} exceeds logical extent")
                    bt_val = p.get(f"backward_tile.{a}", p.get(f"tile.{a}"))
                    if isinstance(bt_val, int):
                        if cval < bt_val:
                            raise ValueError(f"chunk.{a} must be at least backward_tile.{a}")
                        if (a not in self.sizes or cval < self.sizes[a]) and cval % bt_val != 0:
                            raise ValueError(f"chunk.{a} must be a multiple of backward_tile.{a}")
        if self.target.max_partitions is not None and p.get("partition_count", 1) > self.target.max_partitions:
            raise ValueError("fold partition count exceeds backend capability")
        if self.program.requires_prefix and "loop_programs" in p:
            raise ValueError("prefix backward loop programs are determined by checkpoint partitions")
        for name in ("partition_count", "loop_programs"):
            logical = axis if name == "partition_count" else loop_axis
            if logical in self.sizes and isinstance(p.get(name), int) and p[name] > self.sizes[logical]:
                raise ValueError(f"{name} exceeds the logical extent")
        if (
            self.program.requires_prefix
            and backward
            and self.target.power_of_two_tiles
            and axis in self.sizes
        ):
            ft = p.get(f"tile.{axis}")
            bt = p.get(f"backward_tile.{axis}", ft)
            pc = p.get("partition_count", 1)
            if isinstance(ft, int) and isinstance(bt, int) and isinstance(pc, int):
                from .ssa import AxisPartition

                fwd_bounds = AxisPartition(axis, self.sizes[axis], ft, pc).checkpoint_boundaries
                bwd_bounds = AxisPartition(axis, self.sizes[axis], bt, pc).checkpoint_boundaries
                if fwd_bounds != bwd_bounds:
                    raise ValueError(
                        "prefix backward tile boundaries must match forward checkpoint boundaries"
                    )
        return axis, loop_axis, p

    def estimate(self, family="online", *, parameters=None, backward=False, loop_axis=None, _template=False):
        """Return symbolic costs via canonical PrimitivePlan, accepting partial bindings."""
        from .execution_cost import analyze_primitive_plan
        from .primitives import (
            ChunkedFrontierStage,
            FoldMode,
            FoldStage,
            MapFoldStage,
            MapScanStage,
            MapStage,
            PrimitivePlan,
            ScanStage,
        )
        from .scheduled import ScheduledAxis

        axis, loop_axis, p = self._validate_schedule(family, parameters, backward, loop_axis)
        required = {f"tile.{a}" for a in (*self.program.spec.batch_axes, axis)}
        if family.startswith("partial"):
            required.add("partition_count")
        if (not _template and self.target.realization_factory is not None
                and set(self.sizes) == set(self.program.spec.axes)
                and required <= set(p) and all(type(v) is int for v in p.values())):
            result = self.evaluate(ScheduleCandidate(family, tuple(sorted(p.items())), backward, loop_axis))
            if result.cost is None:
                raise NotImplementedError("; ".join(result.rejection_reasons))
            return result.cost

        n = {a: sym.Symbol(a) for a in self.program.spec.axes}
        n.update(self.sizes)
        tiles = {a: sym.Min(n[a], p.get(f"tile.{a}", sym.Symbol(f"tile.{a}")))
                 for a in (*self.program.spec.batch_axes, axis)}
        is_partitioned = family.startswith("partial")
        partitions = (p.get("partition_count", sym.Symbol("partition_count"))
                      if is_partitioned else 1)
        batch_axes = tuple(ScheduledAxis(a, tiles[a], n[a]) for a in self.program.spec.batch_axes)
        fold_axis = ScheduledAxis(axis, tiles[axis], n[axis])
        mode = FoldMode.INTRA_TREE if family == "fused_tree" else FoldMode.ONLINE
        fuse_epilogue = self.target.fuse_online_projection and not is_partitioned
        epilogue = "project_output" if fuse_epilogue else None

        fwd_inner_tiles = tuple(
            (a, sym.Min(n[a], p[f"tile.{a}"]))
            for a in self.forward_tilable_inner_axes
            if f"tile.{a}" in p and p[f"tile.{a}"] != n[a]
        )
        stages: list[Any] = []
        if p.get("forward_frontier", 1) == 2:
            outer_axes = (*self.program.spec.batch_axes, axis)
            fwd_chunk_axes = tuple(
                ScheduledAxis(
                    a, sym.Min(n[a], p.get(f"forward_chunk.{a}", n[a])), n[a]
                )
                for a in outer_axes
            )
            fwd_cf_inner_tiles = tuple(
                (a, sym.Min(n[a], p.get(f"tile.{a}", n[a])))
                for a in self.forward_chunked_frontier_inner_axes
            )
            stages.append(
                ChunkedFrontierStage(
                    name="map_fold",
                    region="map_fold",
                    chunk_axes=fwd_chunk_axes,
                    outer_tiles=tuple((a, tiles[a]) for a in outer_axes),
                    inner_tiles=fwd_cf_inner_tiles,
                    direction="forward",
                )
            )
        else:
            stages.append(
                MapFoldStage(
                    name="map_fold_online" if epilogue is not None else "map_fold",
                    region="map_fold" if mode is FoldMode.INTRA_TREE else "map_fold_combine",
                    batch_axes=batch_axes,
                    fold_axis=fold_axis,
                    mode=mode,
                    partitions=partitions,
                    partitioned=is_partitioned,
                    epilogue_region=epilogue,
                    save_carrier=(backward and not is_partitioned) or epilogue is None,
                    direction="forward",
                    inner_tiles=fwd_inner_tiles,
                )
            )
            if is_partitioned:
                if self.program.requires_prefix and backward:
                    stages.append(ScanStage("scan_partials", "execution_combine", batch_axes, fold_axis, partitions, save_checkpoints=True))
                else:
                    stages.append(FoldStage("combine_partials", "execution_combine", batch_axes, fold_axis, partitions))
            if epilogue is None:
                stages.append(
                    MapStage(
                        name="project_output",
                        region="project_output",
                        axes=batch_axes,
                        direction="forward",
                        scope_name="project_owner",
                        context_tiles=tuple((a, tiles[a]) for a in (*self.program.spec.batch_axes, axis)),
                        reads_carrier=True,
                    )
                )
        if backward:
            e_axes = tuple(
                ScheduledAxis(
                    a,
                    n[a] if self.target.embed_full_extent else sym.Min(n[a], p.get(f"embed_tile.{a}", tiles[a])),
                    n[a],
                )
                for a in self.program.spec.batch_axes
            )
            stages.append(MapStage("embed_output_vjp", "embed_output_vjp", e_axes, direction="backward", scope_name="embed_owner"))
            btiles = {a: sym.Min(n[a], p.get(f"backward_tile.{a}", tiles[a])) for a in tiles}
            b_batch = tuple(ScheduledAxis(a, btiles[a], n[a]) for a in tiles if a != loop_axis)
            b_loop = ScheduledAxis(loop_axis, btiles[loop_axis], n[loop_axis])
            loop_programs = partitions if self.program.requires_prefix else p.get("loop_programs", 1)
            bwd_inner_tiles = tuple(
                (a, sym.Min(n[a], p.get(f"backward_tile.{a}", p.get(f"tile.{a}", n[a]) if a in self.forward_tilable_inner_axes else n[a])))
                for a in self.backward_tilable_inner_axes
                if p.get("backward_frontier", 1) == 2
                or f"backward_tile.{a}" in p
                or (a in self.forward_tilable_inner_axes and f"tile.{a}" in p)
            )
            if p.get("backward_frontier", 1) == 2:
                outer_axes = (*self.program.spec.batch_axes, axis)
                chunk_axes = tuple(
                    ScheduledAxis(a, sym.Min(n[a], p.get(f"chunk.{a}", n[a])), n[a])
                    for a in outer_axes
                )
                stages.append(
                    ChunkedFrontierStage(
                        name="map_finalize_map_vjp",
                        region="map_finalize_map_vjp",
                        chunk_axes=chunk_axes,
                        outer_tiles=tuple((a, btiles[a]) for a in outer_axes),
                        inner_tiles=bwd_inner_tiles,
                        direction="backward",
                    )
                )
            elif self.program.requires_prefix:
                stages.append(MapScanStage("map_finalize_map_vjp", "map_finalize_map_vjp_accumulate", b_batch, b_loop, partitions=loop_programs, inner_tiles=bwd_inner_tiles))
            else:
                stages.append(MapFoldStage("map_finalize_map_vjp", "map_finalize_map_vjp", b_batch, b_loop, mode=FoldMode.ONLINE, partitions=loop_programs, direction="backward", inner_tiles=bwd_inner_tiles))

        convention = (
            "CPU realization-aware heuristic"
            if self.target.stage_estimator
            else "padded dense upper bounds; heuristic roofline timing; no cache model"
        )
        return analyze_primitive_plan(
            self,
            PrimitivePlan(tuple(stages), tuple(n.items()), convention=convention),
        )

    def canonical_candidate(self, candidate: ScheduleCandidate) -> ScheduleCandidate:
        """Normalize equivalent defaults before costing, compiling or comparing."""
        p = dict(candidate.parameters)
        if p.get("partition_count") == 1 and not candidate.family.startswith("partial"):
            p.pop("partition_count")
        if p.get("forward_frontier") == 1:
            p.pop("forward_frontier")
        is_fwd_chunked = p.get("forward_frontier") == 2
        if is_fwd_chunked:
            for axis in (*self.program.spec.batch_axes, *self.program.spec.fold_axes):
                if axis in self.sizes and p.get(f"forward_chunk.{axis}") == self.sizes[axis]:
                    p.pop(f"forward_chunk.{axis}", None)
        if p.get("backward_frontier") == 1:
            p.pop("backward_frontier")
        is_chunked = p.get("backward_frontier") == 2
        if p.get("loop_programs") == 1 and not self.program.requires_prefix:
            p.pop("loop_programs")
        if is_chunked:
            for axis in (*self.program.spec.batch_axes, *self.program.spec.fold_axes):
                if axis in self.sizes and p.get(f"chunk.{axis}") == self.sizes[axis]:
                    p.pop(f"chunk.{axis}", None)
        for axis in (*self.program.spec.batch_axes, *self.program.spec.fold_axes):
            for prefix in ("backward_tile", "embed_tile"):
                if p.get(f"{prefix}.{axis}") == p.get(f"tile.{axis}"):
                    p.pop(f"{prefix}.{axis}", None)
        fwd_inner = self.forward_tilable_inner_axes
        fwd_cf_inner = self.forward_chunked_frontier_inner_axes
        bwd_inner = self.backward_tilable_inner_axes
        for axis in dict.fromkeys((*fwd_inner, *fwd_cf_inner)):
            if axis in self.sizes and p.get(f"tile.{axis}") == self.sizes[axis]:
                p.pop(f"tile.{axis}", None)
        for axis in bwd_inner:
            default_bwd = (
                p.get(f"tile.{axis}", self.sizes.get(axis))
                if axis in fwd_inner
                else self.sizes.get(axis)
            )
            if default_bwd is not None and p.get(f"backward_tile.{axis}") == default_bwd:
                p.pop(f"backward_tile.{axis}", None)
        if not candidate.backward:
            loop = None
        elif is_chunked:
            loop = self.program.spec.fold_axes[0]
        else:
            loop = candidate.loop_axis or self.program.spec.fold_axes[0]
        return ScheduleCandidate(candidate.family, tuple(sorted(p.items())), candidate.backward, loop)

    def evaluate(self, candidate: ScheduleCandidate, *, realize=True) -> CandidateEstimate:
        candidate = self.canonical_candidate(candidate)
        reasons = []
        implementation = None
        try:
            self.validate_candidate(candidate)
            if realize and self.target.realization_factory is not None:
                implementation = self.target.realization_factory(self, candidate)
                from .execution_cost import analyze_implementation
                cost = analyze_implementation(self, implementation, None)
            else:
                cost = self.estimate(candidate.family, parameters=dict(candidate.parameters),
                                     backward=candidate.backward, loop_axis=candidate.loop_axis, _template=True)
        except (ValueError, NotImplementedError) as error:
            return CandidateEstimate(candidate, None, (str(error),))
        for metric, limit in ((cost.resident_bytes_upper_bound, self.target.max_resident_bytes),
                              (cost.auxiliary_peak_bytes, self.target.max_auxiliary_bytes)):
            if limit is not None:
                if isinstance(metric, sym.Expr) and metric.free_symbols:
                    raise ValueError("resource pruning requires bound sizes and schedule parameters")
                if float(metric) > limit:
                    reasons.append(f"resource estimate {float(metric):g} exceeds limit {limit:g}")
        return CandidateEstimate(candidate, cost, tuple(reasons), implementation)

    def tile_domain_bounds(self):
        """Necessary polynomial input-residency bounds for initial domain pruning.

        Set other tiles to one to obtain safe independent upper bounds. Full SSA
        and carrier residency still require candidate-level resource checks.
        """
        from cutilereduce.core.poly import Polynomial, mono, polynomial_upper_bound
        if set(self.sizes) != set(self.program.spec.axes):
            raise ValueError("tile bounds require every logical size")
        axes = (*self.program.spec.batch_axes, *self.program.spec.fold_axes, *self.forward_tilable_inner_axes)
        limit = self.target.max_resident_bytes
        if limit is None:
            return {axis: self.sizes[axis] for axis in axes}
        polynomial = Polynomial.zero()
        for spec in self.program.spec.inputs.values():
            coefficient = DTYPE_BYTES[spec.dtype] * product(self.sizes[a] for a in spec.axes if a not in axes)
            polynomial += mono(coefficient, **{f"tile.{a}": 1 for a in spec.axes if a in axes})
        result = {}
        for axis in axes:
            variable = f"tile.{axis}"
            bound = polynomial_upper_bound(polynomial, variable, limit,
                                            {f"tile.{a}": 1 for a in axes if a != axis})
            result[axis] = self.sizes[axis] if bound is None else min(self.sizes[axis], bound)
        return result

    def _default_inner_tile_domain(self, axis: str, bound: int | None = None) -> tuple[int, ...]:
        size = self.sizes[axis]
        limit = size if bound is None else min(size, bound)
        max_choice = max(self.target.tile_choices)
        is_pow2 = size & (size - 1) == 0
        if (
            (not self.target.power_of_two_tiles or is_pow2)
            and size <= max_choice
            and size <= limit
        ):
            return (size,)
        if self.target.power_of_two_tiles:
            choices = tuple(
                sorted(
                    {
                        t
                        for t in self.target.tile_choices
                        if t & (t - 1) == 0 and t <= limit
                    }
                )
            )
            if not choices:
                p2 = 1 << (limit.bit_length() - 1)
                return (p2,)
            return choices
        return tuple(sorted({min(limit, t) for t in self.target.tile_choices} | {limit}))

    def candidates(self, *, backward=False, max_candidates=1_000_000, parameter_domains=None):
        """Search independent forward/backward tiles with a deterministic budget.

        Prefix-free training explores the Cartesian product of stage tile grids.
        Cyclic diagonals visit every forward and backward shape before moving
        to the next pairing, retaining stage and topology diversity under a cap.
        Prefix checkpoint schedules retain their shared chunk layout.
        Explicit backward domains replace the corresponding default domains.
        """
        if set(self.sizes) != set(self.program.spec.axes):
            raise ValueError("candidate enumeration requires every problem size")
        if max_candidates <= 0:
            raise ValueError("max_candidates must be positive")
        parameter_domains = dict(self.target.extra_parameter_domains) | dict(parameter_domains or {})
        if any(not values or any(type(v) is not int or v <= 0 for v in values)
               for values in parameter_domains.values()):
            raise ValueError("parameter domains must contain positive integers")
        axes = (*self.program.spec.batch_axes, *self.program.spec.fold_axes)
        fwd_inner = self.forward_tilable_inner_axes
        fwd_cf_inner = self.forward_chunked_frontier_inner_axes
        fwd_cf_only_inner = tuple(a for a in fwd_cf_inner if a not in fwd_inner)
        bwd_inner = self.backward_tilable_inner_axes
        fwd_axes = (*axes, *fwd_inner)
        bwd_axes = (*axes, *bwd_inner)
        domains = []
        bounds = self.tile_domain_bounds()
        for axis in axes:
            size = self.sizes[axis]
            if self.target.power_of_two_tiles:
                values = tuple(t for t in self.target.tile_choices if t & (t - 1) == 0)
                values = tuple(sorted({1} | {t for t in values if t <= size}))
            else:
                values = tuple(sorted({min(size, t) for t in self.target.tile_choices} | {size}))
            values = parameter_domains.pop(f"tile.{axis}", values)
            domains.append(tuple(v for v in values if v <= bounds[axis]))
        for axis in fwd_inner:
            default_vals = self._default_inner_tile_domain(axis, bounds.get(axis))
            values = parameter_domains.pop(f"tile.{axis}", default_vals)
            domains.append(tuple(v for v in values if v <= bounds.get(axis, self.sizes[axis])))
        families = [f for f in self.schedule_space.forward
                    if f.name in self.target.forward_families
                    and (not backward or not self.program.requires_prefix or f.name == "partial_scan_checkpoints")]
        allowed_domains = ({"partition_count", "loop_programs"}
                           | {f"backward_tile.{a}" for a in bwd_axes}
                           | {f"embed_tile.{a}" for a in self.program.spec.batch_axes}
                           | set(self.target.extra_parameter_domains))
        if self.supports_chunked_frontier:
            allowed_domains |= {"backward_frontier"} | {f"chunk.{a}" for a in axes}
        if self.supports_forward_chunked_frontier:
            allowed_domains |= (
                {"forward_frontier"}
                | {f"forward_chunk.{a}" for a in axes}
                | {f"tile.{a}" for a in fwd_cf_only_inner}
            )
        if set(parameter_domains) - allowed_domains:
            raise ValueError(f"unknown parameter domains: {sorted(set(parameter_domains) - allowed_domains)}")
        explicit_fwd_frontier = parameter_domains.pop("forward_frontier", None)
        explicit_fwd_chunks = {
            a: parameter_domains.pop(f"forward_chunk.{a}")
            for a in axes
            if f"forward_chunk.{a}" in parameter_domains
        }
        explicit_fwd_cf_tiles = {
            a: parameter_domains.pop(f"tile.{a}")
            for a in fwd_cf_only_inner
            if f"tile.{a}" in parameter_domains
        }
        if self.supports_forward_chunked_frontier:
            if explicit_fwd_frontier is not None:
                fwd_frontier_modes = tuple(explicit_fwd_frontier)
            elif explicit_fwd_chunks or explicit_fwd_cf_tiles:
                fwd_frontier_modes = (2,)
            elif not backward:
                fwd_frontier_modes = (1, 2)
            else:
                fwd_frontier_modes = (1,)
        else:
            fwd_frontier_modes = (
                tuple(explicit_fwd_frontier) if explicit_fwd_frontier is not None else (1,)
            )
        explicit_frontier = parameter_domains.pop("backward_frontier", None)
        explicit_chunks = {
            a: parameter_domains.pop(f"chunk.{a}")
            for a in axes
            if f"chunk.{a}" in parameter_domains
        }
        if backward and self.supports_chunked_frontier:
            frontier_modes = (
                tuple(explicit_frontier)
                if explicit_frontier is not None
                else ((2,) if explicit_chunks else (1, 2))
            )
        else:
            frontier_modes = (
                tuple(explicit_frontier) if explicit_frontier is not None else (1,)
            )
        free_chunk_axes: set[str] = set()
        if 2 in frontier_modes and backward and self.supports_chunked_frontier:
            cf_plan = self.chunked_frontier_bundle(
                "map_finalize_map_vjp", self.backward_tilable_inner_axes
            )[0]
            if cf_plan.stage2_groups:
                free_chunk_axes = set(cf_plan.stage2_groups[0].grid_outer_axes)
                for grp in cf_plan.stage2_groups[1:]:
                    free_chunk_axes &= set(grp.grid_outer_axes)
        fwd_batch_set = set(self.program.spec.batch_axes)

        def default_fwd_chunk_domain(axis: str, t_val: int) -> tuple[int, ...]:
            size = self.sizes[axis]
            if axis in explicit_fwd_chunks:
                return tuple(
                    c
                    for c in explicit_fwd_chunks[axis]
                    if t_val <= c <= size and (c == size or c % t_val == 0)
                )
            if axis in fwd_batch_set and size <= 32:
                return tuple(sorted({min(t_val, size), size}))
            cands: list[int] = []
            if axis in fwd_batch_set and t_val < size:
                cands.append(t_val)
            c = max(t_val, 128)
            if c % t_val != 0:
                c = ((c + t_val - 1) // t_val) * t_val
            while c < size:
                cands.append(c)
                c *= 2
            if len(cands) > 3:
                step = max(1, len(cands) // 3)
                cands = cands[::step][:3]
            cands.append(size)
            return tuple(sorted(set(cands)))

        fwd_cf_inner_grids = [
            explicit_fwd_cf_tiles.get(a, self._default_inner_tile_domain(a))
            for a in fwd_cf_only_inner
        ]

        def default_chunk_domain(axis: str, bt_val: int) -> tuple[int, ...]:
            size = self.sizes[axis]
            if axis in explicit_chunks:
                return tuple(
                    c
                    for c in explicit_chunks[axis]
                    if bt_val <= c <= size and (c == size or c % bt_val == 0)
                )
            if axis in free_chunk_axes:
                return tuple(sorted({min(bt_val, size), size}))
            # Compact geometric ladder of power-of-two multiples of bt_val up to size.
            cands: list[int] = []
            c = max(bt_val, 128)
            if c % bt_val != 0:
                c = ((c + bt_val - 1) // bt_val) * bt_val
            while c < size:
                cands.append(c)
                c *= 2
            if len(cands) > 4:
                step = max(1, len(cands) // 4)
                cands = cands[::step][:4]
            cands.append(size)
            return tuple(sorted(set(cands)))
        backward_domains = []
        if backward and (not self.program.requires_prefix or self.target.power_of_two_tiles):
            for axis, domain in zip(axes, domains[:len(axes)], strict=True):
                backward_domains.append(tuple(parameter_domains.pop(f"backward_tile.{axis}", domain)))
            for axis in bwd_inner:
                if axis in fwd_inner:
                    default_bwd = domains[fwd_axes.index(axis)]
                else:
                    default_bwd = self._default_inner_tile_domain(axis)
                backward_domains.append(tuple(parameter_domains.pop(f"backward_tile.{axis}", default_bwd)))
        elif backward and bwd_inner:
            for axis in bwd_inner:
                parameter_domains.pop(f"backward_tile.{axis}", None)
        forward_count = math.prod(map(len, domains))
        backward_count = math.prod(map(len, backward_domains))

        def grid_value(grid, index):
            # Mixed-radix indexing avoids materializing an unbounded tile grid.
            values = []
            for domain in reversed(grid):
                index, digit = divmod(index, len(domain))
                values.append(domain[digit])
            return tuple(reversed(values))

        count = 0
        seen = set()
        # Alternating offsets cover both directions of decoupling early. With
        # equal grids the first diagonal covers every shape in both stages.
        offsets = (((j + 1) // 2 if j % 2 else -(j // 2)) for j in range(backward_count))
        pairings = ((grid_value(domains, i), grid_value(backward_domains, (i + offset) % backward_count))
                    for offset in offsets
                    for i in range(forward_count))
        explicit_partitions = (
            tuple(parameter_domains.pop("partition_count"))
            if "partition_count" in parameter_domains
            else None
        )
        for values, backward_values in pairings:
            params = {f"tile.{axis}": value for axis, value in zip(fwd_axes, values, strict=True)}
            params.update({f"backward_tile.{axis}": value
                           for axis, value in zip(bwd_axes, backward_values, strict=False)})
            for plan in families:
                if plan.name.startswith("partial"):
                    fold_ax = axes[-1]
                    fold_tiles = (
                        self.sizes[fold_ax] + params[f"tile.{fold_ax}"] - 1
                    ) // params[f"tile.{fold_ax}"]
                    max_p = min(
                        fold_tiles,
                        self.target.max_partitions or fold_tiles,
                    )
                    if explicit_partitions is not None:
                        partitions = tuple(
                            p for p in explicit_partitions if p <= max_p
                        )
                    else:
                        p_set = {1, min(max_p, self.target.workers)}
                        for cand_p in (4, 16, 64, 128):
                            if cand_p <= max_p:
                                p_set.add(cand_p)
                        if max_p <= 2 * self.target.workers:
                            p_set.add(max_p)
                        partitions = tuple(sorted(p_set))
                else:
                    partitions = (1,)
                loops = (axes[-1],) if self.program.requires_prefix or not backward else axes
                for partition in partitions:
                    if (
                        backward
                        and self.program.requires_prefix
                        and self.target.power_of_two_tiles
                    ):
                        fold_ax = axes[-1]
                        ft = params[f"tile.{fold_ax}"]
                        bt = params.get(f"backward_tile.{fold_ax}", ft)
                        if ft != bt:
                            from .ssa import AxisPartition

                            if (
                                AxisPartition(fold_ax, self.sizes[fold_ax], ft, partition).checkpoint_boundaries
                                != AxisPartition(fold_ax, self.sizes[fold_ax], bt, partition).checkpoint_boundaries
                            ):
                                continue
                    for fwd_fmode in fwd_frontier_modes:
                        if fwd_fmode == 2:
                            if plan.name != "online":
                                continue
                            fwd_chunk_grids = [
                                default_fwd_chunk_domain(a, params[f"tile.{a}"])
                                for a in axes
                            ]
                            if any(not g for g in fwd_chunk_grids) or any(
                                not g for g in fwd_cf_inner_grids
                            ):
                                continue
                            fwd_variant_list = [
                                {
                                    "forward_frontier": 2,
                                    **{
                                        f"tile.{a}": iv
                                        for a, iv in zip(
                                            fwd_cf_only_inner, inner_vals, strict=True
                                        )
                                    },
                                    **{
                                        f"forward_chunk.{a}": cv
                                        for a, cv in zip(axes, chunk_vals, strict=True)
                                    },
                                }
                                for inner_vals in cartesian_product(*fwd_cf_inner_grids)
                                for chunk_vals in cartesian_product(*fwd_chunk_grids)
                            ]
                        else:
                            fwd_variant_list = [{}]
                        for fwd_overrides in fwd_variant_list:
                            for fmode in frontier_modes:
                                if fmode == 2:
                                    chunk_grids = [
                                        default_chunk_domain(
                                            a,
                                            params.get(
                                                f"backward_tile.{a}", params[f"tile.{a}"]
                                            ),
                                        )
                                        for a in axes
                                    ]
                                    if any(not g for g in chunk_grids):
                                        continue
                                    extra_keys = tuple(parameter_domains)
                                    for extra_values in cartesian_product(
                                        *parameter_domains.values()
                                    ):
                                        overrides = dict(
                                            zip(extra_keys, extra_values, strict=True)
                                        )
                                        if (
                                            fwd_fmode == 2
                                            and overrides.get("fold_mode") == 1
                                        ):
                                            continue
                                        for chunk_vals in cartesian_product(
                                            *chunk_grids
                                        ):
                                            c_overrides = {
                                                "backward_frontier": 2,
                                                **{
                                                    f"chunk.{a}": cv
                                                    for a, cv in zip(
                                                        axes, chunk_vals, strict=True
                                                    )
                                                },
                                            }
                                            candidate = self.canonical_candidate(
                                                ScheduleCandidate(
                                                    plan.name,
                                                    tuple(
                                                        sorted(
                                                            (
                                                                params
                                                                | {
                                                                    "partition_count": partition
                                                                }
                                                                | overrides
                                                                | fwd_overrides
                                                                | c_overrides
                                                            ).items()
                                                        )
                                                    ),
                                                    backward,
                                                    axes[-1],
                                                )
                                            )
                                            if candidate.key in seen:
                                                continue
                                            seen.add(candidate.key)
                                            if count >= max_candidates:
                                                return
                                            count += 1
                                            yield candidate
                                    continue
                                for loop in loops:
                                    extra_domains = parameter_domains | (
                                        {
                                            "loop_programs": (
                                                1,
                                                min(
                                                    self.target.workers,
                                                    self.sizes[loop],
                                                ),
                                            )
                                        }
                                        if backward
                                        and not self.program.requires_prefix
                                        and "loop_programs" not in parameter_domains
                                        else {}
                                    )
                                    keys = tuple(extra_domains)
                                    for extra_values in cartesian_product(
                                        *extra_domains.values()
                                    ):
                                        overrides = dict(
                                            zip(keys, extra_values, strict=True)
                                        )
                                        if (
                                            fwd_fmode == 2
                                            and overrides.get("fold_mode") == 1
                                        ):
                                            continue
                                        candidate = self.canonical_candidate(
                                            ScheduleCandidate(
                                                plan.name,
                                                tuple(
                                                    sorted(
                                                        (
                                                            params
                                                            | {
                                                                "partition_count": partition
                                                            }
                                                            | overrides
                                                            | fwd_overrides
                                                        ).items()
                                                    )
                                                ),
                                                backward,
                                                loop,
                                            )
                                        )
                                        if candidate.key in seen:
                                            continue
                                        seen.add(candidate.key)
                                        if count >= max_candidates:
                                            return
                                        count += 1
                                        yield candidate

    @cached_property
    def _prepared_batches(self):
        return {}

    def sweep(self, candidates=None, *, backward=False, max_candidates=1_000_000, parameter_domains=None,
              batched=True, batch_size=4096):
        if max_candidates <= 0:
            raise ValueError("max_candidates must be positive")
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        source = self.candidates(backward=backward, max_candidates=max_candidates + 1,
                                 parameter_domains=parameter_domains) if candidates is None else candidates
        seen = set()
        estimates = []
        truncated = False
        pending, prepared = [], self._prepared_batches
        stats = {"scalar_fallback_candidates": 0, "groups": set()}
        use_batch = (batched and self.target.batch_key is not None and self.target.realization_factory is not None
                     and set(self.sizes) == set(self.program.spec.axes))
        from .batched import evaluate_candidates
        for candidate in source:
            candidate = self.canonical_candidate(candidate)
            if candidate.key not in seen and (len(estimates) + len(pending)) >= max_candidates:
                truncated = True
                break
            if candidate.key not in seen:
                seen.add(candidate.key)
                if use_batch:
                    pending.append(candidate)
                    if len(pending) >= batch_size:
                        estimates.extend(evaluate_candidates(self, pending, prepared, stats))
                        pending.clear()
                else:
                    estimates.append(self.evaluate(candidate))
        if pending:
            estimates.extend(evaluate_candidates(self, pending, prepared, stats))
        return AnalyticalSweep(tuple(estimates), truncated, self.target.model_metadata,
            {"mode": "batched" if use_batch else "scalar", "structural_groups": len(stats["groups"]),
             "batch_size": batch_size, "scalar_fallback_candidates": stats["scalar_fallback_candidates"]})
