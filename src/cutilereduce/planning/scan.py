"""Analytical planning, candidate ranking, and empirical tuning for ScanOperator."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import itertools
import math
from numbers import Real
from typing import Any

from cutilereduce.compiler.scan import ScanOperator, ScanProgram
from cutilereduce.core import symbolic as sym
from cutilereduce.ir.cost import RegionCost, analyze_region
from cutilereduce.planning.analysis import (
    BackendModel,
    RegionInvocation,
    ScheduleCost,
    StageCost,
    estimate_execution_stage,
)
from cutilereduce.planning.primitives import (
    FoldMode,
    MapFoldStage,
    MapScanStage,
    PrimitivePlan,
    PrimitiveStage,
    ScanStage,
)
from cutilereduce.planning.scheduled import ScheduledAxis


@dataclass(frozen=True)
class ScanCandidate:
    """Tile schedule for a chunk-checkpointed associative scan."""

    parameters: tuple[tuple[str, int], ...]
    backward: bool = False

    def tile_map(self) -> dict[str, int]:
        return {
            k.removeprefix("tile."): v
            for k, v in self.parameters
            if k.startswith("tile.")
        }

    @property
    def key(self) -> tuple[Any, ...]:
        return (self.parameters, self.backward)


@dataclass(frozen=True)
class ScanEstimate:
    candidate: ScanCandidate
    cost: ScheduleCost | None
    accepted: bool
    rejection_reasons: tuple[str, ...]
    plan: PrimitivePlan | None = None


@dataclass(frozen=True)
class ScanAnalysisReport:
    operator: ScanOperator[Any, Any, Any, Any]
    program: ScanProgram
    sizes: tuple[tuple[str, int], ...]
    backend: Any
    hardware: Any
    estimates: tuple[ScanEstimate, ...]
    selected: ScanCandidate | None


@dataclass(frozen=True)
class ScanTuningMeasurement:
    candidate: ScanCandidate
    estimated_seconds: float | None
    seconds: float | None
    failure: str | None = None


@dataclass(frozen=True)
class ScanTuningResult:
    report: ScanAnalysisReport
    selected: ScanCandidate | None
    measurements: tuple[ScanTuningMeasurement, ...]
    compiled: Any = None


def _next_pow2(n: int) -> int:
    if n <= 1:
        return 1
    return 1 << (n - 1).bit_length()


def _power_of_two_domain(extent: int, *, min_tile: int = 1, max_tile: int = 128) -> tuple[int, ...]:
    cap = min(max_tile, _next_pow2(extent))
    vals: list[int] = []
    t = max(1, min_tile)
    while t <= cap:
        vals.append(t)
        t *= 2
    if not vals:
        vals.append(cap)
    return tuple(vals)


def canonical_scan_candidate(
    program: ScanProgram,
    sizes: Mapping[str, int],
    candidate: ScanCandidate,
) -> ScanCandidate:
    axes = (*program.spec.batch_axes, program.spec.scan_axis)
    p = dict(candidate.parameters)
    unknown = set(p) - {f"tile.{a}" for a in axes}
    if unknown:
        raise ValueError(f"unknown scan schedule parameters: {sorted(unknown)}")
    resolved: dict[str, int] = {}
    for a in axes:
        key = f"tile.{a}"
        if key not in p:
            raise ValueError(f"scan candidate is missing {key!r}")
        val = int(p[key])
        if val <= 0:
            raise ValueError(f"{key} must be positive, got {val}")
        resolved[key] = val
    return ScanCandidate(tuple(sorted(resolved.items())), candidate.backward)


def build_scan_primitive_plan(
    program: ScanProgram,
    sizes: Mapping[str, int],
    candidate: ScanCandidate,
) -> PrimitivePlan:
    """Lower a ScanCandidate into the canonical 5-primitive stage DAG."""
    tiles = candidate.tile_map()
    scan_axis = program.spec.scan_axis
    r_extent = int(sizes[scan_axis])
    r_tile = tiles[scan_axis]
    chunk_count = math.ceil(r_extent / r_tile)
    batch_sched = tuple(
        ScheduledAxis(a, tiles[a], int(sizes[a])) for a in program.spec.batch_axes
    )
    scan_sched = ScheduledAxis(scan_axis, r_tile, r_extent)

    stages: list[PrimitiveStage] = []
    if chunk_count == 1:
        stages.append(
            MapScanStage(
                name="scan_project",
                region="map_scan_project",
                batch_axes=batch_sched,
                scan_axis=scan_sched,
                partitions=1,
                direction="forward",
            )
        )
        if candidate.backward:
            stages.append(
                MapScanStage(
                    name="finalize_scan_vjp",
                    region="finalize_scan_vjp",
                    batch_axes=batch_sched,
                    scan_axis=scan_sched,
                    partitions=1,
                    direction="backward",
                )
            )
    else:
        stages.extend(
            (
                MapFoldStage(
                    name="partial_map_fold",
                    region="map_fold",
                    batch_axes=batch_sched,
                    fold_axis=scan_sched,
                    mode=FoldMode.FULL,
                    partitions=chunk_count,
                    partitioned=True,
                    direction="forward",
                ),
                ScanStage(
                    name="scan_partials",
                    region="execution_combine",
                    batch_axes=batch_sched,
                    fold_axis=scan_sched,
                    partitions=chunk_count,
                    save_checkpoints=True,
                    direction="forward",
                    reverse=False,
                ),
                MapScanStage(
                    name="scan_project",
                    region="map_scan_project",
                    batch_axes=batch_sched,
                    scan_axis=scan_sched,
                    partitions=chunk_count,
                    direction="forward",
                ),
            )
        )
        if candidate.backward:
            stages.extend(
                (
                    MapFoldStage(
                        name="embed_suffix_partials",
                        region="embed_scan_fold",
                        batch_axes=batch_sched,
                        fold_axis=scan_sched,
                        mode=FoldMode.FULL,
                        partitions=chunk_count,
                        partitioned=True,
                        direction="backward",
                    ),
                    ScanStage(
                        name="suffix_scan_partials",
                        region="accumulator_combine",
                        batch_axes=batch_sched,
                        fold_axis=scan_sched,
                        partitions=chunk_count,
                        save_checkpoints=True,
                        direction="backward",
                        reverse=True,
                    ),
                    MapScanStage(
                        name="finalize_scan_vjp",
                        region="finalize_scan_vjp",
                        batch_axes=batch_sched,
                        scan_axis=scan_sched,
                        partitions=chunk_count,
                        direction="backward",
                    ),
                )
            )

    return PrimitivePlan(
        stages=tuple(stages),
        sizes=tuple(sorted((k, int(v)) for k, v in sizes.items())),
        convention="chunk-checkpointed LGP scan",
    )


def _numeric_bytes(value: Any) -> float | None:
    if isinstance(value, Real):
        return float(value)
    if isinstance(value, sym.Expr) and not value.free_symbols:
        return float(value)
    return None


def evaluate_scan_candidate(
    program: ScanProgram,
    target: BackendModel,
    sizes: Mapping[str, int],
    candidate: ScanCandidate,
) -> ScanEstimate:
    """Analytically cost and capacity-check a ScanCandidate against target hardware."""
    candidate = canonical_scan_candidate(program, sizes, candidate)
    tiles = candidate.tile_map()
    if target.power_of_two_tiles:
        for axis, t in tiles.items():
            if t & (t - 1) != 0:
                return ScanEstimate(
                    candidate,
                    None,
                    False,
                    (f"tile.{axis}={t} is not a power of two",),
                )

    plan = build_scan_primitive_plan(program, sizes, candidate)
    analyzer = target.region_analyzer or analyze_region
    region_cache: dict[str, RegionCost] = {}

    def bound(region_name: str, dims: dict[str, int]):
        if region_name not in region_cache:
            region = getattr(program, region_name)
            if target.region_transform is not None:
                region = target.region_transform(region)
            region_cache[region_name] = analyzer(region)
        return region_cache[region_name].subs(dims)

    full_sizes = {k: int(v) for k, v in sizes.items()}
    tile_dims = full_sizes | tiles
    batch_axes = program.spec.batch_axes
    scan_axis = program.spec.scan_axis
    chunk_count = math.ceil(full_sizes[scan_axis] / tiles[scan_axis])
    batch_programs = math.prod(
        math.ceil(full_sizes[a] / tiles[a]) for a in batch_axes
    )
    chunk_programs = batch_programs * chunk_count

    stage_costs: list[StageCost] = []
    rejections: list[str] = []
    local_limit = (
        target.max_resident_bytes
        or target.model_metadata.get("smem_per_sm")
        or target.hardware_identity.get("smem_per_sm")
    )
    checkpoint_bytes: Any = 0
    partial_bytes: Any = 0

    for stage in plan.stages:
        if isinstance(stage, ScanStage):
            comb = bound(stage.region, tile_dims)
            carrier_tile = sum(v for _, v in comb.result_bytes)
            carrier_full = sum(v for _, v in bound(stage.region, full_sizes).result_bytes)
            count = max(1, chunk_count)
            reads = carrier_full * chunk_count
            writes = carrier_full * chunk_count
            resident = comb.live_bytes_upper_bound + 2 * carrier_tile
            res_val = _numeric_bytes(resident)
            if isinstance(local_limit, (int, float)) and res_val is not None:
                if res_val > local_limit:
                    rejections.append(
                        f"{stage.name} resident bytes {res_val:.0f} exceed local memory {local_limit}"
                    )
            est = estimate_execution_stage(
                target,
                stage.name,
                stage.direction,
                comb.work.scale(count),
                reads,
                writes,
                0,
                resident,
                writes,
                batch_programs,
                count,
                (RegionInvocation(stage.region, comb, count, batch_programs),),
            )
            stage_costs.append(est)
            if stage.direction == "forward":
                checkpoint_bytes = checkpoint_bytes + writes
            else:
                partial_bytes = partial_bytes + writes
        else:
            reg_tile = bound(stage.region, tile_dims)
            reads = sum(v for _, v in reg_tile.argument_bytes) * chunk_programs
            writes = sum(v for _, v in reg_tile.result_bytes) * chunk_programs
            resident = reg_tile.live_bytes_upper_bound
            if isinstance(stage, MapScanStage):
                # Masked-where intra-tile scan materializes broadcast temporaries
                # alongside the scanned prefix/suffix tiles inside the loop.
                resident = 2 * resident
            res_val = _numeric_bytes(resident)
            if isinstance(local_limit, (int, float)) and res_val is not None:
                if res_val > local_limit:
                    rejections.append(
                        f"{stage.name} resident bytes {res_val:.0f} exceed local memory {local_limit}"
                    )
            est = estimate_execution_stage(
                target,
                stage.name,
                stage.direction,
                reg_tile.work.scale(chunk_programs),
                reads,
                writes,
                0,
                resident,
                writes,
                chunk_programs,
                1,
                (RegionInvocation(stage.region, reg_tile, 1, chunk_programs),),
            )
            stage_costs.append(est)
            if stage.name in {"partial_map_fold", "embed_suffix_partials"}:
                partial_bytes = partial_bytes + writes

    if rejections:
        return ScanEstimate(candidate, None, False, tuple(rejections), plan)

    cost = ScheduleCost(
        stages=tuple(stage_costs),
        auxiliary_peak_bytes=partial_bytes,
        saved_bytes=checkpoint_bytes,
        convention=plan.convention,
    )
    return ScanEstimate(candidate, cost, True, (), plan)


def enumerate_scan_candidates(
    program: ScanProgram,
    target: BackendModel,
    sizes: Mapping[str, int],
    *,
    backward: bool,
    parameter_domains: Mapping[str, Any] | None = None,
    max_candidates: int = 256,
) -> list[ScanCandidate]:
    """Generate legal power-of-two tile candidates for a ScanProgram."""
    domains = dict(parameter_domains or {})
    batch_axes = program.spec.batch_axes
    scan_axis = program.spec.scan_axis
    axes = (*batch_axes, scan_axis)
    axis_grids: list[tuple[int, ...]] = []
    for axis in axes:
        key = f"tile.{axis}"
        if key in domains:
            axis_grids.append(tuple(int(v) for v in domains[key]))
        elif axis == scan_axis:
            r_ext = int(sizes[axis])
            min_r = 16 if r_ext >= 16 else 1
            axis_grids.append(_power_of_two_domain(r_ext, min_tile=min_r, max_tile=64))
        else:
            b_ext = int(sizes[axis])
            axis_grids.append(_power_of_two_domain(b_ext, min_tile=1, max_tile=32))

    candidates: list[ScanCandidate] = []
    for combo in itertools.product(*axis_grids):
        params = tuple(
            sorted((f"tile.{a}", v) for a, v in zip(axes, combo, strict=True))
        )
        candidates.append(ScanCandidate(params, backward=backward))
        if len(candidates) >= max_candidates:
            break
    return candidates


def _numeric_seconds(value: Any) -> float:
    if isinstance(value, sym.Expr):
        raise ValueError(
            "scan ranking requires bound numeric hardware rates; "
            "pass throughput rates to the hardware target or supply an explicit candidate="
        )
    return float(value)


def analyze_scan(
    operator: ScanOperator[Any, Any, Any, Any],
    sizes: Mapping[str, int],
    *,
    backend: Any,
    hardware: Any,
    backward: bool = False,
    max_candidates: int = 256,
    parameter_domains: Mapping[str, Any] | None = None,
    candidates: list[ScanCandidate] | None = None,
    precision: Any = None,
    require_bound_rates: bool = True,
) -> ScanAnalysisReport:
    """Analyze and rank tile schedules for a ScanOperator."""
    program = operator.lower(backward=backward, precision=precision)
    target = backend.scan_analytical_target(hardware)
    if require_bound_rates and target.unbound_rate_names:
        raise ValueError(
            f"hardware target has unbound rate(s) {target.unbound_rate_names}; "
            "pass explicit rates or supply candidate="
        )
    cand_list = (
        list(candidates)
        if candidates is not None
        else enumerate_scan_candidates(
            program,
            target,
            sizes,
            backward=backward,
            parameter_domains=parameter_domains,
            max_candidates=max_candidates,
        )
    )
    estimates = [
        evaluate_scan_candidate(program, target, sizes, c) for c in cand_list
    ]
    accepted = [e for e in estimates if e.accepted and e.cost is not None]
    if require_bound_rates:
        accepted.sort(key=lambda e: _numeric_seconds(e.cost.estimated_seconds))
        rejected = [e for e in estimates if not e.accepted]
        ordered = tuple((*accepted, *rejected))
    else:
        ordered = tuple(estimates)
    selected = accepted[0].candidate if accepted else None
    return ScanAnalysisReport(
        operator=operator,
        program=program,
        sizes=tuple(sorted((k, int(v)) for k, v in sizes.items())),
        backend=backend,
        hardware=hardware,
        estimates=ordered,
        selected=selected,
    )


def compile_scan(
    operator: ScanOperator[Any, Any, Any, Any],
    sizes: Mapping[str, int],
    *,
    backend: Any,
    hardware: Any,
    backward: bool = False,
    candidate: ScanCandidate | None = None,
    max_candidates: int = 256,
    parameter_domains: Mapping[str, Any] | None = None,
    precision: Any = None,
):
    """Select and compile a ScanOperator into a runnable backend scan callable."""
    if candidate is not None and candidate.backward != backward:
        raise ValueError("candidate direction does not match requested workload")
    report = analyze_scan(
        operator,
        sizes,
        backend=backend,
        hardware=hardware,
        backward=backward,
        max_candidates=max_candidates,
        parameter_domains=parameter_domains,
        candidates=[candidate] if candidate is not None else None,
        precision=precision,
        require_bound_rates=candidate is None,
    )
    chosen = candidate or report.selected
    if chosen is None:
        reasons = "; ".join(
            r for e in report.estimates[:5] for r in e.rejection_reasons
        )
        raise RuntimeError(f"no valid scan schedule found: {reasons}")
    chosen = canonical_scan_candidate(report.program, sizes, chosen)
    return backend.compile_scan(report.program, dict(sizes), chosen)


def tune_scan(
    operator: ScanOperator[Any, Any, Any, Any],
    sizes: Mapping[str, int],
    inputs: tuple[Any, ...],
    *,
    backend: Any,
    hardware: Any,
    reference: Any,
    backward: bool = False,
    candidate_count: int = 8,
    max_candidates: int = 256,
    parameter_domains: Mapping[str, Any] | None = None,
    candidates: list[ScanCandidate] | None = None,
    warmup: int = 3,
    iterations: int = 20,
    rtol: float = 1e-4,
    atol: float = 1e-5,
    precision: Any = None,
) -> ScanTuningResult:
    """Rank scan schedules analytically, validate on GPU, and pick the fastest."""
    import torch

    report = analyze_scan(
        operator,
        sizes,
        backend=backend,
        hardware=hardware,
        backward=backward,
        max_candidates=max_candidates,
        parameter_domains=parameter_domains,
        candidates=candidates,
        precision=precision,
        require_bound_rates=True,
    )
    shortlist = [e for e in report.estimates if e.accepted][:candidate_count]
    if not shortlist:
        return ScanTuningResult(report, None, (), None)

    # Reference outputs and (if backward) gradients
    ref_inputs = tuple(
        t.detach().clone().requires_grad_(backward and t.is_floating_point())
        for t in inputs
    )
    ref_out = reference(*ref_inputs)
    ref_out_tuple = ref_out if isinstance(ref_out, tuple) else (ref_out,)
    cotangents: tuple[Any, ...] = ()
    ref_grads: tuple[Any, ...] = ()
    if backward:
        g = torch.Generator(device=ref_out_tuple[0].device).manual_seed(0)
        cotangents = tuple(
            torch.randn(
                t.shape, dtype=t.dtype, device=t.device, generator=g
            )
            for t in ref_out_tuple
        )
        loss = sum(
            (o * c).sum() for o, c in zip(ref_out_tuple, cotangents, strict=True)
        )
        diff_refs = tuple(t for t in ref_inputs if t.requires_grad)
        ref_grads = torch.autograd.grad(loss, diff_refs, create_graph=False)

    measurements: list[ScanTuningMeasurement] = []
    best_compiled = None
    best_cand: ScanCandidate | None = None
    best_seconds = float("inf")

    for est in shortlist:
        est_sec = _numeric_seconds(est.cost.estimated_seconds) if est.cost else None
        try:
            compiled = backend.compile_scan(report.program, dict(sizes), est.candidate)
            # Validate correctness
            test_inputs = tuple(
                t.detach().clone().requires_grad_(backward and t.is_floating_point())
                for t in inputs
            )
            out = compiled(*test_inputs)
            out_tuple = out if isinstance(out, tuple) else (out,)
            for got, exp_t in zip(out_tuple, ref_out_tuple, strict=True):
                torch.testing.assert_close(got, exp_t.detach(), rtol=rtol, atol=atol)
            if backward:
                loss = sum(
                    (o * c).sum()
                    for o, c in zip(out_tuple, cotangents, strict=True)
                )
                diff_test = tuple(t for t in test_inputs if t.requires_grad)
                got_grads = torch.autograd.grad(loss, diff_test, create_graph=False)
                for got_g, exp_g in zip(got_grads, ref_grads, strict=True):
                    torch.testing.assert_close(got_g, exp_g, rtol=rtol, atol=atol)

            # Time on GPU with CUDA events
            bench_inputs = tuple(t.detach() for t in inputs)
            for _ in range(warmup):
                _, ckpt = compiled.forward_values(bench_inputs)
                if backward:
                    compiled.backward_values(bench_inputs, ckpt, cotangents)
            torch.cuda.synchronize()
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(iterations):
                _, ckpt = compiled.forward_values(bench_inputs)
                if backward:
                    compiled.backward_values(bench_inputs, ckpt, cotangents)
            end.record()
            torch.cuda.synchronize()
            elapsed_s = (start.elapsed_time(end) * 1e-3) / max(1, iterations)
            measurements.append(
                ScanTuningMeasurement(est.candidate, est_sec, elapsed_s, None)
            )
            if elapsed_s < best_seconds:
                best_seconds = elapsed_s
                best_cand = est.candidate
                best_compiled = compiled
        except Exception as exc:
            measurements.append(
                ScanTuningMeasurement(
                    est.candidate, est_sec, None, f"{type(exc).__name__}: {exc}"
                )
            )

    measurements.sort(
        key=lambda m: (m.seconds is None, m.seconds if m.seconds is not None else float("inf"))
    )
    return ScanTuningResult(
        report=report,
        selected=best_cand,
        measurements=tuple(measurements),
        compiled=best_compiled,
    )


__all__ = [
    "ScanAnalysisReport",
    "ScanCandidate",
    "ScanEstimate",
    "ScanTuningMeasurement",
    "ScanTuningResult",
    "analyze_scan",
    "build_scan_primitive_plan",
    "canonical_scan_candidate",
    "compile_scan",
    "enumerate_scan_candidates",
    "evaluate_scan_candidate",
    "tune_scan",
]
