"""Analytical planning, candidate ranking, and empirical tuning for ScanFoldOperator."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import itertools
import math
from numbers import Real
from typing import Any

from cutilereduce.compiler.scan_fold import ScanFoldOperator, ScanFoldProgram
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
    FoldStage,
    MapFoldStage,
    MapScanStage,
    MapStage,
    PrimitivePlan,
    PrimitiveStage,
    ScanStage,
)
from cutilereduce.planning.scan import _power_of_two_domain
from cutilereduce.planning.scheduled import ScheduledAxis


@dataclass(frozen=True)
class ScanFoldCandidate:
    """Tile schedule ``(tile.<batch>, tile.<fold>, tile.<scan>)`` for a Scan-Fold."""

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
class ScanFoldEstimate:
    candidate: ScanFoldCandidate
    cost: ScheduleCost | None
    accepted: bool
    rejection_reasons: tuple[str, ...]
    plan: PrimitivePlan | None = None


@dataclass(frozen=True)
class ScanFoldAnalysisReport:
    operator: ScanFoldOperator[Any, Any, Any, Any, Any, Any, Any]
    program: ScanFoldProgram
    sizes: tuple[tuple[str, int], ...]
    backend: Any
    hardware: Any
    estimates: tuple[ScanFoldEstimate, ...]
    selected: ScanFoldCandidate | None


@dataclass(frozen=True)
class ScanFoldTuningMeasurement:
    candidate: ScanFoldCandidate
    estimated_seconds: float | None
    seconds: float | None
    failure: str | None = None


@dataclass(frozen=True)
class ScanFoldTuningResult:
    report: ScanFoldAnalysisReport
    selected: ScanFoldCandidate | None
    measurements: tuple[ScanFoldTuningMeasurement, ...]
    compiled: Any = None


def canonical_scan_fold_candidate(
    program: ScanFoldProgram,
    sizes: Mapping[str, int],
    candidate: ScanFoldCandidate,
) -> ScanFoldCandidate:
    del sizes
    axes = (*program.spec.batch_axes, program.spec.fold_axis, program.spec.scan_axis)
    p = dict(candidate.parameters)
    unknown = set(p) - {f"tile.{a}" for a in axes}
    if unknown:
        raise ValueError(f"unknown scan-fold schedule parameters: {sorted(unknown)}")
    resolved: dict[str, int] = {}
    for a in axes:
        key = f"tile.{a}"
        if key not in p:
            raise ValueError(f"scan-fold candidate is missing {key!r}")
        val = int(p[key])
        if val <= 0:
            raise ValueError(f"{key} must be positive, got {val}")
        resolved[key] = val
    return ScanFoldCandidate(tuple(sorted(resolved.items())), candidate.backward)


def build_scan_fold_primitive_plan(
    program: ScanFoldProgram,
    sizes: Mapping[str, int],
    candidate: ScanFoldCandidate,
) -> PrimitivePlan:
    """Lower a ScanFoldCandidate into the canonical 5-primitive stage DAG."""
    tiles = candidate.tile_map()
    fold_axis = program.spec.fold_axis
    scan_axis = program.spec.scan_axis
    n_ext = int(sizes[fold_axis])
    r_ext = int(sizes[scan_axis])
    c_n = math.ceil(n_ext / tiles[fold_axis])
    c_r = math.ceil(r_ext / tiles[scan_axis])

    batch_sched = tuple(
        ScheduledAxis(a, tiles[a], int(sizes[a])) for a in program.spec.batch_axes
    )
    fold_sched = ScheduledAxis(fold_axis, tiles[fold_axis], n_ext)
    scan_sched = ScheduledAxis(scan_axis, tiles[scan_axis], r_ext)
    scan_batch_sched = (*batch_sched, fold_sched)
    fold_batch_sched = (*batch_sched, scan_sched)

    stages: list[PrimitiveStage] = []
    if c_r > 1:
        stages.extend(
            (
                MapFoldStage(
                    name="scan_partial_fold",
                    region="scan_map_fold",
                    batch_axes=scan_batch_sched,
                    fold_axis=scan_sched,
                    mode=FoldMode.FULL,
                    partitions=c_r,
                    partitioned=True,
                    direction="forward",
                ),
                ScanStage(
                    name="scan_partials",
                    region="scan_execution_combine",
                    batch_axes=scan_batch_sched,
                    fold_axis=scan_sched,
                    partitions=c_r,
                    save_checkpoints=True,
                    direction="forward",
                    reverse=False,
                ),
            )
        )
    stages.append(
        MapScanStage(
            name="scan_fold_inner",
            region="scan_fold_inner_project" if c_n == 1 else "scan_fold_inner",
            batch_axes=scan_batch_sched,
            scan_axis=scan_sched,
            partitions=c_r,
            direction="forward",
        )
    )
    if c_n > 1:
        stages.append(
            FoldStage(
                name="fold_partials_project",
                region="fold_execution_combine",
                batch_axes=fold_batch_sched,
                fold_axis=fold_sched,
                partitions=c_n,
                direction="forward",
            )
        )

    if candidate.backward:
        stages.append(
            MapStage(
                name="embed_fold_vjp",
                region="embed_fold_vjp",
                axes=fold_batch_sched,
                direction="backward",
                scope_name="embed_fold_owner",
            )
        )
        if c_r > 1:
            stages.extend(
                (
                    MapFoldStage(
                        name="embed_scan_fold_partials",
                        region="embed_scan_fold_partials",
                        batch_axes=scan_batch_sched,
                        fold_axis=scan_sched,
                        mode=FoldMode.FULL,
                        partitions=c_r,
                        partitioned=True,
                        direction="backward",
                    ),
                    ScanStage(
                        name="suffix_scan_partials",
                        region="scan_accumulator_combine",
                        batch_axes=scan_batch_sched,
                        fold_axis=scan_sched,
                        partitions=c_r,
                        save_checkpoints=True,
                        direction="backward",
                        reverse=True,
                    ),
                )
            )
        stages.append(
            MapScanStage(
                name="finalize_scan_fold_vjp",
                region="finalize_scan_fold_vjp",
                batch_axes=scan_batch_sched,
                scan_axis=scan_sched,
                partitions=c_r,
                direction="backward",
            )
        )

    return PrimitivePlan(
        stages=tuple(stages),
        sizes=tuple(sorted((k, int(v)) for k, v in sizes.items())),
        convention="fused dual-LGP scan-fold (SRAM wide state)",
    )


def _numeric_bytes(value: Any) -> float | None:
    if isinstance(value, Real):
        return float(value)
    if isinstance(value, sym.Expr) and not value.free_symbols:
        return float(value)
    return None


def evaluate_scan_fold_candidate(
    program: ScanFoldProgram,
    target: BackendModel,
    sizes: Mapping[str, int],
    candidate: ScanFoldCandidate,
) -> ScanFoldEstimate:
    """Analytically cost and SMEM-check a ScanFoldCandidate against target hardware."""
    candidate = canonical_scan_fold_candidate(program, sizes, candidate)
    tiles = candidate.tile_map()
    if target.power_of_two_tiles:
        for axis, t in tiles.items():
            if t & (t - 1) != 0:
                return ScanFoldEstimate(
                    candidate,
                    None,
                    False,
                    (f"tile.{axis}={t} is not a power of two",),
                )

    plan = build_scan_fold_primitive_plan(program, sizes, candidate)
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
    fold_axis = program.spec.fold_axis
    scan_axis = program.spec.scan_axis
    c_n = math.ceil(full_sizes[fold_axis] / tiles[fold_axis])
    c_r = math.ceil(full_sizes[scan_axis] / tiles[scan_axis])
    grid_b = math.prod(math.ceil(full_sizes[a] / tiles[a]) for a in batch_axes)
    grid_bn = grid_b * c_n
    grid_br = grid_b * c_r
    grid_bnr = grid_b * c_n * c_r

    stage_costs: list[StageCost] = []
    rejections: list[str] = []
    local_limit = (
        target.max_resident_bytes
        or target.model_metadata.get("smem_per_sm")
        or target.hardware_identity.get("smem_per_sm")
    )
    saved_bytes: Any = 0
    aux_bytes: Any = 0

    for stage in plan.stages:
        if isinstance(stage, ScanStage):
            comb = bound(stage.region, tile_dims)
            carrier_tile = sum(v for _, v in comb.result_bytes)
            carrier_full = sum(v for _, v in bound(stage.region, full_sizes).result_bytes)
            count = max(1, c_r)
            reads = carrier_full * c_r
            writes = carrier_full * c_r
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
                grid_bn,
                count,
                (RegionInvocation(stage.region, comb, count, grid_bn),),
            )
            stage_costs.append(est)
            if stage.direction == "forward":
                saved_bytes = saved_bytes + writes
            else:
                aux_bytes = aux_bytes + writes
        elif isinstance(stage, FoldStage):
            comb = bound(stage.region, tile_dims)
            carrier_tile = sum(v for _, v in comb.result_bytes)
            carrier_full = sum(v for _, v in bound(stage.region, full_sizes).result_bytes)
            count = max(1, c_n)
            reads = carrier_full * c_n
            writes = carrier_full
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
                grid_br,
                count,
                (RegionInvocation(stage.region, comb, count, grid_br),),
            )
            stage_costs.append(est)
            saved_bytes = saved_bytes + carrier_full
        elif isinstance(stage, MapStage):
            reg_tile = bound(stage.region, tile_dims)
            reads = sum(v for _, v in reg_tile.argument_bytes) * grid_br
            writes = sum(v for _, v in reg_tile.result_bytes) * grid_br
            resident = reg_tile.live_bytes_upper_bound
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
                reg_tile.work.scale(grid_br),
                reads,
                writes,
                0,
                resident,
                writes,
                grid_br,
                1,
                (RegionInvocation(stage.region, reg_tile, 1, grid_br),),
            )
            stage_costs.append(est)
            aux_bytes = aux_bytes + writes
        else:
            reg_tile = bound(stage.region, tile_dims)
            reads = sum(v for _, v in reg_tile.argument_bytes) * grid_bnr
            writes = sum(v for _, v in reg_tile.result_bytes) * grid_bnr
            resident = reg_tile.live_bytes_upper_bound
            if isinstance(stage, MapScanStage) or stage.name == "embed_scan_fold_partials":
                # Masked-where intra-tile scan materializes broadcast temporaries
                # alongside scanned tiles inside the loop.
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
                reg_tile.work.scale(grid_bnr),
                reads,
                writes,
                0,
                resident,
                writes,
                grid_bnr,
                1,
                (RegionInvocation(stage.region, reg_tile, 1, grid_bnr),),
            )
            stage_costs.append(est)
            if stage.name in {"scan_partial_fold", "embed_scan_fold_partials"}:
                aux_bytes = aux_bytes + writes
            elif stage.name == "scan_fold_inner" and c_n == 1:
                fe_full = sum(
                    v
                    for k, v in bound("scan_fold_inner", full_sizes).result_bytes
                    if k.startswith("fold_execution.")
                )
                saved_bytes = saved_bytes + fe_full

    if rejections:
        return ScanFoldEstimate(candidate, None, False, tuple(rejections), plan)

    cost = ScheduleCost(
        stages=tuple(stage_costs),
        auxiliary_peak_bytes=aux_bytes,
        saved_bytes=saved_bytes,
        convention=plan.convention,
    )
    return ScanFoldEstimate(candidate, cost, True, (), plan)


def enumerate_scan_fold_candidates(
    program: ScanFoldProgram,
    target: BackendModel,
    sizes: Mapping[str, int],
    *,
    backward: bool,
    parameter_domains: Mapping[str, Any] | None = None,
    max_candidates: int = 256,
) -> list[ScanFoldCandidate]:
    """Generate legal power-of-two ``(tile.b, tile.n, tile.r)`` candidates."""
    del target
    domains = dict(parameter_domains or {})
    batch_axes = program.spec.batch_axes
    fold_axis = program.spec.fold_axis
    scan_axis = program.spec.scan_axis
    axes = (*batch_axes, fold_axis, scan_axis)
    axis_grids: list[tuple[int, ...]] = []
    for axis in axes:
        key = f"tile.{axis}"
        if key in domains:
            axis_grids.append(tuple(int(v) for v in domains[key]))
        elif axis == scan_axis:
            r_ext = int(sizes[axis])
            min_r = 16 if r_ext >= 16 else 1
            axis_grids.append(_power_of_two_domain(r_ext, min_tile=min_r, max_tile=64))
        elif axis == fold_axis:
            n_ext = int(sizes[axis])
            axis_grids.append(_power_of_two_domain(n_ext, min_tile=1, max_tile=32))
        else:
            b_ext = int(sizes[axis])
            axis_grids.append(_power_of_two_domain(b_ext, min_tile=1, max_tile=8))

    candidates: list[ScanFoldCandidate] = []
    for combo in itertools.product(*axis_grids):
        params = tuple(
            sorted((f"tile.{a}", v) for a, v in zip(axes, combo, strict=True))
        )
        candidates.append(ScanFoldCandidate(params, backward=backward))
        if len(candidates) >= max_candidates:
            break
    return candidates


def _numeric_seconds(value: Any) -> float:
    if isinstance(value, sym.Expr):
        raise ValueError(
            "scan-fold ranking requires bound numeric hardware rates; "
            "pass throughput rates to the hardware target or supply an explicit candidate="
        )
    return float(value)


def analyze_scan_fold(
    operator: ScanFoldOperator[Any, Any, Any, Any, Any, Any, Any],
    sizes: Mapping[str, int],
    *,
    backend: Any,
    hardware: Any,
    backward: bool = False,
    max_candidates: int = 256,
    parameter_domains: Mapping[str, Any] | None = None,
    candidates: list[ScanFoldCandidate] | None = None,
    precision: Any = None,
    require_bound_rates: bool = True,
) -> ScanFoldAnalysisReport:
    """Analyze and rank tile schedules for a ScanFoldOperator."""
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
        else enumerate_scan_fold_candidates(
            program,
            target,
            sizes,
            backward=backward,
            parameter_domains=parameter_domains,
            max_candidates=max_candidates,
        )
    )
    estimates = [
        evaluate_scan_fold_candidate(program, target, sizes, c) for c in cand_list
    ]
    accepted = [e for e in estimates if e.accepted and e.cost is not None]
    if require_bound_rates:
        accepted.sort(key=lambda e: _numeric_seconds(e.cost.estimated_seconds))
        rejected = [e for e in estimates if not e.accepted]
        ordered = tuple((*accepted, *rejected))
    else:
        ordered = tuple(estimates)
    selected = accepted[0].candidate if accepted else None
    return ScanFoldAnalysisReport(
        operator=operator,
        program=program,
        sizes=tuple(sorted((k, int(v)) for k, v in sizes.items())),
        backend=backend,
        hardware=hardware,
        estimates=ordered,
        selected=selected,
    )


def compile_scan_fold(
    operator: ScanFoldOperator[Any, Any, Any, Any, Any, Any, Any],
    sizes: Mapping[str, int],
    *,
    backend: Any,
    hardware: Any,
    backward: bool = False,
    candidate: ScanFoldCandidate | None = None,
    max_candidates: int = 256,
    parameter_domains: Mapping[str, Any] | None = None,
    precision: Any = None,
):
    """Select and compile a ScanFoldOperator into a runnable GPU callable."""
    if candidate is not None and candidate.backward != backward:
        raise ValueError("candidate direction does not match requested workload")
    report = analyze_scan_fold(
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
        raise RuntimeError(f"no valid scan-fold schedule found: {reasons}")
    chosen = canonical_scan_fold_candidate(report.program, sizes, chosen)
    return backend.compile_scan_fold(report.program, dict(sizes), chosen)


def tune_scan_fold(
    operator: ScanFoldOperator[Any, Any, Any, Any, Any, Any, Any],
    sizes: Mapping[str, int],
    inputs: tuple[Any, ...],
    *,
    backend: Any,
    hardware: Any,
    reference: Any,
    backward: bool = False,
    candidate_count: int = 6,
    max_candidates: int = 256,
    parameter_domains: Mapping[str, Any] | None = None,
    candidates: list[ScanFoldCandidate] | None = None,
    warmup: int = 3,
    iterations: int = 20,
    rtol: float = 1e-4,
    atol: float = 1e-5,
    precision: Any = None,
) -> ScanFoldTuningResult:
    """Rank scan-fold schedules analytically, validate on GPU, and pick the fastest."""
    import torch

    report = analyze_scan_fold(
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
        return ScanFoldTuningResult(report, None, (), None)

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
            torch.randn(t.shape, dtype=t.dtype, device=t.device, generator=g)
            for t in ref_out_tuple
        )
        loss = sum(
            (o * c).sum() for o, c in zip(ref_out_tuple, cotangents, strict=True)
        )
        diff_refs = tuple(t for t in ref_inputs if t.requires_grad)
        ref_grads = torch.autograd.grad(loss, diff_refs, create_graph=False)

    measurements: list[ScanFoldTuningMeasurement] = []
    best_compiled = None
    best_cand: ScanFoldCandidate | None = None
    best_seconds = float("inf")

    for est in shortlist:
        est_sec = _numeric_seconds(est.cost.estimated_seconds) if est.cost else None
        try:
            compiled = backend.compile_scan_fold(
                report.program, dict(sizes), est.candidate
            )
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

            bench_inputs = tuple(t.detach() for t in inputs)
            for _ in range(warmup):
                _, ckpt_s, saved_f = compiled.forward_values(bench_inputs)
                if backward:
                    compiled.backward_values(bench_inputs, ckpt_s, saved_f, cotangents)
            torch.cuda.synchronize()
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(iterations):
                _, ckpt_s, saved_f = compiled.forward_values(bench_inputs)
                if backward:
                    compiled.backward_values(bench_inputs, ckpt_s, saved_f, cotangents)
            end.record()
            torch.cuda.synchronize()
            elapsed_s = (start.elapsed_time(end) * 1e-3) / max(1, iterations)
            measurements.append(
                ScanFoldTuningMeasurement(est.candidate, est_sec, elapsed_s, None)
            )
            if elapsed_s < best_seconds:
                best_seconds = elapsed_s
                best_cand = est.candidate
                best_compiled = compiled
        except Exception as exc:
            measurements.append(
                ScanFoldTuningMeasurement(
                    est.candidate, est_sec, None, f"{type(exc).__name__}: {exc}"
                )
            )

    measurements.sort(
        key=lambda m: (
            m.seconds is None,
            m.seconds if m.seconds is not None else float("inf"),
        )
    )
    return ScanFoldTuningResult(
        report=report,
        selected=best_cand,
        measurements=tuple(measurements),
        compiled=best_compiled,
    )


__all__ = [
    "ScanFoldAnalysisReport",
    "ScanFoldCandidate",
    "ScanFoldEstimate",
    "ScanFoldTuningMeasurement",
    "ScanFoldTuningResult",
    "analyze_scan_fold",
    "build_scan_fold_primitive_plan",
    "canonical_scan_fold_candidate",
    "compile_scan_fold",
    "enumerate_scan_fold_candidates",
    "evaluate_scan_fold_candidate",
    "tune_scan_fold",
]
