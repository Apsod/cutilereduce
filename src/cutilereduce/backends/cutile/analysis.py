"""Explicit cuTile capabilities and pipelined GPU analytical cost model."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import Any

from cutilereduce.core import symbolic as sym
from cutilereduce.ir.core import TensorRegion, resolve_axis_aliases
from cutilereduce.ir.cost import (
    KernelCost,
    OperationCost,
    RegionCost,
    RegionRealizationCost,
    analyze_region,
)
from cutilereduce.ir.facts import analyze_region_facts
from cutilereduce.ir.passes import realize_contraction_precision
from cutilereduce.planning.accounting import ceildiv
from cutilereduce.planning.analysis import BackendModel


DEFAULT_GPU_SMEM_PER_SM = 100 * 1024
DEFAULT_GPU_MAX_PROGRAMS_PER_SM = 4


def analyze_cutile_region(region: TensorRegion, extents=None) -> RegionCost:
    """Attach CuTile MMA contraction geometry to a target-neutral RegionCost."""
    base = analyze_region(region, extents)
    facts = analyze_region_facts(region)
    alias_names = {alias for alias, _ in region.axis_aliases}
    base_sizes = {axis: sym.Symbol(axis) for axis in region.axes if axis not in alias_names}
    base_sizes.update(extents or {})
    sizes = resolve_axis_aliases(region.axis_aliases, base_sizes)
    kernels: list[KernelCost] = []
    for contraction in facts.contractions:
        if not contraction.axes.lhs_free and not contraction.axes.rhs_free:
            # Non-MMA dot / batched_dot lowers to elementwise multiply + ct.sum.
            continue
        dims = contraction.dimensions(sizes)
        flops = contraction.flops(sizes)
        kernels.append(
            KernelCost(
                kind="mma_accumulate" if contraction.accumulated else "mma",
                work=OperationCost(contraction_flops=flops),
                read_bytes=0,
                write_bytes=0,
                allocated_bytes=0,
                working_set_bytes=0,
                elements=dims["B"] * dims["M"] * dims["N"],
                gemm_shape=(dims["B"], dims["M"], dims["N"], dims["K"]),
            )
        )
    realization = RegionRealizationCost(tuple(kernels), base.live_bytes_upper_bound)
    return replace(
        base,
        convention="CuTile MMA tile shapes; padded dense upper bounds",
        realization=realization,
    )


@dataclass(frozen=True)
class CuTileCostModel:
    """Pipelined GPU stage cost model lifted from legacy KernelStageCost + MatMulWork.

    Models Tensor Core MMA tile efficiency, SMEM-bounded residency and occupancy,
    wave quantization, and TMA/stream-vs-compute pipelining overlap. All rules use
    symbolic expressions so both scalar and batched NumPy CSE sweeps stay exact.
    """

    sm_count: int
    contraction_flops_per_second: Any
    scalar_ops_per_second: Any
    transcendental_ops_per_second: Any
    bytes_per_second: Any
    launch_seconds: Any = 0
    atomic_weight: float = 2.0
    smem_per_sm: int = DEFAULT_GPU_SMEM_PER_SM
    max_programs_per_sm: int = DEFAULT_GPU_MAX_PROGRAMS_PER_SM
    pipeline_efficiency: float = 0.85
    l2_bytes: int | None = None
    l2_bytes_per_second: Any = None

    def estimate_stage(self, stage):
        tile_mma_flops: Any = 0
        tile_eff_mma_flops: Any = 0
        mma_acc_terms: list[Any] = []
        for invocation in stage.invocations:
            realization = invocation.cost.realization
            if realization is None:
                continue
            for kernel in realization.kernels:
                if not kernel.gemm_shape:
                    continue
                _, m, n, k = kernel.gemm_shape
                eff = (
                    sym.Min(1, m * n * k / 16384)
                    * sym.Min(1, m / 16)
                    * sym.Min(1, n / 16)
                    * sym.Min(1, k / 32)
                )
                flops = kernel.work.contraction_flops
                tile_mma_flops = tile_mma_flops + flops
                tile_eff_mma_flops = tile_eff_mma_flops + flops / eff
                if kernel.kind != "mma_accumulate":
                    mma_acc_terms.append(4 * kernel.elements)

        mma_acc_bytes: Any = sym.Max(*mma_acc_terms) if mma_acc_terms else 0

        if not isinstance(tile_mma_flops, sym.Expr) and tile_mma_flops == 0:
            effective_contraction_flops = stage.work.contraction_flops
        else:
            mma_inv_eff = tile_eff_mma_flops / sym.Max(1, tile_mma_flops)
            effective_contraction_flops = stage.work.contraction_flops * mma_inv_eff

        tile_residency = (
            stage.persistent_tile_bytes + stage.streamed_tile_bytes + mma_acc_bytes
        )
        if not isinstance(tile_residency, sym.Expr) and tile_residency == 0:
            residency_bytes = stage.resident_bytes_upper_bound
        else:
            residency_bytes = tile_residency

        pipeline_bytes = stage.streamed_tile_bytes
        raw_progs_per_sm = sym.Min(
            self.max_programs_per_sm,
            sym.floor(self.smem_per_sm / sym.Max(1, residency_bytes)),
        )
        resident_progs_per_sm = sym.Max(1, raw_progs_per_sm)
        overflow_factor = sym.Min(1, self.smem_per_sm / sym.Max(1, residency_bytes))
        resident_programs = self.sm_count * resident_progs_per_sm
        tasks = sym.Max(1, stage.parallel_tasks)
        active_programs = sym.Min(tasks, resident_programs)
        active_progs_per_sm = sym.Max(
            1, sym.Min(resident_progs_per_sm, ceildiv(tasks, self.sm_count))
        )
        sm_utilization = sym.Min(1, active_programs / self.sm_count)
        waves = ceildiv(tasks, self.sm_count)
        wave_efficiency = sym.Piecewise(
            (1, tasks <= self.sm_count),
            (tasks / (waves * self.sm_count), True),
        )
        has_mma = isinstance(tile_mma_flops, sym.Expr) or tile_mma_flops != 0
        tma_tile_eff: Any = (
            1
            if has_mma
            else sym.Min(1, sym.Max(1, residency_bytes) / 8192)
        )
        effective_util = (
            sm_utilization * wave_efficiency * overflow_factor * tma_tile_eff
        )

        eff_tensor_flops = self.contraction_flops_per_second * effective_util
        eff_scalar_ops = self.scalar_ops_per_second * effective_util
        eff_transc_ops = self.transcendental_ops_per_second * effective_util
        eff_bandwidth = self.bytes_per_second * effective_util

        loop_tiles: Any = stage.serial_steps
        domain = stage.accounting_domain
        if domain is not None and len(domain.loop_axes) > 1:
            # Include serial inner-axis K-loop iterations in pipelineable loop count.
            for axis in domain.loop_axes[1:]:
                loop_tiles = loop_tiles * domain.axis(axis).span_tiles

        if not isinstance(pipeline_bytes, sym.Expr) and pipeline_bytes == 0:
            pipeline_factor: Any = 0
        else:
            spare = sym.SaturateSub(
                self.smem_per_sm, active_progs_per_sm * residency_bytes
            )
            stage_capacity = sym.Piecewise(
                (0, pipeline_bytes <= 0),
                (
                    spare
                    / sym.Max(1, active_progs_per_sm * sym.Max(1, pipeline_bytes)),
                    True,
                ),
            )
            cap = sym.Min(stage_capacity, loop_tiles)
            avg_stages = sym.Max(
                0, cap / sym.Max(1, loop_tiles) * (loop_tiles - (cap + 1) / 2)
            )
            # Min(stream_time, compute_time) below already accounts for the
            # compute-to-memory balance; avg_stages measures how many loop
            # stages fit in spare SMEM to overlap them.
            pipeline_factor = self.pipeline_efficiency * sym.Min(1, avg_stages)

        streamed_traffic = stage.streamed_read_bytes
        nonhiding_traffic = (
            sym.SaturateSub(stage.read_bytes, streamed_traffic)
            + stage.write_bytes
            + stage.atomic_bytes * self.atomic_weight
        )
        scalar = (
            stage.work.arithmetic
            + stage.work.comparisons
            + stage.work.conversions
            + stage.work.reduction_ops
            + stage.work.scan_ops
        )
        compute_time = (
            effective_contraction_flops / eff_tensor_flops
            + scalar / eff_scalar_ops
            + stage.work.transcendentals / eff_transc_ops
        )
        if self.l2_bytes is None:
            nonh_time = nonhiding_traffic / eff_bandwidth
            stream_time = streamed_traffic / eff_bandwidth
        else:
            l2_bw = (
                self.l2_bytes_per_second
                if self.l2_bytes_per_second is not None
                else 4.0 * self.bytes_per_second
            )
            eff_l2_bw = l2_bw * effective_util
            nonstream_reads = sym.SaturateSub(stage.read_bytes, streamed_traffic)
            compulsory_stream_reads = sym.Min(streamed_traffic, stage.unique_read_bytes)
            reuse_stream_reads = sym.SaturateSub(
                streamed_traffic, compulsory_stream_reads
            )
            remaining_unique_reads = sym.SaturateSub(
                stage.unique_read_bytes, compulsory_stream_reads
            )
            compulsory_nonstream_reads = sym.Min(
                nonstream_reads, remaining_unique_reads
            )
            reuse_nonstream_reads = sym.SaturateSub(
                nonstream_reads, compulsory_nonstream_reads
            )
            compulsory_writes = sym.Min(stage.write_bytes, stage.unique_write_bytes)
            reuse_writes = sym.SaturateSub(stage.write_bytes, compulsory_writes)

            # Separate lockstep streamed-tile broadcast L2 footprint from full-tensor
            # working set (RMW / non-streamed reuse) and F_chunk scratch residency.
            regular_ws = stage.unique_read_bytes + stage.unique_write_bytes
            regular_l2_hit = sym.Min(1, self.l2_bytes / sym.Max(1, regular_ws)) ** 2
            inst_stream_ws = sym.Min(
                stage.unique_read_bytes,
                active_programs * sym.Max(1, stage.streamed_tile_bytes),
            )
            stream_broadcast_l2_hit = (
                sym.Min(1, self.l2_bytes / sym.Max(1, inst_stream_ws)) ** 2
            )
            has_scratch = (
                isinstance(stage.scratch_bytes, sym.Expr) or stage.scratch_bytes > 0
            )
            if has_scratch:
                scratch_l2_hit = (
                    sym.Min(1, (0.5 * self.l2_bytes) / sym.Max(1, stage.scratch_bytes))
                    ** 2
                )
                scratch_write_part = sym.Min(reuse_writes, stage.scratch_bytes)
                regular_reuse_writes = sym.SaturateSub(reuse_writes, scratch_write_part)
                scratch_read_share = stage.scratch_bytes / sym.Max(
                    1, stage.scratch_bytes + stage.unique_read_bytes
                )
                stream_reuse_l2_hit = (
                    scratch_read_share * scratch_l2_hit
                    + (1 - scratch_read_share) * stream_broadcast_l2_hit
                )
                reuse_write_time = (
                    scratch_write_part
                    * (scratch_l2_hit / eff_l2_bw + (1 - scratch_l2_hit) / eff_bandwidth)
                    + regular_reuse_writes
                    * (regular_l2_hit / eff_l2_bw + (1 - regular_l2_hit) / eff_bandwidth)
                )
            else:
                stream_reuse_l2_hit = stream_broadcast_l2_hit
                reuse_write_time = reuse_writes * (
                    regular_l2_hit / eff_l2_bw + (1 - regular_l2_hit) / eff_bandwidth
                )

            stream_time = (
                compulsory_stream_reads / eff_bandwidth
                + reuse_stream_reads
                * (
                    stream_reuse_l2_hit / eff_l2_bw
                    + (1 - stream_reuse_l2_hit) / eff_bandwidth
                )
            )
            nonh_read_time = (
                compulsory_nonstream_reads / eff_bandwidth
                + reuse_nonstream_reads
                * (regular_l2_hit / eff_l2_bw + (1 - regular_l2_hit) / eff_bandwidth)
            )
            nonh_time = (
                nonh_read_time
                + compulsory_writes / eff_bandwidth
                + reuse_write_time
                + (stage.atomic_bytes * self.atomic_weight) / eff_bandwidth
            )
        estimated = (
            self.launch_seconds
            + nonh_time
            + stream_time
            + compute_time
            - pipeline_factor * sym.Min(stream_time, compute_time)
        )
        return replace(
            stage,
            estimated_seconds=estimated,
            compute_seconds=compute_time,
            memory_seconds=nonh_time + stream_time,
            dispatch_seconds=self.launch_seconds,
        )


def cutile_analytical_target(target=None, **rates):
    """Describe supported execution without probing or loading GPU hardware."""
    from cutilereduce.planning.parametric import schedule_class
    from .target import CuTileTarget

    if target is not None:
        if target.device_count != 1:
            raise NotImplementedError("distributed GPU execution is not implemented")
        values = {
            k: getattr(target, k)
            for k in (
                "contraction_flops_per_second",
                "scalar_ops_per_second",
                "transcendental_ops_per_second",
                "bytes_per_second",
            )
        }
        rates = {**values, "workers": target.multiprocessor_count, **rates}
    hardware = target or CuTileTarget("unspecified", rates.get("workers", 1))

    def realize(problem, candidate):
        from .backend import CuTileBackend
        from cutilereduce.planning.backend import BackendProgram
        from cutilereduce.planning.templates import build_schedule_space

        prepared = BackendProgram(
            problem.program,
            CuTileTarget(**dict(problem.target.hardware_identity)),
            problem.target,
            build_schedule_space(problem.program),
            tuple(sorted(problem.sizes.items())),
        )
        return CuTileBackend().realize(prepared, candidate)

    supported_forward_families = rates.pop(
        "supported_forward_families",
        ("online", "partial_fold", "partial_scan_checkpoints"),
    )
    power_of_two_tiles = rates.pop("power_of_two_tiles", True)
    supports_prefix = rates.pop("supports_prefix", True)
    fuse_online_projection = rates.pop("fuse_online_projection", True)
    embed_full_extent = rates.pop("embed_full_extent", False)
    max_partitions = rates.pop("max_partitions", None)
    tile_inner_axes = rates.pop("tile_inner_axes", True)
    supports_chunked_frontier = rates.pop("supports_chunked_frontier", True)
    smem_per_sm = rates.pop(
        "smem_per_sm",
        hardware.smem_per_sm or DEFAULT_GPU_SMEM_PER_SM,
    )
    max_programs_per_sm = rates.pop(
        "max_programs_per_sm",
        hardware.max_programs_per_sm or DEFAULT_GPU_MAX_PROGRAMS_PER_SM,
    )
    pipeline_efficiency = rates.pop("pipeline_efficiency", hardware.pipeline_efficiency)
    l2_bytes = rates.pop("l2_bytes", hardware.l2_bytes)
    l2_bytes_per_second = rates.pop("l2_bytes_per_second", hardware.l2_bytes_per_second)

    base_model = BackendModel(
        "cutile",
        hardware_identity=asdict(hardware),
        supported_forward_families=supported_forward_families,
        power_of_two_tiles=power_of_two_tiles,
        supports_prefix=supports_prefix,
        fuse_online_projection=fuse_online_projection,
        embed_full_extent=embed_full_extent,
        max_partitions=max_partitions,
        tile_inner_axes=tile_inner_axes,
        supports_chunked_frontier=supports_chunked_frontier,
        region_transform=realize_contraction_precision,
        region_analyzer=analyze_cutile_region,
        realization_factory=realize,
        batch_key=schedule_class,
        **rates,
    )
    cost_model = CuTileCostModel(
        sm_count=base_model.workers,
        contraction_flops_per_second=base_model.contraction_flops_per_second,
        scalar_ops_per_second=base_model.scalar_ops_per_second,
        transcendental_ops_per_second=base_model.transcendental_ops_per_second,
        bytes_per_second=base_model.bytes_per_second,
        launch_seconds=base_model.launch_seconds,
        atomic_weight=base_model.atomic_weight,
        smem_per_sm=smem_per_sm,
        max_programs_per_sm=max_programs_per_sm,
        pipeline_efficiency=pipeline_efficiency,
        l2_bytes=l2_bytes,
        l2_bytes_per_second=l2_bytes_per_second,
    )
    return replace(
        base_model,
        stage_estimator=cost_model.estimate_stage,
        model_metadata={
            "name": "cutile_pipelined_v3",
            "smem_per_sm": smem_per_sm,
            "max_programs_per_sm": max_programs_per_sm,
            "pipeline_efficiency": pipeline_efficiency,
            "l2_bytes": l2_bytes,
            "l2_bytes_per_second": l2_bytes_per_second,
        },
    )
