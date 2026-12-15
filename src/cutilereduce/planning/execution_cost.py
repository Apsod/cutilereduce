"""Resource accounting over the unified 5-primitive stage IR and scheduled SSA."""

from __future__ import annotations

from dataclasses import replace

from cutilereduce.core import symbolic as sym
from cutilereduce.ir.cost import DTYPE_BYTES, OperationCost, elements, product
from .accounting import ExecutionScope, ScheduleDomain, ceildiv
from .analysis import RegionInvocation, ScheduleCost, StageCost, estimate_execution_stage
from .primitives import (
    ChunkedFrontierStage,
    FoldMode,
    FoldStage,
    MapFoldStage,
    MapScanStage,
    MapStage,
    PrimitivePlan,
    PrimitiveStage,
    ScanStage,
)


def analyze_tiled_stage(problem, stage, *, direction="backward"):
    """Analyze explicit calls, loop-carried additions, and commits on a TiledStage."""
    partitions = stage.effective_partitions
    sizes = dict(problem.sizes)
    tiles = {p.axis: p.tile for p in partitions}
    inner_axes = set(problem.program.spec.resolved_inner_axes)
    tiled_inner = {p.axis: p for p in partitions if p.axis in inner_axes}
    dimensions = sizes | tiles
    work_dimensions = sizes | {
        p.axis: (
            ceildiv(p.extent, p.tile) * p.tile if p.axis in tiled_inner else p.tile
        )
        for p in partitions
    }
    outer_loop_axes = (stage.loop.axis.axis,) if stage.loop is not None else ()
    loop_axes = (*outer_loop_axes, *tiled_inner)
    domain = ScheduleDomain.from_maps(
        sizes,
        tiles=tiles,
        owners={p.axis: p.programs for p in partitions},
        iteration_axes=tuple(a for a in sizes if a in tiles),
        loop_axes=loop_axes,
        scope=ExecutionScope(
            "backward_owner" if stage.loop is not None else "embed_owner"
        ),
    )
    owners = product(p.programs for p in partitions)
    steps = (
        ceildiv(
            stage.loop.axis.count,
            next(p.programs for p in partitions if p.axis == stage.loop.axis.axis),
        )
        if stage.loop is not None
        else 1
    )
    work = OperationCost()
    reads = writes = atomics = resident = persistent = allocated = 0
    streamed_reads = streamed_tile_bytes = persistent_arg_tile_bytes = 0
    unique_reads = unique_writes = 0
    invocations = []

    def nbytes(value, extents=dimensions):
        return (
            elements(value.signature.axes, extents)
            * DTYPE_BYTES[value.signature.dtype]
        )

    def visit(operation, repetitions, *, in_commits=False):
        nonlocal work, reads, writes, atomics, resident, persistent, allocated
        nonlocal streamed_reads, streamed_tile_bytes, persistent_arg_tile_bytes
        nonlocal unique_reads, unique_writes
        if operation.op == "call_region":
            name = dict(operation.attributes)["region"]
            work_cost = problem.bound_region(name, work_dimensions)
            tile_cost = (
                problem.bound_region(name, dimensions) if tiled_inner else work_cost
            )
            work += work_cost.work.scale(repetitions)
            invocations.append(RegionInvocation(name, tile_cost, repetitions, owners))
            for _, value in problem.facts[name].arguments:
                buf = domain.buffer(value)
                acc_bytes = buf.padded_accessed_bytes
                if tiled_inner and (set(value.axes) & set(tiled_inner)):
                    if outer_loop_axes and outer_loop_axes[0] not in value.axes:
                        acc_bytes = acc_bytes * steps
                    if direction == "backward":
                        acc_bytes = acc_bytes * 2
                reads += acc_bytes
                unique_reads += buf.total_bytes
                if buf.streamed:
                    streamed_reads += acc_bytes
                    streamed_tile_bytes += buf.tile_bytes
                else:
                    persistent_arg_tile_bytes += buf.tile_bytes
            resident += tile_cost.live_bytes_upper_bound + sum(
                v for _, v in tile_cost.argument_bytes
            )
        elif operation.op == "add":
            (value,) = operation.outputs
            work += OperationCost(
                arithmetic=elements(value.signature.axes, work_dimensions) * repetitions
            )
        elif operation.op == "local_zero":
            persistent += sum(nbytes(v) for v in operation.outputs)
        elif operation.op in {"store", "atomic_add_relaxed"}:
            (value,) = operation.inputs
            has_tiled_inner = bool(set(value.signature.axes) & set(tiled_inner))
            padded_bytes = nbytes(value, work_dimensions)
            full_bytes = nbytes(value, sizes)
            if in_commits and has_tiled_inner and stage.loop is not None:
                streamed_amount = padded_bytes * owners * steps
                if operation.op == "store":
                    reads += streamed_amount
                    writes += streamed_amount
                    unique_reads += full_bytes
                    unique_writes += full_bytes
                else:
                    atomics += streamed_amount
            else:
                amount = padded_bytes * repetitions
                if operation.op == "store":
                    writes += amount
                    unique_writes += full_bytes
                else:
                    atomics += amount
            allocated += full_bytes
        else:
            raise NotImplementedError(
                f"no scheduled cost rule for {operation.op!r}"
            )

    for operation in stage.initialization:
        visit(operation, owners)
    if stage.loop is not None:
        for operation in stage.loop.body:
            visit(operation, owners * steps)
    for operation in stage.epilogue:
        visit(operation, owners)
    for operation in stage.commits:
        visit(operation, owners, in_commits=True)
    return estimate_execution_stage(
        problem.target,
        stage.name,
        direction,
        work,
        reads,
        writes,
        atomics,
        resident + persistent,
        allocated,
        owners,
        steps,
        tuple(invocations),
        domain,
        streamed_reads=streamed_reads,
        streamed_tile_bytes=streamed_tile_bytes,
        persistent_tile_bytes=persistent_arg_tile_bytes + persistent,
        unique_read_bytes=unique_reads,
        unique_write_bytes=unique_writes,
    )


def _analyze_symbolic_backward_stage(
    problem, stage: MapFoldStage | MapScanStage, sizes: dict
):
    loop_axis = (
        stage.scan_axis if isinstance(stage, MapScanStage) else stage.fold_axis
    )
    btiles = {
        **{a.axis: a.tile for a in stage.batch_axes},
        loop_axis.axis: loop_axis.tile,
    }
    bextent = sizes | btiles
    grid = {a.axis: ceildiv(sizes[a.axis], a.tile) for a in stage.batch_axes}
    programs = product(grid.values()) * stage.partitions
    steps = ceildiv(
        ceildiv(sizes[loop_axis.axis], loop_axis.tile), stage.partitions
    )
    final = problem.bound_region(stage.region, bextent)
    iteration_axes = (
        *problem.program.spec.batch_axes,
        problem.program.spec.fold_axes[0],
    )
    backward_domain = ScheduleDomain.from_maps(
        sizes,
        tiles=btiles,
        owners=grid | {loop_axis.axis: stage.partitions},
        iteration_axes=iteration_axes,
        loop_axes=(loop_axis.axis,),
        scope=ExecutionScope("backward_owner"),
    )
    backward_facts = problem.facts[stage.region]
    reads = streamed_reads = streamed_tile_bytes = persistent_arg_tile_bytes = 0
    unique_reads = 0
    for _, value in backward_facts.arguments:
        buf = backward_domain.buffer(value)
        acc_bytes = buf.padded_accessed_bytes
        reads += acc_bytes
        unique_reads += buf.total_bytes
        if buf.streamed:
            streamed_reads += acc_bytes
            streamed_tile_bytes += buf.tile_bytes
        else:
            persistent_arg_tile_bytes += buf.tile_bytes
    writes = atomics = persistent = persistent_elems = 0
    unique_writes = 0
    for arg, value in backward_facts.results:
        if not arg.startswith("partial_grad_input."):
            continue
        use = backward_domain.buffer(value)
        size = use.tile_bytes
        multiplicity = programs * (steps if use.streamed else 1)
        ownership = use.ownership
        if use.persistent:
            persistent += size
            persistent_elems += elements(value.axes, bextent)
        if (
            isinstance(ownership.owners_per_target, (int, float))
            and ownership.owners_per_target == 1
        ):
            writes += size * multiplicity
            unique_writes += use.total_bytes
        else:
            atomics += size * multiplicity
    work = final.work.scale(programs * steps) + OperationCost(
        arithmetic=persistent_elems * programs * steps
    )
    gradients = sum(
        elements(spec.axes, sizes) * DTYPE_BYTES[spec.dtype]
        for spec in problem.program.spec.inputs.values()
        if spec.differentiable
    )
    resident = (
        final.live_bytes_upper_bound
        + persistent
        + sum(v for _, v in final.argument_bytes)
    )
    return estimate_execution_stage(
        problem.target,
        stage.name,
        "backward",
        work,
        reads,
        writes,
        atomics,
        resident,
        gradients,
        programs,
        steps,
        (RegionInvocation(stage.region, final, programs * steps, programs),),
        backward_domain,
        streamed_reads=streamed_reads,
        streamed_tile_bytes=streamed_tile_bytes,
        persistent_tile_bytes=persistent_arg_tile_bytes + persistent,
        unique_read_bytes=unique_reads,
        unique_write_bytes=unique_writes,
    )


def _scale_stage_cost(base, factor):
    return replace(
        base,
        work=base.work.scale(factor),
        read_bytes=base.read_bytes * factor,
        write_bytes=base.write_bytes * factor,
        atomic_bytes=base.atomic_bytes * factor,
        streamed_read_bytes=base.streamed_read_bytes * factor,
        estimated_seconds=base.estimated_seconds * factor,
        compute_seconds=base.compute_seconds * factor,
        memory_seconds=base.memory_seconds * factor,
        dispatch_seconds=base.dispatch_seconds * factor,
        cache_penalty_seconds=base.cache_penalty_seconds * factor,
        kernel_calls=sym.Max(1, base.kernel_calls) * factor,
    )


def _analyze_chunked_frontier_stage(
    problem, stage: ChunkedFrontierStage, sizes: dict
):
    """Cost a multi-axis 2-stage chunked-frontier backward schedule.

    Evaluates Stage 1 (frontier materialization) and each atomic-free Stage 2
    output group for one chunk launch, then scales additive totals by
    ``num_chunks = prod(ceil(N_a / C_a))`` while charging auxiliary memory for
    exactly ONE reused ``F_chunk`` scratch buffer plus any FP32 chunk-accumulated
    gradient buffers.
    """
    outer_axes = tuple(a.axis for a in stage.chunk_axes)
    inner_tiles = dict(stage.inner_tiles)
    outer_tiles = dict(stage.outer_tiles)
    tiled_inner = tuple(inner_tiles)
    cf_plan, _, _, p1_cost, s2_costs, p1_facts, s2_facts = (
        problem.chunked_frontier_bundle(stage.region, tiled_inner)
    )

    chunk_sizes = {a.axis: a.tile for a in stage.chunk_axes}
    chunk_tiles = {a: ceildiv(chunk_sizes[a], outer_tiles[a]) for a in outer_axes}
    padded_chunks = {a: chunk_tiles[a] * outer_tiles[a] for a in outer_axes}
    chunk_counts = {a: ceildiv(sizes[a], chunk_sizes[a]) for a in outer_axes}
    num_chunks = product(chunk_counts.values())
    inner_tile_counts = {d: ceildiv(sizes[d], inner_tiles[d]) for d in tiled_inner}
    padded_inner = {d: inner_tile_counts[d] * inner_tiles[d] for d in tiled_inner}

    chunk_extents = sizes | padded_chunks
    tile_dims = sizes | outer_tiles | inner_tiles
    work_dims_p1 = sizes | outer_tiles | padded_inner

    frontier_bytes_by_id = {
        fv.node_id: DTYPE_BYTES[fv.storage_dtype]
        * elements(fv.axes, chunk_extents)
        for fv in cf_plan.frontier_values
    }
    total_frontier_bytes = sum(frontier_bytes_by_id.values())

    is_forward = stage.direction == "forward"
    fold_axis = problem.program.spec.fold_axes[0]
    p1_reduce_inner = tuple(
        d
        for d in tiled_inner
        if any(d in v.axes for _, v in p1_facts.arguments)
    )

    # --- Internal Stage 1: frontier materialization ---
    s1_name = "map_fold_frontier" if is_forward else "map_finalize_frontier"
    tasks_s1 = product(chunk_tiles.values())
    steps_s1 = (
        product(inner_tile_counts[d] for d in p1_reduce_inner)
        if p1_reduce_inner
        else 1
    )
    p1_tile_cost = p1_cost.subs(tile_dims)
    p1_work_cost = p1_cost.subs(work_dims_p1)
    p1_work = p1_work_cost.work.scale(tasks_s1)

    p1_reads = p1_streamed_reads = p1_streamed_tile = p1_persistent_tile = 0
    p1_unique_reads = 0
    for _, v in p1_facts.arguments:
        tile_b = DTYPE_BYTES[v.dtype] * elements(v.axes, tile_dims)
        k_mult = product(
            inner_tile_counts[d] for d in v.axes if d in inner_tile_counts
        )
        acc_b = tasks_s1 * tile_b * k_mult
        p1_reads += acc_b
        p1_unique_reads += DTYPE_BYTES[v.dtype] * elements(v.axes, chunk_extents)
        if set(v.axes) & set(p1_reduce_inner):
            p1_streamed_reads += acc_b
            p1_streamed_tile += tile_b
        else:
            p1_persistent_tile += tile_b

    p1_scalar_per_r_bytes = sum(
        DTYPE_BYTES[v.dtype] * elements(v.axes, chunk_extents)
        for name, v in p1_facts.results
        if not name.startswith("frontier.")
    )
    p1_scalar_tile_bytes = sum(
        DTYPE_BYTES[v.dtype] * elements(v.axes, tile_dims)
        for name, v in p1_facts.results
        if not name.startswith("frontier.")
    )
    if is_forward:
        scalar_chunk_bytes = chunk_tiles[fold_axis] * p1_scalar_per_r_bytes
        p1_stage1_out_bytes = 0
        p1_scratch_bytes = total_frontier_bytes + scalar_chunk_bytes
    else:
        scalar_chunk_bytes = 0
        p1_stage1_out_bytes = p1_scalar_per_r_bytes
        p1_scratch_bytes = total_frontier_bytes
    p1_writes = p1_scratch_bytes + p1_stage1_out_bytes
    p1_domain = ScheduleDomain.from_maps(
        chunk_extents,
        tiles=outer_tiles | inner_tiles,
        owners={**chunk_tiles, **{d: 1 for d in p1_reduce_inner}},
        iteration_axes=(*outer_axes, *p1_reduce_inner),
        loop_axes=p1_reduce_inner,
        scope=ExecutionScope("frontier_stage1"),
    )
    p1_resident = (
        p1_tile_cost.live_bytes_upper_bound
        + p1_streamed_tile
        + p1_persistent_tile
    )
    s1_per_chunk = estimate_execution_stage(
        problem.target,
        s1_name,
        stage.direction,
        p1_work,
        p1_reads,
        p1_writes,
        0,
        p1_resident,
        p1_writes,
        tasks_s1,
        steps_s1,
        (RegionInvocation(s1_name, p1_tile_cost, tasks_s1, tasks_s1),),
        p1_domain,
        streamed_reads=p1_streamed_reads,
        streamed_tile_bytes=p1_streamed_tile,
        persistent_tile_bytes=p1_persistent_tile,
        unique_read_bytes=p1_unique_reads,
        unique_write_bytes=p1_stage1_out_bytes,
        scratch_bytes=p1_scratch_bytes,
    )
    sub_stages = [_scale_stage_cost(s1_per_chunk, num_chunks)]

    # --- Internal Stage 2_g: atomic-free output contractions ---
    fp32_accum_aux = 0
    combine_tile_cost = (
        problem.bound_region("execution_combine", tile_dims) if is_forward else None
    )
    project_tile_cost = (
        problem.bound_region("project_output", tile_dims) if is_forward else None
    )
    for group in cf_plan.stage2_groups:
        s2_cost = s2_costs[group.name]
        s2_fact = s2_facts[group.name]
        s2_tile_cost = s2_cost.subs(tile_dims)
        tasks_s2 = product(chunk_tiles[a] for a in group.grid_outer_axes) * product(
            inner_tile_counts[d] for d in group.grid_inner_axes
        )
        steps_s2 = (
            product(chunk_tiles[k] for k in group.k_outer_axes)
            if group.k_outer_axes
            else 1
        )
        s2_work = s2_tile_cost.work.scale(tasks_s2 * steps_s2)

        s2_reads = s2_streamed_reads = s2_streamed_tile = s2_persistent_tile = 0
        s2_unique_reads = 0
        s2_scratch = 0
        k_set = set(group.k_outer_axes)
        for arg_name, v in s2_fact.arguments:
            tile_b = DTYPE_BYTES[v.dtype] * elements(v.axes, tile_dims)
            is_streamed = bool(set(v.axes) & k_set)
            acc_b = tasks_s2 * (steps_s2 if is_streamed else 1) * tile_b
            s2_reads += acc_b
            if arg_name.startswith("frontier."):
                fid = int(arg_name.split(".", 1)[1])
                s2_scratch += frontier_bytes_by_id[fid]
            else:
                s2_unique_reads += DTYPE_BYTES[v.dtype] * elements(v.axes, chunk_extents)
            if is_streamed:
                s2_streamed_reads += acc_b
                s2_streamed_tile += tile_b
            else:
                s2_persistent_tile += tile_b

        if is_forward and scalar_chunk_bytes != 0:
            s2_scalar_reads = tasks_s2 * steps_s2 * p1_scalar_tile_bytes
            s2_reads += s2_scalar_reads
            s2_streamed_reads += s2_scalar_reads
            s2_streamed_tile += p1_scalar_tile_bytes
            s2_scratch += scalar_chunk_bytes

        is_chunked_k = any(
            chunk_sizes[k] != sizes[k] for k in group.k_outer_axes
        )
        chunked_k_count = (
            product(chunk_counts[k] for k in group.k_outer_axes)
            if is_chunked_k
            else 1
        )
        s2_acc_tile_bytes = 0
        s2_out_chunk_bytes = 0
        s2_fp32_chunk_bytes = 0
        s2_out_full_bytes = 0
        for _, v in s2_fact.results:
            acc_dtype = "float32" if v.dtype in {"bfloat16", "float16"} else v.dtype
            s2_acc_tile_bytes += DTYPE_BYTES[acc_dtype] * elements(v.axes, tile_dims)
            s2_out_chunk_bytes += DTYPE_BYTES[v.dtype] * elements(v.axes, chunk_extents)
            s2_fp32_chunk_bytes += DTYPE_BYTES[acc_dtype] * elements(v.axes, chunk_extents)
            full_out = DTYPE_BYTES[v.dtype] * elements(v.axes, sizes)
            s2_out_full_bytes += full_out
            if not is_forward and is_chunked_k and v.dtype in {"bfloat16", "float16"}:
                fp32_accum_aux += DTYPE_BYTES["float32"] * elements(v.axes, sizes)

        if is_forward:
            assert combine_tile_cost is not None and project_tile_cost is not None
            s2_work = s2_work + combine_tile_cost.work.scale(tasks_s2 * steps_s2)
            s2_work = s2_work + project_tile_cost.work.scale(
                tasks_s2 / sym.Max(1, chunked_k_count)
            )
            # State holds carrier accumulator + per-step scalar carrier.
            s2_acc_tile_bytes = s2_acc_tile_bytes + p1_scalar_tile_bytes
            if is_chunked_k:
                # Double-buffered scalar carrier + carrier_inner scratch across r chunks.
                fp32_accum_aux += s2_out_full_bytes + 2 * sum(
                    DTYPE_BYTES[v.dtype] * elements(v.axes, sizes)
                    for name, v in p1_facts.results
                    if not name.startswith("frontier.")
                )
                rmw_read_frac = sym.SaturateSub(chunked_k_count, 1) / sym.Max(
                    1, chunked_k_count
                )
                rmw_reads_per_chunk = (
                    s2_fp32_chunk_bytes + p1_scalar_per_r_bytes
                ) * rmw_read_frac
                s2_reads += rmw_reads_per_chunk
                s2_unique_reads += rmw_reads_per_chunk
                # Final r-chunk writes output (+ optional saved carrier); prior chunks write carrier.
                s2_writes = s2_fp32_chunk_bytes + p1_scalar_per_r_bytes
                s2_unique_writes = s2_writes
            else:
                s2_writes = s2_out_chunk_bytes + p1_scalar_per_r_bytes
                s2_unique_writes = s2_writes
        elif is_chunked_k:
            # First chunk along k overwrites (0 RMW reads); remaining chunks RMW.
            rmw_read_frac = sym.SaturateSub(chunked_k_count, 1) / sym.Max(1, chunked_k_count)
            rmw_reads_per_chunk = s2_fp32_chunk_bytes * rmw_read_frac
            s2_reads += rmw_reads_per_chunk
            s2_unique_reads += rmw_reads_per_chunk
            s2_writes = s2_fp32_chunk_bytes
            s2_unique_writes = s2_fp32_chunk_bytes
        else:
            s2_writes = s2_out_chunk_bytes
            s2_unique_writes = s2_out_chunk_bytes

        s2_owners = {
            **{a: chunk_tiles[a] for a in group.grid_outer_axes},
            **{d: inner_tile_counts[d] for d in group.grid_inner_axes},
            **{k: 1 for k in group.k_outer_axes},
        }
        s2_domain = ScheduleDomain.from_maps(
            chunk_extents,
            tiles=outer_tiles | inner_tiles,
            owners=s2_owners,
            iteration_axes=(*group.grid_outer_axes, *group.grid_inner_axes, *group.k_outer_axes),
            loop_axes=group.k_outer_axes,
            scope=ExecutionScope(group.name),
        )
        s2_resident = (
            s2_tile_cost.live_bytes_upper_bound
            + s2_streamed_tile
            + s2_persistent_tile
            + s2_acc_tile_bytes
        )
        s2_per_chunk = estimate_execution_stage(
            problem.target,
            group.name,
            stage.direction,
            s2_work,
            s2_reads,
            s2_writes,
            0,
            s2_resident,
            s2_out_full_bytes,
            tasks_s2,
            steps_s2,
            (RegionInvocation(group.name, s2_tile_cost, tasks_s2 * steps_s2, tasks_s2),),
            s2_domain,
            streamed_reads=s2_streamed_reads,
            streamed_tile_bytes=s2_streamed_tile,
            persistent_tile_bytes=s2_persistent_tile + s2_acc_tile_bytes,
            unique_read_bytes=s2_unique_reads,
            unique_write_bytes=s2_unique_writes,
            scratch_bytes=s2_scratch,
        )
        sub_stages.append(_scale_stage_cost(s2_per_chunk, num_chunks))

    return tuple(sub_stages), 0, p1_scratch_bytes + fp32_accum_aux, 0


def analyze_primitive_stage(problem, stage: PrimitiveStage, sizes: dict):
    """Cost one canonical primitive stage (`Map`, `Fold`, `MapFold`, `Scan`, `MapScan`)."""
    carrier = sum(
        v for _, v in problem.bound_region("map_fold", sizes).result_bytes
    )

    if isinstance(stage, MapFoldStage):
        if stage.direction == "backward":
            if stage.tiled_stage is None:
                return _analyze_symbolic_backward_stage(problem, stage, sizes), 0, 0, 0
            return (
                replace(
                    analyze_tiled_stage(
                        problem, stage.tiled_stage, direction="backward"
                    ),
                    name=stage.name,
                ),
                0,
                0,
                0,
            )
        inner_axes = set(problem.program.spec.resolved_inner_axes)
        inner_tiles = dict(stage.inner_tiles)
        if not inner_tiles and stage.tiled_stage is not None:
            inner_tiles = {
                p.axis: p.tile
                for p in stage.tiled_stage.effective_partitions
                if p.axis in inner_axes
            }
        tiles = {
            **{a.axis: a.tile for a in stage.batch_axes},
            stage.fold_axis.axis: stage.fold_axis.tile,
            **inner_tiles,
        }
        dims = sizes | tiles
        work_dims = (
            sizes
            | {
                **{a.axis: a.tile for a in stage.batch_axes},
                stage.fold_axis.axis: stage.fold_axis.tile,
            }
            | {a: ceildiv(sizes[a], t) * t for a, t in inner_tiles.items()}
        )
        owners = product(
            ceildiv(sizes[a.axis], a.tile) for a in stage.batch_axes
        )
        partitions = stage.partitions if stage.partitioned else 1
        chunks = ceildiv(
            ceildiv(sizes[stage.fold_axis.axis], partitions),
            stage.fold_axis.tile,
        )
        online = stage.mode is FoldMode.ONLINE
        full = stage.mode is FoldMode.FULL
        domain = ScheduleDomain.from_maps(
            sizes,
            tiles=tiles,
            owners={
                **{
                    a.axis: ceildiv(sizes[a.axis], a.tile)
                    for a in stage.batch_axes
                },
                stage.fold_axis.axis: partitions,
                **{a: 1 for a in inner_tiles},
            },
            iteration_axes=(
                *(a.axis for a in stage.batch_axes),
                stage.fold_axis.axis,
                *inner_tiles,
            ),
            loop_axes=(stage.fold_axis.axis, *inner_tiles),
            scope=ExecutionScope("forward_owner"),
        )
        region_name = "map_fold_combine" if online else "map_fold"
        local = problem.bound_region(region_name, dims)
        local_work = (
            problem.bound_region(region_name, work_dims) if inner_tiles else local
        )
        count = owners * partitions * chunks
        tasks = owners * partitions * (1 if (online or full) else chunks)
        steps = chunks if online else 1
        calls = [RegionInvocation(region_name, local, count, tasks)]
        work = local_work.work.scale(count)
        if stage.mode is FoldMode.INTRA_TREE:
            combines = owners * sym.SaturateSub(chunks, 1)
            combine = problem.bound_region("execution_combine", dims)
            work += combine.work.scale(combines)
            calls.append(
                RegionInvocation("execution_combine", combine, combines, owners)
            )
        inputs = [
            domain.buffer(v) for _, v in problem.facts["map_fold"].arguments
        ]
        read_bytes = streamed_reads = streamed_tile_bytes = persistent_arg_tile_bytes = 0
        unique_reads = 0
        for v in inputs:
            acc = (
                v.padded_accessed_bytes * steps
                if inner_tiles
                and (set(v.value.axes) & set(inner_tiles))
                and stage.fold_axis.axis not in v.value.axes
                else v.padded_accessed_bytes
            )
            read_bytes += acc
            unique_reads += v.total_bytes
            if v.streamed:
                streamed_reads += acc
                streamed_tile_bytes += v.tile_bytes
            else:
                persistent_arg_tile_bytes += v.tile_bytes
        local_carrier = sum(
            v for _, v in problem.bound_region("map_fold", dims).result_bytes
        )
        carrier_slots = 1 if full else 2
        if stage.epilogue_region is not None:
            project = problem.bound_region(stage.epilogue_region, dims)
            work = work + project.work.scale(owners)
            visible = sum(
                v
                for _, v in problem.bound_region(
                    stage.epilogue_region, sizes
                ).result_bytes
            )
            saved_carrier = carrier if stage.save_carrier else 0
            writes = visible + saved_carrier
            resident = sym.Max(
                local.live_bytes_upper_bound
                + sum(v.tile_bytes for v in inputs)
                + carrier_slots * local_carrier,
                project.live_bytes_upper_bound + local_carrier,
            )
            est = estimate_execution_stage(
                problem.target,
                stage.name,
                "forward",
                work,
                read_bytes,
                writes,
                0,
                resident,
                writes,
                tasks,
                steps,
                tuple(calls),
                domain,
                streamed_reads=streamed_reads,
                streamed_tile_bytes=streamed_tile_bytes,
                persistent_tile_bytes=persistent_arg_tile_bytes + local_carrier,
                unique_read_bytes=unique_reads,
                unique_write_bytes=writes,
            )
            return est, 0, 0, 0
        partials = carrier * partitions if stage.partitioned else 0
        scratch = carrier * chunks if stage.mode is FoldMode.INTRA_TREE else 0
        writes = partials if stage.partitioned else carrier
        resident = (
            local.live_bytes_upper_bound
            + sum(v.tile_bytes for v in inputs)
            + carrier_slots * local_carrier
        )
        est = estimate_execution_stage(
            problem.target,
            stage.name,
            "forward",
            work,
            read_bytes,
            writes,
            0,
            resident,
            writes,
            tasks,
            steps,
            tuple(calls),
            domain,
            streamed_reads=streamed_reads,
            streamed_tile_bytes=streamed_tile_bytes,
            persistent_tile_bytes=persistent_arg_tile_bytes + local_carrier,
            unique_read_bytes=unique_reads,
            unique_write_bytes=writes,
        )
        return est, partials, scratch, 0

    if isinstance(stage, (FoldStage, ScanStage)):
        tiles = {
            **{a.axis: a.tile for a in stage.batch_axes},
            stage.fold_axis.axis: stage.fold_axis.tile,
        }
        dims = sizes | tiles
        owners = product(
            ceildiv(sizes[a.axis], a.tile) for a in stage.batch_axes
        )
        local_carrier = sum(
            v for _, v in problem.bound_region("map_fold", dims).result_bytes
        )
        combine = problem.bound_region(stage.region, sizes)
        count = sym.SaturateSub(stage.partitions, 1)
        checkpoints = (
            carrier * stage.partitions
            if isinstance(stage, ScanStage) and stage.save_checkpoints
            else 0
        )
        reads = carrier * stage.partitions
        writes = carrier + checkpoints
        resident = (
            problem.bound_region(stage.region, dims).live_bytes_upper_bound
            + 2 * local_carrier
        )
        est = estimate_execution_stage(
            problem.target,
            stage.name,
            stage.direction,
            combine.work.scale(count),
            reads,
            writes,
            0,
            resident,
            writes,
            owners,
            stage.partitions,
            (RegionInvocation(stage.region, combine, count, owners),),
        )
        return est, 0, 0, checkpoints

    if isinstance(stage, MapStage):
        if stage.tiled_stage is not None:
            est = replace(
                analyze_tiled_stage(
                    problem, stage.tiled_stage, direction=stage.direction
                ),
                name=stage.name,
            )
            return est, 0, 0, 0
        if stage.direction == "forward":
            local_tiles = (
                dict(stage.context_tiles)
                if stage.context_tiles
                else {a.axis: a.tile for a in stage.axes}
            )
            local_dims = sizes | local_tiles
            project = problem.bound_region(stage.region, local_dims)
            batch_names = tuple(a.axis for a in stage.axes)
            project_owners = product(
                ceildiv(sizes[a.axis], a.tile) for a in stage.axes
            )
            project_domain = ScheduleDomain.from_maps(
                sizes,
                tiles=local_tiles,
                owners={
                    a.axis: ceildiv(sizes[a.axis], a.tile) for a in stage.axes
                },
                iteration_axes=batch_names,
                scope=ExecutionScope(stage.scope_name),
            )
            reads = (
                carrier
                if stage.reads_carrier
                else sum(
                    v
                    for _, v in problem.bound_region(
                        stage.region, sizes
                    ).argument_bytes
                )
            )
            out_bytes = sum(
                v
                for _, v in problem.bound_region(stage.region, sizes).result_bytes
            )
            in_tile_bytes = (
                sum(
                    v
                    for _, v in problem.bound_region(
                        "map_fold", local_dims
                    ).result_bytes
                )
                if stage.reads_carrier
                else sum(v for _, v in project.argument_bytes)
            )
            est = estimate_execution_stage(
                problem.target,
                stage.name,
                "forward",
                project.work.scale(project_owners),
                reads,
                out_bytes,
                0,
                project.live_bytes_upper_bound + in_tile_bytes,
                out_bytes,
                project_owners,
                1,
                (
                    RegionInvocation(
                        stage.region, project, project_owners, project_owners
                    ),
                ),
                project_domain,
                persistent_tile_bytes=in_tile_bytes,
                unique_read_bytes=reads,
                unique_write_bytes=out_bytes,
            )
            return est, 0, 0, 0
        full_embed = all(a.tile == sizes[a.axis] for a in stage.axes)
        etiles = (
            sizes
            if full_embed
            else sizes | {a.axis: a.tile for a in stage.axes}
        )
        embed_tasks = (
            1
            if full_embed
            else product(ceildiv(sizes[a.axis], a.tile) for a in stage.axes)
        )
        embed = problem.bound_region(stage.region, etiles)
        embed_full = problem.bound_region(stage.region, sizes)
        accumulator = sum(v for _, v in embed_full.result_bytes)
        embed_unique_reads = sum(v for _, v in embed_full.argument_bytes)
        batch_names = tuple(a.axis for a in stage.axes)
        embed_domain = ScheduleDomain.from_maps(
            sizes,
            tiles=etiles,
            owners=(
                {a: 1 for a in batch_names}
                if full_embed
                else {
                    a.axis: ceildiv(sizes[a.axis], a.tile) for a in stage.axes
                }
            ),
            iteration_axes=batch_names,
            scope=ExecutionScope(stage.scope_name),
        )
        est = estimate_execution_stage(
            problem.target,
            stage.name,
            "backward",
            embed.work.scale(embed_tasks),
            sum(v for _, v in embed.argument_bytes) * embed_tasks,
            accumulator,
            0,
            embed.live_bytes_upper_bound + sum(v for _, v in embed.argument_bytes),
            accumulator,
            embed_tasks,
            1,
            (RegionInvocation(stage.region, embed, embed_tasks, embed_tasks),),
            embed_domain,
            persistent_tile_bytes=sum(v for _, v in embed.argument_bytes),
            unique_read_bytes=embed_unique_reads,
            unique_write_bytes=accumulator,
        )
        return est, 0, 0, 0

    if isinstance(stage, MapScanStage):
        if stage.tiled_stage is None:
            return _analyze_symbolic_backward_stage(problem, stage, sizes), 0, 0, 0
        est = replace(
            analyze_tiled_stage(
                problem, stage.tiled_stage, direction=stage.direction
            ),
            name=stage.name,
        )
        return est, 0, 0, 0

    if isinstance(stage, ChunkedFrontierStage):
        return _analyze_chunked_frontier_stage(problem, stage, sizes)

    raise NotImplementedError(f"unsupported primitive stage {type(stage)!r}")


def analyze_primitive_plan(problem, plan: PrimitivePlan) -> ScheduleCost:
    """Derive ScheduleCost from a canonical primitive PrimitivePlan."""
    sizes = dict(plan.sizes)
    carrier = sum(
        v for _, v in problem.bound_region("map_fold", sizes).result_bytes
    )
    stages: list[StageCost] = []
    partials = 0
    scratch = 0
    backward_scratch = 0
    checkpoints = 0
    fused_forward = False
    fused_save_carrier = False
    embed_allocated = 0
    has_backward = bool(plan.backward_stages)

    for stage in plan.stages:
        if (
            isinstance(stage, MapFoldStage)
            and stage.direction == "forward"
            and stage.epilogue_region is not None
        ):
            fused_forward = True
            fused_save_carrier = stage.save_carrier
        elif (
            isinstance(stage, ChunkedFrontierStage)
            and stage.direction == "forward"
        ):
            fused_forward = True
            fused_save_carrier = has_backward
        est, p_bytes, s_bytes, c_bytes = analyze_primitive_stage(
            problem, stage, sizes
        )
        if isinstance(est, tuple):
            stages.extend(est)
        else:
            stages.append(est)
        partials += p_bytes
        if stage.direction == "backward":
            backward_scratch += s_bytes
        else:
            scratch += s_bytes
        checkpoints += c_bytes
        if stage.direction == "backward" and isinstance(stage, MapStage):
            embed_allocated = est.allocated_bytes

    if fused_forward:
        saved = carrier if (fused_save_carrier and has_backward) else 0
        auxiliary = saved + scratch
    else:
        saved = (carrier + checkpoints) if has_backward else 0
        auxiliary = sym.Max(partials + carrier + checkpoints, scratch + carrier)

    if has_backward:
        auxiliary = sym.Max(auxiliary, saved + embed_allocated + backward_scratch)

    return ScheduleCost(tuple(stages), auxiliary, saved, plan.convention)


def analyze_implementation(problem, implementation, baseline=None):
    """Derive costs from the backend's canonical PrimitivePlan."""
    del baseline
    execution = implementation.execution
    if isinstance(execution, PrimitivePlan):
        return analyze_primitive_plan(problem, execution)
    raise NotImplementedError("backend did not provide a PrimitivePlan execution IR")


__all__ = [
    "analyze_implementation",
    "analyze_primitive_plan",
    "analyze_primitive_stage",
    "analyze_tiled_stage",
]
