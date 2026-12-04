"""Resource accounting over the unified 5-primitive stage IR and scheduled SSA."""

from __future__ import annotations

from dataclasses import replace

from cutilereduce.core import symbolic as sym
from cutilereduce.experimental.ir.cost import DTYPE_BYTES, OperationCost, elements, product
from .accounting import ExecutionScope, ScheduleDomain, ceildiv
from .analysis import RegionInvocation, ScheduleCost, estimate_execution_stage
from .primitives import (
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
    dimensions = sizes | tiles
    loop_axes = (stage.loop.axis.axis,) if stage.loop is not None else ()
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
    invocations = []

    def nbytes(value, extents=dimensions):
        return (
            elements(value.signature.axes, extents)
            * DTYPE_BYTES[value.signature.dtype]
        )

    def visit(operation, repetitions):
        nonlocal work, reads, writes, atomics, resident, persistent, allocated
        if operation.op == "call_region":
            name = dict(operation.attributes)["region"]
            cost = problem.bound_region(name, dimensions)
            work += cost.work.scale(repetitions)
            invocations.append(RegionInvocation(name, cost, repetitions, owners))
            reads += sum(
                domain.buffer(value).padded_accessed_bytes
                for _, value in problem.facts[name].arguments
            )
            resident += cost.live_bytes_upper_bound + sum(
                v for _, v in cost.argument_bytes
            )
        elif operation.op == "add":
            (value,) = operation.outputs
            work += OperationCost(
                arithmetic=elements(value.signature.axes, dimensions) * repetitions
            )
        elif operation.op == "local_zero":
            persistent += sum(nbytes(v) for v in operation.outputs)
        elif operation.op in {"store", "atomic_add_relaxed"}:
            (value,) = operation.inputs
            amount = nbytes(value) * repetitions
            if operation.op == "store":
                writes += amount
            else:
                atomics += amount
            allocated += nbytes(value, sizes)
        else:
            raise NotImplementedError(
                f"no scheduled cost rule for {operation.op!r}"
            )

    for operation in stage.initialization:
        visit(operation, owners)
    if stage.loop is not None:
        for operation in stage.loop.body:
            visit(operation, owners * steps)
    for operation in (*stage.epilogue, *stage.commits):
        visit(operation, owners)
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
    reads = sum(
        backward_domain.buffer(value).padded_accessed_bytes
        for _, value in backward_facts.arguments
    )
    writes = atomics = persistent = persistent_elems = 0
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
    )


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
        tiles = {
            **{a.axis: a.tile for a in stage.batch_axes},
            stage.fold_axis.axis: stage.fold_axis.tile,
        }
        dims = sizes | tiles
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
            },
            iteration_axes=(
                *(a.axis for a in stage.batch_axes),
                stage.fold_axis.axis,
            ),
            loop_axes=(stage.fold_axis.axis,),
            scope=ExecutionScope("forward_owner"),
        )
        region_name = "map_fold_combine" if online else "map_fold"
        local = problem.bound_region(region_name, dims)
        count = owners * partitions * chunks
        tasks = owners * partitions * (1 if (online or full) else chunks)
        steps = chunks if online else 1
        calls = [RegionInvocation(region_name, local, count, tasks)]
        work = local.work.scale(count)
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
                sum(v.padded_accessed_bytes for v in inputs),
                writes,
                0,
                resident,
                writes,
                tasks,
                steps,
                (),
                domain,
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
            sum(v.padded_accessed_bytes for v in inputs),
            writes,
            0,
            resident,
            writes,
            tasks,
            steps,
            tuple(calls),
            domain,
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
        accumulator = sum(
            v for _, v in problem.bound_region(stage.region, sizes).result_bytes
        )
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

    raise NotImplementedError(f"unsupported primitive stage {type(stage)!r}")


def analyze_primitive_plan(problem, plan: PrimitivePlan) -> ScheduleCost:
    """Derive ScheduleCost from a canonical 5-primitive PrimitivePlan."""
    sizes = dict(plan.sizes)
    carrier = sum(
        v for _, v in problem.bound_region("map_fold", sizes).result_bytes
    )
    stages = []
    partials = 0
    scratch = 0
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
        est, p_bytes, s_bytes, c_bytes = analyze_primitive_stage(
            problem, stage, sizes
        )
        stages.append(est)
        partials += p_bytes
        scratch += s_bytes
        checkpoints += c_bytes
        if stage.direction == "backward" and isinstance(stage, MapStage):
            embed_allocated = est.allocated_bytes

    if fused_forward:
        saved = carrier if (fused_save_carrier and has_backward) else 0
        auxiliary = saved
    else:
        saved = (carrier + checkpoints) if has_backward else 0
        auxiliary = sym.Max(partials + carrier + checkpoints, scratch + carrier)

    if has_backward:
        auxiliary = sym.Max(auxiliary, saved + embed_allocated)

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
