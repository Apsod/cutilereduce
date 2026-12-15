"""Specialize abstract forward and backward schedules for the CuTile target."""

from __future__ import annotations

import math
from dataclasses import replace

from cutilereduce.ir.core import TensorSignature
from cutilereduce.compiler.operator import FoldProgram
from cutilereduce.planning.primitives import FoldMode
from cutilereduce.planning.templates import ForwardScheduleTemplate
from cutilereduce.planning.target import ExecutionTarget
from cutilereduce.planning.scheduled import (
    ScheduledAxis,
    TileBinding,
    schedule_backward_program,
)
from cutilereduce.planning.ssa import (
    AxisPartition,
    ScheduledOperation,
    ScheduledValue,
    StageDependency,
    TiledBuffer,
    TiledPlan,
    TiledStage,
    lower_backward_stage,
    lower_forward_stage,
    SpecializedSchedule,
)


def _build_tiled_stage(
    problem: FoldProgram,
    sizes: dict[str, int],
    *,
    tiles: dict[str, int],
) -> TiledStage:
    """Build the initial single-owner, serial-fold schedule topology."""
    return lower_forward_stage(problem, sizes, tiles=tiles, full_fold=False)


def _build_full_tiled_stage(
    problem: FoldProgram,
    sizes: dict[str, int],
    *,
    tiles: dict[str, int],
) -> TiledStage:
    """Build a single-tile loop-free forward stage calling ``map_fold`` directly."""
    return lower_forward_stage(problem, sizes, tiles=tiles, full_fold=True)


def _build_partitioned_forward_plan(
    problem: FoldProgram,
    sizes: dict[str, int],
    *,
    tiles: dict[str, int],
    partition_count: int,
    save_checkpoints: bool,
) -> TiledPlan:
    """Build a two-stage partitioned forward plan (MapFoldStage -> FoldStage/ScanStage)."""
    if partition_count <= 0 or partition_count > sizes[problem.spec.fold_axes[0]]:
        raise ValueError("partition_count must lie in [1, fold_extent]")
    owner_names = problem.spec.batch_axes
    fold_name = problem.spec.fold_axes[0]
    base_stage = _build_tiled_stage(problem, sizes, tiles=tiles)
    assert base_stage.loop is not None

    partial_commits = tuple(
        ScheduledOperation(
            "store",
            (carry.result,),
            (),
            (("destination", f"partial.{name}"),),
        )
        for (name, _), carry in zip(
            problem.map_fold.results, base_stage.loop.carries, strict=True
        )
    )
    partial_partitions = tuple(
        AxisPartition(
            p.axis,
            p.extent,
            p.tile,
            partition_count if p.axis == fold_name else p.programs,
        )
        for p in base_stage.effective_partitions
    )
    stage0 = TiledStage(
        "partial_map_fold",
        base_stage.parallel_axes,
        base_stage.bindings,
        base_stage.parameters,
        base_stage.initialization,
        base_stage.loop,
        (),
        partial_commits,
        partial_partitions,
    )

    def axis(name: str) -> ScheduledAxis:
        return ScheduledAxis(
            name, min(tiles.get(name, sizes[name]), sizes[name]), sizes[name]
        )

    next_id = 0

    def value(name: str, signature: TensorSignature) -> ScheduledValue:
        nonlocal next_id
        result = ScheduledValue(next_id, name, signature)
        next_id += 1
        return result

    combine_bindings = tuple(
        TileBinding(
            f"partial.{name}",
            problem.map_fold.nodes[node_id].axes,
            problem.map_fold.nodes[node_id].dtype,
            tuple(
                v
                for v in owner_names
                if v in problem.map_fold.nodes[node_id].axes
            ),
        )
        for name, node_id in problem.map_fold.results
    )
    combine_params = tuple(
        value(b.name, TensorSignature(b.axes, b.dtype))
        for b in combine_bindings
    )
    id_outputs = tuple(
        value(
            f"initial.{name}",
            TensorSignature(
                problem.execution_identity.nodes[node_id].axes,
                problem.execution_identity.nodes[node_id].dtype,
            ),
        )
        for name, node_id in problem.execution_identity.results
    )
    combined_state = tuple(
        value(
            f"global.{name}",
            TensorSignature(
                problem.map_fold.nodes[node_id].axes,
                problem.map_fold.nodes[node_id].dtype,
            ),
        )
        for name, node_id in problem.map_fold.results
    )
    visible = tuple(
        value(
            name,
            TensorSignature(
                problem.project_output.nodes[node_id].axes,
                problem.project_output.nodes[node_id].dtype,
            ),
        )
        for name, node_id in problem.project_output.results
    )
    stage1_name = "scan_partials" if save_checkpoints else "combine_partials"
    stage1 = TiledStage(
        stage1_name,
        tuple(axis(name) for name in owner_names),
        combine_bindings,
        combine_params,
        (
            ScheduledOperation(
                "call_region",
                (),
                id_outputs,
                (("region", "execution_identity"),),
            ),
        ),
        None,
        (
            ScheduledOperation(
                "call_region",
                combine_params,
                combined_state,
                (
                    ("region", "execution_combine"),
                    ("partition_count", partition_count),
                    ("scan", save_checkpoints),
                ),
            ),
            ScheduledOperation(
                "call_region",
                combined_state,
                visible,
                (("region", "project_output"),),
            ),
        ),
        tuple(
            ScheduledOperation(
                "store", (item,), (), (("destination", item.name),)
            )
            for item in visible
        ),
        tuple(
            AxisPartition(name, sizes[name], axis(name).tile, axis(name).count)
            for name in owner_names
        ),
    )
    carrier_sigs = tuple(
        (
            name,
            TensorSignature(
                problem.map_fold.nodes[node_id].axes,
                problem.map_fold.nodes[node_id].dtype,
            ),
        )
        for name, node_id in problem.map_fold.results
    )
    partial_buf = TiledBuffer("partial_execution", carrier_sigs)
    buffers: tuple[TiledBuffer, ...] = (partial_buf,)
    if save_checkpoints:
        buffers = (
            partial_buf,
            TiledBuffer("checkpoint_execution", carrier_sigs),
        )
    return TiledPlan(
        (stage0, stage1),
        buffers,
        (StageDependency(stage0.name, stage1.name, partial_buf.name),),
    )


def _build_chunked_frontier_forward_plan(
    problem: FoldProgram,
    sizes: dict[str, int],
    *,
    tiles: dict[str, int],
    chunks: dict[str, int],
    tiled_inner: tuple[str, ...],
) -> TiledPlan:
    """Build a multi-stage forward TiledPlan: Stage 1 frontier -> Stage 2 combine+project groups."""
    from cutilereduce.ir.facts import build_forward_chunked_frontier_plan
    from cutilereduce.ir.passes import (
        realize_contraction_precision,
        specialize_full_domain,
    )

    batch_axes = problem.spec.batch_axes
    fold_axes = problem.spec.fold_axes
    outer_axes = (*batch_axes, *fold_axes)
    map_fold_reg = realize_contraction_precision(problem.map_fold)
    if all(sizes[a] % tiles[a] == 0 for a in outer_axes):
        map_fold_reg = specialize_full_domain(map_fold_reg)
    combine_reg = realize_contraction_precision(problem.execution_combine)
    project_reg = realize_contraction_precision(problem.project_output)
    cf_plan = build_forward_chunked_frontier_plan(
        map_fold_reg,
        combine_reg,
        project_reg,
        batch_axes,
        fold_axes,
        tiled_inner,
        global_arguments=frozenset(problem.spec.inputs),
    )

    next_id = 0

    def value(name: str, region_obj, node_id: int) -> ScheduledValue:
        nonlocal next_id
        node = region_obj.nodes[node_id]
        result = ScheduledValue(next_id, name, TensorSignature(node.axes, node.dtype))
        next_id += 1
        return result

    s1_bindings = tuple(
        TileBinding(
            name,
            map_fold_reg.nodes[node_id].axes,
            map_fold_reg.nodes[node_id].dtype,
            tuple(a for a in outer_axes if a in map_fold_reg.nodes[node_id].axes),
        )
        for name, node_id in map_fold_reg.arguments
    )
    s1_params = tuple(
        value(name, map_fold_reg, node_id) for name, node_id in map_fold_reg.arguments
    )
    chunk_items = tuple((a, chunks[a]) for a in outer_axes)
    s1_partitions = tuple(
        AxisPartition(a, sizes[a], tiles[a], math.ceil(chunks[a] / tiles[a]))
        for a in outer_axes
    ) + tuple(AxisPartition(d, sizes[d], tiles[d], 1) for d in tiled_inner)
    stage1 = TiledStage(
        "map_fold_frontier",
        tuple(ScheduledAxis(a, tiles[a], sizes[a]) for a in outer_axes),
        s1_bindings,
        s1_params,
        (),
        None,
        (
            ScheduledOperation(
                "chunked_frontier_stage1",
                s1_params,
                (),
                (
                    ("region", "map_fold"),
                    ("chunks", chunk_items),
                    ("tiled_inner", tiled_inner),
                    (
                        "scalar_carriers",
                        tuple(r for r, _ in cf_plan.stage1_results),
                    ),
                ),
            ),
        ),
        (),
        s1_partitions,
    )

    stage2_stages: list[TiledStage] = []
    arg_name_by_id = {nid: name for name, nid in map_fold_reg.arguments}
    for g_idx, group in enumerate(cf_plan.stage2_groups):
        used_arg_ids = (*group.untiled_arg_ids, *group.tiled_arg_ids)
        g_bindings = tuple(
            TileBinding(
                arg_name_by_id[aid],
                map_fold_reg.nodes[aid].axes,
                map_fold_reg.nodes[aid].dtype,
                tuple(
                    a
                    for a in (*group.grid_outer_axes, *group.grid_inner_axes)
                    if a in map_fold_reg.nodes[aid].axes
                ),
            )
            for aid in used_arg_ids
        )
        g_params = tuple(
            value(arg_name_by_id[aid], map_fold_reg, aid) for aid in used_arg_ids
        )
        g_partitions = tuple(
            AxisPartition(
                a,
                sizes[a],
                tiles[a],
                math.ceil(chunks[a] / tiles[a]) if a in group.grid_outer_axes else 1,
            )
            for a in outer_axes
        ) + tuple(
            AxisPartition(
                d,
                sizes[d],
                tiles[d],
                math.ceil(sizes[d] / tiles[d]) if d in group.grid_inner_axes else 1,
            )
            for d in tiled_inner
        )
        stage2_stages.append(
            TiledStage(
                group.name,
                tuple(
                    ScheduledAxis(a, tiles[a], sizes[a])
                    for a in (*group.grid_outer_axes, *group.grid_inner_axes)
                ),
                g_bindings,
                g_params,
                (),
                None,
                (
                    ScheduledOperation(
                        "chunked_frontier_stage2",
                        g_params,
                        (),
                        (
                            ("group_index", g_idx),
                            ("chunks", chunk_items),
                            ("tiled_inner", tiled_inner),
                            ("grid_outer", group.grid_outer_axes),
                            ("grid_inner", group.grid_inner_axes),
                            ("k_outer", group.k_outer_axes),
                            ("frontier_ids", group.frontier_ids),
                            ("carriers", tuple(r for r, _ in group.results)),
                            ("project_results", cf_plan.project_results_by_group[g_idx]),
                            (
                                "scalar_project_results",
                                cf_plan.scalar_project_results if g_idx == 0 else (),
                            ),
                        ),
                    ),
                ),
                (),
                g_partitions,
            )
        )

    frontier_buffer = TiledBuffer(
        "frontier_chunk",
        tuple(
            (f"frontier.{fv.node_id}", TensorSignature(fv.axes, fv.storage_dtype))
            for fv in cf_plan.frontier_values
        ),
    )
    buffers: list[TiledBuffer] = [frontier_buffer]
    if cf_plan.stage1_results:
        buffers.append(
            TiledBuffer(
                "scalar_chunk",
                tuple(
                    (
                        rname,
                        TensorSignature(
                            map_fold_reg.nodes[rnid].axes,
                            map_fold_reg.nodes[rnid].dtype,
                        ),
                    )
                    for rname, rnid in cf_plan.stage1_results
                ),
            )
        )
    deps = tuple(
        StageDependency(stage1.name, s2.name, frontier_buffer.name)
        for s2 in stage2_stages
    )
    return TiledPlan((stage1, *stage2_stages), tuple(buffers), deps)


def specialize_cutile_schedule(
    program: FoldProgram,
    template: ForwardScheduleTemplate,
    sizes: dict[str, int],
    *,
    tiles: dict[str, int] | None = None,
    target: ExecutionTarget | None = None,
    partition_count: int = 1,
    mode: FoldMode | None = None,
    forward_frontier: int = 1,
    chunks: dict[str, int] | None = None,
) -> SpecializedSchedule:
    """Bind a forward schedule to CuTile tiles and build its executable DAG."""
    from cutilereduce.planning.templates import build_schedule_space

    space = build_schedule_space(program)
    if template not in space.forward:
        raise ValueError("forward schedule must belong to the program's schedule space")
    if template.name not in {"online", "partial_fold", "partial_scan_checkpoints"}:
        raise NotImplementedError(
            f"CuTile forward lowering does not support schedule {template.name!r}"
        )
    if set(sizes) != set(program.spec.axes):
        raise ValueError("sizes must define every logical axis exactly once")
    if any(type(value) is not int or value <= 0 for value in sizes.values()):
        raise ValueError("all logical extents must be positive integers")
    target = target or ExecutionTarget(
        "cutile",
        frozenset(
            {"tensor_regions", "tiled_loops", "multi_stage", "relaxed_atomic_add"}
        ),
        supported_schedules=frozenset(
            {
                "online",
                "partial_fold",
                "partial_scan_checkpoints",
                "independent",
                "prefix",
            }
        ),
    )
    if target.name != "cutile":
        raise ValueError("specialize_cutile_schedule requires a CuTile target")
    target.require("tensor_regions", "tiled_loops")
    if not target.supports_schedule(template.name):
        raise NotImplementedError(f"CuTile target does not support {template.name!r}")
    scheduled_axes = (*program.spec.batch_axes, *program.spec.fold_axes)
    inner_axes = program.spec.resolved_inner_axes
    supplied = dict(tiles or {})
    outer_tiles = {a: supplied[a] for a in scheduled_axes if a in supplied}
    effective_tiles = target.bind_tiles(sizes, scheduled_axes, outer_tiles or None)
    if forward_frontier == 2:
        from cutilereduce.planning.analysis import forward_chunked_frontier_inner_axes

        if template.name != "online":
            raise ValueError("forward_frontier=2 requires template 'online'")
        if mode is FoldMode.FULL:
            raise ValueError("forward_frontier=2 cannot be combined with FoldMode.FULL")
        target.require("multi_stage")
        fwd_cf_inner = forward_chunked_frontier_inner_axes(program)
        if not fwd_cf_inner:
            raise ValueError("chunked-frontier forward requires tilable free inner axes")
        for axis in fwd_cf_inner:
            t_val = supplied.get(axis, sizes[axis])
            if type(t_val) is not int or t_val <= 0 or t_val > sizes[axis]:
                raise ValueError(f"invalid inner tile {t_val!r} for axis {axis!r}")
            effective_tiles[axis] = t_val
        supplied_chunks = dict(chunks or {})
        effective_chunks: dict[str, int] = {}
        for axis in scheduled_axes:
            c_val = supplied_chunks.get(axis, sizes[axis])
            if type(c_val) is not int or c_val < effective_tiles[axis] or c_val > sizes[axis]:
                raise ValueError(f"invalid forward chunk size {c_val!r} for axis {axis!r}")
            if c_val < sizes[axis] and c_val % effective_tiles[axis] != 0:
                raise ValueError(
                    f"forward chunk size {c_val} for axis {axis!r} must be a multiple of tile {effective_tiles[axis]}"
                )
            effective_chunks[axis] = c_val
        plan = _build_chunked_frontier_forward_plan(
            program,
            sizes,
            tiles=effective_tiles,
            chunks=effective_chunks,
            tiled_inner=fwd_cf_inner,
        )
        parameters_cf = (
            tuple((f"tile.{axis}", value) for axis, value in effective_tiles.items())
            + (("forward_frontier", 2),)
            + tuple(
                (f"forward_chunk.{axis}", value)
                for axis, value in effective_chunks.items()
            )
        )
        return SpecializedSchedule(
            program=program,
            template=template,
            target=target,
            shape=tuple((axis, sizes[axis]) for axis in program.spec.axes),
            parameters=parameters_cf,
            implementation=plan,
        )
    for axis in inner_axes:
        if axis in supplied:
            t_val = supplied[axis]
            if type(t_val) is not int or t_val <= 0 or t_val > sizes[axis]:
                raise ValueError(f"invalid inner tile {t_val!r} for axis {axis!r}")
            if t_val < sizes[axis]:
                effective_tiles[axis] = t_val
    parameters: list[tuple[str, int]] = [
        (f"tile.{axis}", effective_tiles[axis])
        for axis in (*program.spec.batch_axes, *program.spec.fold_axes)
    ]
    for axis in inner_axes:
        if axis in effective_tiles:
            parameters.append((f"tile.{axis}", effective_tiles[axis]))
    if template.name in {"partial_fold", "partial_scan_checkpoints"}:
        target.require("multi_stage")
        if mode is FoldMode.FULL:
            raise ValueError("FoldMode.FULL cannot be combined with partitioned schedules")
        plan = _build_partitioned_forward_plan(
            program,
            sizes,
            tiles=effective_tiles,
            partition_count=partition_count,
            save_checkpoints=template.name == "partial_scan_checkpoints",
        )
        parameters.append(("partition_count", partition_count))
    elif mode is FoldMode.FULL:
        stage = _build_full_tiled_stage(program, sizes, tiles=effective_tiles)
        plan = TiledPlan((stage,))
    else:
        stage = _build_tiled_stage(program, sizes, tiles=effective_tiles)
        plan = TiledPlan((stage,))
    return SpecializedSchedule(
        program=program,
        template=template,
        target=target,
        shape=tuple((axis, sizes[axis]) for axis in program.spec.axes),
        parameters=tuple(parameters),
        implementation=plan,
    )


def _build_tiled_backward_plan(
    problem: FoldProgram,
    sizes: dict[str, int],
    *,
    loop_axis: str,
    tiles: dict[str, int],
    loop_programs: int = 1,
    program_axes: tuple[str, ...] | None = None,
) -> TiledPlan:
    """Build separate embed and finalize stages sharing hierarchical tiling."""
    region = problem.embed_output_vjp
    if region is None:
        raise ValueError("backward tiled planning requires an embed region")
    next_id = 0

    def value(name: str, node_id: int) -> ScheduledValue:
        nonlocal next_id
        node = region.nodes[node_id]
        result = ScheduledValue(next_id, name, TensorSignature(node.axes, node.dtype))
        next_id += 1
        return result

    bindings = tuple(
        TileBinding(
            name,
            region.nodes[node_id].axes,
            region.nodes[node_id].dtype,
            region.nodes[node_id].axes,
        )
        for name, node_id in region.arguments
    )
    parameters = tuple(value(name, node_id) for name, node_id in region.arguments)
    results = tuple(value(name, node_id) for name, node_id in region.results)
    embed = TiledStage(
        "embed_output_vjp",
        tuple(
            ScheduledAxis(
                axis,
                min(tiles.get(axis, sizes[axis]), sizes[axis]),
                sizes[axis],
            )
            for axis in problem.spec.batch_axes
        ),
        bindings,
        parameters,
        (),
        None,
        (
            ScheduledOperation(
                "call_region",
                parameters,
                results,
                (("region", "embed_output_vjp"),),
            ),
        ),
        tuple(
            ScheduledOperation("store", (item,), (), (("destination", item.name),))
            for item in results
        ),
        tuple(
            AxisPartition(
                axis,
                sizes[axis],
                min(tiles.get(axis, sizes[axis]), sizes[axis]),
                math.ceil(sizes[axis] / min(tiles.get(axis, sizes[axis]), sizes[axis])),
            )
            for axis in problem.spec.batch_axes
        ),
    )
    scheduled = schedule_backward_program(
        problem,
        sizes,
        loop_axis=loop_axis,
        tiles={a: tiles[a] for a in (*problem.spec.batch_axes, *problem.spec.fold_axes) if a in tiles},
        program_axes=program_axes,
        loop_programs=loop_programs,
    )
    finalize = replace(lower_backward_stage(scheduled), name="finalize_map_vjp")
    inner_partitions = tuple(
        AxisPartition(axis, sizes[axis], tiles[axis], 1)
        for axis in problem.spec.resolved_inner_axes
        if axis in tiles and tiles[axis] < sizes[axis]
    )
    if inner_partitions:
        finalize = replace(
            finalize,
            partitions=(*finalize.effective_partitions, *inner_partitions),
        )
    buffer = TiledBuffer(
        "accumulator",
        tuple(
            (name, item.signature)
            for (name, _), item in zip(region.results, results, strict=True)
        ),
    )
    return TiledPlan(
        (embed, finalize),
        (buffer,),
        (StageDependency(embed.name, finalize.name, buffer.name),),
    )


def _build_chunked_frontier_backward_plan(
    problem: FoldProgram,
    sizes: dict[str, int],
    *,
    tiles: dict[str, int],
    chunks: dict[str, int],
    tiled_inner: tuple[str, ...],
) -> TiledPlan:
    """Build a multi-stage backward TiledPlan: embed -> Stage 1 frontier -> Stage 2 groups."""
    from cutilereduce.ir.facts import build_chunked_frontier_plan
    from cutilereduce.ir.passes import (
        realize_contraction_precision,
        specialize_full_domain,
    )

    if problem.embed_output_vjp is None or problem.map_finalize_map_vjp is None:
        raise ValueError("backward scheduling requires embed and finalize regions")
    if problem.requires_prefix:
        raise NotImplementedError(
            "chunked-frontier backward does not support ordered prefix schedules"
        )
    embed_region = problem.embed_output_vjp
    next_id = 0

    def value(name: str, region_obj, node_id: int) -> ScheduledValue:
        nonlocal next_id
        node = region_obj.nodes[node_id]
        result = ScheduledValue(next_id, name, TensorSignature(node.axes, node.dtype))
        next_id += 1
        return result

    embed_bindings = tuple(
        TileBinding(
            name,
            embed_region.nodes[node_id].axes,
            embed_region.nodes[node_id].dtype,
            tuple(
                axis
                for axis in problem.spec.batch_axes
                if axis in embed_region.nodes[node_id].axes
            ),
        )
        for name, node_id in embed_region.arguments
    )
    embed_params = tuple(
        value(name, embed_region, node_id) for name, node_id in embed_region.arguments
    )
    embed_results = tuple(
        value(name, embed_region, node_id) for name, node_id in embed_region.results
    )
    embed = TiledStage(
        "embed_output_vjp",
        tuple(
            ScheduledAxis(
                axis,
                min(tiles.get(axis, sizes[axis]), sizes[axis]),
                sizes[axis],
            )
            for axis in problem.spec.batch_axes
        ),
        embed_bindings,
        embed_params,
        (),
        None,
        (
            ScheduledOperation(
                "call_region",
                embed_params,
                embed_results,
                (("region", "embed_output_vjp"),),
            ),
        ),
        tuple(
            ScheduledOperation("store", (item,), (), (("destination", item.name),))
            for item in embed_results
        ),
        tuple(
            AxisPartition(
                axis,
                sizes[axis],
                min(tiles.get(axis, sizes[axis]), sizes[axis]),
                math.ceil(
                    sizes[axis] / min(tiles.get(axis, sizes[axis]), sizes[axis])
                ),
            )
            for axis in problem.spec.batch_axes
        ),
    )

    outer_axes = (*problem.spec.batch_axes, *problem.spec.fold_axes)
    finalize_region = realize_contraction_precision(problem.map_finalize_map_vjp)
    if all(sizes[a] % tiles[a] == 0 for a in outer_axes):
        finalize_region = specialize_full_domain(finalize_region)
    bwd_globals = frozenset(
        name for name, _ in finalize_region.arguments if not name.startswith("prefix.")
    )
    cf_plan = build_chunked_frontier_plan(
        finalize_region, outer_axes, tiled_inner, global_arguments=bwd_globals
    )

    s1_bindings = tuple(
        TileBinding(
            name,
            finalize_region.nodes[node_id].axes,
            finalize_region.nodes[node_id].dtype,
            tuple(a for a in outer_axes if a in finalize_region.nodes[node_id].axes),
        )
        for name, node_id in finalize_region.arguments
    )
    s1_params = tuple(
        value(name, finalize_region, node_id)
        for name, node_id in finalize_region.arguments
    )
    chunk_items = tuple((a, chunks[a]) for a in outer_axes)
    s1_partitions = tuple(
        AxisPartition(
            a, sizes[a], tiles[a], math.ceil(chunks[a] / tiles[a])
        )
        for a in outer_axes
    ) + tuple(
        AxisPartition(d, sizes[d], tiles[d], 1) for d in tiled_inner
    )
    stage1 = TiledStage(
        "map_finalize_frontier",
        tuple(ScheduledAxis(a, tiles[a], sizes[a]) for a in outer_axes),
        s1_bindings,
        s1_params,
        (),
        None,
        (
            ScheduledOperation(
                "chunked_frontier_stage1",
                s1_params,
                (),
                (
                    ("region", "map_finalize_map_vjp"),
                    ("chunks", chunk_items),
                    ("tiled_inner", tiled_inner),
                    (
                        "stage1_destinations",
                        tuple(
                            r.removeprefix("partial_grad_input.")
                            for r, _ in cf_plan.stage1_results
                        ),
                    ),
                ),
            ),
        ),
        (),
        s1_partitions,
    )

    stage2_stages: list[TiledStage] = []
    arg_name_by_id = {nid: name for name, nid in finalize_region.arguments}
    for g_idx, group in enumerate(cf_plan.stage2_groups):
        used_arg_ids = (*group.untiled_arg_ids, *group.tiled_arg_ids)
        g_bindings = tuple(
            TileBinding(
                arg_name_by_id[aid],
                finalize_region.nodes[aid].axes,
                finalize_region.nodes[aid].dtype,
                tuple(
                    a
                    for a in (*group.grid_outer_axes, *group.grid_inner_axes)
                    if a in finalize_region.nodes[aid].axes
                ),
            )
            for aid in used_arg_ids
        )
        g_params = tuple(
            value(arg_name_by_id[aid], finalize_region, aid) for aid in used_arg_ids
        )
        g_partitions = tuple(
            AxisPartition(
                a,
                sizes[a],
                tiles[a],
                math.ceil(chunks[a] / tiles[a]) if a in group.grid_outer_axes else 1,
            )
            for a in outer_axes
        ) + tuple(
            AxisPartition(
                d,
                sizes[d],
                tiles[d],
                math.ceil(sizes[d] / tiles[d]) if d in group.grid_inner_axes else 1,
            )
            for d in tiled_inner
        )
        destinations = tuple(
            r.removeprefix("partial_grad_input.") for r, _ in group.results
        )
        stage2_stages.append(
            TiledStage(
                group.name,
                tuple(
                    ScheduledAxis(a, tiles[a], sizes[a])
                    for a in (*group.grid_outer_axes, *group.grid_inner_axes)
                ),
                g_bindings,
                g_params,
                (),
                None,
                (
                    ScheduledOperation(
                        "chunked_frontier_stage2",
                        g_params,
                        (),
                        (
                            ("group_index", g_idx),
                            ("chunks", chunk_items),
                            ("tiled_inner", tiled_inner),
                            ("grid_outer", group.grid_outer_axes),
                            ("grid_inner", group.grid_inner_axes),
                            ("k_outer", group.k_outer_axes),
                            ("frontier_ids", group.frontier_ids),
                            ("destinations", destinations),
                        ),
                    ),
                ),
                (),
                g_partitions,
            )
        )

    acc_buffer = TiledBuffer(
        "accumulator",
        tuple(
            (name, item.signature)
            for (name, _), item in zip(embed_region.results, embed_results, strict=True)
        ),
    )
    frontier_buffer = TiledBuffer(
        "frontier_chunk",
        tuple(
            (f"frontier.{fv.node_id}", TensorSignature(fv.axes, fv.storage_dtype))
            for fv in cf_plan.frontier_values
        ),
    )
    deps = [StageDependency(embed.name, stage1.name, acc_buffer.name)]
    for s2 in stage2_stages:
        deps.append(StageDependency(stage1.name, s2.name, frontier_buffer.name))
    return TiledPlan(
        (embed, stage1, *stage2_stages),
        (acc_buffer, frontier_buffer),
        tuple(deps),
    )


def specialize_cutile_backward_schedule(
    program: FoldProgram,
    template,
    sizes: dict[str, int],
    *,
    loop_axis: str,
    tiles: dict[str, int] | None = None,
    loop_programs: int = 1,
    program_axes: tuple[str, ...] | None = None,
    target: ExecutionTarget | None = None,
    backward_frontier: int = 1,
    chunks: dict[str, int] | None = None,
) -> SpecializedSchedule:
    """Bind a backward template to CuTile dimensions and a concrete stage DAG."""
    from cutilereduce.planning.templates import build_schedule_space

    space = build_schedule_space(program)
    if template not in space.backward:
        raise ValueError(
            "backward schedule must belong to the program's schedule space"
        )
    if set(sizes) != set(program.spec.axes):
        raise ValueError("sizes must define every logical axis exactly once")
    if any(type(value) is not int or value <= 0 for value in sizes.values()):
        raise ValueError("all logical extents must be positive integers")
    target = target or ExecutionTarget(
        "cutile",
        frozenset(
            {"tensor_regions", "tiled_loops", "multi_stage", "relaxed_atomic_add"}
        ),
        supported_schedules=frozenset({"online", "independent", "prefix"}),
    )
    if target.name != "cutile":
        raise ValueError("specialize_cutile_backward_schedule requires CuTile")
    target.require("tensor_regions", "tiled_loops", "multi_stage")
    if not target.supports_schedule(template.name):
        raise NotImplementedError(f"CuTile target does not support {template.name!r}")
    scheduled_axes = (*program.spec.batch_axes, *program.spec.fold_axes)
    inner_axes = program.spec.resolved_inner_axes
    supplied = dict(tiles or {})
    outer_tiles = {a: supplied[a] for a in scheduled_axes if a in supplied}
    effective_tiles = target.bind_tiles(sizes, scheduled_axes, outer_tiles or None)
    if backward_frontier == 2:
        from cutilereduce.planning.analysis import tilable_inner_axes

        _, bwd_inner = tilable_inner_axes(program)
        if not bwd_inner:
            raise ValueError("chunked-frontier backward requires tilable inner axes")
        for axis in bwd_inner:
            t_val = supplied.get(axis, sizes[axis])
            if type(t_val) is not int or t_val <= 0 or t_val > sizes[axis]:
                raise ValueError(f"invalid inner tile {t_val!r} for axis {axis!r}")
            effective_tiles[axis] = t_val
        supplied_chunks = dict(chunks or {})
        effective_chunks: dict[str, int] = {}
        for axis in scheduled_axes:
            c_val = supplied_chunks.get(axis, sizes[axis])
            if type(c_val) is not int or c_val < effective_tiles[axis] or c_val > sizes[axis]:
                raise ValueError(f"invalid chunk size {c_val!r} for axis {axis!r}")
            if c_val < sizes[axis] and c_val % effective_tiles[axis] != 0:
                raise ValueError(
                    f"chunk size {c_val} for axis {axis!r} must be a multiple of tile {effective_tiles[axis]}"
                )
            effective_chunks[axis] = c_val
        implementation = _build_chunked_frontier_backward_plan(
            program,
            sizes,
            tiles=effective_tiles,
            chunks=effective_chunks,
            tiled_inner=bwd_inner,
        )
        parameters = (
            tuple((f"tile.{axis}", value) for axis, value in effective_tiles.items())
            + (("backward_frontier", 2),)
            + tuple((f"chunk.{axis}", value) for axis, value in effective_chunks.items())
        )
        return SpecializedSchedule(
            program,
            template,
            target,
            tuple((axis, sizes[axis]) for axis in program.spec.axes),
            parameters,
            implementation,
        )

    for axis in inner_axes:
        if axis in supplied:
            t_val = supplied[axis]
            if type(t_val) is not int or t_val <= 0 or t_val > sizes[axis]:
                raise ValueError(f"invalid inner tile {t_val!r} for axis {axis!r}")
            if t_val < sizes[axis]:
                effective_tiles[axis] = t_val
    implementation = _build_tiled_backward_plan(
        program,
        sizes,
        loop_axis=loop_axis,
        tiles=effective_tiles,
        loop_programs=loop_programs,
        program_axes=program_axes,
    )
    parameters = tuple(
        (f"tile.{axis}", value) for axis, value in effective_tiles.items()
    )
    parameters += (("loop_programs", loop_programs),)
    return SpecializedSchedule(
        program,
        template,
        target,
        tuple((axis, sizes[axis]) for axis in program.spec.axes),
        parameters,
        implementation,
    )
