"""cuTile forward kernel emission (online, full, partitioned, and chunked-frontier)."""

from __future__ import annotations

from cutilereduce.compiler.operator import FoldProgram
from cutilereduce.ir.facts import build_inner_axis_plan
from cutilereduce.ir.passes import realize_contraction_precision
from cutilereduce.planning.ssa import SpecializedSchedule, TiledPlan, TiledStage

from ._codegen_common import (
    _axis_index_arguments,
    _binding_load,
    _emit_loop_structure,
    _initial_carrier_lines,
    _initial_state_lines,
    _monotonic_loop_upper_bound,
    _outer_coord_axes_for_plan,
    _physical_valid_lines,
    _specialize_stage_region,
    _tile_mask_guard,
    _tiled_inner_axes,
)
from ._codegen_frontier import _emit_chunked_frontier_forward
from .regions import (
    _emit_region,
    _identifier,
    _shape,
    _tuple,
)


def _emit_full_forward_source(
    problem: FoldProgram,
    stage: TiledStage,
    sizes: dict[str, int],
    *,
    save_execution: bool,
) -> str:
    if (
        stage.loop is not None
        or len(stage.initialization) != 1
        or len(stage.epilogue) != 1
    ):
        raise NotImplementedError("FoldMode.FULL emission expects one map_fold stage")
    regions = {
        "map_fold": _specialize_stage_region(problem.map_fold, stage, problem),
        "project_output": problem.project_output,
    }
    tiles = {partition.axis: partition.tile for partition in stage.effective_partitions}
    tiled_inner = _tiled_inner_axes(problem, stage)
    inner_set = set(problem.spec.resolved_inner_axes)
    inner_plan = (
        build_inner_axis_plan(
            regions["map_fold"],
            tiled_inner,
            global_arguments=frozenset(b.name for b in stage.bindings),
        )
        if tiled_inner
        else None
    )
    if inner_plan is not None and inner_plan.phase2_groups:
        raise NotImplementedError(
            "FoldMode.FULL forward inner-axis tiling requires reduce-only inner axes"
        )
    tiled_arg_set = set(inner_plan.tiled_arguments) if inner_plan is not None else set()
    outer_coord_axes = (
        _outer_coord_axes_for_plan(regions["map_fold"], inner_plan, tiles, inner_set)
        if inner_plan is not None
        else ()
    )
    helpers = [
        _emit_region(
            "map_fold",
            regions["map_fold"],
            sizes,
            tiles,
            inner_plan=inner_plan,
            outer_coord_axes=outer_coord_axes,
        ),
        _emit_region("project_output", regions["project_output"], sizes, tiles),
    ]
    buffers = tuple(binding.name for binding in stage.bindings)
    destinations = tuple(
        dict(commit.attributes)["destination"] for commit in stage.commits
    )
    carrier_positions = {
        name: index
        for index, (name, _) in enumerate(regions["map_fold"].results)
    }
    project_state = ", ".join(
        f"state[{carrier_positions[name]}]"
        for name, _ in regions["project_output"].arguments
    )
    parameters = ", ".join(
        (
            *buffers,
            *(f"out_{name.replace('.', '_')}" for name in destinations),
            *(
                f"saved_{name.replace('.', '_')}"
                for name, _ in problem.map_fold.results
                if save_execution
            ),
        )
    )
    partition_by_axis = {
        value.axis: value for value in stage.effective_partitions
    }
    lines = ["@ct.kernel", f"def {stage.name}({parameters}):", "    pid = ct.bid(0)"]
    coordinates: dict[str, str] = {}
    for partition in stage.grid_partitions:
        coordinate = f"program_{partition.axis}"
        lines.extend(
            (
                f"    {coordinate} = pid % {partition.programs}",
                f"    pid = pid // {partition.programs}",
            )
        )
        coordinates[partition.axis] = coordinate
    fold_axis = problem.spec.fold_axes[0]
    tile_coordinates = {**coordinates, fold_axis: "0"}
    has_domain_valid = any(
        n.op == "domain_valid" for n in regions["map_fold"].nodes
    )
    if has_domain_valid:
        lines.extend(
            f"    {line}"
            for line in _physical_valid_lines(
                (*problem.spec.batch_axes, *problem.spec.fold_axes),
                partition_by_axis,
                tile_coordinates,
            )
        )
    for binding in stage.bindings:
        if binding.name in tiled_arg_set:
            continue
        lines.append(
            _binding_load(
                binding,
                indent="    ",
                coordinates=tile_coordinates,
                sizes=sizes,
                tiles=tiles,
            )
        )
    call_args = [
        _identifier(binding.name)
        if binding.name in tiled_arg_set
        else f"tile_{binding.name.replace('.', '_')}"
        for binding in stage.bindings
    ]
    call_args.extend(
        _axis_index_arguments(
            regions["map_fold"], partition_by_axis, tile_coordinates, sizes
        )
    )
    if has_domain_valid:
        call_args.append("physical_valid")
    call_args.extend(tile_coordinates.get(axis, "0") for axis in outer_coord_axes)
    lines.append(f"    state = map_fold({', '.join(call_args)})")
    lines.append(f"    visible = project_output({project_state})")
    owner_indices = tuple(
        coordinates.get(axis, "0") for axis in problem.spec.batch_axes
    )
    for index, destination in enumerate(destinations):
        result = problem.project_output.nodes[
            dict(problem.project_output.results)[destination]
        ]
        shape = _shape(result.axes, sizes, tiles)
        indices = tuple(coordinates.get(axis, "0") for axis in result.axes)
        lines.append(
            f"    ct.store(out_{destination.replace('.', '_')}, "
            f"{_tuple(indices or owner_indices)}, "
            f"ct.reshape(visible[{index}], {_tuple(shape)}))"
        )
    if save_execution:
        for name, node_id in problem.map_fold.results:
            node = problem.map_fold.nodes[node_id]
            indices = tuple(coordinates.get(axis, "0") for axis in node.axes)
            shape = _shape(node.axes, sizes, tiles)
            lines.append(
                f"    ct.store(saved_{name.replace('.', '_')}, {_tuple(indices)}, "
                f"ct.reshape(state[{carrier_positions[name]}], {_tuple(shape)}))"
            )
    source = "\n\n".join(("import cuda.tile as ct", *helpers, "\n".join(lines)))
    compile(source, "<generated-cutile>", "exec")
    return source

def _emit_partitioned_forward_source(
    problem: FoldProgram,
    stage0: TiledStage,
    stage1: TiledStage,
    sizes: dict[str, int],
    *,
    save_execution: bool,
    save_checkpoints: bool,
) -> str:
    loop = stage0.loop
    if loop is None or len(stage1.epilogue) != 2:
        raise NotImplementedError(
            "partitioned CuTile forward emission expects partial_map_fold + combine/scan"
        )
    combine_attrs = dict(stage1.epilogue[0].attributes)
    partition_count = int(combine_attrs["partition_count"])
    regions = {
        "execution_identity": problem.execution_identity,
        "map_fold_combine": _specialize_stage_region(
            problem.map_fold_combine, stage0, problem
        ),
        "execution_combine": realize_contraction_precision(problem.execution_combine),
        "project_output": problem.project_output,
    }
    tiles = {
        partition.axis: partition.tile
        for partition in stage0.effective_partitions
    }
    tiled_inner0 = _tiled_inner_axes(problem, stage0)
    inner_set = set(problem.spec.resolved_inner_axes)
    inner_plan0 = (
        build_inner_axis_plan(
            regions["map_fold_combine"],
            tiled_inner0,
            global_arguments=frozenset(b.name for b in stage0.bindings),
        )
        if tiled_inner0
        else None
    )
    if inner_plan0 is not None and inner_plan0.phase2_groups:
        raise NotImplementedError(
            "partitioned forward inner-axis tiling requires reduce-only inner axes"
        )
    tiled_arg_set0 = (
        set(inner_plan0.tiled_arguments) if inner_plan0 is not None else set()
    )
    outer_coord_axes0 = (
        _outer_coord_axes_for_plan(
            regions["map_fold_combine"], inner_plan0, tiles, inner_set
        )
        if inner_plan0 is not None
        else ()
    )
    helpers = [
        _emit_region(
            name,
            region,
            sizes,
            tiles,
            inner_plan=inner_plan0 if name == "map_fold_combine" else None,
            outer_coord_axes=outer_coord_axes0 if name == "map_fold_combine" else (),
        )
        for name, region in regions.items()
    ]
    identity_positions = {
        name: index
        for index, (name, _) in enumerate(regions["execution_identity"].results)
    }

    # --- Kernel 0: partial_map_fold ---
    buffers0 = tuple(binding.name for binding in stage0.bindings)
    partial_names = tuple(
        f"partial_{name.replace('.', '_')}" for name, _ in problem.map_fold.results
    )
    params0 = ", ".join((*buffers0, *partial_names))
    loop_partition = next(
        value
        for value in stage0.effective_partitions
        if value.axis == loop.axis.axis
    )
    partition_by_axis = {
        value.axis: value for value in stage0.effective_partitions
    }
    lines0 = ["@ct.kernel", f"def {stage0.name}({params0}):", "    pid = ct.bid(0)"]
    coordinates0: dict[str, str] = {}
    for partition in stage0.grid_partitions:
        coordinate = f"program_{partition.axis}"
        lines0.extend(
            (
                f"    {coordinate} = pid % {partition.programs}",
                f"    pid = pid // {partition.programs}",
            )
        )
        coordinates0[partition.axis] = coordinate
    loop_coordinate = coordinates0.get(loop_partition.axis, "0")
    tightened0 = _monotonic_loop_upper_bound(
        problem.map_fold, loop_partition, partition_by_axis, coordinates0
    )
    preamble0, for_header0, has_extra0, base = _emit_loop_structure(
        loop_partition, loop_coordinate, tightened_bound=tightened0
    )
    lines0.extend(
        (
            *preamble0,
            *_initial_state_lines(
                regions["execution_identity"],
                regions["map_fold_combine"],
                sizes,
                tiles,
            ),
        )
    )
    lines0.extend(
        _binding_load(
            binding,
            indent="    ",
            coordinates=coordinates0,
            sizes=sizes,
            tiles=tiles,
        )
        for binding in stage0.resident_bindings
        if binding.name not in tiled_arg_set0
    )
    lines0.extend(for_header0)
    has_domain_valid0 = any(
        n.op == "domain_valid" for n in regions["map_fold_combine"].nodes
    )

    def load_lines0(indent: str) -> list[str]:
        tile_coordinates = {**coordinates0, loop_partition.axis: "loop_tile"}
        result: list[str] = []
        region = regions["map_fold_combine"]
        guard = (
            None
            if tightened0 is not None
            else _tile_mask_guard(problem.map_fold, partition_by_axis, tile_coordinates)
        )
        body_indent = indent
        if guard is not None:
            result.append(f"{indent}if {guard}:")
            body_indent += "    "
        if has_domain_valid0:
            result.extend(
                f"{body_indent}{line}"
                for line in _physical_valid_lines(
                    (*problem.spec.batch_axes, *problem.spec.fold_axes),
                    partition_by_axis,
                    tile_coordinates,
                )
            )
        for binding in stage0.streamed_bindings:
            if binding.name in tiled_arg_set0:
                continue
            result.append(
                _binding_load(
                    binding,
                    indent=body_indent,
                    coordinates=tile_coordinates,
                    sizes=sizes,
                    tiles=tiles,
                )
            )
        arguments = [
            _identifier(binding.name)
            if binding.name in tiled_arg_set0
            else f"tile_{binding.name.replace('.', '_')}"
            for binding in stage0.bindings
        ]
        arguments.append("*state")
        arguments.extend(
            _axis_index_arguments(
                region, partition_by_axis, tile_coordinates, sizes
            )
        )
        if has_domain_valid0:
            arguments.append("physical_valid")
        arguments.extend(tile_coordinates.get(axis, "0") for axis in outer_coord_axes0)
        result.append(
            f"{body_indent}state = map_fold_combine({', '.join(arguments)})"
        )
        return result

    lines0.extend(load_lines0("        "))
    if has_extra0:
        lines0.extend(
            (
                "    if loop_extra:",
                f"        loop_tile = loop_offset + {base}",
            )
        )
        lines0.extend(load_lines0("        "))
    for name, node_id in problem.map_fold.results:
        node = problem.map_fold.nodes[node_id]
        shape = _shape(node.axes, sizes, tiles)
        indices = (
            loop_coordinate,
            *(coordinates0.get(axis, "0") for axis in node.axes),
        )
        lines0.append(
            f"    ct.store(partial_{name.replace('.', '_')}, {_tuple(indices)}, "
            f"ct.reshape(state[{identity_positions[name]}], {_tuple((1, *shape))}))"
        )

    # --- Kernel 1: combine_partials / scan_partials ---
    destinations1 = tuple(
        dict(commit.attributes)["destination"] for commit in stage1.commits
    )
    params1 = ", ".join(
        (
            *partial_names,
            *(f"out_{name.replace('.', '_')}" for name in destinations1),
            *(
                f"saved_{name.replace('.', '_')}"
                for name, _ in problem.map_fold.results
                if save_execution
            ),
            *(
                f"checkpoint_{name.replace('.', '_')}"
                for name, _ in problem.map_fold.results
                if save_checkpoints
            ),
        )
    )
    lines1 = ["@ct.kernel", f"def {stage1.name}({params1}):", "    pid = ct.bid(0)"]
    coordinates1: dict[str, str] = {}
    for partition in stage1.grid_partitions:
        coordinate = f"program_{partition.axis}"
        lines1.extend(
            (
                f"    {coordinate} = pid % {partition.programs}",
                f"    pid = pid // {partition.programs}",
            )
        )
        coordinates1[partition.axis] = coordinate
    carrier_positions = {
        name: index
        for index, (name, _) in enumerate(problem.map_fold.results)
    }
    if not save_checkpoints and partition_count >= 1:
        init_parts = []
        for index, (name, node_id) in enumerate(problem.map_fold.results):
            node = problem.map_fold.nodes[node_id]
            shape = _shape(node.axes, sizes, tiles)
            indices = ("0", *(coordinates1.get(axis, "0") for axis in node.axes))
            lines1.append(
                f"    init_{index} = ct.reshape(ct.load(partial_{name.replace('.', '_')}, "
                f"{_tuple(indices)}, {_tuple((1, *shape))}, padding_mode=ct.PaddingMode.ZERO), {_tuple(shape)})"
            )
            init_parts.append(f"init_{index}")
        lines1.append(f"    state = {_tuple(tuple(init_parts))}")
        if partition_count > 1:
            lines1.append(f"    for part_idx in range(1, {partition_count}):")
            for index, (name, node_id) in enumerate(problem.map_fold.results):
                node = problem.map_fold.nodes[node_id]
                shape = _shape(node.axes, sizes, tiles)
                indices = (
                    "part_idx",
                    *(coordinates1.get(axis, "0") for axis in node.axes),
                )
                lines1.append(
                    f"        part_{index} = ct.reshape(ct.load(partial_{name.replace('.', '_')}, "
                    f"{_tuple(indices)}, {_tuple((1, *shape))}, padding_mode=ct.PaddingMode.ZERO), {_tuple(shape)})"
                )
            combine_args = []
            for arg_name, _ in regions["execution_combine"].arguments:
                side, suffix = arg_name.split(".", 1)
                c_idx = carrier_positions[f"execution.{suffix}"]
                combine_args.append(f"state[{c_idx}]" if side == "left" else f"part_{c_idx}")
            lines1.append(f"        state = execution_combine({', '.join(combine_args)})")
    else:
        lines1.extend(
            _initial_carrier_lines(
                regions["execution_identity"], problem.map_fold, sizes, tiles
            )
        )
        lines1.append(f"    for part_idx in range({partition_count}):")
        if save_checkpoints:
            for name, node_id in problem.map_fold.results:
                node = problem.map_fold.nodes[node_id]
                shape = _shape(node.axes, sizes, tiles)
                indices = (
                    "part_idx",
                    *(coordinates1.get(axis, "0") for axis in node.axes),
                )
                lines1.append(
                    f"        ct.store(checkpoint_{name.replace('.', '_')}, {_tuple(indices)}, "
                    f"ct.reshape(state[{carrier_positions[name]}], {_tuple((1, *shape))}))"
                )
        for index, (name, node_id) in enumerate(problem.map_fold.results):
            node = problem.map_fold.nodes[node_id]
            shape = _shape(node.axes, sizes, tiles)
            indices = (
                "part_idx",
                *(coordinates1.get(axis, "0") for axis in node.axes),
            )
            lines1.append(
                f"        part_{index} = ct.reshape(ct.load(partial_{name.replace('.', '_')}, "
                f"{_tuple(indices)}, {_tuple((1, *shape))}, padding_mode=ct.PaddingMode.ZERO), {_tuple(shape)})"
            )
        combine_args = []
        for arg_name, _ in regions["execution_combine"].arguments:
            side, suffix = arg_name.split(".", 1)
            c_idx = carrier_positions[f"execution.{suffix}"]
            combine_args.append(f"state[{c_idx}]" if side == "left" else f"part_{c_idx}")
        lines1.append(f"        state = execution_combine({', '.join(combine_args)})")

    project_state = ", ".join(
        f"state[{carrier_positions[name]}]"
        for name, _ in regions["project_output"].arguments
    )
    lines1.append(f"    visible = project_output({project_state})")
    owner_indices = tuple(
        coordinates1.get(axis, "0") for axis in problem.spec.batch_axes
    )
    for index, destination in enumerate(destinations1):
        result = problem.project_output.nodes[
            dict(problem.project_output.results)[destination]
        ]
        shape = _shape(result.axes, sizes, tiles)
        indices = tuple(coordinates1.get(axis, "0") for axis in result.axes)
        lines1.append(
            f"    ct.store(out_{destination.replace('.', '_')}, "
            f"{_tuple(indices or owner_indices)}, "
            f"ct.reshape(visible[{index}], {_tuple(shape)}))"
        )
    if save_execution:
        for name, node_id in problem.map_fold.results:
            node = problem.map_fold.nodes[node_id]
            indices = tuple(coordinates1.get(axis, "0") for axis in node.axes)
            shape = _shape(node.axes, sizes, tiles)
            lines1.append(
                f"    ct.store(saved_{name.replace('.', '_')}, {_tuple(indices)}, "
                f"ct.reshape(state[{carrier_positions[name]}], {_tuple(shape)}))"
            )

    source = "\n\n".join(
        ("import cuda.tile as ct", *helpers, "\n".join(lines0), "\n".join(lines1))
    )
    compile(source, "<generated-cutile>", "exec")
    return source

def emit_cutile_source(
    specialized: SpecializedSchedule,
    *,
    save_execution: bool = False,
    save_checkpoints: bool | None = None,
) -> str:
    """Emit cuTile source from a self-contained specialized schedule."""
    if getattr(specialized.target, "name", specialized.target) != "cutile":
        raise ValueError("emit_cutile_source requires a CuTile schedule")
    if not isinstance(specialized.program, FoldProgram):
        raise TypeError("specialized schedule does not contain a FoldProgram")
    if not isinstance(specialized.implementation, TiledPlan):
        raise TypeError("specialized schedule does not contain a TiledPlan")
    problem = specialized.program
    sizes = dict(specialized.shape)
    if set(sizes) != set(problem.spec.axes):
        raise ValueError("sizes must define every logical axis exactly once")
    stages = specialized.implementation.stages
    if any(b.name == "frontier_chunk" for b in specialized.implementation.buffers):
        return _emit_chunked_frontier_forward(
            problem,
            stages[0],
            stages[1:],
            sizes,
            save_execution=save_execution,
        )
    if len(stages) == 2:
        has_ckpt_buf = any(
            b.name == "checkpoint_execution"
            for b in specialized.implementation.buffers
        )
        return _emit_partitioned_forward_source(
            problem,
            stages[0],
            stages[1],
            sizes,
            save_execution=save_execution,
            save_checkpoints=has_ckpt_buf
            if save_checkpoints is None
            else save_checkpoints,
        )
    if len(stages) != 1:
        raise NotImplementedError(
            "forward CuTile emission expects one or two stages"
        )
    stage = stages[0]
    loop = stage.loop
    if loop is None:
        return _emit_full_forward_source(
            problem, stage, sizes, save_execution=save_execution
        )
    if (
        len(stage.initialization) != 1
        or len(loop.body) != 1
        or len(stage.epilogue) != 1
    ):
        raise NotImplementedError(
            "initial cuTile emitter supports the fold-stage shape"
        )
    regions = {
        "execution_identity": problem.execution_identity,
        "map_fold_combine": _specialize_stage_region(
            problem.map_fold_combine, stage, problem
        ),
        "project_output": problem.project_output,
    }
    tiles = {partition.axis: partition.tile for partition in stage.effective_partitions}
    tiled_inner = _tiled_inner_axes(problem, stage)
    inner_set = set(problem.spec.resolved_inner_axes)
    inner_plan = (
        build_inner_axis_plan(
            regions["map_fold_combine"],
            tiled_inner,
            global_arguments=frozenset(b.name for b in stage.bindings),
        )
        if tiled_inner
        else None
    )
    if inner_plan is not None and inner_plan.phase2_groups:
        raise NotImplementedError(
            "online forward inner-axis tiling requires reduce-only inner axes"
        )
    tiled_arg_set = set(inner_plan.tiled_arguments) if inner_plan is not None else set()
    outer_coord_axes = (
        _outer_coord_axes_for_plan(
            regions["map_fold_combine"], inner_plan, tiles, inner_set
        )
        if inner_plan is not None
        else ()
    )
    helpers = [
        _emit_region(
            name,
            region,
            sizes,
            tiles,
            inner_plan=inner_plan if name == "map_fold_combine" else None,
            outer_coord_axes=outer_coord_axes if name == "map_fold_combine" else (),
        )
        for name, region in regions.items()
    ]
    buffers = tuple(binding.name for binding in stage.bindings)
    destinations = tuple(
        dict(commit.attributes)["destination"] for commit in stage.commits
    )
    identity_positions = {
        name: index for index, (name, _) in enumerate(regions["execution_identity"].results)
    }
    try:
        project_state = ", ".join(
            f"state[{identity_positions[name]}]"
            for name, _ in regions["project_output"].arguments
        )
    except KeyError as error:
        raise ValueError(
            "project output requires an execution field not produced by identity"
        ) from error
    parameters = ", ".join(
        (*buffers, *(f"out_{name.replace('.', '_')}" for name in destinations),
         *(f"saved_{name.replace('.', '_')}" for name, _ in problem.map_fold.results
           if save_execution))
    )
    grid = stage.grid_partitions
    loop_partition = next(
        value for value in stage.effective_partitions if value.axis == loop.axis.axis
    )
    partition_by_axis = {value.axis: value for value in stage.effective_partitions}
    lines = ["@ct.kernel", f"def {stage.name}({parameters}):", "    pid = ct.bid(0)"]
    coordinates: dict[str, str] = {}
    for partition in grid:
        coordinate = f"program_{partition.axis}"
        lines.extend(
            (
                f"    {coordinate} = pid % {partition.programs}",
                f"    pid = pid // {partition.programs}",
            )
        )
        coordinates[partition.axis] = coordinate
    loop_coordinate = coordinates.get(loop_partition.axis, "0")
    tightened = _monotonic_loop_upper_bound(
        problem.map_fold, loop_partition, partition_by_axis, coordinates
    )
    preamble, for_header, has_extra, base = _emit_loop_structure(
        loop_partition, loop_coordinate, tightened_bound=tightened
    )
    lines.extend(
        (
            *preamble,
            *_initial_state_lines(
                regions["execution_identity"],
                regions["map_fold_combine"],
                sizes,
                tiles,
            ),
        )
    )
    lines.extend(
        _binding_load(
            binding,
            indent="    ",
            coordinates=coordinates,
            sizes=sizes,
            tiles=tiles,
        )
        for binding in stage.resident_bindings
        if binding.name not in tiled_arg_set
    )
    lines.extend(for_header)
    has_domain_valid = any(
        n.op == "domain_valid" for n in regions["map_fold_combine"].nodes
    )

    def load_lines(indent: str) -> list[str]:
        tile_coordinates = {**coordinates, loop_partition.axis: "loop_tile"}
        result: list[str] = []
        region = regions["map_fold_combine"]
        guard = (
            None
            if tightened is not None
            else _tile_mask_guard(problem.map_fold, partition_by_axis, tile_coordinates)
        )
        body_indent = indent
        if guard is not None:
            result.append(f"{indent}if {guard}:")
            body_indent += "    "
        if has_domain_valid:
            result.extend(
                f"{body_indent}{line}"
                for line in _physical_valid_lines(
                    (*problem.spec.batch_axes, *problem.spec.fold_axes),
                    partition_by_axis,
                    tile_coordinates,
                )
            )
        for binding in stage.streamed_bindings:
            if binding.name in tiled_arg_set:
                continue
            result.append(
                _binding_load(
                    binding,
                    indent=body_indent,
                    coordinates=tile_coordinates,
                    sizes=sizes,
                    tiles=tiles,
                )
            )
        arguments = [
            _identifier(binding.name)
            if binding.name in tiled_arg_set
            else f"tile_{binding.name.replace('.', '_')}"
            for binding in stage.bindings
        ]
        arguments.append("*state")
        arguments.extend(
            _axis_index_arguments(region, partition_by_axis, tile_coordinates, sizes)
        )
        if has_domain_valid:
            arguments.append("physical_valid")
        arguments.extend(tile_coordinates.get(axis, "0") for axis in outer_coord_axes)
        result.append(f"{body_indent}state = map_fold_combine({', '.join(arguments)})")
        return result

    lines.extend(load_lines("        "))
    if has_extra:
        lines.extend(
            (
                "    if loop_extra:",
                f"        loop_tile = loop_offset + {base}",
            )
        )
        lines.extend(load_lines("        "))
    lines.append(f"    visible = project_output({project_state})")
    owner_indices = tuple(
        coordinates.get(axis, "0") for axis in problem.spec.batch_axes
    )
    for index, destination in enumerate(destinations):
        result = problem.project_output.nodes[
            dict(problem.project_output.results)[destination]
        ]
        shape = _shape(result.axes, sizes, tiles)
        indices = tuple(coordinates.get(axis, "0") for axis in result.axes)
        lines.append(
            f"    ct.store(out_{destination.replace('.', '_')}, "
            f"{_tuple(indices or owner_indices)}, "
            f"ct.reshape(visible[{index}], {_tuple(shape)}))"
        )
    if save_execution:
        for name, node_id in problem.map_fold.results:
            node = problem.map_fold.nodes[node_id]
            indices = tuple(coordinates.get(axis, "0") for axis in node.axes)
            shape = _shape(node.axes, sizes, tiles)
            lines.append(
                f"    ct.store(saved_{name.replace('.', '_')}, {_tuple(indices)}, "
                f"ct.reshape(state[{identity_positions[name]}], {_tuple(shape)}))"
            )
    source = "\n\n".join(
        (
            "import cuda.tile as ct",
            *helpers,
            "\n".join(lines),
        )
    )
    compile(source, "<generated-cutile>", "exec")
    return source
