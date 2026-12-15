"""cuTile Python source emission for target-neutral tiled stages."""

from __future__ import annotations

from typing import Any

from cutilereduce.ir.core import TensorRegion
from cutilereduce.ir.facts import (
    InnerAxisPlan,
    build_chunked_frontier_plan,
    build_forward_chunked_frontier_plan,
    build_inner_axis_plan,
    slice_region_by_results,
)
from cutilereduce.compiler.operator import FoldProgram
from cutilereduce.ir.passes import (
    CompoundIntervalGuard,
    IntervalEndpoint,
    IntervalGuard,
    build_tile_mask_guard,
    realize_contraction_precision,
    specialize_full_domain,
)
from cutilereduce.planning.ssa import (
    ScheduledOperation,
    SpecializedSchedule,
    TiledPlan,
    TiledStage,
)


from .regions import (
    _CT_DTYPE,
    _eligible_mma_accumulator_plans,
    _eligible_mma_accumulator_results,
    _emit_phase2_group,
    _emit_region,
    _identifier,
    _literal,
    _shape,
    _tuple,
)


def _called_region(operation: ScheduledOperation) -> str:
    region = dict(operation.attributes).get("region")
    if operation.op != "call_region" or not isinstance(region, str):
        raise ValueError("cuTile stage lowering expected a named region call")
    return region


def _axis_index_arguments(
    region: TensorRegion,
    partitions: dict[str, Any],
    tile_coordinates: dict[str, str],
    sizes: dict[str, int],
) -> tuple[str, ...]:
    result = []
    for node in region.nodes:
        if node.op != "axis_index":
            continue
        axis = node.attribute("axis")
        partition = partitions.get(axis)
        if partition is None:
            result.append(f"ct.arange({sizes[axis]}, dtype={_CT_DTYPE[node.dtype]})")
        else:
            coordinate = tile_coordinates.get(axis, "0")
            result.append(
                f"({coordinate} * {partition.tile} + "
                f"ct.arange({partition.tile}, dtype={_CT_DTYPE[node.dtype]}))"
            )
    return tuple(result)


def _physical_valid_lines(
    axes: tuple[str, ...],
    partitions: dict[str, Any],
    tile_coordinates: dict[str, str],
) -> list[str]:
    lines = []
    terms = []
    for dimension, axis in enumerate(axes):
        partition = partitions[axis]
        coordinate = tile_coordinates.get(axis, "0")
        shape = tuple(
            partition.tile if index == dimension else 1 for index in range(len(axes))
        )
        name = f"valid_{axis}"
        lines.append(
            f"{name} = ct.reshape(({coordinate} * {partition.tile} + "
            f"ct.arange({partition.tile}, dtype=ct.int32)) < {partition.extent}, {_tuple(shape)})"
        )
        terms.append(name)
    lines.append(f"physical_valid = {' & '.join(terms)}")
    return lines


_CT_GUARD_OPS = {"lt": "<", "le": "<=", "gt": ">", "ge": ">=", "eq": "==", "ne": "!="}


def _tiled_inner_axes(problem: FoldProgram, stage: TiledStage) -> tuple[str, ...]:
    inner_set = set(problem.spec.resolved_inner_axes)
    return tuple(
        p.axis
        for p in stage.effective_partitions
        if p.axis in inner_set and p.tile < p.extent
    )


def _outer_coord_axes_for_plan(
    region: TensorRegion,
    inner_plan: InnerAxisPlan,
    tiles: dict[str, int],
    inner_axes: set[str],
) -> tuple[str, ...]:
    tiled_args = set(inner_plan.tiled_arguments)
    axes: list[str] = []
    for arg_name, node_id in region.arguments:
        if arg_name not in tiled_args:
            continue
        for axis in region.nodes[node_id].axes:
            if axis in tiles and axis not in inner_axes and axis not in axes:
                axes.append(axis)
    return tuple(axes)


def _is_full_domain(stage: TiledStage, problem: FoldProgram | None = None) -> bool:
    """Return True when every tiled outer axis divides its logical extent evenly."""
    inner_set = set(problem.spec.resolved_inner_axes) if problem is not None else set()
    return all(
        partition.extent % partition.tile == 0
        for partition in stage.effective_partitions
        if partition.axis not in inner_set
    )


def _specialize_stage_region(
    region: TensorRegion, stage: TiledStage, problem: FoldProgram | None = None
) -> TensorRegion:
    region = realize_contraction_precision(region)
    if _is_full_domain(stage, problem):
        region = specialize_full_domain(region)
    return region


def _render_endpoint(
    endpoint: IntervalEndpoint,
    partitions: dict[str, Any],
    tile_coordinates: dict[str, str],
) -> str | None:
    if endpoint.axis is None:
        return _literal(endpoint.offset)
    partition = partitions.get(endpoint.axis)
    if partition is None:
        return None
    coordinate = tile_coordinates.get(endpoint.axis, "0")
    lower = f"({coordinate} * {partition.tile})"
    bound = (
        f"ct.minimum({lower} + {partition.tile - 1}, {partition.extent - 1})"
        if endpoint.is_upper
        else lower
    )
    if endpoint.offset:
        return f"({bound} + {_literal(endpoint.offset)})"
    return bound


def _monotonic_loop_upper_bound(
    region: TensorRegion,
    loop_partition: Any,
    partitions: dict[str, Any],
    coordinates: dict[str, str],
) -> str | None:
    """Return a tightened exclusive loop_tile upper bound for causal/prefix guards."""
    if loop_partition.programs != 1:
        return None
    guard = build_tile_mask_guard(region)
    if (
        not isinstance(guard, IntervalGuard)
        or guard.op not in {"le", "lt"}
        or guard.left.axis != loop_partition.axis
        or guard.left.is_upper
        or guard.right.axis == loop_partition.axis
    ):
        return None
    right = _render_endpoint(guard.right, partitions, coordinates)
    if right is None:
        return None
    adj = -guard.left.offset - (1 if guard.op == "lt" else 0)
    numer = f"({right} + {adj})" if adj > 0 else f"({right} - {-adj})" if adj < 0 else right
    return (
        f"ct.maximum(0, ct.minimum(({numer}) // {loop_partition.tile} + 1, "
        f"{loop_partition.tile_count}))"
    )


def _emit_loop_structure(
    loop_partition: Any,
    loop_coordinate: str,
    *,
    tightened_bound: str | None = None,
) -> tuple[list[str], list[str], bool, int]:
    """Return (preamble_lines, for_header_lines, has_extra, base)."""
    base, remainder = divmod(loop_partition.tile_count, loop_partition.programs)
    if remainder == 0:
        if loop_coordinate == "0":
            bound = tightened_bound or str(base)
            return [], [f"    for loop_tile in range({bound}):"], False, base
        return (
            [f"    loop_offset = {base} * {loop_coordinate}"],
            [
                f"    for local_tile in range({base}):",
                "        loop_tile = loop_offset + local_tile",
            ],
            False,
            base,
        )
    return (
        [
            f"    loop_size = {base}",
            f"    loop_extra = {loop_coordinate} < {remainder}",
            f"    loop_offset = {base} * {loop_coordinate} + ct.minimum({loop_coordinate}, {remainder})",
        ],
        [
            "    for local_tile in range(loop_size):",
            "        loop_tile = loop_offset + local_tile",
        ],
        True,
        base,
    )


def _tile_mask_guard(
    region: TensorRegion,
    partitions: dict[str, Any],
    tile_coordinates: dict[str, str],
) -> str | None:
    """Return a scalar may-contain-valid-factors guard for simple index masks."""
    guard = build_tile_mask_guard(region)
    if guard is None:
        return None

    def render_atomic(atom: IntervalGuard) -> str | None:
        left = _render_endpoint(atom.left, partitions, tile_coordinates)
        right = _render_endpoint(atom.right, partitions, tile_coordinates)
        if left is None or right is None:
            return None
        return f"{left} {_CT_GUARD_OPS[atom.op]} {right}"

    if isinstance(guard, IntervalGuard):
        return render_atomic(guard)
    assert isinstance(guard, CompoundIntervalGuard)
    rendered = [render_atomic(term) for term in guard.terms]
    if any(item is None for item in rendered):
        return None
    joiner = " & " if guard.op == "and" else " | "
    return joiner.join(f"({item})" for item in rendered if item is not None)


def _initial_state_lines(
    identity: TensorRegion,
    map_fold_combine: TensorRegion,
    sizes: dict[str, int],
    tiles: dict[str, int],
) -> list[str]:
    """Lift logical carrier identities to the physical loop-carry tile shape."""
    accumulator_nodes = tuple(
        map_fold_combine.nodes[node_id]
        for name, node_id in map_fold_combine.arguments
        if name.startswith("accumulator.")
    )
    identity_nodes = tuple(
        identity.nodes[node_id] for _, node_id in identity.results
    )
    if len(identity_nodes) != len(accumulator_nodes):
        raise ValueError("execution identity and accumulator fields disagree")
    values = []
    for index, (source, target) in enumerate(
        zip(identity_nodes, accumulator_nodes, strict=True)
    ):
        retained_axes = tuple(axis for axis in target.axes if axis in source.axes)
        if retained_axes != source.axes:
            raise ValueError("execution identity axes are incompatible with accumulator")
        source_shape = tuple(
            (tiles.get(axis, sizes[axis])) if axis in source.axes else 1
            for axis in target.axes
        )
        values.append(
            f"ct.broadcast_to(ct.reshape(state[{index}], {_tuple(source_shape)}), "
            f"{_tuple(_shape(target.axes, sizes, tiles))})"
        )
    return ["    state = execution_identity()", f"    state = {_tuple(tuple(values))}"]


def _initial_carrier_lines(
    identity: TensorRegion,
    map_fold: TensorRegion,
    sizes: dict[str, int],
    tiles: dict[str, int],
) -> list[str]:
    """Lift logical carrier identities to the physical map_fold result tile shape."""
    carrier_nodes = tuple(
        map_fold.nodes[node_id] for _, node_id in map_fold.results
    )
    identity_nodes = tuple(
        identity.nodes[node_id] for _, node_id in identity.results
    )
    if len(identity_nodes) != len(carrier_nodes):
        raise ValueError("execution identity and carrier fields disagree")
    values = []
    for index, (source, target) in enumerate(
        zip(identity_nodes, carrier_nodes, strict=True)
    ):
        source_shape = tuple(
            (tiles.get(axis, sizes[axis])) if axis in source.axes else 1
            for axis in target.axes
        )
        values.append(
            f"ct.broadcast_to(ct.reshape(state[{index}], {_tuple(source_shape)}), "
            f"{_tuple(_shape(target.axes, sizes, tiles))})"
        )
    return [
        "    state = execution_identity()",
        f"    state = {_tuple(tuple(values))}",
    ]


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


def _emit_chunked_frontier_forward(
    problem: FoldProgram,
    stage1: TiledStage,
    stage2_stages: tuple[TiledStage, ...],
    sizes: dict[str, int],
    *,
    save_execution: bool,
) -> str:
    """Emit Stage-1 frontier + Stage-2 combine/project kernels for chunked-frontier forward."""
    batch_axes = problem.spec.batch_axes
    fold_axes = problem.spec.fold_axes
    fold_axis = fold_axes[0]
    outer_axes = (*batch_axes, *fold_axes)
    inner_set = set(problem.spec.resolved_inner_axes)
    tiles = {p.axis: p.tile for p in stage1.effective_partitions}
    partition_by_axis = {p.axis: p for p in stage1.effective_partitions}
    s1_attrs = dict(stage1.epilogue[0].attributes)
    chunks = dict(s1_attrs["chunks"])
    tiled_inner = tuple(s1_attrs["tiled_inner"])

    region = _specialize_stage_region(problem.map_fold, stage1, problem)
    combine_reg = realize_contraction_precision(problem.execution_combine)
    project_reg = realize_contraction_precision(problem.project_output)
    identity_reg = problem.execution_identity
    cf_plan = build_forward_chunked_frontier_plan(
        region,
        combine_reg,
        project_reg,
        batch_axes,
        fold_axes,
        tiled_inner,
        global_arguments=frozenset(problem.spec.inputs),
    )
    inner_plan = cf_plan.inner_plan
    tiled_arg_set = set(inner_plan.tiled_arguments)
    outer_coord_axes = _outer_coord_axes_for_plan(region, inner_plan, tiles, inner_set)
    arg_name_by_id = {nid: name for name, nid in region.arguments}
    frontier_by_id = cf_plan.frontier_by_id()
    frontier_storage_dtypes = {
        fv.node_id: fv.storage_dtype for fv in cf_plan.frontier_values
    }
    chunked_axes = tuple(a for a in outer_axes if chunks[a] < sizes[a])
    chunk_set = set(chunked_axes)
    scalar_params = tuple(
        item for a in chunked_axes for item in (f"off_{a}", f"count_{a}")
    )
    scalar_names = tuple(rname for rname, _ in cf_plan.stage1_results)
    scalar_nids = tuple(rnid for _, rnid in cf_plan.stage1_results)
    region_res_map = dict(region.results)
    project_res_map = dict(project_reg.results)
    identity_res_map = {
        name: (idx, identity_reg.nodes[nid])
        for idx, (name, nid) in enumerate(identity_reg.results)
    }

    sections: list[str] = ["import cuda.tile as ct"]
    sections.append(_emit_region("execution_identity", identity_reg, sizes, tiles))

    # --- Helper 1: map_fold_phase1 ---
    phase1_helper = _emit_region(
        "map_fold_phase1",
        region,
        sizes,
        tiles,
        inner_plan=inner_plan,
        outer_coord_axes=outer_coord_axes,
        extra_return_ids=tuple(fv.node_id for fv in cf_plan.frontier_values),
    )
    sections.append(phase1_helper)

    # --- Kernel 1: map_fold_frontier ---
    s1_params = (
        tuple(_identifier(b.name) for b in stage1.bindings)
        + tuple(f"frontier_{fv.node_id}" for fv in cf_plan.frontier_values)
        + tuple(f"scalar_{idx}" for idx in range(len(scalar_names)))
        + scalar_params
    )
    lines1 = [
        "@ct.kernel",
        f"def {stage1.name}({', '.join(s1_params)}):",
    ]
    s1_grid_specs: list[tuple[str, str, str, str | None]] = []
    for a in outer_axes:
        if a in chunk_set:
            s1_grid_specs.append((a, f"local_{a}", f"count_{a}", f"off_{a}"))
        else:
            tcount = (sizes[a] + tiles[a] - 1) // tiles[a]
            s1_grid_specs.append((a, f"local_{a}", str(tcount), None))
    s1_grid_lines, local_coords, global_coords = _emit_swizzled_grid_coords(
        s1_grid_specs
    )
    lines1.extend(s1_grid_lines)

    has_domain_valid = any(n.op == "domain_valid" for n in region.nodes)
    guard1 = _tile_mask_guard(problem.map_fold, partition_by_axis, global_coords)
    body_indent = "    "
    if guard1 is not None:
        lines1.append(f"    if {guard1}:")
        body_indent = "        "
    if has_domain_valid:
        lines1.extend(
            f"{body_indent}{line}"
            for line in _physical_valid_lines(
                outer_axes, partition_by_axis, global_coords
            )
        )
    p1_arg_exprs: list[str] = []
    for binding in stage1.bindings:
        if binding.name in tiled_arg_set:
            p1_arg_exprs.append(_identifier(binding.name))
        else:
            lines1.append(
                _binding_load(
                    binding,
                    indent=body_indent,
                    coordinates=global_coords,
                    sizes=sizes,
                    tiles=tiles,
                )
            )
            p1_arg_exprs.append(f"tile_{_identifier(binding.name)}")
    p1_arg_exprs.extend(
        _axis_index_arguments(region, partition_by_axis, global_coords, sizes)
    )
    if has_domain_valid:
        p1_arg_exprs.append("physical_valid")
    p1_arg_exprs.extend(global_coords.get(a, "0") for a in outer_coord_axes)

    unpack_vars = [f"s1out_{idx}" for idx in range(len(scalar_names))] + [
        f"fval_{fv.node_id}" for fv in cf_plan.frontier_values
    ]
    lhs = f"{unpack_vars[0]}," if len(unpack_vars) == 1 else ", ".join(unpack_vars)
    lines1.append(f"{body_indent}{lhs} = map_fold_phase1({', '.join(p1_arg_exprs)})")

    for idx, rnid in enumerate(scalar_nids):
        rnode = region.nodes[rnid]
        rshape = _shape(rnode.axes, sizes, tiles)
        s_idx = (
            local_coords[fold_axis],
            *_tile_indices(rnode.axes, local_coords, tiles),
        )
        lines1.append(
            f"{body_indent}ct.store(scalar_{idx}, {_tuple(s_idx)}, "
            f"ct.reshape(s1out_{idx}, {_tuple((1, *rshape))}))"
        )

    for fv in cf_plan.frontier_values:
        fvar = f"fval_{fv.node_id}"
        fshape = _shape(fv.axes, sizes, tiles)
        tail_axes = [a for a in fv.axes if sizes[a] % tiles[a] != 0]
        if tail_axes:
            terms: list[str] = []
            for ta in tail_axes:
                dim = fv.axes.index(ta)
                m_shape = tuple(
                    tiles[ta] if d == dim else 1 for d in range(len(fv.axes))
                )
                tvar = f"fvalid_{fv.node_id}_{ta}"
                lines1.append(
                    f"{body_indent}{tvar} = ct.reshape(({global_coords[ta]} * {tiles[ta]} + "
                    f"ct.arange({tiles[ta]}, dtype=ct.int32)) < {sizes[ta]}, {_tuple(m_shape)})"
                )
                terms.append(tvar)
            cond = " & ".join(terms)
            lines1.append(
                f"{body_indent}{fvar} = ct.where(ct.broadcast_to({cond}, {_tuple(fshape)}), "
                f"{fvar}, ct.full({_tuple(fshape)}, 0.0, {_CT_DTYPE[fv.ir_dtype]}))"
            )
        if fv.storage_dtype != fv.ir_dtype:
            lines1.append(
                f"{body_indent}{fvar} = ({fvar}).astype({_CT_DTYPE[fv.storage_dtype]})"
            )
        local_idx = _tile_indices(fv.axes, local_coords, tiles)
        lines1.append(
            f"{body_indent}ct.store(frontier_{fv.node_id}, {_tuple(local_idx)}, {fvar})"
        )
    sections.append("\n".join(lines1))

    # --- Helpers & Kernels 2_g: combine + project Stage-2 groups ---
    is_chunked_r = chunks[fold_axis] < sizes[fold_axis]
    scalar_proj_set = set(cf_plan.scalar_project_results)

    for g_idx, (group, s2_stage) in enumerate(
        zip(cf_plan.stage2_groups, stage2_stages, strict=True)
    ):
        scheduled_fids = tuple(dict(s2_stage.epilogue[0].attributes)["frontier_ids"])
        if scheduled_fids != group.frontier_ids:
            raise ValueError(
                f"frontier id mismatch in {s2_stage.name}: schedule={scheduled_fids} vs codegen={group.frontier_ids}"
            )
        inner_names = tuple(rname for rname, _ in group.results)
        group_carriers = (*scalar_names, *inner_names)
        carrier_pos = {cname: i for i, cname in enumerate(group_carriers)}
        group_proj_names = (
            *cf_plan.project_results_by_group[g_idx],
            *(cf_plan.scalar_project_results if g_idx == 0 else ()),
        )
        writes_scalar = (g_idx == 0) and bool(scalar_names)

        combine_g = slice_region_by_results(combine_reg, group_carriers)
        combine_fn = f"execution_combine_{g_idx}"
        sections.append(_emit_region(combine_fn, combine_g, sizes, tiles))

        project_g = (
            slice_region_by_results(project_reg, group_proj_names)
            if group_proj_names
            else None
        )
        project_fn = f"project_output_{g_idx}"
        if project_g is not None:
            sections.append(_emit_region(project_fn, project_g, sizes, tiles))

        p2_fn = f"map_fold_phase2_{g_idx}"
        idx_nodes = tuple(region.nodes[iid] for iid in group.index_node_ids)
        fn_src, f_ids, untiled_a_ids, _, _ = _emit_phase2_group(
            p2_fn,
            region,
            group.as_inner_output_group(),
            sizes,
            tiles,
            frontier_ids_override=group.frontier_ids,
            untiled_arg_ids_override=group.untiled_arg_ids,
            index_nodes_override=idx_nodes,
            uses_domain_valid_override=group.uses_domain_valid,
            frontier_storage_dtypes=frontier_storage_dtypes,
        )
        sections.append(fn_src)

        k_set = set(group.k_outer_axes)
        all_arg_ids = (*untiled_a_ids, *group.tiled_arg_ids)
        base_input_params = (
            tuple(f"frontier_{fid}" for fid in f_ids)
            + tuple(f"scalar_{idx}" for idx in range(len(scalar_names)))
            + tuple(_identifier(arg_name_by_id[aid]) for aid in all_arg_ids)
        )

        def _emit_fwd_s2_kernel(kernel_name: str, *, mode: str) -> str:
            # mode in {"direct", "first", "mid", "last"}
            extra_params: list[str] = []
            if mode == "direct":
                extra_params.extend(
                    f"out_{pname.replace('.', '_')}" for pname in group_proj_names
                )
                if save_execution:
                    if writes_scalar:
                        extra_params.extend(
                            f"saved_{cname.replace('.', '_')}"
                            for cname in scalar_names
                        )
                    extra_params.extend(
                        f"saved_{cname.replace('.', '_')}" for cname in inner_names
                    )
            elif mode == "first":
                extra_params.extend(
                    f"carrier_{cname.replace('.', '_')}" for cname in inner_names
                )
                if writes_scalar:
                    extra_params.extend(
                        f"scalar_curr_{idx}" for idx in range(len(scalar_names))
                    )
            elif mode == "mid":
                extra_params.extend(
                    f"carrier_{cname.replace('.', '_')}" for cname in inner_names
                )
                extra_params.extend(
                    f"scalar_prev_{idx}" for idx in range(len(scalar_names))
                )
                if writes_scalar:
                    extra_params.extend(
                        f"scalar_curr_{idx}" for idx in range(len(scalar_names))
                    )
            else:  # mode == "last"
                extra_params.extend(
                    f"carrier_{cname.replace('.', '_')}" for cname in inner_names
                )
                extra_params.extend(
                    f"scalar_prev_{idx}" for idx in range(len(scalar_names))
                )
                extra_params.extend(
                    f"out_{pname.replace('.', '_')}" for pname in group_proj_names
                )
                if save_execution and writes_scalar:
                    extra_params.extend(
                        f"saved_{cname.replace('.', '_')}" for cname in scalar_names
                    )

            k_params = (*base_input_params, *extra_params, *scalar_params)
            klines = [
                "@ct.kernel",
                f"def {kernel_name}({', '.join(k_params)}):",
            ]
            s2_grid_specs: list[tuple[str, str, str, str | None]] = []
            for a in group.grid_outer_axes:
                if a in chunk_set:
                    s2_grid_specs.append((a, f"local_{a}", f"count_{a}", f"off_{a}"))
                else:
                    tcount = (sizes[a] + tiles[a] - 1) // tiles[a]
                    s2_grid_specs.append((a, f"local_{a}", str(tcount), None))
            for d in group.grid_inner_axes:
                tcount = (sizes[d] + tiles[d] - 1) // tiles[d]
                s2_grid_specs.append((d, f"program_{d}", str(tcount), None))
            s2_grid_lines, g_local, g_global = _emit_swizzled_grid_coords(
                s2_grid_specs
            )
            klines.extend(s2_grid_lines)

            non_trivial_inner = [
                d for d in group.grid_inner_axes if g_global.get(d, "0") != "0"
            ]
            inner_zero_cond = (
                " & ".join(f"({g_global[d]} == 0)" for d in non_trivial_inner)
                if non_trivial_inner
                else None
            )

            # Load K-invariant arguments once before the fold loop.
            resident_args: dict[int, str] = {}
            for aid in all_arg_ids:
                anode = region.nodes[aid]
                if not (set(anode.axes) & k_set):
                    aname = _identifier(arg_name_by_id[aid])
                    tvar = f"res_{aname}"
                    klines.append(
                        f"    {tvar} = ct.load({aname}, "
                        f"{_tuple(_tile_indices(anode.axes, g_global, tiles))}, "
                        f"{_tuple(_shape(anode.axes, sizes, tiles))}, "
                        "padding_mode=ct.PaddingMode.ZERO)"
                    )
                    resident_args[aid] = tvar

            # Initialize running carrier state.
            if mode in {"direct", "first"}:
                klines.append("    _id = execution_identity()")
                init_exprs: list[str] = []
                for cname in group_carriers:
                    id_idx, id_node = identity_res_map[cname]
                    target_node = region.nodes[region_res_map[cname]]
                    src_shape = tuple(
                        tiles.get(a, sizes[a]) if a in id_node.axes else 1
                        for a in target_node.axes
                    )
                    tgt_shape = _shape(target_node.axes, sizes, tiles)
                    init_exprs.append(
                        f"ct.broadcast_to(ct.reshape(_id[{id_idx}], {_tuple(src_shape)}), "
                        f"{_tuple(tgt_shape)})"
                    )
                klines.append(f"    state = {_tuple(tuple(init_exprs))}")
            else:
                state_vars: list[str] = []
                for idx, cname in enumerate(scalar_names):
                    cnode = region.nodes[region_res_map[cname]]
                    cshape = _shape(cnode.axes, sizes, tiles)
                    cidx = _tile_indices(cnode.axes, g_global, tiles)
                    svar = f"init_s_{idx}"
                    klines.append(
                        f"    {svar} = ct.load(scalar_prev_{idx}, {_tuple(cidx)}, "
                        f"{_tuple(cshape)}, padding_mode=ct.PaddingMode.ZERO)"
                    )
                    state_vars.append(svar)
                for idx, cname in enumerate(inner_names):
                    cnode = region.nodes[region_res_map[cname]]
                    cshape = _shape(cnode.axes, sizes, tiles)
                    cidx = _tile_indices(cnode.axes, g_global, tiles)
                    ivar = f"init_i_{idx}"
                    klines.append(
                        f"    {ivar} = ct.load(carrier_{cname.replace('.', '_')}, {_tuple(cidx)}, "
                        f"{_tuple(cshape)}, padding_mode=ct.PaddingMode.ZERO)"
                    )
                    state_vars.append(ivar)
                klines.append(f"    state = {_tuple(tuple(state_vars))}")

            # Fold loop over k_outer_axes (fold_axis).
            indent = "    "
            iter_local = dict(g_local)
            iter_global = dict(g_global)
            for k in group.k_outer_axes:
                if k in chunk_set:
                    klines.append(f"{indent}for local_{k} in range(count_{k}):")
                    indent += "    "
                    klines.append(f"{indent}global_{k} = off_{k} + local_{k}")
                    iter_local[k] = f"local_{k}"
                    iter_global[k] = f"global_{k}"
                else:
                    tcount = (sizes[k] + tiles[k] - 1) // tiles[k]
                    klines.append(f"{indent}for local_{k} in range({tcount}):")
                    indent += "    "
                    iter_local[k] = f"local_{k}"
                    iter_global[k] = f"local_{k}"

            guard2 = _tile_mask_guard(problem.map_fold, partition_by_axis, iter_global)
            if guard2 is not None:
                klines.append(f"{indent}if {guard2}:")
                indent += "    "
            if group.uses_domain_valid:
                klines.extend(
                    f"{indent}{line}"
                    for line in _physical_valid_lines(
                        outer_axes, partition_by_axis, iter_global
                    )
                )

            p2_call_args: list[str] = []
            for fid in f_ids:
                fv = frontier_by_id[fid]
                fvar = f"ftile_{fid}"
                klines.append(
                    f"{indent}{fvar} = ct.load(frontier_{fid}, "
                    f"{_tuple(_tile_indices(fv.axes, iter_local, tiles))}, "
                    f"{_tuple(_shape(fv.axes, sizes, tiles))}, "
                    "padding_mode=ct.PaddingMode.ZERO)"
                )
                p2_call_args.append(fvar)
            for aid in all_arg_ids:
                if aid in resident_args:
                    p2_call_args.append(resident_args[aid])
                else:
                    anode = region.nodes[aid]
                    aname = _identifier(arg_name_by_id[aid])
                    tvar = f"ktile_{aname}"
                    klines.append(
                        f"{indent}{tvar} = ct.load({aname}, "
                        f"{_tuple(_tile_indices(anode.axes, iter_global, tiles))}, "
                        f"{_tuple(_shape(anode.axes, sizes, tiles))}, "
                        "padding_mode=ct.PaddingMode.ZERO)"
                    )
                    p2_call_args.append(tvar)
            for inode in idx_nodes:
                ax = inode.attribute("axis")
                part = partition_by_axis.get(ax)
                if part is None:
                    p2_call_args.append(
                        f"ct.arange({sizes[ax]}, dtype={_CT_DTYPE[inode.dtype]})"
                    )
                else:
                    coord = iter_global.get(ax, "0")
                    p2_call_args.append(
                        f"({coord} * {part.tile} + ct.arange({part.tile}, dtype={_CT_DTYPE[inode.dtype]}))"
                    )
            if group.uses_domain_valid:
                p2_call_args.append("physical_valid")

            p2_vars = [f"p2_{idx}" for idx in range(len(inner_names))]
            p2_lhs = f"{p2_vars[0]}," if len(p2_vars) == 1 else ", ".join(p2_vars)
            klines.append(f"{indent}{p2_lhs} = {p2_fn}({', '.join(p2_call_args)})")

            for idx, rnid in enumerate(scalar_nids):
                rnode = region.nodes[rnid]
                rshape = _shape(rnode.axes, sizes, tiles)
                s_idx = (
                    iter_local[fold_axis],
                    *_tile_indices(rnode.axes, iter_local, tiles),
                )
                klines.append(
                    f"{indent}stile_{idx} = ct.reshape(ct.load(scalar_{idx}, "
                    f"{_tuple(s_idx)}, {_tuple((1, *rshape))}, "
                    f"padding_mode=ct.PaddingMode.ZERO), {_tuple(rshape)})"
                )

            scalar_pos = {cname: idx for idx, cname in enumerate(scalar_names)}
            inner_pos = {cname: idx for idx, cname in enumerate(inner_names)}
            combine_args: list[str] = []
            for arg_name, _ in combine_g.arguments:
                side, suffix = arg_name.split(".", 1)
                cname = f"execution.{suffix}"
                if side == "left":
                    combine_args.append(f"state[{carrier_pos[cname]}]")
                elif cname in scalar_pos:
                    combine_args.append(f"stile_{scalar_pos[cname]}")
                else:
                    combine_args.append(f"p2_{inner_pos[cname]}")
            klines.append(
                f"{indent}state = {combine_fn}({', '.join(combine_args)})"
            )

            # Epilogue stores.
            if mode in {"direct", "last"}:
                if project_g is not None:
                    proj_args = ", ".join(
                        f"state[{carrier_pos[arg_name]}]"
                        for arg_name, _ in project_g.arguments
                    )
                    klines.append(f"    visible = {project_fn}({proj_args})")
                    for p_idx, pname in enumerate(group_proj_names):
                        pnode = project_reg.nodes[project_res_map[pname]]
                        pshape = _shape(pnode.axes, sizes, tiles)
                        pindices = _tile_indices(pnode.axes, g_global, tiles) or ("0",)
                        store_line = (
                            f"ct.store(out_{pname.replace('.', '_')}, {_tuple(pindices)}, "
                            f"ct.reshape(visible[{p_idx}], {_tuple(pshape)}))"
                        )
                        if pname in scalar_proj_set and inner_zero_cond is not None:
                            klines.append(f"    if {inner_zero_cond}:")
                            klines.append(f"        {store_line}")
                        else:
                            klines.append(f"    {store_line}")
                if save_execution:
                    for cname in inner_names:
                        cnode = region.nodes[region_res_map[cname]]
                        cshape = _shape(cnode.axes, sizes, tiles)
                        cidx = _tile_indices(cnode.axes, g_global, tiles)
                        buf_name = (
                            f"saved_{cname.replace('.', '_')}"
                            if mode == "direct"
                            else f"carrier_{cname.replace('.', '_')}"
                        )
                        klines.append(
                            f"    ct.store({buf_name}, {_tuple(cidx)}, "
                            f"ct.reshape(state[{carrier_pos[cname]}], {_tuple(cshape)}))"
                        )
                    if writes_scalar:
                        s_indent = "        " if inner_zero_cond is not None else "    "
                        if inner_zero_cond is not None:
                            klines.append(f"    if {inner_zero_cond}:")
                        for cname in scalar_names:
                            cnode = region.nodes[region_res_map[cname]]
                            cshape = _shape(cnode.axes, sizes, tiles)
                            cidx = _tile_indices(cnode.axes, g_global, tiles)
                            klines.append(
                                f"{s_indent}ct.store(saved_{cname.replace('.', '_')}, {_tuple(cidx)}, "
                                f"ct.reshape(state[{carrier_pos[cname]}], {_tuple(cshape)}))"
                            )
            else:
                for cname in inner_names:
                    cnode = region.nodes[region_res_map[cname]]
                    cshape = _shape(cnode.axes, sizes, tiles)
                    cidx = _tile_indices(cnode.axes, g_global, tiles)
                    klines.append(
                        f"    ct.store(carrier_{cname.replace('.', '_')}, {_tuple(cidx)}, "
                        f"ct.reshape(state[{carrier_pos[cname]}], {_tuple(cshape)}))"
                    )
                if writes_scalar:
                    s_indent = "        " if inner_zero_cond is not None else "    "
                    if inner_zero_cond is not None:
                        klines.append(f"    if {inner_zero_cond}:")
                    for idx, cname in enumerate(scalar_names):
                        cnode = region.nodes[region_res_map[cname]]
                        cshape = _shape(cnode.axes, sizes, tiles)
                        cidx = _tile_indices(cnode.axes, g_global, tiles)
                        klines.append(
                            f"{s_indent}ct.store(scalar_curr_{idx}, {_tuple(cidx)}, "
                            f"ct.reshape(state[{carrier_pos[cname]}], {_tuple(cshape)}))"
                        )
            return "\n".join(klines)

        if not is_chunked_r:
            sections.append(_emit_fwd_s2_kernel(s2_stage.name, mode="direct"))
        else:
            sections.append(_emit_fwd_s2_kernel(f"{s2_stage.name}_first", mode="first"))
            sections.append(_emit_fwd_s2_kernel(f"{s2_stage.name}_mid", mode="mid"))
            sections.append(_emit_fwd_s2_kernel(f"{s2_stage.name}_last", mode="last"))

    source = "\n\n".join(sections)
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


def _tile_indices(
    axes: tuple[str, ...],
    coordinates: dict[str, str],
    tiles: dict[str, int],
) -> tuple[str, ...]:
    del tiles
    return tuple(coordinates.get(axis, "0") for axis in axes)


def _binding_load(
    binding: Any,
    *,
    indent: str,
    coordinates: dict[str, str],
    sizes: dict[str, int],
    tiles: dict[str, int],
) -> str:
    name = f"tile_{_identifier(binding.name)}"
    return (
        f"{indent}{name} = ct.load({_identifier(binding.name)}, "
        f"{_tuple(_tile_indices(binding.axes, coordinates, tiles))}, "
        f"{_tuple(_shape(binding.axes, sizes, tiles))}, "
        "padding_mode=ct.PaddingMode.ZERO)"
    )


def _atomic_indices(
    axes: tuple[str, ...],
    coordinates: dict[str, str],
    sizes: dict[str, int],
    tiles: dict[str, int],
) -> tuple[str, ...]:
    shape = _shape(axes, sizes, tiles)
    result = []
    for dimension, (axis, extent) in enumerate(zip(axes, shape, strict=True)):
        base = f"({coordinates[axis]} * {tiles[axis]})" if axis in coordinates else "0"
        local_shape = tuple(
            extent if index == dimension else 1 for index in range(len(axes))
        )
        index = f"ct.reshape(ct.arange({extent}, dtype=ct.int32), {_tuple(local_shape)})"
        if base != "0":
            index = f"({base} + {index})"
        result.append(index)
    return tuple(result)


def _embed_passthrough_aliases(region: TensorRegion) -> dict[str, str]:
    """Return ``{result_name: argument_name}`` for exact argument pass-through results."""
    arg_name_by_id = {node_id: name for name, node_id in region.arguments}
    return {
        res_name: arg_name_by_id[node_id]
        for res_name, node_id in region.results
        if node_id in arg_name_by_id
    }


def _emit_embed_stage(
    problem: FoldProgram,
    stage: TiledStage,
    sizes: dict[str, int],
) -> str:
    if stage.loop is not None or len(stage.epilogue) != 1:
        raise NotImplementedError("embed emission expects one map-only stage")
    region = problem.embed_output_vjp
    if region is None:
        raise ValueError("backward plan requires embed_output_vjp")
    aliases = _embed_passthrough_aliases(region)
    tiles = {partition.axis: partition.tile for partition in stage.effective_partitions}
    destinations = tuple(dict(op.attributes)["destination"] for op in stage.commits)
    materialized = tuple(
        (index, destination, node_id)
        for index, (destination, (_, node_id)) in enumerate(
            zip(destinations, region.results, strict=True)
        )
        if destination not in aliases
    )
    if not materialized:
        return ""
    helper_name = "embed_output_vjp_region"
    helper = _emit_region(helper_name, region, sizes, tiles)
    parameters = tuple(_identifier(binding.name) for binding in stage.bindings) + tuple(
        f"out_{destination.replace('.', '_')}" for _, destination, _ in materialized
    )
    lines = [
        "@ct.kernel",
        f"def {stage.name}({', '.join(parameters)}):",
        "    pid = ct.bid(0)",
    ]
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
    loaded = []
    for binding in stage.bindings:
        shape = _shape(binding.axes, sizes, tiles)
        indices = _tile_indices(binding.axes, coordinates, tiles)
        name = f"tile_{binding.name.replace('.', '_')}"
        lines.append(
            f"    {name} = ct.load({_identifier(binding.name)}, {_tuple(indices)}, {_tuple(shape)}, "
            "padding_mode=ct.PaddingMode.ZERO)"
        )
        loaded.append(name)
    lines.append(f"    embedded = {helper_name}({', '.join(loaded)})")
    for index, destination, node_id in materialized:
        node = region.nodes[node_id]
        indices = _tile_indices(node.axes, coordinates, tiles)
        lines.append(
            f"    ct.store(out_{destination.replace('.', '_')}, {_tuple(indices)}, "
            f"embedded[{index}])"
        )
    return f"{helper}\n\n" + "\n".join(lines)


def _emit_finalize_stage_inner_tiled(
    problem: FoldProgram,
    stage: TiledStage,
    region: TensorRegion,
    sizes: dict[str, int],
    tiles: dict[str, int],
    tiled_inner: tuple[str, ...],
) -> str:
    """Emit Phase-1 K-loops + Strategy-1 Phase-2 output loops for tiled inner axes."""
    loop = stage.loop
    assert loop is not None
    inner_set = set(problem.spec.resolved_inner_axes)
    tiled_inner_set = set(tiled_inner)
    inner_plan = build_inner_axis_plan(
        region,
        tiled_inner,
        global_arguments=frozenset(
            b.name for b in stage.bindings if not b.name.startswith("prefix.")
        ),
    )
    tiled_arg_set = set(inner_plan.tiled_arguments)
    outer_coord_axes = _outer_coord_axes_for_plan(region, inner_plan, tiles, inner_set)
    call = next(operation for operation in loop.body if operation.op == "call_region")
    call_output_by_id = {value.id: value for value in call.outputs}
    call_output_by_name = {value.name: value for value in call.outputs}
    eligible_acc = _eligible_mma_accumulator_results(region, sizes, tiles)

    phase2_res_names = {
        res_name for group in inner_plan.phase2_groups for res_name, _ in group.results
    }
    persistent_store_dests = {
        dict(op.attributes)["destination"]
        for op in stage.commits
        if op.op == "store"
    }
    streamed_store_dests = {
        dict(op.attributes)["destination"]
        for op in loop.body
        if op.op == "store"
    }
    atomic_dests = {
        dict(op.attributes)["destination"]
        for op in (*loop.body, *stage.commits)
        if op.op == "atomic_add_relaxed"
    }

    # Phase-1 fused persistent carries (for untiled outputs only).
    fused_add_by_res: dict[str, str] = {}
    fused_add_ops: set[int] = set()
    carry_acc_dtype: dict[int, str] = {}
    for op_idx, operation in enumerate(loop.body):
        if operation.op == "add":
            call_out = call_output_by_id.get(operation.inputs[1].id)
            if (
                call_out is not None
                and call_out.name not in phase2_res_names
                and call_out.name in eligible_acc
            ):
                carry_var = f"state_{operation.inputs[0].name.replace('.', '_')}"
                fused_add_by_res[call_out.name] = carry_var
                fused_add_ops.add(op_idx)
                _, acc_dtype, _ = eligible_acc[call_out.name]
                carry_acc_dtype[operation.inputs[0].id] = acc_dtype

    result_id_by_name = dict(region.results)
    phase1_fp32_results = {
        f"partial_grad_input.{dest}"
        for dest in atomic_dests
        if f"partial_grad_input.{dest}" in result_id_by_name
        and f"partial_grad_input.{dest}" not in phase2_res_names
        and region.nodes[result_id_by_name[f"partial_grad_input.{dest}"]].dtype
        in {"bfloat16", "float16"}
    }
    phase1_acc_params = {
        res_name: f"acc_{res_name.replace('.', '_')}"
        for res_name, _ in inner_plan.phase1_results
        if res_name in fused_add_by_res
    }

    # Emit Phase-2 helpers and collect all Phase-1 frontier ids needed by Phase 2.
    phase2_helpers: list[str] = []
    phase2_specs: list[dict[str, Any]] = []
    all_frontier_ids: list[int] = []
    for g_idx, group in enumerate(inner_plan.phase2_groups):
        g_acc_params: dict[str, str] = {}
        g_fp32_results: set[str] = set()
        for res_name, res_nid in group.results:
            dest = res_name.removeprefix("partial_grad_input.")
            if dest in persistent_store_dests and res_name in eligible_acc:
                g_acc_params[res_name] = f"acc_{dest.replace('.', '_')}"
            if (
                dest in persistent_store_dests or dest in atomic_dests
            ) and region.nodes[res_nid].dtype in {"bfloat16", "float16"}:
                g_fp32_results.add(res_name)
        fn_name = f"map_finalize_phase2_{g_idx}"
        fn_src, f_ids, untiled_a_ids, idx_nodes, uses_dom = _emit_phase2_group(
            fn_name,
            region,
            group,
            sizes,
            tiles,
            accumulator_params=g_acc_params or None,
            fp32_results=g_fp32_results or None,
        )
        phase2_helpers.append(fn_src)
        for fid in f_ids:
            if fid not in all_frontier_ids:
                all_frontier_ids.append(fid)
        phase2_specs.append(
            {
                "fn_name": fn_name,
                "group": group,
                "frontier_ids": f_ids,
                "untiled_arg_ids": untiled_a_ids,
                "index_nodes": idx_nodes,
                "uses_domain_valid": uses_dom,
                "acc_params": g_acc_params,
            }
        )

    phase1_helper = _emit_region(
        "map_finalize_phase1",
        region,
        sizes,
        tiles,
        accumulator_params=phase1_acc_params or None,
        fp32_results=phase1_fp32_results or None,
        inner_plan=inner_plan,
        outer_coord_axes=outer_coord_axes,
        extra_return_ids=tuple(all_frontier_ids),
    )

    destinations = tuple(
        dict(operation.attributes)["destination"]
        for operation in (*loop.body, *stage.commits)
        if operation.op in {"store", "atomic_add_relaxed"}
    )
    parameters = tuple(_identifier(binding.name) for binding in stage.bindings) + tuple(
        f"grad_{name.replace('.', '_')}" for name in dict.fromkeys(destinations)
    )
    lines = [
        "@ct.kernel",
        f"def {stage.name}({', '.join(parameters)}):",
        "    pid = ct.bid(0)",
    ]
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
    partition = next(
        item for item in stage.effective_partitions if item.axis == loop.axis.axis
    )
    partition_by_axis = {item.axis: item for item in stage.effective_partitions}
    loop_coordinate = coordinates.get(partition.axis, "0")
    tightened = _monotonic_loop_upper_bound(
        problem.map_fold, partition, partition_by_axis, coordinates
    )
    preamble, for_header, has_extra, base = _emit_loop_structure(
        partition, loop_coordinate, tightened_bound=tightened
    )
    lines.extend(preamble)

    # Outer register carries ONLY for carries that do not span tiled inner axes.
    for carry in loop.carries:
        if set(carry.argument.signature.axes) & tiled_inner_set:
            continue
        shape = _shape(carry.argument.signature.axes, sizes, tiles)
        init_dtype = carry_acc_dtype.get(
            carry.argument.id, carry.argument.signature.dtype
        )
        lines.append(
            f"    state_{carry.argument.name.replace('.', '_')} = "
            f"ct.zeros({_tuple(shape)}, {_CT_DTYPE[init_dtype]})"
        )

    binding_by_region_arg_id: dict[int, tuple[Any, Any]] = {}
    param_by_arg_name = {
        binding.name: (binding, parameter)
        for binding, parameter in zip(stage.bindings, stage.parameters, strict=True)
    }
    for arg_name, arg_nid in region.arguments:
        if arg_name in param_by_arg_name:
            binding_by_region_arg_id[arg_nid] = param_by_arg_name[arg_name]

    resident_parameters: dict[int, str] = {}
    for binding, parameter in zip(stage.bindings, stage.parameters, strict=True):
        if binding.name in tiled_arg_set:
            resident_parameters[parameter.id] = _identifier(binding.name)
        elif binding.name.startswith("prefix."):
            shape = _shape(binding.axes, sizes, tiles)
            indices = (
                loop_coordinate,
                *_tile_indices(binding.axes, coordinates, tiles),
            )
            state_var = f"state_{_identifier(binding.name)}"
            lines.append(
                f"    {state_var} = ct.reshape(ct.load({_identifier(binding.name)}, "
                f"{_tuple(indices)}, {_tuple((1, *shape))}, "
                f"padding_mode=ct.PaddingMode.ZERO), {_tuple(shape)})"
            )
            resident_parameters[parameter.id] = state_var
        elif binding in stage.resident_bindings:
            lines.append(
                _binding_load(
                    binding,
                    indent="    ",
                    coordinates=coordinates,
                    sizes=sizes,
                    tiles=tiles,
                )
            )
            resident_parameters[parameter.id] = f"tile_{_identifier(binding.name)}"

    has_domain_valid = any(n.op == "domain_valid" for n in region.nodes)

    def emit_iteration(indent: str) -> list[str]:
        tile_coordinates = {**coordinates, partition.axis: "loop_tile"}
        result: list[str] = []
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
        loaded: dict[int, str] = dict(resident_parameters)
        for binding, parameter in zip(stage.bindings, stage.parameters, strict=True):
            if parameter.id in loaded:
                continue
            name = f"tile_{binding.name.replace('.', '_')}"
            result.append(
                _binding_load(
                    binding,
                    indent=body_indent,
                    coordinates=tile_coordinates,
                    sizes=sizes,
                    tiles=tiles,
                )
            )
            loaded[parameter.id] = name

        # --- Phase 1 call ---
        arguments = [loaded[value.id] for value in call.inputs]
        arguments.extend(
            _axis_index_arguments(region, partition_by_axis, tile_coordinates, sizes)
        )
        if has_domain_valid:
            arguments.append("physical_valid")
        for res_name, _ in inner_plan.phase1_results:
            if res_name in fused_add_by_res:
                arguments.append(fused_add_by_res[res_name])
        arguments.extend(tile_coordinates.get(axis, "0") for axis in outer_coord_axes)

        unpack_vars: list[str] = []
        names: dict[int, str] = {}
        updated_prefixes: list[str] = []
        for res_name, _ in inner_plan.phase1_results:
            if res_name in fused_add_by_res:
                var = fused_add_by_res[res_name]
                names[call_output_by_name[res_name].id] = var
                unpack_vars.append(var)
            elif res_name in call_output_by_name:
                var = f"partial_{res_name.replace('.', '_')}"
                names[call_output_by_name[res_name].id] = var
                unpack_vars.append(var)
            elif res_name.startswith("updated_prefix."):
                suffix = res_name.removeprefix("updated_prefix.").replace(".", "_")
                var = f"next_prefix_{suffix}"
                unpack_vars.append(var)
                updated_prefixes.append(suffix)
            else:
                unpack_vars.append("_")
        for fid in all_frontier_ids:
            unpack_vars.append(f"frontier_{fid}")

        if unpack_vars:
            lhs_unpack = (
                f"{unpack_vars[0]},"
                if len(unpack_vars) == 1
                else ", ".join(unpack_vars)
            )
            result.append(
                f"{body_indent}{lhs_unpack} = map_finalize_phase1({', '.join(arguments)})"
            )
        else:
            result.append(f"{body_indent}map_finalize_phase1({', '.join(arguments)})")

        for suffix in updated_prefixes:
            result.append(f"{body_indent}state_prefix_{suffix} = next_prefix_{suffix}")

        # Phase-1 untiled loop-body updates/commits.
        for op_idx, operation in enumerate(loop.body):
            if operation.op == "add":
                if set(operation.outputs[0].signature.axes) & tiled_inner_set:
                    continue
                carry_name = f"state_{operation.inputs[0].name.replace('.', '_')}"
                if op_idx not in fused_add_ops:
                    result.append(
                        f"{body_indent}{carry_name} += {names[operation.inputs[1].id]}"
                    )
                names[operation.outputs[0].id] = carry_name
            elif operation.op in {"store", "atomic_add_relaxed"}:
                if set(operation.inputs[0].signature.axes) & tiled_inner_set:
                    continue
                destination = dict(operation.attributes)["destination"]
                source = names[operation.inputs[0].id]
                signature = operation.inputs[0].signature
                iteration_coordinates = {
                    **coordinates,
                    partition.axis: "loop_tile",
                }
                if operation.op == "store":
                    indices = _tile_indices(
                        signature.axes, iteration_coordinates, tiles
                    )
                    result.append(
                        f"{body_indent}ct.store(grad_{destination.replace('.', '_')}, "
                        f"{_tuple(indices)}, {source})"
                    )
                else:
                    indices = _atomic_indices(
                        signature.axes, iteration_coordinates, sizes, tiles
                    )
                    result.append(
                        f"{body_indent}ct.atomic_add(grad_{destination.replace('.', '_')}, "
                        f"{_tuple(indices)}, {source}, memory_order=ct.MemoryOrder.RELAXED)"
                    )

        # --- Phase 2 output loops ---
        for g_idx, spec in enumerate(phase2_specs):
            group = spec["group"]
            p2_indent = body_indent
            inner_coords = dict(tile_coordinates)
            for ax in group.out_axes:
                lvar = f"inner_{ax}_{g_idx}"
                tcount = (sizes[ax] + tiles[ax] - 1) // tiles[ax]
                result.append(f"{p2_indent}for {lvar} in range({tcount}):")
                p2_indent += "    "
                inner_coords[ax] = lvar

            p2_args: list[str] = [f"frontier_{fid}" for fid in spec["frontier_ids"]]
            for aid in spec["untiled_arg_ids"]:
                _, param = binding_by_region_arg_id[aid]
                p2_args.append(loaded[param.id])
            for aid in group.tiled_arg_ids:
                binding, _ = binding_by_region_arg_id[aid]
                tvar = f"p2tile_{_identifier(binding.name)}_{g_idx}"
                result.append(
                    f"{p2_indent}{tvar} = ct.load({_identifier(binding.name)}, "
                    f"{_tuple(_tile_indices(binding.axes, inner_coords, tiles))}, "
                    f"{_tuple(_shape(binding.axes, sizes, tiles))}, "
                    "padding_mode=ct.PaddingMode.ZERO)"
                )
                p2_args.append(tvar)
            for inode in spec["index_nodes"]:
                ax = inode.attribute("axis")
                part = partition_by_axis.get(ax)
                if part is None:
                    p2_args.append(f"ct.arange({sizes[ax]}, dtype={_CT_DTYPE[inode.dtype]})")
                else:
                    coord = inner_coords.get(ax, "0")
                    p2_args.append(
                        f"({coord} * {part.tile} + ct.arange({part.tile}, dtype={_CT_DTYPE[inode.dtype]}))"
                    )
            if spec["uses_domain_valid"]:
                p2_args.append("physical_valid")

            prev_vars: dict[str, str] = {}
            for res_name, res_nid in group.results:
                dest = res_name.removeprefix("partial_grad_input.")
                if dest in persistent_store_dests:
                    res_node = region.nodes[res_nid]
                    pvar = f"prev_grad_{dest.replace('.', '_')}_{g_idx}"
                    result.append(
                        f"{p2_indent}{pvar} = ct.load(grad_{dest.replace('.', '_')}, "
                        f"{_tuple(_tile_indices(res_node.axes, inner_coords, tiles))}, "
                        f"{_tuple(_shape(res_node.axes, sizes, tiles))}, "
                        "padding_mode=ct.PaddingMode.ZERO)"
                    )
                    prev_vars[res_name] = pvar
                    if res_name in spec["acc_params"]:
                        p2_args.append(pvar)

            p2_outs = [
                f"p2out_{res_name.replace('.', '_')}_{g_idx}"
                for res_name, _ in group.results
            ]
            p2_lhs = f"{p2_outs[0]}," if len(p2_outs) == 1 else ", ".join(p2_outs)
            result.append(
                f"{p2_indent}{p2_lhs} = {spec['fn_name']}({', '.join(p2_args)})"
            )
            for (res_name, res_nid), out_var in zip(group.results, p2_outs, strict=True):
                dest = res_name.removeprefix("partial_grad_input.")
                res_node = region.nodes[res_nid]
                grad_buf = f"grad_{dest.replace('.', '_')}"
                if dest in persistent_store_dests:
                    val_expr = (
                        out_var
                        if res_name in spec["acc_params"]
                        else f"({prev_vars[res_name]}) + ({out_var})"
                    )
                    indices = _tile_indices(res_node.axes, inner_coords, tiles)
                    result.append(
                        f"{p2_indent}ct.store({grad_buf}, {_tuple(indices)}, {val_expr})"
                    )
                elif dest in streamed_store_dests:
                    indices = _tile_indices(res_node.axes, inner_coords, tiles)
                    result.append(
                        f"{p2_indent}ct.store({grad_buf}, {_tuple(indices)}, {out_var})"
                    )
                else:
                    indices = _atomic_indices(res_node.axes, inner_coords, sizes, tiles)
                    result.append(
                        f"{p2_indent}ct.atomic_add({grad_buf}, {_tuple(indices)}, {out_var}, "
                        "memory_order=ct.MemoryOrder.RELAXED)"
                    )
        return result

    lines.extend(for_header)
    lines.extend(emit_iteration("        "))
    if has_extra:
        lines.extend(("    if loop_extra:", f"        loop_tile = loop_offset + {base}"))
        lines.extend(emit_iteration("        "))
    carry_results = {carry.result.id: carry for carry in loop.carries}
    for operation in stage.commits:
        if set(operation.inputs[0].signature.axes) & tiled_inner_set:
            continue
        destination = dict(operation.attributes)["destination"]
        carry = carry_results[operation.inputs[0].id]
        source = f"state_{carry.argument.name.replace('.', '_')}"
        signature = operation.inputs[0].signature
        acc_dtype = carry_acc_dtype.get(carry.argument.id, signature.dtype)
        if operation.op == "store":
            if acc_dtype != signature.dtype:
                source = f"({source}).astype({_CT_DTYPE[signature.dtype]})"
            indices = _tile_indices(signature.axes, coordinates, tiles)
            lines.append(
                f"    ct.store(grad_{destination.replace('.', '_')}, "
                f"{_tuple(indices)}, {source})"
            )
        else:
            if signature.dtype in {"bfloat16", "float16"} and acc_dtype != "float32":
                source = f"({source}).astype(ct.float32)"
            elif (
                signature.dtype not in {"bfloat16", "float16"}
                and acc_dtype != signature.dtype
            ):
                source = f"({source}).astype({_CT_DTYPE[signature.dtype]})"
            indices = _atomic_indices(signature.axes, coordinates, sizes, tiles)
            lines.append(
                f"    ct.atomic_add(grad_{destination.replace('.', '_')}, "
                f"{_tuple(indices)}, {source}, memory_order=ct.MemoryOrder.RELAXED)"
            )
    return "\n\n".join((phase1_helper, *phase2_helpers, "\n".join(lines)))


def _emit_finalize_stage(
    problem: FoldProgram,
    stage: TiledStage,
    sizes: dict[str, int],
) -> str:
    loop = stage.loop
    if loop is None:
        raise NotImplementedError("finalize emission expects a loop stage")
    raw_region = (
        problem.map_finalize_map_vjp_accumulate
        if problem.requires_prefix
        else problem.map_finalize_map_vjp
    )
    if raw_region is None:
        raise ValueError("backward plan requires a finalize region")
    region = _specialize_stage_region(raw_region, stage, problem)
    tiles = {partition.axis: partition.tile for partition in stage.effective_partitions}
    tiled_inner = _tiled_inner_axes(problem, stage)
    if tiled_inner:
        return _emit_finalize_stage_inner_tiled(
            problem, stage, region, sizes, tiles, tiled_inner
        )
    call = next(operation for operation in loop.body if operation.op == "call_region")
    call_output_by_id = {value.id: value for value in call.outputs}
    eligible_acc = _eligible_mma_accumulator_results(region, sizes, tiles)
    # Map eligible persistent loop-carry additions directly into ct.mma accumulators.
    fused_add_by_res: dict[str, str] = {}
    fused_add_ops: set[int] = set()
    carry_acc_dtype: dict[int, str] = {}
    for op_idx, operation in enumerate(loop.body):
        if operation.op == "add":
            call_out = call_output_by_id.get(operation.inputs[1].id)
            if call_out is not None and call_out.name in eligible_acc:
                carry_var = f"state_{operation.inputs[0].name.replace('.', '_')}"
                fused_add_by_res[call_out.name] = carry_var
                fused_add_ops.add(op_idx)
                _, acc_dtype, _ = eligible_acc[call_out.name]
                carry_acc_dtype[operation.inputs[0].id] = acc_dtype
    atomic_destinations = {
        dict(operation.attributes)["destination"]
        for operation in (*loop.body, *stage.commits)
        if operation.op == "atomic_add_relaxed"
    }
    result_id_by_name = dict(region.results)
    fp32_atomic_results = {
        f"partial_grad_input.{dest}"
        for dest in atomic_destinations
        if f"partial_grad_input.{dest}" in result_id_by_name
        and region.nodes[result_id_by_name[f"partial_grad_input.{dest}"]].dtype
        in {"bfloat16", "float16"}
    }
    accumulator_params = {
        res_name: f"acc_{res_name.replace('.', '_')}"
        for res_name, _ in region.results
        if res_name in fused_add_by_res
    }
    helper = _emit_region(
        "map_finalize_map_vjp",
        region,
        sizes,
        tiles,
        accumulator_params=accumulator_params or None,
        fp32_results=fp32_atomic_results or None,
    )
    destinations = tuple(
        dict(operation.attributes)["destination"]
        for operation in (*loop.body, *stage.commits)
        if operation.op in {"store", "atomic_add_relaxed"}
    )
    parameters = tuple(_identifier(binding.name) for binding in stage.bindings) + tuple(
        f"grad_{name.replace('.', '_')}" for name in dict.fromkeys(destinations)
    )
    lines = [
        "@ct.kernel",
        f"def {stage.name}({', '.join(parameters)}):",
        "    pid = ct.bid(0)",
    ]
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
    partition = next(
        item for item in stage.effective_partitions if item.axis == loop.axis.axis
    )
    partition_by_axis = {item.axis: item for item in stage.effective_partitions}
    loop_coordinate = coordinates.get(partition.axis, "0")
    tightened = _monotonic_loop_upper_bound(
        problem.map_fold, partition, partition_by_axis, coordinates
    )
    preamble, for_header, has_extra, base = _emit_loop_structure(
        partition, loop_coordinate, tightened_bound=tightened
    )
    lines.extend(preamble)
    for carry in loop.carries:
        shape = _shape(carry.argument.signature.axes, sizes, tiles)
        init_dtype = carry_acc_dtype.get(
            carry.argument.id, carry.argument.signature.dtype
        )
        lines.append(
            f"    state_{carry.argument.name.replace('.', '_')} = "
            f"ct.zeros({_tuple(shape)}, {_CT_DTYPE[init_dtype]})"
        )
    resident_parameters: dict[int, str] = {}
    for binding, parameter in zip(stage.bindings, stage.parameters, strict=True):
        if binding.name.startswith("prefix."):
            shape = _shape(binding.axes, sizes, tiles)
            indices = (
                loop_coordinate,
                *_tile_indices(binding.axes, coordinates, tiles),
            )
            state_var = f"state_{_identifier(binding.name)}"
            lines.append(
                f"    {state_var} = ct.reshape(ct.load({_identifier(binding.name)}, "
                f"{_tuple(indices)}, {_tuple((1, *shape))}, "
                f"padding_mode=ct.PaddingMode.ZERO), {_tuple(shape)})"
            )
            resident_parameters[parameter.id] = state_var
        elif binding in stage.resident_bindings:
            lines.append(
                _binding_load(
                    binding,
                    indent="    ",
                    coordinates=coordinates,
                    sizes=sizes,
                    tiles=tiles,
                )
            )
            resident_parameters[parameter.id] = f"tile_{_identifier(binding.name)}"
    call_output_by_name = {value.name: value for value in call.outputs}
    has_domain_valid = any(n.op == "domain_valid" for n in region.nodes)

    def emit_iteration(indent: str) -> list[str]:
        tile_coordinates = {**coordinates, partition.axis: "loop_tile"}
        result: list[str] = []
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
        loaded: dict[int, str] = dict(resident_parameters)
        for binding, parameter in zip(stage.bindings, stage.parameters, strict=True):
            if parameter.id in loaded:
                continue
            name = f"tile_{binding.name.replace('.', '_')}"
            result.append(
                _binding_load(
                    binding,
                    indent=body_indent,
                    coordinates=tile_coordinates,
                    sizes=sizes,
                    tiles=tiles,
                )
            )
            loaded[parameter.id] = name
        arguments = [loaded[value.id] for value in call.inputs]
        arguments.extend(
            _axis_index_arguments(region, partition_by_axis, tile_coordinates, sizes)
        )
        if has_domain_valid:
            arguments.append("physical_valid")
        for res_name, _ in region.results:
            if res_name in fused_add_by_res:
                arguments.append(fused_add_by_res[res_name])
        unpack_vars: list[str] = []
        names: dict[int, str] = {}
        updated_prefixes: list[str] = []
        for res_name, _ in region.results:
            if res_name in fused_add_by_res:
                var = fused_add_by_res[res_name]
                names[call_output_by_name[res_name].id] = var
                unpack_vars.append(var)
            elif res_name in call_output_by_name:
                var = f"partial_{res_name.replace('.', '_')}"
                names[call_output_by_name[res_name].id] = var
                unpack_vars.append(var)
            elif res_name.startswith("updated_prefix."):
                suffix = res_name.removeprefix("updated_prefix.").replace(".", "_")
                var = f"next_prefix_{suffix}"
                unpack_vars.append(var)
                updated_prefixes.append(suffix)
            else:
                unpack_vars.append("_")
        lhs_unpack = (
            f"{unpack_vars[0]},"
            if len(unpack_vars) == 1
            else ", ".join(unpack_vars)
        )
        result.append(
            f"{body_indent}{lhs_unpack} = map_finalize_map_vjp({', '.join(arguments)})"
        )
        for suffix in updated_prefixes:
            result.append(f"{body_indent}state_prefix_{suffix} = next_prefix_{suffix}")
        for op_idx, operation in enumerate(loop.body):
            if operation.op == "add":
                carry_name = f"state_{operation.inputs[0].name.replace('.', '_')}"
                if op_idx not in fused_add_ops:
                    result.append(
                        f"{body_indent}{carry_name} += {names[operation.inputs[1].id]}"
                    )
                names[operation.outputs[0].id] = carry_name
            elif operation.op in {"store", "atomic_add_relaxed"}:
                destination = dict(operation.attributes)["destination"]
                source = names[operation.inputs[0].id]
                signature = operation.inputs[0].signature
                iteration_coordinates = {
                    **coordinates,
                    partition.axis: "loop_tile",
                }
                if operation.op == "store":
                    indices = _tile_indices(
                        signature.axes, iteration_coordinates, tiles
                    )
                    result.append(
                        f"{body_indent}ct.store(grad_{destination.replace('.', '_')}, "
                        f"{_tuple(indices)}, {source})"
                    )
                else:
                    indices = _atomic_indices(
                        signature.axes, iteration_coordinates, sizes, tiles
                    )
                    result.append(
                        f"{body_indent}ct.atomic_add(grad_{destination.replace('.', '_')}, "
                        f"{_tuple(indices)}, {source}, memory_order=ct.MemoryOrder.RELAXED)"
                    )
        return result

    lines.extend(for_header)
    lines.extend(emit_iteration("        "))
    if has_extra:
        lines.extend(("    if loop_extra:", f"        loop_tile = loop_offset + {base}"))
        lines.extend(emit_iteration("        "))
    carry_results = {carry.result.id: carry for carry in loop.carries}
    for operation in stage.commits:
        destination = dict(operation.attributes)["destination"]
        carry = carry_results[operation.inputs[0].id]
        source = f"state_{carry.argument.name.replace('.', '_')}"
        signature = operation.inputs[0].signature
        acc_dtype = carry_acc_dtype.get(carry.argument.id, signature.dtype)
        if operation.op == "store":
            if acc_dtype != signature.dtype:
                source = f"({source}).astype({_CT_DTYPE[signature.dtype]})"
            indices = _tile_indices(signature.axes, coordinates, tiles)
            lines.append(
                f"    ct.store(grad_{destination.replace('.', '_')}, "
                f"{_tuple(indices)}, {source})"
            )
        else:
            if signature.dtype in {"bfloat16", "float16"} and acc_dtype != "float32":
                source = f"({source}).astype(ct.float32)"
            elif signature.dtype not in {"bfloat16", "float16"} and acc_dtype != signature.dtype:
                source = f"({source}).astype({_CT_DTYPE[signature.dtype]})"
            indices = _atomic_indices(signature.axes, coordinates, sizes, tiles)
            lines.append(
                f"    ct.atomic_add(grad_{destination.replace('.', '_')}, "
                f"{_tuple(indices)}, {source}, memory_order=ct.MemoryOrder.RELAXED)"
            )
    return f"{helper}\n\n" + "\n".join(lines)


def _emit_swizzled_grid_coords(
    specs: list[tuple[str, str, str, str | None]],
    *,
    swizzle_group: int = 8,
) -> tuple[list[str], dict[str, str], dict[str, str]]:
    """Emit CTA grid coordinate unpacking with trivial-dim elision and 2D group-M swizzling.

    Each spec is ``(axis_name, local_var, count_expr, off_expr_or_none)``.
    Returns ``(lines, local_coords, global_coords)``.
    """
    lines: list[str] = []
    local_coords: dict[str, str] = {}
    global_coords: dict[str, str] = {}
    active: list[tuple[str, str, str, str | None]] = []
    for ax, lvar, cnt, off in specs:
        if cnt == "1" and off is None:
            local_coords[ax] = "0"
            global_coords[ax] = "0"
        else:
            active.append((ax, lvar, cnt, off))

    if not active:
        return lines, local_coords, global_coords

    lines.append("    pid = ct.bid(0)")
    # Unpack leading batch axes linearly, then 2D group-M swizzle the final pair
    # for L2 cache locality across shared rows/columns.
    swizzle_pair = len(active) >= 2 and swizzle_group > 1
    linear_part = active[:-2] if swizzle_pair else active
    for ax, lvar, cnt, off in linear_part:
        lines.extend(
            (
                f"    {lvar} = pid % {cnt}",
                f"    pid = pid // {cnt}",
            )
        )
        local_coords[ax] = lvar
        if off is not None:
            gvar = f"global_{ax}"
            lines.append(f"    {gvar} = {off} + {lvar}")
            global_coords[ax] = gvar
        else:
            global_coords[ax] = lvar

    if swizzle_pair:
        (ax_m, lvar_m, cnt_m, off_m), (ax_n, lvar_n, cnt_n, off_n) = active[-2], active[-1]
        lines.extend(
            (
                f"    _num_pid_in_group = {swizzle_group} * {cnt_n}",
                "    _group_id = pid // _num_pid_in_group",
                f"    _first_pid_m = _group_id * {swizzle_group}",
                f"    _group_size_m = ct.minimum({cnt_m} - _first_pid_m, {swizzle_group})",
                "    _pid_in_group = pid % _num_pid_in_group",
                f"    {lvar_m} = _first_pid_m + (_pid_in_group % _group_size_m)",
                f"    {lvar_n} = _pid_in_group // _group_size_m",
            )
        )
        local_coords[ax_m] = lvar_m
        local_coords[ax_n] = lvar_n
        if off_m is not None:
            gvar_m = f"global_{ax_m}"
            lines.append(f"    {gvar_m} = {off_m} + {lvar_m}")
            global_coords[ax_m] = gvar_m
        else:
            global_coords[ax_m] = lvar_m
        if off_n is not None:
            gvar_n = f"global_{ax_n}"
            lines.append(f"    {gvar_n} = {off_n} + {lvar_n}")
            global_coords[ax_n] = gvar_n
        else:
            global_coords[ax_n] = lvar_n

    return lines, local_coords, global_coords


def _emit_chunked_frontier_backward(
    problem: FoldProgram,
    stage1: TiledStage,
    stage2_stages: tuple[TiledStage, ...],
    sizes: dict[str, int],
) -> str:
    """Emit Stage-1 frontier kernel + atomic-free Stage-2 kernels for chunked-frontier backward."""
    if problem.map_finalize_map_vjp is None:
        raise ValueError("chunked-frontier backward requires map_finalize_map_vjp")
    s1_attrs = dict(stage1.epilogue[0].attributes)
    chunks = dict(s1_attrs["chunks"])
    tiled_inner = tuple(s1_attrs["tiled_inner"])
    outer_axes = (*problem.spec.batch_axes, *problem.spec.fold_axes)
    inner_set = set(problem.spec.resolved_inner_axes)

    region = _specialize_stage_region(problem.map_finalize_map_vjp, stage1, problem)
    tiles = {p.axis: p.tile for p in stage1.effective_partitions}
    partition_by_axis = {p.axis: p for p in stage1.effective_partitions}
    bwd_globals = frozenset(
        name for name, _ in region.arguments if not name.startswith("prefix.")
    )
    cf_plan = build_chunked_frontier_plan(
        region, outer_axes, tiled_inner, global_arguments=bwd_globals
    )
    inner_plan = cf_plan.inner_plan
    tiled_arg_set = set(inner_plan.tiled_arguments)
    outer_coord_axes = _outer_coord_axes_for_plan(region, inner_plan, tiles, inner_set)
    arg_name_by_id = {nid: name for name, nid in region.arguments}
    frontier_by_id = cf_plan.frontier_by_id()
    frontier_storage_dtypes = {
        fv.node_id: fv.storage_dtype for fv in cf_plan.frontier_values
    }
    chunked_axes = tuple(a for a in outer_axes if chunks[a] < sizes[a])
    chunk_set = set(chunked_axes)
    scalar_params = tuple(
        item for a in chunked_axes for item in (f"off_{a}", f"count_{a}")
    )

    sections: list[str] = []

    # --- Helper 1: map_finalize_phase1 ---
    phase1_helper = _emit_region(
        "map_finalize_phase1",
        region,
        sizes,
        tiles,
        inner_plan=inner_plan,
        outer_coord_axes=outer_coord_axes,
        extra_return_ids=tuple(fv.node_id for fv in cf_plan.frontier_values),
    )
    sections.append(phase1_helper)

    # --- Kernel 1: map_finalize_frontier ---
    s1_grad_dests = tuple(
        res_name.removeprefix("partial_grad_input.")
        for res_name, _ in cf_plan.stage1_results
    )
    s1_params = (
        tuple(_identifier(b.name) for b in stage1.bindings)
        + tuple(f"frontier_{fv.node_id}" for fv in cf_plan.frontier_values)
        + tuple(f"grad_{dest.replace('.', '_')}" for dest in s1_grad_dests)
        + scalar_params
    )
    lines1 = [
        "@ct.kernel",
        f"def {stage1.name}({', '.join(s1_params)}):",
    ]
    s1_grid_specs: list[tuple[str, str, str, str | None]] = []
    for a in outer_axes:
        if a in chunk_set:
            s1_grid_specs.append((a, f"local_{a}", f"count_{a}", f"off_{a}"))
        else:
            tcount = (sizes[a] + tiles[a] - 1) // tiles[a]
            s1_grid_specs.append((a, f"local_{a}", str(tcount), None))
    s1_grid_lines, local_coords, global_coords = _emit_swizzled_grid_coords(
        s1_grid_specs
    )
    lines1.extend(s1_grid_lines)

    has_domain_valid = any(n.op == "domain_valid" for n in region.nodes)
    guard1 = _tile_mask_guard(problem.map_fold, partition_by_axis, global_coords)
    body_indent = "    "
    if guard1 is not None:
        lines1.append(f"    if {guard1}:")
        body_indent = "        "
    if has_domain_valid:
        lines1.extend(
            f"{body_indent}{line}"
            for line in _physical_valid_lines(outer_axes, partition_by_axis, global_coords)
        )
    p1_arg_exprs: list[str] = []
    for binding in stage1.bindings:
        if binding.name in tiled_arg_set:
            p1_arg_exprs.append(_identifier(binding.name))
        else:
            lines1.append(
                _binding_load(
                    binding,
                    indent=body_indent,
                    coordinates=global_coords,
                    sizes=sizes,
                    tiles=tiles,
                )
            )
            p1_arg_exprs.append(f"tile_{_identifier(binding.name)}")
    p1_arg_exprs.extend(
        _axis_index_arguments(region, partition_by_axis, global_coords, sizes)
    )
    if has_domain_valid:
        p1_arg_exprs.append("physical_valid")
    p1_arg_exprs.extend(global_coords.get(a, "0") for a in outer_coord_axes)

    unpack_vars = [
        f"s1out_{idx}" for idx in range(len(cf_plan.stage1_results))
    ] + [f"fval_{fv.node_id}" for fv in cf_plan.frontier_values]
    lhs = f"{unpack_vars[0]}," if len(unpack_vars) == 1 else ", ".join(unpack_vars)
    lines1.append(f"{body_indent}{lhs} = map_finalize_phase1({', '.join(p1_arg_exprs)})")

    for idx, (res_name, res_nid) in enumerate(cf_plan.stage1_results):
        dest = res_name.removeprefix("partial_grad_input.")
        res_node = region.nodes[res_nid]
        indices = _tile_indices(res_node.axes, global_coords, tiles)
        lines1.append(
            f"{body_indent}ct.store(grad_{dest.replace('.', '_')}, {_tuple(indices)}, s1out_{idx})"
        )

    for fv in cf_plan.frontier_values:
        fvar = f"fval_{fv.node_id}"
        fshape = _shape(fv.axes, sizes, tiles)
        tail_axes = [a for a in fv.axes if sizes[a] % tiles[a] != 0]
        if tail_axes:
            terms: list[str] = []
            for ta in tail_axes:
                dim = fv.axes.index(ta)
                m_shape = tuple(
                    tiles[ta] if d == dim else 1 for d in range(len(fv.axes))
                )
                tvar = f"fvalid_{fv.node_id}_{ta}"
                lines1.append(
                    f"{body_indent}{tvar} = ct.reshape(({global_coords[ta]} * {tiles[ta]} + "
                    f"ct.arange({tiles[ta]}, dtype=ct.int32)) < {sizes[ta]}, {_tuple(m_shape)})"
                )
                terms.append(tvar)
            cond = " & ".join(terms)
            lines1.append(
                f"{body_indent}{fvar} = ct.where(ct.broadcast_to({cond}, {_tuple(fshape)}), "
                f"{fvar}, ct.full({_tuple(fshape)}, 0.0, {_CT_DTYPE[fv.ir_dtype]}))"
            )
        if fv.storage_dtype != fv.ir_dtype:
            lines1.append(
                f"{body_indent}{fvar} = ({fvar}).astype({_CT_DTYPE[fv.storage_dtype]})"
            )
        local_idx = _tile_indices(fv.axes, local_coords, tiles)
        lines1.append(
            f"{body_indent}ct.store(frontier_{fv.node_id}, {_tuple(local_idx)}, {fvar})"
        )

    if guard1 is not None:
        lines1.append("    else:")
        for fv in cf_plan.frontier_values:
            fshape = _shape(fv.axes, sizes, tiles)
            local_idx = _tile_indices(fv.axes, local_coords, tiles)
            lines1.append(
                f"        ct.store(frontier_{fv.node_id}, {_tuple(local_idx)}, "
                f"ct.zeros({_tuple(fshape)}, {_CT_DTYPE[fv.storage_dtype]}))"
            )
        for res_name, res_nid in cf_plan.stage1_results:
            dest = res_name.removeprefix("partial_grad_input.")
            res_node = region.nodes[res_nid]
            rshape = _shape(res_node.axes, sizes, tiles)
            indices = _tile_indices(res_node.axes, global_coords, tiles)
            lines1.append(
                f"        ct.store(grad_{dest.replace('.', '_')}, {_tuple(indices)}, "
                f"ct.zeros({_tuple(rshape)}, {_CT_DTYPE[res_node.dtype]}))"
            )
    sections.append("\n".join(lines1))

    # --- Helpers & Kernels 2_g: atomic-free Stage-2 output contractions ---
    eligible_acc = _eligible_mma_accumulator_plans(region, sizes, tiles)
    for g_idx, (group, s2_stage) in enumerate(
        zip(cf_plan.stage2_groups, stage2_stages, strict=True)
    ):
        scheduled_fids = tuple(dict(s2_stage.epilogue[0].attributes)["frontier_ids"])
        if scheduled_fids != group.frontier_ids:
            raise ValueError(
                f"frontier id mismatch in {s2_stage.name}: schedule={scheduled_fids} vs codegen={group.frontier_ids}"
            )
        g_acc_params: dict[str, str] = {}
        g_mma_layout_res: set[str] = set()
        g_acc_shapes: dict[str, tuple[int, ...]] = {}
        g_acc_perms: dict[str, tuple[int, ...]] = {}
        g_fp32_results: set[str] = set()
        for res_name, res_nid in group.results:
            dest = res_name.removeprefix("partial_grad_input.")
            if res_name in eligible_acc:
                _, _, _, canon_shape, out_perm = eligible_acc[res_name]
                g_acc_params[res_name] = f"acc_{dest.replace('.', '_')}"
                if out_perm is not None:
                    g_mma_layout_res.add(res_name)
                    g_acc_shapes[res_name] = canon_shape
                    g_acc_perms[res_name] = out_perm
            if region.nodes[res_nid].dtype in {"bfloat16", "float16"}:
                g_fp32_results.add(res_name)

        fn_name = f"map_finalize_phase2_{g_idx}"
        idx_nodes = tuple(region.nodes[iid] for iid in group.index_node_ids)
        fn_src, f_ids, untiled_a_ids, _, _ = _emit_phase2_group(
            fn_name,
            region,
            group.as_inner_output_group(),
            sizes,
            tiles,
            accumulator_params=g_acc_params or None,
            mma_layout_acc_results=g_mma_layout_res or None,
            fp32_results=g_fp32_results or None,
            frontier_ids_override=group.frontier_ids,
            untiled_arg_ids_override=group.untiled_arg_ids,
            index_nodes_override=idx_nodes,
            uses_domain_valid_override=group.uses_domain_valid,
            frontier_storage_dtypes=frontier_storage_dtypes,
        )
        sections.append(fn_src)

        is_chunked_k = any(chunks[k] < sizes[k] for k in group.k_outer_axes)
        k_set = set(group.k_outer_axes)
        destinations = tuple(
            res_name.removeprefix("partial_grad_input.") for res_name, _ in group.results
        )
        all_arg_ids = (*untiled_a_ids, *group.tiled_arg_ids)
        s2_params = (
            tuple(f"frontier_{fid}" for fid in f_ids)
            + tuple(_identifier(arg_name_by_id[aid]) for aid in all_arg_ids)
            + tuple(f"grad_{dest.replace('.', '_')}" for dest in destinations)
            + scalar_params
        )

        def _emit_s2_kernel(kernel_name: str, *, mode: str) -> str:
            klines = [
                "@ct.kernel",
                f"def {kernel_name}({', '.join(s2_params)}):",
            ]
            s2_grid_specs: list[tuple[str, str, str, str | None]] = []
            for a in group.grid_outer_axes:
                if a in chunk_set:
                    s2_grid_specs.append((a, f"local_{a}", f"count_{a}", f"off_{a}"))
                else:
                    tcount = (sizes[a] + tiles[a] - 1) // tiles[a]
                    s2_grid_specs.append((a, f"local_{a}", str(tcount), None))
            for d in group.grid_inner_axes:
                tcount = (sizes[d] + tiles[d] - 1) // tiles[d]
                s2_grid_specs.append((d, f"program_{d}", str(tcount), None))
            s2_grid_lines, g_local, g_global = _emit_swizzled_grid_coords(
                s2_grid_specs
            )
            klines.extend(s2_grid_lines)

            # Load K-invariant arguments once before the K-loop.
            resident_args: dict[int, str] = {}
            for aid in all_arg_ids:
                anode = region.nodes[aid]
                if not (set(anode.axes) & k_set):
                    aname = _identifier(arg_name_by_id[aid])
                    tvar = f"res_{aname}"
                    klines.append(
                        f"    {tvar} = ct.load({aname}, "
                        f"{_tuple(_tile_indices(anode.axes, g_global, tiles))}, "
                        f"{_tuple(_shape(anode.axes, sizes, tiles))}, "
                        "padding_mode=ct.PaddingMode.ZERO)"
                    )
                    resident_args[aid] = tvar

            # Initialize FP32 register accumulators (in MMA canonical layout if permuted).
            acc_vars: dict[str, str] = {}
            acc_dtypes: dict[str, str] = {}
            for res_name, res_nid in group.results:
                dest = res_name.removeprefix("partial_grad_input.")
                res_node = region.nodes[res_nid]
                adtype = (
                    "float32"
                    if res_node.dtype in {"bfloat16", "float16"}
                    else res_node.dtype
                )
                avar = f"acc_{dest.replace('.', '_')}"
                acc_vars[res_name] = avar
                acc_dtypes[res_name] = adtype
                init_shape = g_acc_shapes.get(
                    res_name, _shape(res_node.axes, sizes, tiles)
                )
                klines.append(
                    f"    {avar} = ct.zeros({_tuple(init_shape)}, {_CT_DTYPE[adtype]})"
                )

            # Nested K-loop(s) over group.k_outer_axes.
            indent = "    "
            iter_local = dict(g_local)
            iter_global = dict(g_global)
            for k in group.k_outer_axes:
                if k in chunk_set:
                    klines.append(f"{indent}for local_{k} in range(count_{k}):")
                    indent += "    "
                    klines.append(f"{indent}global_{k} = off_{k} + local_{k}")
                    iter_local[k] = f"local_{k}"
                    iter_global[k] = f"global_{k}"
                else:
                    tcount = (sizes[k] + tiles[k] - 1) // tiles[k]
                    klines.append(f"{indent}for local_{k} in range({tcount}):")
                    indent += "    "
                    iter_local[k] = f"local_{k}"
                    iter_global[k] = f"local_{k}"

            guard2 = _tile_mask_guard(problem.map_fold, partition_by_axis, iter_global)
            if guard2 is not None:
                klines.append(f"{indent}if {guard2}:")
                indent += "    "
            if group.uses_domain_valid:
                klines.extend(
                    f"{indent}{line}"
                    for line in _physical_valid_lines(
                        outer_axes, partition_by_axis, iter_global
                    )
                )

            call_args: list[str] = []
            for fid in f_ids:
                fv = frontier_by_id[fid]
                fvar = f"ftile_{fid}"
                klines.append(
                    f"{indent}{fvar} = ct.load(frontier_{fid}, "
                    f"{_tuple(_tile_indices(fv.axes, iter_local, tiles))}, "
                    f"{_tuple(_shape(fv.axes, sizes, tiles))}, "
                    "padding_mode=ct.PaddingMode.ZERO)"
                )
                call_args.append(fvar)
            for aid in all_arg_ids:
                if aid in resident_args:
                    call_args.append(resident_args[aid])
                else:
                    anode = region.nodes[aid]
                    aname = _identifier(arg_name_by_id[aid])
                    tvar = f"ktile_{aname}"
                    klines.append(
                        f"{indent}{tvar} = ct.load({aname}, "
                        f"{_tuple(_tile_indices(anode.axes, iter_global, tiles))}, "
                        f"{_tuple(_shape(anode.axes, sizes, tiles))}, "
                        "padding_mode=ct.PaddingMode.ZERO)"
                    )
                    call_args.append(tvar)
            for inode in idx_nodes:
                ax = inode.attribute("axis")
                part = partition_by_axis.get(ax)
                if part is None:
                    call_args.append(
                        f"ct.arange({sizes[ax]}, dtype={_CT_DTYPE[inode.dtype]})"
                    )
                else:
                    coord = iter_global.get(ax, "0")
                    call_args.append(
                        f"({coord} * {part.tile} + ct.arange({part.tile}, dtype={_CT_DTYPE[inode.dtype]}))"
                    )
            if group.uses_domain_valid:
                call_args.append("physical_valid")
            for res_name, _ in group.results:
                if res_name in g_acc_params:
                    call_args.append(acc_vars[res_name])

            out_vars: list[str] = []
            for res_name, _ in group.results:
                if res_name in g_acc_params:
                    out_vars.append(acc_vars[res_name])
                else:
                    out_vars.append(f"p2part_{res_name.replace('.', '_')}")
            out_lhs = f"{out_vars[0]}," if len(out_vars) == 1 else ", ".join(out_vars)
            klines.append(f"{indent}{out_lhs} = {fn_name}({', '.join(call_args)})")
            for (res_name, _), ovar in zip(group.results, out_vars, strict=True):
                if res_name not in g_acc_params:
                    klines.append(f"{indent}{acc_vars[res_name]} = {acc_vars[res_name]} + {ovar}")

            # Epilogue store / chunk-level accumulate.
            for res_name, res_nid in group.results:
                dest = res_name.removeprefix("partial_grad_input.")
                res_node = region.nodes[res_nid]
                grad_buf = f"grad_{dest.replace('.', '_')}"
                g_indices = _tile_indices(res_node.axes, g_global, tiles)
                g_shape = _shape(res_node.axes, sizes, tiles)
                avar = acc_vars[res_name]
                if res_name in g_acc_perms:
                    avar = f"ct.permute({avar}, {_tuple(g_acc_perms[res_name])})"
                if mode == "direct":
                    val_expr = (
                        f"({avar}).astype({_CT_DTYPE[res_node.dtype]})"
                        if acc_dtypes[res_name] != res_node.dtype
                        else avar
                    )
                    klines.append(
                        f"    ct.store({grad_buf}, {_tuple(g_indices)}, {val_expr})"
                    )
                elif mode == "first":
                    klines.append(
                        f"    ct.store({grad_buf}, {_tuple(g_indices)}, {avar})"
                    )
                else:
                    pvar = f"prev_{dest.replace('.', '_')}"
                    klines.append(
                        f"    {pvar} = ct.load({grad_buf}, {_tuple(g_indices)}, "
                        f"{_tuple(g_shape)}, padding_mode=ct.PaddingMode.ZERO)"
                    )
                    klines.append(
                        f"    ct.store({grad_buf}, {_tuple(g_indices)}, {pvar} + {avar})"
                    )
            return "\n".join(klines)

        if not is_chunked_k:
            sections.append(_emit_s2_kernel(s2_stage.name, mode="direct"))
        else:
            sections.append(_emit_s2_kernel(f"{s2_stage.name}_first", mode="first"))
            sections.append(_emit_s2_kernel(f"{s2_stage.name}_accum", mode="accum"))

    return "\n\n".join(sections)


def emit_cutile_backward_source(
    specialized: SpecializedSchedule,
) -> str:
    """Emit inspectable cuTile kernels from a specialized backward schedule."""
    if getattr(specialized.target, "name", specialized.target) != "cutile":
        raise ValueError("emit_cutile_backward_source requires a CuTile schedule")
    if not isinstance(specialized.program, FoldProgram):
        raise TypeError("specialized schedule does not contain a FoldProgram")
    if not isinstance(specialized.implementation, TiledPlan):
        raise TypeError("specialized schedule does not contain a TiledPlan")
    problem = specialized.program
    plan = specialized.implementation
    sizes = dict(specialized.shape)
    if len(plan.stages) > 2 and any(b.name == "frontier_chunk" for b in plan.buffers):
        embed = plan.stages[0]
        stage1 = plan.stages[1]
        stage2_stages = plan.stages[2:]
        embed_src = _emit_embed_stage(problem, embed, sizes)
        parts = [
            "import cuda.tile as ct",
            *( [embed_src] if embed_src else [] ),
            _emit_chunked_frontier_backward(problem, stage1, stage2_stages, sizes),
        ]
        source = "\n\n".join(parts)
        compile(source, "<generated-cutile-backward>", "exec")
        return source
    if len(plan.stages) != 2:
        raise NotImplementedError("backward emission expects embed and finalize stages")
    embed, finalize = plan.stages
    embed_src = _emit_embed_stage(problem, embed, sizes)
    parts = [
        "import cuda.tile as ct",
        *( [embed_src] if embed_src else [] ),
        _emit_finalize_stage(problem, finalize, sizes),
    ]
    source = "\n\n".join(parts)
    compile(source, "<generated-cutile-backward>", "exec")
    return source


__all__ = ["emit_cutile_backward_source", "emit_cutile_source"]
