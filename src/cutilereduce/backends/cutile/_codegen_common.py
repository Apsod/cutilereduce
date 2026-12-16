"""Shared cuTile kernel emission helpers (coordinates, masks, loops, loads)."""

from __future__ import annotations

from typing import Any

from cutilereduce.compiler.operator import FoldProgram
from cutilereduce.ir.core import TensorRegion
from cutilereduce.ir.facts import InnerAxisPlan
from cutilereduce.ir.passes import (
    CompoundIntervalGuard,
    IntervalEndpoint,
    IntervalGuard,
    build_tile_mask_guard,
    realize_contraction_precision,
    specialize_full_domain,
)
from cutilereduce.planning.ssa import TiledStage

from .regions import _CT_DTYPE, _identifier, _literal, _shape, _tuple

_CT_GUARD_OPS = {"lt": "<", "le": "<=", "gt": ">", "ge": ">=", "eq": "==", "ne": "!="}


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
