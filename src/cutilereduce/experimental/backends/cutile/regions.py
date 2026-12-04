"""Lower tensor regions to CuTile function bodies, independently of schedules."""

from __future__ import annotations

import math
from typing import Any

from cutilereduce.experimental.ir.core import (
    ContractionAxes,
    ContractionPrecision,
    TensorNode,
    TensorProgram,
    TensorRegion,
)
from cutilereduce.experimental.ir.passes import program_to_region


_CT_DTYPE = {
    "bool": "ct.bool_",
    "int32": "ct.int32",
    "int64": "ct.int64",
    "float16": "ct.float16",
    "bfloat16": "ct.bfloat16",
    "float32": "ct.float32",
    "float64": "ct.float64",
}


def _product(values: tuple[int, ...]) -> int:
    return math.prod(values) if values else 1


def _tuple(values: tuple[Any, ...]) -> str:
    body = ", ".join(map(str, values))
    if len(values) == 1:
        body += ","
    return f"({body})"


def _attribute(node: TensorNode, name: str, default: Any = None) -> Any:
    return dict(node.attributes).get(name, default)


def _literal(value: Any) -> str:
    if isinstance(value, float) and math.isinf(value):
        return "float('-inf')" if value < 0 else "float('inf')"
    return repr(value)


def _identifier(name: str) -> str:
    return name.replace(".", "_")


def _shape(
    axes: tuple[str, ...], sizes: dict[str, int], tiles: dict[str, int]
) -> tuple[int, ...]:
    return tuple(tiles.get(axis, sizes[axis]) for axis in axes)


def _aligned(
    expression: str,
    source: tuple[str, ...],
    target: tuple[str, ...],
    sizes: dict[str, int],
    tiles: dict[str, int],
) -> str:
    present = tuple(axis for axis in target if axis in source)
    result = expression
    if present != source:
        permutation = tuple(source.index(axis) for axis in present)
        result = f"ct.permute({result}, {_tuple(permutation)})"
    aligned_shape = tuple(
        tiles.get(axis, sizes[axis]) if axis in source else 1 for axis in target
    )
    if aligned_shape != _shape(source, sizes, tiles):
        result = f"ct.reshape({result}, {_tuple(aligned_shape)})"
    target_shape = _shape(target, sizes, tiles)
    if aligned_shape != target_shape:
        result = f"ct.broadcast_to({result}, {_tuple(target_shape)})"
    return result


def _contract(
    node: TensorNode,
    input_nodes: list[TensorNode],
    inputs: list[str],
    sizes: dict[str, int],
    tiles: dict[str, int],
) -> str:
    partition = _attribute(node, "contraction_axes")
    if not isinstance(partition, ContractionAxes):
        raise TypeError("contract node is missing contraction-axis metadata")
    precision = _attribute(node, "precision")
    if precision is not None and not isinstance(precision, ContractionPrecision):
        raise TypeError("contract node has invalid precision metadata")
    if not partition.lhs_free and not partition.rhs_free:
        # Non-MMA dot / batched_dot (m == 1, n == 1): lower via aligned
        # elementwise multiply + ct.sum instead of an illegal 1x1 ct.mma.
        lhs_expr = inputs[0]
        rhs_expr = inputs[1]
        if precision is not None and precision.operand_dtype is not None:
            operand = _CT_DTYPE[precision.operand_dtype]
            if input_nodes[0].dtype != precision.operand_dtype:
                lhs_expr = f"({lhs_expr}).astype({operand})"
            if input_nodes[1].dtype != precision.operand_dtype:
                rhs_expr = f"({rhs_expr}).astype({operand})"
        full_axes = (*node.axes, *partition.reduce)
        lhs_aligned = _aligned(
            lhs_expr, input_nodes[0].axes, full_axes, sizes, tiles
        )
        rhs_aligned = _aligned(
            rhs_expr, input_nodes[1].axes, full_axes, sizes, tiles
        )
        product = f"({lhs_aligned}) * ({rhs_aligned})"
        effective_dtype = (
            precision.operand_dtype
            if precision is not None and precision.operand_dtype is not None
            else None
        )
        if (
            (effective_dtype is not None and effective_dtype != node.dtype)
            or input_nodes[0].dtype != node.dtype
            or input_nodes[1].dtype != node.dtype
        ):
            product = f"({product}).astype({_CT_DTYPE[node.dtype]})"
        reduce_dims = tuple(range(len(node.axes), len(full_axes)))
        axis_arg = (
            reduce_dims[0] if len(reduce_dims) == 1 else _tuple(reduce_dims)
        )
        result = f"ct.sum({product}, axis={axis_arg})"
        if node.axes:
            result = f"ct.reshape({result}, {_tuple(_shape(node.axes, sizes, tiles))})"
        if node.op == "contract_accumulate":
            acc = _aligned(
                inputs[2], input_nodes[2].axes, node.axes, sizes, tiles
            )
            if input_nodes[2].dtype != node.dtype:
                acc = f"({acc}).astype({_CT_DTYPE[node.dtype]})"
            result = f"({acc}) + ({result})"
        return result

    batch = partition.batch
    lhs_order = (*batch, *partition.lhs_free, *partition.reduce)
    rhs_order = (*batch, *partition.rhs_free, *partition.reduce)
    rhs_direct_order = (*batch, *partition.reduce, *partition.rhs_free)

    def reorder(value: str, source: tuple[str, ...], target: tuple[str, ...]) -> str:
        if source == target:
            return value
        permutation = tuple(source.index(axis) for axis in target)
        return f"ct.permute({value}, {_tuple(permutation)})"

    lhs = reorder(inputs[0], input_nodes[0].axes, lhs_order)
    # MMA consumes its RHS as KxN. When the logical producer already carries
    # that order, retain it instead of permuting to NxK only to transpose it
    # back. Score contractions normally use the fallback; the LWS numerator's
    # value input is naturally KxN.
    rhs_is_direct = input_nodes[1].axes == rhs_direct_order
    rhs = reorder(
        inputs[1], input_nodes[1].axes, rhs_direct_order if rhs_is_direct else rhs_order
    )
    if precision is not None and precision.operand_dtype is not None:
        operand = _CT_DTYPE[precision.operand_dtype]
        if input_nodes[0].dtype != precision.operand_dtype:
            lhs = f"({lhs}).astype({operand})"
        if input_nodes[1].dtype != precision.operand_dtype:
            rhs = f"({rhs}).astype({operand})"
    batch_size = _product(_shape(batch, sizes, tiles))
    batch_shape = (batch_size,) if batch else ()
    m = _product(_shape(partition.lhs_free, sizes, tiles))
    n = _product(_shape(partition.rhs_free, sizes, tiles))
    k = _product(_shape(partition.reduce, sizes, tiles))
    lhs = f"ct.reshape({lhs}, {_tuple((*batch_shape, m, k))})"
    rhs_shape = (*batch_shape, k, n) if rhs_is_direct else (*batch_shape, n, k)
    rhs = f"ct.reshape({rhs}, {_tuple(rhs_shape)})"
    if not rhs_is_direct:
        rhs = f"ct.transpose({rhs})" if not batch else f"ct.transpose({rhs}, 1, 2)"
    accumulator = (
        f"ct.reshape({inputs[2]}, {_tuple((*batch_shape, m, n))})"
        if node.op == "contract_accumulate"
        else f"ct.zeros({_tuple((*batch_shape, m, n))}, {_CT_DTYPE[node.dtype]})"
    )
    result = f"ct.mma({lhs}, {rhs}, {accumulator})"
    result_shape = _shape(node.axes, sizes, tiles)
    if result_shape != (*batch_shape, m, n):
        result = f"ct.reshape({result}, {_tuple(result_shape)})"
    return result


def _emit_region(
    name: str,
    region: TensorRegion,
    sizes: dict[str, int],
    tiles: dict[str, int],
) -> str:
    nested_names: dict[int, str] = {}
    nested_helpers: list[str] = []

    def collect_nested(current: TensorRegion, local_tiles: dict[str, int]) -> None:
        for item in current.nodes:
            combine = _attribute(item, "combine_region")
            if isinstance(combine, TensorProgram) and id(combine) not in nested_names:
                child = program_to_region(combine)
                child_tiles = {a: local_tiles[a] for a in child.axes if a in local_tiles}
                collect_nested(child, child_tiles)
                helper_name = f"_{name}_combine_{len(nested_names)}"
                nested_names[id(combine)] = helper_name
                nested_helpers.append(
                    _emit_region_body(helper_name, child, sizes, child_tiles, nested_names)
                )

    collect_nested(region, tiles)
    body = _emit_region_body(name, region, sizes, tiles, nested_names)
    if nested_helpers:
        return "\n\n".join((*nested_helpers, body))
    return body


def _emit_region_body(
    name: str,
    region: TensorRegion,
    sizes: dict[str, int],
    tiles: dict[str, int],
    nested_names: dict[int, str],
) -> str:
    argument_names = {
        node_id: argument.replace(".", "_") for argument, node_id in region.arguments
    }
    index_nodes = tuple(node for node in region.nodes if node.op == "axis_index")
    domain_nodes = tuple(node for node in region.nodes if node.op == "domain_valid")
    parameters = ", ".join(
        (
            *argument_names.values(),
            *(f"axis_index_{node.attribute('axis')}" for node in index_nodes),
            *(("domain_valid",) if domain_nodes else ()),
        )
    )
    lines = ["@ct.function", f"def {name}({parameters}):"]
    values: dict[int, str] = dict(argument_names)
    values.update(
        (node.id, f"axis_index_{node.attribute('axis')}") for node in index_nodes
    )
    values.update((node.id, "domain_valid") for node in domain_nodes)
    for node in region.nodes:
        if node.id in values:
            continue
        if node.op.startswith("associative_scan_") or node.op == "associative_fold":
            combine = _attribute(node, "combine_region")
            if not isinstance(combine, TensorProgram):
                raise TypeError("associative op is missing its combine_region")
            is_scan = node.op.startswith("associative_scan_")
            group = tuple(
                candidate
                for candidate in region.nodes
                if (
                    candidate.op.startswith("associative_scan_")
                    if is_scan
                    else candidate.op == "associative_fold"
                )
                and candidate.inputs == node.inputs
                and _attribute(candidate, "combine_region") == combine
                and _attribute(candidate, "over") == _attribute(node, "over")
            )
            over_axes = tuple(_attribute(node, "over"))
            if is_scan:
                if len(over_axes) != 1:
                    raise ValueError("associative scan requires one axis")
                scan_axis = over_axes[0]
                scan_extent = tiles.get(scan_axis, sizes[scan_axis])
                prefix_nodes = {
                    tuple(_attribute(c, "result_path")): c
                    for c in group
                    if c.op == "associative_scan_prefix"
                }
                final_nodes = {
                    tuple(_attribute(c, "result_path")): c
                    for c in group
                    if c.op == "associative_scan_final"
                }
                paths = tuple(prefix_nodes or final_nodes)
                leaf_count = len(paths)
                factor_ids = node.inputs[:leaf_count]
                initial_ids = node.inputs[leaf_count:]
                state_names: dict[tuple[str, ...], str] = {}
                for idx, (path, factor_id, initial_id) in enumerate(
                    zip(paths, factor_ids, initial_ids, strict=True)
                ):
                    f_node = region.nodes[factor_id]
                    i_node = region.nodes[initial_id]
                    s_axes = tuple(a for a in f_node.axes if a != scan_axis)
                    s_var = f"state_{node.id}_{idx}"
                    state_names[path] = s_var
                    lines.append(
                        f"    {s_var} = {_aligned(values[initial_id], i_node.axes, s_axes, sizes, tiles)}"
                    )
                    if path in prefix_nodes:
                        p_node = prefix_nodes[path]
                        p_var = f"v{p_node.id}"
                        lines.append(
                            f"    {p_var} = ct.zeros({_tuple(_shape(p_node.axes, sizes, tiles))}, {_CT_DTYPE[p_node.dtype]})"
                        )
                        values[p_node.id] = p_var
                scan_var = f"scan_{node.id}"
                lines.append(f"    for {scan_var} in range({scan_extent}):")
                factor_names: dict[tuple[str, ...], str] = {}
                for idx, (path, factor_id) in enumerate(
                    zip(paths, factor_ids, strict=True)
                ):
                    f_node = region.nodes[factor_id]
                    s_axes = tuple(a for a in f_node.axes if a != scan_axis)
                    if path in prefix_nodes:
                        p_node = prefix_nodes[path]
                        p_dim = p_node.axes.index(scan_axis)
                        p_slice = tuple(
                            1 if d == p_dim else tiles.get(a, sizes[a])
                            for d, a in enumerate(p_node.axes)
                        )
                        p_grid = _tuple(
                            tuple(
                                scan_var if d == p_dim else 0
                                for d in range(len(p_node.axes))
                            )
                        )
                        lines.append(
                            f"        {values[p_node.id]} = ct.insert({values[p_node.id]}, {p_grid}, "
                            f"ct.reshape({state_names[path]}, {_tuple(p_slice)}))"
                        )
                    f_dim = f_node.axes.index(scan_axis)
                    f_slice = tuple(
                        1 if d == f_dim else tiles.get(a, sizes[a])
                        for d, a in enumerate(f_node.axes)
                    )
                    f_grid = _tuple(
                        tuple(
                            scan_var if d == f_dim else 0
                            for d in range(len(f_node.axes))
                        )
                    )
                    f_var = f"factor_{node.id}_{idx}"
                    factor_names[path] = f_var
                    lines.append(
                        f"        {f_var} = ct.reshape(ct.extract({values[factor_id]}, {f_grid}, {_tuple(f_slice)}), "
                        f"{_tuple(_shape(s_axes, sizes, tiles))})"
                    )
                combine_region = program_to_region(combine)
                combine_args = []
                for arg_name, _ in combine_region.arguments:
                    side, *parts = arg_name.split(".")
                    p_key = tuple(parts)
                    combine_args.append(
                        state_names[p_key] if side == "left" else factor_names[p_key]
                    )
                comb_var = f"combined_{node.id}"
                lines.append(
                    f"        {comb_var} = {nested_names[id(combine)]}({', '.join(combine_args)})"
                )
                for idx, path in enumerate(paths):
                    lines.append(f"        {state_names[path]} = {comb_var}[{idx}]")
                for path, final_node in final_nodes.items():
                    values[final_node.id] = state_names[path]
            else:
                fold_nodes = {
                    tuple(_attribute(c, "result_path")): c for c in group
                }
                paths = tuple(fold_nodes)
                leaf_count = len(paths)
                factor_ids = node.inputs[:leaf_count]
                initial_ids = node.inputs[leaf_count:]
                state_names = {}
                for idx, (path, factor_id, initial_id) in enumerate(
                    zip(paths, factor_ids, initial_ids, strict=True)
                ):
                    f_node = region.nodes[factor_id]
                    i_node = region.nodes[initial_id]
                    s_axes = tuple(a for a in f_node.axes if a not in over_axes)
                    s_var = f"state_{node.id}_{idx}"
                    state_names[path] = s_var
                    lines.append(
                        f"    {s_var} = {_aligned(values[initial_id], i_node.axes, s_axes, sizes, tiles)}"
                    )
                loop_vars = {
                    ax: f"fold_{node.id}_{d}" for d, ax in enumerate(over_axes)
                }
                indent = "    "
                for ax in over_axes:
                    ext = tiles.get(ax, sizes[ax])
                    lines.append(f"{indent}for {loop_vars[ax]} in range({ext}):")
                    indent += "    "
                factor_names = {}
                for idx, (path, factor_id) in enumerate(
                    zip(paths, factor_ids, strict=True)
                ):
                    f_node = region.nodes[factor_id]
                    s_axes = tuple(a for a in f_node.axes if a not in over_axes)
                    f_slice = tuple(
                        1 if a in loop_vars else tiles.get(a, sizes[a])
                        for a in f_node.axes
                    )
                    f_grid = _tuple(
                        tuple(
                            loop_vars[a] if a in loop_vars else 0
                            for a in f_node.axes
                        )
                    )
                    f_var = f"factor_{node.id}_{idx}"
                    factor_names[path] = f_var
                    lines.append(
                        f"{indent}{f_var} = ct.reshape(ct.extract({values[factor_id]}, {f_grid}, {_tuple(f_slice)}), "
                        f"{_tuple(_shape(s_axes, sizes, tiles))})"
                    )
                combine_region = program_to_region(combine)
                combine_args = []
                for arg_name, _ in combine_region.arguments:
                    side, *parts = arg_name.split(".")
                    p_key = tuple(parts)
                    combine_args.append(
                        state_names[p_key] if side == "left" else factor_names[p_key]
                    )
                comb_var = f"combined_{node.id}"
                lines.append(
                    f"{indent}{comb_var} = {nested_names[id(combine)]}({', '.join(combine_args)})"
                )
                for idx, path in enumerate(paths):
                    lines.append(f"{indent}{state_names[path]} = {comb_var}[{idx}]")
                for path, fold_node in fold_nodes.items():
                    values[fold_node.id] = state_names[path]
            continue
        variable = f"v{node.id}"
        inputs = [values[value] for value in node.inputs]
        input_nodes = [region.nodes[value] for value in node.inputs]
        match node.op:
            case "constant":
                expression = _literal(_attribute(node, "value"))
            case "zero" | "full":
                fill = 0 if node.op == "zero" else _attribute(node, "value")
                expression = (
                    f"ct.full({_tuple(_shape(node.axes, sizes, tiles))}, "
                    f"{_literal(fill)}, {_CT_DTYPE[node.dtype]})"
                )
            case "add" | "subtract" | "multiply" | "divide":
                symbol = {
                    "add": "+",
                    "subtract": "-",
                    "multiply": "*",
                    "divide": "/",
                }[node.op]
                left = _aligned(inputs[0], input_nodes[0].axes, node.axes, sizes, tiles)
                right = _aligned(
                    inputs[1], input_nodes[1].axes, node.axes, sizes, tiles
                )
                expression = f"({left}) {symbol} ({right})"
            case (
                "neg"
                | "exp"
                | "exp2"
                | "log"
                | "log2"
                | "sqrt"
                | "rsqrt"
                | "abs"
                | "sin"
                | "cos"
                | "tanh"
                | "stop_gradient"
                | "logical_not"
                | "sigmoid"
            ):
                operand = _aligned(
                    inputs[0], input_nodes[0].axes, node.axes, sizes, tiles
                )
                if node.op == "stop_gradient":
                    expression = operand
                elif node.op == "neg":
                    expression = f"-({operand})"
                elif node.op == "logical_not":
                    expression = f"~({operand})"
                elif node.op == "sigmoid":
                    work = (
                        f"({operand}).astype(ct.float32)"
                        if node.dtype in {"float16", "bfloat16"}
                        else operand
                    )
                    name = f"sigmoid_exp_{node.id}"
                    lines.append(f"    {name} = ct.exp(-ct.abs({work}))")
                    expression = f"ct.where(({work}) >= 0, 1 / (1 + {name}), {name} / (1 + {name}))"
                    expression = f"({expression}).astype({_CT_DTYPE[node.dtype]})"
                else:
                    expression = f"ct.{node.op}({operand})"
            case "log1p" | "expm1":
                raise NotImplementedError(
                    f"CuTile has no stable lowering for {node.op}"
                )
            case (
                "minimum"
                | "maximum"
                | "logical_and"
                | "logical_or"
                | "floor_divide"
                | "remainder"
            ):
                left, right = [
                    _aligned(value, source.axes, node.axes, sizes, tiles)
                    for value, source in zip(inputs, input_nodes, strict=True)
                ]
                if node.op in {"minimum", "maximum"}:
                    expression = f"ct.{node.op}({left}, {right}, propagate_nan=True)"
                elif node.op in {"logical_and", "logical_or"}:
                    expression = (
                        f"({left}) {'&' if node.op == 'logical_and' else '|'} ({right})"
                    )
                else:
                    # CuTile integer // rounds toward negative infinity.
                    quotient = f"integer_q_{node.id}"
                    lines.append(f"    {quotient} = ({left}) // ({right})")
                    expression = (
                        quotient
                        if node.op == "floor_divide"
                        else f"(({left}) - {quotient} * ({right}))"
                    )
            case "clamp":
                expression = _aligned(
                    inputs[0], input_nodes[0].axes, node.axes, sizes, tiles
                )
                for bound, op in (("min", "maximum"), ("max", "minimum")):
                    value = _attribute(node, bound)
                    if value is not None:
                        expression = f"ct.{op}({expression}, {_literal(value)}, propagate_nan=True)"
            case "powi":
                from cutilereduce.experimental.ir.ops import multiplication_chain

                exponent = _attribute(node, "exponent")
                powers = [
                    _aligned(inputs[0], input_nodes[0].axes, node.axes, sizes, tiles)
                ]
                for left, right in (
                    multiplication_chain(abs(exponent)) if exponent else ()
                ):
                    name = f"power_{node.id}_{len(powers)}"
                    lines.append(f"    {name} = ({powers[left]}) * ({powers[right]})")
                    powers.append(name)
                expression = (
                    powers[-1]
                    if exponent
                    else f"ct.full({_tuple(_shape(node.axes, sizes, tiles))}, 1, {_CT_DTYPE[node.dtype]})"
                )
                if exponent < 0:
                    expression = f"1 / ({expression})"
            case "cast":
                expression = f"({inputs[0]}).astype({_CT_DTYPE[node.dtype]})"
            case "where" | "mask_identity":
                aligned = [
                    _aligned(value, source.axes, node.axes, sizes, tiles)
                    for value, source in zip(inputs, input_nodes, strict=True)
                ]
                expression = f"ct.where({', '.join(aligned)})"
            case op if op.startswith("compare_"):
                symbol = {
                    "compare_eq": "==",
                    "compare_equal": "==",
                    "compare_ne": "!=",
                    "compare_not_equal": "!=",
                    "compare_lt": "<",
                    "compare_less": "<",
                    "compare_le": "<=",
                    "compare_less_equal": "<=",
                    "compare_gt": ">",
                    "compare_greater": ">",
                    "compare_ge": ">=",
                    "compare_greater_equal": ">=",
                }[op]
                target = node.axes
                left = _aligned(inputs[0], input_nodes[0].axes, target, sizes, tiles)
                right = _aligned(inputs[1], input_nodes[1].axes, target, sizes, tiles)
                expression = f"({left}) {symbol} ({right})"
            case op if op.startswith("reduce_"):
                over = tuple(_attribute(node, "over"))
                axes = tuple(input_nodes[0].axes.index(axis) for axis in over)
                function = "sum" if op == "reduce_sum" else "max"
                expression = f"ct.{function}({inputs[0]}, axis={axes[0] if len(axes) == 1 else _tuple(axes)})"
            case op if op.startswith("scan_"):
                over = _attribute(node, "over")
                axis_name = over[0] if isinstance(over, tuple) else over
                axis = input_nodes[0].axes.index(axis_name)
                expression = (
                    f"ct.cumsum({inputs[0]}, axis={axis}, "
                    f"reverse={bool(_attribute(node, 'reverse', False))})"
                )
                if _attribute(node, "exclusive", False):
                    expression = f"({expression}) - ({inputs[0]})"
            case "contract" | "contract_accumulate":
                expression = _contract(node, input_nodes, inputs, sizes, tiles)
            case _:
                raise NotImplementedError(
                    f"cuTile emission does not support tensor op {node.op!r}"
                )
        lines.append(f"    {variable} = {expression}")
        values[node.id] = variable
    results = tuple(values[node_id] for _, node_id in region.results)
    lines.append(f"    return {_tuple(results)}")
    return "\n".join(lines)
