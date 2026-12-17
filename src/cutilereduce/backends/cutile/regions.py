"""Lower tensor regions to CuTile function bodies, independently of schedules."""

from __future__ import annotations

import math
from typing import Any

from cutilereduce.ir.contraction import (
    ContractionOperandView,
    plan_contraction,
)
from cutilereduce.ir.core import (
    ContractionAxes,
    ContractionPrecision,
    TensorNode,
    TensorProgram,
    TensorRegion,
    resolve_axis_aliases,
)
from cutilereduce.ir.facts import InnerAxisPlan, InnerOutputGroup, InnerReductionSite
from cutilereduce.ir.passes import program_to_region


_CT_DTYPE = {
    "bool": "ct.bool_",
    "int32": "ct.int32",
    "uint32": "ct.uint32",
    "int64": "ct.int64",
    "float16": "ct.float16",
    "bfloat16": "ct.bfloat16",
    "float32": "ct.float32",
    "float64": "ct.float64",
}


def _unique_axis_index_specs(
    nodes: tuple[TensorNode, ...],
) -> tuple[tuple[str, str, str], ...]:
    """Return deduplicated ``(axis, dtype, param_name)`` specs for ``axis_index`` nodes."""
    dtypes_by_axis: dict[str, set[str]] = {}
    ordered_pairs: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for node in nodes:
        if node.op != "axis_index":
            continue
        axis = str(node.attribute("axis"))
        pair = (axis, node.dtype)
        dtypes_by_axis.setdefault(axis, set()).add(node.dtype)
        if pair not in seen:
            seen.add(pair)
            ordered_pairs.append(pair)
    return tuple(
        (
            axis,
            dtype,
            f"axis_index_{axis}"
            if len(dtypes_by_axis[axis]) == 1
            else f"axis_index_{axis}_{dtype}",
        )
        for axis, dtype in ordered_pairs
    )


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
    *,
    accumulator_expr: str | None = None,
    acc_in_mma_layout: bool = False,
    cast_cache: dict[tuple[str, str], str] | None = None,
    lines: list[str] | None = None,
    indent: str = "    ",
) -> str:
    partition = _attribute(node, "contraction_axes")
    if not isinstance(partition, ContractionAxes):
        raise TypeError("contract node is missing contraction-axis metadata")
    precision = _attribute(node, "precision")
    if precision is not None and not isinstance(precision, ContractionPrecision):
        raise TypeError("contract node has invalid precision metadata")
    local_k = _product(_shape(partition.reduce, sizes, tiles))
    if (not partition.lhs_free and not partition.rhs_free) or local_k == 1:
        # Non-MMA dot / batched_dot (m == 1, n == 1) or unit reduction (k == 1):
        # lower via aligned elementwise multiply + ct.sum instead of an illegal ct.mma.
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
        elif accumulator_expr is not None:
            result = f"({accumulator_expr}) + ({result})"
        return result

    local_sizes = {axis: tiles.get(axis, sizes[axis]) for axis in sizes}
    local_sizes.update(tiles)
    plan = plan_contraction(
        node,
        input_nodes,
        local_sizes,
        squeeze_unit_batch=True,
        squeeze_unit_axes=True,
        allow_lhs_transpose=True,
    )

    def render_operand(value: str, view: ContractionOperandView) -> str:
        result = value
        if view.mode == "permute":
            assert view.permutation is not None
            result = f"ct.permute({result}, {_tuple(view.permutation)})"
        if (
            plan.precision is not None
            and plan.precision.operand_dtype is not None
            and view.source_dtype != plan.precision.operand_dtype
        ):
            target_ct = _CT_DTYPE[plan.precision.operand_dtype]
            if (
                cast_cache is not None
                and lines is not None
                and result.isidentifier()
            ):
                key = (result, plan.precision.operand_dtype)
                if key not in cast_cache:
                    cast_var = f"{result}_{plan.precision.operand_dtype}"
                    lines.append(f"{indent}{cast_var} = ({result}).astype({target_ct})")
                    cast_cache[key] = cast_var
                result = cast_cache[key]
            else:
                result = f"({result}).astype({target_ct})"
        if view.mode == "transpose":
            assert view.transposed_shape is not None
            result = f"ct.reshape({result}, {_tuple(view.transposed_shape)})"
            return (
                f"ct.transpose({result}, 1, 2)"
                if plan.use_batched
                else f"ct.transpose({result})"
            )
        return f"ct.reshape({result}, {_tuple(view.shape)})"

    lhs = render_operand(inputs[0], plan.lhs)
    rhs = render_operand(inputs[1], plan.rhs)
    if node.op == "contract_accumulate":
        accumulator = f"ct.reshape({inputs[2]}, {_tuple(plan.matrix_shape)})"
    elif accumulator_expr is not None and (
        plan.output_permutation is None or acc_in_mma_layout
    ):
        accumulator = f"ct.reshape({accumulator_expr}, {_tuple(plan.matrix_shape)})"
    else:
        accumulator = f"ct.zeros({_tuple(plan.matrix_shape)}, {_CT_DTYPE[node.dtype]})"
    result = f"ct.mma({lhs}, {rhs}, {accumulator})"
    result_shape = _shape(node.axes, sizes, tiles)
    if plan.output_permutation is not None:
        if plan.canonical_shape != plan.matrix_shape:
            result = f"ct.reshape({result}, {_tuple(plan.canonical_shape)})"
        if not acc_in_mma_layout:
            result = f"ct.permute({result}, {_tuple(plan.output_permutation)})"
            if accumulator_expr is not None:
                result = f"({accumulator_expr}) + ({result})"
    elif result_shape != plan.matrix_shape:
        result = f"ct.reshape({result}, {_tuple(result_shape)})"
    return result


def _eligible_mma_accumulator_results(
    region: TensorRegion,
    sizes: dict[str, int],
    tiles: dict[str, int],
) -> dict[str, tuple[int, str, str]]:
    """Return ``result_name -> (contract_node_id, acc_dtype, output_dtype)`` for fused ct.mma accumulation.

    Recognizes both direct single-use ``contract`` results and ``cast(contract(...), low_dtype)``
    results so BF16/FP16 persistent carries accumulate in FP32 and cast once at store time.
    """
    return {
        name: (cid, acc_dtype, out_dtype)
        for name, (cid, acc_dtype, out_dtype, _, perm) in _eligible_mma_accumulator_plans(
            region, sizes, tiles
        ).items()
        if perm is None
    }


def _eligible_mma_accumulator_plans(
    region: TensorRegion,
    sizes: dict[str, int],
    tiles: dict[str, int],
) -> dict[str, tuple[int, str, str, tuple[int, ...], tuple[int, ...] | None]]:
    """Return ``result_name -> (contract_id, acc_dtype, out_dtype, canonical_shape, output_perm)``."""
    users: dict[int, int] = {}
    for node in region.nodes:
        for inp in node.inputs:
            users[inp] = users.get(inp, 0) + 1
    local_sizes = {axis: tiles.get(axis, sizes[axis]) for axis in sizes}
    local_sizes.update(tiles)
    eligible: dict[
        str, tuple[int, str, str, tuple[int, ...], tuple[int, ...] | None]
    ] = {}
    for name, node_id in region.results:
        if users.get(node_id, 0) != 0:
            continue
        result_node = region.nodes[node_id]
        if result_node.op == "contract":
            contract_node = result_node
        elif (
            result_node.op == "cast"
            and len(result_node.inputs) == 1
            and users.get(result_node.inputs[0], 0) == 1
            and region.nodes[result_node.inputs[0]].op == "contract"
        ):
            contract_node = region.nodes[result_node.inputs[0]]
        else:
            continue
        partition = _attribute(contract_node, "contraction_axes")
        if not isinstance(partition, ContractionAxes):
            continue
        if not partition.lhs_free and not partition.rhs_free:
            continue
        plan = plan_contraction(
            contract_node,
            [region.nodes[i] for i in contract_node.inputs],
            local_sizes,
            squeeze_unit_batch=True,
            squeeze_unit_axes=True,
            allow_lhs_transpose=True,
        )
        eligible[name] = (
            contract_node.id,
            contract_node.dtype,
            result_node.dtype,
            plan.canonical_shape,
            plan.output_permutation,
        )
    return eligible


def _is_power_of_two(n: int) -> bool:
    return n >= 1 and (n & (n - 1)) == 0


def _can_blelloch_lift(child: TensorRegion) -> bool:
    return not any(
        n.op in {"axis_index", "domain_valid"}
        or n.op.startswith("associative_")
        for n in child.nodes
    )


def _insert_axis_ordered(
    axes: tuple[str, ...], axis: str, axis_order: tuple[str, ...]
) -> tuple[str, ...]:
    if axis in axes:
        return axes
    present = set(axes) | {axis}
    ordered = tuple(a for a in axis_order if a in present)
    if len(ordered) == len(present):
        return ordered
    return (axis, *axes)


def _lift_region_with_axis(
    child: TensorRegion, axis: str, axis_order: tuple[str, ...]
) -> TensorRegion:
    """Lift a monoid combine region across an extra parallel batch axis."""
    from dataclasses import replace

    lifted_axes = _insert_axis_ordered(child.axes, axis, axis_order)
    has_axis: dict[int, bool] = {}
    new_nodes: list[TensorNode] = []
    for node in child.nodes:
        if node.op == "argument":
            needs = True
        elif node.op in {"constant", "zero", "full"}:
            needs = False
        else:
            needs = any(has_axis[inp] for inp in node.inputs)
        has_axis[node.id] = needs
        if not needs:
            new_nodes.append(node)
            continue
        new_axes = _insert_axis_ordered(node.axes, axis, axis_order)
        new_attrs = node.attributes
        if node.op in {"contract", "contract_accumulate"}:
            part = _attribute(node, "contraction_axes")
            if isinstance(part, ContractionAxes):
                new_batch = _insert_axis_ordered(part.batch, axis, axis_order)
                new_part = replace(part, batch=new_batch)
                new_attrs = tuple(
                    (k, new_part if k == "contraction_axes" else v)
                    for k, v in node.attributes
                )
        new_nodes.append(replace(node, axes=new_axes, attributes=new_attrs))
    return TensorRegion(
        axes=lifted_axes,
        nodes=tuple(new_nodes),
        arguments=child.arguments,
        results=child.results,
        axis_aliases=child.axis_aliases,
    )


def _emit_region(
    name: str,
    region: TensorRegion,
    sizes: dict[str, int],
    tiles: dict[str, int],
    *,
    accumulator_params: dict[str, str] | None = None,
    fp32_results: set[str] | None = None,
    inner_plan: InnerAxisPlan | None = None,
    outer_coord_axes: tuple[str, ...] = (),
    extra_return_ids: tuple[int, ...] = (),
) -> str:
    sizes = resolve_axis_aliases(region.axis_aliases, sizes)
    tiles = resolve_axis_aliases(region.axis_aliases, tiles)
    nested_names: dict[Any, str] = {}
    nested_helpers: list[str] = []

    def collect_nested(current: TensorRegion, local_tiles: dict[str, int]) -> None:
        for item in current.nodes:
            combine = _attribute(item, "combine_region")
            if not isinstance(combine, TensorProgram):
                continue
            child = program_to_region(combine)
            child_tiles = {a: local_tiles[a] for a in child.axes if a in local_tiles}
            if id(combine) not in nested_names:
                collect_nested(child, child_tiles)
                helper_name = f"_{name}_combine_{len(nested_names)}"
                nested_names[id(combine)] = helper_name
                nested_helpers.append(
                    _emit_region_body(helper_name, child, sizes, child_tiles, nested_names)
                )
            over = tuple(_attribute(item, "over", ()))
            if item.op == "associative_fold" and len(over) == 1 and _can_blelloch_lift(child):
                fold_axis = over[0]
                ext = local_tiles.get(fold_axis, sizes[fold_axis])
                if _is_power_of_two(ext) and ext >= 2:
                    lifted = _lift_region_with_axis(child, fold_axis, current.axes)
                    half = ext // 2
                    while half >= 1:
                        bkey = (id(combine), fold_axis, half)
                        if bkey not in nested_names:
                            bname = f"_{name}_bcomb_{len(nested_names)}_{half}"
                            nested_names[bkey] = bname
                            b_sizes = {**sizes, fold_axis: half}
                            b_tiles = {**child_tiles, fold_axis: half}
                            nested_helpers.append(
                                _emit_region_body(
                                    bname, lifted, b_sizes, b_tiles, nested_names
                                )
                            )
                        half //= 2

    collect_nested(region, tiles)
    body = _emit_region_body(
        name,
        region,
        sizes,
        tiles,
        nested_names,
        accumulator_params=accumulator_params,
        fp32_results=fp32_results,
        inner_plan=inner_plan,
        outer_coord_axes=outer_coord_axes,
        extra_return_ids=extra_return_ids,
    )
    if nested_helpers:
        return "\n\n".join((*nested_helpers, body))
    return body


def _emit_node_expr(
    node: TensorNode,
    region: TensorRegion,
    values: dict[int, str],
    sizes: dict[str, int],
    tiles: dict[str, int],
    lines: list[str],
    *,
    accumulator_expr: str | None = None,
    acc_in_mma_layout: bool = False,
    cast_cache: dict[tuple[str, str], str] | None = None,
    indent: str = "    ",
) -> str:
    inputs = [values[value] for value in node.inputs]
    input_nodes = [region.nodes[value] for value in node.inputs]
    match node.op:
        case "constant":
            if node.dtype == "uint32":
                return f"ct.full((), {_literal(_attribute(node, 'value'))}, ct.uint32)"
            return _literal(_attribute(node, "value"))
        case "zero" | "full":
            fill = 0 if node.op == "zero" else _attribute(node, "value")
            return (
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
            right = _aligned(inputs[1], input_nodes[1].axes, node.axes, sizes, tiles)
            return f"({left}) {symbol} ({right})"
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
            | "floor"
            | "tanh"
            | "stop_gradient"
            | "logical_not"
            | "sigmoid"
        ):
            operand = _aligned(inputs[0], input_nodes[0].axes, node.axes, sizes, tiles)
            if node.op == "stop_gradient":
                return operand
            if node.op == "neg":
                if node.dtype == "uint32":
                    return f"(ct.full({_tuple(_shape(node.axes, sizes, tiles))}, 0, ct.uint32) - ({operand}))"
                return f"-({operand})"
            if node.op == "logical_not":
                return f"~({operand})"
            if node.op == "sigmoid":
                work = (
                    f"({operand}).astype(ct.float32)"
                    if node.dtype in {"float16", "bfloat16"}
                    else operand
                )
                exp_name = f"sigmoid_exp_{node.id}"
                lines.append(f"{indent}{exp_name} = ct.exp(-ct.abs({work}))")
                expr = f"ct.where(({work}) >= 0, 1 / (1 + {exp_name}), {exp_name} / (1 + {exp_name}))"
                return f"({expr}).astype({_CT_DTYPE[node.dtype]})"
            return f"ct.{node.op}({operand})"
        case "log1p" | "expm1":
            raise NotImplementedError(f"CuTile has no stable lowering for {node.op}")
        case (
            "minimum"
            | "maximum"
            | "atan2"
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
                return f"ct.{node.op}({left}, {right}, propagate_nan=True)"
            if node.op == "atan2":
                return f"ct.atan2({left}, {right})"
            if node.op in {"logical_and", "logical_or"}:
                return f"({left}) {'&' if node.op == 'logical_and' else '|'} ({right})"
            quotient = f"integer_q_{node.id}"
            lines.append(f"{indent}{quotient} = ({left}) // ({right})")
            return (
                quotient
                if node.op == "floor_divide"
                else f"(({left}) - {quotient} * ({right}))"
            )
        case "clamp":
            expr = _aligned(inputs[0], input_nodes[0].axes, node.axes, sizes, tiles)
            for bound, op in (("min", "maximum"), ("max", "minimum")):
                value = _attribute(node, bound)
                if value is not None:
                    expr = f"ct.{op}({expr}, {_literal(value)}, propagate_nan=True)"
            return expr
        case "powi":
            from cutilereduce.ir.ops import multiplication_chain

            exponent = _attribute(node, "exponent")
            powers = [
                _aligned(inputs[0], input_nodes[0].axes, node.axes, sizes, tiles)
            ]
            for left, right in (
                multiplication_chain(abs(exponent)) if exponent else ()
            ):
                p_name = f"power_{node.id}_{len(powers)}"
                lines.append(f"{indent}{p_name} = ({powers[left]}) * ({powers[right]})")
                powers.append(p_name)
            expr = (
                powers[-1]
                if exponent
                else f"ct.full({_tuple(_shape(node.axes, sizes, tiles))}, 1, {_CT_DTYPE[node.dtype]})"
            )
            return f"1 / ({expr})" if exponent < 0 else expr
        case "cast":
            return f"({inputs[0]}).astype({_CT_DTYPE[node.dtype]})"
        case "rename_axis":
            return inputs[0]
        case "where" | "mask_identity":
            aligned = [
                _aligned(value, source.axes, node.axes, sizes, tiles)
                for value, source in zip(inputs, input_nodes, strict=True)
            ]
            return f"ct.where({', '.join(aligned)})"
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
            left = _aligned(inputs[0], input_nodes[0].axes, node.axes, sizes, tiles)
            right = _aligned(inputs[1], input_nodes[1].axes, node.axes, sizes, tiles)
            return f"({left}) {symbol} ({right})"
        case op if op.startswith("reduce_"):
            over = tuple(_attribute(node, "over"))
            axes = tuple(input_nodes[0].axes.index(axis) for axis in over)
            function = "sum" if op == "reduce_sum" else "max"
            return f"ct.{function}({inputs[0]}, axis={axes[0] if len(axes) == 1 else _tuple(axes)})"
        case op if op.startswith("scan_"):
            over = _attribute(node, "over")
            axis_name = over[0] if isinstance(over, tuple) else over
            axis = input_nodes[0].axes.index(axis_name)
            expr = (
                f"ct.cumsum({inputs[0]}, axis={axis}, "
                f"reverse={bool(_attribute(node, 'reverse', False))})"
            )
            if _attribute(node, "exclusive", False):
                expr = f"({expr}) - ({inputs[0]})"
            return expr
        case "contract" | "contract_accumulate":
            return _contract(
                node,
                input_nodes,
                inputs,
                sizes,
                tiles,
                accumulator_expr=accumulator_expr,
                acc_in_mma_layout=acc_in_mma_layout,
                cast_cache=cast_cache,
                lines=lines,
                indent=indent,
            )
        case _:
            raise NotImplementedError(
                f"cuTile emission does not support tensor op {node.op!r}"
            )


def _emit_k_reduction_site(
    node: TensorNode,
    site: InnerReductionSite,
    region: TensorRegion,
    argument_names: dict[int, str],
    values: dict[int, str],
    sizes: dict[str, int],
    tiles: dict[str, int],
    outer_coord_axes: tuple[str, ...],
    lines: list[str],
    *,
    external_acc: str | None = None,
) -> str:
    """Emit a serial K-loop for a contraction or reduction over tiled inner axes."""
    variable = f"v{node.id}"
    out_shape = _shape(node.axes, sizes, tiles)
    ct_dtype = _CT_DTYPE[node.dtype]

    # Check if a K-tiled contraction has an output permutation so we can
    # accumulate in-place in MMA canonical layout and permute once after the loop.
    mma_perm: tuple[int, ...] | None = None
    mma_var = variable
    if node.op == "contract" and external_acc is None:
        partition = _attribute(node, "contraction_axes")
        if isinstance(partition, ContractionAxes) and (
            partition.lhs_free or partition.rhs_free
        ):
            local_sizes = {axis: tiles.get(axis, sizes[axis]) for axis in sizes}
            local_sizes.update(tiles)
            cplan = plan_contraction(
                node,
                [region.nodes[i] for i in node.inputs],
                local_sizes,
                squeeze_unit_batch=True,
                squeeze_unit_axes=True,
                allow_lhs_transpose=True,
            )
            if cplan.output_permutation is not None:
                mma_perm = cplan.output_permutation
                mma_var = f"{variable}_mma"
                lines.append(
                    f"    {mma_var} = ct.zeros({_tuple(cplan.canonical_shape)}, {ct_dtype})"
                )

    if mma_perm is None:
        if node.op == "contract_accumulate":
            acc_src = _aligned(
                values[node.inputs[2]],
                region.nodes[node.inputs[2]].axes,
                node.axes,
                sizes,
                tiles,
            )
            lines.append(f"    {variable} = {acc_src}")
        elif external_acc is not None:
            lines.append(f"    {variable} = {external_acc}")
        elif node.op == "reduce_max":
            lines.append(
                f"    {variable} = ct.full({_tuple(out_shape)}, float('-inf'), {ct_dtype})"
            )
        else:
            lines.append(
                f"    {variable} = ct.zeros({_tuple(out_shape)}, {ct_dtype})"
                if out_shape
                else f"    {variable} = ct.full((), 0.0, {ct_dtype})"
            )

    indent = "    "
    k_loop_vars: dict[str, str] = {}
    for k_ax in site.k_axes:
        k_count = (sizes[k_ax] + tiles[k_ax] - 1) // tiles[k_ax]
        if k_count == 1:
            k_loop_vars[k_ax] = "0"
        else:
            k_var = f"inner_{k_ax}_{node.id}"
            k_loop_vars[k_ax] = k_var
            lines.append(f"{indent}for {k_var} in range({k_count}):")
            indent += "    "

    k_values: dict[int, str] = dict(values)
    k_cast_cache: dict[tuple[str, str], str] = {}
    for arg_id in site.tiled_arg_ids:
        arg_node = region.nodes[arg_id]
        arg_handle = argument_names[arg_id]
        indices = tuple(
            k_loop_vars[a]
            if a in k_loop_vars
            else (f"coord_{a}" if a in outer_coord_axes else "0")
            for a in arg_node.axes
        )
        shape = _shape(arg_node.axes, sizes, tiles)
        tile_var = f"ktile_{arg_handle}_{node.id}"
        lines.append(
            f"{indent}{tile_var} = ct.load({arg_handle}, {_tuple(indices)}, "
            f"{_tuple(shape)}, padding_mode=ct.PaddingMode.ZERO)"
        )
        k_values[arg_id] = tile_var

    for body_nid in site.body_nodes:
        body_node = region.nodes[body_nid]
        b_var = f"kv{node.id}_{body_nid}"
        expr = _emit_node_expr(
            body_node,
            region,
            k_values,
            sizes,
            tiles,
            lines,
            cast_cache=k_cast_cache,
            indent=indent,
        )
        lines.append(f"{indent}{b_var} = {expr}")
        k_values[body_nid] = b_var

    needs_mask = site.requires_tail_mask and any(
        sizes[k_ax] % tiles[k_ax] != 0 for k_ax in site.k_axes
    )
    if needs_mask:
        mask_fill = "float('-inf')" if node.op == "reduce_max" else "0.0"
        k_set = set(site.k_axes)
        for inp_id in node.inputs[: (2 if node.op.startswith("contract") else 1)]:
            inp_node = region.nodes[inp_id]
            inp_k_axes = [a for a in inp_node.axes if a in k_set and sizes[a] % tiles[a] != 0]
            if not inp_k_axes:
                continue
            terms = []
            for k_ax in inp_k_axes:
                dim = inp_node.axes.index(k_ax)
                m_shape = tuple(
                    tiles[k_ax] if d == dim else 1 for d in range(len(inp_node.axes))
                )
                t_name = f"kvalid_{node.id}_{inp_id}_{k_ax}"
                lines.append(
                    f"{indent}{t_name} = ct.reshape(({k_loop_vars[k_ax]} * {tiles[k_ax]} + "
                    f"ct.arange({tiles[k_ax]}, dtype=ct.int32)) < {sizes[k_ax]}, {_tuple(m_shape)})"
                )
                terms.append(t_name)
            m_var = f"kmasked_{node.id}_{inp_id}"
            cond = " & ".join(terms)
            inp_shape = _shape(inp_node.axes, sizes, tiles)
            lines.append(
                f"{indent}{m_var} = ct.where(ct.broadcast_to({cond}, {_tuple(inp_shape)}), "
                f"{k_values[inp_id]}, ct.full({_tuple(inp_shape)}, {mask_fill}, {_CT_DTYPE[inp_node.dtype]}))"
            )
            k_values[inp_id] = m_var

    if node.op in {"contract", "contract_accumulate"}:
        # Use contract (not contract_accumulate) inside the K-loop because the
        # initial accumulator was already loaded into `variable` before the loop.
        loop_node = (
            TensorNode(
                node.id,
                "contract",
                node.inputs[:2],
                node.axes,
                node.dtype,
                node.attributes,
            )
            if node.op == "contract_accumulate"
            else node
        )
        step_expr = _contract(
            loop_node,
            [region.nodes[i] for i in loop_node.inputs],
            [k_values[i] for i in loop_node.inputs],
            sizes,
            tiles,
            accumulator_expr=mma_var,
            acc_in_mma_layout=mma_perm is not None,
            cast_cache=k_cast_cache,
            lines=lines,
            indent=indent,
        )
        lines.append(f"{indent}{mma_var} = {step_expr}")
        if mma_perm is not None:
            lines.append(f"    {variable} = ct.permute({mma_var}, {_tuple(mma_perm)})")
    elif node.op == "reduce_sum":
        step_expr = _emit_node_expr(
            node, region, k_values, sizes, tiles, lines, indent=indent
        )
        lines.append(f"{indent}{variable} = ({variable}) + ({step_expr})")
    elif node.op == "reduce_max":
        step_expr = _emit_node_expr(
            node, region, k_values, sizes, tiles, lines, indent=indent
        )
        lines.append(
            f"{indent}{variable} = ct.maximum({variable}, {step_expr}, propagate_nan=True)"
        )
    else:
        raise NotImplementedError(f"unsupported K-loop op {node.op!r}")
    return variable


def _emit_region_body(
    name: str,
    region: TensorRegion,
    sizes: dict[str, int],
    tiles: dict[str, int],
    nested_names: dict[Any, str],
    *,
    accumulator_params: dict[str, str] | None = None,
    fp32_results: set[str] | None = None,
    inner_plan: InnerAxisPlan | None = None,
    outer_coord_axes: tuple[str, ...] = (),
    extra_return_ids: tuple[int, ...] = (),
) -> str:
    sizes = resolve_axis_aliases(region.axis_aliases, sizes)
    tiles = resolve_axis_aliases(region.axis_aliases, tiles)
    argument_names = {
        node_id: argument.replace(".", "_") for argument, node_id in region.arguments
    }
    index_nodes = tuple(node for node in region.nodes if node.op == "axis_index")
    index_specs = _unique_axis_index_specs(index_nodes)
    index_param_by_key = {
        (axis, dtype): pname for axis, dtype, pname in index_specs
    }
    domain_nodes = tuple(node for node in region.nodes if node.op == "domain_valid")
    active_results = (
        inner_plan.phase1_results if inner_plan is not None else region.results
    )
    acc_by_node_id: dict[int, str] = {}
    bypass_cast_results: dict[int, int] = {}
    widen_fp32_results: set[int] = set()
    acc_param_list: list[str] = []
    if accumulator_params:
        for res_name, node_id in active_results:
            if res_name in accumulator_params:
                param_name = accumulator_params[res_name]
                res_node = region.nodes[node_id]
                if (
                    res_node.op == "cast"
                    and len(res_node.inputs) == 1
                    and region.nodes[res_node.inputs[0]].op == "contract"
                ):
                    contract_id = res_node.inputs[0]
                    acc_by_node_id[contract_id] = param_name
                    bypass_cast_results[node_id] = contract_id
                else:
                    acc_by_node_id[node_id] = param_name
                acc_param_list.append(param_name)
    if fp32_results:
        for res_name, node_id in active_results:
            if res_name not in fp32_results or node_id in bypass_cast_results:
                continue
            res_node = region.nodes[node_id]
            if (
                res_node.op == "cast"
                and len(res_node.inputs) == 1
                and region.nodes[res_node.inputs[0]].dtype == "float32"
            ):
                bypass_cast_results[node_id] = res_node.inputs[0]
            elif res_node.dtype in {"bfloat16", "float16"}:
                widen_fp32_results.add(node_id)
    parameters = ", ".join(
        (
            *argument_names.values(),
            *(pname for _, _, pname in index_specs),
            *(("domain_valid",) if domain_nodes else ()),
            *acc_param_list,
            *(f"coord_{a}" for a in outer_coord_axes),
        )
    )
    lines = ["@ct.function", f"def {name}({parameters}):"]
    values: dict[int, str] = dict(argument_names)
    cast_cache: dict[tuple[str, str], str] = {}
    values.update(
        (node.id, index_param_by_key[(str(node.attribute("axis")), node.dtype)])
        for node in index_nodes
    )
    values.update((node.id, "domain_valid") for node in domain_nodes)
    reduction_sites = (
        inner_plan.reduction_site_map() if inner_plan is not None else {}
    )
    nodes_to_emit = (
        tuple(region.nodes[nid] for nid in inner_plan.phase1_nodes)
        if inner_plan is not None
        else region.nodes
    )
    for node in nodes_to_emit:
        if node.id in values:
            continue
        if node.id in bypass_cast_results:
            values[node.id] = values[bypass_cast_results[node.id]]
            continue
        if node.id in reduction_sites:
            values[node.id] = _emit_k_reduction_site(
                node,
                reduction_sites[node.id],
                region,
                argument_names,
                values,
                sizes,
                tiles,
                outer_coord_axes,
                lines,
                external_acc=acc_by_node_id.get(node.id),
            )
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
                reverse = bool(_attribute(node, "reverse", False))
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
                combine_region = program_to_region(combine)
                paths = tuple(
                    tuple(res_name.split(".")) for res_name, _ in combine_region.results
                )
                leaf_count = len(paths)
                factor_ids = node.inputs[:leaf_count]
                initial_ids = node.inputs[leaf_count:]
                # Masked-where scan (zero ct.insert, zero ct.cat; works across
                # all tileiras versions, any scan extent, and forward or reverse).
                state_names: dict[tuple[str, ...], str] = {}
                idx_vars: dict[tuple[str, ...], str] = {}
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
                        p_dim = p_node.axes.index(scan_axis)
                        idx_shape = tuple(
                            scan_extent if d == p_dim else 1
                            for d in range(len(p_node.axes))
                        )
                        ivar = f"scan_idx_{node.id}_{idx}"
                        lines.append(
                            f"    {ivar} = ct.reshape(ct.arange({scan_extent}, dtype=ct.int32), {_tuple(idx_shape)})"
                        )
                        idx_vars[path] = ivar
                scan_var = f"scan_{node.id}"
                pos_expr = f"({scan_extent - 1} - {scan_var})" if reverse else scan_var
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
                        p_shape = _shape(p_node.axes, sizes, tiles)
                        lines.append(
                            f"        {values[p_node.id]} = ct.where({idx_vars[path]} == {pos_expr}, "
                            f"ct.broadcast_to(ct.reshape({state_names[path]}, {_tuple(p_slice)}), {_tuple(p_shape)}), "
                            f"{values[p_node.id]})"
                        )
                    f_dim = f_node.axes.index(scan_axis)
                    f_slice = tuple(
                        1 if d == f_dim else tiles.get(a, sizes[a])
                        for d, a in enumerate(f_node.axes)
                    )
                    f_grid = _tuple(
                        tuple(
                            pos_expr if d == f_dim else 0
                            for d in range(len(f_node.axes))
                        )
                    )
                    f_var = f"factor_{node.id}_{idx}"
                    factor_names[path] = f_var
                    lines.append(
                        f"        {f_var} = ct.reshape(ct.extract({values[factor_id]}, {f_grid}, {_tuple(f_slice)}), "
                        f"{_tuple(_shape(s_axes, sizes, tiles))})"
                    )
                combine_args = []
                for arg_name, _ in combine_region.arguments:
                    side, *parts = arg_name.split(".")
                    p_key = tuple(parts)
                    if not reverse:
                        combine_args.append(
                            state_names[p_key] if side == "left" else factor_names[p_key]
                        )
                    else:
                        combine_args.append(
                            factor_names[p_key] if side == "left" else state_names[p_key]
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
                combine_region = program_to_region(combine)
                paths = tuple(
                    tuple(res_name.split(".")) for res_name, _ in combine_region.results
                )
                leaf_count = len(paths)
                factor_ids = node.inputs[:leaf_count]
                initial_ids = node.inputs[leaf_count:]
                fold_axis_1d = over_axes[0] if len(over_axes) == 1 else None
                fold_ext_1d = (
                    tiles.get(fold_axis_1d, sizes[fold_axis_1d])
                    if fold_axis_1d is not None
                    else 0
                )
                use_tree_fold = (
                    fold_axis_1d is not None
                    and _is_power_of_two(fold_ext_1d)
                    and fold_ext_1d >= 2
                    and (id(combine), fold_axis_1d, fold_ext_1d // 2) in nested_names
                    and all(fold_axis_1d in region.nodes[fid].axes for fid in factor_ids)
                )
                if use_tree_fold:
                    assert fold_axis_1d is not None
                    cur_vars = {
                        path: values[fid]
                        for path, fid in zip(paths, factor_ids, strict=True)
                    }
                    f_axes_by_path = {
                        path: region.nodes[fid].axes
                        for path, fid in zip(paths, factor_ids, strict=True)
                    }
                    s_axes_by_path = {
                        path: tuple(a for a in f_axes_by_path[path] if a != fold_axis_1d)
                        for path in paths
                    }
                    width = fold_ext_1d
                    lvl = 0
                    while width > 1:
                        half = width // 2
                        even_vars = {}
                        odd_vars = {}
                        for idx, path in enumerate(paths):
                            f_axes = f_axes_by_path[path]
                            f_dim = f_axes.index(fold_axis_1d)
                            base_shape = tuple(
                                width if d == f_dim else tiles.get(a, sizes[a])
                                for d, a in enumerate(f_axes)
                            )
                            pair_shape = (*base_shape[:f_dim], half, 2, *base_shape[f_dim + 1 :])
                            slice_shape = (*base_shape[:f_dim], half, 1, *base_shape[f_dim + 1 :])
                            half_shape = (*base_shape[:f_dim], half, *base_shape[f_dim + 1 :])
                            even_idx = tuple(0 for _ in pair_shape)
                            odd_idx = tuple(
                                1 if d == f_dim + 1 else 0 for d in range(len(pair_shape))
                            )
                            pvar = f"fup_p_{node.id}_{lvl}_{idx}"
                            evar = f"fup_e_{node.id}_{lvl}_{idx}"
                            ovar = f"fup_o_{node.id}_{lvl}_{idx}"
                            lines.append(
                                f"    {pvar} = ct.reshape({cur_vars[path]}, {_tuple(pair_shape)})"
                            )
                            lines.append(
                                f"    {evar} = ct.reshape(ct.extract({pvar}, {_tuple(even_idx)}, {_tuple(slice_shape)}), {_tuple(half_shape)})"
                            )
                            lines.append(
                                f"    {ovar} = ct.reshape(ct.extract({pvar}, {_tuple(odd_idx)}, {_tuple(slice_shape)}), {_tuple(half_shape)})"
                            )
                            even_vars[path] = evar
                            odd_vars[path] = ovar
                        bcomb = nested_names[(id(combine), fold_axis_1d, half)]
                        cargs = [
                            even_vars[tuple(an.split(".")[1:])]
                            if an.startswith("left.")
                            else odd_vars[tuple(an.split(".")[1:])]
                            for an, _ in combine_region.arguments
                        ]
                        cvar = f"fup_c_{node.id}_{lvl}"
                        lines.append(f"    {cvar} = {bcomb}({', '.join(cargs)})")
                        cur_vars = {
                            path: f"{cvar}[{idx}]" for idx, path in enumerate(paths)
                        }
                        width = half
                        lvl += 1
                    for path, fold_node in fold_nodes.items():
                        fvar = f"v{fold_node.id}"
                        lines.append(
                            f"    {fvar} = ct.reshape({cur_vars[path]}, {_tuple(_shape(s_axes_by_path[path], sizes, tiles))})"
                        )
                        values[fold_node.id] = fvar
                else:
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
        expression = _emit_node_expr(
            node,
            region,
            values,
            sizes,
            tiles,
            lines,
            accumulator_expr=acc_by_node_id.get(node.id),
            cast_cache=cast_cache,
            indent="    ",
        )
        lines.append(f"    {variable} = {expression}")
        values[node.id] = variable
    results = tuple(
        f"({values[node_id]}).astype(ct.float32)"
        if node_id in widen_fp32_results
        else values[node_id]
        for _, node_id in active_results
    ) + tuple(values[fid] for fid in extra_return_ids)
    lines.append(f"    return {_tuple(results)}")
    return "\n".join(lines)


def _phase2_group_inputs(
    region: TensorRegion,
    group: InnerOutputGroup,
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[TensorNode, ...], bool]:
    """Return ``(frontier_ids, untiled_arg_ids, index_nodes, uses_domain_valid)`` needed by ``group``."""
    arg_ids = {node_id for _, node_id in region.arguments}
    tiled_arg_set = set(group.tiled_arg_ids)
    body_set = set(group.body_nodes)
    frontier_ids: list[int] = []
    untiled_arg_ids: list[int] = []
    index_nodes: list[TensorNode] = []
    uses_domain_valid = False
    for nid in group.body_nodes:
        node = region.nodes[nid]
        for inp in node.inputs:
            if inp in body_set or inp in tiled_arg_set:
                continue
            inp_node = region.nodes[inp]
            if inp in arg_ids:
                if inp not in untiled_arg_ids:
                    untiled_arg_ids.append(inp)
            elif inp_node.op == "axis_index":
                if inp_node not in index_nodes:
                    index_nodes.append(inp_node)
            elif inp_node.op == "domain_valid":
                uses_domain_valid = True
            elif inp not in frontier_ids:
                frontier_ids.append(inp)
    # Also handle trivial passthrough results (result node is directly an argument or frontier node).
    for _, nid in group.results:
        if nid in body_set or nid in tiled_arg_set:
            continue
        if nid in arg_ids:
            if nid not in untiled_arg_ids:
                untiled_arg_ids.append(nid)
        elif nid not in frontier_ids:
            frontier_ids.append(nid)
    return (
        tuple(frontier_ids),
        tuple(untiled_arg_ids),
        tuple(index_nodes),
        uses_domain_valid,
    )


def _emit_phase2_group(
    name: str,
    region: TensorRegion,
    group: InnerOutputGroup,
    sizes: dict[str, int],
    tiles: dict[str, int],
    *,
    accumulator_params: dict[str, str] | None = None,
    mma_layout_acc_results: set[str] | None = None,
    fp32_results: set[str] | None = None,
    frontier_ids_override: tuple[int, ...] | None = None,
    untiled_arg_ids_override: tuple[int, ...] | None = None,
    index_nodes_override: tuple[TensorNode, ...] | None = None,
    uses_domain_valid_override: bool | None = None,
    frontier_storage_dtypes: dict[int, str] | None = None,
) -> tuple[str, tuple[int, ...], tuple[int, ...], tuple[TensorNode, ...], bool]:
    """Emit a ``@ct.function`` for one Phase-2 InnerOutputGroup."""
    if frontier_storage_dtypes:
        nodes = tuple(
            TensorNode(
                n.id,
                n.op,
                n.inputs,
                n.axes,
                frontier_storage_dtypes[n.id],
                n.attributes,
            )
            if n.id in frontier_storage_dtypes
            else n
            for n in region.nodes
        )
        region = TensorRegion(
            region.axes,
            nodes,
            region.arguments,
            region.results,
            axis_aliases=region.axis_aliases,
        )
    sizes = resolve_axis_aliases(region.axis_aliases, sizes)
    tiles = resolve_axis_aliases(region.axis_aliases, tiles)
    argument_names = {
        node_id: argument.replace(".", "_") for argument, node_id in region.arguments
    }
    if frontier_ids_override is not None:
        frontier_ids = frontier_ids_override
        untiled_arg_ids = untiled_arg_ids_override or ()
        index_nodes = index_nodes_override or ()
        uses_domain_valid = bool(uses_domain_valid_override)
    else:
        frontier_ids, untiled_arg_ids, index_nodes, uses_domain_valid = _phase2_group_inputs(
            region, group
        )
    acc_by_node_id: dict[int, str] = {}
    mma_layout_node_ids: set[int] = set()
    bypass_cast_results: dict[int, int] = {}
    widen_fp32_results: set[int] = set()
    acc_param_list: list[str] = []
    if accumulator_params:
        for res_name, node_id in group.results:
            if res_name in accumulator_params:
                param_name = accumulator_params[res_name]
                res_node = region.nodes[node_id]
                if (
                    res_node.op == "cast"
                    and len(res_node.inputs) == 1
                    and region.nodes[res_node.inputs[0]].op == "contract"
                ):
                    contract_id = res_node.inputs[0]
                    acc_by_node_id[contract_id] = param_name
                    bypass_cast_results[node_id] = contract_id
                    if mma_layout_acc_results and res_name in mma_layout_acc_results:
                        mma_layout_node_ids.add(contract_id)
                else:
                    acc_by_node_id[node_id] = param_name
                    if mma_layout_acc_results and res_name in mma_layout_acc_results:
                        mma_layout_node_ids.add(node_id)
                acc_param_list.append(param_name)
    if fp32_results:
        for res_name, node_id in group.results:
            if res_name not in fp32_results or node_id in bypass_cast_results:
                continue
            res_node = region.nodes[node_id]
            if (
                res_node.op == "cast"
                and len(res_node.inputs) == 1
                and region.nodes[res_node.inputs[0]].dtype == "float32"
            ):
                bypass_cast_results[node_id] = res_node.inputs[0]
            elif res_node.dtype in {"bfloat16", "float16"}:
                widen_fp32_results.add(node_id)

    values: dict[int, str] = {}
    param_names: list[str] = []
    for fid in frontier_ids:
        pname = f"frontier_{fid}"
        values[fid] = pname
        param_names.append(pname)
    for aid in untiled_arg_ids:
        pname = argument_names[aid]
        values[aid] = pname
        param_names.append(pname)
    for aid in group.tiled_arg_ids:
        pname = argument_names[aid]
        values[aid] = pname
        param_names.append(pname)
    index_specs = _unique_axis_index_specs(index_nodes)
    index_param_by_key = {
        (axis, dtype): pname for axis, dtype, pname in index_specs
    }
    for _, _, pname in index_specs:
        param_names.append(pname)
    for inode in index_nodes:
        values[inode.id] = index_param_by_key[
            (str(inode.attribute("axis")), inode.dtype)
        ]
    if uses_domain_valid:
        for node in region.nodes:
            if node.op == "domain_valid":
                values[node.id] = "domain_valid"
        param_names.append("domain_valid")
    param_names.extend(acc_param_list)

    lines = ["@ct.function", f"def {name}({', '.join(param_names)}):"]
    cast_cache: dict[tuple[str, str], str] = {}
    for nid in group.body_nodes:
        if nid in values:
            continue
        if nid in bypass_cast_results:
            values[nid] = values[bypass_cast_results[nid]]
            continue
        node = region.nodes[nid]
        variable = f"v{nid}"
        expression = _emit_node_expr(
            node,
            region,
            values,
            sizes,
            tiles,
            lines,
            accumulator_expr=acc_by_node_id.get(nid),
            acc_in_mma_layout=nid in mma_layout_node_ids,
            cast_cache=cast_cache,
            indent="    ",
        )
        lines.append(f"    {variable} = {expression}")
        values[nid] = variable
    results = tuple(
        f"({values[node_id]}).astype(ct.float32)"
        if node_id in widen_fp32_results
        else values[node_id]
        for _, node_id in group.results
    )
    lines.append(f"    return {_tuple(results)}")
    seen_idx_keys: set[tuple[str, str]] = set()
    dedup_index_nodes = tuple(
        inode
        for inode in index_nodes
        if not (
            (key := (str(inode.attribute("axis")), inode.dtype)) in seen_idx_keys
            or seen_idx_keys.add(key)
        )
    )
    return (
        "\n".join(lines),
        frontier_ids,
        untiled_arg_ids,
        dedup_index_nodes,
        uses_domain_valid,
    )
