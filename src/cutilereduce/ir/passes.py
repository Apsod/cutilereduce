"""Canonical optimization pipeline for the experimental tensor IR."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

from cutilereduce.ir.core import (
    ContractionAxes,
    ContractionPrecision,
    TensorNode,
    TensorProgram,
    TensorRegion,
)


@dataclass(frozen=True)
class AxisAffineIndex:
    """A logical axis coordinate plus a constant offset."""

    axis: str | None
    offset: int | float = 0


@dataclass(frozen=True)
class TileMaskComparison:
    """An identity mask suitable for tile-interval satisfiability analysis."""

    operation: str
    left: AxisAffineIndex
    right: AxisAffineIndex


def _region_noop_when_false(region: TensorRegion, cond_id: int) -> bool:
    """Verify algebraically that when ``cond_id`` is False, the region is a tile no-op.

    Every result must evaluate either to an additive/max identity (``0.0`` or ``-inf``)
    or to a pass-through ``accumulator.*`` formal argument (for ``map_fold_combine``).
    """
    env: dict[int, object] = {cond_id: False}
    acc_tokens: set[str] = set()
    for name, arg_id in region.arguments:
        if name.startswith("accumulator."):
            tok = f"acc:{name}"
            env[arg_id] = tok
            acc_tokens.add(tok)

    for node in region.nodes:
        if node.id in env:
            continue
        op = node.op
        if op == "domain_valid":
            env[node.id] = True
            continue
        if op == "zero":
            env[node.id] = 0.0
            continue
        if op in {"constant", "full"}:
            env[node.id] = _attribute(node, "value")
            continue
        vals = [env.get(inp) for inp in node.inputs]
        val: object = None
        if op in {"where", "mask_identity"} and len(vals) == 3:
            if vals[0] is True:
                val = vals[1]
            elif vals[0] is False:
                val = vals[2]
            elif vals[1] is not None and vals[1] == vals[2]:
                val = vals[1]
        elif op in {"stop_gradient", "cast", "rename_axis"} and len(vals) == 1:
            val = vals[0]
        elif op in {"exp", "exp2"} and len(vals) == 1:
            if vals[0] == float("-inf"):
                val = 0.0
            elif vals[0] == 0.0:
                val = 1.0
        elif op == "reduce_max" and len(vals) == 1 and vals[0] == float("-inf"):
            val = float("-inf")
        elif op == "reduce_sum" and len(vals) == 1 and vals[0] == 0.0:
            val = 0.0
        elif op == "contract" and len(vals) == 2 and (vals[0] == 0.0 or vals[1] == 0.0):
            val = 0.0
        elif (
            op == "contract_accumulate"
            and len(vals) == 3
            and (vals[0] == 0.0 or vals[1] == 0.0)
        ):
            val = vals[2]
        elif op == "multiply" and len(vals) == 2:
            a, b = vals
            if (a == 0.0 and b != float("-inf") and b != float("inf")) or (
                b == 0.0 and a != float("-inf") and a != float("inf")
            ):
                val = 0.0
            elif a == 1.0:
                val = b
            elif b == 1.0:
                val = a
            elif (
                a == float("-inf")
                and isinstance(b, int | float)
                and not isinstance(b, bool)
                and b > 0
            ) or (
                b == float("-inf")
                and isinstance(a, int | float)
                and not isinstance(a, bool)
                and a > 0
            ):
                val = float("-inf")
        elif op == "add" and len(vals) == 2:
            a, b = vals
            if a == 0.0:
                val = b
            elif b == 0.0:
                val = a
            elif a == float("-inf") or b == float("-inf"):
                val = float("-inf")
        elif op == "subtract" and len(vals) == 2:
            a, b = vals
            if b == 0.0:
                val = a
            elif a in acc_tokens and a == b:
                val = 0.0
            elif a == float("-inf") and b != float("-inf"):
                val = float("-inf")
        elif op in {"compare_not_equal", "compare_ne"} and len(vals) == 2:
            if vals[0] == float("-inf") and vals[1] == float("-inf"):
                val = False
            elif vals[0] in acc_tokens and vals[1] == float("-inf"):
                val = True
        elif op in {"compare_greater", "compare_gt"} and len(vals) == 2:
            # In online combine: compare_greater(acc_max, -inf); whether acc_max > -inf
            # or acc_max == -inf, maximum(acc_max, -inf) == acc_max.
            if vals[0] in acc_tokens and vals[1] == float("-inf"):
                val = True
            elif vals[0] == float("-inf") and vals[1] in acc_tokens:
                val = False
        if val is not None:
            env[node.id] = val

    if not region.results:
        return False
    for _, res_id in region.results:
        rval = env.get(res_id)
        if rval == 0.0 or rval == float("-inf") or rval in acc_tokens:
            continue
        return False
    return True


def discover_tile_mask(region: TensorRegion) -> TileMaskComparison | None:
    """Recognize one shared identity mask over affine logical coordinates."""
    def affine(node: TensorNode) -> AxisAffineIndex | None:
        if node.op == "axis_index":
            return AxisAffineIndex(str(node.attribute("axis")))
        if node.op == "constant":
            value = node.attribute("value")
            return (
                AxisAffineIndex(None, value)
                if isinstance(value, (int, float))
                else None
            )
        if node.op not in {"add", "subtract"}:
            return None
        left = affine(region.nodes[node.inputs[0]])
        right = affine(region.nodes[node.inputs[1]])
        if left is None or right is None:
            return None
        if node.op == "add":
            if left.axis is not None and right.axis is None:
                return AxisAffineIndex(left.axis, left.offset + right.offset)
            if right.axis is not None and left.axis is None:
                return AxisAffineIndex(right.axis, right.offset + left.offset)
        elif left.axis is not None and right.axis is None:
            return AxisAffineIndex(left.axis, left.offset - right.offset)
        return None

    def parse_comparison(cond_id: int) -> TileMaskComparison | None:
        condition = region.nodes[cond_id]
        if not condition.op.startswith("compare_"):
            return None
        left = affine(region.nodes[condition.inputs[0]])
        right = affine(region.nodes[condition.inputs[1]])
        if left is None or right is None:
            return None
        return TileMaskComparison(condition.op.removeprefix("compare_"), left, right)

    conditions = {node.inputs[0] for node in region.nodes if node.op == "mask_identity"}
    if len(conditions) == 1:
        parsed = parse_comparison(next(iter(conditions)))
        if parsed is not None:
            return parsed

    # Fallback: recognize user-written affine index masks (e.g. causal where(r <= l, scores, -inf))
    # when setting the comparison to False algebraically makes the entire region a no-op.
    candidate_conds = {
        node.inputs[0]
        for node in region.nodes
        if node.op == "where"
        and len(node.inputs) == 3
        and region.nodes[node.inputs[0]].op.startswith("compare_")
    }
    valid_matches: list[TileMaskComparison] = []
    for cond_id in sorted(candidate_conds):
        parsed = parse_comparison(cond_id)
        if parsed is not None and _region_noop_when_false(region, cond_id):
            valid_matches.append(parsed)
    if len(valid_matches) == 1:
        return valid_matches[0]
    return None


@dataclass(frozen=True)
class IndexedGather:
    """A reduction over one axis that selects at most one coordinate."""

    axis: str
    index_id: int
    value_id: int
    identity: float


@dataclass(frozen=True)
class IndexedUpdate:
    """A pointwise op that modifies at most one coordinate along one axis."""

    axis: str
    index_id: int
    base_id: int
    delta_id: int
    op: str  # "add" or "replace"


def _is_constant_equal(node: TensorNode, expected: float) -> bool:
    if node.op == "zero":
        return expected == 0.0
    if node.op not in {"constant", "full"}:
        return False
    value = _attribute(node, "value")
    return isinstance(value, int | float) and not isinstance(value, bool) and float(value) == expected


def _match_axis_equality(
    region: TensorRegion,
    cond_id: int,
    required_axis: str | None = None,
) -> tuple[str, int] | None:
    """Match ``axis_index(a) == idx`` where ``idx`` does not depend on ``a``."""
    cond = region.nodes[cond_id]
    if cond.op not in {"compare_equal", "compare_eq"} or len(cond.inputs) != 2:
        return None
    left_id, right_id = cond.inputs
    left, right = region.nodes[left_id], region.nodes[right_id]
    for candidate, other_id, other in ((left, right_id, right), (right, left_id, left)):
        if candidate.op != "axis_index":
            continue
        axis = str(_attribute(candidate, "axis"))
        if required_axis is not None and axis != required_axis:
            continue
        if axis not in other.axes and other.dtype in {"int32", "int64"}:
            return axis, other_id
    return None


def discover_indexed_gather(
    region: TensorRegion,
    node_id: int,
) -> IndexedGather | None:
    """Recognize ``reduce_<op>(where(axis_index(a) == idx, expr, id), over=(a,))``."""
    node = region.nodes[node_id]
    identities = {"reduce_sum": 0.0, "reduce_max": float("-inf"), "reduce_min": float("inf")}
    if node.op not in identities:
        return None
    over = tuple(_attribute(node, "over", ()))
    if len(over) != 1:
        return None
    axis = over[0]
    identity = identities[node.op]
    src = region.nodes[node.inputs[0]]
    # Unwrap bounded domain mask_identity if present.
    if (
        src.op == "mask_identity"
        and len(src.inputs) == 3
        and region.nodes[src.inputs[0]].op == "domain_valid"
        and _is_constant_equal(region.nodes[src.inputs[2]], identity)
    ):
        src = region.nodes[src.inputs[1]]
    if src.op != "where" or len(src.inputs) != 3:
        return None
    cond_id, when_true, when_false = src.inputs
    if not _is_constant_equal(region.nodes[when_false], identity):
        return None
    matched = _match_axis_equality(region, cond_id, required_axis=axis)
    if matched is None:
        return None
    _, index_id = matched
    return IndexedGather(axis=axis, index_id=index_id, value_id=when_true, identity=identity)


def discover_indexed_update(
    region: TensorRegion,
    node_id: int,
) -> IndexedUpdate | None:
    """Recognize ``base + where(axis_index(a) == idx, delta, 0)`` or ``where(axis_index(a) == idx, new, base)``."""
    node = region.nodes[node_id]
    if node.op == "add" and len(node.inputs) == 2:
        for maybe_where, base_id in (
            (node.inputs[0], node.inputs[1]),
            (node.inputs[1], node.inputs[0]),
        ):
            w = region.nodes[maybe_where]
            if w.op != "where" or len(w.inputs) != 3:
                continue
            cond_id, when_true, when_false = w.inputs
            if not _is_constant_equal(region.nodes[when_false], 0.0):
                continue
            matched = _match_axis_equality(region, cond_id)
            if matched is None:
                continue
            axis, index_id = matched
            if axis in node.axes:
                return IndexedUpdate(
                    axis=axis,
                    index_id=index_id,
                    base_id=base_id,
                    delta_id=when_true,
                    op="add",
                )
    elif node.op == "where" and len(node.inputs) == 3:
        cond_id, when_true, when_false = node.inputs
        matched = _match_axis_equality(region, cond_id)
        if matched is not None:
            axis, index_id = matched
            if axis in node.axes:
                return IndexedUpdate(
                    axis=axis,
                    index_id=index_id,
                    base_id=when_false,
                    delta_id=when_true,
                    op="replace",
                )
    return None


def _attribute(node: TensorNode, name: str, default: Any = None) -> Any:
    return dict(node.attributes).get(name, default)


def _renumber(
    program: TensorProgram,
    kept: set[int],
) -> TensorProgram:
    remap = {old: new for new, old in enumerate(sorted(kept))}
    nodes = tuple(
        TensorNode(
            id=remap[node.id],
            op=node.op,
            inputs=tuple(remap[value] for value in node.inputs),
            axes=node.axes,
            dtype=node.dtype,
            attributes=node.attributes,
        )
        for node in program.nodes
        if node.id in kept
    )
    outputs = tuple((name, remap[node_id]) for name, node_id in program.outputs)
    return TensorProgram(
        program.axes, nodes, outputs, axis_aliases=program.axis_aliases
    )


def simplify_constants(program: TensorProgram) -> TensorProgram:
    """Eliminate elementary identities and redundant casts."""
    nodes: list[TensorNode] = []
    remap: dict[int, int] = {}
    output_ids = {node_id for _, node_id in program.outputs}
    users: dict[int, list[TensorNode]] = {node.id: [] for node in program.nodes}
    for node in program.nodes:
        for inp in node.inputs:
            users[inp].append(node)

    def _broadcast_safe_to_narrow(old_node: TensorNode, src_id: int) -> bool:
        if nodes[src_id].axes == old_node.axes:
            return True
        if old_node.id in output_ids:
            return False
        if not set(nodes[src_id].axes) <= set(old_node.axes):
            return False
        return all(
            u.op in {"where", "mask_identity", "add", "subtract", "multiply", "divide", "minimum", "maximum", "logical_and", "logical_or", "logical_not"}
            or u.op.startswith("compare_")
            for u in users[old_node.id]
        )

    def constant_value(node_id: int) -> int | float | None:
        node = nodes[node_id]
        if node.op not in {"constant", "full"}:
            return None
        value = _attribute(node, "value")
        return value if isinstance(value, int | float) else None

    for old in program.nodes:
        inputs = tuple(remap[value] for value in old.inputs)
        alias: int | None = None
        zero_result = False
        if old.op == "cast" and nodes[inputs[0]].dtype == old.dtype:
            alias = inputs[0]
        elif (
            old.op == "stop_gradient"
            and nodes[inputs[0]].op == "stop_gradient"
            and nodes[inputs[0]].axes == old.axes
        ):
            alias = inputs[0]
        elif (
            old.op == "powi"
            and _attribute(old, "exponent") == 1
            and nodes[inputs[0]].axes == old.axes
        ):
            alias = inputs[0]
        elif old.op == "powi" and _attribute(old, "exponent") == 0:
            remap[old.id] = len(nodes)
            nodes.append(
                TensorNode(
                    len(nodes), "full", (), old.axes, old.dtype, (("value", 1.0),)
                )
            )
            continue
        elif old.op == "neg" and nodes[inputs[0]].op == "neg":
            alias = nodes[inputs[0]].inputs[0]
        elif old.op in {"add", "subtract", "multiply", "divide"}:
            left, right = inputs
            left_value = constant_value(left)
            right_value = constant_value(right)
            if old.op == "add":
                if nodes[right].op == "zero" and nodes[left].axes == old.axes:
                    alias = left
                elif nodes[left].op == "zero" and nodes[right].axes == old.axes:
                    alias = right
                elif right_value == 0 and nodes[left].axes == old.axes:
                    alias = left
                elif left_value == 0 and nodes[right].axes == old.axes:
                    alias = right
            elif old.op == "subtract":
                if nodes[right].op == "zero" and nodes[left].axes == old.axes:
                    alias = left
                elif right_value == 0 and nodes[left].axes == old.axes:
                    alias = left
                elif (
                    nodes[left].op == "zero"
                    and nodes[right].axes == old.axes
                    and old.dtype != "uint32"
                ):
                    new_id = len(nodes)
                    remap[old.id] = new_id
                    nodes.append(
                        TensorNode(
                            new_id,
                            "neg",
                            (right,),
                            old.axes,
                            old.dtype,
                        )
                    )
                    continue
            elif old.op == "multiply":
                if nodes[left].op == "zero" or nodes[right].op == "zero":
                    zero_result = True
                elif right_value == 1 and nodes[left].axes == old.axes:
                    alias = left
                elif left_value == 1 and nodes[right].axes == old.axes:
                    alias = right
                elif right_value == -1 and nodes[left].axes == old.axes:
                    new_id = len(nodes)
                    remap[old.id] = new_id
                    nodes.append(
                        TensorNode(new_id, "neg", (left,), old.axes, old.dtype)
                    )
                    continue
                elif left_value == -1 and nodes[right].axes == old.axes:
                    new_id = len(nodes)
                    remap[old.id] = new_id
                    nodes.append(
                        TensorNode(new_id, "neg", (right,), old.axes, old.dtype)
                    )
                    continue
                else:
                    # Fold multiply(multiply(a, c1), c2) -> multiply(a, c1 * c2)
                    # for finite scalar constants (e.g. attention scale * log2(e)).
                    folded = False
                    for scale_val, inner_id in ((right_value, left), (left_value, right)):
                        if (
                            isinstance(scale_val, int | float)
                            and not isinstance(scale_val, bool)
                            and math.isfinite(scale_val)
                            and nodes[inner_id].op == "multiply"
                            and len(nodes[inner_id].inputs) == 2
                            and nodes[inner_id].axes == old.axes
                            and nodes[inner_id].dtype == old.dtype
                        ):
                            ml, mr = nodes[inner_id].inputs
                            ml_val, mr_val = constant_value(ml), constant_value(mr)
                            inner_x = None
                            inner_c = None
                            if (
                                isinstance(mr_val, int | float)
                                and not isinstance(mr_val, bool)
                                and math.isfinite(mr_val)
                                and not nodes[mr].axes
                            ):
                                inner_x, inner_c = ml, mr_val
                            elif (
                                isinstance(ml_val, int | float)
                                and not isinstance(ml_val, bool)
                                and math.isfinite(ml_val)
                                and not nodes[ml].axes
                            ):
                                inner_x, inner_c = mr, ml_val
                            if (
                                inner_x is not None
                                and inner_c is not None
                                and nodes[inner_x].axes == old.axes
                            ):
                                combined = float(inner_c) * float(scale_val)
                                if math.isfinite(combined):
                                    const_id = len(nodes)
                                    nodes.append(
                                        TensorNode(
                                            const_id,
                                            "constant",
                                            (),
                                            (),
                                            old.dtype,
                                            (("value", combined),),
                                        )
                                    )
                                    mul_id = len(nodes)
                                    remap[old.id] = mul_id
                                    nodes.append(
                                        TensorNode(
                                            mul_id,
                                            "multiply",
                                            (inner_x, const_id),
                                            old.axes,
                                            old.dtype,
                                        )
                                    )
                                    folded = True
                                    break
                    if folded:
                        continue
                    # Fold multiply(where(cond, a * c1, -inf), c2) -> where(cond, a * (c1 * c2), -inf)
                    # for finite positive c2 (e.g. causal attention scale * log2(e)).
                    for scale_val, where_id in ((right_value, left), (left_value, right)):
                        if (
                            isinstance(scale_val, int | float)
                            and not isinstance(scale_val, bool)
                            and math.isfinite(scale_val)
                            and scale_val > 0
                            and nodes[where_id].op == "where"
                            and len(nodes[where_id].inputs) == 3
                        ):
                            w_cond, w_true, w_false = nodes[where_id].inputs
                            if (
                                constant_value(w_false) == float("-inf")
                                and nodes[w_true].op == "multiply"
                                and len(nodes[w_true].inputs) == 2
                            ):
                                ml, mr = nodes[w_true].inputs
                                ml_val, mr_val = constant_value(ml), constant_value(mr)
                                inner_x = None
                                inner_c = None
                                if (
                                    isinstance(mr_val, int | float)
                                    and not isinstance(mr_val, bool)
                                    and math.isfinite(mr_val)
                                    and nodes[ml].axes == old.axes
                                ):
                                    inner_x, inner_c = ml, float(mr_val)
                                elif (
                                    isinstance(ml_val, int | float)
                                    and not isinstance(ml_val, bool)
                                    and math.isfinite(ml_val)
                                    and nodes[mr].axes == old.axes
                                ):
                                    inner_x, inner_c = mr, float(ml_val)
                                if inner_x is not None and inner_c is not None:
                                    c_id = len(nodes)
                                    nodes.append(
                                        TensorNode(
                                            c_id,
                                            "constant",
                                            (),
                                            (),
                                            old.dtype,
                                            (("value", inner_c * float(scale_val)),),
                                        )
                                    )
                                    m_id = len(nodes)
                                    nodes.append(
                                        TensorNode(
                                            m_id,
                                            "multiply",
                                            (inner_x, c_id),
                                            old.axes,
                                            old.dtype,
                                        )
                                    )
                                    w_id = len(nodes)
                                    remap[old.id] = w_id
                                    nodes.append(
                                        TensorNode(
                                            w_id,
                                            "where",
                                            (w_cond, m_id, w_false),
                                            old.axes,
                                            old.dtype,
                                        )
                                    )
                                    folded = True
                                    break
                    if folded:
                        continue
            elif old.op == "divide":
                if right_value == 1 and nodes[left].axes == old.axes:
                    alias = left
        elif old.op == "contract" and len(inputs) == 2 and _attribute(old, "precision") is None:
            part = _attribute(old, "contraction_axes")
            if (
                isinstance(part, ContractionAxes)
                and not part.lhs_free
                and not part.rhs_free
                and part.reduce
            ):
                c_left, c_right = inputs
                unit_src: int | None = None
                if constant_value(c_right) == 1 and set(part.reduce) <= set(nodes[c_left].axes):
                    unit_src = c_left
                elif constant_value(c_left) == 1 and set(part.reduce) <= set(nodes[c_right].axes):
                    unit_src = c_right
                if unit_src is not None and (
                    tuple(a for a in nodes[unit_src].axes if a not in part.reduce) == old.axes
                ):
                    new_id = len(nodes)
                    remap[old.id] = new_id
                    nodes.append(
                        TensorNode(
                            new_id,
                            "reduce_sum",
                            (unit_src,),
                            old.axes,
                            old.dtype,
                            (("over", part.reduce),),
                        )
                    )
                    continue
        elif old.op in {"where", "mask_identity"} and len(inputs) == 3:
            cond, when_true, when_false = inputs
            if when_true == when_false and nodes[when_true].axes == old.axes:
                alias = when_true
            else:
                cond_node = nodes[cond]
                if cond_node.op in {"constant", "full"} and isinstance(
                    _attribute(cond_node, "value"), bool
                ):
                    branch = when_true if _attribute(cond_node, "value") else when_false
                    if _broadcast_safe_to_narrow(old, branch):
                        alias = branch
                elif old.op == "where" and old.dtype == "bool" and _broadcast_safe_to_narrow(old, cond):
                    t_node, f_node = nodes[when_true], nodes[when_false]
                    t_val = (
                        _attribute(t_node, "value")
                        if t_node.op in {"constant", "full"}
                        else None
                    )
                    f_val = (
                        _attribute(f_node, "value")
                        if f_node.op in {"constant", "full"}
                        else None
                    )
                    if t_val is True and f_val is False:
                        alias = cond
                    elif t_val is False and f_val is True:
                        new_id = len(nodes)
                        remap[old.id] = new_id
                        nodes.append(
                            TensorNode(
                                new_id,
                                "logical_not",
                                (cond,),
                                old.axes,
                                old.dtype,
                            )
                        )
                        continue

        if alias is not None:
            remap[old.id] = alias
            continue
        if old.op.startswith("reduce_") and nodes[inputs[0]].op == "zero":
            zero_result = True
        if old.op == "contract" and any(nodes[value].op == "zero" for value in inputs):
            zero_result = True
        new_id = len(nodes)
        remap[old.id] = new_id
        if zero_result:
            nodes.append(TensorNode(new_id, "zero", (), old.axes, old.dtype))
            continue
        nodes.append(
            TensorNode(
                id=new_id,
                op=old.op,
                inputs=inputs,
                axes=old.axes,
                dtype=old.dtype,
                attributes=old.attributes,
            )
        )

    return TensorProgram(
        program.axes,
        tuple(nodes),
        tuple((name, remap[node_id]) for name, node_id in program.outputs),
        axis_aliases=program.axis_aliases,
    )


def eliminate_dead_code(program: TensorProgram) -> TensorProgram:
    """Retain only nodes reachable from declared program outputs."""
    live: set[int] = set()
    pending = [node_id for _, node_id in program.outputs]
    while pending:
        node_id = pending.pop()
        if node_id in live:
            continue
        live.add(node_id)
        pending.extend(program.node(node_id).inputs)
    return _renumber(program, live)


_COMMUTATIVE_OPS = frozenset(
    {
        "add",
        "multiply",
        "minimum",
        "maximum",
        "compare_eq",
        "compare_equal",
        "compare_ne",
        "compare_not_equal",
        "logical_and",
        "logical_or",
    }
)


def _attr_key(attributes: tuple[tuple[str, object], ...]) -> tuple[tuple[str, object], ...]:
    import math

    normalized: list[tuple[str, object]] = []
    for name, value in attributes:
        if isinstance(value, bool):
            normalized.append((name, ("bool", value)))
        elif isinstance(value, float):
            normalized.append(
                (name, ("float", value, math.copysign(1.0, value)) if not math.isnan(value) else ("nan",))
            )
        else:
            normalized.append((name, value))
    return tuple(normalized)


def eliminate_common_subexpressions(program: TensorProgram) -> TensorProgram:
    """Deduplicate identical pure nodes while preserving structural boundaries."""
    nodes: list[TensorNode] = []
    remap: dict[int, int] = {}
    seen: dict[object, int] = {}
    for old in program.nodes:
        inputs = tuple(remap[value] for value in old.inputs)
        if old.op not in {"input", "argument", "materialize"}:
            norm_inputs = (
                tuple(sorted(inputs))
                if old.op in _COMMUTATIVE_OPS and len(inputs) == 2
                else inputs
            )
            key = (old.op, norm_inputs, old.axes, old.dtype, _attr_key(old.attributes))
            try:
                existing = seen.get(key)
            except TypeError:
                existing = None
            else:
                if existing is not None:
                    remap[old.id] = existing
                    continue
                seen[key] = len(nodes)
        new_id = len(nodes)
        remap[old.id] = new_id
        nodes.append(
            TensorNode(
                id=new_id,
                op=old.op,
                inputs=inputs,
                axes=old.axes,
                dtype=old.dtype,
                attributes=old.attributes,
            )
        )
    return TensorProgram(
        program.axes,
        tuple(nodes),
        tuple((name, remap[node_id]) for name, node_id in program.outputs),
        axis_aliases=program.axis_aliases,
    )


def _contraction_axes(
    program_axes: tuple[str, ...],
    lhs: TensorNode,
    rhs: TensorNode,
    reduce: tuple[str, ...],
) -> ContractionAxes:
    order = {axis: index for index, axis in enumerate(program_axes)}

    def ordered(values: set[str]) -> tuple[str, ...]:
        return tuple(sorted(values, key=order.__getitem__))

    reduced = set(reduce)
    lhs_axes = set(lhs.axes) - reduced
    rhs_axes = set(rhs.axes) - reduced
    return ContractionAxes(
        batch=ordered(lhs_axes & rhs_axes),
        lhs_free=ordered(lhs_axes - rhs_axes),
        rhs_free=ordered(rhs_axes - lhs_axes),
        reduce=ordered(reduced),
    )


def discover_contractions(program: TensorProgram) -> TensorProgram:
    """Recognize sum-of-products and zero-masked products as contractions."""
    nodes: list[TensorNode] = []
    remap: dict[int, int] = {}

    def is_zero(node: TensorNode) -> bool:
        if node.op == "zero":
            return True
        return node.op in {"constant", "full"} and _attribute(node, "value") == 0

    for old in program.nodes:
        mapped_inputs = tuple(remap[value] for value in old.inputs)
        if old.op == "reduce_sum" and len(old.inputs) == 1:
            producer = program.nodes[old.inputs[0]]
            condition_id: int | None = None
            if producer.op == "where" and len(producer.inputs) == 3:
                condition, product_id, zero_id = producer.inputs
                product = program.nodes[product_id]
                if (
                    is_zero(program.nodes[zero_id])
                    and program.nodes[condition].dtype == "bool"
                    and product.op == "multiply"
                    and len(product.inputs) == 2
                ):
                    condition_id = condition
            else:
                product = producer

            reduce = _attribute(old, "over")
            if (
                product.op == "multiply"
                and len(product.inputs) == 2
                and isinstance(reduce, tuple)
            ):
                lhs = nodes[remap[product.inputs[0]]]
                rhs = nodes[remap[product.inputs[1]]]
                reduction = set(reduce)
                if condition_id is not None:
                    condition = nodes[remap[condition_id]]
                    # Move a zeroing mask onto one operand only when it does
                    # not require expanding that operand to a larger rank.
                    selected: int | None = None
                    for candidate, operand in enumerate((lhs, rhs)):
                        if (
                            set(condition.axes) <= set(operand.axes)
                            and operand.dtype == product.dtype
                        ):
                            selected = candidate
                            break
                    if selected is not None:
                        operand = (lhs, rhs)[selected]
                        zero = TensorNode(
                            id=len(nodes),
                            op="zero",
                            inputs=(),
                            axes=operand.axes,
                            dtype=operand.dtype,
                        )
                        nodes.append(zero)
                        masked = TensorNode(
                            id=len(nodes),
                            op="where",
                            inputs=(condition.id, operand.id, zero.id),
                            axes=operand.axes,
                            dtype=operand.dtype,
                        )
                        nodes.append(masked)
                        if selected == 0:
                            lhs = masked
                        else:
                            rhs = masked
                    else:
                        lhs = rhs = None
                if (
                    lhs is not None
                    and rhs is not None
                    and reduction <= (set(lhs.axes) & set(rhs.axes))
                ):
                    result_axes = tuple(
                        axis
                        for axis in program.axes
                        if axis in (set(lhs.axes) | set(rhs.axes)) - reduction
                    )
                    if result_axes == old.axes:
                        partition = _contraction_axes(program.axes, lhs, rhs, reduce)
                        contraction = TensorNode(
                            id=len(nodes),
                            op="contract",
                            inputs=(lhs.id, rhs.id),
                            axes=old.axes,
                            dtype=old.dtype,
                            attributes=(
                                ("contraction_axes", partition),
                                ("implementation", partition.kind),
                            ),
                        )
                        nodes.append(contraction)
                        remap[old.id] = contraction.id
                        continue

        new_id = len(nodes)
        remap[old.id] = new_id
        nodes.append(
            TensorNode(
                id=new_id,
                op=old.op,
                inputs=mapped_inputs,
                axes=old.axes,
                dtype=old.dtype,
                attributes=old.attributes,
            )
        )

    rewritten = TensorProgram(
        program.axes,
        tuple(nodes),
        tuple((name, remap[node_id]) for name, node_id in program.outputs),
        axis_aliases=program.axis_aliases,
    )
    return eliminate_dead_code(rewritten)


def canonicalize_contractions(program: TensorProgram) -> TensorProgram:
    """Recompute normalized named-axis partitions and implementation hints."""
    nodes = list(program.nodes)
    for index, node in enumerate(nodes):
        if node.op not in {"contract", "contract_accumulate"}:
            continue
        old_partition = _attribute(node, "contraction_axes")
        if not isinstance(old_partition, ContractionAxes):
            raise TypeError("contract node has invalid axis metadata")
        lhs = nodes[node.inputs[0]]
        rhs = nodes[node.inputs[1]]
        partition = _contraction_axes(program.axes, lhs, rhs, old_partition.reduce)
        attributes: list[tuple[str, object]] = [
            ("contraction_axes", partition),
            ("implementation", partition.kind),
        ]
        precision = _attribute(node, "precision")
        if precision is not None:
            attributes.append(("precision", precision))
        nodes[index] = TensorNode(
            id=node.id,
            op=node.op,
            inputs=node.inputs,
            axes=node.axes,
            dtype=node.dtype,
            attributes=tuple(attributes),
        )
    return TensorProgram(
        program.axes, tuple(nodes), program.outputs, axis_aliases=program.axis_aliases
    )


def realize_contraction_precision(region: TensorRegion) -> TensorRegion:
    """Expose exact low-precision producers to a contracted realization.

    A semantic map often widens a BF16 input to FP32 because its semantic
    carrier is FP32.  If a contraction explicitly asks for BF16 operands, that
    widening followed by a BF16 realization is an exact round trip.  Bypass it
    locally at the contracted use so the backend can retain the input layout.
    This pass is only valid after a target has selected the contraction
    precision contract; it never introduces a lossy conversion on its own.
    """

    exact_widenings = {
        ("float16", "float32"),
        ("float16", "float64"),
        ("bfloat16", "float32"),
        ("bfloat16", "float64"),
        ("float32", "float64"),
    }
    nodes: list[TensorNode] = []
    for node in region.nodes:
        inputs = node.inputs
        precision = _attribute(node, "precision")
        if (
            node.op in {"contract", "contract_accumulate"}
            and isinstance(precision, ContractionPrecision)
            and precision.operand_dtype is not None
        ):
            rewritten = list(inputs)
            for index, input_id in enumerate(inputs[:2]):
                source = region.nodes[input_id]
                if source.op != "cast":
                    continue
                producer = region.nodes[source.inputs[0]]
                if (
                    producer.dtype == precision.operand_dtype
                    and (producer.dtype, source.dtype) in exact_widenings
                ):
                    rewritten[index] = producer.id
            inputs = tuple(rewritten)
        nodes.append(
            TensorNode(
                node.id,
                node.op,
                inputs,
                node.axes,
                node.dtype,
                node.attributes,
            )
        )
    symbolic = eliminate_dead_code(
        TensorProgram(
            region.axes, tuple(nodes), region.results, axis_aliases=region.axis_aliases
        )
    )
    arguments = tuple(
        (str(_attribute(node, "name")), node.id)
        for node in symbolic.nodes
        if node.op == "argument"
    )
    return TensorRegion(
        symbolic.axes,
        symbolic.nodes,
        arguments,
        symbolic.outputs,
        axis_aliases=symbolic.axis_aliases,
    )


def plan_materializations(program: TensorProgram) -> TensorProgram:
    """Validate the prototype's conservative output-only store policy."""
    output_ids = {node_id for _, node_id in program.outputs}
    for node in program.nodes:
        if node.op == "materialize" and node.id not in output_ids:
            raise ValueError("internal materialization requires an execution plan")
    for name, node_id in program.outputs:
        node = program.node(node_id)
        if node.op != "materialize" or _attribute(node, "name") != name:
            raise ValueError(f"output {name!r} is not its materialization boundary")
    return program


def optimize_program(program: TensorProgram) -> TensorProgram:
    """Run the canonical tensor-IR passes in their required order."""
    program = simplify_constants(program)
    program = eliminate_common_subexpressions(program)
    program = eliminate_dead_code(program)
    program = discover_contractions(program)
    program = canonicalize_contractions(program)
    return plan_materializations(program)


def program_to_region(program: TensorProgram) -> TensorRegion:
    """Remove a standalone program's storage boundary and expose SSA results."""
    result_ids: list[tuple[str, int]] = []
    removable: set[int] = set()
    for name, node_id in program.outputs:
        node = program.node(node_id)
        if node.op == "materialize":
            result_ids.append((name, node.inputs[0]))
            removable.add(node_id)
        else:
            result_ids.append((name, node_id))
    kept = set(range(len(program.nodes))) - removable
    symbolic = _renumber(
        TensorProgram(
            program.axes,
            program.nodes,
            tuple(result_ids),
            axis_aliases=program.axis_aliases,
        ),
        kept,
    )
    symbolic = simplify_constants(symbolic)
    symbolic = eliminate_common_subexpressions(symbolic)
    symbolic = eliminate_dead_code(symbolic)
    symbolic = discover_contractions(symbolic)
    symbolic = canonicalize_contractions(symbolic)
    nodes = tuple(
        TensorNode(
            node.id,
            "argument" if node.op == "input" else node.op,
            node.inputs,
            node.axes,
            node.dtype,
            node.attributes,
        )
        for node in symbolic.nodes
    )
    symbolic = TensorProgram(
        symbolic.axes, nodes, symbolic.outputs, axis_aliases=symbolic.axis_aliases
    )
    arguments = tuple(
        (str(_attribute(node, "name")), node.id)
        for node in symbolic.nodes
        if node.op == "argument"
    )
    return TensorRegion(
        symbolic.axes,
        symbolic.nodes,
        arguments,
        symbolic.outputs,
        axis_aliases=symbolic.axis_aliases,
    )


def specialize_full_domain(region: TensorRegion) -> TensorRegion:
    """Specialize a region for unpadded backends where ``domain_valid`` is always true.

    Replaces ``domain_valid`` with constant ``True``, simplifies constants/identities,
    deduplicates common subexpressions, and prunes dead nodes while preserving all
    declared formal arguments in their original order.
    """
    if not any(node.op == "domain_valid" for node in region.nodes):
        return region
    replaced = tuple(
        TensorNode(
            id=node.id,
            op="constant",
            inputs=(),
            axes=(),
            dtype="bool",
            attributes=(("value", True),),
        )
        if node.op == "domain_valid"
        else node
        for node in region.nodes
    )
    symbolic = TensorProgram(
        region.axes, replaced, region.results, axis_aliases=region.axis_aliases
    )
    symbolic = simplify_constants(symbolic)
    symbolic = eliminate_common_subexpressions(symbolic)
    live: set[int] = set()
    pending = [node_id for _, node_id in symbolic.outputs]
    pending.extend(node.id for node in symbolic.nodes if node.op == "argument")
    while pending:
        node_id = pending.pop()
        if node_id in live:
            continue
        live.add(node_id)
        pending.extend(symbolic.node(node_id).inputs)
    symbolic = _renumber(symbolic, live)
    arg_by_name = {
        str(_attribute(node, "name")): node.id
        for node in symbolic.nodes
        if node.op == "argument"
    }
    arguments = tuple((name, arg_by_name[name]) for name, _ in region.arguments)
    return TensorRegion(
        symbolic.axes,
        symbolic.nodes,
        arguments,
        symbolic.outputs,
        axis_aliases=symbolic.axis_aliases,
    )


@dataclass(frozen=True)
class IntervalEndpoint:
    """One endpoint (tile lower bound, tile upper bound, or constant) of a tile-mask guard."""

    axis: str | None
    offset: int = 0
    is_upper: bool = False


@dataclass(frozen=True)
class IntervalGuard:
    """Atomic interval comparison that is false when a tile is 100% masked out."""

    op: str
    left: IntervalEndpoint
    right: IntervalEndpoint


@dataclass(frozen=True)
class CompoundIntervalGuard:
    """Logical conjunction or disjunction of atomic interval guards."""

    op: str
    terms: tuple[IntervalGuard, ...]


type TileMaskGuard = IntervalGuard | CompoundIntervalGuard


def build_tile_mask_guard(region: TensorRegion) -> TileMaskGuard | None:
    """Build a target-neutral interval-overlap predicate from ``discover_tile_mask(region)``."""
    comparison = discover_tile_mask(region)
    if comparison is None:
        return None
    left_low = IntervalEndpoint(comparison.left.axis, int(comparison.left.offset), is_upper=False)
    left_high = IntervalEndpoint(comparison.left.axis, int(comparison.left.offset), is_upper=True)
    right_low = IntervalEndpoint(comparison.right.axis, int(comparison.right.offset), is_upper=False)
    right_high = IntervalEndpoint(comparison.right.axis, int(comparison.right.offset), is_upper=True)
    op = comparison.operation
    if op in {"less", "lt"}:
        return IntervalGuard("lt", left_low, right_high)
    if op in {"less_equal", "le"}:
        return IntervalGuard("le", left_low, right_high)
    if op in {"greater", "gt"}:
        return IntervalGuard("gt", left_high, right_low)
    if op in {"greater_equal", "ge"}:
        return IntervalGuard("ge", left_high, right_low)
    if op in {"equal", "eq"}:
        return CompoundIntervalGuard(
            "and",
            (
                IntervalGuard("le", left_low, right_high),
                IntervalGuard("le", right_low, left_high),
            ),
        )
    if op in {"not_equal", "ne"}:
        return CompoundIntervalGuard(
            "or",
            (
                IntervalGuard("ne", left_low, left_high),
                IntervalGuard("ne", right_low, right_high),
                IntervalGuard("ne", left_low, right_low),
            ),
        )
    return None


__all__ = [
    "AxisAffineIndex",
    "CompoundIntervalGuard",
    "IndexedGather",
    "IndexedUpdate",
    "IntervalEndpoint",
    "IntervalGuard",
    "TileMaskComparison",
    "TileMaskGuard",
    "build_tile_mask_guard",
    "canonicalize_contractions",
    "discover_contractions",
    "discover_indexed_gather",
    "discover_indexed_update",
    "discover_tile_mask",
    "eliminate_common_subexpressions",
    "eliminate_dead_code",
    "optimize_program",
    "plan_materializations",
    "program_to_region",
    "realize_contraction_precision",
    "simplify_constants",
    "specialize_full_domain",
]
