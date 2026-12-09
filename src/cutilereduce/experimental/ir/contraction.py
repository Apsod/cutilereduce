"""Target-neutral contraction operand layout and view planning."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
from typing import Literal

from cutilereduce.experimental.ir.core import (
    ContractionAxes,
    ContractionPrecision,
    TensorNode,
)


def _product(axes: tuple[str, ...], sizes: Mapping[str, int]) -> int:
    return math.prod(sizes[axis] for axis in axes) if axes else 1


@dataclass(frozen=True)
class ContractionOperandView:
    """Canonical matrix view plan for one contraction operand."""

    mode: Literal["direct", "transpose", "permute"]
    shape: tuple[int, ...]
    transposed_shape: tuple[int, ...] | None = None
    permutation: tuple[int, ...] | None = None
    source_dtype: str = "float32"
    target_dtype: str = "float32"


@dataclass(frozen=True)
class ContractionPlan:
    """Backend-neutral B/M/N/K layout plan for a ``contract`` or ``contract_accumulate`` node."""

    partition: ContractionAxes
    precision: ContractionPrecision | None
    use_batched: bool
    batch_size: int
    m: int
    n: int
    k: int
    lhs: ContractionOperandView
    rhs: ContractionOperandView
    canonical_axes: tuple[str, ...]
    canonical_shape: tuple[int, ...]
    matrix_shape: tuple[int, ...]
    output_permutation: tuple[int, ...] | None


def _plan_operand_view(
    source_axes: tuple[str, ...],
    batch_axes: tuple[str, ...],
    row_axes: tuple[str, ...],
    col_axes: tuple[str, ...],
    shape: tuple[int, ...],
    sizes: Mapping[str, int],
    *,
    use_batched: bool,
    squeeze_unit_axes: bool,
    allow_transpose: bool,
    source_dtype: str,
    target_dtype: str,
) -> ContractionOperandView:
    target_axes = (*batch_axes, *row_axes, *col_axes)
    if set(source_axes) != set(target_axes) or len(source_axes) != len(target_axes):
        raise ValueError("contraction operand axes do not match the contraction partition")
    if squeeze_unit_axes:
        active_source = tuple(a for a in source_axes if sizes[a] > 1)
        active_batch = tuple(a for a in batch_axes if sizes[a] > 1)
        active_rows = tuple(a for a in row_axes if sizes[a] > 1)
        active_cols = tuple(a for a in col_axes if sizes[a] > 1)
    else:
        active_source = source_axes
        active_batch = batch_axes
        active_rows = row_axes
        active_cols = col_axes
    if active_source == (*active_batch, *active_rows, *active_cols):
        return ContractionOperandView(
            mode="direct",
            shape=shape,
            source_dtype=source_dtype,
            target_dtype=target_dtype,
        )
    if (
        allow_transpose
        and active_rows
        and active_cols
        and active_source == (*active_batch, *active_cols, *active_rows)
    ):
        transposed_shape = (
            (shape[0], shape[2], shape[1]) if use_batched else (shape[1], shape[0])
        )
        return ContractionOperandView(
            mode="transpose",
            shape=shape,
            transposed_shape=transposed_shape,
            source_dtype=source_dtype,
            target_dtype=target_dtype,
        )
    permutation = tuple(source_axes.index(axis) for axis in target_axes)
    return ContractionOperandView(
        mode="permute",
        shape=shape,
        permutation=permutation,
        source_dtype=source_dtype,
        target_dtype=target_dtype,
    )


def plan_contraction(
    node: TensorNode,
    input_nodes: Sequence[TensorNode],
    sizes: Mapping[str, int],
    *,
    squeeze_unit_batch: bool = True,
    squeeze_unit_axes: bool = True,
    allow_lhs_transpose: bool = True,
) -> ContractionPlan:
    """Plan canonical matrix shapes and zero-copy views for a contraction node."""
    attrs = dict(node.attributes)
    partition = attrs.get("contraction_axes")
    if not isinstance(partition, ContractionAxes):
        raise TypeError("contract node is missing contraction-axis metadata")
    precision = attrs.get("precision")
    if precision is not None and not isinstance(precision, ContractionPrecision):
        raise TypeError("contract node has invalid precision metadata")
    batch = partition.batch
    lhs_free = partition.lhs_free
    rhs_free = partition.rhs_free
    reduce = partition.reduce
    batch_size = _product(batch, sizes)
    m = _product(lhs_free, sizes)
    n = _product(rhs_free, sizes)
    k = _product(reduce, sizes)
    use_batched = (batch_size > 1) if squeeze_unit_batch else bool(batch)
    batch_shape = (batch_size,) if use_batched else ()
    lhs_shape = (*batch_shape, m, k)
    rhs_shape = (*batch_shape, k, n)
    matrix_shape = (*batch_shape, m, n)
    operand_target_dtype = (
        precision.operand_dtype
        if precision is not None and precision.operand_dtype is not None
        else node.dtype
    )
    lhs = _plan_operand_view(
        input_nodes[0].axes,
        batch,
        lhs_free,
        reduce,
        lhs_shape,
        sizes,
        use_batched=use_batched,
        squeeze_unit_axes=squeeze_unit_axes,
        allow_transpose=allow_lhs_transpose,
        source_dtype=input_nodes[0].dtype,
        target_dtype=operand_target_dtype,
    )
    rhs = _plan_operand_view(
        input_nodes[1].axes,
        batch,
        reduce,
        rhs_free,
        rhs_shape,
        sizes,
        use_batched=use_batched,
        squeeze_unit_axes=squeeze_unit_axes,
        allow_transpose=True,
        source_dtype=input_nodes[1].dtype,
        target_dtype=operand_target_dtype,
    )
    canonical_axes = (*batch, *lhs_free, *rhs_free)
    canonical_shape = tuple(sizes[axis] for axis in canonical_axes)
    output_permutation: tuple[int, ...] | None = None
    if canonical_axes != node.axes:
        if set(canonical_axes) != set(node.axes):
            raise ValueError("contraction result axes do not match its partition")
        output_permutation = tuple(canonical_axes.index(axis) for axis in node.axes)
    return ContractionPlan(
        partition=partition,
        precision=precision,
        use_batched=use_batched,
        batch_size=batch_size,
        m=m,
        n=n,
        k=k,
        lhs=lhs,
        rhs=rhs,
        canonical_axes=canonical_axes,
        canonical_shape=canonical_shape,
        matrix_shape=matrix_shape,
        output_permutation=output_permutation,
    )


__all__ = [
    "ContractionOperandView",
    "ContractionPlan",
    "plan_contraction",
]
