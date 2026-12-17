"""Scoped functional tensor expression API over TensorBuilder."""

from __future__ import annotations

from cutilereduce.ir.core import (
    ContractionPrecision,
    TensorValue,
    _normalize_axes,
    _resolve_builder,
    current_builder,
)


def axis_index(axis: str, dtype: str = "int64") -> TensorValue:
    return current_builder().axis_index(axis, dtype)


def constant(value: int | float | bool, dtype: str = "float32") -> TensorValue:
    return current_builder().constant(value, dtype)


def zeros(axes: str | tuple[str, ...], dtype: str = "float32") -> TensorValue:
    return current_builder().full(
        _normalize_axes(axes),
        0
        if dtype.startswith(("int", "uint"))
        else (False if dtype == "bool" else 0.0),
        dtype,
    )


def full(
    axes: str | tuple[str, ...], value: int | float | bool, dtype: str = "float32"
) -> TensorValue:
    return current_builder().full(_normalize_axes(axes), value, dtype)


def exp(value: TensorValue) -> TensorValue:
    return _resolve_builder(value).exp(value)


def exp2(value: TensorValue) -> TensorValue:
    return _resolve_builder(value).exp2(value)


def log(value: TensorValue) -> TensorValue:
    return _resolve_builder(value).log(value)


def log2(value: TensorValue) -> TensorValue:
    return _resolve_builder(value).log2(value)


def sqrt(value: TensorValue) -> TensorValue:
    return _resolve_builder(value).sqrt(value)


def rsqrt(value: TensorValue) -> TensorValue:
    return _resolve_builder(value).rsqrt(value)


def sin(value: TensorValue) -> TensorValue:
    return _resolve_builder(value).sin(value)


def cos(value: TensorValue) -> TensorValue:
    return _resolve_builder(value).cos(value)


def atan2(y: TensorValue, x: TensorValue | int | float) -> TensorValue:
    return _resolve_builder(y, x).atan2(y, x)


def floor(value: TensorValue) -> TensorValue:
    return _resolve_builder(value).floor(value)


def tanh(value: TensorValue) -> TensorValue:
    return _resolve_builder(value).tanh(value)


def sigmoid(value: TensorValue) -> TensorValue:
    return _resolve_builder(value).sigmoid(value)


def log1p(value: TensorValue) -> TensorValue:
    return _resolve_builder(value).log1p(value)


def expm1(value: TensorValue) -> TensorValue:
    return _resolve_builder(value).expm1(value)


def softplus(value: TensorValue) -> TensorValue:
    return _resolve_builder(value).softplus(value)


def stop_gradient(value: TensorValue) -> TensorValue:
    return _resolve_builder(value).stop_gradient(value)


def cast(value: TensorValue, dtype: str) -> TensorValue:
    return _resolve_builder(value).cast(value, dtype)


def rename_axis(value: TensorValue, old_axis: str, new_axis: str) -> TensorValue:
    return _resolve_builder(value).rename_axis(value, old_axis, new_axis)


def clamp(
    value: TensorValue,
    *,
    min: int | float | None = None,
    max: int | float | None = None,
) -> TensorValue:
    return _resolve_builder(value).clamp(value, min=min, max=max)


def minimum(lhs: TensorValue, rhs: TensorValue | int | float) -> TensorValue:
    return _resolve_builder(lhs, rhs).minimum(lhs, rhs)


def maximum(lhs: TensorValue, rhs: TensorValue | int | float) -> TensorValue:
    return _resolve_builder(lhs, rhs).maximum(lhs, rhs)


def logaddexp(lhs: TensorValue, rhs: TensorValue | int | float) -> TensorValue:
    return _resolve_builder(lhs, rhs).logaddexp(lhs, rhs)


def equal(lhs: TensorValue, rhs: TensorValue | int | float | bool) -> TensorValue:
    return _resolve_builder(lhs, rhs).compare("equal", lhs, rhs)


def not_equal(lhs: TensorValue, rhs: TensorValue | int | float | bool) -> TensorValue:
    return _resolve_builder(lhs, rhs).compare("not_equal", lhs, rhs)


def where(
    condition: TensorValue,
    when_true: TensorValue | int | float | bool,
    when_false: TensorValue | int | float | bool,
    *,
    dtype: str | None = None,
) -> TensorValue:
    builder = _resolve_builder(condition, when_true, when_false)
    return builder.where(condition, when_true, when_false, dtype=dtype)


def reduce_sum(value: TensorValue, over: str | tuple[str, ...]) -> TensorValue:
    return _resolve_builder(value).reduce("sum", value, _normalize_axes(over))


def reduce_max(value: TensorValue, over: str | tuple[str, ...]) -> TensorValue:
    return _resolve_builder(value).reduce("max", value, _normalize_axes(over))


def scan_sum(
    value: TensorValue,
    *,
    over: str,
    exclusive: bool = False,
    reverse: bool = False,
) -> TensorValue:
    return _resolve_builder(value).scan(
        "sum", value, over=over, exclusive=exclusive, reverse=reverse
    )


def contract(
    lhs: TensorValue,
    rhs: TensorValue,
    *,
    over: str | tuple[str, ...],
    dtype: str | None = None,
    precision: ContractionPrecision | None = None,
) -> TensorValue:
    return _resolve_builder(lhs, rhs).contract(
        lhs, rhs, over=_normalize_axes(over), dtype=dtype, precision=precision
    )


def contract_accumulate(
    accumulator: TensorValue,
    lhs: TensorValue,
    rhs: TensorValue,
    *,
    over: str | tuple[str, ...],
    dtype: str | None = None,
    precision: ContractionPrecision | None = None,
) -> TensorValue:
    return _resolve_builder(accumulator, lhs, rhs).contract_accumulate(
        accumulator,
        lhs,
        rhs,
        over=_normalize_axes(over),
        dtype=dtype,
        precision=precision,
    )


__all__ = [
    "atan2",
    "axis_index",
    "cast",
    "clamp",
    "constant",
    "contract",
    "contract_accumulate",
    "equal",
    "exp",
    "exp2",
    "expm1",
    "floor",
    "full",
    "log",
    "log1p",
    "log2",
    "logaddexp",
    "maximum",
    "minimum",
    "not_equal",
    "reduce_max",
    "reduce_sum",
    "rename_axis",
    "rsqrt",
    "scan_sum",
    "sigmoid",
    "sin",
    "softplus",
    "sqrt",
    "stop_gradient",
    "cos",
    "tanh",
    "where",
    "zeros",
]
