"""Selection of optimized or generic structured monoid lowerings."""

from __future__ import annotations

from typing import Any, cast

from cutilereduce.algebra.base import (
    Monoid,
    ScanResult,
    is_flat_algebra_value,
    rebuild_like,
    value_leaves,
)
from cutilereduce.ir.core import (
    TensorBuilder,
    TensorProgram,
    TensorValue,
    trace_scope,
)


def _replace_leaves(
    template: object,
    leaves: dict[tuple[str, ...], TensorValue],
    prefix: tuple[str, ...] = (),
) -> Any:
    if is_flat_algebra_value(template):
        return rebuild_like(
            template, {name: leaves[(*prefix, name)] for name in getattr(template, "fields")}
        )
    return rebuild_like(
        template,
        {
            name: _replace_leaves(component, leaves, (*prefix, name))
            for name, component in getattr(template, "components").items()
        },
    )


def _combine_region[ValueT](
    monoid: Monoid[ValueT],
    template: ValueT,
    *,
    removed_axes: tuple[str, ...],
) -> TensorProgram:
    remaining_axes = tuple(
        axis
        for axis in next(iter(value_leaves(template)))[1].builder.axes
        if axis not in removed_axes
    )
    ctx = TensorBuilder(remaining_axes)
    with trace_scope(ctx):
        left_leaves: dict[tuple[str, ...], TensorValue] = {}
        right_leaves: dict[tuple[str, ...], TensorValue] = {}
        for path, value in value_leaves(template):
            axes = tuple(axis for axis in value.axes if axis not in removed_axes)
            name = ".".join(path)
            left_leaves[path] = ctx.input(f"left.{name}", axes, value.dtype)
            right_leaves[path] = ctx.input(f"right.{name}", axes, value.dtype)
        left = cast(ValueT, _replace_leaves(template, left_leaves))
        right = cast(ValueT, _replace_leaves(template, right_leaves))
        combined = monoid.combine(left, right)
        monoid.validate(combined, label="generic combine result")
        for path, value in value_leaves(combined):
            ctx.materialize(".".join(path), value)
        return ctx.finish()


def _generic_inputs(
    values: object, initial: object
) -> tuple[TensorValue, ...]:
    return tuple(value for _, value in value_leaves(values)) + tuple(
        value for _, value in value_leaves(initial)
    )


def _mask_domain_identity[ValueT](
    ctx: TensorBuilder,
    monoid: Monoid[ValueT],
    values: ValueT,
    domain_valid: TensorValue,
) -> ValueT:
    with trace_scope(ctx):
        identity = monoid.identity()
        identity_leaves = dict(value_leaves(identity))
        group = len(ctx.nodes)
        masked = {
            path: ctx.mask_identity(
                domain_valid, value, identity_leaves[path], mask_group=group
            )
            for path, value in value_leaves(values)
        }
        return cast(ValueT, _replace_leaves(values, masked))


def lower_fold[ValueT](
    ctx: TensorBuilder,
    monoid: Monoid[ValueT],
    values: ValueT,
    *,
    fold_axes: tuple[str, ...],
    domain_valid: TensorValue | None = None,
) -> ValueT:
    with trace_scope(ctx):
        if domain_valid is not None:
            domain_lowering = monoid.lower_fold(
                values, fold_axes=fold_axes, domain_valid=domain_valid
            )
            if domain_lowering is not None:
                return domain_lowering
            values = _mask_domain_identity(ctx, monoid, values, domain_valid)
        specialized = monoid.lower_fold(
            values, fold_axes=fold_axes, domain_valid=None
        )
        if specialized is not None:
            return specialized
        monoid.validate(values, label="generic fold values")
        initial = monoid.identity()
        region = _combine_region(monoid, values, removed_axes=fold_axes)
        inputs = _generic_inputs(values, initial)
        leaves = {
            path: ctx.associative_result(
                "associative_fold",
                inputs,
                axes=tuple(axis for axis in value.axes if axis not in fold_axes),
                dtype=value.dtype,
                region=region,
                result_path=path,
                over=fold_axes,
            )
            for path, value in value_leaves(values)
        }
        return cast(ValueT, _replace_leaves(values, leaves))


def lower_fold_accumulate[ValueT](
    ctx: TensorBuilder,
    monoid: Monoid[ValueT],
    initial: ValueT,
    values: ValueT,
    *,
    fold_axes: tuple[str, ...],
    domain_valid: TensorValue | None = None,
) -> ValueT:
    with trace_scope(ctx):
        if domain_valid is not None:
            domain_lowering = monoid.lower_fold_accumulate(
                initial,
                values,
                fold_axes=fold_axes,
                domain_valid=domain_valid,
            )
            if domain_lowering is not None:
                return domain_lowering
            values = _mask_domain_identity(ctx, monoid, values, domain_valid)
        specialized = monoid.lower_fold_accumulate(
            initial, values, fold_axes=fold_axes, domain_valid=None
        )
        if specialized is not None:
            return specialized
        return monoid.combine(
            initial, lower_fold(ctx, monoid, values, fold_axes=fold_axes)
        )


def lower_scan[ValueT](
    ctx: TensorBuilder,
    monoid: Monoid[ValueT],
    values: ValueT,
    *,
    scan_axis: str,
    initial: ValueT,
    reverse: bool = False,
    domain_valid: TensorValue | None = None,
) -> ScanResult[ValueT]:
    with trace_scope(ctx):
        if domain_valid is not None:
            values = _mask_domain_identity(ctx, monoid, values, domain_valid)
        specialized = monoid.lower_scan(
            values, scan_axis=scan_axis, initial=initial, reverse=reverse
        )
        if specialized is not None:
            return specialized
        monoid.validate(values, label="generic scan values")
        monoid.validate(initial, label="generic scan initial")
        region = _combine_region(monoid, values, removed_axes=(scan_axis,))
        inputs = _generic_inputs(values, initial)
        prefix_leaves = {}
        final_leaves = {}
        for path, value in value_leaves(values):
            final_axes = tuple(axis for axis in value.axes if axis != scan_axis)
            prefix_leaves[path] = ctx.associative_result(
                "associative_scan_prefix",
                inputs,
                axes=value.axes,
                dtype=value.dtype,
                region=region,
                result_path=path,
                over=(scan_axis,),
                reverse=reverse,
            )
            final_leaves[path] = ctx.associative_result(
                "associative_scan_final",
                inputs,
                axes=final_axes,
                dtype=value.dtype,
                region=region,
                result_path=path,
                over=(scan_axis,),
                reverse=reverse,
            )
        return ScanResult(
            prefixes=cast(ValueT, _replace_leaves(values, prefix_leaves)),
            final=cast(ValueT, _replace_leaves(values, final_leaves)),
        )


def lower_inclusive_scan[ValueT](
    ctx: TensorBuilder,
    monoid: Monoid[ValueT],
    values: ValueT,
    *,
    scan_axis: str,
    initial: ValueT,
    reverse: bool = False,
    domain_valid: TensorValue | None = None,
) -> tuple[ValueT, ValueT, ValueT]:
    """Return ``(exclusive_prefixes, inclusive_states, final)`` for a scan."""
    with trace_scope(ctx):
        masked_values = (
            _mask_domain_identity(ctx, monoid, values, domain_valid)
            if domain_valid is not None
            else values
        )
        scan = lower_scan(
            ctx,
            monoid,
            masked_values,
            scan_axis=scan_axis,
            initial=initial,
            reverse=reverse,
        )
        inclusive = (
            monoid.combine(masked_values, scan.prefixes)
            if reverse
            else monoid.combine(scan.prefixes, masked_values)
        )
        return scan.prefixes, inclusive, scan.final


__all__ = ["lower_fold", "lower_fold_accumulate", "lower_inclusive_scan", "lower_scan"]
