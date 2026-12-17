"""Log-weighted monoids and the log-weighted-sum fold algebra."""

from __future__ import annotations

from collections.abc import Mapping
import math
from typing import Any

from .base import (
    FinalizeContext,
    FoldAlgebra,
    Monoid,
    ScanResult,
    StructuredValue,
    TensorField,
    TensorStructure,
    record,
)
from ..ir import (
    TensorValue,
    axis_index,
    constant,
    contract,
    contract_accumulate,
    exp,
    exp2,
    full,
    log,
    log2,
    reduce_max,
    reduce_sum,
    rename_axis,
    where,
)


def _triangular_log_weights(
    log_weight: TensorValue,
    scan_axis: str,
    *,
    reverse: bool,
    base2: bool,
    dtype: str,
) -> tuple[str, TensorValue, TensorValue, TensorValue]:
    """Build tile-local triangular exclusive max and weights ``(src_axis, m_excl, nonempty, weights)``."""
    src_axis = f"{scan_axis}__src"
    idx_dst = axis_index(scan_axis, dtype="int32")
    idx_src = rename_axis(idx_dst, scan_axis, src_axis)
    mask = (idx_dst < idx_src) if reverse else (idx_dst > idx_src)
    z_src = (
        rename_axis(log_weight, scan_axis, src_axis)
        if scan_axis in log_weight.axes
        else log_weight
    )
    z_masked = where(mask, z_src, constant(float("-inf"), dtype))
    m_excl = reduce_max(z_masked, (src_axis,))
    nonempty = m_excl != float("-inf")
    safe_m = where(nonempty, m_excl, constant(0.0, dtype))
    active = mask & nonempty
    exp_fn = exp2 if base2 else exp
    shifted = where(active, z_src - safe_m, constant(0.0, dtype))
    weights = where(active, exp_fn(shifted), constant(0.0, dtype))
    return src_axis, m_excl, nonempty, weights


def _rename_or_broadcast(
    value: TensorValue, scan_axis: str, src_axis: str
) -> TensorValue:
    if scan_axis in value.axes:
        return rename_axis(value, scan_axis, src_axis)
    return value * full((src_axis,), 1.0, value.dtype)


@record
class LWSFactor(StructuredValue):
    log_weight: TensorValue
    value: TensorValue


@record
class LWSExecutionState(StructuredValue):
    maximum: TensorValue
    normalizer: TensorValue
    numerator: TensorValue


@record
class LWSAccumulator(StructuredValue):
    log_weight: TensorValue
    scalar: TensorValue
    value: TensorValue


class LogWeightedMonoid(Monoid[Any]):
    """LWS over an arbitrary flat record of payload tensor fields."""

    commutative = True

    def __init__(
        self,
        payload_fields: Mapping[str, TensorField],
        dtype: str = "float32",
        *,
        record_type: type[Any] | None = None,
        base2: bool = False,
    ):
        if "log_weight" in payload_fields:
            raise ValueError("LWS payload cannot contain a 'log_weight' field")
        self.dtype = dtype
        self.base2 = base2
        self.payload_fields = dict(payload_fields)
        self.structure = TensorStructure(
            {"log_weight": TensorField(dtype=dtype), **self.payload_fields},
            record_type=record_type,
        )

    def identity(self) -> Any:
        return self.structure.construct(
            {
                "log_weight": constant(float("-inf"), self.dtype),
                **{
                    name: field.zeros()
                    for name, field in self.payload_fields.items()
                },
            }
        )

    def combine(self, left: StructuredValue, right: StructuredValue) -> Any:
        self.validate(left, label="left LWS value")
        self.validate(right, label="right LWS value")
        exp_fn = exp2 if self.base2 else exp
        log_fn = log2 if self.base2 else log
        left_is_high = left.log_weight > right.log_weight
        maximum = where(left_is_high, left.log_weight, right.log_weight)
        nonempty = maximum != float("-inf")
        safe_maximum = where(nonempty, maximum, constant(0.0, self.dtype))
        left_weight = where(
            nonempty,
            exp_fn(left.log_weight - safe_maximum),
            constant(0.0, self.dtype),
        )
        right_weight = where(
            nonempty,
            exp_fn(right.log_weight - safe_maximum),
            constant(0.0, self.dtype),
        )
        normalizer = left_weight + right_weight
        safe_normalizer = where(nonempty, normalizer, constant(1.0, self.dtype))
        log_weight = where(
            nonempty,
            maximum + log_fn(safe_normalizer),
            constant(float("-inf"), self.dtype),
        )
        fields: dict[str, TensorValue] = {"log_weight": log_weight}
        for name in self.payload_fields:
            payload = (
                left_weight * left[name] + right_weight * right[name]
            ) / safe_normalizer
            fields[name] = where(
                nonempty,
                payload,
                full(payload.axes, 0.0, payload.dtype),
            )
        return self.structure.construct(fields)

    def lower_fold(
        self,
        values: StructuredValue,
        *,
        fold_axes: tuple[str, ...],
        domain_valid: TensorValue | None = None,
    ) -> Any:
        if domain_valid is not None:
            return None
        self.validate(values, label="LWS values")
        exp_fn = exp2 if self.base2 else exp
        log_fn = log2 if self.base2 else log
        maximum = reduce_max(values.log_weight, fold_axes)
        nonempty = maximum != float("-inf")
        safe_maximum = where(nonempty, maximum, constant(0.0, self.dtype))
        weights = where(
            nonempty,
            exp_fn(values.log_weight - safe_maximum),
            full(values.log_weight.axes, 0.0, self.dtype),
        )
        normalizer = reduce_sum(weights, fold_axes)
        safe_normalizer = where(nonempty, normalizer, constant(1.0, self.dtype))
        fields: dict[str, TensorValue] = {
            "log_weight": where(
                nonempty,
                maximum + log_fn(safe_normalizer),
                constant(float("-inf"), self.dtype),
            )
        }
        for name in self.payload_fields:
            payload = contract(weights, values[name], over=fold_axes) / safe_normalizer
            fields[name] = where(
                nonempty,
                payload,
                full(payload.axes, 0.0, payload.dtype),
            )
        return self.structure.construct(fields)

    def lower_scan(
        self,
        values: StructuredValue,
        *,
        scan_axis: str,
        initial: StructuredValue,
        reverse: bool = False,
    ) -> ScanResult[Any]:
        self.validate(values, label="LWS scan values")
        self.validate(initial, label="LWS scan initial")
        log_fn = log2 if self.base2 else log
        src_axis, m_excl, nonempty, weights = _triangular_log_weights(
            values.log_weight,
            scan_axis,
            reverse=reverse,
            base2=self.base2,
            dtype=self.dtype,
        )
        normalizer = reduce_sum(weights, (src_axis,))
        safe_normalizer = where(nonempty, normalizer, constant(1.0, self.dtype))
        fields: dict[str, TensorValue] = {
            "log_weight": where(
                nonempty,
                m_excl + log_fn(safe_normalizer),
                constant(float("-inf"), self.dtype),
            )
        }
        for name in self.payload_fields:
            v_src = _rename_or_broadcast(values[name], scan_axis, src_axis)
            payload = contract(weights, v_src, over=(src_axis,)) / safe_normalizer
            fields[name] = where(
                nonempty,
                payload,
                full(payload.axes, 0.0, payload.dtype),
            )
        tile_prefixes = self.structure.construct(fields)
        prefixes = (
            self.combine(tile_prefixes, initial)
            if reverse
            else self.combine(initial, tile_prefixes)
        )
        folded = self.lower_fold(values, fold_axes=(scan_axis,))
        final = (
            self.combine(folded, initial)
            if reverse
            else self.combine(initial, folded)
        )
        return ScanResult(prefixes=prefixes, final=final)


class LogScaledSumMonoid(Monoid[Any]):
    """Unnormalized log-scaled-sum monoid ``(log_weight, *payload_fields)``.

    Represents ``exp(log_weight) * payload`` (or ``2**log_weight * payload`` when
    ``base2=True``) without dividing by a normalizer or taking logarithms during
    ``combine``, ``lower_fold``, or ``lower_scan``.
    """

    commutative = True

    def __init__(
        self,
        payload_fields: Mapping[str, TensorField],
        dtype: str = "float32",
        *,
        record_type: type[Any] | None = None,
        base2: bool = False,
    ):
        if "log_weight" in payload_fields:
            raise ValueError("LSS payload cannot contain a 'log_weight' field")
        self.dtype = dtype
        self.base2 = base2
        self.payload_fields = dict(payload_fields)
        self.structure = TensorStructure(
            {"log_weight": TensorField(dtype=dtype), **self.payload_fields},
            record_type=record_type,
        )

    def identity(self) -> Any:
        return self.structure.construct(
            {
                "log_weight": constant(float("-inf"), self.dtype),
                **{
                    name: field.zeros()
                    for name, field in self.payload_fields.items()
                },
            }
        )

    def combine(self, left: StructuredValue, right: StructuredValue) -> Any:
        self.validate(left, label="left LSS value")
        self.validate(right, label="right LSS value")
        exp_fn = exp2 if self.base2 else exp
        left_is_high = left.log_weight > right.log_weight
        maximum = where(left_is_high, left.log_weight, right.log_weight)
        nonempty = maximum != float("-inf")
        safe_maximum = where(nonempty, maximum, constant(0.0, self.dtype))
        left_weight = where(
            nonempty,
            exp_fn(left.log_weight - safe_maximum),
            constant(0.0, self.dtype),
        )
        right_weight = where(
            nonempty,
            exp_fn(right.log_weight - safe_maximum),
            constant(0.0, self.dtype),
        )
        fields: dict[str, TensorValue] = {"log_weight": maximum}
        for name in self.payload_fields:
            fields[name] = left_weight * left[name] + right_weight * right[name]
        return self.structure.construct(fields)

    def lower_fold(
        self,
        values: StructuredValue,
        *,
        fold_axes: tuple[str, ...],
        domain_valid: TensorValue | None = None,
    ) -> Any:
        if domain_valid is not None:
            return None
        self.validate(values, label="LSS values")
        exp_fn = exp2 if self.base2 else exp
        maximum = reduce_max(values.log_weight, fold_axes)
        nonempty = maximum != float("-inf")
        safe_maximum = where(nonempty, maximum, constant(0.0, self.dtype))
        weights = where(
            nonempty,
            exp_fn(values.log_weight - safe_maximum),
            full(values.log_weight.axes, 0.0, self.dtype),
        )
        fields: dict[str, TensorValue] = {"log_weight": maximum}
        for name in self.payload_fields:
            fields[name] = contract(weights, values[name], over=fold_axes)
        return self.structure.construct(fields)

    def lower_scan(
        self,
        values: StructuredValue,
        *,
        scan_axis: str,
        initial: StructuredValue,
        reverse: bool = False,
    ) -> ScanResult[Any]:
        self.validate(values, label="LSS scan values")
        self.validate(initial, label="LSS scan initial")
        src_axis, m_excl, _, weights = _triangular_log_weights(
            values.log_weight,
            scan_axis,
            reverse=reverse,
            base2=self.base2,
            dtype=self.dtype,
        )
        fields: dict[str, TensorValue] = {"log_weight": m_excl}
        for name in self.payload_fields:
            v_src = _rename_or_broadcast(values[name], scan_axis, src_axis)
            fields[name] = contract(weights, v_src, over=(src_axis,))
        tile_prefixes = self.structure.construct(fields)
        prefixes = (
            self.combine(tile_prefixes, initial)
            if reverse
            else self.combine(initial, tile_prefixes)
        )
        folded = self.lower_fold(values, fold_axes=(scan_axis,))
        final = (
            self.combine(folded, initial)
            if reverse
            else self.combine(initial, folded)
        )
        return ScanResult(prefixes=prefixes, final=final)


class LWSExecutionMonoid(Monoid[LWSExecutionState]):
    """Stable execution carrier for an LWS with one tensor payload."""

    commutative = True
    log_base = 2

    def __init__(
        self,
        value_axes: tuple[str, ...],
        dtype: str = "float32",
    ):
        self.dtype = dtype
        scalar = TensorField(dtype=dtype)
        self.value_field = TensorField(value_axes, dtype)
        self.structure = TensorStructure(
            {
                "maximum": scalar,
                "normalizer": scalar,
                "numerator": self.value_field,
            },
            record_type=LWSExecutionState,
        )

    def identity(self) -> LWSExecutionState:
        return LWSExecutionState(
            maximum=constant(float("-inf"), self.dtype),
            normalizer=constant(0.0, self.dtype),
            numerator=self.value_field.zeros(),
        )

    def combine(
        self, left: LWSExecutionState, right: LWSExecutionState
    ) -> LWSExecutionState:
        self.validate(left, label="left LWS execution carrier")
        self.validate(right, label="right LWS execution carrier")
        left_is_high = left.maximum > right.maximum
        maximum = where(left_is_high, left.maximum, right.maximum)
        valid = maximum > float("-inf")
        both_valid = (left.maximum > float("-inf")) & (right.maximum > float("-inf"))
        safe_diff = where(
            both_valid, left.maximum - right.maximum, constant(0.0, self.dtype)
        )
        lo_scale = where(
            both_valid,
            exp2(-abs(safe_diff)),
            constant(0.0, self.dtype),
        )
        hi_scale = where(
            valid, constant(1.0, self.dtype), constant(0.0, self.dtype)
        )

        normalizer = (
                where(left_is_high, left.normalizer, right.normalizer) * hi_scale
                + 
                where(left_is_high, right.normalizer, left.normalizer) * lo_scale
                )

        numerator = (
                where(left_is_high, left.numerator, right.numerator) * hi_scale
                + 
                where(left_is_high, right.numerator, left.numerator) * lo_scale
                )

        return LWSExecutionState(
            maximum=maximum,
            normalizer=normalizer,
            numerator=numerator,
        )

    def lower_fold(
        self,
        values: LWSExecutionState,
        *,
        fold_axes: tuple[str, ...],
        domain_valid: TensorValue | None = None,
    ) -> LWSExecutionState:
        """Fold an LWS execution tile without broadcasting validity over payload axes."""
        self.validate(values, label="LWS execution carriers")
        tile_max_source = (
            where(
                domain_valid,
                values.maximum,
                full(values.maximum.axes, float("-inf"), self.dtype),
            )
            if domain_valid is not None
            else values.maximum
        )
        maximum = reduce_max(tile_max_source, fold_axes)
        nonempty = maximum != float("-inf")
        safe_maximum = where(nonempty, maximum, constant(0.0, self.dtype))
        scale_valid = (
            where(nonempty, domain_valid, full(domain_valid.axes, False, "bool"))
            if domain_valid is not None
            else nonempty
        )
        scales = where(
            scale_valid,
            exp2(values.maximum - safe_maximum),
            full(values.maximum.axes, 0.0, self.dtype),
        )
        normalizer = reduce_sum(scales * values.normalizer, fold_axes)
        numerator = contract(scales, values.numerator, over=fold_axes)
        return LWSExecutionState(
            maximum=maximum,
            normalizer=normalizer,
            numerator=numerator,
        )

    def lower_fold_accumulate(
        self,
        initial: LWSExecutionState,
        values: LWSExecutionState,
        *,
        fold_axes: tuple[str, ...],
        domain_valid: TensorValue | None = None,
    ) -> LWSExecutionState:
        """Update the stable carrier, accumulating the numerator in its contraction."""
        self.validate(initial, label="initial LWS execution carrier")
        self.validate(values, label="LWS execution tile")
        tile_max_source = (
            where(
                domain_valid,
                values.maximum,
                full(values.maximum.axes, float("-inf"), self.dtype),
            )
            if domain_valid is not None
            else values.maximum
        )
        tile_maximum = reduce_max(tile_max_source, fold_axes)
        maximum = where(
            initial.maximum > tile_maximum,
            initial.maximum,
            tile_maximum,
        )
        nonempty = maximum != float("-inf")
        safe_maximum = where(nonempty, maximum, constant(0.0, self.dtype))
        initial_scale = where(
            nonempty,
            exp2(initial.maximum - safe_maximum),
            constant(0.0, self.dtype),
        )
        scale_valid = (
            where(nonempty, domain_valid, full(domain_valid.axes, False, "bool"))
            if domain_valid is not None
            else nonempty
        )
        tile_scales = where(
            scale_valid,
            exp2(values.maximum - safe_maximum),
            full(values.maximum.axes, 0.0, self.dtype),
        )
        normalizer = initial_scale * initial.normalizer + reduce_sum(
            tile_scales * values.normalizer, fold_axes
        )
        numerator = contract_accumulate(
            initial_scale * initial.numerator,
            tile_scales,
            values.numerator,
            over=fold_axes,
        )
        return LWSExecutionState(
            maximum=maximum, normalizer=normalizer, numerator=numerator
        )

    def lower_scan(
        self,
        values: LWSExecutionState,
        *,
        scan_axis: str,
        initial: LWSExecutionState,
        reverse: bool = False,
    ) -> ScanResult[LWSExecutionState]:
        self.validate(values, label="LWS execution scan values")
        self.validate(initial, label="LWS execution scan initial")
        src_axis, m_excl, _, weights = _triangular_log_weights(
            values.maximum,
            scan_axis,
            reverse=reverse,
            base2=True,
            dtype=self.dtype,
        )
        norm_src = _rename_or_broadcast(values.normalizer, scan_axis, src_axis)
        num_src = _rename_or_broadcast(values.numerator, scan_axis, src_axis)
        tile_prefixes = LWSExecutionState(
            maximum=m_excl,
            normalizer=reduce_sum(weights * norm_src, (src_axis,)),
            numerator=contract(weights, num_src, over=(src_axis,)),
        )
        prefixes = (
            self.combine(tile_prefixes, initial)
            if reverse
            else self.combine(initial, tile_prefixes)
        )
        folded = self.lower_fold(values, fold_axes=(scan_axis,))
        final = (
            self.combine(folded, initial)
            if reverse
            else self.combine(initial, folded)
        )
        return ScanResult(prefixes=prefixes, final=final)


class LogWeightedSum(
    FoldAlgebra[LWSFactor, LWSExecutionState, LWSAccumulator]
):
    """Stable log-weighted summation over one tensor payload."""

    finalize_context = FinalizeContext.NONE

    def __init__(
        self,
        value_axes: tuple[str, ...] | None = None,
        dtype: str = "float32",
    ):
        self.dtype = dtype
        self.has_unbound_axes = value_axes is None
        resolved_axes = () if value_axes is None else value_axes
        scalar = TensorField(dtype=dtype)
        value = TensorField(resolved_axes, dtype)
        self.semantic = LogWeightedMonoid(
            {"value": value}, dtype, record_type=LWSFactor
        )
        self.execution = LWSExecutionMonoid(resolved_axes, dtype)
        self.accumulator = LogScaledSumMonoid(
            {"scalar": scalar, "value": value},
            dtype,
            record_type=LWSAccumulator,
            base2=True,
        )
        self.value_axes = resolved_axes

    def bind_axes(self, inner_axes: tuple[str, ...]) -> LogWeightedSum:
        if not self.has_unbound_axes:
            return self
        return LogWeightedSum(inner_axes, dtype=self.dtype)

    def to_execution(self, semantic: LWSFactor) -> LWSExecutionState:
        self.semantic.validate(semantic, label="LWS semantic factor")
        log_weight = semantic.log_weight
        return LWSExecutionState(
            maximum=log_weight * math.log2(math.e),
            normalizer=full(log_weight.axes, 1.0, log_weight.dtype),
            numerator=semantic.value,
        )

    def to_semantic(self, execution: LWSExecutionState) -> LWSFactor:
        self.execution.validate(execution, label="LWS execution carrier")
        return LWSFactor(
            log_weight=math.log(2.0)
            * (
                execution.maximum
                + log2(
                    where(
                        execution.normalizer > 0.0,
                        execution.normalizer,
                        constant(1.0, execution.normalizer.dtype),
                    )
                )
            ),
            value=where(
                execution.normalizer > 0.0,
                execution.numerator
                / where(
                    execution.normalizer > 0.0,
                    execution.normalizer,
                    constant(1.0, execution.normalizer.dtype),
                ),
                full(execution.numerator.axes, 0.0, execution.numerator.dtype),
            ),
        )

    def embed(
        self,
        execution: LWSExecutionState,
        semantic_cotangent: LWSFactor,
    ) -> LWSAccumulator:
        self.execution.validate(execution, label="LWS execution carrier")
        self.semantic.validate(semantic_cotangent, label="LWS semantic cotangent")
        nonempty = execution.normalizer > 0.0
        safe_normalizer = where(
            nonempty,
            execution.normalizer,
            constant(1.0, execution.normalizer.dtype),
        )
        log2_total = execution.maximum + log2(safe_normalizer)
        result_value = where(
            nonempty,
            execution.numerator / safe_normalizer,
            full(execution.numerator.axes, 0.0, execution.numerator.dtype),
        )
        return LWSAccumulator(
            log_weight=-log2_total,
            scalar=semantic_cotangent.log_weight
            - contract(
                semantic_cotangent.value,
                result_value,
                over=self.value_axes,
            ),
            value=semantic_cotangent.value,
        )

    def finalize(
        self,
        factor: LWSFactor,
        accumulator: LWSAccumulator,
        *,
        prefix: LWSExecutionState | None = None,
    ) -> LWSFactor:
        del prefix
        self.semantic.validate(factor, label="LWS local factor")
        self.accumulator.validate(accumulator, label="LWS accumulator")
        scale = exp2(factor.log_weight * math.log2(math.e) + accumulator.log_weight)
        return LWSFactor(
            log_weight=scale
            * (
                accumulator.scalar
                + contract(
                    accumulator.value,
                    factor.value,
                    over=self.value_axes,
                )
            ),
            value=scale * accumulator.value,
        )


__all__ = [
    "LWSAccumulator",
    "LWSExecutionMonoid",
    "LWSExecutionState",
    "LWSFactor",
    "LogScaledSumMonoid",
    "LogWeightedMonoid",
    "LogWeightedSum",
]
