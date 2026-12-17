"""Numerically stable log-sum-exp fold algebra."""

from __future__ import annotations

import math

from .add import ScalarRecord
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
from .lws import LogScaledSumMonoid, _rename_or_broadcast, _triangular_log_weights
from ..ir import (
    TensorValue,
    constant,
    exp,
    exp2,
    full,
    log,
    log2,
    reduce_max,
    reduce_sum,
    where,
)

_LOG2E = math.log2(math.e)
_LN2 = math.log(2.0)


@record
class LSEExecutionState(StructuredValue):
    maximum: TensorValue
    normalizer: TensorValue


class LogAddExpMonoid(Monoid[ScalarRecord]):
    commutative = True

    def __init__(self, dtype: str = "float32"):
        self.dtype = dtype
        self.structure = TensorStructure(
            {"value": TensorField(dtype=dtype)}, record_type=ScalarRecord
        )

    def identity(self) -> ScalarRecord:
        return ScalarRecord(value=constant(float("-inf"), self.dtype))

    def combine(self, left: ScalarRecord, right: ScalarRecord) -> ScalarRecord:
        self.validate(left, label="left logaddexp value")
        self.validate(right, label="right logaddexp value")
        maximum = where(left.value > right.value, left.value, right.value)
        nonempty = maximum != float("-inf")
        safe_maximum = where(nonempty, maximum, constant(0.0, self.dtype))
        normalizer = where(
            nonempty,
            exp(left.value - safe_maximum) + exp(right.value - safe_maximum),
            constant(1.0, self.dtype),
        )
        return ScalarRecord(
            value=where(
                nonempty,
                maximum + log(normalizer),
                constant(float("-inf"), self.dtype),
            )
        )

    def lower_fold(
        self,
        values: ScalarRecord,
        *,
        fold_axes: tuple[str, ...],
        domain_valid: TensorValue | None = None,
    ) -> ScalarRecord | None:
        if domain_valid is not None:
            return None
        self.validate(values, label="logaddexp values")
        maximum = reduce_max(values.value, fold_axes)
        nonempty = maximum != float("-inf")
        safe_maximum = where(nonempty, maximum, constant(0.0, self.dtype))
        normalizer = reduce_sum(
            where(
                nonempty,
                exp(values.value - safe_maximum),
                full(values.value.axes, 0.0, self.dtype),
            ),
            fold_axes,
        )
        return ScalarRecord(
            value=where(
                nonempty,
                maximum + log(normalizer),
                constant(float("-inf"), self.dtype),
            )
        )

    def lower_scan(
        self,
        values: ScalarRecord,
        *,
        scan_axis: str,
        initial: ScalarRecord,
        reverse: bool = False,
    ) -> ScanResult[ScalarRecord]:
        self.validate(values, label="logaddexp scan values")
        self.validate(initial, label="logaddexp scan initial")
        src_axis, m_excl, nonempty, weights = _triangular_log_weights(
            values.value,
            scan_axis,
            reverse=reverse,
            base2=False,
            dtype=self.dtype,
        )
        normalizer = reduce_sum(weights, (src_axis,))
        safe_normalizer = where(nonempty, normalizer, constant(1.0, self.dtype))
        tile_prefixes = ScalarRecord(
            value=where(
                nonempty,
                m_excl + log(safe_normalizer),
                constant(float("-inf"), self.dtype),
            )
        )
        prefixes = (
            self.combine(tile_prefixes, initial)
            if reverse
            else self.combine(initial, tile_prefixes)
        )
        folded = self.lower_fold(values, fold_axes=(scan_axis,))
        assert folded is not None
        final = (
            self.combine(folded, initial)
            if reverse
            else self.combine(initial, folded)
        )
        return ScanResult(prefixes=prefixes, final=final)


class LSEExecutionMonoid(Monoid[LSEExecutionState]):
    commutative = True

    def __init__(self, dtype: str = "float32"):
        self.dtype = dtype
        scalar = TensorField(dtype=dtype)
        self.structure = TensorStructure(
            {"maximum": scalar, "normalizer": scalar},
            record_type=LSEExecutionState,
        )

    def identity(self) -> LSEExecutionState:
        return LSEExecutionState(
            maximum=constant(float("-inf"), self.dtype),
            normalizer=constant(0.0, self.dtype),
        )

    def combine(
        self, left: LSEExecutionState, right: LSEExecutionState
    ) -> LSEExecutionState:
        self.validate(left, label="left LSE carrier")
        self.validate(right, label="right LSE carrier")
        maximum = where(left.maximum > right.maximum, left.maximum, right.maximum)
        nonempty = maximum != float("-inf")
        safe_maximum = where(nonempty, maximum, constant(0.0, self.dtype))
        return LSEExecutionState(
            maximum=maximum,
            normalizer=where(
                nonempty,
                exp2(left.maximum - safe_maximum),
                constant(0.0, self.dtype),
            )
            * left.normalizer
            + where(
                nonempty,
                exp2(right.maximum - safe_maximum),
                constant(0.0, self.dtype),
            )
            * right.normalizer,
        )

    def lower_fold(
        self,
        values: LSEExecutionState,
        *,
        fold_axes: tuple[str, ...],
        domain_valid: TensorValue | None = None,
    ) -> LSEExecutionState:
        self.validate(values, label="LSE execution carriers")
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
        return LSEExecutionState(maximum=maximum, normalizer=normalizer)

    def lower_fold_accumulate(
        self,
        initial: LSEExecutionState,
        values: LSEExecutionState,
        *,
        fold_axes: tuple[str, ...],
        domain_valid: TensorValue | None = None,
    ) -> LSEExecutionState:
        """Update the stable LSE carrier in a single exp2 pass over the tile."""
        self.validate(initial, label="initial LSE execution carrier")
        self.validate(values, label="LSE execution tile")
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
        return LSEExecutionState(maximum=maximum, normalizer=normalizer)

    def lower_scan(
        self,
        values: LSEExecutionState,
        *,
        scan_axis: str,
        initial: LSEExecutionState,
        reverse: bool = False,
    ) -> ScanResult[LSEExecutionState]:
        self.validate(values, label="LSE execution scan values")
        self.validate(initial, label="LSE execution scan initial")
        src_axis, m_excl, _, weights = _triangular_log_weights(
            values.maximum,
            scan_axis,
            reverse=reverse,
            base2=True,
            dtype=self.dtype,
        )
        norm_src = _rename_or_broadcast(values.normalizer, scan_axis, src_axis)
        tile_prefixes = LSEExecutionState(
            maximum=m_excl,
            normalizer=reduce_sum(weights * norm_src, (src_axis,)),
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


class LogSumExp(FoldAlgebra[ScalarRecord, LSEExecutionState, StructuredValue]):
    finalize_context = FinalizeContext.NONE

    def __init__(self, dtype: str = "float32"):
        scalar = TensorField(dtype=dtype)
        self.semantic = LogAddExpMonoid(dtype)
        self.execution = LSEExecutionMonoid(dtype)
        self.accumulator = LogScaledSumMonoid({"value": scalar}, dtype, base2=True)

    def to_execution(self, semantic: ScalarRecord) -> LSEExecutionState:
        self.semantic.validate(semantic, label="LSE semantic factor")
        value = semantic.value
        return LSEExecutionState(
            maximum=value * _LOG2E,
            normalizer=full(value.axes, 1.0, value.dtype),
        )

    def to_semantic(self, execution: LSEExecutionState) -> ScalarRecord:
        self.execution.validate(execution, label="LSE execution carrier")
        nonempty = execution.normalizer > 0.0
        safe_normalizer = where(
            nonempty,
            execution.normalizer,
            constant(1.0, execution.normalizer.dtype),
        )
        return ScalarRecord(
            value=where(
                nonempty,
                (execution.maximum + log2(safe_normalizer)) * _LN2,
                constant(float("-inf"), execution.maximum.dtype),
            )
        )

    def embed(
        self,
        execution: LSEExecutionState,
        semantic_cotangent: ScalarRecord,
    ) -> StructuredValue:
        self.execution.validate(execution, label="LSE execution carrier")
        self.semantic.validate(semantic_cotangent, label="LSE semantic cotangent")
        nonempty = execution.normalizer > 0.0
        safe_normalizer = where(
            nonempty,
            execution.normalizer,
            constant(1.0, execution.normalizer.dtype),
        )
        log2_total = where(
            nonempty,
            execution.maximum + log2(safe_normalizer),
            constant(float("-inf"), execution.maximum.dtype),
        )
        return StructuredValue(
            {
                "log_weight": -log2_total,
                "value": semantic_cotangent.value,
            }
        )

    def finalize(
        self,
        factor: ScalarRecord,
        accumulator: StructuredValue,
        *,
        prefix: LSEExecutionState | None = None,
    ) -> ScalarRecord:
        del prefix
        self.semantic.validate(factor, label="LSE semantic factor")
        self.accumulator.validate(accumulator, label="LSE accumulator")
        return ScalarRecord(
            value=exp2(factor.value * _LOG2E + accumulator.log_weight)
            * accumulator.value
        )


__all__ = ["LSEExecutionMonoid", "LSEExecutionState", "LogAddExpMonoid", "LogSumExp"]
