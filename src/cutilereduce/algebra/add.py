"""Additive monoid and its carrier-resolved fold algebra."""

from __future__ import annotations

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
from ..ir import TensorValue, reduce_sum, scan_sum


@record
class ScalarRecord(StructuredValue):
    value: TensorValue


class AddMonoid(Monoid[ScalarRecord]):
    commutative = True

    def __init__(self, inner_axes: tuple[str, ...] = (), dtype: str = "float32"):
        self.field = TensorField(inner_axes, dtype)
        self.structure = TensorStructure(
            {"value": self.field}, record_type=ScalarRecord
        )

    def identity(self) -> ScalarRecord:
        return ScalarRecord(value=self.field.zeros())

    def combine(self, left: ScalarRecord, right: ScalarRecord) -> ScalarRecord:
        self.validate(left, label="left additive value")
        self.validate(right, label="right additive value")
        return ScalarRecord(value=left.value + right.value)

    def lower_fold(
        self,
        values: ScalarRecord,
        *,
        fold_axes: tuple[str, ...],
        domain_valid: TensorValue | None = None,
    ) -> ScalarRecord | None:
        if domain_valid is not None:
            return None
        self.validate(values, label="additive values")
        return ScalarRecord(value=reduce_sum(values.value, fold_axes))

    def lower_scan(
        self,
        values: ScalarRecord,
        *,
        scan_axis: str,
        initial: ScalarRecord,
        reverse: bool = False,
    ) -> ScanResult[ScalarRecord]:
        self.validate(values, label="additive scan values")
        self.validate(initial, label="additive scan initial")
        prefixes = initial.value + scan_sum(
            values.value, over=scan_axis, exclusive=True, reverse=reverse
        )
        final = initial.value + reduce_sum(values.value, (scan_axis,))
        return ScanResult(
            prefixes=ScalarRecord(value=prefixes),
            final=ScalarRecord(value=final),
        )


class Add(FoldAlgebra[ScalarRecord, ScalarRecord, ScalarRecord]):
    finalize_context = FinalizeContext.NONE

    def __init__(
        self,
        inner_axes: tuple[str, ...] | None = None,
        dtype: str = "float32",
    ):
        self.dtype = dtype
        self.has_unbound_axes = inner_axes is None
        resolved_axes = () if inner_axes is None else inner_axes
        self.inner_axes = resolved_axes
        monoid = AddMonoid(resolved_axes, dtype)
        self.semantic = monoid
        self.execution = monoid
        self.accumulator = monoid

    def bind_axes(self, inner_axes: tuple[str, ...]) -> Add:
        if not self.has_unbound_axes:
            return self
        return Add(inner_axes, dtype=self.dtype)

    def to_execution(self, semantic: ScalarRecord) -> ScalarRecord:
        self.semantic.validate(semantic, label="add semantic factor")
        return semantic

    def to_semantic(self, execution: ScalarRecord) -> ScalarRecord:
        self.execution.validate(execution, label="add execution carrier")
        return execution

    def embed(
        self, execution: ScalarRecord, semantic_cotangent: ScalarRecord
    ) -> ScalarRecord:
        del execution
        self.semantic.validate(semantic_cotangent, label="add semantic cotangent")
        return semantic_cotangent

    def finalize(
        self,
        factor: ScalarRecord,
        accumulator: ScalarRecord,
        *,
        prefix: ScalarRecord | None = None,
    ) -> ScalarRecord:
        del factor, prefix
        self.accumulator.validate(accumulator, label="add accumulator")
        return accumulator


__all__ = ["Add", "AddMonoid", "ScalarRecord"]
