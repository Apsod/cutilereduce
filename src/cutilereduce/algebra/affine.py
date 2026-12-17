"""Log-scale affine fold algebra, a concrete semidirect-product instance."""

from __future__ import annotations

from .add import Add, AddMonoid, ScalarRecord
from .base import (
    AlgebraValue,
    CompositeValue,
    StructuredValue,
    TensorField,
)
from .lws import LogWeightedMonoid
from .product import ProductMonoid
from .semidirect import SemidirectProductAlgebra, SemidirectProductMonoid
from ..ir import TensorValue, exp, reduce_sum, scan_sum


def _scale_payload(acting: AlgebraValue, value: AlgebraValue) -> ScalarRecord:
    return ScalarRecord(value=exp(acting["value"]) * value["value"])


class AffineMonoid(SemidirectProductMonoid):
    def __init__(
        self, payload_axes: tuple[str, ...] = (), dtype: str = "float32"
    ):
        super().__init__(
            AddMonoid(dtype=dtype),
            AddMonoid(payload_axes, dtype),
            action=_scale_payload,
        )

    def lower_fold(
        self,
        values: CompositeValue,
        *,
        fold_axes: tuple[str, ...],
        domain_valid: TensorValue | None = None,
    ) -> CompositeValue | None:
        if domain_valid is not None:
            return None
        self.validate(values, label="affine values")
        if len(fold_axes) != 1:
            raise ValueError("log-scale affine fold requires one ordered axis")
        fold_axis = fold_axes[0]
        scale = values["acting"]["value"]
        payload = values["payload"]["value"]
        suffix_scale = scan_sum(
            scale, over=fold_axis, exclusive=True, reverse=True
        )
        return CompositeValue(
            {
                "acting": ScalarRecord(value=reduce_sum(scale, fold_axes)),
                "payload": ScalarRecord(
                    value=reduce_sum(exp(suffix_scale) * payload, fold_axes)
                ),
            }
        )


class LogScaleAffine(SemidirectProductAlgebra):
    """Affine maps ``x -> exp(scale) * x + payload`` under composition."""

    def __init__(
        self,
        payload_axes: tuple[str, ...] | None = None,
        dtype: str = "float32",
    ):
        self.dtype = dtype
        self.has_unbound_axes = payload_axes is None
        resolved_axes = () if payload_axes is None else payload_axes
        scale = Add((), dtype=dtype)
        payload = Add(resolved_axes, dtype=dtype)
        super().__init__(scale, payload, semantic_action=_scale_payload)
        affine = AffineMonoid(resolved_axes, dtype)
        self.semantic = affine
        self.execution = affine
        self.accumulator = ProductMonoid(
            {
                "acting": AddMonoid(dtype=dtype),
                "payload": LogWeightedMonoid(
                    {"value": TensorField(resolved_axes, dtype)}, dtype
                ),
            }
        )
        self.payload_axes = resolved_axes

    def bind_axes(self, inner_axes: tuple[str, ...]) -> LogScaleAffine:
        if not self.has_unbound_axes:
            return self
        return LogScaleAffine(inner_axes, dtype=self.dtype)

    def embed(
        self,
        execution: CompositeValue,
        semantic_cotangent: CompositeValue,
    ) -> CompositeValue:
        self.execution.validate(execution, label="affine execution carrier")
        self.semantic.validate(
            semantic_cotangent, label="affine semantic cotangent"
        )
        return CompositeValue(
            {
                "acting": ScalarRecord(
                    value=semantic_cotangent["acting"]["value"]
                ),
                "payload": StructuredValue(
                    {
                        "log_weight": execution["acting"]["value"],
                        "value": semantic_cotangent["payload"]["value"],
                    }
                ),
            }
        )

    def finalize(
        self,
        factor: CompositeValue,
        accumulator: CompositeValue,
        *,
        prefix: CompositeValue | None = None,
    ) -> CompositeValue:
        if prefix is None:
            raise ValueError("log-scale affine finalize requires an E prefix")
        self.semantic.validate(factor, label="affine local factor")
        self.accumulator.validate(accumulator, label="affine accumulator")
        self.execution.validate(prefix, label="affine execution prefix")
        local_scale = factor["acting"]["value"]
        prefix_scale = prefix["acting"]["value"]
        prefix_payload = prefix["payload"]["value"]
        accumulated_scale = accumulator["acting"]["value"]
        accumulated_payload = accumulator["payload"]
        suffix_scale = accumulated_payload["log_weight"] - prefix_scale
        relative_payload = exp(suffix_scale) * accumulated_payload["value"]
        local_payload_cotangent = (
            exp(suffix_scale - local_scale) * accumulated_payload["value"]
        )
        scale_from_payload = prefix_payload * relative_payload
        if self.payload_axes:
            scale_from_payload = reduce_sum(
                scale_from_payload, self.payload_axes
            )
        return CompositeValue(
            {
                "acting": ScalarRecord(
                    value=accumulated_scale + scale_from_payload
                ),
                "payload": ScalarRecord(value=local_payload_cotangent),
            }
        )


Affine = LogScaleAffine


__all__ = ["Affine", "AffineMonoid", "LogScaleAffine"]
