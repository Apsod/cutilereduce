"""Log-scale affine action on a log-weighted-sum payload."""

from __future__ import annotations

import math

from .add import Add, AddMonoid, ScalarRecord
from .base import (
    AlgebraValue,
    CompositeValue,
    ScanResult,
    StructuredValue,
    TensorField,
)
from .lws import (
    LWSExecutionMonoid,
    LWSExecutionState,
    LWSFactor,
    LogScaledSumMonoid,
    LogWeightedMonoid,
    LogWeightedSum,
)
from .product import ProductMonoid
from .semidirect import SemidirectProductAlgebra, SemidirectProductMonoid
from ..ir import (
    TensorValue,
    contract,
    current_builder,
    exp,
    full,
    log2,
    reduce_sum,
    scan_sum,
    where,
)


def _reweight_semantic(acting: AlgebraValue, payload: AlgebraValue) -> LWSFactor:
    return LWSFactor(
        log_weight=payload["log_weight"] + acting["value"],
        value=payload["value"],
    )


def _reweight_execution(
    acting: AlgebraValue, payload: AlgebraValue
) -> LWSExecutionState:
    return LWSExecutionState(
        maximum=payload["maximum"] + acting["value"],
        normalizer=payload["normalizer"],
        numerator=payload["numerator"],
    )


class AffineLWSMonoid(SemidirectProductMonoid):
    """``Add`` acting by log-weight shifts on an LWS payload."""

    def __init__(
        self, value_axes: tuple[str, ...] = (), dtype: str = "float32"
    ):
        super().__init__(
            AddMonoid(dtype=dtype),
            LogWeightedMonoid(
                {"value": TensorField(value_axes, dtype)},
                dtype,
                record_type=LWSFactor,
            ),
            action=_reweight_semantic,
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
        from .lowering import lower_fold

        self.validate(values, label="affine-LWS values")
        if len(fold_axes) != 1:
            raise ValueError("affine-LWS fold requires one ordered axis")
        fold_axis = fold_axes[0]
        scale = values["acting"]["value"]
        payload = values["payload"]
        suffix_scale = scan_sum(
            scale, over=fold_axis, exclusive=True, reverse=True
        )
        reweighted = LWSFactor(
            log_weight=payload["log_weight"] + suffix_scale,
            value=payload["value"],
        )
        return CompositeValue(
            {
                "acting": ScalarRecord(value=reduce_sum(scale, fold_axes)),
                "payload": lower_fold(
                    current_builder(), self.payload, reweighted, fold_axes=fold_axes
                ),
            }
        )

    def lower_scan(
        self,
        values: CompositeValue,
        *,
        scan_axis: str,
        initial: CompositeValue,
        reverse: bool = False,
    ) -> ScanResult[CompositeValue]:
        from .lowering import lower_scan

        self.validate(values, label="affine-LWS scan values")
        self.validate(initial, label="affine-LWS scan initial")
        ctx = current_builder()
        scale = values["acting"]["value"]
        payload = values["payload"]
        init_scale = initial["acting"]["value"]
        init_payload = initial["payload"]
        folded = self.lower_fold(values, fold_axes=(scan_axis,))
        assert folded is not None
        if not reverse:
            cs_excl = scan_sum(
                scale, over=scan_axis, exclusive=True, reverse=False
            )
            cs_incl = cs_excl + scale
            shifted_in = self.action(ScalarRecord(value=-cs_incl), payload)
            tile_scan = lower_scan(
                ctx,
                self.payload,
                shifted_in,
                scan_axis=scan_axis,
                initial=self.payload.identity(),
                reverse=False,
            )
            shifted_tile = self.action(
                ScalarRecord(value=cs_excl), tile_scan.prefixes
            )
            shifted_init = self.action(
                ScalarRecord(value=cs_excl), init_payload
            )
            prefixes = CompositeValue(
                {
                    "acting": ScalarRecord(value=init_scale + cs_excl),
                    "payload": self.payload.combine(shifted_init, shifted_tile),
                }
            )
            final = self.combine(initial, folded)
        else:
            suffix_s = scan_sum(
                scale, over=scan_axis, exclusive=True, reverse=True
            )
            shift = suffix_s + init_scale
            shifted_in = self.action(ScalarRecord(value=shift), payload)
            payload_scan = lower_scan(
                ctx,
                self.payload,
                shifted_in,
                scan_axis=scan_axis,
                initial=init_payload,
                reverse=True,
            )
            prefixes = CompositeValue(
                {
                    "acting": ScalarRecord(value=shift),
                    "payload": payload_scan.prefixes,
                }
            )
            final = self.combine(folded, initial)
        return ScanResult(prefixes=prefixes, final=final)


class AffineLWSExecutionMonoid(SemidirectProductMonoid):
    def __init__(
        self, value_axes: tuple[str, ...] = (), dtype: str = "float32"
    ):
        super().__init__(
            AddMonoid(dtype=dtype),
            LWSExecutionMonoid(value_axes, dtype),
            action=_reweight_execution,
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
        from .lowering import lower_fold

        self.validate(values, label="affine-LWS execution values")
        if len(fold_axes) != 1:
            raise ValueError("affine-LWS fold requires one ordered axis")
        fold_axis = fold_axes[0]
        scale = values["acting"]["value"]
        payload = values["payload"]
        suffix_scale = scan_sum(
            scale, over=fold_axis, exclusive=True, reverse=True
        )
        reweighted = LWSExecutionState(
            maximum=payload["maximum"] + suffix_scale,
            normalizer=payload["normalizer"],
            numerator=payload["numerator"],
        )
        return CompositeValue(
            {
                "acting": ScalarRecord(value=reduce_sum(scale, fold_axes)),
                "payload": lower_fold(
                    current_builder(), self.payload, reweighted, fold_axes=fold_axes
                ),
            }
        )

    def lower_scan(
        self,
        values: CompositeValue,
        *,
        scan_axis: str,
        initial: CompositeValue,
        reverse: bool = False,
    ) -> ScanResult[CompositeValue]:
        from .lowering import lower_scan

        self.validate(values, label="affine-LWS execution scan values")
        self.validate(initial, label="affine-LWS execution scan initial")
        ctx = current_builder()
        scale = values["acting"]["value"]
        payload = values["payload"]
        init_scale = initial["acting"]["value"]
        init_payload = initial["payload"]
        folded = self.lower_fold(values, fold_axes=(scan_axis,))
        assert folded is not None
        if not reverse:
            cs_excl = scan_sum(
                scale, over=scan_axis, exclusive=True, reverse=False
            )
            cs_incl = cs_excl + scale
            shifted_in = self.action(ScalarRecord(value=-cs_incl), payload)
            tile_scan = lower_scan(
                ctx,
                self.payload,
                shifted_in,
                scan_axis=scan_axis,
                initial=self.payload.identity(),
                reverse=False,
            )
            shifted_tile = self.action(
                ScalarRecord(value=cs_excl), tile_scan.prefixes
            )
            shifted_init = self.action(
                ScalarRecord(value=cs_excl), init_payload
            )
            prefixes = CompositeValue(
                {
                    "acting": ScalarRecord(value=init_scale + cs_excl),
                    "payload": self.payload.combine(shifted_init, shifted_tile),
                }
            )
            final = self.combine(initial, folded)
        else:
            suffix_s = scan_sum(
                scale, over=scan_axis, exclusive=True, reverse=True
            )
            shift = suffix_s + init_scale
            shifted_in = self.action(ScalarRecord(value=shift), payload)
            payload_scan = lower_scan(
                ctx,
                self.payload,
                shifted_in,
                scan_axis=scan_axis,
                initial=init_payload,
                reverse=True,
            )
            prefixes = CompositeValue(
                {
                    "acting": ScalarRecord(value=shift),
                    "payload": payload_scan.prefixes,
                }
            )
            final = self.combine(folded, initial)
        return ScanResult(prefixes=prefixes, final=final)


class AffineLWS(SemidirectProductAlgebra):
    """Log-scale affine action with LWS-style payload addition."""

    def __init__(
        self,
        value_axes: tuple[str, ...] | None = None,
        dtype: str = "float32",
    ):
        self.dtype = dtype
        self.has_unbound_axes = value_axes is None
        resolved_axes = () if value_axes is None else value_axes
        scale = Add((), dtype=dtype)
        payload = LogWeightedSum(resolved_axes, dtype)
        super().__init__(
            scale,
            payload,
            semantic_action=_reweight_semantic,
            execution_action=_reweight_execution,
        )
        self.semantic = AffineLWSMonoid(resolved_axes, dtype)
        self.execution = AffineLWSExecutionMonoid(resolved_axes, dtype)
        scalar = TensorField(dtype=dtype)
        vector = TensorField(resolved_axes, dtype)
        self.accumulator = ProductMonoid(
            {
                "acting": AddMonoid(dtype=dtype),
                "payload": LogScaledSumMonoid(
                    {"weight": scalar, "value": vector}, dtype
                ),
            }
        )
        self.value_axes = resolved_axes

    def bind_axes(self, inner_axes: tuple[str, ...]) -> AffineLWS:
        if not self.has_unbound_axes:
            return self
        return AffineLWS(inner_axes, dtype=self.dtype)

    def to_execution(self, semantic: CompositeValue) -> CompositeValue:
        """Use log2 coordinates consistently across the affine carrier."""
        self.semantic.validate(semantic, label="affine-LWS semantic value")
        return CompositeValue(
            {
                "acting": ScalarRecord(
                    value=semantic["acting"]["value"] * math.log2(math.e)
                ),
                "payload": self.payload.to_execution(semantic["payload"]),
            }
        )

    def to_semantic(self, execution: CompositeValue) -> CompositeValue:
        """Convert the affine shift and LWS payload back to natural logs."""
        self.execution.validate(execution, label="affine-LWS execution carrier")
        return CompositeValue(
            {
                "acting": ScalarRecord(
                    value=execution["acting"]["value"] * math.log(2.0)
                ),
                "payload": self.payload.to_semantic(execution["payload"]),
            }
        )

    def embed(
        self,
        execution: CompositeValue,
        semantic_cotangent: CompositeValue,
    ) -> CompositeValue:
        semantic = self.to_semantic(execution)
        self.semantic.validate(
            semantic_cotangent, label="affine-LWS semantic cotangent"
        )
        scale = semantic["acting"]["value"]
        payload = semantic["payload"]
        scale_cotangent = semantic_cotangent["acting"]["value"]
        payload_cotangent = semantic_cotangent["payload"]
        return CompositeValue(
            {
                "acting": ScalarRecord(value=scale_cotangent),
                "payload": StructuredValue(
                    {
                        "log_weight": scale - payload["log_weight"],
                        "weight": payload_cotangent["log_weight"]
                        - contract(
                            payload_cotangent["value"],
                            payload["value"],
                            over=self.value_axes,
                        ),
                        "value": payload_cotangent["value"],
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
            raise ValueError("affine-LWS finalize requires an E prefix")
        self.semantic.validate(factor, label="affine-LWS local factor")
        self.accumulator.validate(accumulator, label="affine-LWS accumulator")
        prefix_scale = prefix["acting"]["value"] * math.log(2.0)
        prefix_execution_payload = prefix["payload"]
        prefix_normalizer = prefix_execution_payload["normalizer"]
        has_prefix_payload = prefix_normalizer > 0.0
        safe_prefix_normalizer = where(
            has_prefix_payload,
            prefix_normalizer,
            full(prefix_normalizer.axes, 1.0, prefix_normalizer.dtype),
        )
        prefix_payload = LWSFactor(
            log_weight=math.log(2.0)
            * (
                prefix_execution_payload["maximum"]
                + log2(safe_prefix_normalizer)
            ),
            value=prefix_execution_payload["numerator"] / safe_prefix_normalizer,
        )
        local_scale = factor["acting"]["value"]
        local_payload = factor["payload"]
        accumulated_scale = accumulator["acting"]["value"]
        accumulated_payload = accumulator["payload"]

        prefix_inner = accumulated_payload["weight"] + contract(
            accumulated_payload["value"],
            prefix_payload.value,
            over=self.value_axes,
        )
        local_inner = accumulated_payload["weight"] + contract(
            accumulated_payload["value"],
            local_payload["value"],
            over=self.value_axes,
        )
        prefix_scale_factor = exp(
            accumulated_payload["log_weight"]
            - prefix_scale
            + prefix_payload.log_weight
        )
        local_scale_factor = exp(
            accumulated_payload["log_weight"]
            - prefix_scale
            - local_scale
            + local_payload["log_weight"]
        )
        return CompositeValue(
            {
                "acting": ScalarRecord(
                    value=accumulated_scale + prefix_scale_factor * prefix_inner
                ),
                "payload": LWSFactor(
                    log_weight=local_scale_factor * local_inner,
                    value=local_scale_factor * accumulated_payload["value"],
                ),
            }
        )


__all__ = [
    "AffineLWS",
    "AffineLWSExecutionMonoid",
    "AffineLWSMonoid",
]
