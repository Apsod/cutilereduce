"""Log-polar complex product fold algebra with a uint32 modular-angle execution carrier."""

from __future__ import annotations

import math
import struct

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
    cast,
    constant,
    floor,
    full,
    reduce_sum,
    scan_sum,
    where,
)

_TWO_PI = 2.0 * math.pi
_INV_TWO_PI = 1.0 / _TWO_PI
# Double-single FP32 split of 1/(2*pi): eliminates systematic O(R) float32
# constant bias when quantizing float32 radians into 32-bit modular turns.
_INV_TWO_PI_HI = struct.unpack("f", struct.pack("f", _INV_TWO_PI))[0]
_INV_TWO_PI_LO = struct.unpack("f", struct.pack("f", _INV_TWO_PI - _INV_TWO_PI_HI))[0]
_U32_MOD_F = float(1 << 32)
_U32_HALF = 1 << 31
_U32_TO_RAD = _TWO_PI / _U32_MOD_F


def _wrap_angle(angle: TensorValue) -> TensorValue:
    """Wrap radians into [-pi, pi) without rounding error when already in range."""
    turns = angle * _INV_TWO_PI
    return angle - _TWO_PI * floor(turns + 0.5)


def _turns_to_u32(turns: TensorValue) -> TensorValue:
    """Convert turns (in any range) to modular uint32 with round-to-nearest near 0."""
    wrapped = turns - floor(turns + 0.5)
    is_neg = wrapped < 0.0
    mag_u = cast(where(is_neg, -wrapped, wrapped) * _U32_MOD_F + 0.5, "uint32")
    zero_u = constant(0, "uint32")
    return where(is_neg, zero_u - mag_u, mag_u)


def _angle_to_u32(angle: TensorValue) -> TensorValue:
    """Quantize radians into modular uint32 turns with sign-symmetric precision near 0."""
    if angle.dtype == "float32":
        return _turns_to_u32(angle * _INV_TWO_PI_HI) + _turns_to_u32(
            angle * _INV_TWO_PI_LO
        )
    return _turns_to_u32(angle * _INV_TWO_PI)


def _u32_to_angle(angle_u32: TensorValue, dtype: str) -> TensorValue:
    """Decode modular uint32 turns into [-pi, pi) preserving full float precision near 0."""
    zero_u = constant(0, "uint32")
    half_u = constant(_U32_HALF, "uint32")
    is_neg = angle_u32 >= half_u
    mag_u = where(is_neg, zero_u - angle_u32, angle_u32)
    mag_f = cast(mag_u, dtype)
    signed_f = where(is_neg, -mag_f, mag_f)
    return signed_f * _U32_TO_RAD


@record
class LogPolarValue(StructuredValue):
    """Semantic log-polar complex number ``exp(log_mag + i * angle)``."""

    log_mag: TensorValue
    angle: TensorValue


@record
class LogPolarExecutionState(StructuredValue):
    """Execution carrier using float ``log_mag`` and wrapping ``uint32`` modular angle."""

    log_mag: TensorValue
    angle: TensorValue


class LogPolarMonoid(Monoid[LogPolarValue]):
    """Commutative monoid for log-polar complex multiplication in radians."""

    commutative = True

    def __init__(self, inner_axes: tuple[str, ...] = (), dtype: str = "float32"):
        self.inner_axes = inner_axes
        self.dtype = dtype
        self.field = TensorField(inner_axes, dtype)
        self.structure = TensorStructure(
            {"log_mag": self.field, "angle": self.field},
            record_type=LogPolarValue,
        )

    def identity(self) -> LogPolarValue:
        return LogPolarValue(log_mag=self.field.zeros(), angle=self.field.zeros())

    def combine(self, left: LogPolarValue, right: LogPolarValue) -> LogPolarValue:
        self.validate(left, label="left log-polar value")
        self.validate(right, label="right log-polar value")
        return LogPolarValue(
            log_mag=left.log_mag + right.log_mag,
            angle=_wrap_angle(left.angle + right.angle),
        )

    def lower_fold(
        self,
        values: LogPolarValue,
        *,
        fold_axes: tuple[str, ...],
        domain_valid: TensorValue | None = None,
    ) -> LogPolarValue:
        self.validate(values, label="log-polar values")
        if domain_valid is not None:
            log_mag_src = where(
                domain_valid,
                values.log_mag,
                full(values.log_mag.axes, 0.0, self.dtype),
            )
            angle_src = where(
                domain_valid,
                values.angle,
                full(values.angle.axes, 0.0, self.dtype),
            )
        else:
            log_mag_src = values.log_mag
            angle_src = values.angle
        return LogPolarValue(
            log_mag=reduce_sum(log_mag_src, fold_axes),
            angle=_wrap_angle(reduce_sum(angle_src, fold_axes)),
        )


class LogPolarExecutionMonoid(Monoid[LogPolarExecutionState]):
    """Commutative additive execution monoid with wrapping uint32 angle."""

    commutative = True

    def __init__(self, inner_axes: tuple[str, ...] = (), dtype: str = "float32"):
        self.inner_axes = inner_axes
        self.dtype = dtype
        self.log_mag_field = TensorField(inner_axes, dtype)
        self.angle_field = TensorField(inner_axes, "uint32")
        self.structure = TensorStructure(
            {"log_mag": self.log_mag_field, "angle": self.angle_field},
            record_type=LogPolarExecutionState,
        )

    def identity(self) -> LogPolarExecutionState:
        return LogPolarExecutionState(
            log_mag=self.log_mag_field.zeros(),
            angle=self.angle_field.zeros(),
        )

    def combine(
        self, left: LogPolarExecutionState, right: LogPolarExecutionState
    ) -> LogPolarExecutionState:
        self.validate(left, label="left log-polar execution state")
        self.validate(right, label="right log-polar execution state")
        return LogPolarExecutionState(
            log_mag=left.log_mag + right.log_mag,
            angle=left.angle + right.angle,
        )

    def lower_fold(
        self,
        values: LogPolarExecutionState,
        *,
        fold_axes: tuple[str, ...],
        domain_valid: TensorValue | None = None,
    ) -> LogPolarExecutionState:
        self.validate(values, label="log-polar execution values")
        if domain_valid is not None:
            log_mag_src = where(
                domain_valid,
                values.log_mag,
                full(values.log_mag.axes, 0.0, self.dtype),
            )
            angle_src = where(
                domain_valid,
                values.angle,
                full(values.angle.axes, 0, "uint32"),
            )
        else:
            log_mag_src = values.log_mag
            angle_src = values.angle
        return LogPolarExecutionState(
            log_mag=reduce_sum(log_mag_src, fold_axes),
            angle=reduce_sum(angle_src, fold_axes),
        )

    def lower_fold_accumulate(
        self,
        initial: LogPolarExecutionState,
        values: LogPolarExecutionState,
        *,
        fold_axes: tuple[str, ...],
        domain_valid: TensorValue | None = None,
    ) -> LogPolarExecutionState:
        self.validate(initial, label="initial log-polar execution state")
        tile = self.lower_fold(values, fold_axes=fold_axes, domain_valid=domain_valid)
        return LogPolarExecutionState(
            log_mag=initial.log_mag + tile.log_mag,
            angle=initial.angle + tile.angle,
        )

    def lower_scan(
        self,
        values: LogPolarExecutionState,
        *,
        scan_axis: str,
        initial: LogPolarExecutionState,
        reverse: bool = False,
    ) -> ScanResult[LogPolarExecutionState]:
        self.validate(values, label="log-polar execution scan values")
        self.validate(initial, label="log-polar execution scan initial")
        prefixes = LogPolarExecutionState(
            log_mag=initial.log_mag
            + scan_sum(
                values.log_mag, over=scan_axis, exclusive=True, reverse=reverse
            ),
            angle=initial.angle
            + scan_sum(
                values.angle, over=scan_axis, exclusive=True, reverse=reverse
            ),
        )
        final = LogPolarExecutionState(
            log_mag=initial.log_mag + reduce_sum(values.log_mag, (scan_axis,)),
            angle=initial.angle + reduce_sum(values.angle, (scan_axis,)),
        )
        return ScanResult(prefixes=prefixes, final=final)


class LogPolarAccumulatorMonoid(Monoid[LogPolarValue]):
    """Componentwise additive accumulator for log-polar cotangents."""

    commutative = True

    def __init__(self, inner_axes: tuple[str, ...] = (), dtype: str = "float32"):
        self.inner_axes = inner_axes
        self.dtype = dtype
        self.field = TensorField(inner_axes, dtype)
        self.structure = TensorStructure(
            {"log_mag": self.field, "angle": self.field},
            record_type=LogPolarValue,
        )

    def identity(self) -> LogPolarValue:
        return LogPolarValue(log_mag=self.field.zeros(), angle=self.field.zeros())

    def combine(self, left: LogPolarValue, right: LogPolarValue) -> LogPolarValue:
        self.validate(left, label="left log-polar accumulator")
        self.validate(right, label="right log-polar accumulator")
        return LogPolarValue(
            log_mag=left.log_mag + right.log_mag,
            angle=left.angle + right.angle,
        )

    def lower_scan(
        self,
        values: LogPolarValue,
        *,
        scan_axis: str,
        initial: LogPolarValue,
        reverse: bool = False,
    ) -> ScanResult[LogPolarValue]:
        self.validate(values, label="log-polar accumulator scan values")
        self.validate(initial, label="log-polar accumulator scan initial")
        prefixes = LogPolarValue(
            log_mag=initial.log_mag
            + scan_sum(
                values.log_mag, over=scan_axis, exclusive=True, reverse=reverse
            ),
            angle=initial.angle
            + scan_sum(
                values.angle, over=scan_axis, exclusive=True, reverse=reverse
            ),
        )
        final = LogPolarValue(
            log_mag=initial.log_mag + reduce_sum(values.log_mag, (scan_axis,)),
            angle=initial.angle + reduce_sum(values.angle, (scan_axis,)),
        )
        return ScanResult(prefixes=prefixes, final=final)


class LogPolarComplexProduct(
    FoldAlgebra[LogPolarValue, LogPolarExecutionState, LogPolarValue]
):
    """Non-zero complex product in log-polar form with a uint32 modular-angle carrier."""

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
        self.semantic = LogPolarMonoid(resolved_axes, dtype)
        self.execution = LogPolarExecutionMonoid(resolved_axes, dtype)
        self.accumulator = LogPolarAccumulatorMonoid(resolved_axes, dtype)

    def bind_axes(self, inner_axes: tuple[str, ...]) -> LogPolarComplexProduct:
        if not self.has_unbound_axes:
            return self
        return LogPolarComplexProduct(inner_axes, dtype=self.dtype)

    def to_execution(self, semantic: LogPolarValue) -> LogPolarExecutionState:
        self.semantic.validate(semantic, label="log-polar semantic factor")
        return LogPolarExecutionState(
            log_mag=semantic.log_mag,
            angle=_angle_to_u32(semantic.angle),
        )

    def to_semantic(self, execution: LogPolarExecutionState) -> LogPolarValue:
        self.execution.validate(execution, label="log-polar execution carrier")
        return LogPolarValue(
            log_mag=execution.log_mag,
            angle=_u32_to_angle(execution.angle, self.dtype),
        )

    def embed(
        self,
        execution: LogPolarExecutionState,
        semantic_cotangent: LogPolarValue,
    ) -> LogPolarValue:
        del execution
        self.semantic.validate(semantic_cotangent, label="log-polar semantic cotangent")
        return semantic_cotangent

    def finalize(
        self,
        factor: LogPolarValue,
        accumulator: LogPolarValue,
        *,
        prefix: LogPolarExecutionState | None = None,
    ) -> LogPolarValue:
        del factor, prefix
        self.accumulator.validate(accumulator, label="log-polar accumulator")
        return accumulator


__all__ = [
    "LogPolarAccumulatorMonoid",
    "LogPolarComplexProduct",
    "LogPolarExecutionMonoid",
    "LogPolarExecutionState",
    "LogPolarMonoid",
    "LogPolarValue",
]
