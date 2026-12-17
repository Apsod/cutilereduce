"""A small, target-independent tensor IR with named logical axes."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any
import math

from cutilereduce.ir.ops import (
    COMPARISONS,
    ELEMENTWISE_OPS,
    FLOAT_DTYPES,
    INTEGER_DTYPES,
    REDUCTIONS,
    SCANS,
    validate_elementwise,
)


_BUILDER_STACK: ContextVar[tuple[TensorBuilder, ...]] = ContextVar(
    "cutilereduce_builder_stack", default=()
)


@contextmanager
def trace_scope(builder: TensorBuilder) -> Iterator[TensorBuilder]:
    """Bind ``builder`` as the active scoped TensorBuilder (re-entrant)."""
    token = _BUILDER_STACK.set((*_BUILDER_STACK.get(), builder))
    try:
        yield builder
    finally:
        _BUILDER_STACK.reset(token)


def current_builder() -> TensorBuilder:
    """Return the innermost active scoped TensorBuilder for nullary ops."""
    stack = _BUILDER_STACK.get()
    if not stack:
        raise RuntimeError(
            "no active trace_scope; pass ctx explicitly or enter `with trace_scope(ctx):`"
        )
    return stack[-1]


def _resolve_builder(*operands: object) -> TensorBuilder:
    """Derive the owning TensorBuilder from TensorValue operands or active scope."""
    builders: list[TensorBuilder] = []
    for operand in operands:
        if isinstance(operand, TensorValue) and all(
            operand.builder is not existing for existing in builders
        ):
            builders.append(operand.builder)
    if len(builders) > 1:
        raise ValueError("cannot mix values from different tensor programs")
    if builders:
        builder = builders[0]
        stack = _BUILDER_STACK.get()
        if stack and builder in stack[:-1] and stack[-1] is not builder:
            raise ValueError(
                "cannot use value from outer trace_scope inside nested trace_scope"
            )
        return builder
    return current_builder()


def _normalize_axes(over: str | tuple[str, ...]) -> tuple[str, ...]:
    return (over,) if isinstance(over, str) else tuple(over)


@dataclass(frozen=True)
class ContractionAxes:
    """Axis partition used to select a contraction implementation."""

    batch: tuple[str, ...]
    lhs_free: tuple[str, ...]
    rhs_free: tuple[str, ...]
    reduce: tuple[str, ...]

    @property
    def kind(self) -> str:
        if not self.lhs_free and not self.rhs_free:
            return "batched_dot" if self.batch else "dot"
        if self.lhs_free and self.rhs_free:
            return "batched_gemm" if self.batch else "gemm"
        return "batched_gemv" if self.batch else "gemv"


@dataclass(frozen=True)
class ContractionPrecision:
    """Numerical contract for a contraction, independent of its realization.

    ``operand_dtype`` describes the representation supplied to the multiply.
    ``accumulator_dtype`` describes the reduction accumulator and result.  A
    realization may narrow operands only when ``allow_operand_rounding`` is
    explicit; this is needed, for example, for the FP32 softmax weights in a
    BF16 tensor-core weighted-value contraction.
    """

    operand_dtype: str | None = None
    accumulator_dtype: str | None = None
    allow_operand_rounding: bool = False

    def __post_init__(self) -> None:
        floating = {"float16", "bfloat16", "float32", "float64"}
        for name, dtype in (
            ("operand_dtype", self.operand_dtype),
            ("accumulator_dtype", self.accumulator_dtype),
        ):
            if dtype is not None and dtype not in floating:
                raise ValueError(f"{name} must be a floating-point dtype, got {dtype!r}")


@dataclass(frozen=True)
class TensorNode:
    id: int
    op: str
    inputs: tuple[int, ...]
    axes: tuple[str, ...]
    dtype: str
    attributes: tuple[tuple[str, Any], ...] = ()

    def attribute(self, name: str) -> Any:
        return dict(self.attributes)[name]

    @property
    def materialized(self) -> bool:
        return self.op in {"input", "materialize"}


def resolve_axis_aliases[T](
    axis_aliases: tuple[tuple[str, str], ...],
    mapping: Mapping[str, T],
) -> dict[str, T]:
    """Return a copy of ``mapping`` with aliased axes resolved to their root entries."""
    resolved = dict(mapping)
    if not axis_aliases:
        return resolved
    alias_map = dict(axis_aliases)
    for alias in alias_map:
        if alias in resolved:
            continue
        root = alias_map[alias]
        while root in alias_map and root not in resolved:
            root = alias_map[root]
        if root in resolved:
            resolved[alias] = resolved[root]
    return resolved


@dataclass(frozen=True)
class TensorProgram:
    """A topologically ordered tensor program with explicit output stores."""

    axes: tuple[str, ...]
    nodes: tuple[TensorNode, ...]
    outputs: tuple[tuple[str, int], ...]
    axis_aliases: tuple[tuple[str, str], ...] = ()

    def node(self, node_id: int) -> TensorNode:
        return self.nodes[node_id]

    def output_node(self, name: str) -> TensorNode:
        output_id = dict(self.outputs)[name]
        return self.node(output_id)

    @property
    def contractions(self) -> tuple[TensorNode, ...]:
        return tuple(
            node
            for node in self.nodes
            if node.op in {"contract", "contract_accumulate"}
        )

    @property
    def reductions(self) -> tuple[TensorNode, ...]:
        return tuple(node for node in self.nodes if node.op.startswith("reduce_"))

    @property
    def scans(self) -> tuple[TensorNode, ...]:
        return tuple(node for node in self.nodes if node.op.startswith("scan_"))

    @property
    def materializations(self) -> tuple[TensorNode, ...]:
        return tuple(node for node in self.nodes if node.materialized)

    def format(self) -> str:
        lines = []
        regions: list[TensorProgram] = []
        output_names = {node_id: name for name, node_id in self.outputs}
        for node in self.nodes:
            inputs = ", ".join(f"%{value}" for value in node.inputs)
            formatted_attrs = []
            for key, value in node.attributes:
                if isinstance(value, TensorProgram):
                    if value not in regions:
                        regions.append(value)
                    formatted_attrs.append(f"{key}=@region{regions.index(value)}")
                else:
                    formatted_attrs.append(f"{key}={value!r}")
            attrs = ", ".join(formatted_attrs)
            details = ", ".join(value for value in (inputs, attrs) if value)
            suffix = f" -> {output_names[node.id]}" if node.id in output_names else ""
            lines.append(
                f"%{node.id} = {node.op}({details}) : "
                f"tensor[{', '.join(node.axes)}; {node.dtype}]{suffix}"
            )
        for index, region in enumerate(regions):
            lines.append(f"region @region{index} {{")
            lines.extend(f"  {line}" for line in region.format().splitlines())
            lines.append("}")
        return "\n".join(lines)


@dataclass(frozen=True)
class TensorSignature:
    """The symbolic type of one tensor region argument or result."""

    axes: tuple[str, ...]
    dtype: str = "float32"


@dataclass(frozen=True)
class TensorRegion:
    """A closed symbolic computation with formal arguments and SSA yields.

    Unlike a :class:`TensorProgram`, a region does not imply loads or stores at
    its boundary.  Planning decides where its formal arguments live and where
    its yielded values are materialized.
    """

    axes: tuple[str, ...]
    nodes: tuple[TensorNode, ...]
    arguments: tuple[tuple[str, int], ...]
    results: tuple[tuple[str, int], ...]
    axis_aliases: tuple[tuple[str, str], ...] = ()

    @property
    def outputs(self) -> tuple[tuple[str, int], ...]:
        """Compatibility alias for code inspecting named results."""
        return self.results

    @property
    def materializations(self) -> tuple[TensorNode, ...]:
        return tuple(node for node in self.nodes if node.op == "materialize")

    def as_program(self) -> TensorProgram:
        """View the region as IR without introducing materialization nodes."""
        return TensorProgram(
            self.axes, self.nodes, self.results, axis_aliases=self.axis_aliases
        )

    def format(self) -> str:
        argument_ids = {node_id for _, node_id in self.arguments}
        argument_lines = []
        for name, node_id in self.arguments:
            node = self.nodes[node_id]
            argument_lines.append(
                f"  %{node_id} {name}: tensor[{', '.join(node.axes)}; {node.dtype}]"
            )

        lines = ["region("]
        lines.extend(
            f"{line}{',' if index + 1 < len(argument_lines) else ''}"
            for index, line in enumerate(argument_lines)
        )
        lines.append(") {")

        nested_regions: list[TensorProgram] = []
        for node in self.nodes:
            if node.id in argument_ids:
                continue
            inputs = ", ".join(f"%{value}" for value in node.inputs)
            formatted_attrs = []
            for key, value in node.attributes:
                if isinstance(value, TensorProgram):
                    if value not in nested_regions:
                        nested_regions.append(value)
                    formatted_attrs.append(
                        f"{key}=@region{nested_regions.index(value)}"
                    )
                else:
                    formatted_attrs.append(f"{key}={value!r}")
            attrs = ", ".join(formatted_attrs)
            details = ", ".join(value for value in (inputs, attrs) if value)
            lines.append(
                f"  %{node.id} = {node.op}({details}) : "
                f"tensor[{', '.join(node.axes)}; {node.dtype}]"
            )

        yielded = ", ".join(f"{name}=%{node_id}" for name, node_id in self.results)
        lines.append(f"  yield {yielded}")
        for index, region in enumerate(nested_regions):
            lines.append(f"  region @region{index} {{")
            lines.extend(f"    {line}" for line in region.format().splitlines())
            lines.append("  }")
        lines.append("}")
        return "\n".join(lines)


@dataclass(frozen=True, eq=False)
class TensorValue:
    builder: TensorBuilder
    id: int

    @property
    def node(self) -> TensorNode:
        return self.builder.nodes[self.id]

    @property
    def axes(self) -> tuple[str, ...]:
        return self.node.axes

    @property
    def dtype(self) -> str:
        return self.node.dtype

    def same_node(self, other: object) -> bool:
        """Structural SSA identity check (same builder instance and node ID)."""
        return (
            isinstance(other, TensorValue)
            and self.builder is other.builder
            and self.id == other.id
        )

    def eq(self, other: TensorValue | int | float | bool) -> TensorValue:
        return self.builder.compare("equal", self, other)

    def ne(self, other: TensorValue | int | float | bool) -> TensorValue:
        return self.builder.compare("not_equal", self, other)

    def __eq__(self, other: object) -> Any:
        if isinstance(other, (TensorValue, int, float, bool)):
            return self.eq(other)
        return NotImplemented

    def __ne__(self, other: object) -> Any:
        if isinstance(other, (TensorValue, int, float, bool)):
            return self.ne(other)
        return NotImplemented

    def __lt__(self, other: TensorValue | int | float) -> TensorValue:
        return self.builder.compare("less", self, other)

    def __le__(self, other: TensorValue | int | float) -> TensorValue:
        return self.builder.compare("less_equal", self, other)

    def __gt__(self, other: TensorValue | int | float) -> TensorValue:
        return self.builder.compare("greater", self, other)

    def __ge__(self, other: TensorValue | int | float) -> TensorValue:
        return self.builder.compare("greater_equal", self, other)

    def __add__(self, other: TensorValue | int | float) -> TensorValue:
        return self.builder.elementwise("add", self, other)

    def __sub__(self, other: TensorValue | int | float) -> TensorValue:
        return self.builder.elementwise("subtract", self, other)

    def __mul__(self, other: TensorValue | int | float) -> TensorValue:
        return self.builder.elementwise("multiply", self, other)

    def __truediv__(self, other: TensorValue | int | float) -> TensorValue:
        return self.builder.elementwise("divide", self, other)

    def __neg__(self) -> TensorValue:
        return self.builder.neg(self)

    def __radd__(self, other: int | float) -> TensorValue:
        return self + other

    def __rsub__(self, other: int | float) -> TensorValue:
        return self.builder.elementwise(
            "subtract", self.builder._value(other, self.dtype), self
        )

    def __rmul__(self, other: int | float) -> TensorValue:
        return self * other

    def __rtruediv__(self, other: int | float) -> TensorValue:
        return self.builder.elementwise(
            "divide", self.builder._value(other, self.dtype), self
        )

    def __pow__(self, exponent: int) -> TensorValue:
        return self.builder.powi(self, exponent)

    def __abs__(self) -> TensorValue:
        return self.builder.abs(self)

    def __and__(self, other: TensorValue | bool) -> TensorValue:
        return self.builder.logical_and(self, other)

    __rand__ = __and__

    def __or__(self, other: TensorValue | bool) -> TensorValue:
        return self.builder.logical_or(self, other)

    __ror__ = __or__

    def __invert__(self) -> TensorValue:
        return self.builder.logical_not(self)

    def __floordiv__(self, other: TensorValue | int) -> TensorValue:
        return self.builder.floor_divide(self, other)

    def __rfloordiv__(self, other: int) -> TensorValue:
        if type(other) is not int:
            raise TypeError("integer floor division requires an integer scalar")
        return self.builder.floor_divide(self.builder._value(other, self.dtype), self)

    def __mod__(self, other: TensorValue | int) -> TensorValue:
        return self.builder.remainder(self, other)

    def __rmod__(self, other: int) -> TensorValue:
        if type(other) is not int:
            raise TypeError("integer remainder requires an integer scalar")
        return self.builder.remainder(self.builder._value(other, self.dtype), self)

    def __bool__(self) -> bool:
        raise TypeError(
            "symbolic tensors have no Python truth value; use where and logical operations"
        )

    def exp(self) -> TensorValue:
        return self.builder.exp(self)

    def exp2(self) -> TensorValue:
        return self.builder.exp2(self)

    def log(self) -> TensorValue:
        return self.builder.log(self)

    def log2(self) -> TensorValue:
        return self.builder.log2(self)

    def sqrt(self) -> TensorValue:
        return self.builder.sqrt(self)

    def rsqrt(self) -> TensorValue:
        return self.builder.rsqrt(self)

    def sin(self) -> TensorValue:
        return self.builder.sin(self)

    def cos(self) -> TensorValue:
        return self.builder.cos(self)

    def tanh(self) -> TensorValue:
        return self.builder.tanh(self)

    def sigmoid(self) -> TensorValue:
        return self.builder.sigmoid(self)

    def log1p(self) -> TensorValue:
        return self.builder.log1p(self)

    def expm1(self) -> TensorValue:
        return self.builder.expm1(self)

    def softplus(self) -> TensorValue:
        return self.builder.softplus(self)

    def clamp(
        self,
        *,
        min: int | float | None = None,
        max: int | float | None = None,
    ) -> TensorValue:
        return self.builder.clamp(self, min=min, max=max)

    def cast(self, dtype: str) -> TensorValue:
        return self.builder.cast(self, dtype)

    def detach(self) -> TensorValue:
        return self.builder.stop_gradient(self)

    def sum(self, over: str | tuple[str, ...]) -> TensorValue:
        return self.builder.reduce("sum", self, _normalize_axes(over))

    def max(self, over: str | tuple[str, ...]) -> TensorValue:
        return self.builder.reduce("max", self, _normalize_axes(over))

    def contract(
        self,
        other: TensorValue,
        *,
        over: str | tuple[str, ...],
        dtype: str | None = None,
        precision: ContractionPrecision | None = None,
    ) -> TensorValue:
        return self.builder.contract(
            self, other, over=_normalize_axes(over), dtype=dtype, precision=precision
        )


class TensorBuilder:
    """Construct tensor expressions while retaining axis dependencies."""

    def __init__(self, axes: tuple[str, ...], *, precision_policy: Any = None):
        if len(set(axes)) != len(axes):
            raise ValueError(f"duplicate axes: {axes}")
        self.axes = axes
        self.precision_policy = precision_policy
        self.nodes: list[TensorNode] = []
        self.outputs: list[tuple[str, int]] = []
        self._axis_aliases: dict[str, str] = {}

    def rename_axis(
        self, value: TensorValue, old_axis: str, new_axis: str
    ) -> TensorValue:
        """View ``value`` with ``old_axis`` renamed to a tile-local alias ``new_axis``."""
        self._value(value, value.dtype)
        if old_axis not in value.axes:
            raise ValueError(f"cannot rename absent axis {old_axis!r} on {value.axes}")
        if old_axis == new_axis:
            return value
        if new_axis in value.axes:
            raise ValueError(
                f"target axis {new_axis!r} already present in {value.axes}"
            )
        root = self._axis_aliases.get(old_axis, old_axis)
        if new_axis not in self.axes:
            self._axis_aliases[new_axis] = root
            insert_at = self.axes.index(old_axis) + 1
            self.axes = (
                *self.axes[:insert_at],
                new_axis,
                *self.axes[insert_at:],
            )
        else:
            existing_root = self._axis_aliases.get(new_axis, new_axis)
            if existing_root != root:
                raise ValueError(
                    f"axis {new_axis!r} belongs to {existing_root!r}, cannot alias {root!r}"
                )
        new_axes = tuple(new_axis if a == old_axis else a for a in value.axes)
        return self._add(
            "rename_axis",
            (value,),
            new_axes,
            value.dtype,
            old=old_axis,
            new=new_axis,
        )

    def _ordered(self, axes: set[str]) -> tuple[str, ...]:
        unknown = axes - set(self.axes)
        if unknown:
            raise ValueError(f"unknown axes: {sorted(unknown)}")
        return tuple(axis for axis in self.axes if axis in axes)

    def _add(
        self,
        op: str,
        inputs: tuple[TensorValue, ...],
        axes: tuple[str, ...],
        dtype: str,
        **attributes: Any,
    ) -> TensorValue:
        stack = _BUILDER_STACK.get()
        if stack and self in stack[:-1] and stack[-1] is not self:
            raise ValueError(
                "cannot emit into an outer trace_scope while a nested trace_scope is active"
            )
        node = TensorNode(
            id=len(self.nodes),
            op=op,
            inputs=tuple(value.id for value in inputs),
            axes=axes,
            dtype=dtype,
            attributes=tuple(attributes.items()),
        )
        self.nodes.append(node)
        return TensorValue(self, node.id)

    def input(self, name: str, axes: tuple[str, ...], dtype: str) -> TensorValue:
        self._ordered(set(axes))
        return self._add("input", (), axes, dtype, name=name)

    def axis_index(self, axis: str, dtype: str = "int64") -> TensorValue:
        """Return the logical global coordinate along one named axis."""
        if axis not in self.axes:
            raise ValueError(f"unknown axis: {axis!r}")
        if dtype not in {"int32", "int64"}:
            raise ValueError("axis indices require int32 or int64 dtype")
        return self._add("axis_index", (), (axis,), dtype, axis=axis)

    def constant(
        self, value: int | float | bool, dtype: str = "float32"
    ) -> TensorValue:
        return self._add("constant", (), (), dtype, value=value)

    def zero(self, axes: tuple[str, ...], dtype: str = "float32") -> TensorValue:
        """Construct a structural zero without implying tensor allocation."""
        return self._add("zero", (), self._ordered(set(axes)), dtype)

    def full(
        self, axes: tuple[str, ...], value: int | float | bool, dtype: str = "float32"
    ) -> TensorValue:
        ordered_axes = self._ordered(set(axes))
        return self._add("full", (), ordered_axes, dtype, value=value)

    def _coerce_scalar(self, value: int | float | bool, dtype: str) -> TensorValue:
        if dtype == "bool":
            if type(value) is not bool:
                raise TypeError(f"bool operand requires a Python bool literal, got {type(value).__name__}")
        elif dtype in INTEGER_DTYPES:
            if type(value) is not int:
                raise TypeError(f"{dtype} operand requires a Python int literal, got {type(value).__name__}")
        elif dtype in FLOAT_DTYPES:
            if type(value) not in {int, float}:
                raise TypeError(f"{dtype} operand requires a numeric literal, got {type(value).__name__}")
        else:
            raise ValueError(f"unsupported scalar coercion dtype: {dtype!r}")
        return self.constant(value, dtype)

    def _value(
        self, value: TensorValue | int | float | bool, dtype: str
    ) -> TensorValue:
        if isinstance(value, TensorValue):
            if value.builder is not self:
                raise ValueError("cannot mix values from different tensor programs")
            return value
        return self._coerce_scalar(value, dtype)

    def elementwise(
        self,
        op: str,
        lhs: TensorValue,
        rhs: TensorValue | int | float | None = None,
    ) -> TensorValue:
        if lhs.builder is not self:
            raise ValueError("value belongs to another tensor program")
        if op not in ELEMENTWISE_OPS:
            raise ValueError(f"unknown elementwise operation: {op!r}")
        category = ELEMENTWISE_OPS[op].category
        if rhs is not None and not isinstance(rhs, TensorValue):
            if category == "boolean" and type(rhs) is not bool:
                raise ValueError(f"{op} requires a boolean literal")
            if category == "integer" and type(rhs) is not int:
                raise ValueError(f"{op} requires an integer literal")
        values = (lhs,) if rhs is None else (lhs, self._value(rhs, lhs.dtype))
        validate_elementwise(op, tuple(value.dtype for value in values))
        if op in {"powi", "clamp"}:
            raise ValueError(f"use ctx.{op} to supply operation attributes")
        axes = self._ordered(set().union(*(value.axes for value in values)))
        return self._add(op, values, axes, lhs.dtype)

    def exp(self, value: TensorValue) -> TensorValue:
        return self.elementwise("exp", value)

    def exp2(self, value: TensorValue) -> TensorValue:
        return self.elementwise("exp2", value)

    def log(self, value: TensorValue) -> TensorValue:
        return self.elementwise("log", value)

    def log2(self, value: TensorValue) -> TensorValue:
        return self.elementwise("log2", value)

    def neg(self, value: TensorValue) -> TensorValue:
        return self.elementwise("neg", value)

    def sqrt(self, value: TensorValue) -> TensorValue:
        return self.elementwise("sqrt", value)

    def rsqrt(self, value: TensorValue) -> TensorValue:
        return self.elementwise("rsqrt", value)

    def abs(self, value: TensorValue) -> TensorValue:
        return self.elementwise("abs", value)

    def sin(self, value: TensorValue) -> TensorValue:
        return self.elementwise("sin", value)

    def cos(self, value: TensorValue) -> TensorValue:
        return self.elementwise("cos", value)

    def atan2(
        self, y: TensorValue, x: TensorValue | int | float
    ) -> TensorValue:
        return self.elementwise("atan2", y, x)

    def floor(self, value: TensorValue) -> TensorValue:
        return self.elementwise("floor", value)

    def tanh(self, value: TensorValue) -> TensorValue:
        return self.elementwise("tanh", value)

    def sigmoid(self, value: TensorValue) -> TensorValue:
        return self.elementwise("sigmoid", value)

    def log1p(self, value: TensorValue) -> TensorValue:
        return self.elementwise("log1p", value)

    def expm1(self, value: TensorValue) -> TensorValue:
        return self.elementwise("expm1", value)

    def stop_gradient(self, value: TensorValue) -> TensorValue:
        return self.elementwise("stop_gradient", value)

    def minimum(self, lhs: TensorValue, rhs: TensorValue | int | float) -> TensorValue:
        return self.elementwise("minimum", lhs, rhs)

    def maximum(self, lhs: TensorValue, rhs: TensorValue | int | float) -> TensorValue:
        return self.elementwise("maximum", lhs, rhs)

    def powi(self, value: TensorValue, exponent: int) -> TensorValue:
        self._value(value, value.dtype)
        validate_elementwise("powi", (value.dtype,))
        if type(exponent) is not int:
            raise ValueError("powi requires a Python integer exponent")
        return self._add(
            "powi",
            (value,),
            self._ordered(set(value.axes)),
            value.dtype,
            exponent=exponent,
        )

    def clamp(
        self,
        value: TensorValue,
        *,
        min: int | float | None = None,
        max: int | float | None = None,
    ) -> TensorValue:
        self._value(value, value.dtype)
        validate_elementwise("clamp", (value.dtype,))
        if min is None and max is None:
            raise ValueError("clamp requires at least one bound")
        for bound in (min, max):
            if bound is not None:
                if type(bound) not in {int, float} or math.isnan(bound):
                    raise ValueError("clamp bounds must be non-NaN numeric constants")
                if value.dtype in INTEGER_DTYPES and type(bound) is not int:
                    raise ValueError("integer clamp requires integer bounds")
        if min is not None and max is not None and min > max:
            raise ValueError("clamp minimum must not exceed maximum")
        return self._add(
            "clamp",
            (value,),
            self._ordered(set(value.axes)),
            value.dtype,
            min=min,
            max=max,
        )

    def logical_and(self, lhs: TensorValue, rhs: TensorValue | bool) -> TensorValue:
        return self.elementwise("logical_and", lhs, rhs)

    def logical_or(self, lhs: TensorValue, rhs: TensorValue | bool) -> TensorValue:
        return self.elementwise("logical_or", lhs, rhs)

    def logical_not(self, value: TensorValue) -> TensorValue:
        return self.elementwise("logical_not", value)

    def floor_divide(self, lhs: TensorValue, rhs: TensorValue | int) -> TensorValue:
        return self.elementwise("floor_divide", lhs, rhs)

    def remainder(self, lhs: TensorValue, rhs: TensorValue | int) -> TensorValue:
        return self.elementwise("remainder", lhs, rhs)

    def softplus(self, value: TensorValue) -> TensorValue:
        return self.maximum(value, 0.0) + self.log1p(self.exp(-self.abs(value)))

    def logaddexp(
        self, lhs: TensorValue, rhs: TensorValue | int | float
    ) -> TensorValue:
        right = self._value(rhs, lhs.dtype)
        equal = self.compare("equal", lhs, right)
        difference = self.where(equal, self.constant(0.0, lhs.dtype), lhs - right)
        return self.maximum(lhs, right) + self.log1p(self.exp(-self.abs(difference)))

    def compare(
        self, op: str, lhs: TensorValue, rhs: TensorValue | int | float | bool
    ) -> TensorValue:
        if op not in COMPARISONS:
            raise ValueError(f"unknown comparison: {op!r}")
        self._value(lhs, lhs.dtype)
        if lhs.dtype == "bool" and op not in {"eq", "ne", "equal", "not_equal"}:
            raise ValueError(f"ordered comparison {op!r} is not supported on bool tensors")
        right = self._value(rhs, lhs.dtype)
        if lhs.dtype != right.dtype:
            raise ValueError(
                "comparison operands require matching dtypes; use an explicit cast"
            )
        axes = self._ordered(set(lhs.axes) | set(right.axes))
        return self._add(f"compare_{op}", (lhs, right), axes, "bool")

    def where(
        self,
        condition: TensorValue,
        when_true: TensorValue | int | float | bool,
        when_false: TensorValue | int | float | bool,
        *,
        dtype: str | None = None,
    ) -> TensorValue:
        if not isinstance(condition, TensorValue):
            raise TypeError("where condition must be a symbolic TensorValue")
        self._value(condition, condition.dtype)
        if condition.dtype != "bool":
            raise ValueError("where condition must have bool dtype")
        tensor_dtypes = [
            branch.dtype
            for branch in (when_true, when_false)
            if isinstance(branch, TensorValue)
        ]
        if not tensor_dtypes:
            if dtype is None:
                raise ValueError(
                    "where with two scalar branches requires an explicit dtype=..."
                )
            target_dtype = dtype
        else:
            if len(set(tensor_dtypes)) > 1:
                raise ValueError(
                    "where branches require matching dtypes; use an explicit cast"
                )
            target_dtype = tensor_dtypes[0]
            if dtype is not None and dtype != target_dtype:
                raise ValueError(
                    f"explicit where dtype {dtype!r} conflicts with branch dtype {target_dtype!r}"
                )
        left = self._value(when_true, target_dtype)
        right = self._value(when_false, target_dtype)
        axes = self._ordered(set(condition.axes) | set(left.axes) | set(right.axes))
        return self._add("where", (condition, left, right), axes, target_dtype)

    def mask_identity(
        self,
        condition: TensorValue,
        value: TensorValue,
        identity: TensorValue,
        *,
        mask_group: int,
    ) -> TensorValue:
        """Select a mapped value or a synthetic algebraic identity."""
        if condition.dtype != "bool":
            raise ValueError("identity mask condition must have bool dtype")
        axes = self._ordered(set(condition.axes) | set(value.axes) | set(identity.axes))
        return self._add(
            "mask_identity",
            (condition, value, identity),
            axes,
            value.dtype,
            mask_group=mask_group,
        )

    def domain_valid(self, axes: tuple[str, ...]) -> TensorValue:
        """Reference the active schedule's physical tile domain, not a tensor input."""
        unknown = set(axes) - set(self.axes)
        if unknown:
            raise ValueError(f"domain axes are not in this program: {sorted(unknown)}")
        return self._add("domain_valid", (), axes, "bool")

    def cast(self, value: TensorValue, dtype: str) -> TensorValue:
        self._value(value, value.dtype)
        if value.dtype == dtype:
            return value
        return self._add("cast", (value,), value.axes, dtype)

    def reduce(self, op: str, value: TensorValue, over: tuple[str, ...]) -> TensorValue:
        if op not in REDUCTIONS:
            raise ValueError(f"unsupported reduction: {op!r}")
        self._value(value, value.dtype)
        missing = set(over) - set(value.axes)
        if missing:
            raise ValueError(f"cannot reduce absent axes: {sorted(missing)}")
        axes = tuple(axis for axis in value.axes if axis not in set(over))
        return self._add(f"reduce_{op}", (value,), axes, value.dtype, over=over)

    def scan(
        self,
        op: str,
        value: TensorValue,
        *,
        over: str,
        exclusive: bool = False,
        reverse: bool = False,
    ) -> TensorValue:
        if op not in SCANS:
            raise ValueError(f"unsupported scan: {op!r}")
        self._value(value, value.dtype)
        if over not in value.axes:
            raise ValueError(f"cannot scan absent axis: {over!r}")
        return self._add(
            f"scan_{op}",
            (value,),
            value.axes,
            value.dtype,
            over=over,
            exclusive=exclusive,
            reverse=reverse,
        )

    def associative_result(
        self,
        op: str,
        inputs: tuple[TensorValue, ...],
        *,
        axes: tuple[str, ...],
        dtype: str,
        region: TensorProgram,
        result_path: tuple[str, ...],
        over: tuple[str, ...],
        reverse: bool = False,
    ) -> TensorValue:
        """Add one result of a structured associative fold or scan region."""
        attrs: dict[str, Any] = {
            "over": over,
            "result_path": result_path,
            "combine_region": region,
        }
        if reverse:
            attrs["reverse"] = True
        return self._add(op, inputs, axes, dtype, **attrs)

    def contract(
        self,
        lhs: TensorValue,
        rhs: TensorValue,
        *,
        over: tuple[str, ...],
        dtype: str | None = None,
        precision: ContractionPrecision | None = None,
    ) -> TensorValue:
        missing_lhs = set(over) - set(lhs.axes)
        missing_rhs = set(over) - set(rhs.axes)
        if missing_lhs or missing_rhs:
            raise ValueError(
                "contraction axes must occur in both operands: "
                f"lhs missing {sorted(missing_lhs)}, rhs missing {sorted(missing_rhs)}"
            )
        reduced = set(over)
        lhs_axes = set(lhs.axes) - reduced
        rhs_axes = set(rhs.axes) - reduced
        partition = ContractionAxes(
            batch=self._ordered(lhs_axes & rhs_axes),
            lhs_free=self._ordered(lhs_axes - rhs_axes),
            rhs_free=self._ordered(rhs_axes - lhs_axes),
            reduce=self._ordered(reduced),
        )
        output_axes = self._ordered(lhs_axes | rhs_axes)
        if dtype is not None:
            result_dtype = dtype
        elif self.precision_policy is not None:
            result_dtype = self.precision_policy.default_result_dtype(
                partition, lhs.dtype
            )
        else:
            result_dtype = lhs.dtype
        if precision is None and self.precision_policy is not None:
            precision = self.precision_policy.for_contraction(
                partition, result_dtype
            )
        if precision is not None:
            if (
                precision.accumulator_dtype is not None
                and precision.accumulator_dtype != result_dtype
            ):
                raise ValueError(
                    "contraction result dtype must equal its precision "
                    f"accumulator dtype: {result_dtype!r} != "
                    f"{precision.accumulator_dtype!r}"
                )
            if (
                precision.operand_dtype is not None
                and not precision.allow_operand_rounding
                and any(
                    value.dtype != precision.operand_dtype for value in (lhs, rhs)
                )
            ):
                raise ValueError(
                    "contraction operand dtype differs from its precision contract; "
                    "use an explicit cast or allow_operand_rounding=True"
                )
        return self._add(
            "contract",
            (lhs, rhs),
            output_axes,
            result_dtype,
            contraction_axes=partition,
            implementation=partition.kind,
            precision=precision,
        )

    def contract_accumulate(
        self,
        accumulator: TensorValue,
        lhs: TensorValue,
        rhs: TensorValue,
        *,
        over: tuple[str, ...],
        dtype: str | None = None,
        precision: ContractionPrecision | None = None,
    ) -> TensorValue:
        """Contract two tensors directly into an existing output accumulator."""
        result = self.contract(
            lhs, rhs, over=over, dtype=dtype, precision=precision
        )
        if accumulator.axes != result.axes:
            raise ValueError(
                "contraction accumulator axes must match the contraction result: "
                f"{accumulator.axes} != {result.axes}"
            )
        if accumulator.dtype != result.dtype:
            raise ValueError(
                "contraction accumulator dtype must match the result: "
                f"{accumulator.dtype} != {result.dtype}"
            )
        node = self.nodes[result.id]
        self.nodes[result.id] = TensorNode(
            node.id,
            "contract_accumulate",
            (lhs.id, rhs.id, accumulator.id),
            node.axes,
            node.dtype,
            node.attributes,
        )
        return result

    def materialize(self, name: str, value: TensorValue) -> TensorValue:
        if name in dict(self.outputs):
            raise ValueError(f"duplicate output name: {name}")
        result = self._add("materialize", (value,), value.axes, value.dtype, name=name)
        self.outputs.append((name, result.id))
        return result

    def finish(self) -> TensorProgram:
        return TensorProgram(
            self.axes,
            tuple(self.nodes),
            tuple(self.outputs),
            axis_aliases=tuple(self._axis_aliases.items()),
        )


class TensorRegionBuilder(TensorBuilder):
    """Symbolically construct a region from formal tensor arguments."""

    def __init__(self, axes: tuple[str, ...], *, precision_policy: Any = None):
        super().__init__(axes, precision_policy=precision_policy)
        self.arguments: list[tuple[str, int]] = []

    def expect(
        self, name: str, signature: TensorSignature, *, label: str | None = None
    ) -> TensorValue:
        """Declare a formal argument; no concrete tensor is inspected."""
        if name in dict(self.arguments):
            raise ValueError(f"duplicate argument name: {name}")
        value = self._add(
            "argument",
            (),
            self._ordered(set(signature.axes)),
            signature.dtype,
            name=name,
            label=label or name,
        )
        self.arguments.append((name, value.id))
        return value

    def yield_value(self, name: str, value: TensorValue) -> None:
        """Declare an SSA result without adding a storage boundary."""
        if name in dict(self.outputs):
            raise ValueError(f"duplicate result name: {name}")
        if value.builder is not self:
            raise ValueError("region result belongs to another builder")
        self.outputs.append((name, value.id))

    def finish_region(self) -> TensorRegion:
        return TensorRegion(
            self.axes,
            tuple(self.nodes),
            tuple(self.arguments),
            tuple(self.outputs),
            axis_aliases=tuple(self._axis_aliases.items()),
        )


__all__ = [
    "ContractionAxes",
    "ContractionPrecision",
    "TensorBuilder",
    "TensorNode",
    "TensorProgram",
    "TensorRegion",
    "TensorRegionBuilder",
    "TensorSignature",
    "TensorValue",
    "current_builder",
    "resolve_axis_aliases",
    "trace_scope",
]
