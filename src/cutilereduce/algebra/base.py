"""General contracts for carrier-resolved fold algebras."""

from __future__ import annotations

from abc import ABCMeta
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, fields as dataclass_fields, is_dataclass
from enum import Enum
from functools import wraps
from typing import Any, Never, Self, dataclass_transform

from ..ir import TensorBuilder, TensorValue, current_builder, trace_scope


@dataclass(frozen=True)
class TensorField:
    """One field of an algebraic structure, excluding lifted outer axes."""

    inner_axes: tuple[str, ...] = ()
    dtype: str = "float32"

    def zeros(self) -> TensorValue:
        fill: int | float | bool = (
            0
            if self.dtype.startswith(("int", "uint"))
            else (False if self.dtype == "bool" else 0.0)
        )
        return current_builder().full(self.inner_axes, fill, self.dtype)

    def full(self, value: int | float | bool) -> TensorValue:
        return current_builder().full(self.inner_axes, value, self.dtype)


class _StructuredMeta(ABCMeta):
    def __instancecheck__(cls, instance: object) -> bool:
        if super().__instancecheck__(instance):
            return True
        return cls is StructuredValue and is_flat_algebra_value(instance)


class StructuredValue(metaclass=_StructuredMeta):
    """The flat tensor-field record belonging to one algebra element."""

    _fields: Mapping[str, TensorValue]

    def __init__(self, fields: Mapping[str, TensorValue]) -> None:
        object.__setattr__(self, "_fields", fields)

    @property
    def fields(self) -> Mapping[str, TensorValue]:
        if "_fields" in self.__dict__:
            return self.__dict__["_fields"]
        names = getattr(type(self), "_record_field_names", ())
        return {name: getattr(self, name) for name in names}

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError(f"{type(self).__name__!r} object is immutable")

    def __getitem__(self, name: str) -> TensorValue:
        return self.fields[name]

    def __getattr__(self, name: str) -> TensorValue:
        raw_fields = self.__dict__.get("_fields")
        if raw_fields is not None and name in raw_fields:
            return raw_fields[name]
        raise AttributeError(f"{type(self).__name__!r} has no field {name!r}")

    def __repr__(self) -> str:
        return f"{type(self).__name__}(fields={self.fields!r})"


class _CompositeMeta(ABCMeta):
    def __instancecheck__(cls, instance: object) -> bool:
        if super().__instancecheck__(instance):
            return True
        return cls is CompositeValue and is_composite_algebra_value(instance)


@dataclass(frozen=True)
class CompositeValue(metaclass=_CompositeMeta):
    """A named recursive composition of independently structured values."""

    components: Mapping[str, Any]

    def __getitem__(self, name: str) -> Any:
        return self.components[name]

    def __getattr__(self, name: str) -> Any:
        raw_components = self.__dict__.get("components")
        if raw_components is not None and name in raw_components:
            return raw_components[name]
        raise AttributeError(f"{type(self).__name__!r} has no component {name!r}")


@dataclass_transform(eq_default=False, frozen_default=True)
def record[T](cls: type[T]) -> type[T]:
    """Decorate a carrier dataclass for typed attribute and leaf-path access."""
    decorated: Any = dataclass(frozen=True, eq=False)(cls)
    field_names = tuple(f.name for f in dataclass_fields(decorated))
    if not field_names:
        raise ValueError(f"@record class {cls.__name__!r} must declare at least one field")

    def _get_fields(self: Any) -> dict[str, Any]:
        return {name: getattr(self, name) for name in field_names}

    def _getitem(self: Any, name: str) -> Any:
        if name not in field_names:
            raise KeyError(name)
        return getattr(self, name)

    decorated._is_algebra_record = True
    decorated._record_field_names = field_names
    if "fields" not in decorated.__dict__:
        decorated.fields = property(_get_fields)
    if "components" not in decorated.__dict__:
        decorated.components = property(_get_fields)
    decorated.__getitem__ = _getitem
    return decorated


def is_algebra_record(value: object) -> bool:
    return bool(getattr(type(value), "_is_algebra_record", False))


def is_flat_algebra_value(value: object) -> bool:
    if type(value) is StructuredValue:
        return True
    if is_algebra_record(value):
        names = getattr(type(value), "_record_field_names", ())
        return all(isinstance(getattr(value, name), TensorValue) for name in names)
    return False


def is_composite_algebra_value(value: object) -> bool:
    if type(value) is CompositeValue:
        return True
    if is_algebra_record(value):
        return not is_flat_algebra_value(value)
    return False


def rebuild_like(template: Any, mapping: Mapping[str, Any]) -> Any:
    """Reconstruct an AlgebraValue preserving any @record wrapper type."""
    if is_algebra_record(template):
        return type(template)(**mapping)
    if isinstance(template, StructuredValue):
        return StructuredValue(mapping)
    return CompositeValue(mapping)


@dataclass(frozen=True)
class TensorStructure:
    fields: Mapping[str, TensorField]
    record_type: type[Any] | None = None

    @classmethod
    def from_record(
        cls,
        record_type: type[Any],
        fields: Mapping[str, TensorField] | None = None,
        *,
        dtype: str = "float32",
    ) -> TensorStructure:
        if not is_dataclass(record_type):
            raise TypeError(f"{record_type!r} must be an @record dataclass")
        overrides = dict(fields or {})
        declared = tuple(f.name for f in dataclass_fields(record_type))
        unknown = set(overrides) - set(declared)
        if unknown:
            raise ValueError(
                f"unknown fields {sorted(unknown)} for {record_type.__name__}"
            )
        resolved = {
            name: overrides.get(name, TensorField(dtype=dtype)) for name in declared
        }
        return cls(resolved, record_type=record_type)

    def construct(self, values: Mapping[str, TensorValue]) -> Any:
        if self.record_type is not None:
            return self.record_type(**values)
        return StructuredValue(values)

    def validate(self, value: Any, *, label: str) -> None:
        if not is_flat_algebra_value(value):
            raise ValueError(f"{label} must be a structured value")
        expected = set(self.fields)
        actual = set(value.fields)
        if actual != expected:
            raise ValueError(
                f"{label} fields must be {sorted(expected)}, got {sorted(actual)}"
            )
        for name, field in self.fields.items():
            missing = set(field.inner_axes) - set(value[name].axes)
            if missing:
                raise ValueError(
                    f"{label}.{name} is missing inner axes {sorted(missing)}"
                )
            if value[name].dtype != field.dtype:
                raise ValueError(
                    f"{label}.{name} must have dtype {field.dtype}, "
                    f"got {value[name].dtype}"
                )


@dataclass(frozen=True)
class CompositeStructure:
    """Schemas for a named recursive algebra composition."""

    components: Mapping[str, AlgebraStructure]
    record_type: type[Any] | None = None

    def construct(self, values: Mapping[str, Any]) -> Any:
        if self.record_type is not None:
            return self.record_type(**values)
        return CompositeValue(values)

    def validate(self, value: Any, *, label: str) -> None:
        if not is_composite_algebra_value(value):
            raise ValueError(f"{label} must be a composite value")
        expected = set(self.components)
        actual = set(value.components)
        if actual != expected:
            raise ValueError(
                f"{label} components must be {sorted(expected)}, "
                f"got {sorted(actual)}"
            )
        for name, structure in self.components.items():
            structure.validate(value[name], label=f"{label}.{name}")


type AlgebraValue = StructuredValue | CompositeValue
type AlgebraStructure = TensorStructure | CompositeStructure


class FinalizeContext(Enum):
    NONE = "none"
    PREFIX = "prefix"


def value_leaves(
    value: Any, prefix: tuple[str, ...] = ()
) -> Iterator[tuple[tuple[str, ...], TensorValue]]:
    """Yield stable field paths and tensor leaves from an algebra value."""
    if isinstance(value, TensorValue):
        yield prefix or ("value",), value
        return
    if is_flat_algebra_value(value):
        for name, tensor in value.fields.items():
            yield (*prefix, name), tensor
        return
    if is_composite_algebra_value(value):
        for name, component in value.components.items():
            yield from value_leaves(component, (*prefix, name))
        return
    raise TypeError(f"unsupported algebra value: {type(value)!r}")


def _builder_from_args(args: tuple[Any, ...], kwargs: Mapping[str, Any]) -> TensorBuilder:
    for item in (*args, *kwargs.values()):
        if isinstance(item, TensorValue):
            return item.builder
        if is_flat_algebra_value(item) or is_composite_algebra_value(item):
            leaf = next(value_leaves(item), None)
            if leaf is not None:
                return leaf[1].builder
    return current_builder()


def _wrap_algebra_hook(fn: Callable[..., Any]) -> Callable[..., Any]:
    if getattr(fn, "_algebra_hook_wrapped", False):
        return fn

    @wraps(fn)
    def wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:
        ctx = _builder_from_args(args, kwargs)
        with trace_scope(ctx):
            return fn(self, *args, **kwargs)

    setattr(wrapper, "_algebra_hook_wrapped", True)
    return wrapper


_HOOK_NAMES: tuple[str, ...] = (
    "combine",
    "identity",
    "lower_fold",
    "lower_fold_accumulate",
    "lower_scan",
    "to_execution",
    "to_semantic",
    "embed",
    "finalize",
)


def _install_algebra_hooks(cls: type[Any]) -> None:
    for name in _HOOK_NAMES:
        if name in cls.__dict__:
            setattr(cls, name, _wrap_algebra_hook(cls.__dict__[name]))


class PartialSemigroup[ValueT]:
    """A possibly partial associative combine operation."""

    structure: AlgebraStructure
    commutative: bool

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        _install_algebra_hooks(cls)

    def _unsupported(self, operation: str) -> Never:
        raise NotImplementedError(
            f"{type(self).__name__} does not implement {operation} lowering"
        )

    def validate(self, value: Any, *, label: str) -> None:
        self.structure.validate(value, label=label)

    def combine(self, left: ValueT, right: ValueT) -> ValueT:
        """Combine two values pointwise over untouched axes."""
        del left, right
        self._unsupported("combine")


class Monoid[ValueT](PartialSemigroup[ValueT]):
    """A partial semigroup with an identity and optional optimized lowerings."""

    def identity(self) -> ValueT:
        """Construct one identity, carrying only the monoid's inner axes."""
        self._unsupported("identity")

    def lower_fold(
        self,
        values: ValueT,
        *,
        fold_axes: tuple[str, ...],
        domain_valid: TensorValue | None = None,
    ) -> ValueT | None:
        """Optionally emit an optimized fold (with optional ``domain_valid``)."""
        del values, fold_axes, domain_valid
        return None

    def lower_fold_accumulate(
        self,
        initial: ValueT,
        values: ValueT,
        *,
        fold_axes: tuple[str, ...],
        domain_valid: TensorValue | None = None,
    ) -> ValueT | None:
        """Optionally fold a tile directly into an existing carrier."""
        del initial, values, fold_axes, domain_valid
        return None

    def lower_scan(
        self,
        values: ValueT,
        *,
        scan_axis: str,
        initial: ValueT,
        reverse: bool = False,
    ) -> ScanResult[ValueT] | None:
        """Optionally emit an optimized exclusive scan and final carrier."""
        del values, scan_axis, initial, reverse
        return None


@dataclass(frozen=True)
class ScanResult[ValueT]:
    prefixes: ValueT
    final: ValueT


class FoldAlgebra[SemanticT, ExecutionT, AccumulatorT]:
    """Semantic/execution monoids and their gradient accumulator relation."""

    semantic: Monoid[SemanticT]
    execution: Monoid[ExecutionT]
    accumulator: PartialSemigroup[AccumulatorT]
    finalize_context: FinalizeContext
    has_unbound_axes: bool = False

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        _install_algebra_hooks(cls)

    def bind_axes(self, inner_axes: tuple[str, ...]) -> Self:
        """Bind omitted payload inner axes inferred from a mapped factor."""
        del inner_axes
        return self

    def _unsupported(self, operation: str) -> Never:
        raise NotImplementedError(
            f"{type(self).__name__} does not implement {operation} lowering"
        )

    def to_execution(self, semantic: SemanticT) -> ExecutionT:
        """Lift semantic factors into execution carriers, Phi: S -> E."""
        del semantic
        self._unsupported("Phi")

    def to_semantic(self, execution: ExecutionT) -> SemanticT:
        """Project an execution carrier to its semantic value, Psi: E -> S."""
        del execution
        self._unsupported("Psi")

    def embed(
        self, execution: ExecutionT, semantic_cotangent: SemanticT
    ) -> AccumulatorT:
        """Embed a global execution state and semantic cotangent into A."""
        del execution, semantic_cotangent
        self._unsupported("embed")

    def finalize(
        self,
        factor: SemanticT,
        accumulator: AccumulatorT,
        *,
        prefix: ExecutionT | None = None,
    ) -> SemanticT:
        """Finalize local factor cotangents from accumulator (and optional prefix)."""
        del factor, accumulator, prefix
        self._unsupported("finalize")


__all__ = [
    "AlgebraStructure",
    "AlgebraValue",
    "CompositeStructure",
    "CompositeValue",
    "FinalizeContext",
    "FoldAlgebra",
    "Monoid",
    "PartialSemigroup",
    "ScanResult",
    "StructuredValue",
    "TensorField",
    "TensorStructure",
    "is_algebra_record",
    "is_composite_algebra_value",
    "is_flat_algebra_value",
    "rebuild_like",
    "record",
    "value_leaves",
]
