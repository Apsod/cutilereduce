"""Componentwise products of monoids and fold algebras."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from .base import (
    CompositeStructure,
    CompositeValue,
    FinalizeContext,
    FoldAlgebra,
    Monoid,
    PartialSemigroup,
    ScanResult,
)
from ..ir import TensorValue, current_builder


class ProductSemigroup(PartialSemigroup[CompositeValue]):
    def __init__(self, components: Mapping[str, PartialSemigroup[Any]]):
        if not components:
            raise ValueError("a semigroup product requires at least one component")
        self.components = dict(components)
        self.commutative = all(
            monoid.commutative for monoid in self.components.values()
        )
        self.structure = CompositeStructure(
            {name: monoid.structure for name, monoid in self.components.items()}
        )

    def combine(self, left: CompositeValue, right: CompositeValue) -> CompositeValue:
        self.validate(left, label="left product value")
        self.validate(right, label="right product value")
        return CompositeValue(
            {
                name: monoid.combine(left[name], right[name])
                for name, monoid in self.components.items()
            }
        )


class ProductMonoid(ProductSemigroup, Monoid[CompositeValue]):
    def __init__(self, components: Mapping[str, Monoid[Any]]):
        self.monoids = dict(components)
        super().__init__(components)

    def identity(self) -> CompositeValue:
        return CompositeValue(
            {name: monoid.identity() for name, monoid in self.monoids.items()}
        )

    def lower_fold(
        self,
        values: CompositeValue,
        *,
        fold_axes: tuple[str, ...],
        domain_valid: TensorValue | None = None,
    ) -> CompositeValue:
        self.validate(values, label="product values")
        from .lowering import lower_fold

        ctx = current_builder()
        return CompositeValue(
            {
                name: lower_fold(
                    ctx,
                    monoid,
                    values[name],
                    fold_axes=fold_axes,
                    domain_valid=domain_valid,
                )
                for name, monoid in self.monoids.items()
            }
        )

    def lower_fold_accumulate(
        self,
        initial: CompositeValue,
        values: CompositeValue,
        *,
        fold_axes: tuple[str, ...],
        domain_valid: TensorValue | None = None,
    ) -> CompositeValue:
        from .lowering import lower_fold_accumulate

        ctx = current_builder()
        return CompositeValue(
            {
                name: lower_fold_accumulate(
                    ctx,
                    monoid,
                    initial[name],
                    values[name],
                    fold_axes=fold_axes,
                    domain_valid=domain_valid,
                )
                for name, monoid in self.monoids.items()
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

        ctx = current_builder()
        scans = {
            name: lower_scan(
                ctx,
                monoid,
                values[name],
                scan_axis=scan_axis,
                initial=initial[name],
                reverse=reverse,
            )
            for name, monoid in self.monoids.items()
        }
        return ScanResult(
            prefixes=CompositeValue(
                {name: scan.prefixes for name, scan in scans.items()}
            ),
            final=CompositeValue(
                {name: scan.final for name, scan in scans.items()}
            ),
        )


class ProductAlgebra(
    FoldAlgebra[CompositeValue, CompositeValue, CompositeValue]
):
    """A named product whose relationships delegate componentwise."""

    def __init__(self, components: Mapping[str, FoldAlgebra[Any, Any, Any]]):
        if not components:
            raise ValueError("an algebra product requires at least one component")
        self.components = dict(components)
        self.finalize_context = (
            FinalizeContext.PREFIX
            if any(
                algebra.finalize_context is FinalizeContext.PREFIX
                for algebra in self.components.values()
            )
            else FinalizeContext.NONE
        )
        self.semantic = ProductMonoid(
            {name: algebra.semantic for name, algebra in self.components.items()}
        )
        self.execution = ProductMonoid(
            {name: algebra.execution for name, algebra in self.components.items()}
        )
        acc_components = {
            name: algebra.accumulator
            for name, algebra in self.components.items()
        }
        if all(isinstance(comp, Monoid) for comp in acc_components.values()):
            self.accumulator: PartialSemigroup[CompositeValue] = ProductMonoid(
                {name: comp for name, comp in acc_components.items() if isinstance(comp, Monoid)}
            )
        else:
            self.accumulator = ProductSemigroup(acc_components)

    def value(self, **components: Any) -> CompositeValue:
        value = CompositeValue(components)
        self.semantic.validate(value, label="semantic product")
        return value

    def to_execution(self, semantic: CompositeValue) -> CompositeValue:
        self.semantic.validate(semantic, label="semantic product")
        return CompositeValue(
            {
                name: algebra.to_execution(semantic[name])
                for name, algebra in self.components.items()
            }
        )

    def to_semantic(self, execution: CompositeValue) -> CompositeValue:
        self.execution.validate(execution, label="execution product")
        return CompositeValue(
            {
                name: algebra.to_semantic(execution[name])
                for name, algebra in self.components.items()
            }
        )

    def embed(
        self,
        execution: CompositeValue,
        semantic_cotangent: CompositeValue,
    ) -> CompositeValue:
        return CompositeValue(
            {
                name: algebra.embed(execution[name], semantic_cotangent[name])
                for name, algebra in self.components.items()
            }
        )

    def finalize(
        self,
        factor: CompositeValue,
        accumulator: CompositeValue,
        *,
        prefix: CompositeValue | None = None,
    ) -> CompositeValue:
        return CompositeValue(
            {
                name: algebra.finalize(
                    factor[name],
                    accumulator[name],
                    prefix=None if prefix is None else prefix[name],
                )
                for name, algebra in self.components.items()
            }
        )


def Product(**components: FoldAlgebra[Any, Any, Any]) -> ProductAlgebra:
    """Construct a named n-ary product fold algebra."""
    return ProductAlgebra(components)


__all__ = [
    "Product",
    "ProductAlgebra",
    "ProductMonoid",
    "ProductSemigroup",
]
