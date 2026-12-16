"""Algebraic law, @record carrier, and VJP parity tests across all algebras."""

import pytest

from cutilereduce import (
    Add,
    Affine,
    AffineLWS,
    FinalizeContext,
    FoldAlgebra,
    LogPolarComplexProduct,
    LogSumExp,
    LogWeightedSum,
    Monoid,
    Product,
    TensorField,
    TensorStructure,
    TensorValue,
    record,
    verify_algebra,
)
from cutilereduce.ir import constant, where


@pytest.mark.parametrize(
    "algebra",
    [
        Add(),
        Add(("d",)),
        LogPolarComplexProduct(),
        LogPolarComplexProduct(("d",)),
        LogSumExp(),
        LogWeightedSum(("dv",)),
        Affine(("d",)),
        AffineLWS(("dv",)),
        Product(sum_part=Add(("d",)), lws_part=LogWeightedSum(("dv",))),
    ],
)
def test_builtin_algebras_satisfy_laws_and_autograd_vjp(algebra):
    verify_algebra(algebra, seed=7)


@record
class WeightedMoment:
    weight: TensorValue
    moment: TensorValue


@record
class WeightedMomentAcc:
    grad_weight: TensorValue
    grad_moment: TensorValue


class WeightedMomentMonoid(Monoid[WeightedMoment]):
    commutative = True

    def __init__(self, inner_axes: tuple[str, ...] = ("d",)):
        self.moment_field = TensorField(inner_axes)
        self.structure = TensorStructure.from_record(
            WeightedMoment, {"moment": self.moment_field}
        )

    def identity(self) -> WeightedMoment:
        return WeightedMoment(
            weight=constant(0.0),
            moment=self.moment_field.zeros(),
        )

    def combine(
        self, left: WeightedMoment, right: WeightedMoment
    ) -> WeightedMoment:
        return WeightedMoment(
            weight=left.weight + right.weight,
            moment=left.moment + right.moment,
        )


class WeightedMomentAccMonoid(Monoid[WeightedMomentAcc]):
    commutative = True

    def __init__(self, inner_axes: tuple[str, ...] = ("d",)):
        self.moment_field = TensorField(inner_axes)
        self.structure = TensorStructure.from_record(
            WeightedMomentAcc, {"grad_moment": self.moment_field}
        )

    def identity(self) -> WeightedMomentAcc:
        return WeightedMomentAcc(
            grad_weight=constant(0.0),
            grad_moment=self.moment_field.zeros(),
        )

    def combine(
        self, left: WeightedMomentAcc, right: WeightedMomentAcc
    ) -> WeightedMomentAcc:
        return WeightedMomentAcc(
            grad_weight=left.grad_weight + right.grad_weight,
            grad_moment=left.grad_moment + right.grad_moment,
        )


class CustomWeightedMomentAlgebra(
    FoldAlgebra[WeightedMoment, WeightedMoment, WeightedMomentAcc]
):
    finalize_context = FinalizeContext.NONE

    def __init__(self, inner_axes: tuple[str, ...] = ("d",)):
        monoid = WeightedMomentMonoid(inner_axes)
        self.semantic = monoid
        self.execution = monoid
        self.accumulator = WeightedMomentAccMonoid(inner_axes)

    def to_execution(self, semantic: WeightedMoment) -> WeightedMoment:
        return semantic

    def to_semantic(self, execution: WeightedMoment) -> WeightedMoment:
        return execution

    def embed(
        self, execution: WeightedMoment, semantic_cotangent: WeightedMoment
    ) -> WeightedMomentAcc:
        del execution
        return WeightedMomentAcc(
            grad_weight=semantic_cotangent.weight,
            grad_moment=semantic_cotangent.moment,
        )

    def finalize(
        self,
        factor: WeightedMoment,
        accumulator: WeightedMomentAcc,
        *,
        prefix: WeightedMoment | None = None,
    ) -> WeightedMoment:
        del prefix
        return WeightedMoment(
            weight=where(factor.weight == factor.weight, accumulator.grad_weight, 0.0),
            moment=accumulator.grad_moment,
        )


def test_custom_record_algebra_authoring_and_laws():
    verify_algebra(CustomWeightedMomentAlgebra(("d",)), seed=11)
