"""Contraction-kind-aware numerical precision policies for tensor IR lowering."""

from __future__ import annotations

from dataclasses import dataclass

from .core import ContractionAxes, ContractionPrecision, TensorNode, TensorProgram


@dataclass(frozen=True)
class PrecisionPolicy:
    """Numerical contract separating matrix MMA precision from vector reductions.

    Matrix contractions (``gemm``, ``batched_gemm``) receive ``matmul_operand_dtype``
    and ``matmul_accumulator_dtype`` across forward maps, algebra folds/finalization,
    and reverse-mode VJPs. Vector reductions (``dot``, ``batched_dot``, ``gemv``,
    ``batched_gemv``—such as ``LogWeightedSum.embed``'s ``dO · O``) retain exact
    accumulator-precision multiply-reduce unless ``vector_operand_dtype`` is set.
    """

    matmul_operand_dtype: str | None = None
    matmul_accumulator_dtype: str | None = "float32"
    allow_matmul_rounding: bool = False
    vector_operand_dtype: str | None = None

    def __post_init__(self) -> None:
        floating = {"float16", "bfloat16", "float32", "float64"}
        for name, dtype in (
            ("matmul_operand_dtype", self.matmul_operand_dtype),
            ("matmul_accumulator_dtype", self.matmul_accumulator_dtype),
            ("vector_operand_dtype", self.vector_operand_dtype),
        ):
            if dtype is not None and dtype not in floating:
                raise ValueError(
                    f"{name} must be a floating-point dtype, got {dtype!r}"
                )

    def default_result_dtype(
        self, axes: ContractionAxes, lhs_dtype: str
    ) -> str:
        if (
            axes.kind in {"gemm", "batched_gemm"}
            and self.matmul_accumulator_dtype is not None
        ):
            return self.matmul_accumulator_dtype
        return lhs_dtype

    def for_contraction(
        self, axes: ContractionAxes, result_dtype: str
    ) -> ContractionPrecision | None:
        if axes.kind in {"gemm", "batched_gemm"}:
            if (
                self.matmul_operand_dtype is None
                and self.matmul_accumulator_dtype is None
            ):
                return None
            return ContractionPrecision(
                operand_dtype=self.matmul_operand_dtype,
                accumulator_dtype=self.matmul_accumulator_dtype or result_dtype,
                allow_operand_rounding=self.allow_matmul_rounding,
            )
        if self.vector_operand_dtype is not None:
            return ContractionPrecision(
                operand_dtype=self.vector_operand_dtype,
                accumulator_dtype=result_dtype,
                allow_operand_rounding=self.allow_matmul_rounding,
            )
        return None


def apply_precision_policy(
    program: TensorProgram, policy: PrecisionPolicy | None
) -> TensorProgram:
    """Attach ``policy`` to contraction nodes lacking an explicit precision contract."""
    if policy is None:
        return program
    nodes: list[TensorNode] = []
    changed = False
    for node in program.nodes:
        if node.op in {"contract", "contract_accumulate"}:
            attrs = dict(node.attributes)
            if attrs.get("precision") is None:
                partition = attrs["contraction_axes"]
                if not isinstance(partition, ContractionAxes):
                    raise TypeError("contract node has invalid axis metadata")
                resolved = policy.for_contraction(partition, node.dtype)
                if resolved is not None:
                    if (
                        resolved.accumulator_dtype is not None
                        and resolved.accumulator_dtype != node.dtype
                    ):
                        raise ValueError(
                            "contraction result dtype disagrees with PrecisionPolicy "
                            f"accumulator dtype: {node.dtype!r} != {resolved.accumulator_dtype!r}"
                        )
                    if (
                        resolved.operand_dtype is not None
                        and not resolved.allow_operand_rounding
                        and any(
                            program.nodes[in_id].dtype != resolved.operand_dtype
                            for in_id in node.inputs[:2]
                        )
                    ):
                        raise ValueError(
                            "contraction operand dtype differs from PrecisionPolicy; "
                            "use allow_matmul_rounding=True or explicit casts"
                        )
                    new_attrs = tuple(
                        (k, resolved if k == "precision" else v)
                        for k, v in node.attributes
                    )
                    if "precision" not in attrs:
                        new_attrs = (*node.attributes, ("precision", resolved))
                    node = TensorNode(
                        id=node.id,
                        op=node.op,
                        inputs=node.inputs,
                        axes=node.axes,
                        dtype=node.dtype,
                        attributes=new_attrs,
                    )
                    changed = True
        nodes.append(node)
    if not changed:
        return program
    return TensorProgram(
        program.axes, tuple(nodes), program.outputs, axis_aliases=program.axis_aliases
    )


__all__ = ["PrecisionPolicy", "apply_precision_policy"]
