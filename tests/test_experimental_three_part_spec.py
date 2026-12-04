"""Tests for the 3-part FoldSpec/shape_polynomial/@fold surface and PrecisionPolicy."""

import pytest
import torch

from cutilereduce.core.poly import mono
from cutilereduce.experimental import (
    Add,
    ContractionPrecision,
    CpuBackend,
    CpuTarget,
    FoldSpec,
    LogSumExp,
    LogWeightedSum,
    PrecisionPolicy,
    TensorSpec,
    fold,
    jit_fold,
)
from cutilereduce.experimental.algebra import LWSFactor
from cutilereduce.experimental.ir import contract


def test_fold_spec_inner_axes_and_shape_polynomial():
    spec = FoldSpec(
        inputs={
            "query": TensorSpec(("h", "l", "g", "d"), "bfloat16"),
            "key": TensorSpec(("h", "r", "d"), "bfloat16"),
            "value": TensorSpec(("h", "r", "d"), "bfloat16"),
        },
        batch_axes=("h", "l", "g"),
        fold_axes=("r",),
    )
    assert spec.resolved_inner_axes == ("d",)
    assert spec.axes == ("h", "l", "g", "r", "d")
    expected_poly = mono(1, h=1, l=1, g=1, d=1) + mono(2, h=1, r=1, d=1)
    assert spec.shape_polynomial() == expected_poly
    assert set(spec.inputs) == {"query", "key", "value"}

    explicit = FoldSpec(
        inputs=spec.inputs,
        batch_axes=("h", "l", "g"),
        fold_axes=("r",),
        inner_axes=("d",),
    )
    explicit.check()
    assert explicit.resolved_inner_axes == ("d",)

    with pytest.raises(ValueError, match="inner axes cannot overlap"):
        FoldSpec(
            inputs=spec.inputs,
            batch_axes=("h", "l", "g"),
            fold_axes=("r",),
            inner_axes=("r", "d"),
        ).check()

    with pytest.raises(ValueError, match="explicit inner_axes"):
        FoldSpec(
            inputs=spec.inputs,
            batch_axes=("h", "l", "g"),
            fold_axes=("r",),
            inner_axes=("d", "extra"),
        ).check()


def test_decorator_auto_binds_inner_axes_and_coerces_returns():
    # LogWeightedSum() with omitted value_axes + 1-arg map + 1-arg read
    attn_spec = FoldSpec(
        inputs={
            "query": TensorSpec(("b", "l", "dqk")),
            "key": TensorSpec(("b", "r", "dqk")),
            "value": TensorSpec(("b", "r", "dv")),
        },
        batch_axes=("b", "l"),
        fold_axes=("r",),
    )

    @fold(spec=attn_spec, algebra=LogWeightedSum(), read=lambda s: s.value)
    def attn(inputs):
        scores = contract(inputs["query"], inputs["key"], over="dqk")
        return LWSFactor(log_weight=scores, value=inputs["value"])

    program = attn.lower(backward=True)
    assert dict(program.project_output.results) == {
        "value": program.project_output.results[0][1]
    }
    out_node = program.project_output.nodes[program.project_output.results[0][1]]
    assert out_node.axes == ("b", "l", "dv")

    # Plain TensorValue return with Add() auto-binding vector inner axis ("d",) and read=None
    sum_spec = FoldSpec(
        inputs={"x": TensorSpec(("b", "r", "d"))},
        batch_axes=("b",),
        fold_axes=("r",),
    )

    @fold(spec=sum_spec, algebra=Add())
    def vec_sum(inputs):
        return inputs["x"] * 2.0

    sum_prog = vec_sum.lower(backward=True)
    sum_out = sum_prog.project_output.nodes[sum_prog.project_output.results[0][1]]
    assert sum_out.axes == ("b", "d")

    # Plain TensorValue return with LogSumExp()
    lse_spec = FoldSpec(
        inputs={"logits": TensorSpec(("b", "r"))},
        batch_axes=("b",),
        fold_axes=("r",),
    )

    @fold(spec=lse_spec, algebra=LogSumExp())
    def row_lse(inputs):
        return inputs["logits"]

    lse_prog = row_lse.lower(backward=True)
    assert lse_prog.project_output.nodes[lse_prog.project_output.results[0][1]].axes == ("b",)


def test_kind_aware_precision_policy_preserves_embed_dot_and_covers_vjp():
    spec = FoldSpec(
        inputs={
            "query": TensorSpec(("h", "l", "g", "dqk"), "bfloat16"),
            "key": TensorSpec(("h", "r", "dqk"), "bfloat16"),
            "value": TensorSpec(("h", "r", "dv"), "bfloat16"),
        },
        batch_axes=("h", "l", "g"),
        fold_axes=("r",),
    )
    policy = PrecisionPolicy(
        matmul_operand_dtype="bfloat16",
        matmul_accumulator_dtype="float32",
        allow_matmul_rounding=True,
    )
    expected_mma = ContractionPrecision(
        operand_dtype="bfloat16",
        accumulator_dtype="float32",
        allow_operand_rounding=True,
    )

    @fold(
        spec=spec,
        algebra=LogWeightedSum(),
        read=lambda s: s.value,
        precision=policy,
    )
    def bf16_attn(inputs):
        # No manual dtype="float32" needed on contract; PrecisionPolicy supplies FP32 accumulator!
        scores = contract(inputs["query"], inputs["key"], over="dqk")
        return LWSFactor(log_weight=scores, value=inputs["value"].cast("float32"))

    program = bf16_attn.lower(backward=True)

    # 1. Forward map_fold and map_fold_combine GEMMs get BF16xBF16->FP32 MMA precision
    for region in (program.map_fold, program.map_fold_combine):
        gemms = [
            n
            for n in region.nodes
            if n.op in {"contract", "contract_accumulate"}
        ]
        assert len(gemms) == 2
        for node in gemms:
            assert node.attribute("implementation") == "batched_gemm"
            assert node.attribute("precision") == expected_mma
            assert node.dtype == "float32"

    # 2. Backward embed_output_vjp's batched_dot (dO · O) MUST remain exact FP32 (precision=None)!
    assert program.embed_output_vjp is not None
    embed_contracts = [
        n for n in program.embed_output_vjp.nodes if n.op == "contract"
    ]
    assert len(embed_contracts) == 1
    assert embed_contracts[0].attribute("implementation") == "batched_dot"
    assert dict(embed_contracts[0].attributes).get("precision") is None
    assert embed_contracts[0].dtype == "float32"

    # 3. Backward finalize (recomputed Q @ K^T, dO @ V^T, dV = P^T @ dO, dQ = dS @ K, dK = dS^T @ Q) ALL 5 GEMMs get MMA precision!
    assert program.map_finalize_map_vjp is not None
    bwd_contracts = [
        n
        for n in program.map_finalize_map_vjp.nodes
        if n.op in {"contract", "contract_accumulate"}
    ]
    assert len(bwd_contracts) == 5
    for node in bwd_contracts:
        assert node.attribute("implementation") == "batched_gemm"
        assert node.attribute("precision") == expected_mma
        assert node.dtype == "float32"


def test_jit_fold_executes_and_differentiates_on_cpu():
    spec = FoldSpec(
        inputs={"x": TensorSpec(("b", "r"))},
        batch_axes=("b",),
        fold_axes=("r",),
    )

    @fold(spec=spec, algebra=LogSumExp())
    def fast_lse(inputs):
        return inputs["logits" if "logits" in inputs else "x"]

    fn = jit_fold(
        fast_lse,
        backend=CpuBackend(),
        hardware=CpuTarget("test", 1, 32, 64),
        backward=True,
    )
    x = torch.randn(3, 5, requires_grad=True)
    y = fn(x)
    torch.testing.assert_close(y, torch.logsumexp(x, dim=-1))
    grad_x, = torch.autograd.grad(y.sum(), (x,))
    torch.testing.assert_close(grad_x, torch.softmax(x, dim=-1))
