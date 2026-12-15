"""Tests for Phase-1 contraction K-tiling and Strategy-1 inner-axis backward tiling."""

from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from cutilereduce import (
    Add,
    CuTileBackend,
    CuTileTarget,
    FoldSpec,
    LogSumExp,
    LogWeightedSum,
    PrecisionPolicy,
    Product,
    TensorSpec,
    fold,
)
from cutilereduce.algebra.add import ScalarRecord
from cutilereduce.algebra.lws import LWSFactor
from cutilereduce.backends.cutile.codegen import (
    emit_cutile_backward_source,
    emit_cutile_source,
)
from cutilereduce.backends.cutile.runtime import compile_cutile_realization
from cutilereduce.backends.cutile.schedule import specialize_cutile_schedule
from cutilereduce.ir import (
    axis_index,
    build_inner_axis_plan,
    cast,
    contract,
    inner_axis_roles,
    where,
)
from cutilereduce.planning.analysis import PlanningProblem, ScheduleCandidate
from cutilereduce.planning.driver import analyze
from cutilereduce.planning.primitives import FoldMode
from cutilereduce.planning.templates import build_schedule_space


def _xentropy_bf16_op():
    spec = FoldSpec(
        {
            "context": TensorSpec(("l", "d"), "bfloat16"),
            "weights": TensorSpec(("v", "d"), "bfloat16"),
            "target": TensorSpec(("l",), "int64"),
        },
        batch_axes=("l",),
        fold_axes=("v",),
    )
    alg = Product(normalizer=LogSumExp(), target=Add())

    @fold(
        spec=spec,
        algebra=alg,
        read=lambda s: s["normalizer"].value - s["target"].value,
        precision=PrecisionPolicy(
            matmul_operand_dtype="bfloat16",
            matmul_accumulator_dtype="float32",
            allow_matmul_rounding=True,
        ),
    )
    def op(inputs):
        logits = contract(
            inputs["context"], inputs["weights"], over=("d",), dtype="float32"
        )
        return alg.value(
            normalizer=ScalarRecord(value=logits),
            target=ScalarRecord(
                value=where(axis_index("v") == inputs["target"], logits, 0.0)
            ),
        )

    return op


def _attention_bf16_op(*, causal: bool = False, dqk: int = 256):
    spec = FoldSpec(
        {
            "query": TensorSpec(("h", "l", "dqk"), "bfloat16"),
            "key": TensorSpec(("h", "r", "dqk"), "bfloat16"),
            "value": TensorSpec(("h", "r", "dv"), "bfloat16"),
        },
        batch_axes=("h", "l"),
        fold_axes=("r",),
    )

    @fold(
        spec=spec,
        algebra=LogWeightedSum(("dv",)),
        read=lambda s: s.value,
        precision=PrecisionPolicy(
            matmul_operand_dtype="bfloat16",
            matmul_accumulator_dtype="float32",
            allow_matmul_rounding=True,
        ),
    )
    def op(inputs):
        scores = contract(
            inputs["query"], inputs["key"], over=("dqk",), dtype="float32"
        ) * (dqk**-0.5)
        if causal:
            scores = where(axis_index("r") <= axis_index("l"), scores, float("-inf"))
        return LWSFactor(log_weight=scores, value=cast(inputs["value"], "float32"))

    return op


def _test_hw() -> CuTileTarget:
    return CuTileTarget(
        "test_sm120",
        84,
        contraction_flops_per_second=2.25e14,
        scalar_ops_per_second=5.6e13,
        transcendental_ops_per_second=7.0e12,
        bytes_per_second=9.6e11,
    )


def test_target_neutral_inner_axis_classification_and_plan():
    xe_prog = _xentropy_bf16_op().lower()
    fwd_roles = inner_axis_roles(
        xe_prog.map_fold_combine, ("d",), global_arguments=frozenset(xe_prog.spec.inputs)
    )
    bwd_globals = frozenset(n for n, _ in xe_prog.map_finalize_map_vjp.arguments)
    bwd_roles = inner_axis_roles(
        xe_prog.map_finalize_map_vjp, ("d",), global_arguments=bwd_globals
    )
    assert fwd_roles == {"d": "reduce_only"}
    assert bwd_roles == {"d": "reduce_and_free"}

    bwd_plan = build_inner_axis_plan(
        xe_prog.map_finalize_map_vjp, ("d",), global_arguments=bwd_globals
    )
    assert bwd_plan.tiled_arguments == ("context", "weights")
    assert len(bwd_plan.reduction_sites) == 1
    assert bwd_plan.reduction_sites[0][1].k_axes == ("d",)
    assert len(bwd_plan.phase2_groups) == 1
    assert bwd_plan.phase2_groups[0].out_axes == ("d",)
    assert [r[0] for r in bwd_plan.phase2_groups[0].results] == [
        "partial_grad_input.context",
        "partial_grad_input.weights",
    ]

    attn_prog = _attention_bf16_op(dqk=256).lower()
    attn_fwd_roles = inner_axis_roles(
        attn_prog.map_fold_combine,
        ("dqk", "dv"),
        global_arguments=frozenset(attn_prog.spec.inputs),
    )
    assert attn_fwd_roles["dqk"] == "reduce_only"
    assert attn_fwd_roles["dv"] == "unsupported"
    with pytest.raises(ValueError, match="non-global argument"):
        build_inner_axis_plan(
            attn_prog.map_fold_combine,
            ("dv",),
            global_arguments=frozenset(attn_prog.spec.inputs),
        )


def test_planner_inner_axis_costing_and_batched_parity():
    backend = CuTileBackend()
    op = _xentropy_bf16_op()
    sizes = {"l": 256, "d": 512, "v": 512}
    prep = backend.specialize(op.lower(), _test_hw(), sizes=sizes)
    prob = PlanningProblem(prep.program, prep.analytical_target, dict(prep.sizes))

    assert prob.forward_tilable_inner_axes == ("d",)
    assert prob.backward_tilable_inner_axes == ("d",)

    # Default domain for D=512 (> 128) automatically searches power-of-two inner tiles.
    assert prob._default_inner_tile_domain("d") == (16, 32, 64, 128)

    # Batched vs scalar parity across untiled and tiled inner-axis candidates.
    domains = {
        "tile.l": (64,),
        "tile.v": (64,),
        "tile.d": (64, 128, 512),
        "backward_tile.l": (64,),
        "backward_tile.v": (64,),
        "backward_tile.d": (64, 128, 512),
    }
    batched = prob.sweep(backward=True, max_candidates=64, batch_size=11, parameter_domains=domains)
    scalar = prob.sweep(backward=True, max_candidates=64, batched=False, parameter_domains=domains)
    assert len(batched.estimates) == len(scalar.estimates) > 0
    for est_b, est_s in zip(batched.estimates, scalar.estimates, strict=True):
        assert est_b.candidate == est_s.candidate
        np.testing.assert_allclose(
            float(est_b.cost.estimated_seconds),
            float(est_s.cost.estimated_seconds),
            rtol=1e-12,
        )
        np.testing.assert_allclose(
            float(est_b.cost.resident_bytes_upper_bound),
            float(est_s.cost.resident_bytes_upper_bound),
            rtol=1e-12,
        )

    # Tiling D=512 -> BD=64 strictly reduces resident_bytes_upper_bound compared to untiled D=512.
    tiled_est = prob.evaluate(
        ScheduleCandidate(
            "online",
            (("tile.l", 64), ("tile.v", 64), ("tile.d", 64), ("backward_tile.d", 64)),
            True,
            "v",
        )
    )
    untiled_est = prob.evaluate(
        ScheduleCandidate("online", (("tile.l", 64), ("tile.v", 64)), True, "v")
    )
    assert float(tiled_est.cost.resident_bytes_upper_bound) < float(
        untiled_est.cost.resident_bytes_upper_bound
    )


def test_cutile_inner_tiled_source_emission():
    backend = CuTileBackend()
    op = _xentropy_bf16_op()
    sizes = {"l": 256, "d": 512, "v": 512}
    prep = backend.specialize(op.lower(), _test_hw(), sizes=sizes)
    cand = ScheduleCandidate(
        "online",
        (("tile.l", 64), ("tile.v", 64), ("tile.d", 128), ("backward_tile.d", 128)),
        True,
        "v",
    )
    impl = backend.realize(prep, cand)
    fwd_src = emit_cutile_source(impl.forward, save_execution=True)
    bwd_src = emit_cutile_backward_source(impl.backward)

    assert "for inner_d_" in fwd_src
    assert "tile_context =" not in fwd_src
    assert "def map_finalize_phase1(" in bwd_src
    assert "def map_finalize_phase2_0(" in bwd_src
    assert "for inner_d_0 in range(4):" in bwd_src
    assert "prev_grad_context_0 = ct.load(grad_context," in bwd_src
    assert "ct.store(grad_context," in bwd_src
    assert "ct.atomic_add(grad_weights," in bwd_src
    assert "state_context_iter" not in bwd_src


def test_cutile_pipelined_cost_model_effects():
    from cutilereduce.backends.cutile.analysis import cutile_analytical_target

    op = _attention_bf16_op(causal=False, dqk=128)
    sizes = {"h": 8, "l": 2048, "r": 2048, "dqk": 128, "dv": 128}
    hw = _test_hw()
    target = cutile_analytical_target(hw, smem_per_sm=100 * 1024, pipeline_efficiency=0.85)
    assert target.model_metadata["name"] == "cutile_pipelined_v3"
    prob = PlanningProblem(op.lower(), target, sizes)

    # 1. Tensor Core MMA efficiency penalizes degenerate tile.r=1 vs tile.r=64.
    est_r1 = prob.evaluate(
        ScheduleCandidate("online", (("tile.h", 1), ("tile.l", 64), ("tile.r", 1)), False, None)
    ).cost
    est_r64 = prob.evaluate(
        ScheduleCandidate("online", (("tile.h", 1), ("tile.l", 64), ("tile.r", 64)), False, None)
    ).cost
    assert float(est_r1.stages[0].compute_seconds) > 10.0 * float(
        est_r64.stages[0].compute_seconds
    )

    # 2. SMEM overflow penalizes oversized tile.l=128, tile.r=128 (>100KB SMEM) vs smaller SMEM budget.
    tight_prob = PlanningProblem(
        op.lower(),
        cutile_analytical_target(hw, smem_per_sm=64 * 1024, pipeline_efficiency=0.85),
        sizes,
    )
    est_fit = tight_prob.evaluate(
        ScheduleCandidate("online", (("tile.h", 1), ("tile.l", 32), ("tile.r", 32)), False, None)
    ).cost
    est_spill = tight_prob.evaluate(
        ScheduleCandidate("online", (("tile.h", 1), ("tile.l", 128), ("tile.r", 128)), False, None)
    ).cost
    assert float(est_spill.estimated_seconds) > float(est_fit.estimated_seconds)

    # 3. Pipelining overlap reduces estimated time compared to pipeline_efficiency=0.
    nopipe_prob = PlanningProblem(
        op.lower(),
        cutile_analytical_target(hw, smem_per_sm=100 * 1024, pipeline_efficiency=0.0),
        sizes,
    )
    cand_pipe = ScheduleCandidate(
        "online", (("tile.h", 1), ("tile.l", 64), ("tile.r", 32)), False, None
    )
    assert float(prob.evaluate(cand_pipe).cost.estimated_seconds) < float(
        nopipe_prob.evaluate(cand_pipe).cost.estimated_seconds
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    ("length", "dim", "tile_d", "vocab", "loop_axis"),
    [
        (256, 512, 128, 512, "v"),
        (256, 512, 128, 512, "l"),
        (256, 768, 128, 512, "v"),
        (200, 300, 128, 300, "v"),
        (128, 2048, 128, 256, "l"),
    ],
)
def test_gpu_cutile_inner_tiled_xentropy_matches_torch(
    length: int, dim: int, tile_d: int, vocab: int, loop_axis: str
):
    backend = CuTileBackend()
    op = _xentropy_bf16_op()
    sizes = {"l": length, "d": dim, "v": vocab}
    cand = ScheduleCandidate(
        "online",
        (
            ("tile.l", 64),
            ("tile.v", 64),
            ("tile.d", tile_d),
            ("backward_tile.d", tile_d),
        ),
        True,
        loop_axis,
    )
    rep = analyze(op, sizes, backend=backend, hardware=_test_hw(), backward=True, candidates=[cand])
    fn = backend.compile(rep.realize(cand))

    torch.manual_seed(0)
    ctx = (
        torch.randn(length, dim, device="cuda", dtype=torch.bfloat16) * (dim**-0.5)
    ).requires_grad_()
    w = (
        torch.randn(vocab, dim, device="cuda", dtype=torch.bfloat16) * (dim**-0.5)
    ).requires_grad_()
    tgt = torch.randint(0, vocab, (length,), device="cuda", dtype=torch.int64)
    cot = torch.randn(length, device="cuda", dtype=torch.float32)

    out = fn(ctx, w, tgt)
    grads = torch.autograd.grad(out, (ctx, w), cot)
    ref_out = F.cross_entropy(ctx.float() @ w.float().T, tgt, reduction="none")
    ref_grads = torch.autograd.grad(ref_out, (ctx, w), cot)
    torch.cuda.synchronize()

    torch.testing.assert_close(out, ref_out, rtol=5e-2, atol=7e-2)
    for actual, expected in zip(grads, ref_grads, strict=True):
        torch.testing.assert_close(actual.float(), expected.float(), rtol=5e-2, atol=7e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    ("causal", "dqk", "dv", "family", "params", "loop_axis"),
    [
        (
            False,
            256,
            128,
            "online",
            (("tile.h", 1), ("tile.l", 64), ("tile.r", 64), ("tile.dqk", 64), ("backward_tile.dqk", 64), ("backward_tile.dv", 64)),
            "r",
        ),
        (
            False,
            256,
            64,
            "online",
            (("tile.h", 1), ("tile.l", 64), ("tile.r", 64), ("tile.dqk", 64), ("backward_tile.dqk", 64)),
            "l",
        ),
        (
            True,
            192,
            128,
            "online",
            (("tile.h", 1), ("tile.l", 64), ("tile.r", 64), ("tile.dqk", 64), ("backward_tile.dqk", 64), ("backward_tile.dv", 64)),
            "r",
        ),
        (
            False,
            256,
            64,
            "partial_fold",
            (("partition_count", 2), ("tile.h", 1), ("tile.l", 64), ("tile.r", 64), ("tile.dqk", 64), ("backward_tile.dqk", 64)),
            "r",
        ),
    ],
)
def test_gpu_cutile_inner_tiled_attention_matches_torch(
    causal: bool, dqk: int, dv: int, family: str, params: tuple, loop_axis: str
):
    backend = CuTileBackend()
    op = _attention_bf16_op(causal=causal, dqk=dqk)
    sizes = {"h": 2, "l": 128, "r": 128, "dqk": dqk, "dv": dv}
    cand = ScheduleCandidate(family, params, True, loop_axis)
    rep = analyze(op, sizes, backend=backend, hardware=_test_hw(), backward=True, candidates=[cand])
    fn = backend.compile(rep.realize(cand))

    torch.manual_seed(1)
    q = torch.randn(2, 128, dqk, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(2, 128, dqk, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    v = torch.randn(2, 128, dv, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    cot = torch.randn(2, 128, dv, device="cuda", dtype=torch.float32)

    out = fn(q, k, v)
    grads = torch.autograd.grad(out, (q, k, v), cot)
    scores = torch.einsum("hld,hrd->hlr", q.float(), k.float()) * (dqk**-0.5)
    if causal:
        mask = torch.arange(128, device="cuda")[None, :] <= torch.arange(128, device="cuda")[:, None]
        scores = scores.masked_fill(~mask, float("-inf"))
    ref_out = torch.einsum("hlr,hrv->hlv", scores.softmax(-1), v.float())
    ref_grads = torch.autograd.grad(ref_out, (q, k, v), cot)
    torch.cuda.synchronize()

    torch.testing.assert_close(out, ref_out, rtol=5e-2, atol=7e-2)
    for actual, expected in zip(grads, ref_grads, strict=True):
        torch.testing.assert_close(actual.float(), expected.float(), rtol=5e-2, atol=7e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_gpu_cutile_full_mode_k_tiled():
    op = _attention_bf16_op(causal=False, dqk=256)
    prog = op.lower()
    sizes = {"h": 2, "l": 64, "r": 64, "dqk": 256, "dv": 64}
    fwd_sched = specialize_cutile_schedule(
        prog,
        build_schedule_space(prog).forward[0],
        sizes,
        tiles={"h": 1, "l": 64, "r": 64, "dqk": 64},
        mode=FoldMode.FULL,
    )
    fn = compile_cutile_realization(prog, sizes, fwd_sched)
    torch.manual_seed(2)
    q = torch.randn(2, 64, 256, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(2, 64, 256, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(2, 64, 64, device="cuda", dtype=torch.bfloat16)
    out = fn(q, k, v)
    ref = torch.einsum(
        "hlr,hrv->hlv",
        (torch.einsum("hld,hrd->hlr", q.float(), k.float()) * (256**-0.5)).softmax(-1),
        v.float(),
    )
    torch.cuda.synchronize()
    torch.testing.assert_close(out, ref, rtol=5e-2, atol=7e-2)
