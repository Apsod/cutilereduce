"""Tests for multi-axis 2-stage chunked-frontier backward and L2-aware GPU costing."""

from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from cutilereduce import CuTileTarget
from cutilereduce.backends.cutile.analysis import cutile_analytical_target
from cutilereduce.backends.cutile.codegen import emit_cutile_backward_source
from cutilereduce.backends.cutile.runtime import (
    compile_cutile_candidate,
    realize_cutile_candidate,
)
from cutilereduce.backends.reference import execute_primitive_plan_with_backward
from cutilereduce.ir import (
    build_chunked_frontier_plan,
    extract_chunked_frontier_subregions,
)
from cutilereduce.planning.analysis import (
    PlanningProblem,
    ScheduleCandidate,
    supports_chunked_frontier,
)
from cutilereduce.planning.primitives import (
    ChunkedFrontierStage,
    FoldMode,
    MapFoldStage,
    MapStage,
    PrimitivePlan,
)
from cutilereduce.planning.scheduled import ScheduledAxis

from tests.test_inner_tiling import _attention_bf16_op, _xentropy_bf16_op


def _rtx5080_hw(*, l2_bytes: int | None = 64 * 1024 * 1024) -> CuTileTarget:
    return CuTileTarget(
        "test_sm120",
        84,
        contraction_flops_per_second=2.25e14,
        scalar_ops_per_second=5.6e13,
        transcendental_ops_per_second=7.0e12,
        bytes_per_second=9.6e11,
        smem_per_sm=102400,
        l2_bytes=l2_bytes,
    )


def test_chunked_frontier_ir_decomposition_xentropy_and_attention():
    xe = _xentropy_bf16_op().lower()
    assert supports_chunked_frontier(xe)
    xe_bwd = xe.map_finalize_map_vjp
    assert xe_bwd is not None
    xe_globals = frozenset(n for n, _ in xe_bwd.arguments)
    xe_plan = build_chunked_frontier_plan(
        xe_bwd, ("l", "v"), ("d",), global_arguments=xe_globals
    )
    assert len(xe_plan.frontier_values) == 1
    fv = xe_plan.frontier_values[0]
    assert set(fv.axes) == {"l", "v"}
    assert fv.ir_dtype == "float32"
    assert fv.storage_dtype == "bfloat16"
    assert len(xe_plan.stage2_groups) == 2
    by_dest = {
        g.results[0][0].removeprefix("partial_grad_input."): g
        for g in xe_plan.stage2_groups
    }
    assert by_dest["context"].grid_outer_axes == ("l",)
    assert by_dest["context"].grid_inner_axes == ("d",)
    assert by_dest["context"].k_outer_axes == ("v",)
    assert by_dest["weights"].grid_outer_axes == ("v",)
    assert by_dest["weights"].grid_inner_axes == ("d",)
    assert by_dest["weights"].k_outer_axes == ("l",)

    p1_reg, s2_regs = extract_chunked_frontier_subregions(xe_bwd, xe_plan)
    assert any(name.startswith("frontier.") for name, _ in p1_reg.results)
    assert set(s2_regs) == {g.name for g in xe_plan.stage2_groups}

    attn = _attention_bf16_op(causal=True, dqk=256).lower()
    assert supports_chunked_frontier(attn)
    attn_bwd = attn.map_finalize_map_vjp
    assert attn_bwd is not None
    attn_globals = frozenset(n for n, _ in attn_bwd.arguments)
    attn_plan = build_chunked_frontier_plan(
        attn_bwd, ("h", "l", "r"), ("dqk", "dv"), global_arguments=attn_globals
    )
    assert len(attn_plan.frontier_values) >= 1
    assert len(attn_plan.stage2_groups) == 3
    attn_by_dest = {
        g.results[0][0].removeprefix("partial_grad_input."): g
        for g in attn_plan.stage2_groups
    }
    assert attn_by_dest["query"].grid_outer_axes == ("h", "l")
    assert attn_by_dest["query"].k_outer_axes == ("r",)
    assert attn_by_dest["key"].grid_outer_axes == ("h", "r")
    assert attn_by_dest["key"].k_outer_axes == ("l",)
    assert attn_by_dest["value"].grid_outer_axes == ("h", "r")
    assert attn_by_dest["value"].grid_inner_axes == ("dv",)
    assert attn_by_dest["value"].k_outer_axes == ("l",)

    # Reject empty inner axes.
    with pytest.raises(ValueError, match="tiled inner output group"):
        build_chunked_frontier_plan(
            xe_bwd, ("l", "v"), (), global_arguments=xe_globals
        )


@pytest.mark.parametrize(
    ("sizes", "chunks", "tiles"),
    [
        ({"l": 64, "d": 64, "v": 128}, {"l": 32, "v": 128}, {"l": 16, "v": 32, "d": 32}),
        ({"l": 64, "d": 64, "v": 128}, {"l": 64, "v": 64}, {"l": 16, "v": 32, "d": 32}),
        ({"l": 64, "d": 64, "v": 128}, {"l": 32, "v": 64}, {"l": 16, "v": 32, "d": 32}),
        ({"l": 50, "d": 48, "v": 70}, {"l": 32, "v": 32}, {"l": 16, "v": 16, "d": 16}),
    ],
)
def test_reference_interpreter_chunked_frontier_xentropy(sizes, chunks, tiles):
    program = _xentropy_bf16_op().lower()
    plan = PrimitivePlan(
        stages=(
            MapFoldStage(
                name="map_fold_online",
                region="map_fold_combine",
                batch_axes=(ScheduledAxis("l", tiles["l"], sizes["l"]),),
                fold_axis=ScheduledAxis("v", tiles["v"], sizes["v"]),
                mode=FoldMode.ONLINE,
                epilogue_region="project_output",
                save_carrier=True,
                direction="forward",
                inner_tiles=(("d", tiles["d"]),),
            ),
            MapStage(
                name="embed_output_vjp",
                region="embed_output_vjp",
                axes=(ScheduledAxis("l", tiles["l"], sizes["l"]),),
                direction="backward",
                scope_name="embed_owner",
            ),
            ChunkedFrontierStage(
                name="map_finalize_map_vjp",
                region="map_finalize_map_vjp",
                chunk_axes=(
                    ScheduledAxis("l", chunks["l"], sizes["l"]),
                    ScheduledAxis("v", chunks["v"], sizes["v"]),
                ),
                outer_tiles=(("l", tiles["l"]), ("v", tiles["v"])),
                inner_tiles=(("d", tiles["d"]),),
                direction="backward",
            ),
        ),
        sizes=tuple(sizes.items()),
    )
    torch.manual_seed(7)
    x = (torch.randn(sizes["l"], sizes["d"]) * 0.1).to(torch.bfloat16)
    w = (torch.randn(sizes["v"], sizes["d"]) * 0.1).to(torch.bfloat16)
    t = torch.randint(0, sizes["v"], (sizes["l"],), dtype=torch.int64)
    g = torch.randn(sizes["l"], dtype=torch.float32)

    out, grads = execute_primitive_plan_with_backward(
        program, plan, {"context": x, "weights": w, "target": t}, {"value": g}
    )

    x_ref = x.float().requires_grad_(True)
    w_ref = w.float().requires_grad_(True)
    loss = F.cross_entropy(x_ref @ w_ref.T, t, reduction="none")
    loss.backward(g)
    torch.testing.assert_close(next(iter(out.values())), loss, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(grads["context"].float(), x_ref.grad, rtol=3e-2, atol=3e-2)
    torch.testing.assert_close(grads["weights"].float(), w_ref.grad, rtol=3e-2, atol=3e-2)


def test_validation_canonicalization_and_batched_sweep_parity():
    program = _xentropy_bf16_op().lower()
    target = cutile_analytical_target(_rtx5080_hw())
    sizes = {"l": 256, "d": 256, "v": 512}
    prob = PlanningProblem(program, target, sizes=sizes)

    # 1-chunk full-frontier must NOT collapse back to Strategy-1 in canonical_candidate.
    full_frontier = ScheduleCandidate(
        "online",
        (
            ("backward_frontier", 2),
            ("backward_tile.d", 64),
            ("backward_tile.l", 64),
            ("backward_tile.v", 64),
            ("chunk.l", 256),
            ("chunk.v", 512),
            ("tile.d", 64),
            ("tile.l", 64),
            ("tile.v", 64),
        ),
        backward=True,
        loop_axis="l",
    )
    canon = prob.canonical_candidate(full_frontier)
    cparams = dict(canon.parameters)
    assert cparams["backward_frontier"] == 2
    assert "chunk.l" not in cparams
    assert "chunk.v" not in cparams
    assert canon.loop_axis == "v"

    # Reject chunk.<axis> without backward_frontier=2.
    bad_no_mode = ScheduleCandidate(
        "online",
        (("chunk.l", 128), ("tile.d", 64), ("tile.l", 64), ("tile.v", 64)),
        backward=True,
        loop_axis="v",
    )
    with pytest.raises(ValueError, match="backward_frontier=2"):
        prob.validate_candidate(bad_no_mode)

    # Reject chunk not a multiple of backward_tile.
    bad_chunk = ScheduleCandidate(
        "online",
        (
            ("backward_frontier", 2),
            ("chunk.l", 96),
            ("tile.d", 64),
            ("tile.l", 64),
            ("tile.v", 64),
        ),
        backward=True,
        loop_axis="v",
    )
    with pytest.raises(ValueError, match="multiple of backward_tile.l"):
        prob.validate_candidate(bad_chunk)

    # Verify auxiliary_peak_bytes counts ONE F_chunk buffer, not num_chunks copies.
    c_128 = ScheduleCandidate(
        "online",
        (
            ("backward_frontier", 2),
            ("backward_tile.d", 64),
            ("backward_tile.l", 64),
            ("backward_tile.v", 64),
            ("chunk.l", 128),
            ("tile.d", 64),
            ("tile.l", 64),
            ("tile.v", 64),
        ),
        backward=True,
        loop_axis="v",
    )
    est_128 = prob.evaluate(c_128)
    assert est_128.accepted
    # F_chunk = 128 * 512 * 2 B = 131072 B; FP32 grad_weights = 512 * 256 * 4 B = 524288 B.
    f_chunk_bytes = 128 * 512 * 2
    fp32_gw_bytes = 512 * 256 * 4
    assert float(est_128.cost.auxiliary_peak_bytes) >= f_chunk_bytes + fp32_gw_bytes
    assert float(est_128.cost.auxiliary_peak_bytes) < 2 * f_chunk_bytes + fp32_gw_bytes + 65536

    # Batched vs scalar sweep parity (rtol=1e-12).
    domains = {
        "tile.l": (64,),
        "tile.v": (64, 128),
        "tile.d": (64,),
        "backward_tile.l": (64,),
        "backward_tile.v": (64, 128),
        "backward_tile.d": (64,),
        "backward_frontier": (1, 2),
        "chunk.l": (128, 256),
        "chunk.v": (256, 512),
    }
    batched = prob.sweep(backward=True, parameter_domains=domains, batched=True)
    scalar = prob.sweep(backward=True, parameter_domains=domains, batched=False)
    assert len(batched.estimates) == len(scalar.estimates) > 4
    for b_est, s_est in zip(batched.estimates, scalar.estimates, strict=True):
        assert b_est.candidate == s_est.candidate
        assert b_est.accepted == s_est.accepted
        if b_est.accepted:
            np.testing.assert_allclose(
                float(b_est.cost.estimated_seconds),
                float(s_est.cost.estimated_seconds),
                rtol=1e-12,
                atol=0.0,
            )
            np.testing.assert_allclose(
                float(b_est.cost.backward_seconds),
                float(s_est.cost.backward_seconds),
                rtol=1e-12,
                atol=0.0,
            )
            np.testing.assert_allclose(
                float(b_est.cost.auxiliary_peak_bytes),
                float(s_est.cost.auxiliary_peak_bytes),
                rtol=1e-12,
                atol=0.0,
            )


def test_l2_cost_model_prefers_chunked_frontier_at_large_d():
    program = _xentropy_bf16_op().lower()
    target = cutile_analytical_target(_rtx5080_hw(l2_bytes=64 * 1024 * 1024))
    sizes = {"l": 2048, "d": 4096, "v": 16384}
    prob = PlanningProblem(program, target, sizes=sizes)

    strat1 = prob.evaluate(
        ScheduleCandidate(
            "partial_fold",
            (
                ("backward_tile.d", 64),
                ("backward_tile.l", 64),
                ("backward_tile.v", 128),
                ("partition_count", 4),
                ("tile.d", 64),
                ("tile.l", 64),
                ("tile.v", 128),
            ),
            backward=True,
            loop_axis="l",
        )
    )
    cf_tiny = prob.evaluate(
        ScheduleCandidate(
            "partial_fold",
            (
                ("backward_frontier", 2),
                ("backward_tile.d", 64),
                ("backward_tile.l", 64),
                ("backward_tile.v", 128),
                ("chunk.l", 64),
                ("partition_count", 4),
                ("tile.d", 64),
                ("tile.l", 64),
                ("tile.v", 128),
            ),
            backward=True,
            loop_axis="v",
        )
    )
    cf_512 = prob.evaluate(
        ScheduleCandidate(
            "partial_fold",
            (
                ("backward_frontier", 2),
                ("backward_tile.d", 64),
                ("backward_tile.l", 64),
                ("backward_tile.v", 128),
                ("chunk.l", 512),
                ("partition_count", 4),
                ("tile.d", 64),
                ("tile.l", 64),
                ("tile.v", 128),
            ),
            backward=True,
            loop_axis="v",
        )
    )
    cf_2d = prob.evaluate(
        ScheduleCandidate(
            "partial_fold",
            (
                ("backward_frontier", 2),
                ("backward_tile.d", 64),
                ("backward_tile.l", 64),
                ("backward_tile.v", 128),
                ("chunk.l", 512),
                ("chunk.v", 8192),
                ("partition_count", 4),
                ("tile.d", 64),
                ("tile.l", 64),
                ("tile.v", 128),
            ),
            backward=True,
            loop_axis="v",
        )
    )
    assert all(e.accepted for e in (strat1, cf_tiny, cf_512, cf_2d))
    assert float(cf_512.cost.backward_seconds) < float(strat1.cost.backward_seconds)
    assert float(cf_512.cost.backward_seconds) < float(cf_tiny.cost.backward_seconds)
    assert float(cf_2d.cost.backward_seconds) < float(strat1.cost.backward_seconds)


def test_stagewise_analyze_assembles_independent_forward_and_backward():
    from cutilereduce import CuTileBackend
    from cutilereduce.planning.driver import analyze

    op = _xentropy_bf16_op()
    hw = _rtx5080_hw(l2_bytes=64 * 1024 * 1024)
    sizes = {"l": 2048, "d": 4096, "v": 16384}
    report = analyze(
        op,
        sizes,
        backend=CuTileBackend(),
        hardware=hw,
        backward=True,
        stagewise=True,
        max_candidates=20000,
    )
    assert report.sweep.evaluation_metadata.get("search_space") == "stage_union"
    assert not report.sweep.truncated
    best = report.best_candidate()
    params = dict(best.parameters)
    assert best.family == "partial_fold"
    assert params.get("backward_frontier") == 2
    assert params.get("tile.d", 64) >= 32
    assert report.problem.evaluate(best).accepted


def test_emitted_chunked_frontier_source_has_no_atomics():
    program = _xentropy_bf16_op().lower()
    target = cutile_analytical_target(_rtx5080_hw())
    prob = PlanningProblem(program, target, sizes={"l": 256, "d": 256, "v": 512})
    cand = ScheduleCandidate(
        "online",
        (
            ("backward_frontier", 2),
            ("backward_tile.d", 64),
            ("backward_tile.l", 64),
            ("backward_tile.v", 64),
            ("chunk.l", 128),
            ("tile.d", 64),
            ("tile.l", 64),
            ("tile.v", 64),
        ),
        backward=True,
        loop_axis="v",
    )
    _, backward = realize_cutile_candidate(prob, cand)
    assert backward is not None
    src = emit_cutile_backward_source(backward)
    assert "def map_finalize_frontier(" in src
    assert "def map_finalize_stage2_0(" in src
    assert "def map_finalize_stage2_1_first(" in src
    assert "def map_finalize_stage2_1_accum(" in src
    assert "ct.atomic_add" not in src


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    ("sizes", "chunks", "tiles"),
    [
        ({"l": 512, "d": 512, "v": 1024}, {"l": 256, "v": 1024}, {"l": 64, "v": 128, "d": 64}),
        ({"l": 512, "d": 512, "v": 1024}, {"l": 256, "v": 512}, {"l": 64, "v": 128, "d": 64}),
        ({"l": 256, "d": 256, "v": 512}, {"l": 256, "v": 512}, {"l": 64, "v": 64, "d": 64}),
        ({"l": 300, "d": 300, "v": 500}, {"l": 128, "v": 256}, {"l": 64, "v": 64, "d": 64}),
    ],
)
def test_gpu_chunked_frontier_xentropy_correctness(sizes, chunks, tiles):
    op = _xentropy_bf16_op()
    program = op.lower()
    hw = CuTileTarget.detect(
        contraction_flops_per_second=2.25e14,
        scalar_ops_per_second=5.6e13,
        transcendental_ops_per_second=7.0e12,
        bytes_per_second=9.6e11,
    )
    prob = PlanningProblem(program, cutile_analytical_target(hw), sizes=sizes)
    params = [
        ("backward_frontier", 2),
        ("backward_tile.d", tiles["d"]),
        ("backward_tile.l", tiles["l"]),
        ("backward_tile.v", tiles["v"]),
        ("tile.d", tiles["d"]),
        ("tile.l", tiles["l"]),
        ("tile.v", tiles["v"]),
    ]
    if chunks["l"] < sizes["l"]:
        params.append(("chunk.l", chunks["l"]))
    if chunks["v"] < sizes["v"]:
        params.append(("chunk.v", chunks["v"]))
    cand = ScheduleCandidate("online", tuple(sorted(params)), backward=True, loop_axis="v")
    compiled = compile_cutile_candidate(op, prob, cand)

    torch.manual_seed(42)
    x = (torch.randn(sizes["l"], sizes["d"], device="cuda") * 0.08).to(torch.bfloat16).requires_grad_(True)
    w = (torch.randn(sizes["v"], sizes["d"], device="cuda") * 0.08).to(torch.bfloat16).requires_grad_(True)
    t = torch.randint(0, sizes["v"], (sizes["l"],), dtype=torch.int64, device="cuda")
    g = torch.randn(sizes["l"], dtype=torch.float32, device="cuda")

    y = compiled(x, w, t)
    y.backward(g)

    x_ref = x.detach().float().requires_grad_(True)
    w_ref = w.detach().float().requires_grad_(True)
    ref = F.cross_entropy(x_ref @ w_ref.T, t, reduction="none")
    ref.backward(g)
    torch.testing.assert_close(y, ref, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(x.grad.float(), x_ref.grad, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(w.grad.float(), w_ref.grad, rtol=2e-2, atol=2e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("causal", [False, True])
def test_gpu_chunked_frontier_attention_correctness(causal):
    sizes = {"h": 2, "l": 256, "r": 256, "dqk": 192, "dv": 128}
    op = _attention_bf16_op(causal=causal, dqk=sizes["dqk"])
    program = op.lower()
    hw = CuTileTarget.detect(
        contraction_flops_per_second=2.25e14,
        scalar_ops_per_second=5.6e13,
        transcendental_ops_per_second=7.0e12,
        bytes_per_second=9.6e11,
    )
    prob = PlanningProblem(program, cutile_analytical_target(hw), sizes=sizes)
    cand = ScheduleCandidate(
        "online",
        (
            ("backward_frontier", 2),
            ("backward_tile.dqk", 64),
            ("backward_tile.dv", 64),
            ("backward_tile.h", 1),
            ("backward_tile.l", 64),
            ("backward_tile.r", 64),
            ("chunk.h", 1),
            ("chunk.l", 128),
            ("tile.dqk", 64),
            ("tile.h", 1),
            ("tile.l", 64),
            ("tile.r", 64),
        ),
        backward=True,
        loop_axis="r",
    )
    compiled = compile_cutile_candidate(op, prob, cand)

    torch.manual_seed(11)
    q = (torch.randn(2, 256, 192, device="cuda") * 0.2).to(torch.bfloat16).requires_grad_(True)
    k = (torch.randn(2, 256, 192, device="cuda") * 0.2).to(torch.bfloat16).requires_grad_(True)
    v = (torch.randn(2, 256, 128, device="cuda") * 0.2).to(torch.bfloat16).requires_grad_(True)
    g = torch.randn(2, 256, 128, dtype=torch.float32, device="cuda")

    y = compiled(q, k, v)
    y.backward(g)

    q_ref = q.detach().float().requires_grad_(True)
    k_ref = k.detach().float().requires_grad_(True)
    v_ref = v.detach().float().requires_grad_(True)
    scores = torch.matmul(q_ref, k_ref.transpose(-1, -2)) * (192**-0.5)
    if causal:
        mask = torch.tril(torch.ones(256, 256, dtype=torch.bool, device="cuda"))
        scores = scores.masked_fill(~mask, float("-inf"))
    ref = torch.matmul(torch.softmax(scores, dim=-1), v_ref)
    ref.backward(g)
    torch.testing.assert_close(y, ref, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(q.grad.float(), q_ref.grad, rtol=3e-2, atol=3e-2)
    torch.testing.assert_close(k.grad.float(), k_ref.grad, rtol=3e-2, atol=3e-2)
    torch.testing.assert_close(v.grad.float(), v_ref.grad, rtol=3e-2, atol=3e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_gpu_chunked_frontier_attention_matmul_correctness():
    from cutilereduce import FoldSpec, LogWeightedSum, PrecisionPolicy, TensorSpec, fold
    from cutilereduce.algebra.lws import LWSFactor
    from cutilereduce.ir import cast, contract

    spec = FoldSpec(
        {
            "query": TensorSpec(("l", "k", "dq"), "bfloat16"),
            "key": TensorSpec(("r", "k", "dq"), "bfloat16"),
            "value": TensorSpec(("k", "dv"), "bfloat16"),
        },
        batch_axes=("l", "r"),
        fold_axes=("k",),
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
        return LWSFactor(
            log_weight=contract(inputs["query"], inputs["key"], over=("dq",), dtype="float32"),
            value=cast(inputs["value"], "float32"),
        )

    sizes = {"l": 128, "r": 128, "k": 128, "dq": 64, "dv": 64}
    hw = CuTileTarget.detect(
        contraction_flops_per_second=2.25e14,
        scalar_ops_per_second=5.6e13,
        transcendental_ops_per_second=7.0e12,
        bytes_per_second=9.6e11,
    )
    prob = PlanningProblem(op.lower(), cutile_analytical_target(hw), sizes=sizes)
    cand = ScheduleCandidate(
        "online",
        (
            ("backward_frontier", 2),
            ("chunk.l", 64),
            ("chunk.r", 64),
            ("tile.k", 16),
            ("tile.l", 16),
            ("tile.r", 16),
        ),
        backward=True,
        loop_axis="k",
    )
    compiled = compile_cutile_candidate(op, prob, cand)

    torch.manual_seed(5)
    q = (torch.randn(128, 128, 64, device="cuda") * 0.1).to(torch.bfloat16).requires_grad_(True)
    k = (torch.randn(128, 128, 64, device="cuda") * 0.1).to(torch.bfloat16).requires_grad_(True)
    v = (torch.randn(128, 64, device="cuda") * 0.1).to(torch.bfloat16).requires_grad_(True)
    g = torch.randn(128, 128, 64, dtype=torch.float32, device="cuda")

    y = compiled(q, k, v)
    y.backward(g)

    q_ref = q.detach().float().requires_grad_(True)
    k_ref = k.detach().float().requires_grad_(True)
    v_ref = v.detach().float().requires_grad_(True)
    scores = torch.einsum("lkd,rkd->lrk", q_ref, k_ref)
    ref = torch.einsum("lrk,kv->lrv", scores.softmax(dim=-1), v_ref)
    ref.backward(g)
    torch.testing.assert_close(y, ref, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(q.grad.float(), q_ref.grad, rtol=3e-2, atol=3e-2)
    torch.testing.assert_close(k.grad.float(), k_ref.grad, rtol=3e-2, atol=3e-2)
    torch.testing.assert_close(v.grad.float(), v_ref.grad, rtol=3e-2, atol=3e-2)


def _attention_matmul_bf16_op():
    from cutilereduce import FoldSpec, LogWeightedSum, PrecisionPolicy, TensorSpec, fold
    from cutilereduce.algebra.lws import LWSFactor
    from cutilereduce.ir import cast, contract

    spec = FoldSpec(
        {
            "query": TensorSpec(("l", "k", "dq"), "bfloat16"),
            "key": TensorSpec(("r", "k", "dq"), "bfloat16"),
            "value": TensorSpec(("k", "dv"), "bfloat16"),
        },
        batch_axes=("l", "r"),
        fold_axes=("k",),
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
        return LWSFactor(
            log_weight=contract(inputs["query"], inputs["key"], over=("dq",), dtype="float32"),
            value=cast(inputs["value"], "float32"),
        )

    return op


def test_forward_chunked_frontier_ir_decomposition():
    from cutilereduce.ir import build_forward_chunked_frontier_plan
    from cutilereduce.planning.analysis import (
        forward_chunked_frontier_inner_axes,
        supports_forward_chunked_frontier,
    )

    xe = _xentropy_bf16_op().lower()
    assert not supports_forward_chunked_frontier(xe)
    assert forward_chunked_frontier_inner_axes(xe) == ()

    for causal in (False, True):
        attn = _attention_bf16_op(causal=causal, dqk=128).lower()
        assert supports_forward_chunked_frontier(attn)
        assert forward_chunked_frontier_inner_axes(attn) == ("dqk", "dv")
        plan = build_forward_chunked_frontier_plan(
            attn.map_fold,
            attn.execution_combine,
            attn.project_output,
            attn.spec.batch_axes,
            attn.spec.fold_axes,
            ("dqk", "dv"),
            global_arguments=frozenset(attn.spec.inputs),
        )
        assert plan.direction == "forward"
        assert len(plan.frontier_values) == 1
        fv = plan.frontier_values[0]
        assert set(fv.axes) == {"h", "l", "r"}
        assert fv.ir_dtype == "float32"
        assert fv.storage_dtype == "bfloat16"
        assert {name for name, _ in plan.stage1_results} == {
            "execution.maximum",
            "execution.normalizer",
        }
        assert len(plan.stage2_groups) == 1
        grp = plan.stage2_groups[0]
        assert grp.grid_outer_axes == ("h", "l")
        assert grp.grid_inner_axes == ("dv",)
        assert grp.k_outer_axes == ("r",)
        assert plan.project_results_by_group == (("value",),)
        assert plan.scalar_project_results == ()

    am = _attention_matmul_bf16_op().lower()
    assert supports_forward_chunked_frontier(am)
    assert forward_chunked_frontier_inner_axes(am) == ("dq", "dv")


@pytest.mark.parametrize(
    ("causal", "sizes", "chunks", "tiles"),
    [
        (False, {"h": 2, "l": 64, "r": 64, "dqk": 64, "dv": 128}, {"h": 1, "l": 32, "r": 64}, {"h": 1, "l": 16, "r": 16, "dqk": 64, "dv": 64}),
        (False, {"h": 2, "l": 64, "r": 64, "dqk": 64, "dv": 128}, {"h": 1, "l": 32, "r": 32}, {"h": 1, "l": 16, "r": 16, "dqk": 32, "dv": 64}),
        (True, {"h": 2, "l": 64, "r": 64, "dqk": 64, "dv": 128}, {"h": 2, "l": 32, "r": 16}, {"h": 1, "l": 16, "r": 16, "dqk": 64, "dv": 64}),
        (True, {"h": 2, "l": 50, "r": 70, "dqk": 48, "dv": 80}, {"h": 1, "l": 32, "r": 32}, {"h": 1, "l": 16, "r": 16, "dqk": 32, "dv": 32}),
    ],
)
def test_reference_interpreter_forward_chunked_frontier(causal, sizes, chunks, tiles):
    op = _attention_bf16_op(causal=causal, dqk=sizes["dqk"])
    prog = op.lower()
    outer = ("h", "l", "r")
    plan = PrimitivePlan(
        stages=(
            ChunkedFrontierStage(
                name="map_fold",
                region="map_fold",
                chunk_axes=tuple(ScheduledAxis(a, chunks[a], sizes[a]) for a in outer),
                outer_tiles=tuple((a, tiles[a]) for a in outer),
                inner_tiles=(("dqk", tiles["dqk"]), ("dv", tiles["dv"])),
                direction="forward",
            ),
            MapStage(
                "embed_output_vjp",
                "embed_output_vjp",
                (ScheduledAxis("h", 1, sizes["h"]), ScheduledAxis("l", 16, sizes["l"])),
                direction="backward",
            ),
            ChunkedFrontierStage(
                name="map_finalize_map_vjp",
                region="map_finalize_map_vjp",
                chunk_axes=tuple(ScheduledAxis(a, chunks[a], sizes[a]) for a in outer),
                outer_tiles=tuple((a, tiles[a]) for a in outer),
                inner_tiles=(("dqk", tiles["dqk"]), ("dv", tiles["dv"])),
                direction="backward",
            ),
        ),
        sizes=tuple(sorted(sizes.items())),
    )
    torch.manual_seed(7)
    q = (torch.randn(sizes["h"], sizes["l"], sizes["dqk"]) * 0.2).to(torch.bfloat16)
    k = (torch.randn(sizes["h"], sizes["r"], sizes["dqk"]) * 0.2).to(torch.bfloat16)
    v = (torch.randn(sizes["h"], sizes["r"], sizes["dv"]) * 0.2).to(torch.bfloat16)
    g = torch.randn(sizes["h"], sizes["l"], sizes["dv"], dtype=torch.float32)

    out, grads = execute_primitive_plan_with_backward(
        prog, plan, {"query": q, "key": k, "value": v}, {"value": g}
    )

    q_ref = q.float().requires_grad_(True)
    k_ref = k.float().requires_grad_(True)
    v_ref = v.float().requires_grad_(True)
    if causal and sizes["l"] != sizes["r"]:
        scores = torch.einsum("hld,hrd->hlr", q_ref, k_ref) / (sizes["dqk"] ** 0.5)
        l_idx = torch.arange(sizes["l"])[:, None]
        r_idx = torch.arange(sizes["r"])[None, :]
        scores = scores.masked_fill(r_idx > l_idx, float("-inf"))
        ref = torch.einsum("hlr,hrd->hld", scores.softmax(dim=-1), v_ref)
    else:
        ref = F.scaled_dot_product_attention(
            q_ref.unsqueeze(0), k_ref.unsqueeze(0), v_ref.unsqueeze(0), is_causal=causal
        ).squeeze(0)
    ref.backward(g)

    torch.testing.assert_close(out["value"], ref, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(grads["query"].float(), q_ref.grad, rtol=3e-2, atol=3e-2)
    torch.testing.assert_close(grads["key"].float(), k_ref.grad, rtol=3e-2, atol=3e-2)
    torch.testing.assert_close(grads["value"].float(), v_ref.grad, rtol=3e-2, atol=3e-2)


def test_forward_chunked_frontier_cost_model_and_autoplanner():
    from cutilereduce import CuTileBackend, analyze

    hw = _rtx5080_hw()
    op = _attention_bf16_op(causal=False, dqk=128)
    sizes = {"h": 8, "l": 1024, "r": 1024, "dqk": 128, "dv": 512}
    report = analyze(
        op,
        sizes,
        backend=CuTileBackend(),
        hardware=hw,
        backward=True,
        stagewise=True,
    )
    fwd_cf_accepted = [
        e
        for e in report.sweep.estimates
        if e.accepted and dict(e.candidate.parameters).get("forward_frontier") == 2
    ]
    assert fwd_cf_accepted, "expected accepted forward_frontier=2 candidates"
    best = report.best_candidate()
    best_params = dict(best.parameters)
    # Wide dv=512 overflows SMEM or severely restricts single-kernel occupancy;
    # forward chunked-frontier tiles dv and wins analytically.
    assert best_params.get("forward_frontier") == 2
    assert best_params.get("tile.dv", 512) < 512


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    ("causal", "sizes", "fwd_chunks", "bwd"),
    [
        (False, {"h": 2, "l": 256, "r": 256, "dqk": 128, "dv": 256}, {"forward_chunk.h": 1, "forward_chunk.l": 128}, False),
        (False, {"h": 2, "l": 256, "r": 256, "dqk": 128, "dv": 256}, {"forward_chunk.h": 1, "forward_chunk.l": 128, "forward_chunk.r": 128}, False),
        (True, {"h": 2, "l": 256, "r": 256, "dqk": 128, "dv": 256}, {"forward_chunk.h": 1, "forward_chunk.l": 128, "forward_chunk.r": 64}, True),
        (True, {"h": 2, "l": 150, "r": 190, "dqk": 128, "dv": 200}, {"forward_chunk.h": 1, "forward_chunk.l": 64, "forward_chunk.r": 64}, False),
        (True, {"h": 2, "l": 150, "r": 190, "dqk": 128, "dv": 256}, {"forward_chunk.h": 1, "forward_chunk.l": 64, "forward_chunk.r": 64}, True),
    ],
)
def test_gpu_forward_chunked_frontier_attention(causal, sizes, fwd_chunks, bwd):
    op = _attention_bf16_op(causal=causal, dqk=sizes["dqk"])
    hw = CuTileTarget.detect(
        contraction_flops_per_second=2.25e14,
        scalar_ops_per_second=5.6e13,
        transcendental_ops_per_second=7.0e12,
        bytes_per_second=9.6e11,
    )
    prob = PlanningProblem(op.lower(), cutile_analytical_target(hw), sizes=sizes)
    params = {
        "forward_frontier": 2,
        "tile.h": 1,
        "tile.l": 64,
        "tile.r": 32,
        "tile.dv": 64,
        **fwd_chunks,
    }
    if bwd:
        params.update(
            {
                "backward_frontier": 2,
                "backward_tile.h": 1,
                "backward_tile.l": 32,
                "backward_tile.r": 32,
                "backward_tile.dv": 64,
                "chunk.h": 1,
                "chunk.l": 64,
            }
        )
    cand = ScheduleCandidate(
        "online",
        tuple(sorted(params.items())),
        backward=bwd,
        loop_axis="r" if bwd else None,
    )
    compiled = compile_cutile_candidate(op, prob, cand)

    torch.manual_seed(11)
    q = (torch.randn(sizes["h"], sizes["l"], sizes["dqk"], device="cuda") * 0.1).to(torch.bfloat16).requires_grad_(bwd)
    k = (torch.randn(sizes["h"], sizes["r"], sizes["dqk"], device="cuda") * 0.1).to(torch.bfloat16).requires_grad_(bwd)
    v = (torch.randn(sizes["h"], sizes["r"], sizes["dv"], device="cuda") * 0.1).to(torch.bfloat16).requires_grad_(bwd)
    y = compiled(q, k, v)

    q_ref = q.detach().float().requires_grad_(bwd)
    k_ref = k.detach().float().requires_grad_(bwd)
    v_ref = v.detach().float().requires_grad_(bwd)
    if causal and sizes["l"] != sizes["r"]:
        scores = torch.einsum("hld,hrd->hlr", q_ref, k_ref) / (sizes["dqk"] ** 0.5)
        l_idx = torch.arange(sizes["l"], device="cuda")[:, None]
        r_idx = torch.arange(sizes["r"], device="cuda")[None, :]
        scores = scores.masked_fill(r_idx > l_idx, float("-inf"))
        ref = torch.einsum("hlr,hrd->hld", scores.softmax(dim=-1), v_ref)
    else:
        ref = F.scaled_dot_product_attention(
            q_ref.unsqueeze(0), k_ref.unsqueeze(0), v_ref.unsqueeze(0), is_causal=causal
        ).squeeze(0)
    torch.testing.assert_close(y.float(), ref, rtol=1e-2, atol=1e-2)
    if bwd:
        g = torch.randn_like(y)
        y.backward(g)
        ref.backward(g)
        torch.testing.assert_close(q.grad.float(), q_ref.grad, rtol=3e-2, atol=3e-2)
        torch.testing.assert_close(k.grad.float(), k_ref.grad, rtol=3e-2, atol=3e-2)
        torch.testing.assert_close(v.grad.float(), v_ref.grad, rtol=3e-2, atol=3e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_gpu_forward_chunked_frontier_attention_matmul():
    op = _attention_matmul_bf16_op()
    sizes = {"l": 128, "r": 128, "k": 128, "dq": 64, "dv": 128}
    hw = CuTileTarget.detect(
        contraction_flops_per_second=2.25e14,
        scalar_ops_per_second=5.6e13,
        transcendental_ops_per_second=7.0e12,
        bytes_per_second=9.6e11,
    )
    prob = PlanningProblem(op.lower(), cutile_analytical_target(hw), sizes=sizes)
    cand = ScheduleCandidate(
        "online",
        (
            ("backward_frontier", 2),
            ("backward_tile.dv", 64),
            ("backward_tile.k", 16),
            ("backward_tile.l", 16),
            ("backward_tile.r", 16),
            ("chunk.l", 64),
            ("chunk.r", 64),
            ("forward_chunk.k", 64),
            ("forward_chunk.l", 64),
            ("forward_chunk.r", 64),
            ("forward_frontier", 2),
            ("tile.dv", 64),
            ("tile.k", 16),
            ("tile.l", 32),
            ("tile.r", 32),
        ),
        backward=True,
        loop_axis="k",
    )
    compiled = compile_cutile_candidate(op, prob, cand)

    torch.manual_seed(13)
    q = (torch.randn(128, 128, 64, device="cuda") * 0.1).to(torch.bfloat16).requires_grad_(True)
    k = (torch.randn(128, 128, 64, device="cuda") * 0.1).to(torch.bfloat16).requires_grad_(True)
    v = (torch.randn(128, 128, device="cuda") * 0.1).to(torch.bfloat16).requires_grad_(True)
    g = torch.randn(128, 128, 128, dtype=torch.float32, device="cuda")

    y = compiled(q, k, v)
    y.backward(g)

    q_ref = q.detach().float().requires_grad_(True)
    k_ref = k.detach().float().requires_grad_(True)
    v_ref = v.detach().float().requires_grad_(True)
    scores = torch.einsum("lkd,rkd->lrk", q_ref, k_ref)
    ref = torch.einsum("lrk,kv->lrv", scores.softmax(dim=-1), v_ref)
    ref.backward(g)
    torch.testing.assert_close(y, ref, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(q.grad.float(), q_ref.grad, rtol=3e-2, atol=3e-2)
    torch.testing.assert_close(k.grad.float(), k_ref.grad, rtol=3e-2, atol=3e-2)
    torch.testing.assert_close(v.grad.float(), v_ref.grad, rtol=3e-2, atol=3e-2)
