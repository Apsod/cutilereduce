"""Phase 5 verification: PrimitivePlan reference interpreter and CuTile parity."""

from __future__ import annotations

from pathlib import Path
import torch

from cutilereduce.experimental import (
    Affine,
    AffineLWS,
    CuTileBackend,
    CuTileTarget,
    FoldSpec,
    LogWeightedSum,
    PrecisionPolicy,
    TensorSpec,
    fold,
    record,
    TensorField,
)
from cutilereduce.experimental.algebra.add import ScalarRecord
from cutilereduce.experimental.algebra.lws import LWSFactor
from cutilereduce.experimental.backends.cutile.analysis import cutile_analytical_target
from cutilereduce.experimental.backends.cutile.codegen import (
    emit_cutile_backward_source,
    emit_cutile_source,
)
from cutilereduce.experimental.backends.cutile.runtime import compile_cutile_candidate
from cutilereduce.experimental.backends.cutile.schedule import specialize_cutile_schedule
from cutilereduce.experimental.backends.reference import (
    execute_primitive_plan,
    execute_primitive_plan_with_backward,
)
from cutilereduce.experimental.ir import contract
from cutilereduce.experimental.planning.analysis import PlanningProblem, ScheduleCandidate
from cutilereduce.experimental.planning.primitives import (
    FoldMode,
    StageKind,
    build_standard_primitive_plan,
)
from cutilereduce.experimental.planning.scheduled import schedule_backward_program
from cutilereduce.experimental.planning.templates import build_schedule_space


def _attention_op():
    spec = FoldSpec(
        inputs={
            "query": TensorSpec(("b", "l", "d")),
            "key": TensorSpec(("b", "r", "d")),
            "value": TensorSpec(("b", "r", "v")),
        },
        batch_axes=("b", "l"),
        fold_axes=("r",),
        inner_axes=("d", "v"),
    )

    @fold(spec=spec, algebra=LogWeightedSum(), read=lambda s: s.value)
    def attention(inputs):
        return LWSFactor(
            log_weight=contract(inputs["query"], inputs["key"], over=("d",)),
            value=inputs["value"],
        )

    return attention


def _affine_op():
    algebra = Affine()
    spec = FoldSpec(
        inputs={
            "scale": TensorSpec(("b", "r")),
            "payload": TensorSpec(("b", "r", "d")),
        },
        batch_axes=("b",),
        fold_axes=("r",),
        inner_axes=("d",),
    )

    @fold(
        spec=spec,
        algebra=algebra,
        read=lambda s: s["payload"].value + s["acting"].value,
    )
    def op(inputs):
        return algebra.value(
            acting=ScalarRecord(value=inputs["scale"]),
            payload=ScalarRecord(value=inputs["payload"]),
        )

    return op


def _affine_lws_op():
    algebra = AffineLWS()
    spec = FoldSpec(
        inputs={
            "scale": TensorSpec(("b", "r")),
            "log_weight": TensorSpec(("b", "r")),
            "value": TensorSpec(("b", "r", "d")),
        },
        batch_axes=("b",),
        fold_axes=("r",),
        inner_axes=("d",),
    )

    @fold(
        spec=spec,
        algebra=algebra,
        read=lambda s: s["payload"].value,
    )
    def op(inputs):
        return algebra.value(
            acting=ScalarRecord(value=inputs["scale"]),
            payload=LWSFactor(
                log_weight=inputs["log_weight"],
                value=inputs["value"],
            ),
        )

    return op


def test_reference_executes_all_commutative_families_and_modes():
    op = _attention_op()
    program = op.lower()
    sizes = {"b": 2, "l": 5, "r": 7, "d": 4, "v": 3}
    torch.manual_seed(0)
    q = torch.randn(2, 5, 4, requires_grad=True)
    k = torch.randn(2, 7, 4, requires_grad=True)
    v = torch.randn(2, 7, 3, requires_grad=True)
    cotangent = torch.randn(2, 5, 3)

    scores = torch.einsum("bld,brd->blr", q, k)
    ref_out = torch.einsum("blr,brv->blv", scores.softmax(-1), v)
    ref_grads = torch.autograd.grad(ref_out, (q, k, v), cotangent)

    inputs = {"query": q.detach(), "key": k.detach(), "value": v.detach()}

    # 1. FoldMode.FULL (single-tile map_fold + fused epilogue)
    bwd_full = schedule_backward_program(
        program, sizes, loop_axis="r", tiles={"b": 1, "l": 3, "r": 7}
    )
    plan_full = build_standard_primitive_plan(
        program,
        sizes,
        family="full",
        forward_tiles={"b": 1, "l": 3, "r": 7},
        fuse_epilogue=True,
        backward=True,
        embed_tiles={"b": 1, "l": 2},
        backward_program=bwd_full,
    )
    assert plan_full.stages[0].mode is FoldMode.FULL
    out_full, grads_full = execute_primitive_plan_with_backward(
        program, plan_full, inputs, {"value": cotangent}
    )
    torch.testing.assert_close(out_full["value"], ref_out, rtol=1e-4, atol=1e-4)
    for name, expected in zip(("query", "key", "value"), ref_grads, strict=True):
        torch.testing.assert_close(grads_full[name], expected, rtol=1e-4, atol=1e-4)

    # 2. FoldMode.ONLINE + contended multi-owner backward (loop_programs=3)
    bwd_online = schedule_backward_program(
        program,
        sizes,
        loop_axis="r",
        tiles={"b": 1, "l": 2, "r": 3},
        loop_programs=3,
    )
    plan_online = build_standard_primitive_plan(
        program,
        sizes,
        family="online",
        forward_tiles={"b": 1, "l": 2, "r": 3},
        fuse_epilogue=False,
        backward=True,
        embed_tiles={"b": 2, "l": 3},
        backward_program=bwd_online,
    )
    out_online = execute_primitive_plan(program, plan_online, inputs)
    grads_online = execute_primitive_plan(
        program, plan_online, inputs, grad_output={"value": cotangent}
    )
    torch.testing.assert_close(out_online["value"], ref_out, rtol=1e-4, atol=1e-4)
    for name, expected in zip(("query", "key", "value"), ref_grads, strict=True):
        torch.testing.assert_close(grads_online[name], expected, rtol=1e-4, atol=1e-4)

    # 3. FoldMode.INTRA_TREE (fused_tree) + loop over batch axis l
    bwd_tree = schedule_backward_program(
        program, sizes, loop_axis="l", tiles={"b": 1, "l": 2, "r": 3}
    )
    plan_tree = build_standard_primitive_plan(
        program,
        sizes,
        family="fused_tree",
        forward_tiles={"b": 1, "l": 2, "r": 3},
        backward=True,
        backward_program=bwd_tree,
    )
    assert plan_tree.stages[0].mode is FoldMode.INTRA_TREE
    out_tree, grads_tree = execute_primitive_plan_with_backward(
        program, plan_tree, inputs, {"value": cotangent}
    )
    torch.testing.assert_close(out_tree["value"], ref_out, rtol=1e-4, atol=1e-4)
    for name, expected in zip(("query", "key", "value"), ref_grads, strict=True):
        torch.testing.assert_close(grads_tree[name], expected, rtol=1e-4, atol=1e-4)

    # 4. partial_fold (MapFoldStage -> FoldStage -> MapStage)
    plan_partial = build_standard_primitive_plan(
        program,
        sizes,
        family="partial_fold",
        forward_tiles={"b": 1, "l": 3, "r": 2},
        partitions=3,
        backward=True,
        backward_program=bwd_online,
    )
    assert [s.kind for s in plan_partial.forward_stages] == [
        StageKind.MAP_FOLD,
        StageKind.FOLD,
        StageKind.MAP,
    ]
    out_part, grads_part = execute_primitive_plan_with_backward(
        program, plan_partial, inputs, {"value": cotangent}
    )
    torch.testing.assert_close(out_part["value"], ref_out, rtol=1e-4, atol=1e-4)
    for name, expected in zip(("query", "key", "value"), ref_grads, strict=True):
        torch.testing.assert_close(grads_part[name], expected, rtol=1e-4, atol=1e-4)


def test_reference_executes_scan_and_map_scan_for_affine_and_affine_lws():
    torch.manual_seed(1)

    # --- Affine ---
    aff_op = _affine_op()
    aff_prog = aff_op.lower()
    sizes = {"b": 2, "r": 9, "d": 3}
    scale = (0.1 * torch.randn(2, 9)).requires_grad_(True)
    payload = torch.randn(2, 9, 3, requires_grad=True)
    cotangent = torch.randn(2, 3)

    # Reference sequential affine fold: (s_L, p_L) * (s_R, p_R) = (s_L + s_R, exp(s_R) * p_L + p_R)
    s_acc = torch.zeros(2)
    p_acc = torch.zeros(2, 3)
    for step in range(9):
        s_r = scale[:, step]
        p_r = payload[:, step, :]
        p_acc = torch.exp(s_r).unsqueeze(-1) * p_acc + p_r
        s_acc = s_acc + s_r
    ref_aff_out = p_acc + s_acc.unsqueeze(-1)
    ref_aff_grads = torch.autograd.grad(ref_aff_out, (scale, payload), cotangent)

    bwd_aff = schedule_backward_program(
        aff_prog,
        sizes,
        loop_axis="r",
        tiles={"b": 1, "r": 2},
        loop_programs=3,
    )
    plan_aff = build_standard_primitive_plan(
        aff_prog,
        sizes,
        family="partial_scan_checkpoints",
        forward_tiles={"b": 1, "r": 2},
        partitions=3,
        backward=True,
        backward_program=bwd_aff,
    )
    assert [s.kind for s in plan_aff.stages] == [
        StageKind.MAP_FOLD,
        StageKind.SCAN,
        StageKind.MAP,
        StageKind.MAP,
        StageKind.MAP_SCAN,
    ]
    out_aff, grads_aff = execute_primitive_plan_with_backward(
        aff_prog,
        plan_aff,
        {"scale": scale.detach(), "payload": payload.detach()},
        {"value": cotangent},
    )
    torch.testing.assert_close(out_aff["value"], ref_aff_out, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(grads_aff["scale"], ref_aff_grads[0], rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(grads_aff["payload"], ref_aff_grads[1], rtol=1e-4, atol=1e-4)

    # --- AffineLWS ---
    alws_op = _affine_lws_op()
    alws_prog = alws_op.lower()
    sizes_lws = {"b": 2, "r": 8, "d": 4}
    sc = (0.1 * torch.randn(2, 8)).requires_grad_(True)
    lw = torch.randn(2, 8, requires_grad=True)
    val = torch.randn(2, 8, 4, requires_grad=True)
    cot_lws = torch.randn(2, 4)

    # Exclusive reverse scan of scale shifts log_weights
    rev_excl_scale = sc.flip((1,)).cumsum(1) - sc.flip((1,))
    shifted_lw = lw + rev_excl_scale.flip((1,))
    ref_lws_out = torch.einsum("br,brd->bd", shifted_lw.softmax(-1), val)
    ref_lws_grads = torch.autograd.grad(ref_lws_out, (sc, lw, val), cot_lws)

    bwd_lws = schedule_backward_program(
        alws_prog,
        sizes_lws,
        loop_axis="r",
        tiles={"b": 2, "r": 2},
        loop_programs=2,
    )
    plan_lws = build_standard_primitive_plan(
        alws_prog,
        sizes_lws,
        family="partial_scan_checkpoints",
        forward_tiles={"b": 2, "r": 2},
        partitions=2,
        backward=True,
        backward_program=bwd_lws,
    )
    out_lws, grads_lws = execute_primitive_plan_with_backward(
        alws_prog,
        plan_lws,
        {"scale": sc.detach(), "log_weight": lw.detach(), "value": val.detach()},
        {"value": cot_lws},
    )
    torch.testing.assert_close(out_lws["value"], ref_lws_out, rtol=1e-4, atol=1e-4)
    for name, expected in zip(("scale", "log_weight", "value"), ref_lws_grads, strict=True):
        torch.testing.assert_close(grads_lws[name], expected, rtol=1e-4, atol=1e-4)


def test_cutile_non_mma_dot_and_batched_dot_avoid_mma():
    op = FoldSpec(
        inputs={
            "query": TensorSpec(("b", "l", "d"), "bfloat16"),
            "key": TensorSpec(("b", "r", "d"), "bfloat16"),
            "value": TensorSpec(("b", "r", "v"), "bfloat16"),
        },
        batch_axes=("b", "l"),
        fold_axes=("r",),
        inner_axes=("d", "v"),
    )

    @fold(
        spec=op,
        algebra=LogWeightedSum(dtype="float32"),
        read=lambda s: s.value,
        precision=PrecisionPolicy(
            matmul_operand_dtype="bfloat16",
            matmul_accumulator_dtype="float32",
            allow_matmul_rounding=True,
        ),
    )
    def attn(inputs):
        return LWSFactor(
            log_weight=contract(
                inputs["query"], inputs["key"], over=("d",), dtype="float32"
            ),
            value=inputs["value"].cast("float32"),
        )

    sizes = {"b": 2, "l": 16, "r": 32, "d": 16, "v": 16}
    target = cutile_analytical_target(
        workers=4,
        contraction_flops_per_second=1e12,
        scalar_ops_per_second=1e10,
        transcendental_ops_per_second=1e9,
        bytes_per_second=1e10,
    )
    problem = PlanningProblem(attn.lower(), target, sizes)
    candidate = ScheduleCandidate(
        "online",
        (("tile.b", 1), ("tile.l", 16), ("tile.r", 16)),
        backward=True,
        loop_axis="r",
    )
    compiled = compile_cutile_candidate(attn, problem, candidate)
    bwd_source = next(
        Path(compiled.source_directory.name).glob("*_backward.py")
    ).read_text()

    embed_fn = bwd_source.split("def embed_output_vjp_region", 1)[1].split(
        "@ct.kernel", 1
    )[0]
    finalize_fn = bwd_source.split("def map_finalize_map_vjp", 1)[1].split(
        "@ct.kernel", 1
    )[0]
    assert "ct.mma(" not in embed_fn
    assert "ct.sum(" in embed_fn
    assert finalize_fn.count("ct.mma(") == 5


def test_cutile_full_mode_emits_single_tile_map_fold_without_loop():
    op = _attention_op()
    program = op.lower()
    sizes = {"b": 2, "l": 8, "r": 16, "d": 8, "v": 8}
    online_template = build_schedule_space(program).forward[0]
    specialized = specialize_cutile_schedule(
        program,
        online_template,
        sizes,
        tiles={"b": 1, "l": 4, "r": 16},
        mode=FoldMode.FULL,
    )
    source = emit_cutile_source(specialized, save_execution=True)
    assert "def single_tile_full_fold(" in source
    assert "def map_fold(" in source
    assert "def execution_identity" not in source
    assert "def map_fold_combine" not in source
    assert "for local_tile in range" not in source
    assert "ct.store(saved_execution_maximum" in source


def test_cutile_partial_fold_and_checkpointed_map_scan_realize_and_emit():
    hw = CuTileTarget(
        "test-gpu",
        multiprocessor_count=4,
        contraction_flops_per_second=1e12,
        scalar_ops_per_second=1e10,
        transcendental_ops_per_second=1e9,
        bytes_per_second=1e10,
    )
    backend = CuTileBackend()

    # 1. Two-stage partial_fold on attention
    attn = _attention_op()
    sizes_attn = {"b": 2, "l": 8, "r": 16, "d": 8, "v": 8}
    prep_attn = backend.specialize(attn.lower(), hw, sizes=sizes_attn)
    cand_partial = ScheduleCandidate(
        "partial_fold",
        (("partition_count", 2), ("tile.b", 1), ("tile.l", 4), ("tile.r", 4)),
        backward=True,
        loop_axis="r",
    )
    impl_partial = backend.realize(prep_attn, cand_partial)
    assert [s.kind for s in impl_partial.execution.stages] == [
        StageKind.MAP_FOLD,
        StageKind.FOLD,
        StageKind.MAP,
        StageKind.MAP,
        StageKind.MAP_FOLD,
    ]
    compiled_partial = backend.compile(impl_partial)
    fwd_partial_src = next(
        Path(compiled_partial.source_directory.name).glob("*_forward.py")
    ).read_text()
    assert "def partial_map_fold(" in fwd_partial_src
    assert "def combine_partials(" in fwd_partial_src
    assert "def execution_combine(" in fwd_partial_src

    # 2. Checkpointed partial_scan_checkpoints + MapScanStage on AffineLWS
    alws = _affine_lws_op()
    sizes_lws = {"b": 2, "r": 16, "d": 8}
    prep_lws = backend.specialize(alws.lower(), hw, sizes=sizes_lws)
    cand_ckpt = ScheduleCandidate(
        "partial_scan_checkpoints",
        (("partition_count", 2), ("tile.b", 1), ("tile.r", 4)),
        backward=True,
        loop_axis="r",
    )
    impl_ckpt = backend.realize(prep_lws, cand_ckpt)
    assert [s.kind for s in impl_ckpt.execution.stages] == [
        StageKind.MAP_FOLD,
        StageKind.SCAN,
        StageKind.MAP,
        StageKind.MAP,
        StageKind.MAP_SCAN,
    ]
    compiled_ckpt = backend.compile(impl_ckpt)
    fwd_ckpt_src = next(
        Path(compiled_ckpt.source_directory.name).glob("*_forward.py")
    ).read_text()
    bwd_ckpt_src = next(
        Path(compiled_ckpt.source_directory.name).glob("*_backward.py")
    ).read_text()
    assert "def partial_map_fold(" in fwd_ckpt_src
    assert "def scan_partials(" in fwd_ckpt_src
    assert "ct.store(checkpoint_execution_" in fwd_ckpt_src
    assert "ct.insert(" in bwd_ckpt_src
    assert "ct.extract(" in bwd_ckpt_src
    assert "state_prefix_acting_value = next_prefix_acting_value" in bwd_ckpt_src
    assert "ct.mma(" not in bwd_ckpt_src.split("def embed_output_vjp_region", 1)[1].split("@ct.kernel", 1)[0]

    # Verify batched vs scalar sweep parity on CuTileBackend for AffineLWS!
    prob_lws = PlanningProblem(
        prep_lws.program, prep_lws.analytical_target, sizes_lws
    )
    batched = prob_lws.sweep(backward=True, max_candidates=24, batch_size=7)
    scalar = prob_lws.sweep(backward=True, max_candidates=24, batched=False)
    assert len(batched.estimates) == len(scalar.estimates) > 0
    import pytest
    for est_b, est_s in zip(batched.estimates, scalar.estimates, strict=True):
        assert est_b.candidate == est_s.candidate
        assert float(est_b.cost.estimated_seconds) == pytest.approx(
            float(est_s.cost.estimated_seconds), rel=1e-12
        )

    # Verify reference execution of CuTile's realized PrimitivePlan matches PyTorch!
    torch.manual_seed(2)
    sc = (0.1 * torch.randn(2, 16)).requires_grad_(True)
    lw = torch.randn(2, 16, requires_grad=True)
    val = torch.randn(2, 16, 8, requires_grad=True)
    cot = torch.randn(2, 8)
    rev_excl = sc.flip((1,)).cumsum(1) - sc.flip((1,))
    ref_out = torch.einsum("br,brd->bd", (lw + rev_excl.flip((1,))).softmax(-1), val)
    ref_grads = torch.autograd.grad(ref_out, (sc, lw, val), cot)

    out_ref, grads_ref = execute_primitive_plan_with_backward(
        prep_lws.program,
        impl_ckpt.execution,
        {"scale": sc.detach(), "log_weight": lw.detach(), "value": val.detach()},
        {"value": cot},
    )
    torch.testing.assert_close(out_ref["value"], ref_out, rtol=1e-4, atol=1e-4)
    for name, expected in zip(("scale", "log_weight", "value"), ref_grads, strict=True):
        torch.testing.assert_close(grads_ref[name], expected, rtol=1e-4, atol=1e-4)


def test_cutile_generic_associative_fold_emits_for_custom_record_algebra():
    @record
    class PairState:
        total: TensorField = TensorField()
        count: TensorField = TensorField()

    from cutilereduce.experimental import (
        FinalizeContext,
        FoldAlgebra,
        Monoid,
        TensorStructure,
    )

    class PairMonoid(Monoid[PairState]):
        commutative = True
        structure = TensorStructure.from_record(PairState)

        def identity(self) -> PairState:
            return PairState(total=PairState.total.zeros(), count=PairState.count.zeros())

        def combine(self, left: PairState, right: PairState) -> PairState:
            return PairState(
                total=left.total + right.total,
                count=left.count + right.count,
            )

    class PairAlgebra(FoldAlgebra[PairState, PairState, PairState]):
        finalize_context = FinalizeContext.NONE
        semantic = PairMonoid()
        execution = PairMonoid()
        accumulator = PairMonoid()

        def to_execution(self, semantic: PairState) -> PairState:
            return semantic

        def to_semantic(self, execution: PairState) -> PairState:
            return execution

        def embed(self, execution: PairState, semantic_cotangent: PairState) -> PairState:
            return semantic_cotangent

        def finalize(self, factor: PairState, accumulator: PairState, *, prefix=None) -> PairState:
            return accumulator

    spec = FoldSpec(
        inputs={"x": TensorSpec(("b", "r"))},
        batch_axes=("b",),
        fold_axes=("r",),
    )

    @fold(spec=spec, algebra=PairAlgebra(), read=lambda s: s.total / s.count)
    def mean_op(inputs):
        x = inputs["x"]
        return PairState(total=x, count=x * 0.0 + 1.0)

    program = mean_op.lower()
    sizes = {"b": 2, "r": 4}
    online = build_schedule_space(program).forward[0]
    source = emit_cutile_source(
        specialize_cutile_schedule(program, online, sizes, tiles={"b": 2, "r": 2})
    )
    assert "_map_fold_combine_combine_" in source
    assert "ct.extract(" in source
    bwd_source = emit_cutile_backward_source(
        compile_cutile_candidate(
            mean_op,
            PlanningProblem(
                program,
                cutile_analytical_target(
                    workers=2,
                    contraction_flops_per_second=1e12,
                    scalar_ops_per_second=1e10,
                    transcendental_ops_per_second=1e9,
                    bytes_per_second=1e10,
                ),
                sizes,
            ),
            ScheduleCandidate("online", (("tile.b", 2), ("tile.r", 2)), True, "r"),
        ).backward_schedule
    )
    assert "def finalize_map_vjp" in bwd_source
