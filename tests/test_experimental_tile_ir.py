"""Target-neutral unit tests for shared Tile-IR (RegionPlan, ContractionPlan, TileMaskGuard, lower_forward_stage)."""

from __future__ import annotations

from cutilereduce.experimental import (
    Add,
    FoldSpec,
    LogSumExp,
    LogWeightedSum,
    Product,
    TensorSpec,
    fold,
)
from cutilereduce.experimental.algebra.lws import LWSFactor
from cutilereduce.experimental.backends.cpu.backend import CpuBackend
from cutilereduce.experimental.backends.cpu.schedule import CpuTarget
from cutilereduce.experimental.ir import (
    CompoundIntervalGuard,
    ContractionAxes,
    IntervalGuard,
    RegionPlanConfig,
    TensorNode,
    build_tile_mask_guard,
    plan_contraction,
    plan_region,
)
from cutilereduce.experimental.ir.ops_api import (
    axis_index,
    contract,
    where,
)
from cutilereduce.experimental.planning.analysis import ScheduleCandidate
from cutilereduce.experimental.planning.ssa import liveness, lower_forward_stage


def _attention_program():
    spec = FoldSpec(
        {
            "query": TensorSpec(("h", "l", "dqk"), "float32"),
            "key": TensorSpec(("h", "r", "dqk"), "float32"),
            "value": TensorSpec(("h", "r", "dv"), "float32"),
        },
        batch_axes=("h", "l"),
        fold_axes=("r",),
    )

    @fold(spec=spec, algebra=LogWeightedSum(("dv",)), read=lambda s: s.value)
    def op(inputs):
        scores = contract(inputs["query"], inputs["key"], over=("dqk",))
        return LWSFactor(log_weight=scores, value=inputs["value"])

    return op.lower()


def test_plan_region_config_toggles_are_target_neutral():
    program = _attention_program()
    region = program.map_fold_combine

    full_plan = plan_region(
        region,
        config=RegionPlanConfig(
            specialize_full_domain=True,
            enable_row_pipelines=True,
            enable_buffer_reuse=True,
        ),
    )
    assert full_plan.pipelines, "online attention map_fold_combine should form a RowPipeline"
    assert any(
        step.reused_from is not None or step.reused_map for step in full_plan.steps
    ), "buffer reuse should recycle last-use buffers when enabled"

    no_pipe = plan_region(
        region,
        config=RegionPlanConfig(
            specialize_full_domain=True,
            enable_row_pipelines=False,
            enable_buffer_reuse=False,
        ),
    )
    assert not no_pipe.pipelines
    assert all(step.reused_from is None and not step.reused_map for step in no_pipe.steps)


def test_plan_contraction_direct_transpose_and_permute_modes():
    partition = ContractionAxes(batch=("h",), lhs_free=("l",), rhs_free=("r",), reduce=("d",))
    q_node = TensorNode(0, "argument", (), ("h", "l", "d"), "float32")
    k_node = TensorNode(1, "argument", (), ("h", "r", "d"), "float32")
    k_perm_node = TensorNode(2, "argument", (), ("r", "h", "d"), "float32")
    c_node = TensorNode(
        3,
        "contract",
        (0, 1),
        ("h", "l", "r"),
        "float32",
        (("contraction_axes", partition),),
    )
    sizes = {"h": 1, "l": 128, "r": 256, "d": 64}

    cpu_plan = plan_contraction(
        c_node, [q_node, k_node], sizes, squeeze_unit_batch=True, squeeze_unit_axes=True
    )
    assert not cpu_plan.use_batched
    assert cpu_plan.lhs.mode == "direct" and cpu_plan.lhs.shape == (128, 64)
    assert cpu_plan.rhs.mode == "transpose" and cpu_plan.rhs.transposed_shape == (256, 64)
    assert cpu_plan.output_permutation is None

    cutile_plan = plan_contraction(
        c_node,
        [q_node, k_node],
        sizes,
        squeeze_unit_batch=False,
        squeeze_unit_axes=False,
        allow_lhs_transpose=False,
    )
    assert cutile_plan.use_batched
    assert cutile_plan.lhs.mode == "direct" and cutile_plan.lhs.shape == (1, 128, 64)
    assert cutile_plan.rhs.mode == "transpose" and cutile_plan.rhs.transposed_shape == (1, 256, 64)

    # General non-block-transposed permutation falls back to permute mode
    perm_plan = plan_contraction(
        c_node,
        [q_node, k_perm_node],
        {"h": 4, "l": 128, "r": 256, "d": 64},
        squeeze_unit_batch=True,
        squeeze_unit_axes=True,
    )
    assert perm_plan.use_batched
    assert perm_plan.rhs.mode == "permute" and perm_plan.rhs.permutation == (1, 2, 0)


def test_build_tile_mask_guard_handles_all_comparisons_and_rejects_partial_products():
    for cmp_fn, expected_type, expected_op in [
        (lambda a, b: a < b, IntervalGuard, "lt"),
        (lambda a, b: a <= b, IntervalGuard, "le"),
        (lambda a, b: a > b, IntervalGuard, "gt"),
        (lambda a, b: a >= b, IntervalGuard, "ge"),
        (lambda a, b: a == b, CompoundIntervalGuard, "and"),
        (lambda a, b: a != b, CompoundIntervalGuard, "or"),
    ]:
        spec = FoldSpec(
            {"x": TensorSpec(("l", "r"), "float32")},
            batch_axes=("l",),
            fold_axes=("r",),
        )

        @fold(spec=spec, algebra=LogSumExp(), read=lambda s: s)
        def op(inputs, _cmp=cmp_fn):
            return where(_cmp(axis_index("r"), axis_index("l")), inputs["x"], float("-inf"))

        program = op.lower()
        guard = build_tile_mask_guard(program.map_fold)
        assert isinstance(guard, expected_type)
        assert guard.op == expected_op

    # Partially unmasked Product must not produce a tile guard
    partial_spec = FoldSpec(
        {"x": TensorSpec(("l", "r"), "float32")},
        batch_axes=("l",),
        fold_axes=("r",),
    )

    @fold(
        spec=partial_spec,
        algebra=Product(lse=LogSumExp(), masked=Add()),
        read=lambda s: s["lse"].value + s["masked"].value,
    )
    def partial_op(inputs):
        x = inputs["x"]
        return {
            "lse": x,
            "masked": where(axis_index("r") <= axis_index("l"), x, 0.0),
        }

    assert build_tile_mask_guard(partial_op.lower().map_fold) is None


def test_lower_forward_stage_and_cpu_primitive_plan_tiled_stage():
    program = _attention_program()
    sizes = {"h": 1, "l": 128, "r": 256, "dqk": 32, "dv": 32}

    online_stage = lower_forward_stage(
        program, sizes, tiles={"h": 1, "l": 64, "r": 64}, full_fold=False
    )
    assert online_stage.loop is not None
    assert online_stage.loop.axis.axis == "r"
    assert liveness(online_stage)

    full_stage = lower_forward_stage(
        program, sizes, tiles={"h": 1, "l": 64, "r": 256}, full_fold=True
    )
    assert full_stage.loop is None
    assert liveness(full_stage)

    # CPU PrimitivePlan attaches forward TiledStage for single-partition online schedules
    backend = CpuBackend()
    prepared = backend.specialize(program, CpuTarget.detect(), sizes=sizes)
    candidate = ScheduleCandidate(
        "online",
        (("tile.h", 1), ("tile.l", 64), ("tile.r", 64)),
        False,
        None,
    )
    realized = backend.realize(prepared, candidate)
    forward_stage = realized.execution.forward_stages[0]
    assert forward_stage.tiled_stage == online_stage


def test_lse_lower_fold_accumulate_and_cutile_tier1_codegen():
    from cutilereduce.experimental.backends.cutile.backend import CuTileBackend
    from cutilereduce.experimental.backends.cutile.codegen import (
        emit_cutile_backward_source,
        emit_cutile_source,
    )
    from cutilereduce.experimental.backends.cutile.target import CuTileTarget
    from examples.experimental_cpu_tiles import build_workload

    backend = CuTileBackend()
    target = CuTileTarget("offline_gpu", 128)

    # 1. Divisible causal attention: full-domain specialized, tightened causal loop, fused dQ MMA
    causal = build_workload("causal_attention", length=256, dimension=64, vocab=1024)
    c_prep = backend.specialize(causal.op.lower(), target, sizes=causal.sizes)
    c_cand = ScheduleCandidate(
        "online",
        (("tile.h", 1), ("tile.l", 64), ("tile.r", 64), ("backward_tile.l", 64), ("backward_tile.r", 64)),
        True,
        "r",
    )
    c_impl = backend.realize(c_prep, c_cand)
    c_fwd = emit_cutile_source(c_impl.forward)
    c_bwd = emit_cutile_backward_source(c_impl.backward)
    assert "domain_valid" not in c_fwd and "if loop_extra:" not in c_fwd
    assert "for loop_tile in range(ct.maximum(0, ct.minimum(" in c_fwd
    assert "domain_valid" not in c_bwd and "if loop_extra:" not in c_bwd
    assert "state_query_iter +=" not in c_bwd
    assert "acc_partial_grad_input_query" in c_bwd

    # 2. Divisible xentropy: single-pass exp2 online LogSumExp, fused dContext MMA
    xe = build_workload("xentropy", length=128, dimension=64, vocab=256)
    x_prep = backend.specialize(xe.op.lower(), target, sizes=xe.sizes)
    x_cand = ScheduleCandidate(
        "online",
        (("tile.l", 64), ("tile.v", 64), ("backward_tile.l", 64), ("backward_tile.v", 64)),
        True,
        "v",
    )
    x_impl = backend.realize(x_prep, x_cand)
    x_fwd = emit_cutile_source(x_impl.forward)
    x_bwd = emit_cutile_backward_source(x_impl.backward)
    assert "ct.exp2(" in x_fwd and "ct.exp(" not in x_fwd
    assert "domain_valid" not in x_fwd and "if loop_extra:" not in x_fwd
    assert "state_context_iter +=" not in x_bwd

    # 3. Non-divisible padded attention: retains domain_valid / physical_valid
    padded_sizes = {"h": 1, "l": 100, "r": 100, "dqk": 64, "dv": 64}
    p_prep = backend.specialize(causal.op.lower(), target, sizes=padded_sizes)
    p_impl = backend.realize(p_prep, c_cand)
    p_fwd = emit_cutile_source(p_impl.forward)
    assert "domain_valid" in p_fwd and "physical_valid" in p_fwd


def test_cutile_tier2_bf16_2d_mma_where_folding_and_combine_peeling():
    from cutilereduce.experimental import FoldSpec, LogWeightedSum, TensorSpec, fold
    from cutilereduce.experimental.algebra.lws import LWSFactor
    from cutilereduce.experimental.backends.cutile.backend import CuTileBackend
    from cutilereduce.experimental.backends.cutile.codegen import (
        emit_cutile_backward_source,
        emit_cutile_source,
    )
    from cutilereduce.experimental.backends.cutile.target import CuTileTarget
    from cutilereduce.experimental.ir import PrecisionPolicy, cast, contract
    from examples.experimental_cpu_tiles import build_workload

    backend = CuTileBackend()
    target = CuTileTarget("offline_gpu", 128)

    # 1. BF16 attention backward: FP32 carry, fused dQ MMA, single cast at store,
    #    deduped operand cast, and native 2D ct.mma (no unit batch dim)
    bf16_spec = FoldSpec(
        inputs={
            "query": TensorSpec(("h", "l", "dqk"), dtype="bfloat16"),
            "key": TensorSpec(("h", "r", "dqk"), dtype="bfloat16"),
            "value": TensorSpec(("h", "r", "dv"), dtype="bfloat16"),
        },
        batch_axes=("h", "l"),
        fold_axes=("r",),
        inner_axes=("dqk", "dv"),
    )

    @fold(
        spec=bf16_spec,
        algebra=LogWeightedSum(),
        read=lambda state: state.value,
        precision=PrecisionPolicy(
            matmul_operand_dtype="bfloat16",
            matmul_accumulator_dtype="float32",
            allow_matmul_rounding=True,
        ),
    )
    def bf16_op(inputs):
        return LWSFactor(
            log_weight=contract(inputs["query"], inputs["key"], over=("dqk",), dtype="float32"),
            value=cast(inputs["value"], "float32"),
        )

    bf16_sizes = {"h": 4, "l": 512, "r": 512, "dqk": 128, "dv": 128}
    bf16_prep = backend.specialize(bf16_op.lower(), target, sizes=bf16_sizes)
    bf16_cand = ScheduleCandidate(
        "online",
        (("tile.h", 1), ("tile.l", 64), ("tile.r", 64), ("backward_tile.l", 64), ("backward_tile.r", 64)),
        True,
        "r",
    )
    bf16_impl = backend.realize(bf16_prep, bf16_cand)
    bf16_fwd = emit_cutile_source(bf16_impl.forward)
    bf16_bwd = emit_cutile_backward_source(bf16_impl.backward)

    assert "state_query_iter = ct.zeros((1, 64, 128), ct.float32)" in bf16_bwd
    assert "state_query_iter +=" not in bf16_bwd
    assert "acc_partial_grad_input_query" in bf16_bwd
    assert "(state_query_iter).astype(ct.bfloat16)" in bf16_bwd
    assert "ct.zeros((64, 64), ct.float32)" in bf16_fwd
    assert "ct.zeros((1, 64, 64), ct.float32)" not in bf16_fwd
    assert bf16_bwd.count("(accumulator_value).astype(ct.bfloat16)") == 1
    assert "= True" not in bf16_fwd

    # 2. Full-domain xentropy backward: no constant-True where masks
    xe = build_workload("xentropy", length=128, dimension=64, vocab=256)
    x_prep = backend.specialize(xe.op.lower(), target, sizes=xe.sizes)
    x_cand = ScheduleCandidate(
        "online",
        (("tile.l", 64), ("tile.v", 64), ("backward_tile.l", 64), ("backward_tile.v", 64)),
        True,
        "v",
    )
    x_impl = backend.realize(x_prep, x_cand)
    x_bwd = emit_cutile_backward_source(x_impl.backward)
    assert "= True" not in x_bwd

    # 3. Partitioned forward combine_partials: peels part_idx = 0
    part_cand = ScheduleCandidate(
        "partial_fold",
        (("tile.h", 1), ("tile.l", 64), ("tile.r", 64), ("partition_count", 4)),
        False,
        None,
    )
    part_impl = backend.realize(bf16_prep, part_cand)
    part_fwd = emit_cutile_source(part_impl.forward)
    combine_section = part_fwd.split("def combine_partials(")[1]
    assert "for part_idx in range(1, 4):" in combine_section
    assert "execution_identity()" not in combine_section


