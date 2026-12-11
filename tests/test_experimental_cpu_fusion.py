"""Native CPU fusion preserves broadcasting, numerical domains and ownership."""

import hashlib

import pytest
import torch

from cutilereduce.experimental.ir.core import TensorRegionBuilder
from cutilereduce.experimental import TensorSignature
from cutilereduce.experimental.backends.cpu.fusion import RegionFusion
from cutilereduce.experimental.backends.cpu.regions import _emit_region
from cutilereduce.experimental.backends.reference import _execute_region


def _load(regions, sizes):
    from torch.utils.cpp_extension import load_inline
    source = "\n\n".join(_emit_region(name, region, sizes) for name, region in regions.items())
    return load_inline(
        "cutilereduce_fusion_" + hashlib.sha256(source.encode()).hexdigest()[:16],
        cpp_sources=source, functions=list(regions),
        extra_cflags=["-O2", "-march=native"], with_cuda=False,
    )


def _pointwise_region(dtype="float32"):
    ctx = TensorRegionBuilder(("b", "r"))
    x = ctx.expect("x", TensorSignature(("b", "r"), dtype))
    bias = ctx.expect("bias", TensorSignature(("b",), dtype))
    y = ctx.expect("y", TensorSignature(("b", "r"), dtype))
    exponential = ctx.exp(x - bias)
    masked = ctx.where(ctx.compare("gt", x, bias), exponential, ctx.full(exponential.axes, 0.0, dtype))
    ctx.yield_value("masked", masked)
    ctx.yield_value("sum", ctx.reduce("sum", x + y, ("r",)))
    ctx.yield_value("max", ctx.reduce("max", x + bias, ("r",)))
    ctx.yield_value("dot", ctx.contract(x, y, over=("r",), dtype=dtype))
    ctx.yield_value("probability", ctx.where(ctx.compare("gt", x, bias), ctx.sigmoid(x), ctx.full(x.axes, 0.0, dtype)))
    return ctx.finish_region()


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_native_fusion_strides_tails_nan_and_broadcast(dtype):
    sizes = {"b": 3, "r": 17}
    region = _pointwise_region(dtype)
    fusion = RegionFusion(region)
    assert all(step.kind != "aten" for step in fusion.steps)
    module = _load({"fused": region}, sizes)
    for transpose in (False, True):
        x = (torch.randn(17, 3).T if transpose else torch.randn(3, 17)).to(getattr(torch, dtype))
        x[0, 0] = float('nan')
        inputs = {"x": x, "bias": torch.randn(3, dtype=x.dtype), "y": torch.randn(3, 17, dtype=x.dtype)}
        copies = {key: value.clone() for key, value in inputs.items()}
        expected = _execute_region(region, inputs)
        for _ in range(2):
            actual = module.fused(*inputs.values())
            for result, reference in zip(actual, expected.values(), strict=True):
                torch.testing.assert_close(result, reference, equal_nan=True)
        for key in inputs:
            torch.testing.assert_close(inputs[key], copies[key], equal_nan=True)


def test_last_use_reuse_and_saved_alias_protection():
    ctx = TensorRegionBuilder(("m", "k", "n"))
    lhs = ctx.expect("lhs", TensorSignature(("m", "k")))
    rhs = ctx.expect("rhs", TensorSignature(("k", "n")))
    product = ctx.contract(lhs, rhs, over=("k",))
    result = ctx.exp(product * 0.5 + 1.0)
    ctx.yield_value("result", result)
    private = ctx.finish_region()
    assert any(step.reused_from == product.id for step in RegionFusion(private).steps)

    ctx.yield_value("saved", ctx.stop_gradient(product))
    saved = ctx.finish_region()
    module = _load({"private_buffer": private, "saved": saved}, {"m": 3, "k": 4, "n": 5})
    a, b = torch.randn(3, 4), torch.randn(4, 5)
    expected = a @ b
    for _ in range(2):
        torch.testing.assert_close(module.private_buffer(a, b)[0], (expected * 0.5 + 1).exp())
        actual, preserved = module.saved(a, b)
        torch.testing.assert_close(actual, (expected * 0.5 + 1).exp())
        torch.testing.assert_close(preserved, expected)


def test_mixed_dtype_fallback_and_borrowed_inputs():
    ctx = TensorRegionBuilder(("b", "r"))
    x = ctx.expect("x", TensorSignature(("b", "r"), "float32"))
    target = ctx.expect("target", TensorSignature(("b",), "int64"))
    value = ctx.where(ctx.compare("eq", ctx.axis_index("r"), target), x, ctx.full(x.axes, 0.0))
    ctx.yield_value("target_value", ctx.reduce("sum", value, ("r",)))
    ctx.yield_value("all", x)
    region = ctx.finish_region()
    module = _load({"mixed": region}, {"b": 3, "r": 17})
    x = torch.randn(3, 17)
    original = x.clone()
    selected, all_values = module.mixed(x, torch.tensor([0, 9, 16]))
    torch.testing.assert_close(selected, x[torch.arange(3), torch.tensor([0, 9, 16])])
    torch.testing.assert_close(all_values, original)
    torch.testing.assert_close(x, original)
    assert all(step.kind != "aten" for step in RegionFusion(region).steps)


def test_pointwise_result_and_row_sum_share_a_pass():
    ctx = TensorRegionBuilder(("b", "r"))
    x = ctx.expect("x", TensorSignature(("b", "r")))
    weights = ctx.exp(x - 1.0)
    ctx.yield_value("weights", weights)
    ctx.yield_value("normalizer", ctx.reduce("sum", weights, ("r",)))
    region = ctx.finish_region()
    fusion = RegionFusion(region)
    assert len(fusion.steps) == 1
    assert len(fusion.steps[0].outputs) == 2
    module = _load({"weights_and_sum": region}, {"b": 3, "r": 17})
    x = torch.randn(3, 17)
    actual_weights, normalizer = module.weights_and_sum(x)
    torch.testing.assert_close(actual_weights, (x - 1).exp())
    torch.testing.assert_close(normalizer, (x - 1).exp().sum(-1))


def test_selected_boolean_masks_remain_simd_predicates():
    ctx = TensorRegionBuilder(("b", "r"))
    x = ctx.expect("x", TensorSignature(("b", "r")))
    positive = ctx.compare("gt", x, 0.0)
    valid = ctx.where(positive, ctx.domain_valid(("b", "r")),
                      ctx.full(("b", "r"), False, "bool"))
    ctx.yield_value("positive", ctx.where(valid, x, ctx.full(x.axes, 0.0)))
    ctx.yield_value("negative", ctx.where(ctx.logical_not(valid), x, ctx.full(x.axes, 0.0)))
    always = ctx.where(ctx.domain_valid(x.axes), ctx.full(x.axes, True, "bool"),
                       ctx.full(x.axes, False, "bool"))
    ctx.yield_value("identity", ctx.where(always, x, ctx.full(x.axes, 0.0)))
    region = ctx.finish_region()
    module = _load({"predicates": region}, {"b": 3, "r": 17})
    x = torch.linspace(-3, 3, 51).reshape(3, 17)
    positive, negative, identity = module.predicates(x)
    torch.testing.assert_close(identity, x)
    torch.testing.assert_close(positive, torch.where(x > 0, x, 0.0))
    torch.testing.assert_close(negative, torch.where(x <= 0, x, 0.0))


def test_compiled_parallel_for_uses_requested_workers():
    import sys
    from torch.utils.cpp_extension import load_inline
    from cutilereduce.experimental.backends.cpu.runtime import _cpu_build_flags
    if not sys.platform.startswith("linux") or not torch.backends.openmp.is_available():
        pytest.skip("requires the Linux OpenMP CPU build")
    source = '''
#include <ATen/Parallel.h>
torch::Tensor worker_ids() {
  auto result = at::empty({512}, at::TensorOptions().dtype(at::kLong));
  auto* data = result.data_ptr<int64_t>();
  at::parallel_for(0, 512, 1, [&](int64_t begin, int64_t end) {
    for (int64_t i = begin; i < end; ++i) data[i] = at::get_thread_num();
  });
  return result;
}
'''
    cflags, ldflags = _cpu_build_flags()
    module = load_inline(
        "cutilereduce_thread_probe_" + hashlib.sha256(source.encode()).hexdigest()[:16],
        cpp_sources=source, functions=["worker_ids"], extra_cflags=cflags,
        extra_ldflags=ldflags, with_cuda=False,
    )
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(4)
        assert set(module.worker_ids().tolist()) == {0, 1, 2, 3}
        torch.set_num_threads(1)
        assert set(module.worker_ids().tolist()) == {0}
    finally:
        torch.set_num_threads(previous)


def test_online_attention_parallel_workers_preserve_custom_autograd():
    from cutilereduce.experimental.backends.cpu.schedule import CpuTarget
    from cutilereduce.experimental.planning.analysis import PlanningProblem, ScheduleCandidate
    from cutilereduce.experimental.backends.cpu.tuning import compile_cpu_candidate, cpu_analytical_target
    from cutilereduce.experimental import FoldSpec, LogWeightedSum, TensorSpec, fold
    from cutilereduce.experimental.algebra.lws import LWSFactor
    from cutilereduce.experimental.ir import contract
    sizes = {"h": 1, "l": 8, "g": 1, "r": 17, "dqk": 4, "dv": 5}
    spec = FoldSpec({
        "query": TensorSpec(("h", "l", "g", "dqk")),
        "key": TensorSpec(("h", "r", "dqk")),
        "value": TensorSpec(("h", "r", "dv")),
    }, ("h", "l", "g"), ("r",))

    @fold(spec=spec, algebra=LogWeightedSum(), read=lambda state: state.value)
    def op(inputs):
        return LWSFactor(
            log_weight=contract(inputs["query"], inputs["key"], over=("dqk",)),
            value=inputs["value"],
        )
    def reference(q, k, v):
        return torch.bmm(torch.bmm(q.squeeze(2), k.transpose(1, 2)).softmax(-1), v).unsqueeze(2)
    target = CpuTarget("parallel_test", 4, 32, 64)
    problem = PlanningProblem(op.lower(), cpu_analytical_target(target), sizes)
    candidate = ScheduleCandidate("online", tuple(sorted({
        "tile.h": 1, "tile.g": 1, "tile.l": 2, "tile.r": 8,
        "backward_tile.l": 2, "backward_tile.r": 17,
    }.items())), True, "l")
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(4)
        compiled = compile_cpu_candidate(op, problem, candidate, target=target)
        inputs = (torch.randn(1, 8, 1, 4, requires_grad=True),
                  torch.randn(1, 17, 4, requires_grad=True),
                  torch.randn(1, 17, 5, requires_grad=True))
        cotangent = torch.randn(1, 8, 1, 5)
        for threads in (1, 4):
            torch.set_num_threads(threads)
            with torch.no_grad():
                assert not compiled(*inputs).requires_grad
            actual, expected = compiled(*inputs), reference(*inputs)
            torch.testing.assert_close(actual, expected, rtol=2e-4, atol=2e-5)
            actual_grad = torch.autograd.grad(actual, inputs, cotangent)
            expected_grad = torch.autograd.grad(expected, inputs, cotangent)
            for actual, expected in zip(actual_grad, expected_grad, strict=True):
                torch.testing.assert_close(actual, expected, rtol=2e-4, atol=2e-5)
    finally:
        torch.set_num_threads(previous)


def test_trailing_unit_axis_vectorizes_and_merges_multi_output_pointwise():
    ctx = TensorRegionBuilder(("h", "l", "g"))
    acc_max = ctx.expect("acc_max", TensorSignature(("h", "l", "g"), "float32"))
    tile_max = ctx.expect("tile_max", TensorSignature(("h", "l", "g"), "float32"))
    new_max = ctx.where(ctx.compare("gt", acc_max, tile_max), acc_max, tile_max)
    valid = ctx.compare("ne", new_max, float("-inf"))
    safe_max = ctx.where(valid, new_max, 0.0)
    rescale = ctx.where(valid, ctx.exp2(acc_max - safe_max), 0.0)
    ctx.yield_value("new_max", new_max)
    ctx.yield_value("rescale", rescale)
    region = ctx.finish_region()
    fusion = RegionFusion(region)
    assert len(fusion.steps) == 1
    assert len(fusion.steps[0].outputs) == 2
    sizes = {"h": 1, "l": 64, "g": 1}
    module = _load({"carrier_update": region}, sizes)
    inputs = {
        "acc_max": torch.randn(1, 64, 1),
        "tile_max": torch.randn(1, 64, 1),
    }
    inputs["acc_max"][0, 0, 0] = float("-inf")
    inputs["tile_max"][0, 0, 0] = float("-inf")
    expected = _execute_region(region, inputs)
    actual = module.carrier_update(*inputs.values())
    for got, ref in zip(actual, expected.values(), strict=True):
        torch.testing.assert_close(got, ref)


def test_row_invariant_hoisting_and_gemm_operand_fusion():
    ctx = TensorRegionBuilder(("h", "l", "g", "r", "dv"))
    scale = ctx.expect("scale", TensorSignature(("h", "l", "g"), "float32"))
    acc = ctx.expect("acc", TensorSignature(("h", "l", "g", "dv"), "float32"))
    weights = ctx.expect("weights", TensorSignature(("h", "l", "g", "r"), "float32"))
    val = ctx.expect("val", TensorSignature(("h", "r", "dv"), "float32"))
    gt = ctx.compare("gt", scale, 0.0)
    safe = ctx.where(gt, scale, 1.0)
    scaled_acc = acc * safe
    accumulated = ctx.contract_accumulate(scaled_acc, weights, val, over=("r",))
    ctx.yield_value("out", accumulated)
    region = ctx.finish_region()
    fusion = RegionFusion(region)
    assert [step.kind for step in fusion.steps] == ["pointwise", "gemm"]
    sizes = {"h": 1, "l": 16, "g": 1, "r": 8, "dv": 32}
    module = _load({"scaled_baddbmm": region}, sizes)
    inputs = {
        "scale": torch.randn(1, 16, 1),
        "acc": torch.randn(1, 16, 1, 32),
        "weights": torch.randn(1, 16, 1, 8),
        "val": torch.randn(1, 8, 32),
    }
    expected = _execute_region(region, inputs)
    actual = module.scaled_baddbmm(*inputs.values())
    torch.testing.assert_close(actual[0], expected["out"], rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("heads", [1, 2])
def test_strip_mined_row_pipeline_parity_and_ephemeral_scratch(dtype, heads):
    from cutilereduce.experimental import FoldSpec, LogWeightedSum, TensorSpec, fold
    from cutilereduce.experimental.algebra.lws import LWSFactor
    from cutilereduce.experimental.ir import contract

    spec = FoldSpec(
        {
            "query": TensorSpec(("h", "l", "g", "dqk"), dtype),
            "key": TensorSpec(("h", "r", "dqk"), dtype),
            "value": TensorSpec(("h", "r", "dv"), dtype),
        },
        ("h", "l", "g"),
        ("r",),
    )

    @fold(spec=spec, algebra=LogWeightedSum(dtype=dtype), read=lambda s: s.value)
    def op(inputs):
        return LWSFactor(
            log_weight=contract(inputs["query"], inputs["key"], over=("dqk",)),
            value=inputs["value"],
        )

    program = op.lower(backward=False)
    region = program.map_fold_combine
    fusion = RegionFusion(region)
    assert [step.kind for step in fusion.steps] == ["gemm", "pipeline", "gemm"]
    pipeline = fusion.pipelines[fusion.steps[1].root]
    assert len(pipeline.ephemeral_outputs) == 3
    assert fusion.steps[2].reused_from is not None

    sizes = {"h": heads, "l": 19, "g": 2, "r": 37, "dqk": 11, "dv": 13}
    module = _load({"mfc": region}, sizes)
    tdtype = getattr(torch, dtype)
    torch.manual_seed(17)
    inputs = {
        "query": torch.randn(heads, 19, 2, 11, dtype=tdtype),
        "key": torch.randn(heads, 37, 11, dtype=tdtype),
        "value": torch.randn(heads, 37, 13, dtype=tdtype),
        "accumulator.maximum": torch.randn(heads, 19, 2, dtype=tdtype),
        "accumulator.normalizer": torch.rand(heads, 19, 2, dtype=tdtype) + 0.1,
        "accumulator.numerator": torch.randn(heads, 19, 2, 13, dtype=tdtype),
    }
    inputs["accumulator.maximum"][0, 0, 0] = float("-inf")
    inputs["accumulator.normalizer"][0, 0, 0] = 0.0
    inputs["accumulator.numerator"][0, 0, 0] = 0.0
    expected = _execute_region(region, inputs)
    actual = module.mfc(*inputs.values())
    for got, ref in zip(actual, expected.values(), strict=True):
        torch.testing.assert_close(got, ref, rtol=5e-4, atol=5e-5)


def test_cross_gemm_pointwise_merge_and_multi_buffer_reuse():
    from examples.experimental_cpu_single_tile import attention_operator

    program = attention_operator().lower(backward=True)
    region = program.map_finalize_map_vjp
    assert region is not None
    fusion = RegionFusion(region)
    pointwise_steps = [step for step in fusion.steps if step.kind == "pointwise"]
    assert len(pointwise_steps) == 1
    assert len(pointwise_steps[0].reused_map) == 2

    sizes = {"h": 2, "l": 11, "g": 3, "r": 17, "dqk": 8, "dv": 6}
    module = _load({"bwd_vjp": region}, sizes)
    torch.manual_seed(29)
    inputs = {}
    for name, node_id in region.arguments:
        node = region.nodes[node_id]
        shape = tuple(sizes[a] for a in node.axes)
        inputs[name] = torch.randn(*shape)
    expected = _execute_region(region, inputs)
    actual = module.bwd_vjp(*inputs.values())
    for got, ref in zip(actual, expected.values(), strict=True):
        torch.testing.assert_close(got, ref, rtol=5e-4, atol=5e-5)


def test_xentropy_target_index_fuses_pipeline_and_matches_autograd():
    from cutilereduce.experimental import (
        Add,
        FoldSpec,
        LogSumExp,
        Product,
        TensorSpec,
        fold,
    )
    from cutilereduce.experimental.algebra.add import ScalarRecord
    from cutilereduce.experimental.backends.cpu.runtime import compile_cpu
    from cutilereduce.experimental.backends.cpu.schedule import CpuScheduleConfig
    from cutilereduce.experimental.ir import axis_index, contract, where

    spec = FoldSpec(
        {
            "context": TensorSpec(("l", "d"), "float32"),
            "weights": TensorSpec(("v", "d"), "float32"),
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
    )
    def op(inputs):
        logits = contract(inputs["context"], inputs["weights"], over=("d",))
        return alg.value(
            normalizer=ScalarRecord(value=logits),
            target=ScalarRecord(
                value=where(axis_index("v") == inputs["target"], logits, 0.0)
            ),
        )

    program = op.lower(backward=True)
    fwd_fusion = RegionFusion(program.map_fold_combine)
    assert [step.kind for step in fwd_fusion.steps] == ["gemm", "pipeline"]
    bwd_fusion = RegionFusion(program.map_finalize_map_vjp)
    assert all(step.kind != "aten" for step in bwd_fusion.steps)

    compiled = compile_cpu(
        op,
        {"l": 19, "v": 67, "d": 13},
        backward=True,
        schedule=CpuScheduleConfig(chunk_sizes=(("v", 32),)),
    )
    torch.manual_seed(0)
    ctx = torch.randn(19, 13, requires_grad=True)
    weights = torch.randn(67, 13, requires_grad=True)
    target = torch.randint(0, 67, (19,), dtype=torch.int64)
    target[0], target[1], target[2] = 0, 32, 66
    actual = compiled(ctx, weights, target)
    cotangent = torch.randn_like(actual)
    actual_grads = torch.autograd.grad(actual, (ctx, weights), cotangent)

    ref_logits = ctx @ weights.T
    expected = torch.nn.functional.cross_entropy(ref_logits, target, reduction="none")
    expected_grads = torch.autograd.grad(expected, (ctx, weights), cotangent)
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)
    for got, ref in zip(actual_grads, expected_grads, strict=True):
        torch.testing.assert_close(got, ref, rtol=1e-4, atol=1e-5)


def test_attention_matmul_noncontiguous_fold_axis_matches_autograd():
    from cutilereduce.experimental import FoldSpec, LogWeightedSum, TensorSpec, fold
    from cutilereduce.experimental.algebra.lws import LWSFactor
    from cutilereduce.experimental.backends.cpu.runtime import compile_cpu
    from cutilereduce.experimental.backends.cpu.schedule import CpuScheduleConfig
    from cutilereduce.experimental.ir import contract

    spec = FoldSpec(
        {
            "query": TensorSpec(("l", "k", "dq"), "float32"),
            "key": TensorSpec(("r", "k", "dq"), "float32"),
            "value": TensorSpec(("k", "dv"), "float32"),
        },
        batch_axes=("l", "r"),
        fold_axes=("k",),
    )

    @fold(spec=spec, algebra=LogWeightedSum(("dv",)), read=lambda s: s.value)
    def op(inputs):
        return LWSFactor(
            log_weight=contract(inputs["query"], inputs["key"], over=("dq",)),
            value=inputs["value"],
        )

    compiled = compile_cpu(
        op,
        {"l": 11, "r": 19, "k": 37, "dq": 13, "dv": 7},
        backward=True,
        schedule=CpuScheduleConfig(chunk_sizes=(("k", 16),)),
    )
    torch.manual_seed(1)
    q = torch.randn(11, 37, 13, requires_grad=True)
    k = torch.randn(19, 37, 13, requires_grad=True)
    v = torch.randn(37, 7, requires_grad=True)
    actual = compiled(q, k, v)
    cotangent = torch.randn_like(actual)
    actual_grads = torch.autograd.grad(actual, (q, k, v), cotangent)

    scores = torch.einsum("lkd,rkd->lrk", q, k)
    expected = torch.einsum("lrk,kv->lrv", scores.softmax(-1), v)
    expected_grads = torch.autograd.grad(expected, (q, k, v), cotangent)
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)
    for got, ref in zip(actual_grads, expected_grads, strict=True):
        torch.testing.assert_close(got, ref, rtol=1e-4, atol=1e-5)


def test_causal_attention_fuses_and_matches_autograd():
    from cutilereduce.experimental import FoldSpec, LogWeightedSum, TensorSpec, fold
    from cutilereduce.experimental.algebra.lws import LWSFactor
    from cutilereduce.experimental.backends.cpu.runtime import compile_cpu
    from cutilereduce.experimental.backends.cpu.schedule import CpuScheduleConfig
    from cutilereduce.experimental.ir import axis_index, contract, where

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
        scores = contract(inputs["query"], inputs["key"], over=("dqk",)) * (16**-0.5)
        masked = where(axis_index("r") <= axis_index("l"), scores, float("-inf"))
        return LWSFactor(log_weight=masked, value=inputs["value"])

    program = op.lower(backward=True)
    from cutilereduce.experimental.ir.passes import discover_tile_mask

    assert discover_tile_mask(program.map_fold) is not None
    assert discover_tile_mask(program.map_fold_combine) is not None
    assert discover_tile_mask(program.map_finalize_map_vjp) is not None
    fwd_fusion = RegionFusion(program.map_fold)
    assert [step.kind for step in fwd_fusion.steps] == ["gemm", "pipeline", "gemm"]
    bwd_fusion = RegionFusion(program.map_finalize_map_vjp)
    bwd_pw = [step for step in bwd_fusion.steps if step.kind == "pointwise"]
    assert len(bwd_pw) == 1
    assert len(bwd_pw[0].reused_map) == 2

    compiled = compile_cpu(
        op,
        {"h": 1, "l": 35, "r": 35, "dqk": 16, "dv": 12},
        backward=True,
        schedule=CpuScheduleConfig(chunk_sizes=(("l", 16), ("r", 16))),
        backward_schedule=CpuScheduleConfig(chunk_sizes=(("l", 16), ("r", 16))),
    )
    torch.manual_seed(3)
    q = torch.randn(1, 35, 16, requires_grad=True)
    k = torch.randn(1, 35, 16, requires_grad=True)
    v = torch.randn(1, 35, 12, requires_grad=True)
    actual = compiled(q, k, v)
    cotangent = torch.randn_like(actual)
    actual_grads = torch.autograd.grad(actual, (q, k, v), cotangent)

    ref_scores = (q @ k.transpose(-1, -2)) * (16**-0.5)
    causal = torch.tril(torch.ones(35, 35, dtype=torch.bool))
    ref_scores = ref_scores.masked_fill(~causal, float("-inf"))
    expected = ref_scores.softmax(-1) @ v
    expected_grads = torch.autograd.grad(expected, (q, k, v), cotangent)
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)
    for got, ref in zip(actual_grads, expected_grads, strict=True):
        torch.testing.assert_close(got, ref, rtol=1e-4, atol=1e-5)


def test_diagonal_indexed_gather_matches_reference():
    from cutilereduce.experimental import Add, FoldSpec, TensorSpec, fold
    from cutilereduce.experimental.algebra.add import ScalarRecord
    from cutilereduce.experimental.backends.cpu.runtime import compile_cpu
    from cutilereduce.experimental.backends.cpu.schedule import CpuScheduleConfig
    from cutilereduce.experimental.ir import axis_index, where
    from cutilereduce.experimental.ir.passes import discover_indexed_gather

    spec = FoldSpec(
        {"matrix": TensorSpec(("l", "r"), "float32")},
        batch_axes=("l",),
        fold_axes=("r",),
    )

    @fold(spec=spec, algebra=Add(), read=lambda s: s.value)
    def op(inputs):
        return ScalarRecord(
            value=where(axis_index("r") == axis_index("l"), inputs["matrix"], 0.0)
        )

    program = op.lower(backward=False)
    assert any(
        discover_indexed_gather(program.map_fold, node.id) is not None
        for node in program.map_fold.nodes
    )
    compiled = compile_cpu(
        op,
        {"l": 29, "r": 29},
        backward=False,
        schedule=CpuScheduleConfig(chunk_sizes=(("r", 16),)),
    )
    torch.manual_seed(7)
    mat = torch.randn(29, 29)
    actual = compiled(mat)
    torch.testing.assert_close(actual, torch.diagonal(mat), rtol=1e-5, atol=1e-6)


def test_discover_tile_mask_rejects_partially_unmasked_product():
    from cutilereduce.experimental import (
        Add,
        FoldSpec,
        LogSumExp,
        Product,
        TensorSpec,
        fold,
    )
    from cutilereduce.experimental.algebra.add import ScalarRecord
    from cutilereduce.experimental.ir import axis_index, where
    from cutilereduce.experimental.ir.passes import discover_tile_mask

    spec = FoldSpec(
        {"matrix": TensorSpec(("l", "r"), "float32")},
        batch_axes=("l",),
        fold_axes=("r",),
    )
    alg = Product(normalizer=LogSumExp(), diag=Add())

    @fold(spec=spec, algebra=alg, read=lambda s: s["normalizer"].value - s["diag"].value)
    def op(inputs):
        return alg.value(
            normalizer=ScalarRecord(value=inputs["matrix"]),
            diag=ScalarRecord(
                value=where(axis_index("r") == axis_index("l"), inputs["matrix"], 0.0)
            ),
        )

    program = op.lower(backward=True)
    assert discover_tile_mask(program.map_fold) is None
    assert discover_tile_mask(program.map_fold_combine) is None
    assert discover_tile_mask(program.map_finalize_map_vjp) is None
