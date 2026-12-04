"""Tests for scoped IR tracing, symbolic comparisons (1B), and ops_api."""

import pytest
import torch

from cutilereduce.experimental.backends.reference import _execute_region
from cutilereduce.experimental.ir import (
    TensorBuilder,
    TensorRegionBuilder,
    TensorSignature,
    axis_index,
    constant,
    contract,
    current_builder,
    equal,
    exp,
    exp2,
    full,
    log,
    log2,
    maximum,
    minimum,
    not_equal,
    reduce_max,
    reduce_sum,
    scan_sum,
    trace_scope,
    where,
    zeros,
)


def test_trace_scope_reentrant_nesting_and_outer_capture_protection():
    with pytest.raises(RuntimeError, match="no active trace_scope"):
        current_builder()

    outer = TensorBuilder(("b", "r"))
    with trace_scope(outer) as active_outer:
        assert active_outer is outer
        assert current_builder() is outer
        outer_x = outer.input("x", ("b", "r"), "float32")
        c_outer = constant(2.0)

        inner = TensorBuilder(("b",))
        with trace_scope(inner) as active_inner:
            assert active_inner is inner
            assert current_builder() is inner
            inner_y = inner.input("y", ("b",), "float32")
            c_inner = constant(3.0)
            inner.materialize("out", inner_y + c_inner)

            # Capturing an outer TensorValue inside a nested trace_scope is rejected.
            with pytest.raises(ValueError, match="outer trace_scope"):
                _ = outer_x + 1.0
            with pytest.raises(ValueError, match="outer trace_scope"):
                _ = exp(outer_x)

        assert current_builder() is outer
        outer.materialize("out", outer_x * c_outer)

    with pytest.raises(RuntimeError, match="no active trace_scope"):
        current_builder()

    assert len(inner.finish().nodes) == 4
    assert len(outer.finish().nodes) == 4


def test_symbolic_comparisons_and_python_truthiness_guard():
    ctx = TensorRegionBuilder(("b", "r"))
    with trace_scope(ctx):
        x = ctx.expect("x", TensorSignature(("b", "r"), "float32"))
        target = ctx.expect("target", TensorSignature(("b",), "int64"))
        idx = axis_index("r")

        # Symbolic == and != work for TensorValues and numeric literals (including reflected).
        is_target = idx == target
        is_zero = 0 == idx
        non_neg = 0 <= x
        bounded = (x > -1.0) & (x < 1.0) & (x != float("-inf")) & (x >= -0.5)
        ctx.yield_value("masked", where(is_target & ~is_zero & non_neg & bounded, x, 0.0))

        # Python branching on `x == 0` hits TensorValue.__bool__ instead of silently taking else!
        with pytest.raises(TypeError, match="no Python truth value"):
            if x == 0.0:
                pass

        # Comparing against None falls back to Python object non-equality cleanly.
        assert (x == None) is False  # noqa: E711
        assert (x != None) is True  # noqa: E711

        # Explicit SSA node identity check.
        assert x.same_node(x)
        assert not x.same_node(target)
        assert equal(idx, target).dtype == "bool"
        assert not_equal(idx, target).dtype == "bool"

        # Bool literals are rejected on float/int comparisons instead of coercing True -> 1.0.
        with pytest.raises(TypeError, match="numeric literal"):
            _ = x == True  # noqa: E712
        with pytest.raises(TypeError, match="int literal"):
            _ = idx == False  # noqa: E712

    region = ctx.finish_region()
    tx = torch.tensor([[-0.2, 0.3, 0.8], [0.1, -0.9, 0.4]], dtype=torch.float32)
    ttarget = torch.tensor([1, 2], dtype=torch.int64)
    actual = _execute_region(region, {"x": tx, "target": ttarget})["masked"]
    expected = torch.tensor([[0.0, 0.3, 0.0], [0.0, 0.0, 0.4]], dtype=torch.float32)
    torch.testing.assert_close(actual, expected)


def test_where_scalar_coercion_and_validation():
    ctx = TensorRegionBuilder(("d",))
    with trace_scope(ctx):
        cond = ctx.expect("cond", TensorSignature(("d",), "bool"))
        x = ctx.expect("x", TensorSignature(("d",), "float64"))

        # Single-branch scalar coercion infers x.dtype ("float64").
        a = where(cond, x, 0.0)
        b = where(cond, 1.0, x)
        c = where(cond, 1.0, 0.0, dtype="float64")
        assert a.dtype == b.dtype == c.dtype == "float64"

        with pytest.raises(ValueError, match="explicit dtype"):
            where(cond, 1.0, 0.0)
        with pytest.raises(ValueError, match="conflicts"):
            where(cond, x, 0.0, dtype="float32")

        ctx.yield_value("out", a + b + c)

    region = ctx.finish_region()
    out = _execute_region(
        region,
        {
            "cond": torch.tensor([True, False], dtype=torch.bool),
            "x": torch.tensor([2.5, 3.5], dtype=torch.float64),
        },
    )["out"]
    torch.testing.assert_close(
        out, torch.tensor([4.5, 3.5], dtype=torch.float64)
    )


def test_methods_and_ops_api_produce_identical_ssa():
    b1 = TensorBuilder(("b", "r", "d"))
    q1 = b1.input("q", ("b", "d"), "float32")
    k1 = b1.input("k", ("b", "r", "d"), "float32")
    s1 = b1.contract(q1, k1, over=("d",))
    m1 = b1.reduce("max", s1, ("r",))
    w1 = b1.exp2(s1 - m1)
    z1 = b1.reduce("sum", w1, ("r",))
    b1.materialize("out", b1.log2(z1) + b1.stop_gradient(m1))

    b2 = TensorBuilder(("b", "r", "d"))
    with trace_scope(b2):
        q2 = b2.input("q", ("b", "d"), "float32")
        k2 = b2.input("k", ("b", "r", "d"), "float32")
        s2 = q2.contract(k2, over="d")
        m2 = s2.max("r")
        w2 = (s2 - m2).exp2()
        z2 = w2.sum("r")
        b2.materialize("out", z2.log2() + m2.detach())

    b3 = TensorBuilder(("b", "r", "d"))
    with trace_scope(b3):
        q3 = b3.input("q", ("b", "d"), "float32")
        k3 = b3.input("k", ("b", "r", "d"), "float32")
        s3 = contract(q3, k3, over="d")
        m3 = reduce_max(s3, "r")
        w3 = exp2(s3 - m3)
        z3 = reduce_sum(w3, "r")
        b3.materialize("out", log2(z3) + m3.detach())
        # Smoke check remaining ops_api helpers
        _ = minimum( maximum(log(exp(z3)), 0.0), 10.0)
        _ = scan_sum(s3, over="r", exclusive=True)
        _ = full(("b",), 1.0) + zeros("b")

    assert b1.finish().format() == b2.finish().format()
    # First 7 nodes + output of b3 match b1
    assert b3.finish().output_node("out").axes == ("b",)
