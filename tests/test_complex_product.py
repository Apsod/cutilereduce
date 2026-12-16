"""Tests for LogPolarComplexProduct with uint32 modular-angle execution carrier."""

from __future__ import annotations

import math

import pytest
import torch

from cutilereduce import (
    Add,
    CuTileBackend,
    CuTileTarget,
    FoldSpec,
    LogPolarComplexProduct,
    LogPolarValue,
    Product,
    StructuredValue,
    TensorSpec,
    compile,
    fold,
    tune,
    verify_algebra,
)
from cutilereduce.backends.cutile.analysis import cutile_analytical_target
from cutilereduce.backends.cutile.runtime import compile_cutile_candidate
from cutilereduce.backends.reference import execute_primitive_plan_with_backward
from cutilereduce.ir import atan2, cos, exp, log, sin
from cutilereduce.planning.analysis import PlanningProblem, ScheduleCandidate
from cutilereduce.planning.primitives import build_standard_primitive_plan
from cutilereduce.planning.scheduled import schedule_backward_program

HAS_CUDA = torch.cuda.is_available()


def _angle_distance(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return ((a - b + math.pi) % (2.0 * math.pi) - math.pi).abs()


def _rtx_target() -> CuTileTarget:
    return CuTileTarget.detect(
        contraction_flops_per_second=3.6e14,
        scalar_ops_per_second=5.6e13,
        transcendental_ops_per_second=1.4e13,
        bytes_per_second=9.6e11,
    )


def _make_logpolar_operator(inner_axes: tuple[str, ...] = ()):
    spec = FoldSpec(
        inputs={
            "log_mag": TensorSpec(("b", "r", *inner_axes), "float32"),
            "angle": TensorSpec(("b", "r", *inner_axes), "float32"),
        },
        batch_axes=("b",),
        fold_axes=("r",),
        inner_axes=inner_axes,
    )
    algebra = (
        LogPolarComplexProduct(inner_axes) if inner_axes else LogPolarComplexProduct()
    )

    @fold(spec=spec, algebra=algebra)
    def op(inputs):
        return LogPolarValue(log_mag=inputs["log_mag"], angle=inputs["angle"])

    return op


def _make_cartesian_complex_operator(inner_axes: tuple[str, ...] = ()):
    spec = FoldSpec(
        inputs={
            "real": TensorSpec(("b", "r", *inner_axes), "float32"),
            "imag": TensorSpec(("b", "r", *inner_axes), "float32"),
        },
        batch_axes=("b",),
        fold_axes=("r",),
        inner_axes=inner_axes,
    )
    algebra = (
        LogPolarComplexProduct(inner_axes) if inner_axes else LogPolarComplexProduct()
    )

    @fold(
        spec=spec,
        algebra=algebra,
        read=lambda s: StructuredValue(
            {
                "real": exp(s.log_mag) * cos(s.angle),
                "imag": exp(s.log_mag) * sin(s.angle),
            }
        ),
    )
    def op(inputs):
        r, i = inputs["real"], inputs["imag"]
        return LogPolarValue(log_mag=0.5 * log(r * r + i * i), angle=atan2(i, r))

    return op


def test_logpolar_complex_product_laws_and_compositions():
    verify_algebra(LogPolarComplexProduct(), seed=7)
    verify_algebra(LogPolarComplexProduct(("d",)), seed=11)
    verify_algebra(LogPolarComplexProduct(dtype="float64"), seed=13, rtol=1e-6, atol=1e-6)
    verify_algebra(
        Product(sum_part=Add(("d",)), prod_part=LogPolarComplexProduct(("d",))),
        seed=17,
    )


@pytest.mark.parametrize("family", ["full", "online", "partial_fold"])
def test_reference_primitive_plan_cartesian_complex_product(family: str):
    op = _make_cartesian_complex_operator()
    program = op.lower(backward=True)
    sizes = {"b": 5, "r": 17}
    fwd_tiles = {"b": 5, "r": 17} if family == "full" else {"b": 4, "r": 8}
    bwd_program = schedule_backward_program(
        program, sizes, loop_axis="r", tiles={"b": 4, "r": 8}
    )
    plan = build_standard_primitive_plan(
        program,
        sizes,
        family=family,
        forward_tiles=fwd_tiles,
        partitions=2 if family == "partial_fold" else 1,
        backward=True,
        embed_tiles={"b": 4},
        backward_program=bwd_program,
    )

    g = torch.Generator().manual_seed(21)
    theta = torch.randn(5, 17, generator=g) * 2.0
    rad = torch.exp(torch.randn(5, 17, generator=g) * 0.1)
    xr = rad * torch.cos(theta)
    xi = rad * torch.sin(theta)
    gr = torch.randn(5, generator=g)
    gi = torch.randn(5, generator=g)

    outputs, grads = execute_primitive_plan_with_backward(
        program,
        plan,
        {"real": xr, "imag": xi},
        grad_output={"real": gr, "imag": gi},
    )
    assert grads is not None

    xr_ref = xr.double().requires_grad_(True)
    xi_ref = xi.double().requires_grad_(True)
    p_ref = torch.prod(torch.complex(xr_ref, xi_ref), dim=1)
    (p_ref.real * gr.double() + p_ref.imag * gi.double()).sum().backward()

    torch.testing.assert_close(outputs["real"], p_ref.real.float(), rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(outputs["imag"], p_ref.imag.float(), rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(grads["real"], xr_ref.grad.float(), rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(grads["imag"], xi_ref.grad.float(), rtol=1e-4, atol=1e-4)


@pytest.mark.skipif(not HAS_CUDA, reason="requires CUDA GPU")
def test_gpu_logpolar_huge_magnitude_and_modular_angle_precision():
    op = _make_logpolar_operator()
    sizes = {"b": 32, "r": 65536}
    compiled = compile(
        op, sizes, backend=CuTileBackend(), hardware=_rtx_target(), backward=True
    )

    g = torch.Generator(device="cuda").manual_seed(123)
    # Sum of log_mag ~ 327,680 (exp overflows even float64); sum of angles ~ 65,536 rad (~10,430 turns).
    lm = (5.0 + 0.1 * torch.randn(32, 65536, device="cuda", generator=g)).requires_grad_(
        True
    )
    ang = (1.0 + 0.01 * torch.randn(32, 65536, device="cuda", generator=g)).requires_grad_(
        True
    )

    out_lm, out_ang = compiled(lm, ang)

    ref_lm = lm.detach().double().sum(dim=1).float()
    ref_ang_raw = ang.detach().double().sum(dim=1)
    ref_ang = (
        ref_ang_raw - 2.0 * math.pi * torch.floor(ref_ang_raw / (2.0 * math.pi) + 0.5)
    ).float()

    # Naive float32 angle sum loses precision from large exponent; uint32 carrier stays accurate.
    f32_raw = ang.detach().sum(dim=1)
    f32_ang = f32_raw - 2.0 * math.pi * torch.floor(f32_raw / (2.0 * math.pi) + 0.5)

    u32_err = _angle_distance(out_ang, ref_ang).max().item()
    f32_err = _angle_distance(f32_ang, ref_ang).max().item()

    torch.testing.assert_close(out_lm, ref_lm, rtol=1e-5, atol=1e-2)
    assert out_lm.abs().min().item() > 1e5
    assert u32_err < 1e-4
    assert u32_err * 50.0 < f32_err

    c_lm = torch.randn_like(out_lm)
    c_ang = torch.randn_like(out_ang)
    (out_lm * c_lm + out_ang * c_ang).sum().backward()
    torch.testing.assert_close(lm.grad, c_lm.unsqueeze(1).expand_as(lm), rtol=0, atol=0)
    torch.testing.assert_close(
        ang.grad, c_ang.unsqueeze(1).expand_as(ang), rtol=0, atol=0
    )


@pytest.mark.skipif(not HAS_CUDA, reason="requires CUDA GPU")
def test_gpu_cartesian_complex_product_forward_backward_and_partial_fold():
    op = _make_cartesian_complex_operator()
    program = op.lower(backward=True)
    sizes = {"b": 45, "r": 260}
    target = cutile_analytical_target(
        workers=84,
        contraction_flops_per_second=3.6e14,
        scalar_ops_per_second=5.6e13,
        transcendental_ops_per_second=1.4e13,
        bytes_per_second=9.6e11,
    )
    problem = PlanningProblem(program, target, sizes)
    # Explicitly test partial_fold so uint32 partial carriers are materialized and combined across kernels.
    candidate = ScheduleCandidate(
        family="partial_fold",
        parameters=(
            ("backward_tile.b", 16),
            ("backward_tile.r", 64),
            ("embed_tile.b", 16),
            ("loop_programs", 1),
            ("partition_count", 4),
            ("tile.b", 16),
            ("tile.r", 64),
        ),
        backward=True,
        loop_axis="r",
    )
    compiled = compile_cutile_candidate(op, problem, candidate)

    g = torch.Generator(device="cuda").manual_seed(77)
    theta = torch.randn(45, 260, device="cuda", generator=g) * 2.0
    rad = torch.exp(torch.randn(45, 260, device="cuda", generator=g) * 0.05)
    xr = (rad * torch.cos(theta)).detach().requires_grad_(True)
    xi = (rad * torch.sin(theta)).detach().requires_grad_(True)

    yr, yi = compiled(xr, xi)

    xr_ref = xr.detach().double().requires_grad_(True)
    xi_ref = xi.detach().double().requires_grad_(True)
    p_ref = torch.prod(torch.complex(xr_ref, xi_ref), dim=1)

    torch.testing.assert_close(yr, p_ref.real.float(), rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(yi, p_ref.imag.float(), rtol=1e-4, atol=1e-4)

    gr = torch.randn_like(yr)
    gi = torch.randn_like(yi)
    (yr * gr + yi * gi).sum().backward()
    (p_ref.real * gr.double() + p_ref.imag * gi.double()).sum().backward()

    torch.testing.assert_close(xr.grad, xr_ref.grad.float(), rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(xi.grad, xi_ref.grad.float(), rtol=1e-4, atol=1e-4)


@pytest.mark.skipif(not HAS_CUDA, reason="requires CUDA GPU")
def test_gpu_stagewise_tune_cartesian_complex_product_with_inner_axis():
    op = _make_cartesian_complex_operator(("d",))
    sizes = {"b": 37, "r": 150, "d": 16}

    g = torch.Generator(device="cuda").manual_seed(99)
    theta = torch.randn(37, 150, 16, device="cuda", generator=g) * 1.5
    rad = torch.exp(torch.randn(37, 150, 16, device="cuda", generator=g) * 0.04)
    xr = (rad * torch.cos(theta)).detach().requires_grad_(True)
    xi = (rad * torch.sin(theta)).detach().requires_grad_(True)

    def ref_complex(r: torch.Tensor, i: torch.Tensor):
        p = torch.prod(torch.complex(r.double(), i.double()), dim=1)
        return p.real.float(), p.imag.float()

    result = tune(
        op,
        sizes,
        (xr, xi),
        backend=CuTileBackend(),
        hardware=_rtx_target(),
        reference=ref_complex,
        backward=True,
        candidate_count=6,
        rtol=1e-3,
        atol=1e-3,
    )
    assert result.selected is not None
    assert any(m.seconds is not None and m.seconds > 0.0 for m in result.measurements)
    assert result.executable is not None
