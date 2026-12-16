"""Log-polar complex product with a uint32 modular-angle execution carrier."""

from __future__ import annotations

import math

import torch

from cutilereduce import (
    CuTileBackend,
    CuTileTarget,
    FoldSpec,
    LogPolarComplexProduct,
    LogPolarValue,
    StructuredValue,
    TensorSpec,
    compile,
    fold,
    verify_algebra,
)
from cutilereduce.ir import atan2, cos, exp, log, sin


def make_logpolar_operator():
    """Direct log-polar product (avoids exp overflow on huge/tiny final magnitudes)."""
    spec = FoldSpec(
        inputs={
            "log_mag": TensorSpec(("b", "r"), "float32"),
            "angle": TensorSpec(("b", "r"), "float32"),
        },
        batch_axes=("b",),
        fold_axes=("r",),
    )

    @fold(spec=spec, algebra=LogPolarComplexProduct())
    def op(inputs):
        return LogPolarValue(log_mag=inputs["log_mag"], angle=inputs["angle"])

    return op


def make_cartesian_operator():
    """Cartesian complex product lowered through the log-polar uint32 carrier."""
    spec = FoldSpec(
        inputs={
            "real": TensorSpec(("b", "r"), "float32"),
            "imag": TensorSpec(("b", "r"), "float32"),
        },
        batch_axes=("b",),
        fold_axes=("r",),
    )

    @fold(
        spec=spec,
        algebra=LogPolarComplexProduct(),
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


def main() -> None:
    verify_algebra(LogPolarComplexProduct(), seed=7)
    print("Algebra laws & VJP verification passed.")

    if not torch.cuda.is_available():
        print("CUDA not available; skipping GPU demo.")
        return

    hardware = CuTileTarget.detect(
        contraction_flops_per_second=3.6e14,
        scalar_ops_per_second=5.6e13,
        transcendental_ops_per_second=1.4e13,
        bytes_per_second=9.6e11,
    )
    backend = CuTileBackend()
    g = torch.Generator(device="cuda").manual_seed(0)

    # 1. Long log-polar fold: huge magnitude + ~10,430 angle revolutions.
    b, r = 64, 65536
    lp_fn = compile(
        make_logpolar_operator(),
        {"b": b, "r": r},
        backend=backend,
        hardware=hardware,
        backward=False,
    )
    lm = 5.0 + 0.1 * torch.randn(b, r, device="cuda", generator=g)
    ang = 1.0 + 0.01 * torch.randn(b, r, device="cuda", generator=g)
    out_lm, out_ang = lp_fn(lm, ang)

    ref_ang_raw = ang.double().sum(dim=1)
    ref_ang = (
        ref_ang_raw - 2.0 * math.pi * torch.floor(ref_ang_raw / (2.0 * math.pi) + 0.5)
    ).float()
    f32_raw = ang.sum(dim=1)
    f32_ang = f32_raw - 2.0 * math.pi * torch.floor(f32_raw / (2.0 * math.pi) + 0.5)

    def max_ang_err(a: torch.Tensor, b_t: torch.Tensor) -> float:
        return ((a - b_t + math.pi) % (2.0 * math.pi) - math.pi).abs().max().item()

    print(
        f"Log-polar fold (B={b}, R={r}): max |log_mag|={out_lm.abs().max().item():.1f}"
    )
    print(f"  naive float32 angle max error:  {max_ang_err(f32_ang, ref_ang):.3e} rad")
    print(f"  uint32 modular angle max error: {max_ang_err(out_ang, ref_ang):.3e} rad")

    # 2. Cartesian complex product forward + backward against torch.complex128.
    bc, rc = 64, 256
    cart_fn = compile(
        make_cartesian_operator(),
        {"b": bc, "r": rc},
        backend=backend,
        hardware=hardware,
        backward=True,
    )
    theta = torch.randn(bc, rc, device="cuda", generator=g) * 2.0
    rad = torch.exp(torch.randn(bc, rc, device="cuda", generator=g) * 0.05)
    xr = (rad * torch.cos(theta)).detach().requires_grad_(True)
    xi = (rad * torch.sin(theta)).detach().requires_grad_(True)

    yr, yi = cart_fn(xr, xi)
    xr_ref = xr.detach().double().requires_grad_(True)
    xi_ref = xi.detach().double().requires_grad_(True)
    p_ref = torch.prod(torch.complex(xr_ref, xi_ref), dim=1)

    gr = torch.randn_like(yr)
    gi = torch.randn_like(yi)
    (yr * gr + yi * gi).sum().backward()
    (p_ref.real * gr.double() + p_ref.imag * gi.double()).sum().backward()

    print(f"Cartesian complex product (B={bc}, R={rc}):")
    print(f"  fwd max err real: {(yr - p_ref.real.float()).abs().max().item():.3e}")
    print(f"  fwd max err imag: {(yi - p_ref.imag.float()).abs().max().item():.3e}")
    print(f"  bwd max err real: {(xr.grad - xr_ref.grad.float()).abs().max().item():.3e}")
    print(f"  bwd max err imag: {(xi.grad - xi_ref.grad.float()).abs().max().item():.3e}")


if __name__ == "__main__":
    main()
