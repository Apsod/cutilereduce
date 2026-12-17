"""Fused Scan-Fold on CuTile GPU: Mamba-style SSM (Affine x Add) & Nonlinear (AffineLWS x LWS).

Demonstrates Section 6.3 of theory.tex: scanning over ordered time axis ``r`` while
folding over wide state axis ``n`` strictly inside SRAM so the wide state
``(b, n, r, d)`` is never materialized in HBM during forward or backward.
"""

from __future__ import annotations

import torch

from cutilereduce import (
    Add,
    Affine,
    AffineLWS,
    CuTileBackend,
    CuTileTarget,
    LogWeightedSum,
    ScanFoldSpec,
    StructuredValue,
    TensorSpec,
    compile,
    scan_fold,
    tune,
)
from cutilereduce.algebra.lws import LWSFactor


def make_mamba_ssm():
    spec = ScanFoldSpec(
        inputs={
            "log_a": TensorSpec(("b", "n", "r"), "float32"),
            "b_in": TensorSpec(("b", "n", "r"), "float32"),
            "x": TensorSpec(("b", "r", "d"), "float32"),
            "c_in": TensorSpec(("b", "n", "r"), "float32"),
        },
        batch_axes=("b",),
        fold_axis="n",
        scan_axis="r",
        inner_axes=("d",),
    )
    alg_s = Affine(("d",))
    alg_f = Add(("d",))

    @scan_fold(
        spec=spec,
        scan_algebra=alg_s,
        fold_algebra=alg_f,
        fold_map=lambda inp, h: inp["c_in"] * h.payload.value,
        read=lambda y: StructuredValue({"out": y.value}),
    )
    def op(inp):
        return alg_s.value(
            acting=StructuredValue({"value": inp["log_a"]}),
            payload=StructuredValue({"value": inp["b_in"] * inp["x"]}),
        )

    return op


def make_nonlinear_ssm():
    spec = ScanFoldSpec(
        inputs={
            "log_a": TensorSpec(("b", "n", "r"), "float32"),
            "w_scan": TensorSpec(("b", "n", "r"), "float32"),
            "b_in": TensorSpec(("b", "n", "r"), "float32"),
            "x": TensorSpec(("b", "r", "d"), "float32"),
            "gate": TensorSpec(("b", "n", "r"), "float32"),
        },
        batch_axes=("b",),
        fold_axis="n",
        scan_axis="r",
        inner_axes=("d",),
    )
    alg_s = AffineLWS(("d",))
    alg_f = LogWeightedSum(("d",))

    @scan_fold(
        spec=spec,
        scan_algebra=alg_s,
        fold_algebra=alg_f,
        fold_map=lambda inp, h: LWSFactor(log_weight=inp["gate"], value=h.payload.value),
        read=lambda y: StructuredValue({"out": y.value}),
    )
    def op(inp):
        return alg_s.value(
            acting=StructuredValue({"value": inp["log_a"]}),
            payload=LWSFactor(log_weight=inp["w_scan"], value=inp["b_in"] * inp["x"]),
        )

    return op


def ref_mamba(
    log_a: torch.Tensor, b_in: torch.Tensor, x: torch.Tensor, c_in: torch.Tensor
) -> torch.Tensor:
    lar, bir, xr, cir = log_a.double(), b_in.double(), x.double(), c_in.double()
    B, N, R = bir.shape
    D = xr.shape[2]
    h = torch.zeros(B, N, D, dtype=torch.float64, device=x.device)
    hs = []
    for t in range(R):
        h = torch.exp(lar[:, :, t : t + 1]) * h + bir[:, :, t : t + 1] * xr[:, t : t + 1, :]
        hs.append(h)
    return (cir.unsqueeze(-1) * torch.stack(hs, dim=2)).sum(dim=1).float()


def ref_nonlinear(
    log_a: torch.Tensor,
    w_scan: torch.Tensor,
    b_in: torch.Tensor,
    x: torch.Tensor,
    gate: torch.Tensor,
) -> torch.Tensor:
    lar, wsr, bir, xr, gr = (
        log_a.double(),
        w_scan.double(),
        b_in.double(),
        x.double(),
        gate.double(),
    )
    v_full = bir.unsqueeze(-1) * xr.unsqueeze(1)
    hs = []
    for t in range(bir.shape[2]):
        s_sub = lar[:, :, : t + 1]
        suf = torch.cumsum(s_sub.flip(2), dim=2).flip(2) - s_sub
        p_s = torch.softmax(wsr[:, :, : t + 1] + suf, dim=2)
        hs.append((p_s.unsqueeze(-1) * v_full[:, :, : t + 1, :]).sum(dim=2))
    h_all = torch.stack(hs, dim=2)
    return (torch.softmax(gr, dim=1).unsqueeze(-1) * h_all).sum(dim=1).float()


def main() -> None:
    if not torch.cuda.is_available():
        print("CUDA not available; skipping GPU demo.")
        return

    hw = CuTileTarget.detect(
        contraction_flops_per_second=225e12,
        scalar_ops_per_second=56e12,
        transcendental_ops_per_second=7e12,
        bytes_per_second=960e9,
    )
    backend = CuTileBackend()
    g = torch.Generator(device="cuda").manual_seed(0)

    # 1. Mamba-style Affine x Add Scan-Fold (B=8, N=128, R=512, D=16)
    sizes = {"b": 8, "n": 128, "r": 512, "d": 16}
    la = (-0.05 + 0.02 * torch.randn(8, 128, 512, device="cuda", generator=g)).detach().requires_grad_(True)
    bi = torch.randn(8, 128, 512, device="cuda", generator=g).detach().requires_grad_(True)
    x = torch.randn(8, 512, 16, device="cuda", generator=g).detach().requires_grad_(True)
    ci = torch.randn(8, 128, 512, device="cuda", generator=g).detach().requires_grad_(True)

    res = tune(
        make_mamba_ssm(),
        sizes,
        (la, bi, x, ci),
        backend=backend,
        hardware=hw,
        reference=ref_mamba,
        backward=True,
        candidate_count=3,
        rtol=2e-3,
        atol=2e-3,
    )
    assert res.selected is not None and res.compiled is not None
    wide_mb = (8 * 128 * 512 * 16 * 4) / (1024 * 1024)
    saved_mb = res.compiled.saved_checkpoint_bytes / (1024 * 1024)
    print(
        f"Mamba Scan-Fold (B=8, N=128, R=512, D=16) tuned fwd+bwd: "
        f"{res.measurements[0].seconds * 1e3:.3f} ms"
    )
    print(
        f"  selected: {res.selected} (C_N={res.compiled.fold_chunks}, C_R={res.compiled.scan_chunks})"
    )
    print(
        f"  saved HBM state: {saved_mb:.2f} MB vs {wide_mb:.2f} MB materialized wide state "
        f"({wide_mb / saved_mb:.1f}x reduction)"
    )

    # 2. Nonlinear AffineLWS x LogWeightedSum Scan-Fold (B=4, N=64, R=256, D=16)
    sizes2 = {"b": 4, "n": 64, "r": 256, "d": 16}
    la2 = (-0.5 + 0.1 * torch.randn(4, 64, 256, device="cuda", generator=g)).detach().requires_grad_(True)
    ws2 = torch.randn(4, 64, 256, device="cuda", generator=g).detach().requires_grad_(True)
    bi2 = torch.randn(4, 64, 256, device="cuda", generator=g).detach().requires_grad_(True)
    x2 = torch.randn(4, 256, 16, device="cuda", generator=g).detach().requires_grad_(True)
    gt2 = torch.randn(4, 64, 256, device="cuda", generator=g).detach().requires_grad_(True)
    c_nl = compile(make_nonlinear_ssm(), sizes2, backend=backend, hardware=hw, backward=True)
    out2 = c_nl(la2, ws2, bi2, x2, gt2)
    cot2 = torch.randn_like(out2)
    (out2 * cot2).sum().backward()
    ref2 = ref_nonlinear(la2.detach(), ws2.detach(), bi2.detach(), x2.detach(), gt2.detach())
    wide2_mb = (4 * 64 * 256 * 16 * 4) / (1024 * 1024)
    saved2_mb = c_nl.saved_checkpoint_bytes / (1024 * 1024)
    print(
        f"Nonlinear Scan-Fold AffineLWS x LWS (B=4, N=64, R=256, D=16): "
        f"finite={torch.isfinite(out2).all().item() and torch.isfinite(la2.grad).all().item()}, "
        f"fwd max err={(out2 - ref2).abs().max().item():.2e}, "
        f"saved={saved2_mb:.2f} MB vs {wide2_mb:.2f} MB ({wide2_mb / saved2_mb:.1f}x reduction)"
    )


if __name__ == "__main__":
    main()
