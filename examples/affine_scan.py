"""Differentiable Affine (SSM) and AffineLWS scans on CuTile GPU via LGP suffix scan."""

from __future__ import annotations

import torch

from cutilereduce import (
    Affine,
    AffineLWS,
    CuTileBackend,
    CuTileTarget,
    ScanSpec,
    StructuredValue,
    TensorSpec,
    compile,
    scan,
    tune,
    verify_algebra,
)
from cutilereduce.algebra.lws import LWSFactor


def make_affine_scan():
    spec = ScanSpec(
        inputs={
            "log_scale": TensorSpec(("b", "r"), "float32"),
            "payload": TensorSpec(("b", "r", "d"), "float32"),
        },
        batch_axes=("b",),
        scan_axis="r",
        inner_axes=("d",),
    )
    alg = Affine(("d",))

    @scan(spec=spec, algebra=alg, read=lambda x: StructuredValue({"out": x.payload.value}))
    def op(inputs):
        return alg.value(
            acting=StructuredValue({"value": inputs["log_scale"]}),
            payload=StructuredValue({"value": inputs["payload"]}),
        )

    return op


def make_affine_lws_scan():
    spec = ScanSpec(
        inputs={
            "log_scale": TensorSpec(("b", "r"), "float32"),
            "log_weight": TensorSpec(("b", "r"), "float32"),
            "value": TensorSpec(("b", "r", "d"), "float32"),
        },
        batch_axes=("b",),
        scan_axis="r",
        inner_axes=("d",),
    )
    alg = AffineLWS(("d",))

    @scan(spec=spec, algebra=alg, read=lambda x: StructuredValue({"out": x.payload.value}))
    def op(inputs):
        return alg.value(
            acting=StructuredValue({"value": inputs["log_scale"]}),
            payload=LWSFactor(log_weight=inputs["log_weight"], value=inputs["value"]),
        )

    return op


def ref_affine_scan(s: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    sr, vr = s.double(), v.double()
    h = torch.zeros(sr.shape[0], vr.shape[2], dtype=torch.float64, device=s.device)
    outs = []
    for t in range(sr.shape[1]):
        h = torch.exp(sr[:, t : t + 1]) * h + vr[:, t, :]
        outs.append(h)
    return torch.stack(outs, dim=1).float()


def ref_affine_lws_scan(s: torch.Tensor, w: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    sr, wr, vr = s.double(), w.double(), v.double()
    outs = []
    for t in range(sr.shape[1]):
        s_sub = sr[:, : t + 1]
        suf = torch.cumsum(s_sub.flip(1), dim=1).flip(1) - s_sub
        probs = torch.softmax(wr[:, : t + 1] + suf, dim=1)
        outs.append((probs.unsqueeze(-1) * vr[:, : t + 1, :]).sum(dim=1))
    return torch.stack(outs, dim=1).float()


def main() -> None:
    verify_algebra(Affine(("d",)), seed=7)
    verify_algebra(AffineLWS(("d",)), seed=7)
    print("Affine and AffineLWS fold + scan LGP laws verified.")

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

    # 1. Affine SSM scan (B=32, R=512, D=32) with chunk-checkpointed backward
    sizes = {"b": 32, "r": 512, "d": 32}
    s = (-0.05 + 0.02 * torch.randn(32, 512, device="cuda", generator=g)).detach().requires_grad_(True)
    v = torch.randn(32, 512, 32, device="cuda", generator=g).detach().requires_grad_(True)
    res = tune(
        make_affine_scan(),
        sizes,
        (s, v),
        backend=backend,
        hardware=hw,
        reference=ref_affine_scan,
        backward=True,
        candidate_count=4,
        rtol=1e-3,
        atol=1e-3,
    )
    assert res.selected is not None and res.compiled is not None
    tile_r = res.selected.tile_map()["r"]
    ckpt_ratio = sizes["r"] / res.compiled.chunk_count
    print(
        f"Affine scan (B=32, R=512, D=32) tuned fwd+bwd: {res.measurements[0].seconds * 1e3:.3f} ms"
    )
    print(
        f"  selected: {res.selected} (chunks={res.compiled.chunk_count}, "
        f"{ckpt_ratio:.0f}x smaller saved state than full E[B, R, D], tile_r={tile_r})"
    )

    # 2. AffineLWS causal scan under extreme decay (-2.0 * 1024 = -2048)
    sizes_lws = {"b": 16, "r": 1024, "d": 32}
    s2 = (-2.0 + 0.1 * torch.randn(16, 1024, device="cuda", generator=g)).detach().requires_grad_(True)
    w2 = torch.randn(16, 1024, device="cuda", generator=g).detach().requires_grad_(True)
    v2 = torch.randn(16, 1024, 32, device="cuda", generator=g).detach().requires_grad_(True)
    f_lws = compile(
        make_affine_lws_scan(), sizes_lws, backend=backend, hardware=hw, backward=True
    )
    out = f_lws(s2, w2, v2)
    cot = torch.randn_like(out)
    (out * cot).sum().backward()
    ref = ref_affine_lws_scan(s2.detach(), w2.detach(), v2.detach())
    print(
        f"AffineLWS scan (B=16, R=1024, D=32, total decay ~ -2048): "
        f"finite={torch.isfinite(out).all().item() and torch.isfinite(s2.grad).all().item()}, "
        f"fwd max err={(out - ref).abs().max().item():.2e}"
    )


if __name__ == "__main__":
    main()
