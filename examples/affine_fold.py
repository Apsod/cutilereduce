"""Non-commutative Affine and AffineLWS folds on CuTile GPU with prefix-dependent backward."""

from __future__ import annotations

import torch

from cutilereduce import (
    Affine,
    AffineLWS,
    CuTileBackend,
    CuTileTarget,
    FoldSpec,
    StructuredValue,
    TensorSpec,
    compile,
    fold,
    tune,
    verify_algebra,
)
from cutilereduce.algebra.lws import LWSFactor


def make_affine_operator():
    spec = FoldSpec(
        inputs={
            "log_scale": TensorSpec(("b", "r"), "float32"),
            "payload": TensorSpec(("b", "r", "d"), "float32"),
        },
        batch_axes=("b",),
        fold_axes=("r",),
        inner_axes=("d",),
    )
    alg = Affine(("d",))

    @fold(
        spec=spec,
        algebra=alg,
        read=lambda x: StructuredValue({"out": x.payload.value}),
    )
    def op(inputs):
        return alg.value(
            acting=StructuredValue({"value": inputs["log_scale"]}),
            payload=StructuredValue({"value": inputs["payload"]}),
        )

    return op


def make_affine_lws_operator():
    spec = FoldSpec(
        inputs={
            "log_scale": TensorSpec(("b", "r"), "float32"),
            "log_weight": TensorSpec(("b", "r"), "float32"),
            "value": TensorSpec(("b", "r", "d"), "float32"),
        },
        batch_axes=("b",),
        fold_axes=("r",),
        inner_axes=("d",),
    )
    alg = AffineLWS(("d",))

    @fold(
        spec=spec,
        algebra=alg,
        read=lambda x: StructuredValue({"out": x.payload.value}),
    )
    def op(inputs):
        return alg.value(
            acting=StructuredValue({"value": inputs["log_scale"]}),
            payload=LWSFactor(
                log_weight=inputs["log_weight"], value=inputs["value"]
            ),
        )

    return op


def ref_affine(s: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    sr, vr = s.double(), v.double()
    suf = torch.cumsum(sr.flip(1), dim=1).flip(1) - sr
    return (torch.exp(suf).unsqueeze(-1) * vr).sum(dim=1).float()


def ref_affine_lws(s: torch.Tensor, w: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    sr, wr, vr = s.double(), w.double(), v.double()
    suf = torch.cumsum(sr.flip(1), dim=1).flip(1) - sr
    probs = torch.softmax(wr + suf, dim=1)
    return (probs.unsqueeze(-1) * vr).sum(dim=1).float()


def main() -> None:
    verify_algebra(Affine(("d",)), seed=7)
    verify_algebra(AffineLWS(("d",)), seed=7)
    print("Affine and AffineLWS algebra laws & VJP checks passed.")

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

    # 1. Affine fold + prefix-dependent backward + stagewise GPU tuning
    sizes = {"b": 32, "r": 512, "d": 32}
    s = (-0.05 + 0.02 * torch.randn(32, 512, device="cuda", generator=g)).detach().requires_grad_(True)
    v = torch.randn(32, 512, 32, device="cuda", generator=g).detach().requires_grad_(True)
    res_aff = tune(
        make_affine_operator(),
        sizes,
        (s, v),
        backend=backend,
        hardware=hw,
        reference=ref_affine,
        backward=True,
        candidate_count=4,
        parameter_domains={"partition_count": (1, 2, 4, 8)},
        rtol=1e-3,
        atol=1e-3,
    )
    print(f"Affine (B=32, R=512, D=32) tuned: {res_aff.measurements[0].seconds * 1e3:.3f} ms")
    print(f"  selected: {res_aff.selected}")

    # 2. AffineLWS fold under extreme decay (-2.0/step * 1024 = -2048 total decay)
    sizes_lws = {"b": 16, "r": 1024, "d": 32}
    s2 = (-2.0 + 0.1 * torch.randn(16, 1024, device="cuda", generator=g)).detach().requires_grad_(True)
    w2 = torch.randn(16, 1024, device="cuda", generator=g).detach().requires_grad_(True)
    v2 = torch.randn(16, 1024, 32, device="cuda", generator=g).detach().requires_grad_(True)
    f_lws = compile(
        make_affine_lws_operator(),
        sizes_lws,
        backend=backend,
        hardware=hw,
        backward=True,
    )
    out = f_lws(s2, w2, v2)
    cot = torch.randn_like(out)
    (out * cot).sum().backward()
    ref = ref_affine_lws(s2.detach(), w2.detach(), v2.detach())
    print(
        f"AffineLWS (B=16, R=1024, D=32, total decay ~ -2048): "
        f"finite={torch.isfinite(out).all().item()}, fwd max err={(out - ref).abs().max().item():.2e}"
    )


if __name__ == "__main__":
    main()
