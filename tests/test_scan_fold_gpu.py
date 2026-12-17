"""End-to-end CPU reference and CuTile GPU tests for fused ScanFoldOperator (Milestone 3)."""

from __future__ import annotations

import pytest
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
    analyze,
    compile,
    scan_fold,
    tune,
)
from cutilereduce.algebra.lws import LWSFactor
from cutilereduce.backends.reference import execute_scan_fold_program
from cutilereduce.planning.scan_fold import ScanFoldCandidate

HAS_CUDA = torch.cuda.is_available()


def _rtx_target() -> CuTileTarget:
    return CuTileTarget.detect(
        contraction_flops_per_second=225e12,
        scalar_ops_per_second=56e12,
        transcendental_ops_per_second=7e12,
        bytes_per_second=960e9,
    )


def _make_mamba_op(*, with_skip: bool = False, shared_a: bool = False):
    inputs = {
        "log_a": TensorSpec(("b", "r") if shared_a else ("b", "n", "r"), "float32"),
        "b_in": TensorSpec(("b", "n", "r"), "float32"),
        "x": TensorSpec(("b", "r", "d"), "float32"),
        "c_in": TensorSpec(("b", "n", "r"), "float32"),
    }
    if with_skip:
        inputs["d_skip"] = TensorSpec(("b", "d"), "float32")
    spec = ScanFoldSpec(
        inputs=inputs,
        batch_axes=("b",),
        fold_axis="n",
        scan_axis="r",
        inner_axes=("d",),
    )
    alg_s = Affine(("d",))
    alg_f = Add(("d",))

    def fold_map(inp, h):
        term = inp["c_in"] * h.payload.value
        return term + inp["d_skip"] * inp["x"] if with_skip else term

    @scan_fold(
        spec=spec,
        scan_algebra=alg_s,
        fold_algebra=alg_f,
        fold_map=fold_map,
        read=lambda y: StructuredValue({"out": y.value}),
    )
    def op(inp):
        return alg_s.value(
            acting=StructuredValue({"value": inp["log_a"]}),
            payload=StructuredValue({"value": inp["b_in"] * inp["x"]}),
        )

    return op


def _ref_mamba(
    log_a: torch.Tensor,
    b_in: torch.Tensor,
    x: torch.Tensor,
    c_in: torch.Tensor,
    d_skip: torch.Tensor | None = None,
) -> torch.Tensor:
    lar, bir, xr, cir = log_a.double(), b_in.double(), x.double(), c_in.double()
    if lar.ndim == 2:
        lar = lar.unsqueeze(1).expand_as(bir)
    B, N, R = bir.shape
    D = xr.shape[2]
    h = torch.zeros(B, N, D, dtype=torch.float64, device=x.device)
    hs = []
    for t in range(R):
        h = torch.exp(lar[:, :, t : t + 1]) * h + bir[:, :, t : t + 1] * xr[:, t : t + 1, :]
        hs.append(h)
    h_all = torch.stack(hs, dim=2)
    y = cir.unsqueeze(-1) * h_all
    if d_skip is not None:
        y = y + d_skip.double().unsqueeze(1).unsqueeze(2) * xr.unsqueeze(1)
    return y.sum(dim=1).float()


def _make_affine_x_lws_op():
    spec = ScanFoldSpec(
        inputs={
            "log_a": TensorSpec(("b", "n", "r"), "float32"),
            "b_in": TensorSpec(("b", "n", "r"), "float32"),
            "x": TensorSpec(("b", "r", "d"), "float32"),
            "gate": TensorSpec(("b", "n", "r"), "float32"),
        },
        batch_axes=("b",),
        fold_axis="n",
        scan_axis="r",
        inner_axes=("d",),
    )
    alg_s = Affine(("d",))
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
            payload=StructuredValue({"value": inp["b_in"] * inp["x"]}),
        )

    return op


def _ref_affine_x_lws(
    log_a: torch.Tensor,
    b_in: torch.Tensor,
    x: torch.Tensor,
    gate: torch.Tensor,
) -> torch.Tensor:
    lar, bir, xr, gr = log_a.double(), b_in.double(), x.double(), gate.double()
    B, N, R = bir.shape
    D = xr.shape[2]
    h = torch.zeros(B, N, D, dtype=torch.float64, device=x.device)
    hs = []
    for t in range(R):
        h = torch.exp(lar[:, :, t : t + 1]) * h + bir[:, :, t : t + 1] * xr[:, t : t + 1, :]
        hs.append(h)
    h_all = torch.stack(hs, dim=2)
    probs = torch.softmax(gr, dim=1)
    return (probs.unsqueeze(-1) * h_all).sum(dim=1).float()


def _make_affine_lws_x_lws_op():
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


def _ref_affine_lws_x_lws(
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
    R = bir.shape[2]
    hs = []
    for t in range(R):
        s_sub = lar[:, :, : t + 1]
        suf = torch.cumsum(s_sub.flip(2), dim=2).flip(2) - s_sub
        p_s = torch.softmax(wsr[:, :, : t + 1] + suf, dim=2)
        hs.append((p_s.unsqueeze(-1) * v_full[:, :, : t + 1, :]).sum(dim=2))
    h_all = torch.stack(hs, dim=2)
    p_f = torch.softmax(gr, dim=1)
    return (p_f.unsqueeze(-1) * h_all).sum(dim=1).float()


def test_reference_scan_fold_all_chunking_corners_cpu():
    """Verify CPU Scan-Fold across all 4 (C_N, C_R) chunking corners on ragged shapes."""
    sizes = {"b": 3, "n": 11, "r": 13, "d": 4}
    g = torch.Generator().manual_seed(19)

    op1 = _make_mamba_op(with_skip=True)
    prog1 = op1.lower(backward=True)
    la = (-0.1 + 0.05 * torch.randn(3, 11, 13, generator=g)).requires_grad_(True)
    bi = torch.randn(3, 11, 13, generator=g).requires_grad_(True)
    x = torch.randn(3, 13, 4, generator=g).requires_grad_(True)
    ci = torch.randn(3, 11, 13, generator=g).requires_grad_(True)
    ds = torch.randn(3, 4, generator=g).requires_grad_(True)
    cot = torch.randn(3, 13, 4, generator=g)

    y_ref = _ref_mamba(la, bi, x, ci, ds)
    (y_ref * cot).sum().backward()
    in_det = {
        "log_a": la.detach(),
        "b_in": bi.detach(),
        "x": x.detach(),
        "c_in": ci.detach(),
        "d_skip": ds.detach(),
    }
    for fn, fr in [(None, None), (4, None), (None, 4), (4, 4)]:
        out, grads = execute_scan_fold_program(
            prog1, sizes, in_det, {"out": cot}, fold_chunk_size=fn, scan_chunk_size=fr
        )
        torch.testing.assert_close(out["out"], y_ref.detach(), rtol=1e-4, atol=1e-4)
        for k, expected in [
            ("log_a", la.grad),
            ("b_in", bi.grad),
            ("x", x.grad),
            ("c_in", ci.grad),
            ("d_skip", ds.grad),
        ]:
            torch.testing.assert_close(grads[k], expected, rtol=1e-4, atol=1e-4)

    op2 = _make_affine_lws_x_lws_op()
    prog2 = op2.lower(backward=True)
    la2 = (-0.2 + 0.05 * torch.randn(3, 11, 13, generator=g)).requires_grad_(True)
    ws2 = torch.randn(3, 11, 13, generator=g).requires_grad_(True)
    bi2 = torch.randn(3, 11, 13, generator=g).requires_grad_(True)
    x2 = torch.randn(3, 13, 4, generator=g).requires_grad_(True)
    gt2 = torch.randn(3, 11, 13, generator=g).requires_grad_(True)
    y2_ref = _ref_affine_lws_x_lws(la2, ws2, bi2, x2, gt2)
    (y2_ref * cot).sum().backward()
    in2_det = {
        "log_a": la2.detach(),
        "w_scan": ws2.detach(),
        "b_in": bi2.detach(),
        "x": x2.detach(),
        "gate": gt2.detach(),
    }
    out2, grads2 = execute_scan_fold_program(
        prog2, sizes, in2_det, {"out": cot}, fold_chunk_size=4, scan_chunk_size=4
    )
    torch.testing.assert_close(out2["out"], y2_ref.detach(), rtol=1e-4, atol=1e-4)
    for k, expected in [
        ("log_a", la2.grad),
        ("w_scan", ws2.grad),
        ("b_in", bi2.grad),
        ("x", x2.grad),
        ("gate", gt2.grad),
    ]:
        torch.testing.assert_close(grads2[k], expected, rtol=1e-4, atol=1e-4)


@pytest.mark.skipif(not HAS_CUDA, reason="requires CUDA GPU")
@pytest.mark.parametrize(
    ("sizes", "tile_n", "tile_r", "with_skip", "shared_a"),
    [
        ({"b": 4, "n": 16, "r": 16, "d": 16}, 16, 16, False, False),  # C_N=1, C_R=1
        ({"b": 4, "n": 16, "r": 64, "d": 16}, 16, 16, False, False),  # C_N=1, C_R=4
        ({"b": 4, "n": 32, "r": 16, "d": 16}, 16, 16, False, False),  # C_N=2, C_R=1
        ({"b": 8, "n": 64, "r": 128, "d": 16}, 16, 16, False, False),  # C_N=4, C_R=8
        ({"b": 5, "n": 37, "r": 70, "d": 16}, 16, 16, True, False),   # ragged + skip
        ({"b": 4, "n": 32, "r": 64, "d": 16}, 16, 16, False, True),   # Mamba-2 shared A(b,r)
    ],
)
def test_gpu_mamba_affine_x_add_scan_fold(sizes, tile_n, tile_r, with_skip, shared_a):
    op = _make_mamba_op(with_skip=with_skip, shared_a=shared_a)
    cand = ScanFoldCandidate(
        (("tile.b", 1), ("tile.n", tile_n), ("tile.r", tile_r)), backward=True
    )
    compiled = compile(
        op, sizes, backend=CuTileBackend(), hardware=_rtx_target(), backward=True, candidate=cand
    )
    g = torch.Generator(device="cuda").manual_seed(111)
    a_shape = (sizes["b"], sizes["r"]) if shared_a else (sizes["b"], sizes["n"], sizes["r"])
    la = (-0.1 + 0.04 * torch.randn(*a_shape, device="cuda", generator=g)).detach().requires_grad_(True)
    bi = torch.randn(sizes["b"], sizes["n"], sizes["r"], device="cuda", generator=g).detach().requires_grad_(True)
    x = torch.randn(sizes["b"], sizes["r"], sizes["d"], device="cuda", generator=g).detach().requires_grad_(True)
    ci = torch.randn(sizes["b"], sizes["n"], sizes["r"], device="cuda", generator=g).detach().requires_grad_(True)
    ds = (
        torch.randn(sizes["b"], sizes["d"], device="cuda", generator=g).detach().requires_grad_(True)
        if with_skip
        else None
    )

    out = compiled(la, bi, x, ci, ds) if with_skip else compiled(la, bi, x, ci)
    cot = torch.randn_like(out)
    (out * cot).sum().backward()

    lar = la.detach().double().requires_grad_(True)
    bir = bi.detach().double().requires_grad_(True)
    xr = x.detach().double().requires_grad_(True)
    cir = ci.detach().double().requires_grad_(True)
    dsr = ds.detach().double().requires_grad_(True) if ds is not None else None
    ref = _ref_mamba(lar, bir, xr, cir, dsr)
    (ref.double() * cot.double()).sum().backward()

    torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(la.grad, lar.grad.float(), rtol=2e-3, atol=2e-3)
    torch.testing.assert_close(bi.grad, bir.grad.float(), rtol=2e-3, atol=2e-3)
    torch.testing.assert_close(x.grad, xr.grad.float(), rtol=2e-3, atol=2e-3)
    torch.testing.assert_close(ci.grad, cir.grad.float(), rtol=2e-3, atol=2e-3)
    if ds is not None and dsr is not None:
        torch.testing.assert_close(ds.grad, dsr.grad.float(), rtol=2e-3, atol=2e-3)


@pytest.mark.skipif(not HAS_CUDA, reason="requires CUDA GPU")
def test_gpu_nonlinear_scan_fold_affine_and_affine_lws_over_lws():
    """Verify softmax (LWS) fold fused over Affine and AffineLWS scans on RTX 5080."""
    hw = _rtx_target()
    backend = CuTileBackend()
    g = torch.Generator(device="cuda").manual_seed(131)

    # 1. Affine x LogWeightedSum on ragged (4, 35, 66, 16)
    sizes1 = {"b": 4, "n": 35, "r": 66, "d": 16}
    op1 = _make_affine_x_lws_op()
    c1 = compile(op1, sizes1, backend=backend, hardware=hw, backward=True)
    la = (-0.1 + 0.04 * torch.randn(4, 35, 66, device="cuda", generator=g)).detach().requires_grad_(True)
    bi = torch.randn(4, 35, 66, device="cuda", generator=g).detach().requires_grad_(True)
    x = torch.randn(4, 66, 16, device="cuda", generator=g).detach().requires_grad_(True)
    gt = torch.randn(4, 35, 66, device="cuda", generator=g).detach().requires_grad_(True)
    out1 = c1(la, bi, x, gt)
    cot1 = torch.randn_like(out1)
    (out1 * cot1).sum().backward()

    lar, bir, xr, gtr = [t.detach().double().requires_grad_(True) for t in (la, bi, x, gt)]
    ref1 = _ref_affine_x_lws(lar, bir, xr, gtr)
    (ref1.double() * cot1.double()).sum().backward()
    torch.testing.assert_close(out1, ref1, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(la.grad, lar.grad.float(), rtol=2e-3, atol=2e-3)
    torch.testing.assert_close(bi.grad, bir.grad.float(), rtol=2e-3, atol=2e-3)
    torch.testing.assert_close(x.grad, xr.grad.float(), rtol=2e-3, atol=2e-3)
    torch.testing.assert_close(gt.grad, gtr.grad.float(), rtol=2e-3, atol=2e-3)

    # 2. AffineLWS x LogWeightedSum under strong decay (4, 24, 128, 16)
    sizes2 = {"b": 4, "n": 24, "r": 128, "d": 16}
    op2 = _make_affine_lws_x_lws_op()
    cand2 = ScanFoldCandidate((("tile.b", 1), ("tile.n", 8), ("tile.r", 16)), backward=True)
    c2 = compile(op2, sizes2, backend=backend, hardware=hw, backward=True, candidate=cand2)
    la2 = (-1.0 + 0.1 * torch.randn(4, 24, 128, device="cuda", generator=g)).detach().requires_grad_(True)
    ws2 = torch.randn(4, 24, 128, device="cuda", generator=g).detach().requires_grad_(True)
    bi2 = torch.randn(4, 24, 128, device="cuda", generator=g).detach().requires_grad_(True)
    x2 = torch.randn(4, 128, 16, device="cuda", generator=g).detach().requires_grad_(True)
    gt2 = torch.randn(4, 24, 128, device="cuda", generator=g).detach().requires_grad_(True)
    out2 = c2(la2, ws2, bi2, x2, gt2)
    cot2 = torch.randn_like(out2)
    (out2 * cot2).sum().backward()

    assert torch.isfinite(out2).all()
    for t in (la2, ws2, bi2, x2, gt2):
        assert torch.isfinite(t.grad).all()
    la2r, ws2r, bi2r, x2r, gt2r = [
        t.detach().double().requires_grad_(True) for t in (la2, ws2, bi2, x2, gt2)
    ]
    ref2 = _ref_affine_lws_x_lws(la2r, ws2r, bi2r, x2r, gt2r)
    (ref2.double() * cot2.double()).sum().backward()
    torch.testing.assert_close(out2, ref2, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(la2.grad, la2r.grad.float(), rtol=2e-3, atol=2e-3)
    torch.testing.assert_close(ws2.grad, ws2r.grad.float(), rtol=2e-3, atol=2e-3)
    torch.testing.assert_close(bi2.grad, bi2r.grad.float(), rtol=2e-3, atol=2e-3)
    torch.testing.assert_close(x2.grad, x2r.grad.float(), rtol=2e-3, atol=2e-3)
    torch.testing.assert_close(gt2.grad, gt2r.grad.float(), rtol=2e-3, atol=2e-3)


@pytest.mark.skipif(not HAS_CUDA, reason="requires CUDA GPU")
def test_gpu_scan_fold_memory_savings_and_tuning():
    """Verify wide state is never materialized and analyze/tune work end-to-end."""
    hw = _rtx_target()
    backend = CuTileBackend()
    g = torch.Generator(device="cuda").manual_seed(149)

    # 1. Verify checkpoint footprint << wide state for B=8, N=128, R=512, D=16
    big_sizes = {"b": 8, "n": 128, "r": 512, "d": 16}
    op = _make_mamba_op()
    rep = analyze(op, big_sizes, backend=backend, hardware=hw, backward=True)
    assert rep.selected is not None
    compiled_big = compile(op, big_sizes, backend=backend, hardware=hw, backward=True)
    wide_state_bytes = 8 * 128 * 512 * 16 * 4  # 33.55 MB
    assert compiled_big.saved_checkpoint_bytes < 0.15 * wide_state_bytes

    # 2. End-to-end GPU tune on Mamba Affine x Add (B=8, N=64, R=128, D=16)
    tune_sizes = {"b": 8, "n": 64, "r": 128, "d": 16}
    la = (-0.08 + 0.03 * torch.randn(8, 64, 128, device="cuda", generator=g)).detach().requires_grad_(True)
    bi = torch.randn(8, 64, 128, device="cuda", generator=g).detach().requires_grad_(True)
    x = torch.randn(8, 128, 16, device="cuda", generator=g).detach().requires_grad_(True)
    ci = torch.randn(8, 64, 128, device="cuda", generator=g).detach().requires_grad_(True)
    res = tune(
        op,
        tune_sizes,
        (la, bi, x, ci),
        backend=backend,
        hardware=hw,
        reference=_ref_mamba,
        backward=True,
        candidate_count=3,
        rtol=2e-3,
        atol=2e-3,
    )
    assert res.selected is not None
    assert res.compiled is not None
    assert not [m for m in res.measurements if m.failure]
    assert res.measurements[0].seconds is not None and res.measurements[0].seconds > 0.0


def test_scan_fold_vectorized_codegen_hard_reset_and_unit_tile():
    """Verify ScanFold uses vectorized ct.mma scans (no serial loop) and survives hard resets & tile.r=1."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")

    from cutilereduce.backends.cutile._codegen_scan_fold import (
        emit_cutile_scan_fold_backward_source,
        emit_cutile_scan_fold_forward_source,
    )

    backend = CuTileBackend()
    g = torch.Generator(device="cuda").manual_seed(2027)

    # 1. Verify Mamba Affine x Add emits zero serial `for scan_` loops and uses ct.mma
    op = _make_mamba_op()
    prog = op.lower(backward=True)
    sizes = {"b": 2, "n": 16, "r": 64, "d": 16}
    cand = ScanFoldCandidate(
        (("tile.b", 1), ("tile.n", 4), ("tile.r", 16)), backward=True
    )
    fwd_src = emit_cutile_scan_fold_forward_source(prog, sizes, cand)
    bwd_src = emit_cutile_scan_fold_backward_source(prog, sizes, cand)
    assert "for scan_" not in fwd_src
    assert "for scan_" not in bwd_src
    assert "ct.mma(" in fwd_src
    assert "ct.mma(" in bwd_src

    # 2. Hard reset (log_a = -100) + ragged R + tile.r = 1 edge case
    for r_size, tile_r in ((35, 16), (7, 1)):
        sz = {"b": 2, "n": 12, "r": r_size, "d": 8}
        c = ScanFoldCandidate(
            (("tile.b", 1), ("tile.n", 4), ("tile.r", tile_r)), backward=True
        )
        compiled = backend.compile_scan_fold(prog, sz, c)
        la = -0.1 * torch.rand(2, 12, r_size, device="cuda", generator=g)
        la[:, :, r_size // 2] = -100.0
        la = la.detach().requires_grad_(True)
        bi = torch.randn(2, 12, r_size, device="cuda", generator=g).detach().requires_grad_(True)
        x = torch.randn(2, r_size, 8, device="cuda", generator=g).detach().requires_grad_(True)
        ci = torch.randn(2, 12, r_size, device="cuda", generator=g).detach().requires_grad_(True)
        cot = torch.randn(2, r_size, 8, device="cuda", generator=g)

        out = compiled(la, bi, x, ci)
        grads = torch.autograd.grad((out * cot).sum(), (la, bi, x, ci))

        la_r, bi_r, x_r, ci_r = (
            t.detach().clone().requires_grad_(True) for t in (la, bi, x, ci)
        )
        out_ref = _ref_mamba(la_r, bi_r, x_r, ci_r)
        grads_ref = torch.autograd.grad((out_ref * cot).sum(), (la_r, bi_r, x_r, ci_r))

        assert torch.isfinite(out).all()
        torch.testing.assert_close(out, out_ref, rtol=1e-3, atol=1e-3)
        for gr, gr_ref in zip(grads, grads_ref, strict=True):
            assert torch.isfinite(gr).all()
            torch.testing.assert_close(gr, gr_ref, rtol=2e-3, atol=2e-3)
