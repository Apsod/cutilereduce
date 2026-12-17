"""End-to-end CPU reference and CuTile GPU tests for differentiable ScanOperator (Milestone 2)."""

from __future__ import annotations

import pytest
import torch

from cutilereduce import (
    Add,
    Affine,
    AffineLWS,
    CuTileBackend,
    CuTileTarget,
    FinalizeContext,
    FoldAlgebra,
    LogPolarComplexProduct,
    LogWeightedSum,
    Monoid,
    ScanSpec,
    StructuredValue,
    TensorField,
    TensorSpec,
    TensorStructure,
    TensorValue,
    analyze,
    compile,
    record,
    scan,
    tune,
)
from cutilereduce.algebra.complex_product import LogPolarValue
from cutilereduce.algebra.lws import LWSFactor
from cutilereduce.backends.reference import execute_scan_program
from cutilereduce.planning.scan import ScanCandidate

HAS_CUDA = torch.cuda.is_available()


def _rtx_target() -> CuTileTarget:
    return CuTileTarget.detect(
        contraction_flops_per_second=225e12,
        scalar_ops_per_second=56e12,
        transcendental_ops_per_second=7e12,
        bytes_per_second=960e9,
    )


def _make_affine_scan_op(*, with_bias: bool = False):
    inputs = {
        "s": TensorSpec(("b", "r"), "float32"),
        "v": TensorSpec(("b", "r", "d"), "float32"),
    }
    if with_bias:
        inputs["bias"] = TensorSpec(("b", "d"), "float32")
    spec = ScanSpec(inputs=inputs, batch_axes=("b",), scan_axis="r", inner_axes=("d",))
    alg = Affine(("d",))

    @scan(spec=spec, algebra=alg, read=lambda x: StructuredValue({"out": x.payload.value}))
    def op(inp):
        payload = inp["v"] + inp["bias"] if with_bias else inp["v"]
        return alg.value(
            acting=StructuredValue({"value": inp["s"]}),
            payload=StructuredValue({"value": payload}),
        )

    return op


def _ref_affine_scan(s: torch.Tensor, v: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
    sr, vr = s.double(), v.double()
    br = bias.double() if bias is not None else None
    h = torch.zeros(sr.shape[0], vr.shape[2], dtype=torch.float64, device=s.device)
    outs = []
    for t in range(sr.shape[1]):
        vt = vr[:, t, :] + br if br is not None else vr[:, t, :]
        h = torch.exp(sr[:, t : t + 1]) * h + vt
        outs.append(h)
    return torch.stack(outs, dim=1).float()


def _make_affine_lws_scan_op():
    spec = ScanSpec(
        inputs={
            "s": TensorSpec(("b", "r"), "float32"),
            "w": TensorSpec(("b", "r"), "float32"),
            "v": TensorSpec(("b", "r", "d"), "float32"),
        },
        batch_axes=("b",),
        scan_axis="r",
        inner_axes=("d",),
    )
    alg = AffineLWS(("d",))

    @scan(spec=spec, algebra=alg, read=lambda x: StructuredValue({"out": x.payload.value}))
    def op(inp):
        return alg.value(
            acting=StructuredValue({"value": inp["s"]}),
            payload=LWSFactor(log_weight=inp["w"], value=inp["v"]),
        )

    return op


def _ref_affine_lws_scan(s: torch.Tensor, w: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    sr, wr, vr = s.double(), w.double(), v.double()
    R = sr.shape[1]
    outs = []
    for t in range(R):
        s_sub = sr[:, : t + 1]
        suf = torch.cumsum(s_sub.flip(1), dim=1).flip(1) - s_sub
        probs = torch.softmax(wr[:, : t + 1] + suf, dim=1)
        outs.append((probs.unsqueeze(-1) * vr[:, : t + 1, :]).sum(dim=1))
    return torch.stack(outs, dim=1).float()


def _ref_lws_scan(w: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    wr, vr = w.double(), v.double()
    outs = []
    for t in range(wr.shape[1]):
        probs = torch.softmax(wr[:, : t + 1], dim=1)
        outs.append((probs.unsqueeze(-1) * vr[:, : t + 1, :]).sum(dim=1))
    return torch.stack(outs, dim=1).float()


# Custom non-commutative 3-field Heisenberg group (exercises generic scan & fold)
@record
class _HeisElem(StructuredValue):
    a: TensorValue
    b: TensorValue
    c: TensorValue


class _HeisMonoid(Monoid[_HeisElem]):
    commutative = False

    def __init__(self, dtype: str = "float32"):
        self.dtype = dtype
        f = TensorField((), dtype)
        self.structure = TensorStructure.from_record(
            _HeisElem, {"a": f, "b": f, "c": f}, dtype=dtype
        )

    def identity(self) -> _HeisElem:
        z = TensorField((), self.dtype).zeros()
        return _HeisElem(a=z, b=z, c=z)

    def combine(self, left: _HeisElem, right: _HeisElem) -> _HeisElem:
        return _HeisElem(
            a=left.a + right.a,
            b=left.b + right.b,
            c=left.c + right.c + left.a * right.b,
        )


class _HeisAccMonoid(Monoid[_HeisElem]):
    commutative = True

    def __init__(self, dtype: str = "float32"):
        self.dtype = dtype
        f = TensorField((), dtype)
        self.structure = TensorStructure.from_record(
            _HeisElem, {"a": f, "b": f, "c": f}, dtype=dtype
        )

    def identity(self) -> _HeisElem:
        z = TensorField((), self.dtype).zeros()
        return _HeisElem(a=z, b=z, c=z)

    def combine(self, left: _HeisElem, right: _HeisElem) -> _HeisElem:
        return _HeisElem(a=left.a + right.a, b=left.b + right.b, c=left.c + right.c)


class _HeisAlgebra(FoldAlgebra[_HeisElem, _HeisElem, _HeisElem]):
    finalize_context = FinalizeContext.PREFIX

    def __init__(self, dtype: str = "float32"):
        m = _HeisMonoid(dtype)
        self.semantic = m
        self.execution = m
        self.accumulator = _HeisAccMonoid(dtype)

    def to_execution(self, semantic: _HeisElem) -> _HeisElem:
        return semantic

    def to_semantic(self, execution: _HeisElem) -> _HeisElem:
        return execution

    def embed(self, execution: _HeisElem, semantic_cotangent: _HeisElem) -> _HeisElem:
        # Embeds global y_t and Δ_t into A = Add^3:
        # d(c_t)/d(a_i) = (b_t - b_i) => needs sum_t Δ_{c,t} * b_t and sum_t Δ_{c,t}
        return _HeisElem(
            a=semantic_cotangent.a + semantic_cotangent.c * execution.b,
            b=semantic_cotangent.b,
            c=semantic_cotangent.c,
        )

    def finalize(
        self,
        factor: _HeisElem,
        accumulator: _HeisElem,
        *,
        prefix: _HeisElem | None = None,
    ) -> _HeisElem:
        assert prefix is not None
        return _HeisElem(
            a=accumulator.a - accumulator.c * (prefix.b + factor.b),
            b=accumulator.b + accumulator.c * prefix.a,
            c=accumulator.c,
        )


def test_reference_chunked_scan_parity_cpu():
    """Verify CPU chunked scan protocol matches PyTorch autograd on ragged shapes."""
    op_aff = _make_affine_scan_op(with_bias=True)
    prog_aff = op_aff.lower(backward=True)
    sizes = {"b": 3, "r": 17, "d": 4}
    g = torch.Generator().manual_seed(17)
    s = (-0.1 + 0.05 * torch.randn(3, 17, generator=g)).requires_grad_(True)
    v = torch.randn(3, 17, 4, generator=g).requires_grad_(True)
    bias = torch.randn(3, 4, generator=g).requires_grad_(True)
    cot = torch.randn(3, 17, 4, generator=g)

    y_ref = _ref_affine_scan(s, v, bias)
    (y_ref * cot).sum().backward()
    for cs in (None, 4, 8):
        out, grads = execute_scan_program(
            prog_aff,
            sizes,
            {"s": s.detach(), "v": v.detach(), "bias": bias.detach()},
            {"out": cot},
            chunk_size=cs,
        )
        torch.testing.assert_close(out["out"], y_ref.detach(), rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(grads["s"], s.grad, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(grads["v"], v.grad, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(grads["bias"], bias.grad, rtol=1e-4, atol=1e-4)

    op_lws = _make_affine_lws_scan_op()
    prog_lws = op_lws.lower(backward=True)
    s2 = (-0.3 + 0.1 * torch.randn(3, 17, generator=g)).requires_grad_(True)
    w2 = torch.randn(3, 17, generator=g).requires_grad_(True)
    v2 = torch.randn(3, 17, 4, generator=g).requires_grad_(True)
    y2_ref = _ref_affine_lws_scan(s2, w2, v2)
    (y2_ref * cot).sum().backward()
    out2, grads2 = execute_scan_program(
        prog_lws,
        sizes,
        {"s": s2.detach(), "w": w2.detach(), "v": v2.detach()},
        {"out": cot},
        chunk_size=4,
    )
    torch.testing.assert_close(out2["out"], y2_ref.detach(), rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(grads2["s"], s2.grad, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(grads2["w"], w2.grad, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(grads2["v"], v2.grad, rtol=1e-4, atol=1e-4)


@pytest.mark.skipif(not HAS_CUDA, reason="requires CUDA GPU")
@pytest.mark.parametrize(
    ("sizes", "tile_r"),
    [
        ({"b": 4, "r": 32, "d": 16}, 32),    # single-chunk (C=1)
        ({"b": 7, "r": 135, "d": 16}, 32),   # multi-chunk ragged (C=5)
    ],
)
def test_gpu_commutative_add_and_lws_scan(sizes, tile_r):
    hw = _rtx_target()
    backend = CuTileBackend()
    g = torch.Generator(device="cuda").manual_seed(23)

    # 1. Add (cumsum)
    spec_add = ScanSpec(
        inputs={"x": TensorSpec(("b", "r", "d"), "float32")},
        batch_axes=("b",),
        scan_axis="r",
        inner_axes=("d",),
    )

    @scan(spec=spec_add, algebra=Add(("d",)), read=lambda a: StructuredValue({"out": a.value}))
    def add_scan(inp):
        return inp["x"]

    cand = ScanCandidate((("tile.b", 1), ("tile.r", tile_r)), backward=True)
    c_add = compile(add_scan, sizes, backend=backend, hardware=hw, backward=True, candidate=cand)
    x = torch.randn(sizes["b"], sizes["r"], sizes["d"], device="cuda", generator=g).detach().requires_grad_(True)
    y = c_add(x)
    cot = torch.randn_like(y)
    (y * cot).sum().backward()
    xr = x.detach().double().requires_grad_(True)
    yr = torch.cumsum(xr, dim=1)
    (yr * cot.double()).sum().backward()
    torch.testing.assert_close(y, yr.float(), rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(x.grad, xr.grad.float(), rtol=1e-4, atol=1e-4)

    # 2. LogWeightedSum (causal prefix softmax)
    spec_lws = ScanSpec(
        inputs={
            "w": TensorSpec(("b", "r"), "float32"),
            "v": TensorSpec(("b", "r", "d"), "float32"),
        },
        batch_axes=("b",),
        scan_axis="r",
        inner_axes=("d",),
    )

    @scan(spec=spec_lws, algebra=LogWeightedSum(("d",)), read=lambda a: StructuredValue({"out": a.value}))
    def lws_scan(inp):
        return LWSFactor(log_weight=inp["w"], value=inp["v"])

    c_lws = compile(lws_scan, sizes, backend=backend, hardware=hw, backward=True, candidate=cand)
    w = torch.randn(sizes["b"], sizes["r"], device="cuda", generator=g).detach().requires_grad_(True)
    v = torch.randn(sizes["b"], sizes["r"], sizes["d"], device="cuda", generator=g).detach().requires_grad_(True)
    y2 = c_lws(w, v)
    (y2 * cot).sum().backward()
    wr = w.detach().double().requires_grad_(True)
    vr = v.detach().double().requires_grad_(True)
    y2r = _ref_lws_scan(wr, vr)
    (y2r.double() * cot.double()).sum().backward()
    torch.testing.assert_close(y2, y2r, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(w.grad, wr.grad.float(), rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(v.grad, vr.grad.float(), rtol=1e-3, atol=1e-3)


@pytest.mark.skipif(not HAS_CUDA, reason="requires CUDA GPU")
def test_gpu_logpolar_complex_product_scan():
    """Verify uint32 modular-angle carrier works for cumulative complex products on GPU."""
    hw = _rtx_target()
    backend = CuTileBackend()
    sizes = {"b": 4, "r": 130, "d": 8}
    spec = ScanSpec(
        inputs={
            "log_mag": TensorSpec(("b", "r", "d"), "float32"),
            "angle": TensorSpec(("b", "r", "d"), "float32"),
        },
        batch_axes=("b",),
        scan_axis="r",
        inner_axes=("d",),
    )

    @scan(spec=spec, algebra=LogPolarComplexProduct(("d",)))
    def cprod_scan(inp):
        return LogPolarValue(log_mag=inp["log_mag"], angle=inp["angle"])

    compiled = compile(cprod_scan, sizes, backend=backend, hardware=hw, backward=True)
    g = torch.Generator(device="cuda").manual_seed(37)
    lm = (0.01 * torch.randn(4, 130, 8, device="cuda", generator=g)).detach().requires_grad_(True)
    ang = (1.5 * torch.randn(4, 130, 8, device="cuda", generator=g)).detach().requires_grad_(True)
    out_lm, out_ang = compiled(lm, ang)
    cot_lm = torch.randn_like(out_lm)
    cot_ang = torch.randn_like(out_ang)
    (out_lm * cot_lm + out_ang * cot_ang).sum().backward()

    lm_r = lm.detach().double().requires_grad_(True)
    ang_r = ang.detach().double().requires_grad_(True)
    ref_lm = torch.cumsum(lm_r, dim=1)
    raw_ang = torch.cumsum(ang_r, dim=1)
    # Wrap to [-pi, pi) matching LogPolarComplexProduct.to_semantic
    two_pi = 2.0 * torch.pi
    ref_ang = raw_ang - two_pi * torch.floor(raw_ang / two_pi + 0.5)
    (ref_lm * cot_lm.double() + raw_ang * cot_ang.double()).sum().backward()
    torch.testing.assert_close(out_lm, ref_lm.float(), rtol=1e-4, atol=1e-4)
    # Compare angles on the unit circle (mod 2*pi)
    ang_diff = torch.atan2(torch.sin(out_ang.double() - ref_ang), torch.cos(out_ang.double() - ref_ang))
    assert ang_diff.abs().max().item() < 1e-4
    torch.testing.assert_close(lm.grad, lm_r.grad.float(), rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(ang.grad, ang_r.grad.float(), rtol=1e-4, atol=1e-4)


@pytest.mark.skipif(not HAS_CUDA, reason="requires CUDA GPU")
@pytest.mark.parametrize(
    ("sizes", "tile_b", "tile_r", "with_bias"),
    [
        ({"b": 4, "r": 32, "d": 16}, 2, 32, False),   # single-chunk (C=1)
        ({"b": 16, "r": 256, "d": 32}, 1, 64, False),  # divisible multi-chunk (C=4)
        ({"b": 13, "r": 150, "d": 16}, 4, 32, True),   # ragged + scan-invariant atomic_add
    ],
)
def test_gpu_affine_scan_forward_and_backward(sizes, tile_b, tile_r, with_bias):
    op = _make_affine_scan_op(with_bias=with_bias)
    cand = ScanCandidate((("tile.b", tile_b), ("tile.r", tile_r)), backward=True)
    compiled = compile(
        op, sizes, backend=CuTileBackend(), hardware=_rtx_target(), backward=True, candidate=cand
    )
    g = torch.Generator(device="cuda").manual_seed(43)
    s = (-0.08 + 0.04 * torch.randn(sizes["b"], sizes["r"], device="cuda", generator=g)).detach().requires_grad_(True)
    v = torch.randn(sizes["b"], sizes["r"], sizes["d"], device="cuda", generator=g).detach().requires_grad_(True)
    bias = (
        torch.randn(sizes["b"], sizes["d"], device="cuda", generator=g).detach().requires_grad_(True)
        if with_bias
        else None
    )

    out = compiled(s, v, bias) if with_bias else compiled(s, v)
    cot = torch.randn_like(out)
    (out * cot).sum().backward()

    sr = s.detach().double().requires_grad_(True)
    vr = v.detach().double().requires_grad_(True)
    br = bias.detach().double().requires_grad_(True) if bias is not None else None
    ref = _ref_affine_scan(sr, vr, br)
    (ref.double() * cot.double()).sum().backward()

    torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(s.grad, sr.grad.float(), rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(v.grad, vr.grad.float(), rtol=1e-3, atol=1e-3)
    if bias is not None and br is not None:
        torch.testing.assert_close(bias.grad, br.grad.float(), rtol=1e-3, atol=1e-3)


@pytest.mark.skipif(not HAS_CUDA, reason="requires CUDA GPU")
def test_gpu_affine_scan_hard_reset_no_nan():
    """Steep single-step decay (s_t = -100) must stay finite and accurate in scan backward."""
    op = _make_affine_scan_op()
    sizes = {"b": 4, "r": 128, "d": 16}
    compiled = compile(op, sizes, backend=CuTileBackend(), hardware=_rtx_target(), backward=True)
    g = torch.Generator(device="cuda").manual_seed(51)
    s_data = -0.05 + 0.02 * torch.randn(4, 128, device="cuda", generator=g)
    s_data[:, 63] = -100.0
    s_data[:, -1] = -100.0
    s = s_data.detach().requires_grad_(True)
    v = torch.randn(4, 128, 16, device="cuda", generator=g).detach().requires_grad_(True)

    out = compiled(s, v)
    cot = torch.randn_like(out)
    (out * cot).sum().backward()
    assert torch.isfinite(out).all()
    assert torch.isfinite(s.grad).all()
    assert torch.isfinite(v.grad).all()

    sr = s.detach().double().requires_grad_(True)
    vr = v.detach().double().requires_grad_(True)
    ref = _ref_affine_scan(sr, vr)
    (ref.double() * cot.double()).sum().backward()
    torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(s.grad, sr.grad.float(), rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(v.grad, vr.grad.float(), rtol=1e-3, atol=1e-3)


@pytest.mark.skipif(not HAS_CUDA, reason="requires CUDA GPU")
@pytest.mark.parametrize(
    ("sizes", "tile_r", "decay"),
    [
        ({"b": 5, "r": 129, "d": 16}, 32, -0.3),
        ({"b": 8, "r": 1024, "d": 16}, 64, -2.0),  # total decay ~ -2048
    ],
)
def test_gpu_affine_lws_scan_stability_and_ragged(sizes, tile_r, decay):
    op = _make_affine_lws_scan_op()
    cand = ScanCandidate((("tile.b", 1), ("tile.r", tile_r)), backward=True)
    compiled = compile(
        op, sizes, backend=CuTileBackend(), hardware=_rtx_target(), backward=True, candidate=cand
    )
    g = torch.Generator(device="cuda").manual_seed(61)
    s = (decay + 0.1 * torch.randn(sizes["b"], sizes["r"], device="cuda", generator=g)).detach().requires_grad_(True)
    w = torch.randn(sizes["b"], sizes["r"], device="cuda", generator=g).detach().requires_grad_(True)
    v = torch.randn(sizes["b"], sizes["r"], sizes["d"], device="cuda", generator=g).detach().requires_grad_(True)

    out = compiled(s, w, v)
    cot = torch.randn_like(out)
    (out * cot).sum().backward()
    assert torch.isfinite(out).all()
    assert torch.isfinite(s.grad).all()
    assert torch.isfinite(w.grad).all()
    assert torch.isfinite(v.grad).all()

    sr = s.detach().double().requires_grad_(True)
    wr = w.detach().double().requires_grad_(True)
    vr = v.detach().double().requires_grad_(True)
    ref = _ref_affine_lws_scan(sr, wr, vr)
    (ref.double() * cot.double()).sum().backward()
    torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(s.grad, sr.grad.float(), rtol=2e-3, atol=2e-3)
    torch.testing.assert_close(w.grad, wr.grad.float(), rtol=2e-3, atol=2e-3)
    torch.testing.assert_close(v.grad, vr.grad.float(), rtol=2e-3, atol=2e-3)


@pytest.mark.skipif(not HAS_CUDA, reason="requires CUDA GPU")
def test_gpu_custom_noncommutative_heisenberg_scan():
    """Generic masked-where associative scan on a custom non-commutative @record monoid."""
    spec = ScanSpec(
        inputs={
            "a": TensorSpec(("b", "r"), "float32"),
            "b_in": TensorSpec(("b", "r"), "float32"),
            "c": TensorSpec(("b", "r"), "float32"),
        },
        batch_axes=("b",),
        scan_axis="r",
    )

    @scan(spec=spec, algebra=_HeisAlgebra())
    def heis_scan(inp):
        return _HeisElem(a=inp["a"], b=inp["b_in"], c=inp["c"])

    sizes = {"b": 7, "r": 70}
    compiled = compile(heis_scan, sizes, backend=CuTileBackend(), hardware=_rtx_target(), backward=True)
    g = torch.Generator(device="cuda").manual_seed(73)
    a = torch.randn(7, 70, device="cuda", generator=g).detach().requires_grad_(True)
    b_in = torch.randn(7, 70, device="cuda", generator=g).detach().requires_grad_(True)
    c = torch.randn(7, 70, device="cuda", generator=g).detach().requires_grad_(True)

    oa, ob, oc = compiled(a, b_in, c)
    ga, gb, gc = torch.randn_like(oa), torch.randn_like(ob), torch.randn_like(oc)
    (oa * ga + ob * gb + oc * gc).sum().backward()

    ar = a.detach().double().requires_grad_(True)
    br = b_in.detach().double().requires_grad_(True)
    cr = c.detach().double().requires_grad_(True)
    sa = torch.zeros(7, dtype=torch.float64, device="cuda")
    sb = torch.zeros(7, dtype=torch.float64, device="cuda")
    sc = torch.zeros(7, dtype=torch.float64, device="cuda")
    oas, obs, ocs = [], [], []
    for t in range(70):
        sc = sc + cr[:, t] + sa * br[:, t]
        sa = sa + ar[:, t]
        sb = sb + br[:, t]
        oas.append(sa)
        obs.append(sb)
        ocs.append(sc)
    ra, rb, rc = torch.stack(oas, dim=1), torch.stack(obs, dim=1), torch.stack(ocs, dim=1)
    (ra * ga.double() + rb * gb.double() + rc * gc.double()).sum().backward()

    torch.testing.assert_close(oa, ra.float(), rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(ob, rb.float(), rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(oc, rc.float(), rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(a.grad, ar.grad.float(), rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(b_in.grad, br.grad.float(), rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(c.grad, cr.grad.float(), rtol=1e-3, atol=1e-3)


@pytest.mark.skipif(not HAS_CUDA, reason="requires CUDA GPU")
def test_gpu_analyze_and_tune_affine_and_affine_lws_scan():
    hw = _rtx_target()
    backend = CuTileBackend()
    g = torch.Generator(device="cuda").manual_seed(83)

    # 1. Affine scan analyze + tune
    op_aff = _make_affine_scan_op()
    sizes = {"b": 16, "r": 256, "d": 16}
    rep = analyze(op_aff, sizes, backend=backend, hardware=hw, backward=True)
    assert rep.selected is not None
    assert any(e.accepted for e in rep.estimates)

    s = (-0.05 + 0.02 * torch.randn(16, 256, device="cuda", generator=g)).detach().requires_grad_(True)
    v = torch.randn(16, 256, 16, device="cuda", generator=g).detach().requires_grad_(True)
    res_aff = tune(
        op_aff,
        sizes,
        (s, v),
        backend=backend,
        hardware=hw,
        reference=_ref_affine_scan,
        backward=True,
        candidate_count=4,
        rtol=1e-3,
        atol=1e-3,
    )
    assert res_aff.selected is not None
    assert res_aff.compiled is not None
    assert not [m for m in res_aff.measurements if m.failure]
    assert res_aff.measurements[0].seconds is not None and res_aff.measurements[0].seconds > 0.0

    # 2. AffineLWS scan tune
    op_lws = _make_affine_lws_scan_op()
    s2 = (-0.4 + 0.1 * torch.randn(8, 256, device="cuda", generator=g)).detach().requires_grad_(True)
    w2 = torch.randn(8, 256, device="cuda", generator=g).detach().requires_grad_(True)
    v2 = torch.randn(8, 256, 16, device="cuda", generator=g).detach().requires_grad_(True)
    res_lws = tune(
        op_lws,
        {"b": 8, "r": 256, "d": 16},
        (s2, w2, v2),
        backend=backend,
        hardware=hw,
        reference=_ref_affine_lws_scan,
        backward=True,
        candidate_count=4,
        rtol=1e-3,
        atol=1e-3,
    )
    assert res_lws.selected is not None
    assert not [m for m in res_lws.measurements if m.failure]


def test_vectorized_lower_scan_emits_no_serial_loop_and_handles_edge_cases():
    """Verify builtin monoids emit vectorized ct.mma scans (no serial loop) and handle hard resets / tile.r=1."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")

    from cutilereduce.backends.cutile._codegen_scan import (
        emit_cutile_scan_backward_source,
        emit_cutile_scan_forward_source,
    )

    backend = CuTileBackend()
    g = torch.Generator(device="cuda").manual_seed(2026)

    # 1. Inspect generated CuTile source for Affine and AffineLWS scans:
    #    no serial `for scan_` loop in either forward or backward, and ct.mma is emitted.
    for op, sizes in (
        (_make_affine_scan_op(), {"b": 4, "r": 64, "d": 16}),
        (_make_affine_lws_scan_op(), {"b": 4, "r": 64, "d": 16}),
    ):
        prog = op.lower(backward=True)
        cand = ScanCandidate((("tile.b", 1), ("tile.r", 16)), backward=True)
        fwd_src = emit_cutile_scan_forward_source(prog, sizes, cand)
        bwd_src = emit_cutile_scan_backward_source(prog, sizes, cand)
        assert "for scan_" not in fwd_src
        assert "for scan_" not in bwd_src
        assert "ct.mma(" in fwd_src
        assert "ct.mma(" in bwd_src

    # 2. Hard reset (s = -100) inside a tile + ragged R + tile.r = 1 edge case on Affine scan
    op_aff = _make_affine_scan_op()
    for r_size, tile_r in ((35, 16), (9, 1)):
        sizes = {"b": 3, "r": r_size, "d": 8}
        cand = ScanCandidate((("tile.b", 1), ("tile.r", tile_r)), backward=True)
        compiled = backend.compile_scan(op_aff.lower(backward=True), sizes, cand)
        s = (-0.1 * torch.rand(3, r_size, device="cuda", generator=g))
        s[:, r_size // 2] = -100.0
        s = s.detach().requires_grad_(True)
        v = torch.randn(3, r_size, 8, device="cuda", generator=g).detach().requires_grad_(True)
        cot = torch.randn(3, r_size, 8, device="cuda", generator=g)

        out = compiled(s, v)
        ds, dv = torch.autograd.grad((out * cot).sum(), (s, v))
        s_ref = s.detach().clone().requires_grad_(True)
        v_ref = v.detach().clone().requires_grad_(True)
        out_ref = _ref_affine_scan(s_ref, v_ref)
        ds_ref, dv_ref = torch.autograd.grad((out_ref * cot).sum(), (s_ref, v_ref))

        assert torch.isfinite(out).all()
        assert torch.isfinite(ds).all()
        assert torch.isfinite(dv).all()
        torch.testing.assert_close(out, out_ref, rtol=1e-3, atol=1e-3)
        torch.testing.assert_close(ds, ds_ref, rtol=2e-3, atol=2e-3)
        torch.testing.assert_close(dv, dv_ref, rtol=2e-3, atol=2e-3)
