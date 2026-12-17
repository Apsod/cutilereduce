"""RTX 5080 / CuTile tests for non-commutative folds (Affine, AffineLWS, Heisenberg)."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from cutilereduce import (
    Affine,
    AffineLWS,
    CuTileBackend,
    CuTileTarget,
    FinalizeContext,
    FoldAlgebra,
    FoldSpec,
    Monoid,
    StructuredValue,
    TensorField,
    TensorSpec,
    TensorStructure,
    TensorValue,
    compile,
    fold,
    record,
    tune,
    verify_algebra,
)
from cutilereduce.algebra.lws import LWSFactor
from cutilereduce.backends.cutile.runtime import compile_cutile_candidate
from cutilereduce.planning.analysis import PlanningProblem, ScheduleCandidate

HAS_CUDA = torch.cuda.is_available()


def _rtx_target() -> CuTileTarget:
    return CuTileTarget.detect(
        contraction_flops_per_second=225e12,
        scalar_ops_per_second=56e12,
        transcendental_ops_per_second=7e12,
        bytes_per_second=960e9,
    )


def _make_affine_operator(d_axis: str = "d"):
    spec = FoldSpec(
        inputs={
            "s": TensorSpec(("b", "r"), "float32"),
            "v": TensorSpec(("b", "r", d_axis), "float32"),
        },
        batch_axes=("b",),
        fold_axes=("r",),
        inner_axes=(d_axis,),
    )
    alg = Affine((d_axis,))

    @fold(
        spec=spec,
        algebra=alg,
        read=lambda x: StructuredValue({"out": x.payload.value}),
    )
    def op(inputs):
        return alg.value(
            acting=StructuredValue({"value": inputs["s"]}),
            payload=StructuredValue({"value": inputs["v"]}),
        )

    return op


def _make_affine_lws_operator(d_axis: str = "d"):
    spec = FoldSpec(
        inputs={
            "s": TensorSpec(("b", "r"), "float32"),
            "w": TensorSpec(("b", "r"), "float32"),
            "v": TensorSpec(("b", "r", d_axis), "float32"),
        },
        batch_axes=("b",),
        fold_axes=("r",),
        inner_axes=(d_axis,),
    )
    alg = AffineLWS((d_axis,))

    @fold(
        spec=spec,
        algebra=alg,
        read=lambda x: StructuredValue({"out": x.payload.value}),
    )
    def op(inputs):
        return alg.value(
            acting=StructuredValue({"value": inputs["s"]}),
            payload=LWSFactor(log_weight=inputs["w"], value=inputs["v"]),
        )

    return op


def _ref_affine(s: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    sr, vr = s.double(), v.double()
    suf = torch.cumsum(sr.flip(1), dim=1).flip(1) - sr
    return (torch.exp(suf).unsqueeze(-1) * vr).sum(dim=1).float()


def _ref_affine_lws(s: torch.Tensor, w: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    sr, wr, vr = s.double(), w.double(), v.double()
    suf = torch.cumsum(sr.flip(1), dim=1).flip(1) - sr
    probs = torch.softmax(wr + suf, dim=1)
    return (probs.unsqueeze(-1) * vr).sum(dim=1).float()


@record
class HeisenbergElement(StructuredValue):
    a: TensorValue
    b: TensorValue
    c: TensorValue


class HeisenbergMonoid(Monoid[HeisenbergElement]):
    """Non-commutative Heisenberg group: (a, b, c) o (a', b', c') = (a+a', b+b', c+c'+a*b')."""

    commutative = False

    def __init__(self, dtype: str = "float32"):
        f = TensorField((), dtype)
        self.field = f
        self.structure = TensorStructure(
            {"a": f, "b": f, "c": f}, record_type=HeisenbergElement
        )

    def identity(self) -> HeisenbergElement:
        z = self.field.zeros()
        return HeisenbergElement(a=z, b=z, c=z)

    def combine(
        self, left: HeisenbergElement, right: HeisenbergElement
    ) -> HeisenbergElement:
        return HeisenbergElement(
            a=left.a + right.a,
            b=left.b + right.b,
            c=left.c + right.c + left.a * right.b,
        )


class HeisenbergAccMonoid(Monoid[HeisenbergElement]):
    commutative = True

    def __init__(self, dtype: str = "float32"):
        f = TensorField((), dtype)
        self.field = f
        self.structure = TensorStructure(
            {"a": f, "b": f, "c": f}, record_type=HeisenbergElement
        )

    def identity(self) -> HeisenbergElement:
        z = self.field.zeros()
        return HeisenbergElement(a=z, b=z, c=z)

    def combine(
        self, left: HeisenbergElement, right: HeisenbergElement
    ) -> HeisenbergElement:
        return HeisenbergElement(
            a=left.a + right.a,
            b=left.b + right.b,
            c=left.c + right.c,
        )


class HeisenbergAlgebra(
    FoldAlgebra[HeisenbergElement, HeisenbergElement, HeisenbergElement]
):
    finalize_context = FinalizeContext.PREFIX

    def __init__(self, dtype: str = "float32"):
        m = HeisenbergMonoid(dtype)
        self.semantic = m
        self.execution = m
        self.accumulator = HeisenbergAccMonoid(dtype)

    def to_execution(self, semantic: HeisenbergElement) -> HeisenbergElement:
        return semantic

    def to_semantic(self, execution: HeisenbergElement) -> HeisenbergElement:
        return execution

    def embed(
        self, execution: HeisenbergElement, semantic_cotangent: HeisenbergElement
    ) -> HeisenbergElement:
        return HeisenbergElement(
            a=semantic_cotangent.a + semantic_cotangent.c * execution.b,
            b=semantic_cotangent.b,
            c=semantic_cotangent.c,
        )

    def finalize(
        self,
        factor: HeisenbergElement,
        accumulator: HeisenbergElement,
        *,
        prefix: HeisenbergElement | None = None,
    ) -> HeisenbergElement:
        assert prefix is not None
        return HeisenbergElement(
            a=accumulator.a - accumulator.c * (prefix.b + factor.b),
            b=accumulator.b + accumulator.c * prefix.a,
            c=accumulator.c,
        )


def test_heisenberg_noncommutative_algebra_laws():
    verify_algebra(HeisenbergAlgebra(), seed=5)


def test_prefix_checkpoint_boundary_compatibility_validation():
    op = _make_affine_operator()
    program = op.lower(backward=True)
    hw = CuTileTarget(
        "sm_120",
        84,
        contraction_flops_per_second=225e12,
        scalar_ops_per_second=56e12,
        transcendental_ops_per_second=7e12,
        bytes_per_second=960e9,
    )
    backend = CuTileBackend()
    sizes = {"b": 16, "r": 128, "d": 16}
    prep = backend.specialize(program, hw, sizes=sizes)
    target = replace(
        prep.analytical_target, realization_factory=lambda p, c: backend.realize(prep, c)
    )
    prob = PlanningProblem(program, target, sizes, prep.schedule_space)

    # Compatible decoupled boundaries: tile.r=32 and backward_tile.r=16 with p=4 both yield (0, 32, 64, 96).
    compatible = ScheduleCandidate(
        "partial_scan_checkpoints",
        (
            ("backward_tile.b", 8),
            ("backward_tile.r", 16),
            ("embed_tile.b", 8),
            ("partition_count", 4),
            ("tile.b", 16),
            ("tile.r", 32),
        ),
        True,
        "r",
    )
    assert prob.evaluate(compatible).accepted

    # Incompatible boundaries: tile.r=32/p=3 -> (0, 64, 96) vs backward_tile.r=16/p=3 -> (0, 48, 96).
    incompatible = ScheduleCandidate(
        "partial_scan_checkpoints",
        (
            ("backward_tile.b", 8),
            ("backward_tile.r", 16),
            ("embed_tile.b", 8),
            ("partition_count", 3),
            ("tile.b", 16),
            ("tile.r", 32),
        ),
        True,
        "r",
    )
    with pytest.raises(ValueError, match="checkpoint boundaries"):
        prob.validate_candidate(incompatible)


@pytest.mark.skipif(not HAS_CUDA, reason="requires CUDA GPU")
@pytest.mark.parametrize(
    ("sizes", "tile_r", "bwd_tile_r", "partitions"),
    [
        ({"b": 13, "r": 150, "d": 16}, 32, 32, 1),
        ({"b": 13, "r": 150, "d": 16}, 32, 32, 3),
        ({"b": 32, "r": 256, "d": 64}, 64, 32, 4),
    ],
)
def test_gpu_affine_forward_and_prefix_backward(sizes, tile_r, bwd_tile_r, partitions):
    op = _make_affine_operator()
    program = op.lower(backward=True)
    hw = _rtx_target()
    backend = CuTileBackend()
    prep = backend.specialize(program, hw, sizes=sizes)
    target = replace(
        prep.analytical_target, realization_factory=lambda p, c: backend.realize(prep, c)
    )
    prob = PlanningProblem(program, target, sizes, prep.schedule_space)
    bt = min(8, 1 << (sizes["b"].bit_length() - 1))
    cand = ScheduleCandidate(
        "partial_scan_checkpoints",
        (
            ("backward_tile.b", bt),
            ("backward_tile.r", bwd_tile_r),
            ("embed_tile.b", bt),
            ("partition_count", partitions),
            ("tile.b", bt),
            ("tile.r", tile_r),
        ),
        True,
        "r",
    )
    compiled = compile_cutile_candidate(op, prob, cand)

    g = torch.Generator(device="cuda").manual_seed(31)
    s = (
        -0.08 + 0.04 * torch.randn(sizes["b"], sizes["r"], device="cuda", generator=g)
    ).detach().requires_grad_(True)
    v = torch.randn(
        sizes["b"], sizes["r"], sizes["d"], device="cuda", generator=g
    ).detach().requires_grad_(True)

    out = compiled(s, v)
    cot = torch.randn_like(out)
    (out * cot).sum().backward()

    sr = s.detach().double().requires_grad_(True)
    vr = v.detach().double().requires_grad_(True)
    ref = _ref_affine(sr, vr)
    (ref.double() * cot.double()).sum().backward()

    torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(s.grad, sr.grad.float(), rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(v.grad, vr.grad.float(), rtol=1e-3, atol=1e-3)


@pytest.mark.skipif(not HAS_CUDA, reason="requires CUDA GPU")
def test_gpu_affine_hard_reset_step_no_nan():
    """A steep single-step decay (s_t = -100) must not produce inf * 0 = NaN in dv."""
    op = _make_affine_operator()
    sizes = {"b": 4, "r": 64, "d": 16}
    compiled = compile(
        op, sizes, backend=CuTileBackend(), hardware=_rtx_target(), backward=True
    )
    g = torch.Generator(device="cuda").manual_seed(91)
    s_data = -0.05 + 0.02 * torch.randn(4, 64, device="cuda", generator=g)
    s_data[:, -1] = -100.0
    s_data[:, 31] = -100.0
    s = s_data.detach().requires_grad_(True)
    v = torch.randn(4, 64, 16, device="cuda", generator=g).detach().requires_grad_(True)

    out = compiled(s, v)
    cot = torch.randn_like(out)
    (out * cot).sum().backward()

    assert torch.isfinite(out).all()
    assert torch.isfinite(s.grad).all()
    assert torch.isfinite(v.grad).all()
    torch.testing.assert_close(v.grad[:, -1, :], cot, rtol=1e-5, atol=1e-5)

    sr = s.detach().double().requires_grad_(True)
    vr = v.detach().double().requires_grad_(True)
    ref = _ref_affine(sr, vr)
    (ref.double() * cot.double()).sum().backward()
    torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(s.grad, sr.grad.float(), rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(v.grad, vr.grad.float(), rtol=1e-4, atol=1e-4)


@pytest.mark.skipif(not HAS_CUDA, reason="requires CUDA GPU")
@pytest.mark.parametrize(
    ("sizes", "tile_r", "partitions", "decay"),
    [
        ({"b": 5, "r": 129, "d": 16}, 64, 3, -0.3),
        ({"b": 8, "r": 1024, "d": 16}, 64, 4, -2.0),
        ({"b": 7, "r": 130, "d": 64}, 32, 1, -0.5),
    ],
)
def test_gpu_affine_lws_stability_and_ragged_tails(sizes, tile_r, partitions, decay):
    op = _make_affine_lws_operator()
    program = op.lower(backward=True)
    hw = _rtx_target()
    backend = CuTileBackend()
    prep = backend.specialize(program, hw, sizes=sizes)
    target = replace(
        prep.analytical_target, realization_factory=lambda p, c: backend.realize(prep, c)
    )
    prob = PlanningProblem(program, target, sizes, prep.schedule_space)
    bt = 4
    cand = ScheduleCandidate(
        "partial_scan_checkpoints",
        (
            ("backward_tile.b", bt),
            ("backward_tile.r", tile_r),
            ("embed_tile.b", bt),
            ("partition_count", partitions),
            ("tile.b", bt),
            ("tile.r", tile_r),
        ),
        True,
        "r",
    )
    compiled = compile_cutile_candidate(op, prob, cand)

    g = torch.Generator(device="cuda").manual_seed(41)
    b, r, d = sizes["b"], sizes["r"], sizes["d"]
    s = (decay + 0.1 * torch.randn(b, r, device="cuda", generator=g)).detach().requires_grad_(True)
    w = torch.randn(b, r, device="cuda", generator=g).detach().requires_grad_(True)
    v = torch.randn(b, r, d, device="cuda", generator=g).detach().requires_grad_(True)

    out = compiled(s, w, v)
    cot = torch.randn_like(out)
    (out * cot).sum().backward()

    sr = s.detach().double().requires_grad_(True)
    wr = w.detach().double().requires_grad_(True)
    vr = v.detach().double().requires_grad_(True)
    suf = torch.cumsum(sr.flip(1), dim=1).flip(1) - sr
    probs = torch.softmax(wr + suf, dim=1)
    ref = (probs.unsqueeze(-1) * vr).sum(dim=1)
    (ref * cot.double()).sum().backward()

    assert torch.isfinite(out).all()
    assert torch.isfinite(s.grad).all()
    assert torch.isfinite(w.grad).all()
    assert torch.isfinite(v.grad).all()
    torch.testing.assert_close(out, ref.float(), rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(s.grad, sr.grad.float(), rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(w.grad, wr.grad.float(), rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(v.grad, vr.grad.float(), rtol=1e-3, atol=1e-3)


@pytest.mark.skipif(not HAS_CUDA, reason="requires CUDA GPU")
def test_gpu_custom_noncommutative_heisenberg_generic_scan():
    spec = FoldSpec(
        inputs={
            "a": TensorSpec(("b", "r"), "float32"),
            "b_in": TensorSpec(("b", "r"), "float32"),
            "c": TensorSpec(("b", "r"), "float32"),
        },
        batch_axes=("b",),
        fold_axes=("r",),
    )

    @fold(spec=spec, algebra=HeisenbergAlgebra())
    def heisenberg_op(inputs):
        return HeisenbergElement(a=inputs["a"], b=inputs["b_in"], c=inputs["c"])

    sizes = {"b": 11, "r": 70}
    compiled = compile(
        heisenberg_op, sizes, backend=CuTileBackend(), hardware=_rtx_target(), backward=True
    )

    g = torch.Generator(device="cuda").manual_seed(55)
    a = torch.randn(11, 70, device="cuda", generator=g).detach().requires_grad_(True)
    b_in = torch.randn(11, 70, device="cuda", generator=g).detach().requires_grad_(True)
    c = torch.randn(11, 70, device="cuda", generator=g).detach().requires_grad_(True)

    oa, ob, oc = compiled(a, b_in, c)
    ga, gb, gc = torch.randn_like(oa), torch.randn_like(ob), torch.randn_like(oc)
    (oa * ga + ob * gb + oc * gc).sum().backward()

    # Exact sequential Heisenberg fold in fp64
    ar = a.detach().double().requires_grad_(True)
    br = b_in.detach().double().requires_grad_(True)
    cr = c.detach().double().requires_grad_(True)
    sa = torch.zeros(11, dtype=torch.float64, device="cuda")
    sb = torch.zeros(11, dtype=torch.float64, device="cuda")
    sc = torch.zeros(11, dtype=torch.float64, device="cuda")
    for t in range(70):
        sc = sc + cr[:, t] + sa * br[:, t]
        sa = sa + ar[:, t]
        sb = sb + br[:, t]
    (sa * ga.double() + sb * gb.double() + sc * gc.double()).sum().backward()

    torch.testing.assert_close(oa, sa.float(), rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(ob, sb.float(), rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(oc, sc.float(), rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(a.grad, ar.grad.float(), rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(b_in.grad, br.grad.float(), rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(c.grad, cr.grad.float(), rtol=1e-3, atol=1e-3)


@pytest.mark.skipif(not HAS_CUDA, reason="requires CUDA GPU")
def test_gpu_stagewise_tune_affine_and_affine_lws():
    hw = _rtx_target()
    backend = CuTileBackend()
    g = torch.Generator(device="cuda").manual_seed(67)

    # 1. Affine stagewise GPU tune
    op_aff = _make_affine_operator()
    s = (-0.05 + 0.02 * torch.randn(32, 256, device="cuda", generator=g)).detach().requires_grad_(True)
    v = torch.randn(32, 256, 16, device="cuda", generator=g).detach().requires_grad_(True)
    res_aff = tune(
        op_aff,
        {"b": 32, "r": 256, "d": 16},
        (s, v),
        backend=backend,
        hardware=hw,
        reference=_ref_affine,
        backward=True,
        candidate_count=3,
        parameter_domains={"partition_count": (1, 2, 4, 8)},
        rtol=1e-3,
        atol=1e-3,
    )
    assert res_aff.selected is not None
    assert not [m for m in res_aff.stage_measurements if m.failure]
    assert any(m.seconds is not None and m.seconds > 0.0 for m in res_aff.measurements)

    # 2. AffineLWS stagewise GPU tune
    op_alws = _make_affine_lws_operator()
    s2 = (-0.5 + 0.1 * torch.randn(16, 256, device="cuda", generator=g)).detach().requires_grad_(True)
    w2 = torch.randn(16, 256, device="cuda", generator=g).detach().requires_grad_(True)
    v2 = torch.randn(16, 256, 16, device="cuda", generator=g).detach().requires_grad_(True)
    res_alws = tune(
        op_alws,
        {"b": 16, "r": 256, "d": 16},
        (s2, w2, v2),
        backend=backend,
        hardware=hw,
        reference=_ref_affine_lws,
        backward=True,
        candidate_count=3,
        parameter_domains={"partition_count": (1, 2, 4, 8)},
        rtol=1e-3,
        atol=1e-3,
    )
    assert res_alws.selected is not None
    assert not [m for m in res_alws.stage_measurements if m.failure]
    assert any(m.seconds is not None and m.seconds > 0.0 for m in res_alws.measurements)
