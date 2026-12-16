"""Backend adapters share preparation/realization without loading executable code."""

import torch

from cutilereduce import Add, FoldSpec, TensorSpec, fold
from cutilereduce.backends.cpu.schedule import CpuTarget
from cutilereduce.planning.analysis import ScheduleCandidate
from cutilereduce.backends.cpu.backend import CpuBackend
from cutilereduce.planning.driver import analyze, compile_report, tune_report


def operator():
    @fold(spec=FoldSpec({"x": TensorSpec(("b", "r"))}, ("b",), ("r",)), algebra=Add())
    def op(x):
        return x["x"]

    return op


def test_shared_driver_realizes_and_compiles_selected_candidate(monkeypatch):
    backend = CpuBackend()
    report = analyze(operator(), {"b": 4, "r": 8}, backend=backend,
                     hardware=CpuTarget("test", 1, 32, 64), backward=True)
    candidate = report.shortlist(1)[0].candidate
    implementation = report.realize(candidate)
    assert implementation.forward.program is report.program.program
    assert implementation.metadata.scheduled_backward is not None
    compiled = []
    def compile_stub(impl):
        compiled.append(impl)
        return lambda x: x.sum(-1)
    monkeypatch.setattr(backend, "compile", compile_stub)
    x = torch.randn(4, 8, requires_grad=True)
    torch.testing.assert_close(compile_report(report, candidate=candidate)(x), x.sum(-1))
    assert compiled[0].candidate == candidate
    class Execution:
        def measure(self, executable, inputs, **kwargs):
            assert kwargs["backward"]
            return 0.001
    result = tune_report(report, (x,), reference=lambda x: x.sum(-1), execution=Execution(),
                         backward=True, candidate_count=2)
    assert result.selected in {e.candidate for e in report.shortlist(2)}
    assert len(result.measurements) == 2


def test_cutile_adapter_realizes_without_device():
    from cutilereduce.backends.cutile.target import CuTileTarget
    from cutilereduce.backends.cutile.backend import CuTileBackend
    candidate = ScheduleCandidate("online", (("tile.b", 2), ("tile.r", 4)), True, "b")
    report = analyze(operator(), {"b": 4, "r": 8}, backend=CuTileBackend(),
                     hardware=CuTileTarget("test", 1), backward=True, candidates=[candidate])
    implementation = report.realize(candidate)
    assert implementation.forward.program is report.program.program
    assert implementation.backward.program is report.program.program


def test_new_backend_reuses_primitive_ir_costing_without_planner_changes():
    from types import SimpleNamespace
    from dataclasses import replace
    from cutilereduce.api import compile
    from cutilereduce.planning.analysis import BackendModel
    from cutilereduce.planning.backend import BackendProgram, Implementation
    from cutilereduce.planning.primitives import (
        FoldMode,
        MapFoldStage,
        MapStage,
        PrimitivePlan,
    )
    from cutilereduce.planning.scheduled import ScheduledAxis
    from cutilereduce.planning.templates import build_schedule_space
    from cutilereduce.planning.ssa import SpecializedSchedule

    class PythonSumBackend:
        def specialize(self, program, hardware, *, sizes):
            target = BackendModel(
                "python-sum-test",
                workers=1,
                supported_forward_families=("python_serial",),
                tile_choices=(2,),
                extra_parameter_domains={"items_per_chunk": (2, 4)},
                contraction_flops_per_second=1e9,
                scalar_ops_per_second=1e9,
                transcendental_ops_per_second=1e8,
                bytes_per_second=1e9,
            )
            space = build_schedule_space(program)
            space = replace(
                space, forward=(replace(space.forward[0], name="python_serial"),)
            )
            return BackendProgram(
                program, hardware, target, space, tuple(sizes.items())
            )

        def realize(self, prepared, candidate):
            params = dict(candidate.parameters)
            sizes = dict(prepared.sizes)
            grain = params["items_per_chunk"]
            batch_axes = (ScheduledAxis("b", params["tile.b"], sizes["b"]),)
            fold_axis = ScheduledAxis("r", grain, sizes["r"])
            stages = (
                MapFoldStage(
                    name="map_fold",
                    region="map_fold_combine",
                    batch_axes=batch_axes,
                    fold_axis=fold_axis,
                    mode=FoldMode.ONLINE,
                    save_carrier=True,
                ),
                MapStage(
                    name="project_output",
                    region="project_output",
                    axes=batch_axes,
                    context_tiles=(("b", params["tile.b"]), ("r", grain)),
                    reads_carrier=True,
                ),
            )
            plan = PrimitivePlan(stages=stages, sizes=prepared.sizes)
            template = prepared.schedule_space.forward[0]
            specialized = SpecializedSchedule(
                prepared.program,
                template,
                prepared.hardware,
                prepared.sizes,
                candidate.parameters,
                plan,
            )
            return Implementation(
                prepared, candidate, specialized, execution=plan
            )

        def compile(self, implementation):
            assert implementation.execution is not None
            map_fold = implementation.execution.stages[0]
            assert isinstance(map_fold, MapFoldStage)
            grain = map_fold.fold_axis.tile
            batch_tile = map_fold.batch_axes[0].tile

            def run(x):
                pieces = []
                for b in range(0, x.shape[0], batch_tile):
                    tile = x[b : b + batch_tile]
                    state = torch.zeros(tile.shape[0], dtype=x.dtype)
                    for r in range(0, x.shape[1], grain):
                        state = state + tile[:, r : r + grain].sum(-1)
                    pieces.append(state)
                return torch.cat(pieces)

            return run

        def execution_adapter(self):
            raise NotImplementedError

    backend = PythonSumBackend()
    hardware = SimpleNamespace(name="python")
    candidate = ScheduleCandidate(
        "python_serial", (("tile.b", 2), ("tile.r", 2), ("items_per_chunk", 4))
    )
    report = analyze(
        operator(),
        {"b": 4, "r": 8},
        backend=backend,
        hardware=hardware,
        candidates=[candidate],
    )
    assert report.sweep.estimates[0].accepted
    assert report.sweep.estimates[0].cost.work.total > 0
    generated = analyze(
        operator(), {"b": 4, "r": 8}, backend=backend, hardware=hardware
    )
    assert {
        dict(e.candidate.parameters)["items_per_chunk"]
        for e in generated.sweep.estimates
    } == {2, 4}
    result = compile(
        operator(),
        {"b": 4, "r": 8},
        backend=backend,
        hardware=hardware,
        candidate=candidate,
    )
    x = torch.randn(4, 8)
    torch.testing.assert_close(result(x), x.sum(-1))


def test_report_compiles_retained_implementation_without_realizing_again(monkeypatch):
    backend = CpuBackend()
    report = analyze(operator(), {"b": 4, "r": 8}, backend=backend,
                     hardware=CpuTarget("test", 1, 32, 64))
    expected = report.realize(report.shortlist(1, per_family=0)[0].candidate)
    def forbid(*args, **kwargs):
        raise AssertionError("selection must not rerun realization")
    monkeypatch.setattr(backend, "realize", forbid)
    monkeypatch.setattr(backend, "compile", lambda implementation: implementation)
    assert compile_report(report) is expected


def test_public_compile_and_tune_native_training(tmp_path):
    from dataclasses import replace
    from cutilereduce import compile, tune
    from cutilereduce.planning.analysis import PlanningProblem
    from cutilereduce.planning.tuning import load_candidate
    import pytest
    op = operator()
    hardware = CpuTarget("test", 2, 16, 64)
    backend = CpuBackend()
    sizes = {"b": 3, "r": 9}
    candidate = ScheduleCandidate("online", (("tile.b", 2), ("tile.r", 4),
        ("backward_tile.b", 1), ("backward_tile.r", 3)), True, "b")
    inputs = (torch.randn(3, 9, requires_grad=True),)
    f = compile(op, sizes, backend=backend, hardware=hardware, backward=True, candidate=candidate)
    output = f(*inputs)
    cotangent = torch.randn_like(output)
    gradient, = torch.autograd.grad(output, inputs, cotangent)
    torch.testing.assert_close(output, inputs[0].sum(-1))
    torch.testing.assert_close(gradient, cotangent[:, None].expand_as(inputs[0]))
    result = tune(op, sizes, inputs, backend=backend, hardware=hardware, backward=True,
                  candidates=[candidate], reference=lambda x: x.sum(-1), warmup=0, iterations=1)
    path = tmp_path / "plan.json"
    result.save(path)
    assert load_candidate(result.problem, path) == result.selected
    altered = replace(hardware, worker_count=1)
    prepared = backend.specialize(op.lower(), altered, sizes=sizes)
    with pytest.raises(ValueError, match="hardware or cost model"):
        load_candidate(PlanningProblem(prepared.program, prepared.analytical_target, sizes), path)


def test_forward_only_compilation_does_not_advertise_traced_backward():
    from cutilereduce.backends.cpu.runtime import CompiledCpuFold
    from cutilereduce.planning.primitives import PrimitivePlan
    prepared = CpuBackend().specialize(operator().lower(), CpuTarget("test", 1, 32, 64), sizes={"b": 4, "r": 8})
    candidate = ScheduleCandidate("online", (("tile.b", 4), ("tile.r", 8)))
    implementation = CpuBackend().realize(prepared, candidate)
    assert isinstance(implementation.execution, PrimitivePlan)
    compiled = CompiledCpuFold(None, prepared.program, implementation.metadata.forward_scheduled, {}, 0)
    assert prepared.program.embed_output_vjp is not None
    assert not compiled.supports_backward


def test_symbolic_gpu_rates_fail_fast_on_ranking_but_allow_symbolic_analyze_and_explicit_candidate():
    import pytest
    from cutilereduce import CuTileBackend, CuTileTarget, analyze, compile, tune
    from cutilereduce.planning.stages import estimated_time

    op = operator()
    hw = CuTileTarget("offline_gpu", 16)
    backend = CuTileBackend()
    sizes = {"b": 4, "r": 8}

    # Symbolic analyze stays supported.
    report = analyze(
        op,
        sizes,
        backend=backend,
        hardware=hw,
        stagewise=True,
        parameter_domains={"tile.b": (4,), "tile.r": (8,)},
    )
    assert len(report.sweep.estimates) >= 1

    # Stage ranking with unbound rates raises an actionable ValueError (not TypeError).
    est = next(e for e in report.sweep.estimates if e.accepted)
    stage = backend.stage_plan(report.program, est.candidate).stages[0]
    with pytest.raises(ValueError, match="bound numeric hardware rates"):
        estimated_time(est.cost, stage)

    # compile() and tune() fail immediately before enumerating candidates.
    with pytest.raises(ValueError, match="bound numeric hardware rates"):
        compile(op, sizes, backend=backend, hardware=hw)
    with pytest.raises(ValueError, match="bound numeric hardware rates"):
        tune(
            op,
            sizes,
            (torch.zeros(4, 8),),
            backend=backend,
            hardware=hw,
            reference=lambda x: x.sum(-1),
        )

    # Explicit candidate remains allowed without bound rates (analyze phase succeeds).
    explicit = ScheduleCandidate("online", (("tile.b", 4), ("tile.r", 8)))
    explicit_report = analyze(
        op,
        sizes,
        backend=backend,
        hardware=hw,
        candidates=[explicit],
    )
    assert explicit_report.sweep.estimates[0].accepted
