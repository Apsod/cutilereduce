"""Shared analytical selection and empirical tuning across backend adapters."""

from dataclasses import dataclass, field, replace

from .analysis import AnalyticalSweep, PlanningProblem
from .backend import (
    Backend,
    BackendProgram,
    StageExecutionAdapter,
    StageSearchBackend,
    StagedBackend,
)
from .batched import resolve_implementation
from .tuning import tune_candidates
from .validation import validate_callable


@dataclass(frozen=True)
class AnalysisReport:
    backend: Backend
    program: BackendProgram
    problem: PlanningProblem
    sweep: AnalyticalSweep
    implementations: dict = field(default_factory=dict, repr=False)

    def shortlist(self, count=20, *, per_family=1):
        return self.sweep.shortlist(count, per_family=per_family)

    def best_candidate(self):
        """Return the analytically preferred candidate, composing stages for stagewise reports."""
        if (
            self.sweep.evaluation_metadata.get("search_space") == "stage_union"
            and isinstance(self.backend, StagedBackend)
        ):
            from collections import defaultdict
            import math
            from .stage_tuning import assembled_candidate
            from .stages import best_compatible, estimated_time

            unique, plan_shapes, estimates = {}, {}, {}
            for estimate in self.sweep.estimates:
                if not estimate.accepted:
                    continue
                plan = self.backend.stage_plan(self.program, estimate.candidate).check()
                shape = tuple((s.slot, s.direction) for s in plan.stages)
                plan_shapes.setdefault(shape, plan)
                for stage in plan.stages:
                    score = estimated_time(estimate.cost, stage)
                    if not math.isfinite(score) or score < 0:
                        raise ValueError("stage ranking requires finite bound estimates")
                    if stage.key not in unique or score < estimates[stage.key]:
                        unique[stage.key], estimates[stage.key] = stage, score
            if not unique:
                raise ValueError("no legal analytical candidate")
            pools = defaultdict(list)
            for stage in unique.values():
                pools[stage.slot].append(stage)
            excluded: set[tuple[str, ...]] = set()
            while True:
                try:
                    chosen = best_compatible(
                        plan_shapes.values(), pools, estimates, excluded
                    )
                except RuntimeError as error:
                    raise ValueError("no legal analytical candidate") from error
                candidate = self.problem.canonical_candidate(
                    assembled_candidate(chosen)
                )
                if self.problem.evaluate(candidate).accepted:
                    return candidate
                excluded.add(tuple(s.key for s in chosen))
        selected = self.shortlist(1, per_family=0)
        if not selected:
            raise ValueError("no legal analytical candidate")
        return selected[0].candidate

    def realize(self, candidate):
        key = self.problem.canonical_candidate(candidate).key
        if key not in self.implementations:
            existing = next(
                (
                    e.implementation
                    for e in self.sweep.estimates
                    if e.candidate.key == key and e.implementation is not None
                ),
                None,
            )
            self.implementations[key] = (
                resolve_implementation(existing)
                if existing is not None
                else self.backend.realize(self.program, candidate)
            )
        return self.implementations[key]


def analyze(
    operator,
    sizes,
    *,
    backend,
    hardware,
    backward=False,
    max_candidates=1_000_000,
    parameter_domains=None,
    candidates=None,
    stagewise=False,
    precision=None,
):
    """Analyze without compiling or detecting hardware."""
    if candidates is not None:
        candidates = tuple(candidates)
        if any(c.backward != backward for c in candidates):
            raise ValueError("candidate direction does not match analysis workload")
    lowered = (
        operator.lower(backward=backward, precision=precision)
        if precision is not None
        else operator.lower(backward=backward)
    )
    program = backend.specialize(lowered, hardware, sizes=sizes)

    def realize(problem, candidate):
        del problem
        return backend.realize(program, candidate)

    target = replace(program.analytical_target, realization_factory=realize)
    problem = PlanningProblem(
        program.program, target, dict(program.sizes), program.schedule_space
    )
    factored = (
        stagewise
        and backward
        and candidates is None
        and isinstance(backend, StageSearchBackend)
    )
    if factored:
        assert isinstance(backend, StageSearchBackend)
        candidates = backend.stage_candidates(program, problem, parameter_domains)
    sweep = problem.sweep(
        candidates,
        backward=backward,
        max_candidates=max_candidates,
        parameter_domains=parameter_domains,
    )
    if factored:
        sweep = replace(
            sweep,
            evaluation_metadata=dict(sweep.evaluation_metadata)
            | {"search_space": "stage_union"},
        )
    return AnalysisReport(backend, program, problem, sweep)


def compile_report(report, *, candidate=None):
    """Compile an explicit candidate or the analytically preferred realization."""
    if candidate is None:
        candidate = report.best_candidate()
    canonical = report.problem.canonical_candidate(candidate)
    estimate = next(
        (e for e in report.sweep.estimates if e.candidate.key == canonical.key),
        None,
    )
    if estimate is None:
        estimate = report.problem.evaluate(canonical)
        if estimate.implementation is not None:
            report.implementations[canonical.key] = resolve_implementation(
                estimate.implementation
            )
    if not estimate.accepted:
        raise ValueError(str(estimate.rejection_reasons))
    return report.backend.compile(report.realize(canonical))


def tune_report(
    report,
    inputs,
    *,
    reference,
    execution,
    backward=False,
    candidate_count=20,
    per_family=1,
    warmup=3,
    iterations=20,
    rtol=1e-4,
    atol=1e-5,
    stagewise=True,
):
    """Use the same realizations for explicit analytical and empirical selection."""
    if any(e.candidate.backward != backward for e in report.sweep.estimates):
        raise ValueError("report direction does not match tuning workload")
    if (
        stagewise
        and isinstance(report.backend, StagedBackend)
        and isinstance(execution, StageExecutionAdapter)
    ):
        from .stage_tuning import tune_stages

        return tune_stages(
            report,
            inputs,
            reference=reference,
            execution=execution,
            backward=backward,
            candidate_count=candidate_count,
            per_family=per_family,
            warmup=warmup,
            iterations=iterations,
            rtol=rtol,
            atol=atol,
        )
    return tune_candidates(
        report.problem,
        compile_candidate=lambda candidate: report.backend.compile(
            report.realize(candidate)
        ),
        validate=lambda f: validate_callable(
            f, inputs, reference, backward=backward, rtol=rtol, atol=atol
        ),
        measure=lambda f: execution.measure(
            f, inputs, backward=backward, warmup=warmup, iterations=iterations
        ),
        sweep=report.sweep,
        backward=backward,
        candidate_count=candidate_count,
        per_family=per_family,
    )
