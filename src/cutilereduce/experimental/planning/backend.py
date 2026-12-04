"""Backend extension contracts; concrete implementations live outside planning.

Specialization exposes legal decisions. Realization fixes cost-relevant choices
into the canonical 5-primitive ``PrimitivePlan`` before estimation or code emission.
No contract requires matching backend module layouts or implicit hardware discovery.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from typing import Any, Protocol, TYPE_CHECKING, runtime_checkable

from cutilereduce.experimental.compiler.operator import FoldProgram
from .analysis import BackendModel, ScheduleCandidate
from .primitives import PrimitivePlan
from .ssa import SpecializedSchedule
from .templates import ScheduleSpace

if TYPE_CHECKING:
    from .stages import Stage, StagedPlan


@dataclass(frozen=True)
class BackendProgram:
    """A specialized program and the analytical rules available for its target."""

    program: FoldProgram
    hardware: Any
    analytical_target: BackendModel
    schedule_space: ScheduleSpace
    sizes: tuple[tuple[str, int], ...] = ()

    @cached_property
    def stage_namespace(self):
        from .stages import namespace

        return namespace(self)


@dataclass(frozen=True)
class Implementation:
    """Concrete execution IR shared by analysis and compilation.

    Estimates analyze ``execution`` (a canonical ``PrimitivePlan``), rather than
    independently choosing fusion, storage, or launch boundaries. Backend-private
    metadata may hold target-specific lowering artifacts without leaking into planning.
    """

    backend_program: BackendProgram
    candidate: ScheduleCandidate
    forward: SpecializedSchedule
    backward: SpecializedSchedule | None = None
    metadata: Any = None
    execution: PrimitivePlan | None = None


@runtime_checkable
class Backend(Protocol):
    """Specialization and code emission; search and selection remain shared."""

    def specialize(
        self, program: FoldProgram, hardware: Any, *, sizes: dict[str, int]
    ) -> BackendProgram: ...

    def realize(
        self, program: BackendProgram, candidate: ScheduleCandidate
    ) -> Implementation: ...

    def compile(self, implementation: Implementation) -> Any: ...

    def execution_adapter(self) -> ExecutionAdapter: ...


@runtime_checkable
class ExecutionAdapter(Protocol):
    """Backend-specific synchronization and workload measurement."""

    def measure(
        self,
        executable: Any,
        inputs: tuple,
        *,
        backward: bool,
        warmup: int,
        iterations: int,
    ) -> float: ...


class StageRunner(Protocol):
    spec: Stage

    def run(self, context: dict) -> dict: ...


class StageValidator(Protocol):
    def context(self, stage: Stage) -> dict: ...

    def validate(self, runner: StageRunner) -> None: ...


@runtime_checkable
class StagedBackend(Protocol):
    """Optional executable-unit contract for independent empirical search."""

    def stage_plan(
        self, program: BackendProgram, candidate: ScheduleCandidate
    ) -> StagedPlan: ...

    def compile_stage(
        self, program: BackendProgram, stage: Stage
    ) -> StageRunner: ...

    def stage_fixture(
        self,
        program: BackendProgram,
        inputs: tuple,
        reference: Any,
        *,
        backward: bool,
        rtol: float,
        atol: float,
    ) -> StageValidator: ...

    def assemble(
        self, program: BackendProgram, stages: tuple[StageRunner, ...]
    ) -> Any: ...


@runtime_checkable
class StageExecutionAdapter(ExecutionAdapter, Protocol):
    def measure_stage(
        self, run: Any, inputs: tuple, *, warmup: int, iterations: int
    ) -> float: ...


@runtime_checkable
class StageSearchBackend(Protocol):
    """Optional factorized enumeration, asserting coverage of executable units."""

    def stage_candidates(
        self,
        program: BackendProgram,
        problem: Any,
        parameter_domains: dict | None = None,
    ) -> Any: ...
