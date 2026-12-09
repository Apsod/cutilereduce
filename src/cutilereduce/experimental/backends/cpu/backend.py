"""CPU implementation of the shared backend extension contract."""

from dataclasses import dataclass, field

from cutilereduce.experimental.planning.analysis import PlanningProblem
from cutilereduce.experimental.planning.backend import BackendProgram, Implementation
from cutilereduce.experimental.planning.primitives import (
    PrimitivePlan,
    build_standard_primitive_plan,
)
from cutilereduce.experimental.planning.scheduled import CommitMode, schedule_backward_program
from cutilereduce.experimental.planning.ssa import (
    SpecializedSchedule,
    lower_backward_stage,
    lower_forward_stage,
)
from cutilereduce.experimental.planning.templates import build_schedule_space
from ._loops import CpuLoop, CpuScheduledPlan
from .realization import CpuRegionRealizations
from .schedule import schedule_cpu
from .tuning import candidate_cpu_configs, cpu_analytical_target


@dataclass(frozen=True)
class CpuImplementationConfig:
    forward: object
    backward: object
    scheduled_backward: object
    forward_scheduled: CpuScheduledPlan | None = None
    backward_scheduled: CpuScheduledPlan | None = None
    region_provider: CpuRegionRealizations = field(
        default_factory=CpuRegionRealizations
    )


class CpuBackend:
    def __init__(self, *, region_provider: CpuRegionRealizations | None = None):
        self.region_provider = region_provider or CpuRegionRealizations()

    def specialize(self, program, hardware, *, sizes):
        return BackendProgram(
            program,
            hardware,
            cpu_analytical_target(hardware, region_provider=self.region_provider),
            build_schedule_space(program),
            tuple(sorted(sizes.items())),
        )

    def realize(self, program, candidate):
        sizes = dict(program.sizes)
        problem = PlanningProblem(
            program.program,
            program.analytical_target,
            sizes,
            program.schedule_space,
        )
        candidate = problem.validate_candidate(candidate)
        plan, forward, backward = candidate_cpu_configs(problem, candidate)
        scheduled = schedule_cpu(
            program.program,
            plan,
            sizes,
            target=program.hardware,
            config=forward,
        )
        bprogram = None
        if candidate.backward and not program.program.requires_prefix:
            params = dict(candidate.parameters)
            axes = (*program.program.spec.batch_axes, *program.program.spec.fold_axes)
            tiles = {
                a: params.get(f"backward_tile.{a}", params[f"tile.{a}"])
                for a in axes
            }
            bprogram = schedule_backward_program(
                program.program,
                sizes,
                loop_axis=candidate.loop_axis or program.program.spec.fold_axes[0],
                tiles=tiles,
                loop_programs=params.get("loop_programs", 1),
            )
        if bprogram is not None:
            for gradient in bprogram.gradients:
                if (
                    gradient.commit_mode is CommitMode.ATOMIC_ADD_RELAXED
                    and gradient.dtype != "float32"
                ):
                    raise NotImplementedError("CPU atomic gradients require float32")
        backward_bound = None
        cost_gradient = bprogram
        if candidate.backward:
            backward_bound = schedule_cpu(
                program.program,
                program.schedule_space.backward[0],
                sizes,
                target=program.hardware,
                config=backward,
            )
            if cost_gradient is None:
                params = dict(candidate.parameters)
                axes = (
                    *program.program.spec.batch_axes,
                    *program.program.spec.fold_axes,
                )
                tiles = {
                    a: params.get(f"backward_tile.{a}", params[f"tile.{a}"])
                    for a in axes
                }
                cost_gradient = schedule_backward_program(
                    program.program,
                    sizes,
                    loop_axis=program.program.spec.fold_axes[0],
                    tiles=tiles,
                    loop_programs=backward.partition_count or 1,
                )

        # Build canonical 5-primitive PrimitivePlan from bound tile/partition choices
        first = scheduled.forward[0]
        root = first.bindings[0].expression
        partition_loop = (
            root if isinstance(root, CpuLoop) and root.operation == "map" else None
        )
        fold_loop = partition_loop.body if partition_loop is not None else root
        assert isinstance(fold_loop, CpuLoop)
        fold_axis = program.program.spec.fold_axes[0]
        forward_tiles = dict(first.tile_sizes)
        forward_tiles[fold_axis] = fold_loop.iteration.grain
        partitions = partition_loop.iteration.count if partition_loop is not None else 1

        forward_tiled_stage = None
        if (
            plan.name in {"online", "full"}
            and partitions == 1
            and len(program.program.spec.fold_axes) == 1
        ):
            forward_tiled_stage = lower_forward_stage(
                program.program,
                sizes,
                tiles=forward_tiles,
                full_fold=(plan.name == "full"),
            )

        primitive_plan = build_standard_primitive_plan(
            program.program,
            sizes,
            family=plan.name,
            forward_tiles=forward_tiles,
            partitions=partitions,
            fuse_epilogue=False,
            backward=candidate.backward,
            backward_program=cost_gradient,
            forward_tiled_stage=forward_tiled_stage,
            convention="IR-derived bound execution; CPU physical region refinements",
        )
        implementation = SpecializedSchedule(
            program.program,
            plan,
            program.hardware,
            program.sizes,
            candidate.parameters,
            scheduled,
        )
        return Implementation(
            program,
            candidate,
            implementation,
            metadata=CpuImplementationConfig(
                forward,
                backward,
                bprogram,
                scheduled,
                backward_bound,
                self.region_provider,
            ),
            execution=primitive_plan,
        )

    def compile(self, implementation):
        from .runtime import compile_cpu_implementation

        config = implementation.metadata
        execution = implementation.execution
        if (
            not isinstance(execution, PrimitivePlan)
            or config.forward_scheduled is not implementation.forward.implementation
        ):
            raise ValueError("CPU implementation and execution IR disagree")
        if (
            config.scheduled_backward is not None
            and execution.gradient_stage
            != lower_backward_stage(config.scheduled_backward)
        ):
            raise ValueError("CPU gradient lowering and analyzed SSA disagree")
        return compile_cpu_implementation(implementation)

    def execution_adapter(self):
        from .execution import CpuExecution

        return CpuExecution()

    def stage_plan(self, program, candidate):
        from .stages import stage_plan

        return stage_plan(program, candidate)

    def compile_stage(self, program, stage):
        from .stages import compile_stage

        return compile_stage(self, program, stage)

    def stage_fixture(self, program, inputs, reference, **kwargs):
        from .stages import fixture

        return fixture(program, inputs, reference, **kwargs)

    def assemble(self, program, stages):
        from .stages import assemble

        return assemble(program, stages)

    def stage_candidates(self, program, problem, parameter_domains=None):
        from cutilereduce.experimental.planning.stages import stage_candidates

        return stage_candidates(problem, parameter_domains)
