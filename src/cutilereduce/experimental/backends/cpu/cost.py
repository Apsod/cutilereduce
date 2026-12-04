"""Benchmark summaries derived from the shared 5-primitive execution-IR cost analysis."""

from dataclasses import dataclass

from cutilereduce.experimental.planning.analysis import PlanningProblem
from cutilereduce.experimental.planning.execution_cost import analyze_primitive_plan
from cutilereduce.experimental.planning.primitives import build_standard_primitive_plan
from cutilereduce.experimental.planning.scheduled import schedule_backward_program
from ._loops import CpuLoop
from .tuning import cpu_analytical_target


@dataclass(frozen=True)
class CpuPlanCost:
    operations: int
    materialized_bytes: int
    parallel_tasks: int
    serial_steps: int


def estimate_cpu_plan(problem, scheduled, *, backward_program=None):
    """Summarize a concrete plan without a competing selection heuristic."""
    sizes = dict(scheduled.sizes)
    backward = bool(scheduled.backward)
    gradient = backward_program
    if backward and gradient is None:
        stage = scheduled.backward[-1]
        outer = stage.bindings[0].expression
        fold = outer.body
        gradient = schedule_backward_program(
            problem,
            sizes,
            loop_axis=fold.iteration.logical.axis,
            tiles=dict(stage.tile_sizes),
            loop_programs=outer.iteration.count,
        )
    first = scheduled.forward[0]
    root = first.bindings[0].expression
    partition_loop = (
        root if isinstance(root, CpuLoop) and root.operation == "map" else None
    )
    fold_loop = partition_loop.body if partition_loop is not None else root
    assert isinstance(fold_loop, CpuLoop)
    fold_axis = problem.spec.fold_axes[0]
    forward_tiles = dict(first.tile_sizes)
    forward_tiles[fold_axis] = fold_loop.iteration.grain
    partitions = (
        partition_loop.iteration.count if partition_loop is not None else 1
    )
    template_name = getattr(scheduled.source, "name", "online")
    if hasattr(scheduled.source, "forward"):
        template_name = scheduled.source.forward.name
    plan = build_standard_primitive_plan(
        problem,
        sizes,
        family=template_name,
        forward_tiles=forward_tiles,
        partitions=partitions,
        fuse_epilogue=False,
        backward=backward,
        backward_program=gradient,
    )
    planning = PlanningProblem(
        problem, cpu_analytical_target(scheduled.target), sizes
    )
    cost = analyze_primitive_plan(planning, plan)
    return CpuPlanCost(
        int(cost.work.total),
        int(sum(s.allocated_bytes for s in cost.stages)),
        int(max(s.parallel_tasks for s in cost.stages)),
        int(sum(s.serial_steps for s in cost.stages)),
    )
