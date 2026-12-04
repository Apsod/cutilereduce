"""Parameterize canonical 5-primitive execution IR within a structural class."""

from __future__ import annotations

from dataclasses import replace

from cutilereduce.core import symbolic as sym
from .accounting import ceildiv
from .execution_cost import analyze_implementation
from .primitives import (
    FoldStage,
    MapFoldStage,
    MapScanStage,
    MapStage,
    PrimitivePlan,
    ScanStage,
)


def schedule_class(problem, candidate):
    """Group only decisions that preserve operations and gradient commit modes."""
    p = dict(candidate.parameters)
    axes = (*problem.program.spec.batch_axes, *problem.program.spec.fold_axes)
    loop = candidate.loop_axis or problem.program.spec.fold_axes[0]
    commits = ()
    if candidate.backward:
        name = (
            "map_finalize_map_vjp_accumulate"
            if problem.program.requires_prefix
            else "map_finalize_map_vjp"
        )
        owners = {
            a: (
                p.get("partition_count", 1)
                if problem.program.requires_prefix
                else p.get("loop_programs", 1)
            )
            if a == loop
            else ceildiv(
                problem.sizes[a],
                min(problem.sizes[a], p.get(f"backward_tile.{a}", p[f"tile.{a}"])),
            )
            for a in axes
        }
        commits = tuple(
            any(owners[a] > 1 for a in axes if a not in value.axes)
            for res_name, value in problem.facts[name].results
            if res_name.startswith("partial_grad_input.")
        )
    extras = tuple(
        (k, p[k]) for k in problem.target.extra_parameter_domains if k in p
    )
    singleton = tuple(
        (a, p.get(f"backward_tile.{a}", p[f"tile.{a}"]) == 1)
        for a in axes
        if problem.sizes[a] == 1
    )
    return (
        candidate.family,
        candidate.backward,
        loop,
        commits,
        extras,
        singleton,
    )


def parameter_values(problem, candidate):
    p = dict(candidate.parameters)
    for a in (*problem.program.spec.batch_axes, *problem.program.spec.fold_axes):
        p[f"backward_tile.{a}"] = p.get(f"backward_tile.{a}", p[f"tile.{a}"])
        p[f"tile.{a}"] = min(problem.sizes[a], p[f"tile.{a}"])
        if a in problem.program.spec.batch_axes:
            p[f"embed_tile.{a}"] = min(
                problem.sizes[a], p.get(f"embed_tile.{a}", p[f"tile.{a}"])
            )
    p.setdefault("partition_count", 1)
    p.setdefault("loop_programs", 1)
    return p


def parameterize(problem, candidate):
    """Realize once, lift geometry to symbols on PrimitivePlan, then run visitor."""
    implementation = problem.target.realization_factory(problem, candidate)
    axes = (*problem.program.spec.batch_axes, *problem.program.spec.fold_axes)
    values = parameter_values(problem, candidate)

    def tile(axis, prefix):
        if problem.sizes[axis] == 1 and values.get(f"{prefix}.{axis}", 1) == 1:
            return 1
        return (
            sym.Symbol(f"{prefix}.{axis}")
            if axis in axes
            else problem.sizes[axis]
        )

    def lift_axis(scheduled_axis, prefix):
        return replace(scheduled_axis, tile=tile(scheduled_axis.axis, prefix))

    def lift_tiled_stage(stage, prefix, *, partitioned=False):
        if stage is None:
            return None

        def owners(p):
            if stage.loop is not None and p.axis == stage.loop.axis.axis:
                if prefix == "tile":
                    return sym.Symbol("partition_count") if partitioned else 1
                return sym.Symbol(
                    "partition_count"
                    if problem.program.requires_prefix
                    else "loop_programs"
                )
            return ceildiv(p.extent, tile(p.axis, prefix))

        partitions = tuple(
            replace(p, tile=tile(p.axis, prefix), programs=owners(p))
            for p in stage.effective_partitions
        )
        return replace(
            stage,
            parallel_axes=tuple(lift_axis(a, prefix) for a in stage.parallel_axes),
            partitions=partitions,
            loop=replace(
                stage.loop, axis=lift_axis(stage.loop.axis, prefix)
            )
            if stage.loop is not None
            else None,
        )

    def lift_primitive(stage):
        if isinstance(stage, MapFoldStage):
            if stage.direction == "backward":
                return replace(
                    stage,
                    batch_axes=tuple(
                        lift_axis(a, "backward_tile") for a in stage.batch_axes
                    ),
                    fold_axis=lift_axis(stage.fold_axis, "backward_tile"),
                    partitions=sym.Symbol("loop_programs"),
                    tiled_stage=lift_tiled_stage(
                        stage.tiled_stage, "backward_tile"
                    ),
                )
            return replace(
                stage,
                batch_axes=tuple(lift_axis(a, "tile") for a in stage.batch_axes),
                fold_axis=lift_axis(stage.fold_axis, "tile"),
                partitions=(
                    sym.Symbol("partition_count") if stage.partitioned else 1
                ),
                tiled_stage=lift_tiled_stage(
                    stage.tiled_stage, "tile", partitioned=stage.partitioned
                ),
            )
        if isinstance(stage, (FoldStage, ScanStage)):
            return replace(
                stage,
                batch_axes=tuple(lift_axis(a, "tile") for a in stage.batch_axes),
                fold_axis=lift_axis(stage.fold_axis, "tile"),
                partitions=sym.Symbol("partition_count"),
            )
        if isinstance(stage, MapStage):
            prefix = "tile" if stage.direction == "forward" else "embed_tile"
            return replace(
                stage,
                axes=tuple(lift_axis(a, prefix) for a in stage.axes)
                if stage.direction == "forward" or stage.tiled_stage is not None
                else stage.axes,
                context_tiles=tuple(
                    (a, tile(a, "tile")) for a, _ in stage.context_tiles
                ),
                tiled_stage=lift_tiled_stage(stage.tiled_stage, prefix),
            )
        if isinstance(stage, MapScanStage):
            return replace(
                stage,
                batch_axes=tuple(
                    lift_axis(a, "backward_tile") for a in stage.batch_axes
                ),
                scan_axis=lift_axis(stage.scan_axis, "backward_tile"),
                partitions=sym.Symbol("partition_count"),
                tiled_stage=lift_tiled_stage(
                    stage.tiled_stage, "backward_tile"
                ),
            )
        raise NotImplementedError(
            f"no parametric lowering for primitive stage {type(stage)!r}"
        )

    execution = implementation.execution
    if not isinstance(execution, PrimitivePlan):
        raise NotImplementedError(
            "parametric lowering requires a PrimitivePlan execution IR"
        )
    symbolic = replace(
        execution, stages=tuple(lift_primitive(s) for s in execution.stages)
    )
    return analyze_implementation(
        problem, replace(implementation, execution=symbolic)
    )
