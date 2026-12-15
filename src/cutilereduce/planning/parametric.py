"""Parameterize canonical 5-primitive execution IR within a structural class."""

from __future__ import annotations

from dataclasses import replace

from cutilereduce.core import symbolic as sym
from .accounting import ceildiv
from .execution_cost import analyze_implementation
from .primitives import (
    ChunkedFrontierStage,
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
    fwd_inner = getattr(problem, "forward_tilable_inner_axes", ())
    fwd_cf_inner = getattr(problem, "forward_chunked_frontier_inner_axes", ())
    bwd_inner = getattr(problem, "backward_tilable_inner_axes", ())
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
    fwd_frontier = p.get("forward_frontier", 1)
    fwd_inner_tiled = tuple(
        a
        for a in (fwd_cf_inner if fwd_frontier == 2 else fwd_inner)
        if fwd_frontier == 2
        or p.get(f"tile.{a}", problem.sizes[a]) < problem.sizes[a]
    )
    fwd_chunked_outer = (
        tuple(
            a
            for a in axes
            if p.get(f"forward_chunk.{a}", problem.sizes[a]) < problem.sizes[a]
        )
        if fwd_frontier == 2
        else ()
    )
    bwd_inner_tiled = (
        tuple(
            a
            for a in bwd_inner
            if p.get("backward_frontier", 1) == 2
            or p.get(
                f"backward_tile.{a}",
                p.get(f"tile.{a}", problem.sizes[a])
                if a in fwd_inner
                else problem.sizes[a],
            )
            < problem.sizes[a]
        )
        if candidate.backward
        else ()
    )
    bwd_frontier = p.get("backward_frontier", 1) if candidate.backward else 1
    chunked_outer = (
        tuple(
            a
            for a in axes
            if p.get(f"chunk.{a}", problem.sizes[a]) < problem.sizes[a]
        )
        if bwd_frontier == 2
        else ()
    )
    return (
        candidate.family,
        candidate.backward,
        loop,
        commits,
        extras,
        singleton,
        fwd_inner_tiled,
        fwd_frontier,
        fwd_chunked_outer,
        bwd_inner_tiled,
        bwd_frontier,
        chunked_outer,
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
        p[f"forward_chunk.{a}"] = min(
            problem.sizes[a], p.get(f"forward_chunk.{a}", problem.sizes[a])
        )
        p[f"chunk.{a}"] = min(problem.sizes[a], p.get(f"chunk.{a}", problem.sizes[a]))
    fwd_inner = getattr(problem, "forward_tilable_inner_axes", ())
    fwd_cf_inner = getattr(problem, "forward_chunked_frontier_inner_axes", ())
    bwd_inner = getattr(problem, "backward_tilable_inner_axes", ())
    for a in dict.fromkeys((*fwd_inner, *fwd_cf_inner)):
        p[f"tile.{a}"] = min(problem.sizes[a], p.get(f"tile.{a}", problem.sizes[a]))
    for a in bwd_inner:
        default_bwd = p[f"tile.{a}"] if a in fwd_inner else problem.sizes[a]
        p[f"backward_tile.{a}"] = min(
            problem.sizes[a], p.get(f"backward_tile.{a}", default_bwd)
        )
    p.setdefault("partition_count", 1)
    p.setdefault("loop_programs", 1)
    p.setdefault("forward_frontier", 1)
    p.setdefault("backward_frontier", 1)
    return p


def parameterize(problem, candidate):
    """Realize once, lift geometry to symbols on PrimitivePlan, then run visitor."""
    implementation = problem.target.realization_factory(problem, candidate)
    axes = (*problem.program.spec.batch_axes, *problem.program.spec.fold_axes)
    fwd_inner = getattr(problem, "forward_tilable_inner_axes", ())
    fwd_cf_inner = getattr(problem, "forward_chunked_frontier_inner_axes", ())
    bwd_inner = getattr(problem, "backward_tilable_inner_axes", ())
    inner_set = set(problem.program.spec.resolved_inner_axes)
    values = parameter_values(problem, candidate)

    def tile(axis, prefix):
        if problem.sizes[axis] == 1 and values.get(f"{prefix}.{axis}", 1) == 1:
            return 1
        if axis in axes:
            return sym.Symbol(f"{prefix}.{axis}")
        if prefix == "tile" and (axis in fwd_inner or axis in fwd_cf_inner):
            return sym.Symbol(f"tile.{axis}")
        if prefix == "backward_tile" and axis in bwd_inner:
            return sym.Symbol(f"backward_tile.{axis}")
        return problem.sizes[axis]

    def lift_axis(scheduled_axis, prefix):
        return replace(scheduled_axis, tile=tile(scheduled_axis.axis, prefix))

    def lift_tiled_stage(stage, prefix, *, partitioned=False):
        if stage is None:
            return None

        def owners(p):
            if p.axis in inner_set:
                return 1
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

    def lift_inner_tiles(inner_tiles, prefix):
        return tuple((a, tile(a, prefix)) for a, _ in inner_tiles)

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
                    inner_tiles=lift_inner_tiles(stage.inner_tiles, "backward_tile"),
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
                inner_tiles=lift_inner_tiles(stage.inner_tiles, "tile"),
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
                inner_tiles=lift_inner_tiles(stage.inner_tiles, "backward_tile"),
            )
        if isinstance(stage, ChunkedFrontierStage):
            chunk_prefix = (
                "forward_chunk" if stage.direction == "forward" else "chunk"
            )
            tile_prefix = (
                "tile" if stage.direction == "forward" else "backward_tile"
            )
            chunk_axes = tuple(
                replace(
                    a,
                    tile=(
                        sym.Symbol(f"{chunk_prefix}.{a.axis}")
                        if values.get(f"{chunk_prefix}.{a.axis}", problem.sizes[a.axis])
                        < problem.sizes[a.axis]
                        else problem.sizes[a.axis]
                    ),
                )
                for a in stage.chunk_axes
            )
            return replace(
                stage,
                chunk_axes=chunk_axes,
                outer_tiles=tuple(
                    (a, tile(a, tile_prefix)) for a, _ in stage.outer_tiles
                ),
                inner_tiles=lift_inner_tiles(stage.inner_tiles, tile_prefix),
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
