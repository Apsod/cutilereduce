"""Canonical 5-primitive scheduled stage IR shared by planning and backends.

Every forward and backward schedule lowers into five canonical stage archetypes:
``MapStage``, ``FoldStage``, ``MapFoldStage``, ``ScanStage``, and ``MapScanStage``.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any

from cutilereduce.compiler.operator import FoldProgram
from .accounting import _positive
from .scheduled import (
    CommitMode,
    LocalLifetime,
    ScheduledAxis,
    ScheduledBackwardProgram,
)
from .ssa import StageDependency, TiledBuffer, TiledStage, lower_backward_stage


class StageKind(Enum):
    MAP = "map"
    FOLD = "fold"
    MAP_FOLD = "map_fold"
    SCAN = "scan"
    MAP_SCAN = "map_scan"
    CHUNKED_FRONTIER = "chunked_frontier"


class FoldMode(Enum):
    FULL = "full"              # Single-tile map_fold with zero carry overhead
    ONLINE = "online"          # Serial loop carry via map_fold_combine
    INTRA_TREE = "intra_tree"  # Chunk-level map_fold + execution_combine tree


@dataclass(frozen=True)
class StageOutput:
    """Ownership and commit policy for one stage output or input gradient."""

    name: str
    axes: tuple[str, ...]
    dtype: str
    lifetime: LocalLifetime = LocalLifetime.PERSISTENT
    commit_mode: CommitMode = CommitMode.STORE


@dataclass(frozen=True)
class MapStage:
    """Pointwise / per-tile region launch with no cross-tile reduction."""

    name: str
    region: str
    axes: tuple[ScheduledAxis, ...]
    direction: str = "forward"
    scope_name: str = "project_owner"
    context_tiles: tuple[tuple[str, Any], ...] = ()
    reads_carrier: bool = False
    outputs: tuple[StageOutput, ...] = ()
    tiled_stage: TiledStage | None = None

    @property
    def kind(self) -> StageKind:
        return StageKind.MAP


@dataclass(frozen=True)
class FoldStage:
    """Reduction of materialized partial carriers along a partitioned fold axis."""

    name: str
    region: str
    batch_axes: tuple[ScheduledAxis, ...]
    fold_axis: ScheduledAxis
    partitions: Any
    direction: str = "forward"

    def __post_init__(self) -> None:
        _positive(self.partitions, "fold stage partitions")

    @property
    def kind(self) -> StageKind:
        return StageKind.FOLD


@dataclass(frozen=True)
class ScanStage:
    """Exclusive prefix/suffix scan across materialized partial carriers."""

    name: str
    region: str
    batch_axes: tuple[ScheduledAxis, ...]
    fold_axis: ScheduledAxis
    partitions: Any
    save_checkpoints: bool = True
    direction: str = "forward"
    reverse: bool = False

    def __post_init__(self) -> None:
        _positive(self.partitions, "scan stage partitions")

    @property
    def kind(self) -> StageKind:
        return StageKind.SCAN


@dataclass(frozen=True)
class MapFoldStage:
    """Fused map + fold over a fold axis (forward carrier or prefix-free backward)."""

    name: str
    region: str
    batch_axes: tuple[ScheduledAxis, ...]
    fold_axis: ScheduledAxis
    mode: FoldMode = FoldMode.ONLINE
    partitions: Any = 1
    partitioned: bool = False
    epilogue_region: str | None = None
    save_carrier: bool = False
    direction: str = "forward"
    outputs: tuple[StageOutput, ...] = ()
    tiled_stage: TiledStage | None = None
    inner_tiles: tuple[tuple[str, Any], ...] = ()

    def __post_init__(self) -> None:
        _positive(self.partitions, "map-fold partitions")

    @property
    def kind(self) -> StageKind:
        return StageKind.MAP_FOLD


@dataclass(frozen=True)
class MapScanStage:
    """Fused map + exclusive prefix carrier scan + additive gradient accumulation."""

    name: str
    region: str
    batch_axes: tuple[ScheduledAxis, ...]
    scan_axis: ScheduledAxis
    partitions: Any = 1
    direction: str = "backward"
    outputs: tuple[StageOutput, ...] = ()
    tiled_stage: TiledStage | None = None
    inner_tiles: tuple[tuple[str, Any], ...] = ()

    def __post_init__(self) -> None:
        _positive(self.partitions, "map-scan partitions")

    @property
    def kind(self) -> StageKind:
        return StageKind.MAP_SCAN


@dataclass(frozen=True)
class ChunkedFrontierStage:
    """Two-stage chunked-frontier backward inside a serial outer-chunk loop."""

    name: str
    region: str
    chunk_axes: tuple[ScheduledAxis, ...]
    outer_tiles: tuple[tuple[str, Any], ...]
    inner_tiles: tuple[tuple[str, Any], ...]
    direction: str = "backward"
    tiled_stages: tuple[TiledStage, ...] = ()

    @property
    def kind(self) -> StageKind:
        return StageKind.CHUNKED_FRONTIER


type PrimitiveStage = (
    MapStage | FoldStage | MapFoldStage | ScanStage | MapScanStage | ChunkedFrontierStage
)


@dataclass(frozen=True)
class PrimitivePlan:
    """Complete execution DAG in canonical 5-primitive stage form."""

    stages: tuple[PrimitiveStage, ...]
    sizes: tuple[tuple[str, Any], ...]
    buffers: tuple[TiledBuffer, ...] = ()
    dependencies: tuple[StageDependency, ...] = ()
    convention: str = "IR-derived primitive execution"

    @property
    def forward_stages(self) -> tuple[PrimitiveStage, ...]:
        return tuple(s for s in self.stages if s.direction == "forward")

    @property
    def backward_stages(self) -> tuple[PrimitiveStage, ...]:
        return tuple(s for s in self.stages if s.direction == "backward")

    @property
    def gradient_stage(self) -> TiledStage | None:
        for stage in reversed(self.stages):
            if stage.direction == "backward" and isinstance(
                stage, (MapFoldStage, MapScanStage)
            ):
                return stage.tiled_stage
        return None


def lower_backward_primitive(
    backward_program: ScheduledBackwardProgram,
) -> MapFoldStage | MapScanStage:
    """Lower a ScheduledBackwardProgram into a canonical MapFoldStage or MapScanStage."""
    tiled = lower_backward_stage(backward_program)
    outputs = tuple(
        StageOutput(
            gradient.input_name,
            gradient.axes,
            gradient.dtype,
            gradient.lifetime,
            gradient.commit_mode,
        )
        for gradient in backward_program.gradients
    )
    if backward_program.threads_prefix:
        return MapScanStage(
            name="map_finalize_map_vjp",
            region=backward_program.region,
            batch_axes=backward_program.program_axes,
            scan_axis=backward_program.loop_axis,
            partitions=backward_program.loop_programs,
            direction="backward",
            outputs=outputs,
            tiled_stage=tiled,
        )
    return MapFoldStage(
        name="map_finalize_map_vjp",
        region=backward_program.region,
        batch_axes=backward_program.program_axes,
        fold_axis=backward_program.loop_axis,
        mode=FoldMode.ONLINE,
        partitions=backward_program.loop_programs,
        direction="backward",
        outputs=outputs,
        tiled_stage=tiled,
    )


def build_standard_primitive_plan(
    program: FoldProgram,
    sizes: dict[str, int],
    *,
    family: str,
    forward_tiles: dict[str, int],
    partitions: int = 1,
    fuse_epilogue: bool = False,
    backward: bool = False,
    embed_tiles: dict[str, int] | None = None,
    embed_tiled_stage: TiledStage | None = None,
    backward_program: ScheduledBackwardProgram | None = None,
    forward_tiled_stage: TiledStage | None = None,
    buffers: tuple[TiledBuffer, ...] = (),
    dependencies: tuple[StageDependency, ...] = (),
    convention: str = "IR-derived primitive execution",
) -> PrimitivePlan:
    """Construct a canonical PrimitivePlan for standard forward/backward families."""
    fold_name = program.spec.fold_axes[0]
    batch_axes = tuple(
        ScheduledAxis(
            a, min(forward_tiles.get(a, sizes[a]), sizes[a]), sizes[a]
        )
        for a in program.spec.batch_axes
    )
    fold_tile = min(forward_tiles.get(fold_name, sizes[fold_name]), sizes[fold_name])
    fold_axis = ScheduledAxis(fold_name, fold_tile, sizes[fold_name])

    is_partitioned = family in {"partial_fold", "partial_scan_checkpoints"}
    if family == "full":
        mode = FoldMode.FULL
        region = "map_fold"
    elif family == "fused_tree":
        mode = FoldMode.INTRA_TREE
        region = "map_fold"
    else:
        mode = FoldMode.ONLINE
        region = "map_fold_combine"

    stages: list[PrimitiveStage] = []
    epilogue = "project_output" if (fuse_epilogue and not is_partitioned) else None
    stage_name = "map_fold_online" if epilogue is not None else "map_fold"
    stages.append(
        MapFoldStage(
            name=stage_name,
            region=region,
            batch_axes=batch_axes,
            fold_axis=fold_axis,
            mode=mode,
            partitions=partitions if is_partitioned else 1,
            partitioned=is_partitioned,
            epilogue_region=epilogue,
            save_carrier=(backward and not is_partitioned) or epilogue is None,
            direction="forward",
            tiled_stage=forward_tiled_stage,
        )
    )
    if family == "partial_fold":
        stages.append(
            FoldStage(
                name="combine_partials",
                region="execution_combine",
                batch_axes=batch_axes,
                fold_axis=fold_axis,
                partitions=partitions,
            )
        )
    elif family == "partial_scan_checkpoints":
        stages.append(
            ScanStage(
                name="scan_partials",
                region="execution_combine",
                batch_axes=batch_axes,
                fold_axis=fold_axis,
                partitions=partitions,
                save_checkpoints=backward,
            )
        )
    if epilogue is None:
        context_tiles = tuple(
            (a, min(forward_tiles.get(a, sizes[a]), sizes[a]))
            for a in (*program.spec.batch_axes, fold_name)
        )
        stages.append(
            MapStage(
                name="project_output",
                region="project_output",
                axes=batch_axes,
                direction="forward",
                scope_name="project_owner",
                context_tiles=context_tiles,
                reads_carrier=True,
            )
        )

    if backward:
        if embed_tiled_stage is not None:
            e_axes = embed_tiled_stage.parallel_axes
            stages.append(
                MapStage(
                    name="embed_output_vjp",
                    region="embed_output_vjp",
                    axes=e_axes,
                    direction="backward",
                    scope_name="embed_owner",
                    tiled_stage=embed_tiled_stage,
                )
            )
        else:
            e_tiles = embed_tiles or {a: sizes[a] for a in program.spec.batch_axes}
            e_axes = tuple(
                ScheduledAxis(
                    a, min(e_tiles.get(a, sizes[a]), sizes[a]), sizes[a]
                )
                for a in program.spec.batch_axes
            )
            stages.append(
                MapStage(
                    name="embed_output_vjp",
                    region="embed_output_vjp",
                    axes=e_axes,
                    direction="backward",
                    scope_name="embed_owner",
                )
            )
        if backward_program is None:
            raise ValueError("backward PrimitivePlan requires a ScheduledBackwardProgram")
        stages.append(lower_backward_primitive(backward_program))

    return PrimitivePlan(
        stages=tuple(stages),
        sizes=tuple(sorted(sizes.items())),
        buffers=buffers,
        dependencies=dependencies,
        convention=convention,
    )


__all__ = [
    "ChunkedFrontierStage",
    "FoldMode",
    "FoldStage",
    "MapFoldStage",
    "MapScanStage",
    "MapStage",
    "PrimitivePlan",
    "PrimitiveStage",
    "ScanStage",
    "StageKind",
    "StageOutput",
    "build_standard_primitive_plan",
    "lower_backward_primitive",
]
