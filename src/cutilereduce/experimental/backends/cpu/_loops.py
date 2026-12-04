"""CPU-private recursive loop IR consumed by native C++ code emission."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any

from cutilereduce.experimental.planning.templates import (
    FoldTopology,
    Iteration,
    MapFoldRegion,
    Reference,
    RegionCall,
)


class CpuLoopKind(Enum):
    SERIAL = "serial"
    PARALLEL = "parallel"
    VECTORIZED = "vectorized"


class CpuStorage(Enum):
    PRIVATE = "private"
    THREAD_LOCAL = "thread_local"
    MATERIALIZED = "materialized"


@dataclass(frozen=True)
class CpuIteration:
    logical: Iteration
    extent: int
    grain: int
    count: int
    loop: CpuLoopKind


class CpuExpr:
    pass


@dataclass(frozen=True)
class CpuLeaf(CpuExpr):
    expression: MapFoldRegion | RegionCall | Reference


@dataclass(frozen=True)
class CpuLoop(CpuExpr):
    iteration: CpuIteration
    body: CpuExpr
    operation: str
    topology: FoldTopology | None = None
    reorder: bool = False


@dataclass(frozen=True)
class CpuBinding:
    name: str
    expression: CpuExpr
    storage: CpuStorage


@dataclass(frozen=True)
class CpuStage:
    name: str
    bindings: tuple[CpuBinding, ...]
    tile_sizes: tuple[tuple[str, int], ...] = ()
    scratch_bytes: int = 0


@dataclass(frozen=True)
class CpuScheduledPlan:
    source: Any
    sizes: tuple[tuple[str, int], ...]
    target: Any
    forward: tuple[CpuStage, ...]
    backward: tuple[CpuStage, ...]


__all__ = [
    "CpuBinding",
    "CpuExpr",
    "CpuIteration",
    "CpuLeaf",
    "CpuLoop",
    "CpuLoopKind",
    "CpuScheduledPlan",
    "CpuStage",
    "CpuStorage",
]
