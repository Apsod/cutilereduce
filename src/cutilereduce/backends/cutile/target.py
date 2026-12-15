"""Explicit GPU hardware description, independent of discovery and cost policy."""

from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class CuTileTarget:
    architecture: str
    multiprocessor_count: int
    device_count: int = 1
    contraction_flops_per_second: float | None = None
    scalar_ops_per_second: float | None = None
    transcendental_ops_per_second: float | None = None
    bytes_per_second: float | None = None
    smem_per_sm: int | None = None
    max_programs_per_sm: int | None = None
    pipeline_efficiency: float = 0.85
    l2_bytes: int | None = None
    l2_bytes_per_second: float | None = None

    def __post_init__(self):
        if (
            not self.architecture
            or self.multiprocessor_count <= 0
            or self.device_count <= 0
        ):
            raise ValueError(
                "GPU target requires an architecture and positive resource counts"
            )
        if self.smem_per_sm is not None and self.smem_per_sm <= 0:
            raise ValueError("smem_per_sm must be positive")
        if self.max_programs_per_sm is not None and self.max_programs_per_sm <= 0:
            raise ValueError("max_programs_per_sm must be positive")
        if not math.isfinite(self.pipeline_efficiency) or not (
            0.0 <= self.pipeline_efficiency <= 1.0
        ):
            raise ValueError("pipeline_efficiency must lie in [0, 1]")
        if self.l2_bytes is not None and self.l2_bytes <= 0:
            raise ValueError("l2_bytes must be positive")
        if self.l2_bytes_per_second is not None and (
            not math.isfinite(self.l2_bytes_per_second)
            or self.l2_bytes_per_second <= 0
        ):
            raise ValueError("l2_bytes_per_second must be finite and positive")

    @classmethod
    def detect(
        cls,
        device_index: int = 0,
        *,
        contraction_flops_per_second: float | None = None,
        scalar_ops_per_second: float | None = None,
        transcendental_ops_per_second: float | None = None,
        bytes_per_second: float | None = None,
        pipeline_efficiency: float = 0.85,
        l2_bytes_per_second: float | None = None,
    ) -> CuTileTarget:
        """Explicitly probe one local CUDA device's static properties."""
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("CuTileTarget.detect requires a CUDA device")
        props = torch.cuda.get_device_properties(device_index)
        smem = getattr(props, "shared_memory_per_multiprocessor", None)
        max_blocks = getattr(props, "max_blocks_per_multi_processor", None)
        l2_size = getattr(props, "L2_cache_size", None)
        return cls(
            architecture=f"sm_{props.major}{props.minor}",
            multiprocessor_count=int(props.multi_processor_count),
            device_count=1,
            contraction_flops_per_second=contraction_flops_per_second,
            scalar_ops_per_second=scalar_ops_per_second,
            transcendental_ops_per_second=transcendental_ops_per_second,
            bytes_per_second=bytes_per_second,
            smem_per_sm=int(smem) if smem else None,
            max_programs_per_sm=int(max_blocks) if max_blocks else None,
            pipeline_efficiency=pipeline_efficiency,
            l2_bytes=int(l2_size) if l2_size else None,
            l2_bytes_per_second=l2_bytes_per_second,
        )
