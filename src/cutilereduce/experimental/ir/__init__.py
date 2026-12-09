"""Axis-aware tensor IR and symbolic expression builders."""

from .contraction import ContractionOperandView, ContractionPlan, plan_contraction
from .core import *  # noqa: F403
from .core import __all__ as _core_all
from .ops_api import *  # noqa: F403
from .ops_api import __all__ as _ops_all
from .passes import (
    CompoundIntervalGuard,
    IntervalEndpoint,
    IntervalGuard,
    TileMaskGuard,
    build_tile_mask_guard,
)
from .precision import PrecisionPolicy, apply_precision_policy
from .region_plan import (
    FusionGroup,
    RegionPlan,
    RegionPlanConfig,
    RegionStep,
    RowPipeline,
    plan_region,
)

__all__ = [
    *_core_all,
    *_ops_all,
    "CompoundIntervalGuard",
    "ContractionOperandView",
    "ContractionPlan",
    "FusionGroup",
    "IntervalEndpoint",
    "IntervalGuard",
    "PrecisionPolicy",
    "RegionPlan",
    "RegionPlanConfig",
    "RegionStep",
    "RowPipeline",
    "TileMaskGuard",
    "apply_precision_policy",
    "build_tile_mask_guard",
    "plan_contraction",
    "plan_region",
]
