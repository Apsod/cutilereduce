"""Axis-aware tensor IR and symbolic expression builders."""

from .contraction import ContractionOperandView, ContractionPlan, plan_contraction
from .core import *  # noqa: F403
from .core import __all__ as _core_all
from .facts import (
    ChunkedFrontierPlan,
    FrontierValue,
    InnerAxisPlan,
    InnerOutputGroup,
    InnerReductionSite,
    Stage2OutputGroup,
    build_chunked_frontier_plan,
    build_forward_chunked_frontier_plan,
    build_inner_axis_plan,
    extract_chunked_frontier_subregions,
    inner_axis_roles,
    slice_region_by_results,
)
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
    "ChunkedFrontierPlan",
    "CompoundIntervalGuard",
    "ContractionOperandView",
    "ContractionPlan",
    "FrontierValue",
    "FusionGroup",
    "InnerAxisPlan",
    "InnerOutputGroup",
    "InnerReductionSite",
    "IntervalEndpoint",
    "IntervalGuard",
    "PrecisionPolicy",
    "RegionPlan",
    "RegionPlanConfig",
    "RegionStep",
    "RowPipeline",
    "Stage2OutputGroup",
    "TileMaskGuard",
    "apply_precision_policy",
    "build_chunked_frontier_plan",
    "build_forward_chunked_frontier_plan",
    "build_inner_axis_plan",
    "build_tile_mask_guard",
    "extract_chunked_frontier_subregions",
    "inner_axis_roles",
    "plan_contraction",
    "plan_region",
    "slice_region_by_results",
]
