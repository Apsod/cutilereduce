"""Backend-independent facts derived from named-axis tensor regions."""

from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Mapping
from typing import Any

from cutilereduce.core import symbolic as sym
from .core import ContractionAxes, ContractionPrecision, TensorNode, TensorRegion
from .cost import DTYPE_BYTES, RegionCost, analyze_region, elements


def axis_extents(axes, values=None):
    return {axis: sym.Symbol(axis) for axis in axes} | dict(values or {})


@dataclass(frozen=True)
class ValueFacts:
    node_id: int
    axes: tuple[str, ...]
    dtype: str
    sources: tuple[str, ...] = ()

    def numel(self, extents: Mapping[str, Any] | None = None):
        return elements(self.axes, axis_extents(self.axes, extents))

    def nbytes(self, extents: Mapping[str, Any] | None = None):
        return DTYPE_BYTES[self.dtype] * self.numel(extents)

    def depends_on(self, axes):
        """Named-axis dependence, not a claim about numeric variation."""
        return bool(set(self.axes) & set(axes))


@dataclass(frozen=True)
class ContractionFacts:
    node_id: int
    operands: tuple[int, int]
    axes: ContractionAxes
    dtype: str
    precision: ContractionPrecision | None = None
    accumulated: bool = False

    def dimensions(self, extents=None):
        """Logical B/M/N/K cardinalities; no physical flattening is prescribed."""
        all_axes = (*self.axes.batch, *self.axes.lhs_free, *self.axes.rhs_free, *self.axes.reduce)
        sizes = axis_extents(all_axes, extents)
        return dict(zip(("B", "M", "N", "K"),
                        (elements(axes, sizes) for axes in
                         (self.axes.batch, self.axes.lhs_free, self.axes.rhs_free, self.axes.reduce)), strict=True))

    def flops(self, extents=None):
        dimensions = self.dimensions(extents)
        return 2 * dimensions["B"] * dimensions["M"] * dimensions["N"] * dimensions["K"]


@dataclass(frozen=True)
class RegionFacts:
    axes: tuple[str, ...]
    values: tuple[ValueFacts, ...]
    arguments: tuple[tuple[str, ValueFacts], ...]
    results: tuple[tuple[str, ValueFacts], ...]
    contractions: tuple[ContractionFacts, ...]
    cost: RegionCost

    def argument(self, name):
        return dict(self.arguments)[name]

    def result(self, name):
        return dict(self.results)[name]


def analyze_region_facts(region: TensorRegion) -> RegionFacts:
    """Infer dependencies and contraction roles once, before target selection.

    Sources are transitive formal-argument dependencies. Axes retain the IR's
    declared shape/dependence, including logical indices and lazy broadcasting.
    This neither materializes values nor chooses layouts or execution scopes.
    """
    argument_names = {node_id: name for name, node_id in region.arguments}
    source_sets: dict[int, set[str]] = {}
    values = []
    contractions = []
    for node in region.nodes:
        sources = ({argument_names[node.id]} if node.id in argument_names else
                   set().union(*(source_sets[i] for i in node.inputs)))
        source_sets[node.id] = sources
        values.append(ValueFacts(node.id, node.axes, node.dtype,
                                 tuple(name for name, _ in region.arguments if name in sources)))
        if node.op in {"contract", "contract_accumulate"}:
            partition = node.attribute("contraction_axes")
            if not isinstance(partition, ContractionAxes):
                raise TypeError("contraction has invalid named-axis metadata")
            contractions.append(ContractionFacts(
                node.id, (node.inputs[0], node.inputs[1]), partition, node.dtype,
                dict(node.attributes).get("precision"), node.op == "contract_accumulate",
            ))
    return RegionFacts(region.axes, tuple(values),
                       tuple((name, values[i]) for name, i in region.arguments),
                       tuple((name, values[i]) for name, i in region.results),
                       tuple(contractions), analyze_region(region))


_ZERO_PRESERVING_OPS = frozenset(
    {"argument", "cast", "neg", "abs", "multiply", "stop_gradient", "zero"}
)


@dataclass(frozen=True)
class InnerReductionSite:
    """One contraction or reduction node eliminating one or more tiled inner axes."""

    node_id: int
    k_axes: tuple[str, ...]
    body_nodes: tuple[int, ...]
    tiled_arg_ids: tuple[int, ...]
    requires_tail_mask: bool


@dataclass(frozen=True)
class InnerOutputGroup:
    """One Phase-2 serial output loop over a shared tuple of tiled inner axes."""

    out_axes: tuple[str, ...]
    body_nodes: tuple[int, ...]
    tiled_arg_ids: tuple[int, ...]
    results: tuple[tuple[str, int], ...]


@dataclass(frozen=True)
class InnerAxisPlan:
    """Target-neutral two-phase decomposition of a TensorRegion for tiled inner axes."""

    tiled_axes: tuple[str, ...]
    roles: tuple[tuple[str, str], ...]
    tiled_arguments: tuple[str, ...]
    phase1_nodes: tuple[int, ...]
    reduction_sites: tuple[tuple[int, InnerReductionSite], ...]
    phase1_results: tuple[tuple[str, int], ...]
    phase2_groups: tuple[InnerOutputGroup, ...]

    def reduction_site_map(self) -> dict[int, InnerReductionSite]:
        return dict(self.reduction_sites)


def _node_reduced_axes(node) -> tuple[str, ...]:
    if node.op in {"contract", "contract_accumulate"}:
        partition = node.attribute("contraction_axes")
        if isinstance(partition, ContractionAxes):
            return partition.reduce
    if node.op in {"reduce_sum", "reduce_max"}:
        over = node.attribute("over")
        if over is not None:
            return tuple(over)
    return ()


def build_inner_axis_plan(
    region: TensorRegion,
    tiled_inner_axes: tuple[str, ...],
    *,
    global_arguments: frozenset[str] | None = None,
) -> InnerAxisPlan:
    """Decompose ``region`` into Phase-1 K-loops + frontier and Phase-2 output loops.

    Raises ``ValueError`` if any requested axis cannot be safely tiled via
    Phase-1 contraction/reduction K-tiling and Strategy-1 Phase-2 output streaming.
    """
    tiled = tuple(dict.fromkeys(a for a in tiled_inner_axes if a in region.axes))
    tiled_set = set(tiled)
    arg_name_by_id = {node_id: name for name, node_id in region.arguments}
    if not tiled:
        return InnerAxisPlan(
            tiled_axes=(),
            roles=(),
            tiled_arguments=(),
            phase1_nodes=tuple(
                node.id for node in region.nodes if node.id not in arg_name_by_id
            ),
            reduction_sites=(),
            phase1_results=region.results,
            phase2_groups=(),
        )

    for node_id, arg_name in arg_name_by_id.items():
        node = region.nodes[node_id]
        if set(node.axes) & tiled_set:
            if global_arguments is not None and arg_name not in global_arguments:
                raise ValueError(
                    f"cannot inner-tile axis carried by non-global argument {arg_name!r}"
                )

    def tiled_axes_of(node_id: int) -> tuple[str, ...]:
        return tuple(a for a in region.nodes[node_id].axes if a in tiled_set)

    # Reject unsupported ops touching tiled inner axes.
    for node in region.nodes:
        if node.op == "axis_index" and node.attribute("axis") in tiled_set:
            raise ValueError(
                f"cannot inner-tile axis {node.attribute('axis')!r} used by axis_index"
            )
        if (
            node.op.startswith(("associative_", "scan_"))
            and (
                set(node.axes) & tiled_set
                or any(set(region.nodes[i].axes) & tiled_set for i in node.inputs)
            )
        ):
            raise ValueError(
                f"cannot inner-tile axis participating in {node.op!r}"
            )

    # Phase 1: identify frontier (inner-axis-free) nodes and reduction sites.
    frontier_set = {
        node.id for node in region.nodes if not tiled_axes_of(node.id)
    }
    reduction_sites: list[tuple[int, InnerReductionSite]] = []
    reduced_axes_seen: set[str] = set()
    used_tiled_args: list[str] = []

    for node in region.nodes:
        if node.id not in frontier_set or node.id in arg_name_by_id:
            continue
        k_axes = tuple(a for a in _node_reduced_axes(node) if a in tiled_set)
        input_tiled = {
            a for inp in node.inputs for a in tiled_axes_of(inp)
        }
        if not input_tiled:
            continue
        if not k_axes or input_tiled - set(k_axes):
            raise ValueError(
                f"op {node.op!r} consumes tiled inner axes {sorted(input_tiled)} without reducing them"
            )
        # Backward slice of inner-axis-dependent producers feeding this reduction.
        slice_nodes: set[int] = set()
        slice_args: set[int] = set()
        stack = [inp for inp in node.inputs if tiled_axes_of(inp)]
        while stack:
            cur = stack.pop()
            if cur in arg_name_by_id:
                slice_args.add(cur)
                continue
            if cur in frontier_set or cur in slice_nodes:
                continue
            cur_node = region.nodes[cur]
            cur_tiled = set(tiled_axes_of(cur))
            if cur_tiled - set(k_axes):
                raise ValueError(
                    f"reduction producer {cur_node.op!r} introduces extra tiled inner axes"
                )
            if set(_node_reduced_axes(cur_node)) & tiled_set:
                raise ValueError(
                    f"nested inner-axis reduction inside {node.op!r} is unsupported"
                )
            slice_nodes.add(cur)
            for inp in cur_node.inputs:
                if inp not in frontier_set:
                    stack.append(inp)
        ordered_body = tuple(sorted(slice_nodes))
        ordered_args = tuple(sorted(slice_args))
        requires_tail_mask = (
            node.op == "reduce_max"
            or any(
                region.nodes[nid].op not in _ZERO_PRESERVING_OPS
                for nid in ordered_body
            )
        )
        reduction_sites.append(
            (
                node.id,
                InnerReductionSite(
                    node_id=node.id,
                    k_axes=k_axes,
                    body_nodes=ordered_body,
                    tiled_arg_ids=ordered_args,
                    requires_tail_mask=requires_tail_mask,
                ),
            )
        )
        reduced_axes_seen.update(k_axes)
        for aid in ordered_args:
            name = arg_name_by_id[aid]
            if name not in used_tiled_args:
                used_tiled_args.append(name)

    phase1_nodes = tuple(
        node.id
        for node in region.nodes
        if node.id in frontier_set and node.id not in arg_name_by_id
    )

    # Phase 2: group results that retain tiled inner axes by their out_axes tuple.
    phase1_results: list[tuple[str, int]] = []
    grouped_results: dict[tuple[str, ...], list[tuple[str, int]]] = {}
    output_axes_seen: set[str] = set()
    for res_name, node_id in region.results:
        out_axes = tiled_axes_of(node_id)
        if not out_axes:
            phase1_results.append((res_name, node_id))
        else:
            grouped_results.setdefault(out_axes, []).append((res_name, node_id))
            output_axes_seen.update(out_axes)

    phase2_groups: list[InnerOutputGroup] = []
    for out_axes, group_res in grouped_results.items():
        out_set = set(out_axes)
        slice_nodes: set[int] = set()
        slice_args: set[int] = set()
        stack = [nid for _, nid in group_res]
        while stack:
            cur = stack.pop()
            if cur in arg_name_by_id:
                if tiled_axes_of(cur):
                    if set(tiled_axes_of(cur)) - out_set:
                        raise ValueError(
                            f"Phase-2 output group {out_axes} depends on incompatible tiled argument {arg_name_by_id[cur]!r}"
                        )
                    slice_args.add(cur)
                continue
            if cur in frontier_set or cur in slice_nodes:
                continue
            cur_node = region.nodes[cur]
            cur_tiled = set(tiled_axes_of(cur))
            if cur_tiled - out_set:
                raise ValueError(
                    f"Phase-2 node {cur_node.op!r} introduces tiled axes outside {out_axes}"
                )
            if set(_node_reduced_axes(cur_node)) & tiled_set:
                raise ValueError(
                    f"Phase-2 node {cur_node.op!r} cannot reduce over tiled inner axes"
                )
            slice_nodes.add(cur)
            for inp in cur_node.inputs:
                if inp not in frontier_set:
                    stack.append(inp)
        ordered_body = tuple(sorted(slice_nodes))
        ordered_args = tuple(sorted(slice_args))
        for aid in ordered_args:
            name = arg_name_by_id[aid]
            if name not in used_tiled_args:
                used_tiled_args.append(name)
        phase2_groups.append(
            InnerOutputGroup(
                out_axes=out_axes,
                body_nodes=ordered_body,
                tiled_arg_ids=ordered_args,
                results=tuple(group_res),
            )
        )

    roles: list[tuple[str, str]] = []
    for axis in tiled:
        in_red = axis in reduced_axes_seen
        in_out = axis in output_axes_seen
        if in_red and in_out:
            roles.append((axis, "reduce_and_free"))
        elif in_red:
            roles.append((axis, "reduce_only"))
        elif in_out:
            roles.append((axis, "free_only"))
        else:
            roles.append((axis, "unused"))

    return InnerAxisPlan(
        tiled_axes=tiled,
        roles=tuple(roles),
        tiled_arguments=tuple(used_tiled_args),
        phase1_nodes=phase1_nodes,
        reduction_sites=tuple(reduction_sites),
        phase1_results=tuple(phase1_results),
        phase2_groups=tuple(phase2_groups),
    )


def inner_axis_roles(
    region: TensorRegion,
    inner_axes: tuple[str, ...],
    *,
    global_arguments: frozenset[str] | None = None,
) -> dict[str, str]:
    """Classify each inner axis in ``region`` as reduce_only, reduce_and_free, free_only, unused, or unsupported."""
    roles: dict[str, str] = {}
    for axis in inner_axes:
        if axis not in region.axes:
            roles[axis] = "unused"
            continue
        try:
            plan = build_inner_axis_plan(
                region, (axis,), global_arguments=global_arguments
            )
            roles[axis] = dict(plan.roles).get(axis, "unused")
        except ValueError:
            roles[axis] = "unsupported"
    return roles


_INLINE_FRONTIER_OPS = frozenset({"constant", "zero", "full"})
_LINEAR_POST_REDUCTION_OPS = frozenset({"cast", "neg", "add", "subtract", "stop_gradient"})


@dataclass(frozen=True)
class FrontierValue:
    """One inner-axis-free Phase-1 intermediate materialized into chunk scratch."""

    node_id: int
    axes: tuple[str, ...]
    ir_dtype: str
    storage_dtype: str


@dataclass(frozen=True)
class Stage2OutputGroup:
    """One atomic-free Stage-2 kernel group sharing grid and K-reduction outer axes."""

    name: str
    grid_outer_axes: tuple[str, ...]
    grid_inner_axes: tuple[str, ...]
    k_outer_axes: tuple[str, ...]
    body_nodes: tuple[int, ...]
    frontier_ids: tuple[int, ...]
    untiled_arg_ids: tuple[int, ...]
    tiled_arg_ids: tuple[int, ...]
    results: tuple[tuple[str, int], ...]
    index_node_ids: tuple[int, ...]
    uses_domain_valid: bool

    def as_inner_output_group(self) -> InnerOutputGroup:
        return InnerOutputGroup(
            out_axes=self.grid_inner_axes,
            body_nodes=self.body_nodes,
            tiled_arg_ids=self.tiled_arg_ids,
            results=self.results,
        )


@dataclass(frozen=True)
class ChunkedFrontierPlan:
    """Target-neutral 2-stage chunked-frontier decomposition of a backward region."""

    inner_plan: InnerAxisPlan
    outer_axes: tuple[str, ...]
    frontier_values: tuple[FrontierValue, ...]
    stage1_results: tuple[tuple[str, int], ...]
    stage2_groups: tuple[Stage2OutputGroup, ...]

    def frontier_by_id(self) -> dict[int, FrontierValue]:
        return {fv.node_id: fv for fv in self.frontier_values}


def _verify_additive_over_k(
    region: TensorRegion,
    body_nodes: tuple[int, ...],
    k_outer_axes: tuple[str, ...],
) -> None:
    """Verify that reductions over ``k_outer_axes`` remain additive across chunks."""
    if not k_outer_axes:
        return
    k_set = set(k_outer_axes)
    # Track which body nodes are linear sums over k_outer_axes (already reduced).
    reduced_linear: set[int] = set()
    for nid in body_nodes:
        node = region.nodes[nid]
        node_red = set(_node_reduced_axes(node)) & k_set
        inp_reduced = [inp for inp in node.inputs if inp in reduced_linear]
        if node_red:
            if node.op not in {"contract", "contract_accumulate", "reduce_sum"}:
                raise ValueError(
                    f"non-additive reduction {node.op!r} over chunked K axes {sorted(node_red)}"
                )
            if inp_reduced:
                raise ValueError(
                    f"nested reduction {node.op!r} over already-reduced chunked K axes"
                )
            reduced_linear.add(nid)
            continue
        if not inp_reduced:
            continue
        if node.op in _LINEAR_POST_REDUCTION_OPS:
            reduced_linear.add(nid)
        elif node.op == "multiply" and len(node.inputs) == 2:
            # Linear iff at most one operand is a reduced sum and the other does not depend on k_set.
            if len(inp_reduced) == 1:
                other = node.inputs[1] if node.inputs[0] == inp_reduced[0] else node.inputs[0]
                if not (set(region.nodes[other].axes) & k_set):
                    reduced_linear.add(nid)
                    continue
            raise ValueError(
                "nonlinear multiply above chunked K reduction cannot accumulate across chunks"
            )
        else:
            raise ValueError(
                f"nonlinear op {node.op!r} above chunked K reduction cannot accumulate across chunks"
            )


def build_chunked_frontier_plan(
    region: TensorRegion,
    outer_axes: tuple[str, ...],
    tiled_inner_axes: tuple[str, ...],
    *,
    global_arguments: frozenset[str] | None = None,
) -> ChunkedFrontierPlan:
    """Decompose a backward region into Stage-1 frontier materialization and atomic-free Stage-2 groups.

    Raises ``ValueError`` if the region cannot be safely executed as a 2-stage
    chunked-frontier schedule.
    """
    inner_plan = build_inner_axis_plan(
        region, tiled_inner_axes, global_arguments=global_arguments
    )
    if not inner_plan.tiled_axes or not inner_plan.phase2_groups:
        raise ValueError(
            "chunked-frontier backward requires at least one tiled inner output group"
        )
    outer_set = set(outer_axes)
    tiled_set = set(inner_plan.tiled_axes)
    arg_ids = {node_id for _, node_id in region.arguments}
    frontier_set = {
        node.id
        for node in region.nodes
        if not (set(node.axes) & tiled_set)
    }

    # Ensure Stage-1-only results (if any) do not drop outer axes (which would need atomics).
    for res_name, res_nid in inner_plan.phase1_results:
        if not res_name.startswith("partial_grad_input."):
            raise ValueError(
                f"chunked-frontier does not support non-gradient Stage-1 result {res_name!r}"
            )
        missing_outer = outer_set - set(region.nodes[res_nid].axes)
        if missing_outer:
            raise ValueError(
                f"Stage-1 result {res_name!r} reduces outer axes {sorted(missing_outer)}"
            )

    # Split Phase-2 results by (grid_outer_axes, grid_inner_axes).
    grouped: dict[tuple[tuple[str, ...], tuple[str, ...]], list[tuple[str, int]]] = {}
    for group in inner_plan.phase2_groups:
        for res_name, res_nid in group.results:
            res_axes = region.nodes[res_nid].axes
            grid_outer = tuple(a for a in outer_axes if a in res_axes)
            key = (grid_outer, group.out_axes)
            grouped.setdefault(key, []).append((res_name, res_nid))

    stage2_groups: list[Stage2OutputGroup] = []
    all_frontier_ids: list[int] = []
    frontier_consumers: dict[int, list[int]] = {}

    for g_idx, ((grid_outer, grid_inner), res_list) in enumerate(grouped.items()):
        k_outer = tuple(a for a in outer_axes if a not in grid_outer)
        slice_nodes: set[int] = set()
        tiled_args: set[int] = set()
        untiled_args: set[int] = set()
        frontier_ids: list[int] = []
        index_ids: list[int] = []
        uses_domain_valid = False

        stack = [nid for _, nid in res_list]
        while stack:
            cur = stack.pop()
            if cur in arg_ids:
                if set(region.nodes[cur].axes) & tiled_set:
                    tiled_args.add(cur)
                else:
                    untiled_args.add(cur)
                continue
            cur_node = region.nodes[cur]
            if cur in frontier_set:
                if cur_node.op in _INLINE_FRONTIER_OPS:
                    if cur not in slice_nodes:
                        slice_nodes.add(cur)
                elif cur_node.op == "axis_index":
                    if cur not in index_ids:
                        index_ids.append(cur)
                elif cur_node.op == "domain_valid":
                    uses_domain_valid = True
                else:
                    if cur not in frontier_ids:
                        frontier_ids.append(cur)
                continue
            if cur in slice_nodes:
                continue
            slice_nodes.add(cur)
            for inp in cur_node.inputs:
                stack.append(inp)

        ordered_body = tuple(sorted(slice_nodes))
        _verify_additive_over_k(region, ordered_body, k_outer)

        # Record consumers of each frontier node for storage_dtype narrowing.
        frontier_id_set = set(frontier_ids)
        for nid in ordered_body:
            node = region.nodes[nid]
            for inp in node.inputs:
                if inp in frontier_id_set:
                    frontier_consumers.setdefault(inp, []).append(nid)
        for _, res_nid in res_list:
            if res_nid in frontier_id_set:
                frontier_consumers.setdefault(res_nid, []).append(-1)

        for fid in frontier_ids:
            if fid not in all_frontier_ids:
                all_frontier_ids.append(fid)

        stage2_groups.append(
            Stage2OutputGroup(
                name=f"map_finalize_stage2_{g_idx}",
                grid_outer_axes=grid_outer,
                grid_inner_axes=grid_inner,
                k_outer_axes=k_outer,
                body_nodes=ordered_body,
                frontier_ids=tuple(frontier_ids),
                untiled_arg_ids=tuple(sorted(untiled_args)),
                tiled_arg_ids=tuple(sorted(tiled_args)),
                results=tuple(res_list),
                index_node_ids=tuple(sorted(index_ids)),
                uses_domain_valid=uses_domain_valid,
            )
        )

    if not all_frontier_ids:
        raise ValueError(
            "chunked-frontier backward requires at least one materialized frontier value"
        )

    frontier_values: list[FrontierValue] = []
    for fid in sorted(all_frontier_ids):
        fnode = region.nodes[fid]
        if not (set(fnode.axes) & outer_set):
            raise ValueError(
                f"frontier node {fid} ({fnode.op}) has no outer axes to chunk"
            )
        ir_dtype = fnode.dtype
        # Automatically narrow storage_dtype iff every Phase-2 consumer narrows
        # this frontier value to the exact same smaller operand/cast dtype.
        consumer_dtypes: set[str] = set()
        for cid in frontier_consumers.get(fid, ()):
            if cid < 0:
                consumer_dtypes.add(ir_dtype)
                continue
            cnode = region.nodes[cid]
            if (
                cnode.op in {"contract", "contract_accumulate"}
                and fid in cnode.inputs[:2]
            ):
                precision = dict(cnode.attributes).get("precision")
                if (
                    isinstance(precision, ContractionPrecision)
                    and precision.operand_dtype is not None
                ):
                    consumer_dtypes.add(precision.operand_dtype)
                else:
                    consumer_dtypes.add(ir_dtype)
            elif cnode.op == "cast" and len(cnode.inputs) == 1 and cnode.inputs[0] == fid:
                consumer_dtypes.add(cnode.dtype)
            else:
                consumer_dtypes.add(ir_dtype)
        storage_dtype = ir_dtype
        if len(consumer_dtypes) == 1:
            candidate_dtype = next(iter(consumer_dtypes))
            if DTYPE_BYTES.get(candidate_dtype, 99) < DTYPE_BYTES.get(ir_dtype, 0):
                storage_dtype = candidate_dtype
        frontier_values.append(
            FrontierValue(
                node_id=fid,
                axes=fnode.axes,
                ir_dtype=ir_dtype,
                storage_dtype=storage_dtype,
            )
        )

    return ChunkedFrontierPlan(
        inner_plan=inner_plan,
        outer_axes=outer_axes,
        frontier_values=tuple(frontier_values),
        stage1_results=inner_plan.phase1_results,
        stage2_groups=tuple(stage2_groups),
    )


def extract_chunked_frontier_subregions(
    region: TensorRegion,
    plan: ChunkedFrontierPlan,
) -> tuple[TensorRegion, dict[str, TensorRegion]]:
    """Build standalone ``(phase1_region, stage2_regions)`` views for analysis and reference execution."""
    arg_name_by_id = {node_id: name for name, node_id in region.arguments}
    frontier_by_id = plan.frontier_by_id()

    def _build_subregion(
        keep_ids: set[int],
        extra_arg_nodes: tuple[tuple[int, str, tuple[str, ...], str], ...],
        results: tuple[tuple[str, int], ...],
    ) -> TensorRegion:
        old_to_new: dict[int, int] = {}
        new_nodes: list[TensorNode] = []
        new_args: list[tuple[str, int]] = []
        extra_map = {oid: (name, axes, dtype) for oid, name, axes, dtype in extra_arg_nodes}
        ordered = sorted(keep_ids | set(extra_map))
        for oid in ordered:
            nid = len(new_nodes)
            old_to_new[oid] = nid
            if oid in extra_map:
                aname, aaxes, adtype = extra_map[oid]
                new_nodes.append(
                    TensorNode(nid, "argument", (), aaxes, adtype, (("name", aname),))
                )
                new_args.append((aname, nid))
            else:
                node = region.nodes[oid]
                if node.op == "argument":
                    new_nodes.append(
                        TensorNode(nid, "argument", (), node.axes, node.dtype, node.attributes)
                    )
                    new_args.append((arg_name_by_id[oid], nid))
                else:
                    new_nodes.append(
                        TensorNode(
                            nid,
                            node.op,
                            tuple(old_to_new[i] for i in node.inputs),
                            node.axes,
                            node.dtype,
                            node.attributes,
                        )
                    )
        new_results = tuple((rname, old_to_new[rid]) for rname, rid in results)
        used_axes = tuple(
            a
            for a in region.axes
            if any(a in n.axes for n in new_nodes)
            or any(n.op == "axis_index" and n.attribute("axis") == a for n in new_nodes)
        )
        return TensorRegion(used_axes, tuple(new_nodes), tuple(new_args), new_results)

    # Phase 1 subregion: backward slice of stage1_results + frontier_values.
    p1_results = (
        *plan.stage1_results,
        *((f"frontier.{fv.node_id}", fv.node_id) for fv in plan.frontier_values),
    )
    p1_keep: set[int] = set()
    stack = [rid for _, rid in p1_results]
    while stack:
        cur = stack.pop()
        if cur in p1_keep:
            continue
        p1_keep.add(cur)
        for inp in region.nodes[cur].inputs:
            if inp not in p1_keep:
                stack.append(inp)
    phase1_region = _build_subregion(p1_keep, (), p1_results)

    # Stage 2 subregions: one per Stage2OutputGroup.
    stage2_regions: dict[str, TensorRegion] = {}
    for group in plan.stage2_groups:
        s2_keep: set[int] = set(group.body_nodes) | set(group.untiled_arg_ids) | set(group.tiled_arg_ids) | set(group.index_node_ids)
        if group.uses_domain_valid:
            for node in region.nodes:
                if node.op == "domain_valid":
                    s2_keep.add(node.id)
        extra_frontier_args = tuple(
            (fid, f"frontier.{fid}", frontier_by_id[fid].axes, frontier_by_id[fid].storage_dtype)
            for fid in group.frontier_ids
        )
        stage2_regions[group.name] = _build_subregion(
            s2_keep, extra_frontier_args, group.results
        )

    return phase1_region, stage2_regions
