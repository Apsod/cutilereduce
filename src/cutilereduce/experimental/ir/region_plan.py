"""Target-neutral intra-tile region planning: fusion groups, row pipelines, liveness, and buffer reuse.

Backends (CPU, CuTile, Triton, etc.) opt into the intra-tile transformations that
match their execution model via :class:`RegionPlanConfig` and lower the resulting
:class:`RegionPlan` to target code without duplicating fusion or liveness logic.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from cutilereduce.experimental.ir.core import ContractionAxes, TensorNode, TensorRegion
from cutilereduce.experimental.ir.passes import specialize_full_domain


SCALAR_UNARY_OPS: frozenset[str] = frozenset({
    "neg", "exp", "exp2", "log", "log2", "log1p", "expm1", "sqrt",
    "rsqrt", "abs", "sin", "cos", "tanh", "sigmoid", "stop_gradient",
})
SCALAR_BINARY_OPS: frozenset[str] = frozenset({
    "add", "subtract", "multiply", "divide", "minimum", "maximum",
})
CONSTANT_OPS: frozenset[str] = frozenset({
    "constant", "full", "zero", "domain_valid",
})
SELECT_OPS: frozenset[str] = frozenset({"where", "mask_identity"})
INT_DTYPES: frozenset[str] = frozenset({"int32", "int64"})
INT_OPS: frozenset[str] = frozenset({
    "axis_index", "constant", "full", "zero", "add", "subtract", "neg",
})
CHEAP_INLINE_OPS: frozenset[str] = (
    CONSTANT_OPS
    | {"axis_index", "add", "subtract", "multiply", "neg", "abs", "minimum", "maximum"}
    | SELECT_OPS
)


def is_scalar_op(node: TensorNode) -> bool:
    return (
        node.op in SCALAR_UNARY_OPS | SCALAR_BINARY_OPS | CONSTANT_OPS | SELECT_OPS | {"axis_index"}
        or node.op.startswith("compare_")
        or node.op in {"logical_and", "logical_or", "logical_not"}
    )


def is_cheap_op(node: TensorNode) -> bool:
    return (
        node.op in CHEAP_INLINE_OPS
        or node.op.startswith("compare_")
        or node.op in {"logical_and", "logical_or", "logical_not"}
    )


@dataclass(frozen=True)
class RegionPlanConfig:
    """Backend capability toggles controlling intra-tile planning passes."""

    specialize_full_domain: bool = False
    supported_dtypes: frozenset[str] = frozenset({"float32", "float64"})
    enable_combined_reductions: bool = True
    enable_cross_step_pointwise_merge: bool = True
    enable_row_pipelines: bool = True
    enable_buffer_reuse: bool = True
    max_inline_alu_ops: int = 8


@dataclass(frozen=True)
class FusionGroup:
    """One fused pointwise, reduction, or dot-product expression DAG."""

    root: int
    leaves: tuple[int, ...]
    inside: tuple[int, ...]
    axes: tuple[str, ...]
    reduce_axes: tuple[str, ...] = ()
    reduction: str | None = None
    dot: bool = False
    extra_roots: tuple[int, ...] = ()

    @property
    def roots(self) -> tuple[int, ...]:
        return (self.root, *self.extra_roots)


@dataclass(frozen=True)
class RegionStep:
    """One scheduled intra-tile execution step with explicit I/O and buffer reuse."""

    root: int
    kind: str
    inputs: tuple[int, ...]
    outputs: tuple[int, ...]
    inside: tuple[int, ...] = ()
    reused_from: int | None = None
    reused_map: tuple[tuple[int, int], ...] = ()


@dataclass(frozen=True)
class RowPipeline:
    """A contiguous chain of row-independent reduction/pointwise steps sharing an outer prefix."""

    root: int
    outer_axes: tuple[str, ...]
    substeps: tuple[RegionStep, ...]
    ephemeral_outputs: frozenset[int]
    inputs: tuple[int, ...]
    outputs: tuple[int, ...]


@dataclass(frozen=True)
class RegionPlan:
    """Target-neutral intra-tile execution and storage plan for one TensorRegion."""

    region: TensorRegion
    config: RegionPlanConfig
    steps: tuple[RegionStep, ...]
    groups: dict[int, FusionGroup]
    pipelines: dict[int, RowPipeline]
    combined_reductions: dict[int, int]
    required: frozenset[int]
    last_use: dict[int, int]
    protected: frozenset[int]
    reused_buffers: dict[int, int | None]
    reused_output_maps: dict[int, dict[int, int]]
    step_outputs: dict[int, tuple[int, ...]]


def _step_reduced_outer(
    step: RegionStep,
    groups: dict[int, FusionGroup],
    combined_reductions: dict[int, int],
) -> tuple[str, ...] | None:
    if step.kind == "reduction":
        group = groups[step.root]
        return group.axes[: -len(group.reduce_axes)]
    if step.root in combined_reductions:
        group = groups[step.root]
        return group.axes[:-1]
    return None


def _compatible_pipeline_substep(
    region: TensorRegion,
    step: RegionStep,
    outer_axes: tuple[str, ...],
    dtype: str,
    produced_axes: dict[int, tuple[str, ...]],
    groups: dict[int, FusionGroup],
    combined_reductions: dict[int, int],
) -> bool:
    if not outer_axes or step.kind not in {"reduction", "pointwise"}:
        return False
    group = groups[step.root]
    if region.nodes[step.root].dtype != dtype:
        return False
    if len(group.axes) < len(outer_axes) or group.axes[: len(outer_axes)] != outer_axes:
        return False
    step_inner = group.axes[len(outer_axes) :]
    if step.kind == "reduction" and group.reduce_axes != step_inner:
        return False
    if step.root in combined_reductions and len(step_inner) != 1:
        return False
    for leaf_id in group.leaves:
        leaf_axes = region.nodes[leaf_id].axes
        if set(leaf_axes) & set(step_inner) not in (set(), set(step_inner)):
            return False
        if leaf_id in produced_axes and produced_axes[leaf_id] not in {outer_axes, group.axes}:
            return False
    return True


def _build_row_pipelines(
    region: TensorRegion,
    steps: list[RegionStep],
    results: set[int],
    groups: dict[int, FusionGroup],
    combined_reductions: dict[int, int],
    pipelines: dict[int, RowPipeline],
) -> list[RegionStep]:
    result: list[RegionStep] = []
    idx = 0
    count = len(steps)
    while idx < count:
        step = steps[idx]
        cand_outer = _step_reduced_outer(step, groups, combined_reductions)
        if cand_outer is None and step.kind == "pointwise" and idx + 1 < count:
            g0 = groups[step.root]
            next_outer = _step_reduced_outer(steps[idx + 1], groups, combined_reductions)
            if next_outer is not None and g0.axes == next_outer:
                cand_outer = next_outer
        if cand_outer:
            dtype = region.nodes[step.root].dtype
            produced_axes: dict[int, tuple[str, ...]] = {}
            end = idx
            while end < count and _compatible_pipeline_substep(
                region, steps[end], cand_outer, dtype, produced_axes, groups, combined_reductions
            ):
                for oid in steps[end].outputs:
                    produced_axes[oid] = region.nodes[oid].axes
                end += 1
            run = tuple(steps[idx:end])
            if len(run) >= 2 and any(
                _step_reduced_outer(sub, groups, combined_reductions) is not None for sub in run
            ):
                seen_outputs: set[int] = set()
                seen_tiles: set[int] = set()
                connected = False
                for sub in run:
                    s_in = set(sub.inputs)
                    if s_in & seen_outputs or s_in & seen_tiles:
                        connected = True
                        break
                    seen_outputs.update(sub.outputs)
                    for inp in sub.inputs:
                        if len(region.nodes[inp].axes) > len(cand_outer):
                            seen_tiles.add(inp)
                if connected:
                    other_needed = results | {
                        inp
                        for k, other in enumerate(steps)
                        if not (idx <= k < end)
                        for inp in other.inputs
                    }
                    all_outputs = [oid for sub in run for oid in sub.outputs]
                    ephemeral = frozenset(
                        oid
                        for oid in all_outputs
                        if oid not in other_needed
                        and region.nodes[oid].axes == cand_outer
                    )
                    mat_outputs = tuple(oid for oid in all_outputs if oid not in ephemeral)
                    if mat_outputs:
                        ext_inputs = tuple(
                            sorted(
                                {inp for sub in run for inp in sub.inputs}
                                - set(all_outputs)
                            )
                        )
                        inside_union = tuple(
                            sorted({nid for sub in run for nid in sub.inside})
                        )
                        pipe_root = mat_outputs[0]
                        pipelines[pipe_root] = RowPipeline(
                            pipe_root,
                            cand_outer,
                            run,
                            ephemeral,
                            ext_inputs,
                            mat_outputs,
                        )
                        result.append(
                            RegionStep(
                                pipe_root,
                                "pipeline",
                                ext_inputs,
                                mat_outputs,
                                inside_union,
                            )
                        )
                        idx = end
                        continue
        result.append(step)
        idx += 1
    return result


def plan_region(
    region: TensorRegion,
    *,
    config: RegionPlanConfig = RegionPlanConfig(),
) -> RegionPlan:
    """Build a target-neutral intra-tile execution and storage plan for ``region``."""
    if config.specialize_full_domain:
        region = specialize_full_domain(region)
    results = {i for _, i in region.results}
    arguments = {i for _, i in region.arguments}
    users = Counter(i for n in region.nodes for i in n.inputs)
    groups: dict[int, FusionGroup] = {}
    pipelines: dict[int, RowPipeline] = {}
    supported_dtypes = config.supported_dtypes

    def _fusable_non_scalar(node: TensorNode) -> bool:
        if node.dtype not in supported_dtypes:
            return False
        if node.op in {"reduce_sum", "reduce_max"}:
            reduce_axes = tuple(node.attribute("over"))
            source = region.nodes[node.inputs[0]]
            return bool(reduce_axes) and source.axes[-len(reduce_axes) :] == reduce_axes
        if node.op == "contract":
            partition = dict(node.attributes).get("contraction_axes")
            return (
                isinstance(partition, ContractionAxes)
                and not partition.lhs_free
                and not partition.rhs_free
                and dict(node.attributes).get("precision") is None
                and bool(partition.reduce)
            )
        return False

    boundaries = set(arguments) | set(results)
    for node in region.nodes:
        if not is_scalar_op(node):
            boundaries.add(node.id)
            if not _fusable_non_scalar(node):
                # Operands of non-fused ops (e.g. GEMM / contract_accumulate /
                # scans) must be materialized, so they are fusion roots.
                boundaries.update(node.inputs)
        elif node.dtype not in (supported_dtypes | {"bool"}) and not (
            node.dtype in INT_DTYPES and node.op in INT_OPS
        ):
            boundaries.add(node.id)

    def _is_cheap_inline(node_id: int) -> bool:
        visited: set[int] = set()
        alu_ops = 0
        stack = [node_id]
        while stack:
            cur = stack.pop()
            if cur in visited or cur in boundaries:
                continue
            cn = region.nodes[cur]
            if not is_cheap_op(cn):
                return False
            visited.add(cur)
            if cn.op not in CONSTANT_OPS and cn.op != "axis_index":
                alu_ops += 1
                if alu_ops > config.max_inline_alu_ops:
                    return False
            stack.extend(cn.inputs)
        return True

    for node in region.nodes:
        if (
            node.id not in boundaries
            and users[node.id] > 1
            and node.dtype != "bool"
            and not _is_cheap_inline(node.id)
        ):
            boundaries.add(node.id)

    def _mark_fallback_inputs(node: TensorNode) -> None:
        for inp in node.inputs:
            in_node = region.nodes[inp]
            if in_node.op not in CONSTANT_OPS and in_node.dtype in supported_dtypes:
                boundaries.add(inp)

    for node in reversed(region.nodes):
        if node.id not in boundaries or node.id in arguments:
            continue
        if node.dtype not in supported_dtypes:
            _mark_fallback_inputs(node)
            continue
        reduction: str | None = None
        reduce_axes: tuple[str, ...] = ()
        axes = node.axes
        dot = False
        starts: tuple[int, ...] = (node.id,)
        if node.op in {"reduce_sum", "reduce_max"}:
            reduction = "sum" if node.op == "reduce_sum" else "max"
            source = region.nodes[node.inputs[0]]
            reduce_axes = tuple(node.attribute("over"))
            axes = source.axes
            if not reduce_axes or axes[-len(reduce_axes) :] != reduce_axes:
                _mark_fallback_inputs(node)
                continue
            starts = node.inputs
        elif node.op in {"contract", "contract_accumulate"}:
            partition = dict(node.attributes).get("contraction_axes")
            if (
                node.op != "contract"
                or not isinstance(partition, ContractionAxes)
                or partition.lhs_free
                or partition.rhs_free
                or dict(node.attributes).get("precision") is not None
            ):
                _mark_fallback_inputs(node)
                continue
            dot = True
            reduction = "sum"
            reduce_axes = partition.reduce
            if not reduce_axes:
                _mark_fallback_inputs(node)
                continue
            axes = (*node.axes, *reduce_axes)
            starts = node.inputs
        elif not is_scalar_op(node) or node.op in CONSTANT_OPS:
            _mark_fallback_inputs(node)
            continue
        inside: set[int] = set()
        leaves: set[int] = set()
        valid = True

        def visit(i: int, root: bool = False) -> None:
            nonlocal valid
            if i in inside or i in leaves:
                return
            value = region.nodes[i]
            if not root and i in boundaries:
                leaves.add(i)
                if value.dtype not in {node.dtype, "bool", "int32", "int64"}:
                    valid = False
                return
            if not is_scalar_op(value) or value.dtype not in {node.dtype, "bool", "int32", "int64"}:
                valid = False
                return
            if value.dtype in INT_DTYPES and value.op not in INT_OPS:
                valid = False
                return
            if not set(value.axes) <= set(axes):
                valid = False
                return
            inside.add(i)
            for operand in value.inputs:
                visit(operand)

        for i in starts:
            visit(i, root=i == node.id)
        if valid and leaves:
            if any(
                set(region.nodes[i].axes) & set(reduce_axes) not in (set(), set(reduce_axes))
                for i in leaves
            ):
                _mark_fallback_inputs(node)
                continue
            groups[node.id] = FusionGroup(
                node.id,
                tuple(sorted(leaves)),
                tuple(sorted(inside)),
                axes,
                reduce_axes,
                reduction,
                dot,
            )
        else:
            _mark_fallback_inputs(node)

    combined_reductions: dict[int, int] = {}
    if config.enable_combined_reductions:
        for node in region.nodes:
            if node.op != "reduce_sum" or node.id not in groups:
                continue
            source = region.nodes[node.inputs[0]]
            group = groups.get(source.id)
            if (
                group is not None
                and group.reduction is None
                and source.axes
                and tuple(node.attribute("over")) == source.axes[-1:]
                and source.id not in combined_reductions
            ):
                combined_reductions[source.id] = node.id

    required: set[int] = set()

    def require(i: int) -> None:
        if i in required:
            return
        required.add(i)
        for operand in (groups[i].leaves if i in groups else region.nodes[i].inputs):
            require(operand)

    for i in results:
        require(i)

    protected = set(arguments) | results
    for node in region.nodes:
        if (
            node.id in required
            and node.id not in groups
            and (node.op in {"cast", "stop_gradient"} or node.op.startswith("associative_"))
        ):
            pending = [node.id]
            while pending:
                cur = pending.pop()
                protected.add(cur)
                if (
                    region.nodes[cur].op in {"cast", "stop_gradient"}
                    or region.nodes[cur].op.startswith("associative_")
                ):
                    pending.extend(region.nodes[cur].inputs)

    raw: list[RegionStep] = []
    emitted = set(arguments)
    for node in region.nodes:
        if node.id not in required or node.id in emitted:
            continue
        group = groups.get(node.id)
        outputs: tuple[int, ...] = (node.id,)
        if node.id in combined_reductions:
            outputs += (combined_reductions[node.id],)
        if group is not None:
            kind = "reduction" if group.reduction else "pointwise"
            inputs, emitted_inside = group.leaves, group.inside
        else:
            inputs, emitted_inside = node.inputs, ()
            kind = "gemm" if node.op in {"contract", "contract_accumulate"} else "aten"
            if node.op in CONSTANT_OPS:
                kind = "factory"
            if node.op == "stop_gradient" or (
                node.op == "cast" and region.nodes[node.inputs[0]].dtype == node.dtype
            ):
                kind = "alias"
        raw.append(RegionStep(node.id, kind, inputs, outputs, emitted_inside))
        emitted.update(outputs)

    if config.enable_cross_step_pointwise_merge:
        merged_raw: list[RegionStep] = []
        for raw_idx, step in enumerate(raw):
            if step.kind == "pointwise" and step.root not in combined_reductions:
                g_step = groups[step.root]
                step_dtype = region.nodes[step.root].dtype
                merge_idx: int | None = None
                merge_before: list[RegionStep] = []
                merge_after: list[RegionStep] = []
                for idx in range(len(merged_raw) - 1, -1, -1):
                    cand = merged_raw[idx]
                    if (
                        cand.kind == "pointwise"
                        and cand.root not in combined_reductions
                        and groups[cand.root].axes == g_step.axes
                        and region.nodes[cand.root].dtype == step_dtype
                    ):
                        cand_outs = set(cand.outputs)
                        intervening = merged_raw[idx + 1 :]
                        dep_outs = set(cand_outs)
                        before: list[RegionStep] = []
                        after: list[RegionStep] = []
                        for mid in intervening:
                            if set(mid.inputs) & dep_outs:
                                after.append(mid)
                                dep_outs.update(mid.outputs)
                            else:
                                before.append(mid)
                        after_outs = {out for m in after for out in m.outputs}
                        if not (set(step.inputs) & after_outs):
                            merge_idx = idx
                            merge_before = before
                            merge_after = after
                            break
                if merge_idx is not None:
                    prev = merged_raw[merge_idx]
                    g_prev = groups[prev.root]
                    needed_after = (
                        results
                        | {inp for later in raw[raw_idx + 1 :] for inp in later.inputs}
                        | {inp for later in merge_after for inp in later.inputs}
                    )
                    all_roots = (*g_prev.roots, *g_step.roots)
                    kept_roots = tuple(r for r in all_roots if r in needed_after)
                    if not kept_roots:
                        kept_roots = (g_step.root,)
                    new_inside = tuple(sorted(set(g_prev.inside) | set(g_step.inside)))
                    new_leaves = tuple(
                        sorted(
                            (set(g_prev.leaves) | set(g_step.leaves))
                            - set(new_inside)
                            - set(prev.outputs)
                            - set(step.outputs)
                        )
                    )
                    new_root = kept_roots[0]
                    del groups[prev.root]
                    if step.root != prev.root:
                        del groups[step.root]
                    groups[new_root] = FusionGroup(
                        new_root,
                        new_leaves,
                        new_inside,
                        g_step.axes,
                        extra_roots=kept_roots[1:],
                    )
                    merged_step = RegionStep(
                        new_root, "pointwise", new_leaves, kept_roots, new_inside
                    )
                    merged_raw[merge_idx:] = [*merge_before, merged_step, *merge_after]
                    continue
            merged_raw.append(step)
        raw = merged_raw

    if config.enable_row_pipelines:
        raw = _build_row_pipelines(
            region, raw, results, groups, combined_reductions, pipelines
        )

    last_use: dict[int, int] = {i: len(region.nodes) for i in results}
    for step in raw:
        for i in step.inputs:
            if i not in results:
                last_use[i] = step.root

    owned: set[int] = set()
    contiguous: set[int] = set()
    steps: list[RegionStep] = []
    for step in raw:
        node = region.nodes[step.root]
        reused_pairs: list[tuple[int, int]] = []
        used_inputs: set[int] = set()
        if config.enable_buffer_reuse:
            if step.kind == "pointwise":
                for out_id in step.outputs:
                    out_axes = region.nodes[out_id].axes
                    out_dtype = region.nodes[out_id].dtype
                    cand_in = next(
                        (
                            i
                            for i in step.inputs
                            if i not in used_inputs
                            and i in owned
                            and i in contiguous
                            and i not in protected
                            and last_use.get(i) == step.root
                            and region.nodes[i].axes == out_axes
                            and region.nodes[i].dtype == out_dtype
                        ),
                        None,
                    )
                    if cand_in is not None:
                        reused_pairs.append((out_id, cand_in))
                        used_inputs.add(cand_in)
            elif step.kind == "pipeline":
                pipeline = pipelines[step.root]
                last_substep_read: dict[int, int] = {}
                out_substep: dict[int, int] = {}
                for sub_idx, sub in enumerate(pipeline.substeps):
                    for inp in sub.inputs:
                        last_substep_read[inp] = sub_idx
                    for oid in sub.outputs:
                        out_substep[oid] = sub_idx
                for out_id in step.outputs:
                    out_axes = region.nodes[out_id].axes
                    out_dtype = region.nodes[out_id].dtype
                    prod_idx = out_substep[out_id]
                    cand_in = next(
                        (
                            i
                            for i in step.inputs
                            if i not in used_inputs
                            and i in owned
                            and i in contiguous
                            and i not in protected
                            and last_use.get(i) == step.root
                            and last_substep_read.get(i, -1) <= prod_idx
                            and region.nodes[i].axes == out_axes
                            and region.nodes[i].dtype == out_dtype
                        ),
                        None,
                    )
                    if cand_in is not None:
                        reused_pairs.append((out_id, cand_in))
                        used_inputs.add(cand_in)
            elif step.kind == "gemm" and node.op == "contract_accumulate":
                partition = node.attribute("contraction_axes")
                canonical_axes = (*partition.batch, *partition.lhs_free, *partition.rhs_free)
                acc_id = node.inputs[2]
                if (
                    acc_id in owned
                    and acc_id in contiguous
                    and acc_id not in protected
                    and last_use.get(acc_id) == step.root
                    and region.nodes[acc_id].axes == canonical_axes
                    and region.nodes[acc_id].dtype == node.dtype
                ):
                    reused_pairs.append((step.root, acc_id))
                    used_inputs.add(acc_id)
        for _, cand_in in reused_pairs:
            owned.discard(cand_in)
        if step.kind != "alias" and not node.op.startswith("associative_"):
            owned.update(step.outputs)
        if step.kind in {"pointwise", "reduction", "pipeline", "factory"}:
            contiguous.update(step.outputs)
        elif step.kind == "gemm":
            partition = node.attribute("contraction_axes")
            if (*partition.batch, *partition.lhs_free, *partition.rhs_free) == node.axes:
                contiguous.add(node.id)
        primary_reuse = reused_pairs[0][1] if reused_pairs else None
        steps.append(
            RegionStep(
                step.root,
                step.kind,
                step.inputs,
                step.outputs,
                step.inside,
                primary_reuse,
                tuple(reused_pairs),
            )
        )

    final_steps = tuple(steps)
    return RegionPlan(
        region=region,
        config=config,
        steps=final_steps,
        groups=groups,
        pipelines=pipelines,
        combined_reductions=combined_reductions,
        required=frozenset(required),
        last_use=last_use,
        protected=frozenset(protected),
        reused_buffers={step.root: step.reused_from for step in final_steps},
        reused_output_maps={step.root: dict(step.reused_map) for step in final_steps},
        step_outputs={step.root: step.outputs for step in final_steps},
    )


__all__ = [
    "CHEAP_INLINE_OPS",
    "CONSTANT_OPS",
    "FusionGroup",
    "INT_DTYPES",
    "INT_OPS",
    "RegionPlan",
    "RegionPlanConfig",
    "RegionStep",
    "RowPipeline",
    "SCALAR_BINARY_OPS",
    "SCALAR_UNARY_OPS",
    "SELECT_OPS",
    "is_cheap_op",
    "is_scalar_op",
    "plan_region",
]
