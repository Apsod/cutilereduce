"""Native SIMD expression/reduction fusion for named-axis CPU tensor regions.

GEMMs, scans, mixed dtypes and unsupported scalar operations remain ATen
boundaries. Expressions use actual input strides; only contiguous internal
last-use buffers may be recycled. Formal arguments are always borrowed.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import math

from cutilereduce.experimental.ir.core import ContractionAxes, TensorRegion
from cutilereduce.experimental.ir.passes import (
    discover_indexed_gather,
    discover_indexed_update,
    specialize_full_domain,
)


HEADERS = """#ifndef CUTILEREDUCE_CPU_FUSION_HEADERS
#define CUTILEREDUCE_CPU_FUSION_HEADERS
// The extension is compiled for the local CPU. Standalone portable emission
// without -march=native retains the generic vector implementation.
#if defined(__AVX2__) && !defined(CPU_CAPABILITY)
#define CPU_CAPABILITY AVX2
#define CPU_CAPABILITY_AVX2
#endif
#include <ATen/cpu/vec/vec.h>
#include <ATen/Parallel.h>
#include <algorithm>
#include <cmath>
#include <limits>
#endif
"""

_UNARY = {"neg", "exp", "exp2", "log", "log2", "log1p", "expm1", "sqrt",
          "rsqrt", "abs", "sin", "cos", "tanh", "sigmoid", "stop_gradient"}
_BINARY = {"add", "subtract", "multiply", "divide", "minimum", "maximum"}
_CONSTANT = {"constant", "full", "zero", "domain_valid"}
_SELECT = {"where", "mask_identity"}
_INT_DTYPES = frozenset({"int32", "int64"})
_INT_OPS = frozenset({"axis_index", "constant", "full", "zero", "add", "subtract", "neg"})
_CHEAP_INLINE_OPS = _CONSTANT | {"axis_index", "add", "subtract", "multiply", "neg", "abs", "minimum", "maximum"} | _SELECT


def _leaf_ctype(dtype: str, scalar: str) -> str:
    if dtype == "bool":
        return "bool"
    if dtype == "int32":
        return "int32_t"
    if dtype == "int64":
        return "int64_t"
    return scalar


def _scalar_op(node):
    return (node.op in _UNARY | _BINARY | _CONSTANT | _SELECT | {"axis_index"}
            or node.op.startswith("compare_") or node.op in {"logical_and", "logical_or", "logical_not"})


def _cheap_op(node):
    return (node.op in _CHEAP_INLINE_OPS
            or node.op.startswith("compare_") or node.op in {"logical_and", "logical_or", "logical_not"})


@dataclass(frozen=True)
class FusionGroup:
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
class EmissionStep:
    root: int
    kind: str
    inputs: tuple[int, ...]
    outputs: tuple[int, ...]
    inside: tuple[int, ...] = ()
    reused_from: int | None = None
    reused_map: tuple[tuple[int, int], ...] = ()


@dataclass(frozen=True)
class RowPipeline:
    root: int
    outer_axes: tuple[str, ...]
    substeps: tuple[EmissionStep, ...]
    ephemeral_outputs: frozenset[int]
    inputs: tuple[int, ...]
    outputs: tuple[int, ...]


class RegionFusion:
    def __init__(self, region: TensorRegion):
        region = specialize_full_domain(region)
        self.region = region
        self.results = {i for _, i in region.results}
        self.arguments = {i for _, i in region.arguments}
        self.users = Counter(i for n in region.nodes for i in n.inputs)
        self.groups: dict[int, FusionGroup] = {}
        self.pipelines: dict[int, RowPipeline] = {}

        def _fusable_non_scalar(n):
            if n.dtype not in {"float32", "float64"}:
                return False
            if n.op in {"reduce_sum", "reduce_max"}:
                reduce_axes = tuple(n.attribute("over"))
                source = region.nodes[n.inputs[0]]
                return bool(reduce_axes) and source.axes[-len(reduce_axes):] == reduce_axes
            if n.op == "contract":
                partition = dict(n.attributes).get("contraction_axes")
                return (
                    isinstance(partition, ContractionAxes)
                    and not partition.lhs_free
                    and not partition.rhs_free
                    and dict(n.attributes).get("precision") is None
                    and bool(partition.reduce)
                )
            return False

        boundaries = set(self.arguments) | set(self.results)
        for n in region.nodes:
            if not _scalar_op(n):
                boundaries.add(n.id)
                if not _fusable_non_scalar(n):
                    # Operands of non-fused ops (e.g. GEMM / contract_accumulate /
                    # scans) must be materialized, so they are fusion roots.
                    boundaries.update(n.inputs)
            elif n.dtype not in {"float32", "float64", "bool"} and not (
                n.dtype in _INT_DTYPES and n.op in _INT_OPS
            ):
                boundaries.add(n.id)

        def _is_cheap_inline(node_id: int) -> bool:
            visited: set[int] = set()
            alu_ops = 0
            stack = [node_id]
            while stack:
                cur = stack.pop()
                if cur in visited or cur in boundaries:
                    continue
                cn = region.nodes[cur]
                if not _cheap_op(cn):
                    return False
                visited.add(cur)
                if cn.op not in _CONSTANT and cn.op != "axis_index":
                    alu_ops += 1
                    if alu_ops > 8:
                        return False
                stack.extend(cn.inputs)
            return True

        for n in region.nodes:
            if (
                n.id not in boundaries
                and self.users[n.id] > 1
                and n.dtype != "bool"
                and not _is_cheap_inline(n.id)
            ):
                boundaries.add(n.id)

        def _mark_fallback_inputs(n):
            for inp in n.inputs:
                in_node = region.nodes[inp]
                if in_node.op not in _CONSTANT and in_node.dtype in {"float32", "float64"}:
                    boundaries.add(inp)

        for node in reversed(region.nodes):
            if node.id not in boundaries or node.id in self.arguments:
                continue
            if node.dtype not in {"float32", "float64"}:
                _mark_fallback_inputs(node)
                continue
            reduction = None
            reduce_axes = ()
            axes = node.axes
            dot = False
            starts = (node.id,)
            if node.op in {"reduce_sum", "reduce_max"}:
                reduction = "sum" if node.op == "reduce_sum" else "max"
                source = region.nodes[node.inputs[0]]
                reduce_axes = tuple(node.attribute("over"))
                axes = source.axes
                if not reduce_axes or axes[-len(reduce_axes):] != reduce_axes:
                    _mark_fallback_inputs(node)
                    continue
                starts = node.inputs
            elif node.op in {"contract", "contract_accumulate"}:
                partition = dict(node.attributes).get("contraction_axes")
                if (node.op != "contract" or not isinstance(partition, ContractionAxes)
                        or partition.lhs_free or partition.rhs_free
                        or dict(node.attributes).get("precision") is not None):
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
            elif not _scalar_op(node) or node.op in _CONSTANT:
                _mark_fallback_inputs(node)
                continue
            inside = set()
            leaves = set()
            valid = True

            def visit(i, root=False):
                nonlocal valid
                if i in inside or i in leaves:
                    return
                value = region.nodes[i]
                if not root and i in boundaries:
                    leaves.add(i)
                    if value.dtype not in {node.dtype, "bool", "int32", "int64"}:
                        valid = False
                    return
                if not _scalar_op(value) or value.dtype not in {node.dtype, "bool", "int32", "int64"}:
                    valid = False
                    return
                if value.dtype in _INT_DTYPES and value.op not in _INT_OPS:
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
                # A flattened reduction can SIMD-load an operand if it carries
                # all reduced axes or none. Other broadcasts use ATen fallback.
                if any(set(region.nodes[i].axes) & set(reduce_axes) not in (set(), set(reduce_axes)) for i in leaves):
                    _mark_fallback_inputs(node)
                    continue
                self.groups[node.id] = FusionGroup(node.id, tuple(sorted(leaves)), tuple(sorted(inside)),
                                                    axes, reduce_axes, reduction, dot)
            else:
                _mark_fallback_inputs(node)
        # A materialized pointwise value can produce its row sum in the same
        # pass. This retains the value for GEMM without reading it again to sum.
        self.combined_reductions = {}
        for node in region.nodes:
            if node.op != "reduce_sum" or node.id not in self.groups:
                continue
            source = region.nodes[node.inputs[0]]
            group = self.groups.get(source.id)
            if (group is not None and group.reduction is None and source.axes
                    and tuple(node.attribute("over")) == source.axes[-1:]
                    and source.id not in self.combined_reductions):
                self.combined_reductions[source.id] = node.id
        self.required = set()

        def require(i):
            if i in self.required:
                return
            self.required.add(i)
            for operand in (self.groups[i].leaves if i in self.groups else region.nodes[i].inputs):
                require(operand)
        for i in self.results:
            require(i)
        self.last_use = {}
        for node in region.nodes:
            if node.id in self.required:
                for operand in (self.groups[node.id].leaves if node.id in self.groups else node.inputs):
                    self.last_use[operand] = node.id
        for i in self.results:
            self.last_use[i] = len(region.nodes)
        # Fallback casts/detaches can alias their input storage. Protect the
        # complete alias chain even if a later SSA name outlives its producer.
        self.protected = set(self.arguments) | self.results
        for node in region.nodes:
            if (node.id in self.required and node.id not in self.groups
                    and (node.op in {"cast", "stop_gradient"} or node.op.startswith("associative_"))):
                pending = [node.id]
                while pending:
                    i = pending.pop()
                    self.protected.add(i)
                    if region.nodes[i].op in {"cast", "stop_gradient"} or region.nodes[i].op.startswith("associative_"):
                        pending.extend(region.nodes[i].inputs)

        # This shape-independent storage plan is shared by code emission and
        # analytical costing. C++ Tensor locals retain their storage to region
        # return; a last-use buffer may be recycled but is not implicitly freed.
        raw = []
        emitted = set(self.arguments)
        for node in region.nodes:
            if node.id not in self.required or node.id in emitted:
                continue
            group = self.groups.get(node.id)
            outputs = (node.id,)
            if node.id in self.combined_reductions:
                outputs += (self.combined_reductions[node.id],)
            if group is not None:
                kind = "reduction" if group.reduction else "pointwise"
                inputs, emitted_inside = group.leaves, group.inside
            else:
                inputs, emitted_inside = node.inputs, ()
                kind = "gemm" if node.op in {"contract", "contract_accumulate"} else "aten"
                if node.op in _CONSTANT:
                    kind = "factory"
                if node.op == "stop_gradient" or (node.op == "cast" and region.nodes[node.inputs[0]].dtype == node.dtype):
                    kind = "alias"
            raw.append(EmissionStep(node.id, kind, inputs, outputs, emitted_inside))
            emitted.update(outputs)
        # Merge same-axes pure pointwise steps (including across independent intervening
        # steps such as unrelated GEMMs) into multi-output kernels, pruning outputs
        # whose only consumers were inside the merged group.
        merged_raw: list[EmissionStep] = []
        for raw_idx, step in enumerate(raw):
            if (
                step.kind == "pointwise"
                and step.root not in self.combined_reductions
            ):
                g_step = self.groups[step.root]
                step_dtype = region.nodes[step.root].dtype
                merge_idx: int | None = None
                merge_before: list[EmissionStep] = []
                merge_after: list[EmissionStep] = []
                for idx in range(len(merged_raw) - 1, -1, -1):
                    cand = merged_raw[idx]
                    if (
                        cand.kind == "pointwise"
                        and cand.root not in self.combined_reductions
                        and self.groups[cand.root].axes == g_step.axes
                        and region.nodes[cand.root].dtype == step_dtype
                    ):
                        cand_outs = set(cand.outputs)
                        intervening = merged_raw[idx + 1 :]
                        # Partition intervening steps into those independent of cand
                        # (can execute before merged) and those transitively dependent
                        # on cand (must execute after merged).
                        dep_outs = set(cand_outs)
                        before: list[EmissionStep] = []
                        after: list[EmissionStep] = []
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
                    g_prev = self.groups[prev.root]
                    needed_after = self.results | {
                        inp
                        for later in raw[raw_idx + 1 :]
                        for inp in later.inputs
                    } | {
                        inp
                        for later in merge_after
                        for inp in later.inputs
                    }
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
                    del self.groups[prev.root]
                    if step.root != prev.root:
                        del self.groups[step.root]
                    self.groups[new_root] = FusionGroup(
                        new_root,
                        new_leaves,
                        new_inside,
                        g_step.axes,
                        extra_roots=kept_roots[1:],
                    )
                    merged_step = EmissionStep(
                        new_root, "pointwise", new_leaves, kept_roots, new_inside
                    )
                    merged_raw[merge_idx:] = [*merge_before, merged_step, *merge_after]
                    continue
            merged_raw.append(step)
        raw = self._build_row_pipelines(merged_raw)
        self.last_use = {i: len(region.nodes) for i in self.results}
        for step in raw:
            for i in step.inputs:
                if i not in self.results:
                    self.last_use[i] = step.root
        owned: set[int] = set()
        contiguous: set[int] = set()
        steps = []
        for step in raw:
            node = region.nodes[step.root]
            reused_pairs: list[tuple[int, int]] = []
            used_inputs: set[int] = set()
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
                            and i not in self.protected
                            and self.last_use.get(i) == step.root
                            and region.nodes[i].axes == out_axes
                            and region.nodes[i].dtype == out_dtype
                        ),
                        None,
                    )
                    if cand_in is not None:
                        reused_pairs.append((out_id, cand_in))
                        used_inputs.add(cand_in)
            elif step.kind == "pipeline":
                pipeline = self.pipelines[step.root]
                # Map each materialized output to the substep index that produces it,
                # and only recycle an external input if no later substep reads it.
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
                            and i not in self.protected
                            and self.last_use.get(i) == step.root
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
                    and acc_id not in self.protected
                    and self.last_use.get(acc_id) == step.root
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
                EmissionStep(
                    step.root,
                    step.kind,
                    step.inputs,
                    step.outputs,
                    step.inside,
                    primary_reuse,
                    tuple(reused_pairs),
                )
            )
        self.steps = tuple(steps)
        self.reused_buffers = {step.root: step.reused_from for step in steps}
        self.reused_output_maps = {step.root: dict(step.reused_map) for step in steps}
        self.step_outputs = {step.root: step.outputs for step in steps}

    def _step_reduced_outer(self, step: EmissionStep) -> tuple[str, ...] | None:
        if step.kind == "reduction":
            g = self.groups[step.root]
            return g.axes[: -len(g.reduce_axes)]
        if step.root in self.combined_reductions:
            g = self.groups[step.root]
            return g.axes[:-1]
        return None

    def _compatible_pipeline_substep(
        self,
        step: EmissionStep,
        outer_axes: tuple[str, ...],
        dtype: str,
        produced_axes: dict[int, tuple[str, ...]],
    ) -> bool:
        if not outer_axes or step.kind not in {"reduction", "pointwise"}:
            return False
        g = self.groups[step.root]
        if self.region.nodes[step.root].dtype != dtype:
            return False
        if len(g.axes) < len(outer_axes) or g.axes[: len(outer_axes)] != outer_axes:
            return False
        step_inner = g.axes[len(outer_axes) :]
        if step.kind == "reduction" and g.reduce_axes != step_inner:
            return False
        if step.root in self.combined_reductions and len(step_inner) != 1:
            return False
        for i in g.leaves:
            l_axes = self.region.nodes[i].axes
            if set(l_axes) & set(step_inner) not in (set(), set(step_inner)):
                return False
            if i in produced_axes and produced_axes[i] not in {outer_axes, g.axes}:
                return False
        return True

    def _build_row_pipelines(self, steps: list[EmissionStep]) -> list[EmissionStep]:
        result: list[EmissionStep] = []
        idx = 0
        n = len(steps)
        while idx < n:
            step = steps[idx]
            cand_outer = self._step_reduced_outer(step)
            if (
                cand_outer is None
                and step.kind == "pointwise"
                and idx + 1 < n
            ):
                g0 = self.groups[step.root]
                next_outer = self._step_reduced_outer(steps[idx + 1])
                if next_outer is not None and g0.axes == next_outer:
                    cand_outer = next_outer
            if cand_outer:
                dtype = self.region.nodes[step.root].dtype
                produced_axes: dict[int, tuple[str, ...]] = {}
                end = idx
                while end < n and self._compatible_pipeline_substep(
                    steps[end], cand_outer, dtype, produced_axes
                ):
                    for oid in steps[end].outputs:
                        produced_axes[oid] = self.region.nodes[oid].axes
                    end += 1
                run = tuple(steps[idx:end])
                if len(run) >= 2 and any(
                    self._step_reduced_outer(s) is not None for s in run
                ):
                    seen_outputs: set[int] = set()
                    seen_tiles: set[int] = set()
                    connected = False
                    for s in run:
                        s_in = set(s.inputs)
                        if s_in & seen_outputs or s_in & seen_tiles:
                            connected = True
                            break
                        seen_outputs.update(s.outputs)
                        for inp in s.inputs:
                            if len(self.region.nodes[inp].axes) > len(cand_outer):
                                seen_tiles.add(inp)
                    if connected:
                        other_needed = self.results | {
                            inp
                            for k, other in enumerate(steps)
                            if not (idx <= k < end)
                            for inp in other.inputs
                        }
                        all_outputs = [oid for s in run for oid in s.outputs]
                        ephemeral = frozenset(
                            oid
                            for oid in all_outputs
                            if oid not in other_needed
                            and self.region.nodes[oid].axes == cand_outer
                        )
                        mat_outputs = tuple(
                            oid for oid in all_outputs if oid not in ephemeral
                        )
                        if mat_outputs:
                            ext_inputs = tuple(
                                sorted(
                                    {inp for s in run for inp in s.inputs}
                                    - set(all_outputs)
                                )
                            )
                            inside_union = tuple(
                                sorted({nid for s in run for nid in s.inside})
                            )
                            pipe_root = mat_outputs[0]
                            self.pipelines[pipe_root] = RowPipeline(
                                pipe_root,
                                cand_outer,
                                run,
                                ephemeral,
                                ext_inputs,
                                mat_outputs,
                            )
                            result.append(
                                EmissionStep(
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

    def _is_contiguous_node(self, node_id: int) -> bool:
        """True if this internal node is statically guaranteed row-major contiguous."""
        if node_id in self.arguments:
            return False
        if node_id in self.groups or node_id in self.pipelines:
            return True
        node = self.region.nodes[node_id]
        if node.op in {"contract", "contract_accumulate"}:
            partition = dict(node.attributes).get("contraction_axes")
            if isinstance(partition, ContractionAxes):
                return node.axes == (
                    *partition.batch,
                    *partition.lhs_free,
                    *partition.rhs_free,
                )
        return False

    def emit(self, root, values, sizes, owned, *, serial: bool = False):
        group = self.groups[root]
        region = self.region
        node = region.nodes[root]
        combined = self.combined_reductions.get(root)
        reducing = group.reduction is not None or combined is not None
        reduction = group.reduction or ("sum" if combined is not None else None)
        scalar = "float" if node.dtype == "float32" else "double"
        vector = f"at::vec::Vectorized<{scalar}>"
        output = f"v{root}"
        reuse_map = self.reused_output_maps.get(root, {})
        reused = reuse_map.get(root)
        shape = "{" + ", ".join(str(sizes[a]) for a in node.axes) + "}"
        dtype = "at::kFloat" if scalar == "float" else "at::kDouble"
        allocation = f"at::empty({shape}, at::TensorOptions().dtype({dtype}))"
        if reused is not None:
            allocation = f"({values[reused]}.is_contiguous() ? {values[reused]} : {allocation})"
            owned.discard(reused)
        owned.add(root)
        lines = [f"  // fused {'reduction' if group.reduction else 'pointwise'}; "
                 + (f"reuse last-use %{reused}" if reused is not None else "fresh output"),
                 f"  auto {output} = {allocation};"]
        for extra in group.extra_roots:
            extra_alloc = f"at::empty({shape}, at::TensorOptions().dtype({dtype}))"
            extra_reused = reuse_map.get(extra)
            if extra_reused is not None:
                extra_alloc = f"({values[extra_reused]}.is_contiguous() ? {values[extra_reused]} : {extra_alloc})"
                owned.discard(extra_reused)
            owned.add(extra)
            lines.append(f"  auto v{extra} = {extra_alloc};")
        lines.append(f"  {{ using Vec = {vector};")
        lines.append(f"    auto* out = {output}.data_ptr<{scalar}>();")
        for idx, extra in enumerate(group.extra_roots, 1):
            lines.append(f"    auto* out_{idx} = v{extra}.data_ptr<{scalar}>();")
        if combined is not None:
            sum_node = region.nodes[combined]
            sum_shape = "{" + ", ".join(str(sizes[a]) for a in sum_node.axes) + "}"
            lines.insert(1, f"  auto v{combined} = at::empty({sum_shape}, at::TensorOptions().dtype({dtype}));")
            lines.append(f"    auto* sum_out = v{combined}.data_ptr<{scalar}>();")
        for i in group.leaves:
            leaf_ctype = _leaf_ctype(region.nodes[i].dtype, scalar)
            lines.append(f"    const auto* p{i} = {values[i]}.const_data_ptr<{leaf_ctype}>();")
        if group.reduction is not None:
            inner_axes = group.reduce_axes
            outer_axes = tuple(a for a in group.axes if a not in inner_axes)
        elif combined is not None:
            inner_axes = group.axes[-1:]
            outer_axes = tuple(a for a in group.axes if a not in inner_axes)
        else:
            active_axes = tuple(a for a in group.axes if sizes[a] > 1)
            inner_axes = active_axes[-1:] if active_axes else ()
            outer_axes = active_axes[:-1] if active_axes else ()
        active_inner = tuple(a for a in inner_axes if sizes[a] > 1)
        inner = math.prod(sizes[a] for a in active_inner) if active_inner else 1
        outer = math.prod(sizes[a] for a in outer_axes) if outer_axes else 1

        def offset(i, axes, index):
            value = region.nodes[i]
            terms = []
            for k, axis in enumerate(axes):
                if axis in value.axes and sizes[axis] > 1:
                    divisor = math.prod(sizes[a] for a in axes[k + 1:])
                    prefix = math.prod(sizes[a] for a in axes[:k])
                    if prefix == 1:
                        coord = f"({index} / {divisor})" if divisor > 1 else index
                    elif divisor > 1:
                        coord = f"(({index} / {divisor}) % {sizes[axis]})"
                    else:
                        coord = f"({index} % {sizes[axis]})"
                    terms.append(f"{coord} * {values[i]}.stride({value.axes.index(axis)})")
            return " + ".join(terms) or "0"

        checks = []
        strides = {}
        for i in group.leaves:
            value = region.nodes[i]
            carries = [a for a in active_inner if a in value.axes]
            strides[i] = f"{values[i]}.stride({value.axes.index(active_inner[-1])})" if carries else "0"
            if carries:
                checks.append(f"({strides[i]} == 1)")
                for k, axis in enumerate(active_inner[:-1]):
                    expected = math.prod(sizes[a] for a in active_inner[k + 1:])
                    checks.append(f"({values[i]}.stride({value.axes.index(axis)}) == {expected})")
        vectorizable = " && ".join(checks) or "true"

        # Identify row-invariant (outer-only) nodes that can be hoisted out of the inner j loop.
        inner_axis_set = set(active_inner)
        can_hoist = inner > 1 and (outer > 1 or reducing)
        invariant_leaves = (
            {i for i in group.leaves if strides[i] == "0"} if can_hoist else set()
        )
        invariant_inside: set[int] = set()
        if can_hoist and invariant_leaves:
            for nid in group.inside:
                n = region.nodes[nid]
                if (set(n.axes).isdisjoint(inner_axis_set)
                        and all(inp in invariant_leaves or inp in invariant_inside for inp in n.inputs)):
                    invariant_inside.add(nid)

        def _axis_coord(axes, index):
            from .regions import _cpp_name
            coords = {}
            for k, axis in enumerate(axes):
                off = f"offset_{_cpp_name(axis)}"
                if sizes[axis] <= 1:
                    coords[axis] = f"({off})"
                else:
                    divisor = math.prod(sizes[a] for a in axes[k + 1 :])
                    prefix = math.prod(sizes[a] for a in axes[:k])
                    if prefix == 1:
                        term = f"({index} / {divisor})" if divisor > 1 else index
                    elif divisor > 1:
                        term = f"(({index} / {divisor}) % {sizes[axis]})"
                    else:
                        term = f"({index} % {sizes[axis]})"
                    coords[axis] = f"({off} + {term})"
            return coords

        if len(active_inner) > 1 and any(region.nodes[nid].op == "axis_index" for nid in group.inside):
            vectorizable = "false"

        indexed_gather = (
            discover_indexed_gather(region, root)
            if reducing and combined is None and len(active_inner) == 1 and reduction in {"sum", "max"}
            else None
        )
        if indexed_gather is not None and indexed_gather.axis != active_inner[0]:
            indexed_gather = None
        indexed_update = (
            discover_indexed_update(region, root)
            if not reducing and len(group.roots) == 1 and len(active_inner) == 1
            else None
        )
        if indexed_update is not None and indexed_update.axis != active_inner[0]:
            indexed_update = None

        def _needed_leaves(target_id: int) -> set[int]:
            seen_n: set[int] = set()
            found: set[int] = set()
            stack = [target_id]
            while stack:
                cur = stack.pop()
                if cur in seen_n:
                    continue
                seen_n.add(cur)
                if cur in group.leaves:
                    found.add(cur)
                elif cur in group.inside:
                    stack.extend(region.nodes[cur].inputs)
            return found

        def emit_j_loops(indent: str, j_begin: str, j_end: str, out_offset: str, *,
                         hoisted_vec: dict[int, str], hoisted_scalar: dict[int, str],
                         outer_coords: dict[str, str]):
            from .regions import _cpp_name, _number
            body = []
            if indexed_gather is not None:
                axis = indexed_gather.axis
                idx_leaves = _needed_leaves(indexed_gather.index_id)
                idx_pre = dict(hoisted_scalar)
                for i in sorted(idx_leaves):
                    if i not in invariant_leaves:
                        leaf_ctype = _leaf_ctype(region.nodes[i].dtype, scalar)
                        body.append(f"{indent}{leaf_ctype} a{i} = r{i}[0];")
                idx_lines, (idx_expr,) = self.expressions(
                    group, vector=False, scalar=scalar, precomputed=idx_pre,
                    axis_coords=outer_coords, override_roots=(indexed_gather.index_id,),
                )
                body.extend(f"{indent}{line}" for line in idx_lines)
                body.append(f"{indent}const int64_t k_idx = ({idx_expr}) - offset_{_cpp_name(axis)};")
                body.append(f"{indent}total = {scalar}({_number(indexed_gather.identity)});")
                body.append(f"{indent}if (k_idx >= 0 && k_idx < {inner}) {{")
                val_leaves = _needed_leaves(indexed_gather.value_id)
                val_coords = dict(outer_coords)
                val_coords[axis] = f"(offset_{_cpp_name(axis)} + k_idx)"
                for i in sorted(val_leaves):
                    if i not in invariant_leaves and i not in idx_leaves:
                        leaf_ctype = _leaf_ctype(region.nodes[i].dtype, scalar)
                        body.append(f"{indent}  {leaf_ctype} a{i} = r{i}[{offset(i, active_inner, 'k_idx')}];")
                val_lines, (val_expr,) = self.expressions(
                    group, vector=False, scalar=scalar, precomputed=hoisted_scalar,
                    axis_coords=val_coords, override_roots=(indexed_gather.value_id,),
                )
                body.extend(f"{indent}  {line}" for line in val_lines)
                body.append(f"{indent}  total = {val_expr};")
                body.append(f"{indent}}}")
                return body

            body.append(f"{indent}int64_t j = {j_begin};")
            out_ptrs = ["out", *(f"out_{idx}" for idx in range(1, len(group.roots)))]
            vec_coords = dict(outer_coords)
            for ax in inner_axes:
                if ax in active_inner:
                    vec_coords[ax] = f"(offset_{_cpp_name(ax)} + j + lane)"
                else:
                    vec_coords[ax] = f"(offset_{_cpp_name(ax)})"
            scalar_coords = dict(outer_coords)
            scalar_coords.update(_axis_coord(inner_axes, "j"))
            loop_override = (indexed_update.base_id,) if indexed_update is not None else None
            loop_leaves = (
                sorted(_needed_leaves(indexed_update.base_id))
                if indexed_update is not None
                else group.leaves
            )
            inner_vec_axis = (active_inner[0], inner) if len(active_inner) == 1 else None
            if inner > 1:
                body.append(f"{indent}if (vectorizable) for (; j + Vec::size() <= {j_end}; j += Vec::size()) {{")
                vec_pre = dict(hoisted_vec)
                for i in loop_leaves:
                    if i not in invariant_leaves:
                        ldtype = region.nodes[i].dtype
                        if ldtype in _INT_DTYPES:
                            vec_pre[i] = f"r{i}[0]" if strides[i] == "0" else f"r{i}[j + lane]"
                        elif ldtype == "bool":
                            if strides[i] == "0":
                                body.append(f"{indent}  Vec a{i} = r{i}[0] ? (Vec(0) == Vec(0)) : (Vec(0) != Vec(0));")
                            else:
                                body.append(f"{indent}  {scalar} b{i}[Vec::size()]; for (int lane = 0; lane < Vec::size(); ++lane) b{i}[lane] = r{i}[j + lane] ? {scalar}(1) : {scalar}(0); Vec a{i} = (Vec::loadu(b{i}) != Vec(0));")
                        else:
                            body.append(f"{indent}  Vec a{i} = " + (f"Vec(r{i}[0]);" if strides[i] == "0" else f"Vec::loadu(r{i} + j);"))
                expr_lines, expressions = self.expressions(
                    group, vector=True, scalar=scalar, precomputed=vec_pre,
                    axis_coords=vec_coords, override_roots=loop_override,
                    inner_vec_axis=inner_vec_axis,
                )
                body.extend(f"{indent}  {line}" for line in expr_lines)
                expression = expressions[0]
                if combined is not None:
                    body.append(f"{indent}  ({expression}).store(out{out_offset} + j);")
                if reduction == "sum":
                    body.append(f"{indent}  accumulated = accumulated + {expression};")
                elif reduction == "max":
                    body.append(f"{indent}  accumulated = at::vec::maximum(accumulated, {expression});")
                else:
                    for ptr, expr in zip(out_ptrs, expressions, strict=True):
                        body.append(f"{indent}  ({expr}).store({ptr}{out_offset} + j);")
                body.append(f"{indent}}}")
            if reducing:
                body.extend([f"{indent}{scalar} lanes[Vec::size()];", f"{indent}accumulated.store(lanes);",
                             f"{indent}for (int lane = 0; lane < Vec::size(); ++lane) {{"])
                body.append(f"{indent}  total += lanes[lane];" if reduction == "sum" else
                            f"{indent}  total = std::isnan(lanes[lane]) || lanes[lane] > total ? lanes[lane] : total;")
                body.append(f"{indent}}}")
            body.append(f"{indent}for (; j < {j_end}; ++j) {{")
            for i in loop_leaves:
                if i not in invariant_leaves:
                    leaf_ctype = _leaf_ctype(region.nodes[i].dtype, scalar)
                    body.append(f"{indent}  {leaf_ctype} a{i} = r{i}[{offset(i, active_inner, 'j')}];")
            expr_lines, expressions = self.expressions(
                group, vector=False, scalar=scalar, precomputed=hoisted_scalar,
                axis_coords=scalar_coords, override_roots=loop_override,
            )
            body.extend(f"{indent}  {line}" for line in expr_lines)
            expression = expressions[0]
            if combined is not None:
                body.append(f"{indent}  (out{out_offset})[j] = {expression};")
            if reduction == "sum":
                body.append(f"{indent}  total += {expression};")
            elif reduction == "max":
                body.append(f"{indent}  auto item = {expression}; total = std::isnan(item) || item > total ? item : total;")
            else:
                for ptr, expr in zip(out_ptrs, expressions, strict=True):
                    body.append(f"{indent}  ({ptr}{out_offset})[j] = {expr};")
            body.append(f"{indent}}}")
            if indexed_update is not None:
                axis = indexed_update.axis
                body.append(f"{indent}{{")
                idx_leaves = _needed_leaves(indexed_update.index_id)
                for i in sorted(idx_leaves):
                    if i not in invariant_leaves:
                        leaf_ctype = _leaf_ctype(region.nodes[i].dtype, scalar)
                        body.append(f"{indent}  {leaf_ctype} a{i} = r{i}[0];")
                idx_lines, (idx_expr,) = self.expressions(
                    group, vector=False, scalar=scalar, precomputed=hoisted_scalar,
                    axis_coords=outer_coords, override_roots=(indexed_update.index_id,),
                )
                body.extend(f"{indent}  {line}" for line in idx_lines)
                body.append(f"{indent}  const int64_t k_idx = ({idx_expr}) - offset_{_cpp_name(axis)};")
                body.append(f"{indent}  if (k_idx >= {j_begin} && k_idx < {j_end}) {{")
                delta_leaves = _needed_leaves(indexed_update.delta_id)
                delta_coords = dict(outer_coords)
                delta_coords[axis] = f"(offset_{_cpp_name(axis)} + k_idx)"
                for i in sorted(delta_leaves):
                    if i not in invariant_leaves and i not in idx_leaves:
                        leaf_ctype = _leaf_ctype(region.nodes[i].dtype, scalar)
                        body.append(f"{indent}    {leaf_ctype} a{i} = r{i}[{offset(i, active_inner, 'k_idx')}];")
                delta_lines, (delta_expr,) = self.expressions(
                    group, vector=False, scalar=scalar, precomputed=hoisted_scalar,
                    axis_coords=delta_coords, override_roots=(indexed_update.delta_id,),
                )
                body.extend(f"{indent}    {line}" for line in delta_lines)
                if indexed_update.op == "add":
                    body.append(f"{indent}    (out{out_offset})[k_idx] += {delta_expr};")
                else:
                    body.append(f"{indent}    (out{out_offset})[k_idx] = {delta_expr};")
                body.append(f"{indent}  }}")
                body.append(f"{indent}}}")
            return body

        if not reducing and outer == 1:
            # 1D (or scalar) pointwise kernel: vectorize directly along the single active axis.
            if inner > 1:
                lines.append(f"    const bool vectorizable = {vectorizable};")
            for i in group.leaves:
                lines.append(f"    const auto* r{i} = p{i};")
            zero_outer = _axis_coord(outer_axes, "0")
            if not serial and inner > 32768:
                lines.append(f"    at::parallel_for(0, {inner}, 32768, [&](int64_t begin, int64_t end) {{")
                lines.extend(emit_j_loops("      ", "begin", "end", "", hoisted_vec={}, hoisted_scalar={}, outer_coords=zero_outer))
                lines.append("    });")
            else:
                lines.extend(emit_j_loops("    ", "0", str(inner), "", hoisted_vec={}, hoisted_scalar={}, outer_coords=zero_outer))
            lines.append("  }")
            return lines

        active_outer = [a for a in outer_axes if sizes[a] > 1]
        has_noncontig_leaf = any(
            strides[i] != "0" and not self._is_contiguous_node(i)
            for i in group.leaves
        )
        outer_vec_possible = (
            not reducing
            and inner > 1
            and outer > 1
            and bool(active_outer)
            and has_noncontig_leaf
            and all(region.nodes[i].dtype not in _INT_DTYPES | {"bool"} for i in group.leaves)
            and not any(region.nodes[nid].op == "axis_index" for nid in group.inside)
        )
        outer_checks = []
        outer_contig_leaves: set[int] = set()
        if outer_vec_possible:
            for i in group.leaves:
                val = region.nodes[i]
                carries_outer = [a for a in active_outer if a in val.axes]
                if not carries_outer:
                    continue
                if carries_outer == active_outer and (
                    strides[i] == "0" or not self._is_contiguous_node(i)
                ):
                    outer_contig_leaves.add(i)
                    outer_checks.append(f"({values[i]}.stride({val.axes.index(active_outer[-1])}) == 1)")
                    for m, ax in enumerate(active_outer[:-1]):
                        expected = math.prod(sizes[a] for a in active_outer[m + 1 :])
                        outer_checks.append(f"({values[i]}.stride({val.axes.index(ax)}) == {expected})")
            if not outer_contig_leaves:
                outer_vec_possible = False

        grain = max(1, 32768 // max(inner, 1))
        use_parallel = (not serial) and (outer > grain)
        lines.append(f"    const bool vectorizable = {vectorizable};")
        if outer_vec_possible:
            outer_vec_expr = " && ".join(outer_checks) or "true"
            lines.append(f"    const bool outer_vec = {outer_vec_expr};")
            strip = min(outer, 16)
            num_strips = (outer + strip - 1) // strip
            strip_grain = max(1, (grain + strip - 1) // strip)
            use_strip_parallel = (not serial) and (num_strips > strip_grain)
            if use_strip_parallel:
                lines.extend([
                    f"    at::parallel_for(0, {num_strips}, {strip_grain}, [&](int64_t s_begin, int64_t s_end) {{",
                    "      for (int64_t s_idx = s_begin; s_idx < s_end; ++s_idx) {",
                    f"        const int64_t row0 = s_idx * {strip};",
                    f"        const int64_t strip_len = std::min<int64_t>({strip}, {outer} - row0);",
                ])
                s_ind = "        "
            else:
                lines.extend([
                    f"    for (int64_t row0 = 0; row0 < {outer}; row0 += {strip}) {{",
                    f"      const int64_t strip_len = std::min<int64_t>({strip}, {outer} - row0);",
                ])
                s_ind = "      "
            lines.append(f"{s_ind}int64_t r_idx = 0;")
            lines.append(f"{s_ind}if (!vectorizable && outer_vec) for (; r_idx + Vec::size() <= strip_len; r_idx += Vec::size()) {{")
            lines.append(f"{s_ind}  for (int64_t j = 0; j < {inner}; ++j) {{")
            for i in group.leaves:
                val = region.nodes[i]
                carries_outer = any(a in val.axes for a in active_outer)
                j_off = offset(i, active_inner, "j")
                if not carries_outer:
                    lines.append(f"{s_ind}    Vec a{i} = Vec(p{i}[{j_off}]);")
                elif i in outer_contig_leaves:
                    lines.append(f"{s_ind}    Vec a{i} = Vec::loadu(p{i} + ({j_off}) + row0 + r_idx);")
                elif self._is_contiguous_node(i) and val.axes == group.axes:
                    lines.append(
                        f"{s_ind}    {scalar} g{i}[Vec::size()]; for (int lane = 0; lane < Vec::size(); ++lane) g{i}[lane] = p{i}[(row0 + r_idx + lane) * {inner} + j]; Vec a{i} = Vec::loadu(g{i});"
                    )
                else:
                    row_off = offset(i, outer_axes, "(row0 + r_idx + lane)")
                    lines.append(
                        f"{s_ind}    {scalar} g{i}[Vec::size()]; for (int lane = 0; lane < Vec::size(); ++lane) g{i}[lane] = p{i}[({row_off}) + ({j_off})]; Vec a{i} = Vec::loadu(g{i});"
                    )
            ov_expr_lines, ov_expressions = self.expressions(group, vector=True, scalar=scalar)
            lines.extend(f"{s_ind}    {line}" for line in ov_expr_lines)
            out_ptrs = ["out", *(f"out_{idx}" for idx in range(1, len(group.roots)))]
            lines.append(f"{s_ind}    {scalar} out_lanes[Vec::size()];")
            for ptr, expr in zip(out_ptrs, ov_expressions, strict=True):
                lines.append(f"{s_ind}    ({expr}).store(out_lanes);")
                lines.append(
                    f"{s_ind}    for (int lane = 0; lane < Vec::size(); ++lane) {ptr}[(row0 + r_idx + lane) * {inner} + j] = out_lanes[lane];"
                )
            lines.append(f"{s_ind}  }}")
            lines.append(f"{s_ind}}}")
            lines.append(f"{s_ind}for (; r_idx < strip_len; ++r_idx) {{")
            lines.append(f"{s_ind}  const int64_t row = row0 + r_idx;")
            row_ind = s_ind + "  "
        elif use_parallel:
            lines.extend([
                f"    at::parallel_for(0, {outer}, {grain}, [&](int64_t begin, int64_t end) {{",
                "      for (int64_t row = begin; row < end; ++row) {",
            ])
            row_ind = "        "
        else:
            lines.append(f"    for (int64_t row = 0; row < {outer}; ++row) {{")
            row_ind = "        "
        for i in group.leaves:
            lines.append(f"{row_ind}const auto* r{i} = p{i} + ({offset(i, outer_axes, 'row')});")
        row_coords = _axis_coord(outer_axes, "row")
        hoisted_scalar: dict[int, str] = {}
        hoisted_vec: dict[int, str] = {}
        hoisted_vec_decls: list[tuple[str, str]] = []
        if invariant_leaves and inner > 1:
            for i in sorted(invariant_leaves):
                leaf_ctype = _leaf_ctype(region.nodes[i].dtype, scalar)
                lines.append(f"{row_ind}const {leaf_ctype} s{i} = r{i}[0];")
                hoisted_scalar[i] = f"s{i}"
            # Emit row-invariant inside nodes once per row as scalars.
            inner_needed = set(group.roots) | {
                inp
                for nid in group.inside
                if nid not in invariant_inside
                for inp in region.nodes[nid].inputs
            }
            if group.dot:
                inner_needed.update(region.nodes[group.root].inputs)
            elif group.reduction:
                inner_needed.add(region.nodes[group.root].inputs[0])
            hoisted_lines, hoisted_values = self.hoisted_expressions(
                invariant_inside, hoisted_scalar, scalar=scalar, axis_coords=row_coords
            )
            lines.extend(f"{row_ind}{line}" for line in hoisted_lines)
            hoisted_scalar.update(hoisted_values)
            for nid in sorted(inner_needed & (invariant_leaves | invariant_inside)):
                val = hoisted_scalar[nid]
                ndtype = region.nodes[nid].dtype
                if val in {"true", "false"} or ndtype in _INT_DTYPES:
                    hoisted_vec[nid] = val
                elif ndtype == "bool":
                    hoisted_vec_decls.append(
                        (f"vh{nid}", f"{row_ind}const Vec vh{nid} = {val} ? (Vec(0) == Vec(0)) : (Vec(0) != Vec(0));")
                    )
                    hoisted_vec[nid] = f"vh{nid}"
                else:
                    hoisted_vec_decls.append((f"vh{nid}", f"{row_ind}const Vec vh{nid}({val});"))
                    hoisted_vec[nid] = f"vh{nid}"
        j_loop_lines = emit_j_loops(
            row_ind, "0", str(inner), f" + row * {inner}",
            hoisted_vec=hoisted_vec, hoisted_scalar=hoisted_scalar, outer_coords=row_coords,
        )
        j_loop_text = "\n".join(j_loop_lines)
        for vname, decl in hoisted_vec_decls:
            if vname in j_loop_text:
                lines.append(decl)
        if reducing and indexed_gather is None:
            initial = f"-std::numeric_limits<{scalar}>::infinity()" if reduction == "max" else f"{scalar}(0)"
            lines.extend([f"{row_ind}{scalar} total = {initial};", f"{row_ind}Vec accumulated({initial});"])
        elif indexed_gather is not None:
            lines.append(f"{row_ind}{scalar} total;")
        lines.extend(j_loop_lines)
        if reducing:
            lines.append(f"{row_ind}sum_out[row] = total;" if combined is not None else f"{row_ind}out[row] = total;")
        if outer_vec_possible:
            lines.append(f"{s_ind}}}")
            if use_strip_parallel:
                lines.extend(["      }", "    });", "  }"])
            else:
                lines.extend(["    }", "  }"])
        elif use_parallel:
            lines.extend(["      }", "    });", "  }"])
        else:
            lines.extend(["    }", "  }"])
        return lines

    def emit_pipeline(self, root, values, sizes, owned, *, serial: bool = False):
        pipeline = self.pipelines[root]
        region = self.region
        first_node = region.nodes[pipeline.outputs[0]]
        scalar = "float" if first_node.dtype == "float32" else "double"
        vector = f"at::vec::Vectorized<{scalar}>"
        dtype = "at::kFloat" if scalar == "float" else "at::kDouble"
        reuse_map = self.reused_output_maps.get(root, {})
        lines = ["  // fused strip-mined row pipeline"]
        for oid in pipeline.outputs:
            out_node = region.nodes[oid]
            out_shape = "{" + ", ".join(str(sizes[a]) for a in out_node.axes) + "}"
            alloc = f"at::empty({out_shape}, at::TensorOptions().dtype({dtype}))"
            reused_in = reuse_map.get(oid)
            if reused_in is not None:
                alloc = f"({values[reused_in]}.is_contiguous() ? {values[reused_in]} : {alloc})"
                owned.discard(reused_in)
            owned.add(oid)
            lines.append(f"  auto v{oid} = {alloc};")
        lines.append(f"  {{ using Vec = {vector};")
        for oid in pipeline.outputs:
            lines.append(f"    auto* out_{oid} = v{oid}.data_ptr<{scalar}>();")
        for i in pipeline.inputs:
            leaf_ctype = _leaf_ctype(region.nodes[i].dtype, scalar)
            lines.append(f"    const auto* p{i} = {values[i]}.const_data_ptr<{leaf_ctype}>();")

        outer_axes = pipeline.outer_axes
        active_outer = tuple(a for a in outer_axes if sizes[a] > 1)
        outer = math.prod(sizes[a] for a in active_outer) if active_outer else 1

        def _axis_coord(axes, index):
            from .regions import _cpp_name
            coords = {}
            for k, axis in enumerate(axes):
                off = f"offset_{_cpp_name(axis)}"
                if sizes[axis] <= 1:
                    coords[axis] = f"({off})"
                else:
                    divisor = math.prod(sizes[a] for a in axes[k + 1 :])
                    prefix = math.prod(sizes[a] for a in axes[:k])
                    if prefix == 1:
                        term = f"({index} / {divisor})" if divisor > 1 else index
                    elif divisor > 1:
                        term = f"(({index} / {divisor}) % {sizes[axis]})"
                    else:
                        term = f"({index} % {sizes[axis]})"
                    coords[axis] = f"({off} + {term})"
            return coords

        def offset(i, axes, index):
            value = region.nodes[i]
            terms = []
            for k, axis in enumerate(axes):
                if axis in value.axes and sizes[axis] > 1:
                    divisor = math.prod(sizes[a] for a in axes[k + 1 :])
                    prefix = math.prod(sizes[a] for a in axes[:k])
                    if prefix == 1:
                        coord = f"({index} / {divisor})" if divisor > 1 else index
                    elif divisor > 1:
                        coord = f"(({index} / {divisor}) % {sizes[axis]})"
                    else:
                        coord = f"({index} % {sizes[axis]})"
                    terms.append(f"{coord} * {values[i]}.stride({value.axes.index(axis)})")
            return " + ".join(terms) or "0"

        max_inner = 1
        work_per_row = 0
        substep_specs = []
        for sub_k, sub in enumerate(pipeline.substeps):
            g = self.groups[sub.root]
            combined = self.combined_reductions.get(sub.root)
            sub_reducing = g.reduction is not None or combined is not None
            sub_reduction = g.reduction or ("sum" if combined is not None else None)
            step_inner_axes = g.axes[len(outer_axes) :]
            active_step_inner = tuple(a for a in step_inner_axes if sizes[a] > 1)
            step_inner = (
                math.prod(sizes[a] for a in active_step_inner) if active_step_inner else 1
            )
            max_inner = max(max_inner, step_inner)
            work_per_row += step_inner
            is_1d = not sub_reducing and not active_step_inner
            checks = []
            strides: dict[int, str] = {}
            possible_vec = True
            if is_1d:
                for i in g.leaves:
                    if i in pipeline.ephemeral_outputs or i in pipeline.outputs:
                        strides[i] = "1"
                    else:
                        val = region.nodes[i]
                        carries = [a for a in active_outer if a in val.axes]
                        if not carries:
                            strides[i] = "0"
                        elif tuple(carries) == active_outer:
                            strides[i] = f"{values[i]}.stride({val.axes.index(active_outer[-1])})"
                            checks.append(f"({strides[i]} == 1)")
                            for m, ax in enumerate(active_outer[:-1]):
                                expected = math.prod(sizes[a] for a in active_outer[m + 1 :])
                                checks.append(
                                    f"({values[i]}.stride({val.axes.index(ax)}) == {expected})"
                                )
                        else:
                            strides[i] = "strided"
                            possible_vec = False
            else:
                for i in g.leaves:
                    val = region.nodes[i]
                    carries = [a for a in active_step_inner if a in val.axes]
                    if not carries:
                        strides[i] = "0"
                    elif i in pipeline.outputs:
                        strides[i] = "1"
                    else:
                        strides[i] = (
                            f"{values[i]}.stride({val.axes.index(active_step_inner[-1])})"
                        )
                        checks.append(f"({strides[i]} == 1)")
                        for m, ax in enumerate(active_step_inner[:-1]):
                            expected = math.prod(
                                sizes[a] for a in active_step_inner[m + 1 :]
                            )
                            checks.append(
                                f"({values[i]}.stride({val.axes.index(ax)}) == {expected})"
                            )
            vec_expr = (" && ".join(checks) or "true") if possible_vec else "false"
            lines.append(f"    const bool vec_{sub_k} = {vec_expr};")
            outer_vec_possible = False
            outer_strides: dict[int, str] = {}
            has_noncontig_leaf = any(
                strides[i] != "0"
                and i not in pipeline.outputs
                and not self._is_contiguous_node(i)
                for i in g.leaves
            )
            if not is_1d and sub_reducing and active_outer and has_noncontig_leaf and not any(
                region.nodes[nid].op == "axis_index" for nid in g.inside
            ):
                outer_checks = []
                outer_vec_possible = True
                for i in g.leaves:
                    if i in pipeline.ephemeral_outputs:
                        outer_strides[i] = "1"
                    elif i in pipeline.outputs:
                        if strides[i] == "0":
                            outer_strides[i] = "1"
                        else:
                            outer_vec_possible = False
                    else:
                        val = region.nodes[i]
                        carries_o = [a for a in active_outer if a in val.axes]
                        if not carries_o:
                            outer_strides[i] = "0"
                        elif tuple(carries_o) == active_outer:
                            outer_strides[i] = (
                                f"{values[i]}.stride({val.axes.index(active_outer[-1])})"
                            )
                            outer_checks.append(f"({outer_strides[i]} == 1)")
                            for m, ax in enumerate(active_outer[:-1]):
                                expected = math.prod(
                                    sizes[a] for a in active_outer[m + 1 :]
                                )
                                outer_checks.append(
                                    f"({values[i]}.stride({val.axes.index(ax)}) == {expected})"
                                )
                        else:
                            outer_vec_possible = False
                if outer_vec_possible:
                    outer_vec_expr = " && ".join(outer_checks) or "true"
                    lines.append(f"    const bool outer_vec_{sub_k} = {outer_vec_expr};")
            substep_specs.append(
                (
                    sub_k,
                    sub,
                    g,
                    combined,
                    sub_reducing,
                    sub_reduction,
                    active_step_inner,
                    step_inner,
                    is_1d,
                    strides,
                    outer_vec_possible,
                    outer_strides,
                )
            )

        strip = 1 if outer == 1 else min(outer, 16 if max_inner <= 1024 else 8)
        num_strips = (outer + strip - 1) // strip
        rows_per_task = max(
            strip, ((max(1, 32768 // max(work_per_row, 1)) + strip - 1) // strip) * strip
        )
        strip_grain = max(1, rows_per_task // strip)
        use_parallel = (not serial) and (num_strips > strip_grain)
        if use_parallel:
            lines.extend(
                [
                    f"    at::parallel_for(0, {num_strips}, {strip_grain}, [&](int64_t s_begin, int64_t s_end) {{",
                    "      for (int64_t s_idx = s_begin; s_idx < s_end; ++s_idx) {",
                    f"        const int64_t row0 = s_idx * {strip};",
                    f"        const int64_t strip_len = std::min<int64_t>({strip}, {outer} - row0);",
                ]
            )
            base_indent = "        "
        else:
            lines.extend(
                [
                    f"    for (int64_t row0 = 0; row0 < {outer}; row0 += {strip}) {{",
                    f"      const int64_t strip_len = std::min<int64_t>({strip}, {outer} - row0);",
                ]
            )
            base_indent = "      "

        for oid in sorted(pipeline.ephemeral_outputs):
            lines.append(f"{base_indent}alignas(64) {scalar} scratch_{oid}[{strip}];")

        for (
            sub_k,
            sub,
            g,
            combined,
            sub_reducing,
            sub_reduction,
            active_step_inner,
            step_inner,
            is_1d,
            strides,
            outer_vec_possible,
            outer_strides,
        ) in substep_specs:
            lines.append(f"{base_indent}{{")
            ind = base_indent + "  "
            if is_1d:
                lines.append(f"{ind}int64_t j = 0;")
                if strip > 1:
                    lines.append(
                        f"{ind}if (vec_{sub_k}) for (; j + Vec::size() <= strip_len; j += Vec::size()) {{"
                    )
                    for i in g.leaves:
                        if i in pipeline.ephemeral_outputs:
                            lines.append(f"{ind}  Vec a{i} = Vec::loadu(scratch_{i} + j);")
                        elif i in pipeline.outputs:
                            lines.append(
                                f"{ind}  Vec a{i} = Vec::loadu(out_{i} + row0 + j);"
                            )
                        elif region.nodes[i].dtype == "bool":
                            if strides[i] == "0":
                                lines.append(f"{ind}  Vec a{i} = p{i}[0] ? (Vec(0) == Vec(0)) : (Vec(0) != Vec(0));")
                            else:
                                lines.append(f"{ind}  {scalar} b{i}[Vec::size()]; for (int lane = 0; lane < Vec::size(); ++lane) b{i}[lane] = p{i}[row0 + j + lane] ? {scalar}(1) : {scalar}(0); Vec a{i} = (Vec::loadu(b{i}) != Vec(0));")
                        elif strides[i] == "0":
                            lines.append(f"{ind}  Vec a{i} = Vec(p{i}[0]);")
                        else:
                            lines.append(f"{ind}  Vec a{i} = Vec::loadu(p{i} + row0 + j);")
                    expr_lines, expressions = self.expressions(
                        g, vector=True, scalar=scalar
                    )
                    lines.extend(f"{ind}  {line}" for line in expr_lines)
                    for oid, expr in zip(g.roots, expressions, strict=True):
                        if oid in pipeline.ephemeral_outputs:
                            lines.append(f"{ind}  ({expr}).store(scratch_{oid} + j);")
                        else:
                            lines.append(f"{ind}  ({expr}).store(out_{oid} + row0 + j);")
                    lines.append(f"{ind}}}")
                lines.append(f"{ind}for (; j < strip_len; ++j) {{")
                for i in g.leaves:
                    if i in pipeline.ephemeral_outputs:
                        lines.append(f"{ind}  {scalar} a{i} = scratch_{i}[j];")
                    elif i in pipeline.outputs:
                        lines.append(f"{ind}  {scalar} a{i} = out_{i}[row0 + j];")
                    else:
                        leaf_ctype = "bool" if region.nodes[i].dtype == "bool" else scalar
                        lines.append(
                            f"{ind}  {leaf_ctype} a{i} = p{i}[{offset(i, outer_axes, '(row0 + j)')}];"
                        )
                expr_lines, expressions = self.expressions(
                    g, vector=False, scalar=scalar
                )
                lines.extend(f"{ind}  {line}" for line in expr_lines)
                for oid, expr in zip(g.roots, expressions, strict=True):
                    if oid in pipeline.ephemeral_outputs:
                        lines.append(f"{ind}  scratch_{oid}[j] = {expr};")
                    else:
                        lines.append(f"{ind}  out_{oid}[row0 + j] = {expr};")
                lines.append(f"{ind}}}")
            else:
                lines.append(f"{ind}int64_t r_idx = 0;")
                if outer_vec_possible and strip > 1:
                    initial = (
                        f"-std::numeric_limits<{scalar}>::infinity()"
                        if sub_reduction == "max"
                        else f"{scalar}(0)"
                    )
                    lines.append(
                        f"{ind}if (!vec_{sub_k} && outer_vec_{sub_k}) for (; r_idx + Vec::size() <= strip_len; r_idx += Vec::size()) {{"
                    )
                    oind = ind + "  "
                    lines.append(f"{oind}Vec accumulated({initial});")
                    lines.append(f"{oind}for (int64_t j = 0; j < {step_inner}; ++j) {{")
                    jind = oind + "  "
                    for i in g.leaves:
                        if i in pipeline.ephemeral_outputs:
                            lines.append(f"{jind}Vec a{i} = Vec::loadu(scratch_{i} + r_idx);")
                        elif i in pipeline.outputs:
                            lines.append(f"{jind}Vec a{i} = Vec::loadu(out_{i} + row0 + r_idx);")
                        elif region.nodes[i].dtype == "bool":
                            if outer_strides[i] == "0":
                                lines.append(f"{jind}Vec a{i} = p{i}[{offset(i, active_step_inner, 'j')}] ? (Vec(0) == Vec(0)) : (Vec(0) != Vec(0));")
                            else:
                                lines.append(f"{jind}const auto* q{i} = p{i} + ({offset(i, active_step_inner, 'j')}) + row0 + r_idx;")
                                lines.append(f"{jind}{scalar} b{i}[Vec::size()]; for (int lane = 0; lane < Vec::size(); ++lane) b{i}[lane] = q{i}[lane] ? {scalar}(1) : {scalar}(0); Vec a{i} = (Vec::loadu(b{i}) != Vec(0));")
                        elif outer_strides[i] == "0":
                            lines.append(f"{jind}Vec a{i} = Vec(p{i}[{offset(i, active_step_inner, 'j')}]);")
                        else:
                            lines.append(
                                f"{jind}Vec a{i} = Vec::loadu(p{i} + ({offset(i, active_step_inner, 'j')}) + row0 + r_idx);"
                            )
                    expr_lines, expressions = self.expressions(
                        g, vector=True, scalar=scalar
                    )
                    lines.extend(f"{jind}{line}" for line in expr_lines)
                    expression = expressions[0]
                    if combined is not None:
                        lines.append(f"{jind}{scalar} out_lanes[Vec::size()];")
                        lines.append(f"{jind}({expression}).store(out_lanes);")
                        lines.append(
                            f"{jind}for (int lane = 0; lane < Vec::size(); ++lane) out_{g.root}[(row0 + r_idx + lane) * {step_inner} + j] = out_lanes[lane];"
                        )
                    if sub_reduction == "sum":
                        lines.append(f"{jind}accumulated = accumulated + {expression};")
                    elif sub_reduction == "max":
                        lines.append(
                            f"{jind}accumulated = at::vec::maximum(accumulated, {expression});"
                        )
                    lines.append(f"{oind}}}")
                    target_oid = combined if combined is not None else g.root
                    if target_oid in pipeline.ephemeral_outputs:
                        lines.append(f"{oind}accumulated.store(scratch_{target_oid} + r_idx);")
                    else:
                        lines.append(f"{oind}accumulated.store(out_{target_oid} + row0 + r_idx);")
                    lines.append(f"{ind}}}")
                lines.append(f"{ind}for (; r_idx < strip_len; ++r_idx) {{")
                rind = ind + "  "
                lines.append(f"{rind}const int64_t row = row0 + r_idx;")
                for i in g.leaves:
                    if i in pipeline.ephemeral_outputs:
                        lines.append(f"{rind}const auto* r{i} = scratch_{i} + r_idx;")
                    elif i in pipeline.outputs:
                        if strides[i] == "0":
                            lines.append(f"{rind}const auto* r{i} = out_{i} + row;")
                        else:
                            lines.append(
                                f"{rind}const auto* r{i} = out_{i} + row * {step_inner};"
                            )
                    else:
                        lines.append(
                            f"{rind}const auto* r{i} = p{i} + ({offset(i, outer_axes, 'row')});"
                        )
                inner_axis_set = set(active_step_inner)
                can_hoist = step_inner > 1
                invariant_leaves = (
                    {i for i in g.leaves if strides[i] == "0"} if can_hoist else set()
                )
                invariant_inside: set[int] = set()
                if can_hoist and invariant_leaves:
                    for nid in g.inside:
                        n_node = region.nodes[nid]
                        if set(n_node.axes).isdisjoint(inner_axis_set) and all(
                            inp in invariant_leaves or inp in invariant_inside
                            for inp in n_node.inputs
                        ):
                            invariant_inside.add(nid)
                hoisted_scalar: dict[int, str] = {}
                hoisted_vec: dict[int, str] = {}
                hoisted_vec_decls: list[tuple[str, str]] = []
                row_coords = _axis_coord(outer_axes, "row")
                if invariant_leaves and step_inner > 1:
                    for i in sorted(invariant_leaves):
                        leaf_ctype = _leaf_ctype(region.nodes[i].dtype, scalar)
                        lines.append(f"{rind}const {leaf_ctype} s{i} = r{i}[0];")
                        hoisted_scalar[i] = f"s{i}"
                    inner_needed = set(g.roots) | {
                        inp
                        for nid in g.inside
                        if nid not in invariant_inside
                        for inp in region.nodes[nid].inputs
                    }
                    if g.dot:
                        inner_needed.update(region.nodes[g.root].inputs)
                    elif g.reduction:
                        inner_needed.add(region.nodes[g.root].inputs[0])
                    hoisted_lines, hoisted_values = self.hoisted_expressions(
                        invariant_inside, hoisted_scalar, scalar=scalar, axis_coords=row_coords
                    )
                    lines.extend(f"{rind}{line}" for line in hoisted_lines)
                    hoisted_scalar.update(hoisted_values)
                    for nid in sorted(
                        inner_needed & (invariant_leaves | invariant_inside)
                    ):
                        val = hoisted_scalar[nid]
                        ndtype = region.nodes[nid].dtype
                        if val in {"true", "false"} or ndtype in _INT_DTYPES:
                            hoisted_vec[nid] = val
                        elif ndtype == "bool":
                            hoisted_vec_decls.append(
                                (f"vh{nid}", f"{rind}const Vec vh{nid} = {val} ? (Vec(0) == Vec(0)) : (Vec(0) != Vec(0));")
                            )
                            hoisted_vec[nid] = f"vh{nid}"
                        else:
                            hoisted_vec_decls.append((f"vh{nid}", f"{rind}const Vec vh{nid}({val});"))
                            hoisted_vec[nid] = f"vh{nid}"
                j_body: list[str] = []
                sub_gather = (
                    discover_indexed_gather(region, g.root)
                    if sub_reducing and combined is None and len(active_step_inner) == 1 and sub_reduction in {"sum", "max"}
                    else None
                )
                if sub_gather is not None and sub_gather.axis != active_step_inner[0]:
                    sub_gather = None
                if sub_gather is not None:
                    from .regions import _cpp_name, _number
                    g_axis = sub_gather.axis
                    def _sub_leaves(target_id: int) -> set[int]:
                        seen_n: set[int] = set()
                        found: set[int] = set()
                        stack = [target_id]
                        while stack:
                            cur = stack.pop()
                            if cur in seen_n:
                                continue
                            seen_n.add(cur)
                            if cur in g.leaves:
                                found.add(cur)
                            elif cur in g.inside:
                                stack.extend(region.nodes[cur].inputs)
                        return found
                    idx_leaves = _sub_leaves(sub_gather.index_id)
                    for i in sorted(idx_leaves):
                        if i not in invariant_leaves:
                            leaf_ctype = _leaf_ctype(region.nodes[i].dtype, scalar)
                            j_body.append(f"{rind}{leaf_ctype} a{i} = r{i}[0];")
                    idx_lines, (idx_expr,) = self.expressions(
                        g, vector=False, scalar=scalar, precomputed=hoisted_scalar,
                        axis_coords=row_coords, override_roots=(sub_gather.index_id,),
                    )
                    j_body.extend(f"{rind}{line}" for line in idx_lines)
                    j_body.append(f"{rind}const int64_t k_idx = ({idx_expr}) - offset_{_cpp_name(g_axis)};")
                    j_body.append(f"{rind}{scalar} total = {scalar}({_number(sub_gather.identity)});")
                    j_body.append(f"{rind}if (k_idx >= 0 && k_idx < {step_inner}) {{")
                    val_leaves = _sub_leaves(sub_gather.value_id)
                    val_coords = dict(row_coords)
                    val_coords[g_axis] = f"(offset_{_cpp_name(g_axis)} + k_idx)"
                    for i in sorted(val_leaves):
                        if i not in invariant_leaves and i not in idx_leaves:
                            idx_off = "k_idx" if i in pipeline.outputs else offset(i, active_step_inner, "k_idx")
                            leaf_ctype = _leaf_ctype(region.nodes[i].dtype, scalar)
                            j_body.append(f"{rind}  {leaf_ctype} a{i} = r{i}[{idx_off}];")
                    val_lines, (val_expr,) = self.expressions(
                        g, vector=False, scalar=scalar, precomputed=hoisted_scalar,
                        axis_coords=val_coords, override_roots=(sub_gather.value_id,),
                    )
                    j_body.extend(f"{rind}  {line}" for line in val_lines)
                    j_body.append(f"{rind}  total = {val_expr};")
                    j_body.append(f"{rind}}}")
                    target_oid = g.root
                    if target_oid in pipeline.ephemeral_outputs:
                        j_body.append(f"{rind}scratch_{target_oid}[r_idx] = total;")
                    else:
                        j_body.append(f"{rind}out_{target_oid}[row] = total;")
                    lines.extend(j_body)
                    lines.append(f"{ind}}}")
                    lines.append(f"{base_indent}}}")
                    continue
                if sub_reducing:
                    initial = (
                        f"-std::numeric_limits<{scalar}>::infinity()"
                        if sub_reduction == "max"
                        else f"{scalar}(0)"
                    )
                    j_body.extend(
                        [
                            f"{rind}{scalar} total = {initial};",
                            f"{rind}Vec accumulated({initial});",
                        ]
                    )
                j_body.append(f"{rind}int64_t j = 0;")
                from .regions import _cpp_name
                step_inner_axes = g.axes[len(outer_axes) :]
                vec_coords = dict(row_coords)
                for ax in step_inner_axes:
                    if ax in active_step_inner:
                        vec_coords[ax] = f"(offset_{_cpp_name(ax)} + j + lane)"
                    else:
                        vec_coords[ax] = f"(offset_{_cpp_name(ax)})"
                scalar_coords = dict(row_coords)
                scalar_coords.update(_axis_coord(step_inner_axes, "j"))
                sub_inner_vec_axis = (active_step_inner[0], step_inner) if len(active_step_inner) == 1 else None
                if step_inner > 1:
                    j_body.append(
                        f"{rind}if (vec_{sub_k}) for (; j + Vec::size() <= {step_inner}; j += Vec::size()) {{"
                    )
                    vec_pre = dict(hoisted_vec)
                    for i in g.leaves:
                        if i not in invariant_leaves:
                            ldtype = region.nodes[i].dtype
                            if ldtype in _INT_DTYPES:
                                vec_pre[i] = f"r{i}[0]" if strides[i] == "0" else f"r{i}[j + lane]"
                            elif ldtype == "bool":
                                if strides[i] == "0":
                                    j_body.append(f"{rind}  Vec a{i} = r{i}[0] ? (Vec(0) == Vec(0)) : (Vec(0) != Vec(0));")
                                else:
                                    j_body.append(f"{rind}  {scalar} b{i}[Vec::size()]; for (int lane = 0; lane < Vec::size(); ++lane) b{i}[lane] = r{i}[j + lane] ? {scalar}(1) : {scalar}(0); Vec a{i} = (Vec::loadu(b{i}) != Vec(0));")
                            else:
                                j_body.append(
                                    f"{rind}  Vec a{i} = "
                                    + (
                                        f"Vec(r{i}[0]);"
                                        if strides[i] == "0"
                                        else f"Vec::loadu(r{i} + j);"
                                    )
                                )
                    expr_lines, expressions = self.expressions(
                        g, vector=True, scalar=scalar, precomputed=vec_pre,
                        axis_coords=vec_coords, inner_vec_axis=sub_inner_vec_axis,
                    )
                    j_body.extend(f"{rind}  {line}" for line in expr_lines)
                    expression = expressions[0]
                    if combined is not None:
                        j_body.append(
                            f"{rind}  ({expression}).store(out_{g.root} + row * {step_inner} + j);"
                        )
                    if sub_reduction == "sum":
                        j_body.append(f"{rind}  accumulated = accumulated + {expression};")
                    elif sub_reduction == "max":
                        j_body.append(
                            f"{rind}  accumulated = at::vec::maximum(accumulated, {expression});"
                        )
                    else:
                        for oid, expr in zip(g.roots, expressions, strict=True):
                            j_body.append(
                                f"{rind}  ({expr}).store(out_{oid} + row * {step_inner} + j);"
                            )
                    j_body.append(f"{rind}}}")
                j_body_text = "\n".join(j_body)
                for vname, decl in hoisted_vec_decls:
                    if vname in j_body_text:
                        lines.append(decl)
                lines.extend(j_body)
                if sub_reducing:
                    lines.extend(
                        [
                            f"{rind}{scalar} lanes[Vec::size()];",
                            f"{rind}accumulated.store(lanes);",
                            f"{rind}for (int lane = 0; lane < Vec::size(); ++lane) {{",
                        ]
                    )
                    lines.append(
                        f"{rind}  total += lanes[lane];"
                        if sub_reduction == "sum"
                        else f"{rind}  total = std::isnan(lanes[lane]) || lanes[lane] > total ? lanes[lane] : total;"
                    )
                    lines.append(f"{rind}}}")
                lines.append(f"{rind}for (; j < {step_inner}; ++j) {{")
                for i in g.leaves:
                    if i not in invariant_leaves:
                        idx_expr = (
                            "j"
                            if i in pipeline.outputs
                            else offset(i, active_step_inner, "j")
                        )
                        leaf_ctype = _leaf_ctype(region.nodes[i].dtype, scalar)
                        lines.append(f"{rind}  {leaf_ctype} a{i} = r{i}[{idx_expr}];")
                expr_lines, expressions = self.expressions(
                    g, vector=False, scalar=scalar, precomputed=hoisted_scalar, axis_coords=scalar_coords
                )
                lines.extend(f"{rind}  {line}" for line in expr_lines)
                expression = expressions[0]
                if combined is not None:
                    lines.append(
                        f"{rind}  (out_{g.root} + row * {step_inner})[j] = {expression};"
                    )
                if sub_reduction == "sum":
                    lines.append(f"{rind}  total += {expression};")
                elif sub_reduction == "max":
                    lines.append(
                        f"{rind}  auto item = {expression}; total = std::isnan(item) || item > total ? item : total;"
                    )
                else:
                    for oid, expr in zip(g.roots, expressions, strict=True):
                        lines.append(
                            f"{rind}  (out_{oid} + row * {step_inner})[j] = {expr};"
                        )
                lines.append(f"{rind}}}")
                if sub_reducing:
                    target_oid = combined if combined is not None else g.root
                    if target_oid in pipeline.ephemeral_outputs:
                        lines.append(f"{rind}scratch_{target_oid}[r_idx] = total;")
                    else:
                        lines.append(f"{rind}out_{target_oid}[row] = total;")
                lines.append(f"{ind}}}")
            lines.append(f"{base_indent}}}")

        if use_parallel:
            lines.extend(["      }", "    });", "  }"])
        else:
            lines.extend(["    }", "  }"])
        return lines

    def hoisted_expressions(self, node_ids, leaf_values, *, scalar, axis_coords=None):
        from .regions import _number
        values = dict(leaf_values)
        lines = []
        nodes = self.region.nodes

        def constant(value, dtype=None):
            if dtype in _INT_DTYPES:
                return f"int64_t({int(value)})"
            return f"{scalar}({_number(value)})"

        for i in sorted(node_ids):
            n = nodes[i]
            x = [values[k] for k in n.inputs]
            op = n.op
            if op == "axis_index":
                axis = str(n.attribute("axis"))
                values[i] = axis_coords[axis] if axis_coords and axis in axis_coords else "int64_t(0)"
                continue
            if op in _CONSTANT:
                if op == "domain_valid":
                    expression = "true"
                elif n.dtype == "bool":
                    expression = "true" if dict(n.attributes).get("value", 0) else "false"
                else:
                    expression = constant(0 if op == "zero" else n.attribute("value"), n.dtype)
                values[i] = expression
                continue
            elif op in _BINARY - {"minimum", "maximum"}:
                symbol = {"add": "+", "subtract": "-", "multiply": "*", "divide": "/"}[op]
                expression = f"({x[0]} {symbol} {x[1]})"
            elif op in {"minimum", "maximum"}:
                function = "min" if op == "minimum" else "max"
                expression = f"(std::isnan({x[0]}) ? {x[0]} : (std::isnan({x[1]}) ? {x[1]} : std::{function}({x[0]}, {x[1]})))"
            elif op.startswith("compare_"):
                name = op.removeprefix("compare_")
                cmp = {"eq": "==", "equal": "==", "ne": "!=", "not_equal": "!=", "lt": "<", "less": "<", "le": "<=", "less_equal": "<=", "gt": ">", "greater": ">", "ge": ">=", "greater_equal": ">="}[name]
                expression = f"({x[0]} {cmp} {x[1]})"
            elif op in _SELECT:
                if x[0] in {"true", "false"}:
                    expression = x[1] if x[0] == "true" else x[2]
                elif x[1] == x[2]:
                    expression = x[1]
                elif n.dtype == "bool" and x[1] == "true" and x[2] == "false":
                    expression = x[0]
                elif n.dtype == "bool" and x[1] == "false" and x[2] == "true":
                    expression = f"(!{x[0]})"
                else:
                    expression = f"({x[0]} ? {x[1]} : {x[2]})"
            elif op == "stop_gradient":
                expression = x[0]
            elif op == "neg":
                expression = f"(-{x[0]})"
            elif op == "sigmoid":
                expression = f"({constant(1)} / ({constant(1)} + std::exp(-{x[0]})))"
            elif op == "rsqrt":
                expression = f"({constant(1)} / std::sqrt({x[0]}))"
            elif op in {"logical_and", "logical_or", "logical_not"}:
                symbol = {"logical_and": "&&", "logical_or": "||", "logical_not": "!"}[op]
                if op == "logical_not" and x[0] in {"true", "false"}:
                    expression = "false" if x[0] == "true" else "true"
                elif op == "logical_and" and any(a in {"true", "false"} for a in x):
                    expression = "false" if "false" in x else next((a for a in x if a != "true"), "true")
                elif op == "logical_or" and any(a in {"true", "false"} for a in x):
                    expression = "true" if "true" in x else next((a for a in x if a != "false"), "false")
                else:
                    expression = f"({symbol}{x[0]})" if len(x) == 1 else f"({x[0]} {symbol} {x[1]})"
            else:
                expression = f"std::{op}({x[0]})"
            name = f"h{i}"
            lines.append(f"const auto {name} = {expression};")
            values[i] = name
        return lines, values

    def expressions(
        self,
        group,
        *,
        vector,
        scalar,
        precomputed=None,
        axis_coords=None,
        override_roots=None,
        inner_vec_axis=None,
    ):
        from .regions import _cpp_name, _number
        values = {i: f"a{i}" for i in group.leaves}
        if precomputed:
            values.update(precomputed)
        lines = []
        nodes = self.region.nodes
        def constant(value, dtype=None):
            if dtype in _INT_DTYPES:
                return f"int64_t({int(value)})"
            return f"{'Vec' if vector else scalar}({_number(value)})"
        def get(i):
            if i in values:
                return values[i]
            n = nodes[i]
            x = [get(k) for k in n.inputs]
            op = n.op
            if op == "axis_index":
                axis = str(n.attribute("axis"))
                values[i] = axis_coords[axis] if axis_coords and axis in axis_coords else "int64_t(0)"
                return values[i]
            if op in _CONSTANT:
                if op == "domain_valid":
                    expression = "true"
                elif n.dtype == "bool":
                    expression = "true" if dict(n.attributes).get("value", 0) else "false"
                else:
                    expression = constant(0 if op == "zero" else n.attribute("value"), n.dtype)
            elif op in _BINARY - {"minimum", "maximum"}:
                symbol = {"add": "+", "subtract": "-", "multiply": "*", "divide": "/"}[op]
                expression = f"({x[0]} {symbol} {x[1]})"
            elif op in {"minimum", "maximum"}:
                function = "min" if op == "minimum" else "max"
                expression = (f"at::vec::{op}({x[0]}, {x[1]})" if vector else
                              f"(std::isnan({x[0]}) ? {x[0]} : (std::isnan({x[1]}) ? {x[1]} : std::{function}({x[0]}, {x[1]})))")
            elif op.startswith("compare_"):
                name = op.removeprefix("compare_")
                cmp = {"eq": "==", "equal": "==", "ne": "!=", "not_equal": "!=", "lt": "<", "less": "<", "le": "<=", "less_equal": "<=", "gt": ">", "greater": ">", "ge": ">=", "greater_equal": ">="}[name]
                if vector and nodes[n.inputs[0]].dtype in _INT_DTYPES:
                    max_exact = (1 << 53) if scalar == "double" else (1 << 24)
                    emitted_arange = False
                    if inner_vec_axis is not None and inner_vec_axis[1] <= max_exact:
                        iv_axis, iv_size = inner_vec_axis
                        lhs_node, rhs_node = nodes[n.inputs[0]], nodes[n.inputs[1]]
                        if (
                            lhs_node.op == "axis_index"
                            and str(lhs_node.attribute("axis")) == iv_axis
                            and iv_axis not in rhs_node.axes
                        ):
                            limit = f"std::clamp<int64_t>(({x[1]}) - offset_{_cpp_name(iv_axis)}, -1, {iv_size})"
                            expression = f"(Vec::arange({scalar}(j), {scalar}(1)) {cmp} Vec({scalar}({limit})))"
                            emitted_arange = True
                        elif (
                            rhs_node.op == "axis_index"
                            and str(rhs_node.attribute("axis")) == iv_axis
                            and iv_axis not in lhs_node.axes
                        ):
                            limit = f"std::clamp<int64_t>(({x[0]}) - offset_{_cpp_name(iv_axis)}, -1, {iv_size})"
                            expression = f"(Vec({scalar}({limit})) {cmp} Vec::arange({scalar}(j), {scalar}(1)))"
                            emitted_arange = True
                    if not emitted_arange:
                        lines.append(
                            f"{scalar} m{i}[Vec::size()]; for (int lane = 0; lane < Vec::size(); ++lane) "
                            f"m{i}[lane] = (({x[0]}) {cmp} ({x[1]})) ? {scalar}(1) : {scalar}(0);"
                        )
                        expression = f"(Vec::loadu(m{i}) != Vec(0))"
                else:
                    expression = f"({x[0]} {cmp} {x[1]})"
            elif op in _SELECT:
                if x[0] in {"true", "false"}:
                    expression = x[1] if x[0] == "true" else x[2]
                elif x[1] == x[2]:
                    expression = x[1]
                elif n.dtype == "bool" and x[1] == "true" and x[2] == "false":
                    expression = x[0]
                elif n.dtype == "bool" and x[1] == "false" and x[2] == "true":
                    expression = f"(~{x[0]})" if vector else f"(!{x[0]})"
                else:
                    if vector and n.dtype == "bool":
                        # SIMD predicates are all-bits masks, not floating 0/1.
                        # A selected true value must remain a mask when this
                        # boolean expression controls another blend or bitwise op.
                        def mask(value):
                            if value == "true":
                                return "(Vec(0) == Vec(0))"
                            if value == "false":
                                return "(Vec(0) != Vec(0))"
                            return value
                        expression = f"Vec::blendv({mask(x[2])}, {mask(x[1])}, {mask(x[0])})"
                    else:
                        expression = (f"Vec::blendv({x[2]}, {x[1]}, {x[0]})" if vector else f"({x[0]} ? {x[1]} : {x[2]})")
            elif op == "stop_gradient":
                expression = x[0]
            elif op == "neg":
                expression = f"(-{x[0]})"
            elif op == "sigmoid":
                exponential = f"(-{x[0]}).exp()" if vector else f"std::exp(-{x[0]})"
                expression = f"({constant(1)} / ({constant(1)} + {exponential}))"
            elif op == "rsqrt":
                expression = f"({constant(1)} / " + (f"{x[0]}.sqrt())" if vector else f"std::sqrt({x[0]}))")
            elif op in {"logical_and", "logical_or", "logical_not"}:
                symbol = {"logical_and": "&" if vector else "&&", "logical_or": "|" if vector else "||", "logical_not": "~" if vector else "!"}[op]
                if op == "logical_not" and x[0] in {"true", "false"}:
                    expression = "false" if x[0] == "true" else "true"
                elif op == "logical_and" and any(a in {"true", "false"} for a in x):
                    expression = "false" if "false" in x else next((a for a in x if a != "true"), "true")
                elif op == "logical_or" and any(a in {"true", "false"} for a in x):
                    expression = "true" if "true" in x else next((a for a in x if a != "false"), "false")
                else:
                    expression = f"({symbol}{x[0]})" if len(x) == 1 else f"({x[0]} {symbol} {x[1]})"
            else:
                expression = f"{x[0]}.{op}()" if vector else f"std::{op}({x[0]})"
            if op in _CONSTANT or (vector and n.dtype in _INT_DTYPES):
                values[i] = expression
            else:
                if vector and n.dtype == "bool" and expression in {"true", "false"}:
                    expression = "(Vec(0) == Vec(0))" if expression == "true" else "(Vec(0) != Vec(0))"
                name = f"e{i}"
                lines.append(f"auto {name} = {expression};")
                values[i] = name
            return values[i]
        if override_roots is not None:
            return lines, tuple(get(r) for r in override_roots)
        if group.dot:
            root = nodes[group.root]
            return lines, (f"({get(root.inputs[0])} * {get(root.inputs[1])})",)
        if group.reduction:
            return lines, (get(nodes[group.root].inputs[0]),)
        return lines, tuple(get(r) for r in group.roots)
