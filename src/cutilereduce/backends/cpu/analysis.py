"""Cost the CPU realization, using the emitter's fusion/storage decisions."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from functools import lru_cache

from cutilereduce.core import symbolic as sym
from cutilereduce.ir.core import TensorRegion, resolve_axis_aliases
from cutilereduce.ir.cost import (
    KernelCost, OperationCost, RegionCost, RegionRealizationCost,
    analyze_operation, elements,
)
from cutilereduce.ir.facts import analyze_region_facts
from .realization import realize_cpu_region


def analyze_cpu_region(region: TensorRegion, extents=None, *, implementation=None) -> RegionCost:
    """Symbolic CPU kernel work, traffic, allocations and retained storage.

    Native groups count inlined operations at their actual loop domain, including
    duplicated cheap producers. Fused row sums/dots are counted once. ATen fallback
    operations retain dense estimates; internal library packing is not inferred.
    """
    alias_names = {alias for alias, _ in region.axis_aliases}
    base_sizes = {a: sym.Symbol(a) for a in region.axes if a not in alias_names}
    base_sizes.update(extents or {})
    sizes = resolve_axis_aliases(region.axis_aliases, base_sizes)
    implementation = implementation or realize_cpu_region(region)
    if implementation.region is not region:
        raise ValueError("CPU realization belongs to another region")
    plan = implementation.fusion.plan
    active_region = plan.region
    facts = analyze_region_facts(active_region)
    logical = facts.cost.subs(sizes)
    contraction_facts = {c.node_id: c for c in facts.contractions}
    nodes = active_region.nodes
    storage = {i: i for _, i in active_region.arguments}
    retained = {}
    kernels = []
    peaks = [0]

    def size(i):
        return facts.values[i].nbytes(sizes)

    def _group_work(group, step_root, inside_ids):
        w = OperationCost()
        g_node = nodes[step_root]
        g_count = elements(group.axes, sizes)
        for i in inside_ids:
            inline = nodes[i]
            if inline.op in {"constant", "full", "zero", "domain_valid", "stop_gradient"}:
                continue
            w += analyze_operation(replace(inline, axes=group.axes), nodes, sizes)
        if group.dot:
            w += OperationCost(arithmetic=g_count)
        if group.reduction:
            w += OperationCost(reduction_ops=elements(g_node.axes, sizes) *
                               sym.SaturateSub(elements(group.reduce_axes, sizes), 1))
        if step_root in plan.combined_reductions:
            reduction = nodes[plan.combined_reductions[step_root]]
            w += OperationCost(reduction_ops=elements(reduction.axes, sizes) *
                               sym.SaturateSub(elements(reduction.attribute("over"), sizes), 1))
        return w, g_count

    for step in plan.steps:
        node = nodes[step.root]
        group = plan.groups.get(step.root)
        pipeline = plan.pipelines.get(step.root)
        work = OperationCost()
        if pipeline is not None:
            count = 0
            for sub in pipeline.substeps:
                sub_w, sub_c = _group_work(plan.groups[sub.root], sub.root, sub.inside)
                work += sub_w
                count += sub_c
        elif group is not None:
            work, count = _group_work(group, step.root, step.inside)
        else:
            count = elements(node.axes, sizes)
            work = analyze_operation(node, nodes, sizes)
        reads = sum(size(i) for i in dict.fromkeys(step.inputs))
        writes = sum(size(i) for i in step.outputs) if step.kind != "alias" else 0
        allocated = 0
        reuse_dict = dict(step.reused_map)
        if step.reused_from is not None and not reuse_dict:
            reuse_dict[step.root] = step.reused_from

        def working_footprint(tid):
            full_bytes = size(tid)
            if pipeline is not None and nodes[tid].axes[:len(pipeline.outer_axes)] == pipeline.outer_axes:
                outer_elems = sym.Max(1, elements(pipeline.outer_axes, sizes))
                strip_elems = sym.Min(outer_elems, 16)
                return full_bytes * strip_elems / outer_elems
            return full_bytes

        touched = {storage.get(i, i): working_footprint(i) for i in step.inputs}
        for i in step.outputs:
            if step.kind == "alias":
                storage[i] = storage.get(step.inputs[0], step.inputs[0])
            elif i in reuse_dict:
                storage[i] = storage[reuse_dict[i]]
            else:
                storage[i] = i
                allocated += size(i)
                retained[i] = size(i)
            touched[storage[i]] = sym.Max(touched.get(storage[i], 0), working_footprint(i))
        shape = ()
        if step.kind == "gemm":
            dimensions = contraction_facts[node.id].dimensions(sizes)
            shape = tuple(dimensions[role] for role in ("B", "M", "N", "K"))
        kernels.append(KernelCost(step.kind, work, reads, writes, allocated,
                                  sum(touched.values()), count, shape, step.reused_from,
                                  step.outputs, tuple(reuse_dict)))
        peaks.append(sum(retained.values()))
    realization = RegionRealizationCost(tuple(kernels), sym.Max(*peaks))
    return RegionCost(sum((k.work for k in kernels), OperationCost()),
                      logical.argument_bytes, logical.result_bytes,
                      realization.peak_owned_bytes,
                      "CPU fusion groups and last-use reuse; retained Tensor locals; dense ATen fallback estimates",
                      realization)


@dataclass(frozen=True)
class CpuCostModel:
    """Transparent throughput/latency priors, not fitted attention tile scores.

    Rates are per core except shared LLC/DRAM and atomics. Cache penalties are
    soft slowdown priors for throughput calibrated in cache. Unknown capacities
    disable their penalties. These assumptions are serialized with each sweep.
    """

    workers: int = 1
    vector_lanes: int = 8
    l2_bytes: int | None = None
    l3_bytes: int | None = None
    gemm_flops_per_second: float = 64e9
    scalar_ops_per_second: float = 32e9
    transcendental_ops_per_second: float = 5e8
    l2_bytes_per_second: float = 100e9
    l3_bytes_per_second: float = 40e9
    memory_bytes_per_second: float = 20e9
    native_call_seconds: float = 2.5e-7
    aten_call_seconds: float = 2e-6
    gemm_call_seconds: float = 3e-6
    allocation_seconds: float = 5e-7
    region_call_seconds: float = 2.5e-7
    atomic_updates_per_second: float = 50e6
    l2_slowdown: float = 0.5
    l3_slowdown: float = 0.75

    def __post_init__(self):
        import math
        if self.workers <= 0 or self.vector_lanes <= 0:
            raise ValueError("workers and vector_lanes must be positive")
        for name, value in asdict(self).items():
            if name.endswith("bytes"):
                if value is not None and value <= 0:
                    raise ValueError(f"{name} must be positive")
            elif name not in {"workers", "vector_lanes"} and (not math.isfinite(value) or value < 0):
                raise ValueError(f"{name} must be finite and nonnegative")
            if name.endswith("per_second") and value <= 0:
                raise ValueError(f"{name} must be positive")

    @lru_cache(maxsize=2048)
    def estimate_stage(self, stage):
        compute = memory = dispatch = penalty = calls = allocated = reads = writes = 0
        execution = 0
        for invocation in stage.invocations:
            realization = invocation.cost.realization
            if realization is None:
                raise ValueError("CPU stage costing requires realized region costs")
            external = sym.Min(self.workers, sym.Max(1, invocation.parallel_tasks))
            dispatch += invocation.count * self.region_call_seconds / external
            for kernel in realization.kernels:
                if kernel.kind == "alias":
                    continue
                count = invocation.count
                calls += count
                reads += count * kernel.read_bytes
                writes += count * kernel.write_bytes
                allocated += count * kernel.allocated_bytes
                work = kernel.work
                scalar = work.arithmetic + work.comparisons + work.reduction_ops + work.scan_ops + work.conversions
                efficiency = 1
                if kernel.gemm_shape:
                    _, m, n, k = kernel.gemm_shape
                    efficiency = (sym.sympify(m) / (m + self.vector_lanes)
                                  * sym.sympify(n) / (n + self.vector_lanes)
                                  * sym.sympify(k) / (k + 2 * self.vector_lanes))
                    intra = sym.Min(self.workers, sym.Max(1, sym.sympify(work.contraction_flops) / 1e6))
                else:
                    intra = sym.Min(self.workers, sym.Max(1, sym.sympify(kernel.elements) / 32768))
                # More than one outer program installs a parallel guard, which
                # serializes inner ATen/native loops. Singleton owners do not.
                workers = sym.Piecewise((intra, invocation.parallel_tasks <= 1), (external, True))
                base = count * (work.contraction_flops / (self.gemm_flops_per_second * efficiency)
                                + scalar / self.scalar_ops_per_second
                                + work.transcendentals / self.transcendental_ops_per_second) / workers
                ws = sym.Max(1, kernel.working_set_bytes)
                fraction3 = sym.Min(1, self.l3_bytes / ws) if self.l3_bytes else 1
                fraction2 = sym.Min(fraction3, self.l2_bytes / ws) if self.l2_bytes else fraction3
                spill2 = sym.SaturateSub(1, fraction2)
                spill3 = sym.SaturateSub(1, fraction3)
                bytes_moved = count * (kernel.read_bytes + kernel.write_bytes)
                transfer = bytes_moved * (
                    fraction2 / (self.l2_bytes_per_second * workers)
                    + sym.SaturateSub(fraction3, fraction2) / self.l3_bytes_per_second
                    + spill3 / self.memory_bytes_per_second)
                stalls = base * (self.l2_slowdown * spill2 + self.l3_slowdown * spill3)
                compute += base
                memory += transfer
                penalty += stalls
                execution += sym.Max(base + stalls, transfer)
                reused_count = (len(kernel.reused_outputs) if kernel.reused_outputs
                                else int(kernel.reused_from is not None))
                allocation_count = (len(kernel.outputs) - reused_count
                                    if kernel.kind != "alias" else 0)
                latency = (self.gemm_call_seconds if kernel.kind == "gemm" else
                           self.native_call_seconds if kernel.kind in {"pointwise", "reduction", "pipeline"} else self.aten_call_seconds)
                dispatch += count * (latency + allocation_count * self.allocation_seconds) / external
        # Region arguments/commits outside the kernels and local accumulation
        # are conservatively charged as cache traffic; atomics have a distinct
        # latency prior rather than pretending to be ordinary writes.
        commits = (stage.write_bytes / (self.l2_bytes_per_second * sym.Min(self.workers, sym.Max(1, stage.parallel_tasks)))
                   + stage.atomic_bytes / 4 / self.atomic_updates_per_second)
        estimated = dispatch + commits + execution
        return replace(stage, estimated_seconds=estimated, kernel_calls=calls,
                       realization_read_bytes=reads, realization_write_bytes=writes,
                       realization_allocated_bytes=allocated, compute_seconds=compute,
                       memory_seconds=memory, dispatch_seconds=dispatch,
                       cache_penalty_seconds=penalty)
