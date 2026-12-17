"""Launch adapters for generated online cuTile folds and prefix-free backward."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import importlib.util
import itertools
import math
from pathlib import Path
import sys
import tempfile
from typing import Any

from cutilereduce.compiler.operator import FoldProgram
from cutilereduce.planning.ssa import SpecializedSchedule

from cutilereduce.planning.templates import build_schedule_space
from .schedule import specialize_cutile_schedule, specialize_cutile_backward_schedule
from .codegen import emit_cutile_source, emit_cutile_backward_source


def _load_source(source, directory, suffix):
    import linecache

    name = "cutilereduce_tuned_" + hashlib.sha256(source.encode()).hexdigest()[:20] + suffix
    existing = sys.modules.get(name)
    if existing is not None:
        existing_file = getattr(existing, "__file__", None)
        if existing_file is not None and Path(existing_file).exists():
            return existing
        sys.modules.pop(name, None)
    path = Path(directory) / f"{name}.py"
    path.write_text(source)
    linecache.checkcache(str(path))
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load generated source {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(name, None)
        raise
    return module


@dataclass
class CompiledCuTileFold:
    problem: FoldProgram
    sizes: dict[str, int]
    forward_schedule: SpecializedSchedule
    forward_module: Any
    backward_schedule: SpecializedSchedule | None
    backward_module: Any
    source_directory: tempfile.TemporaryDirectory
    _scratch_cache: dict[tuple[Any, ...], Any] = field(default_factory=dict, repr=False)

    def _cached_empty(self, key: tuple[Any, ...], shape: tuple[int, ...], dtype, device):
        import torch

        full_key = (key, shape, dtype, device)
        tensor = self._scratch_cache.get(full_key)
        if tensor is None:
            tensor = torch.empty(shape, dtype=dtype, device=device)
            self._scratch_cache[full_key] = tensor
        return tensor

    def _allocate(self, region, items, device, *, zero=False, dtype_overrides=None):
        import torch
        factory = torch.zeros if zero else torch.empty
        overrides = dtype_overrides or {}
        return {
            name: factory(
                tuple(self.sizes[a] for a in region.nodes[i].axes),
                dtype=getattr(torch, overrides.get(name, region.nodes[i].dtype)),
                device=device,
            )
            for name, i in items
        }

    def _launch(self, stage, module, arguments, stream):
        import cuda.tile as ct
        grid = math.prod(p.programs for p in stage.grid_partitions)
        ct.launch(stream, (grid, 1, 1), getattr(module, stage.name), arguments)

    def _forward_chunked_frontier(self, values, outputs, saved_carrier, device, stream):
        import cuda.tile as ct
        import torch

        plan = self.forward_schedule.implementation
        stage1 = plan.stages[0]
        stage2_stages = plan.stages[1:]
        s1_attrs = dict(stage1.epilogue[0].attributes)
        chunks = dict(s1_attrs["chunks"])
        scalar_names = tuple(s1_attrs["scalar_carriers"])
        batch_axes = self.problem.spec.batch_axes
        fold_axis = self.problem.spec.fold_axes[0]
        outer_axes = (*batch_axes, fold_axis)
        tiles = {p.axis: p.tile for p in stage1.effective_partitions}
        chunked_axes = tuple(a for a in outer_axes if chunks[a] < self.sizes[a])
        batch_chunked = tuple(a for a in batch_axes if chunks[a] < self.sizes[a])
        is_chunked_r = chunks[fold_axis] < self.sizes[fold_axis]
        save_execution = bool(saved_carrier)

        frontier_buf = next(b for b in plan.buffers if b.name == "frontier_chunk")
        frontier_tensors: dict[int, Any] = {}
        frontier_ordered: list[Any] = []
        for fname, sig in frontier_buf.signatures:
            fid = int(fname.split(".", 1)[1])
            padded_shape = tuple(
                math.ceil(chunks[a] / tiles[a]) * tiles[a]
                if a in chunks
                else self.sizes[a]
                for a in sig.axes
            )
            tensor = self._cached_empty(
                ("fwd_frontier", fid),
                padded_shape,
                getattr(torch, sig.dtype),
                device,
            )
            frontier_tensors[fid] = tensor
            frontier_ordered.append(tensor)

        scalar_chunk_ordered: list[Any] = []
        scalar_buf = next((b for b in plan.buffers if b.name == "scalar_chunk"), None)
        if scalar_buf is not None:
            r_chunk_tiles = math.ceil(chunks[fold_axis] / tiles[fold_axis])
            for s_idx, (_, sig) in enumerate(scalar_buf.signatures):
                padded_shape = (
                    r_chunk_tiles,
                    *(
                        math.ceil(chunks[a] / tiles[a]) * tiles[a]
                        if a in chunks
                        else self.sizes[a]
                        for a in sig.axes
                    ),
                )
                scalar_chunk_ordered.append(
                    self._cached_empty(
                        ("fwd_scalar_chunk", s_idx),
                        padded_shape,
                        getattr(torch, sig.dtype),
                        device,
                    )
                )

        map_fold_res = dict(self.problem.map_fold.results)
        carrier_inner_map: dict[str, Any] = {}
        scalar_buf_a: list[Any] = []
        scalar_buf_b: list[Any] = []
        if is_chunked_r:
            for cname in scalar_names:
                cnode = self.problem.map_fold.nodes[map_fold_res[cname]]
                cshape = tuple(self.sizes[a] for a in cnode.axes)
                cdtype = getattr(torch, cnode.dtype)
                scalar_buf_a.append(torch.empty(cshape, dtype=cdtype, device=device))
                scalar_buf_b.append(torch.empty(cshape, dtype=cdtype, device=device))
            for s2 in stage2_stages:
                for cname in dict(s2.epilogue[0].attributes)["carriers"]:
                    if save_execution:
                        carrier_inner_map[cname] = saved_carrier[cname]
                    else:
                        cnode = self.problem.map_fold.nodes[map_fold_res[cname]]
                        carrier_inner_map[cname] = torch.empty(
                            tuple(self.sizes[a] for a in cnode.axes),
                            dtype=getattr(torch, cnode.dtype),
                            device=device,
                        )

        s1_kernel = getattr(self.forward_module, stage1.name)
        s1_base_args = (
            tuple(values[b.name] for b in stage1.bindings)
            + tuple(frontier_ordered)
            + tuple(scalar_chunk_ordered)
        )

        s2_prepared = []
        for g_idx, s2 in enumerate(stage2_stages):
            attrs = dict(s2.epilogue[0].attributes)
            grid_outer = tuple(attrs["grid_outer"])
            grid_inner = tuple(attrs["grid_inner"])
            inner_grid_prod = math.prod(
                math.ceil(self.sizes[d] / tiles[d]) for d in grid_inner
            )
            fids = tuple(attrs["frontier_ids"])
            inner_names = tuple(attrs["carriers"])
            group_proj = (
                *tuple(attrs["project_results"]),
                *tuple(attrs["scalar_project_results"]),
            )
            writes_scalar = (g_idx == 0) and bool(scalar_names)
            base_in = (
                tuple(frontier_tensors[fid] for fid in fids)
                + tuple(scalar_chunk_ordered)
                + tuple(values[b.name] for b in s2.bindings)
            )
            if not is_chunked_r:
                extra = tuple(outputs[p] for p in group_proj)
                if save_execution:
                    if writes_scalar:
                        extra += tuple(saved_carrier[c] for c in scalar_names)
                    extra += tuple(saved_carrier[c] for c in inner_names)
                kernels = (getattr(self.forward_module, s2.name), None, None)
                s2_prepared.append(
                    (
                        grid_outer,
                        inner_grid_prod,
                        writes_scalar,
                        base_in,
                        extra,
                        inner_names,
                        group_proj,
                        kernels,
                    )
                )
            else:
                kernels = (
                    getattr(self.forward_module, f"{s2.name}_first"),
                    getattr(self.forward_module, f"{s2.name}_mid"),
                    getattr(self.forward_module, f"{s2.name}_last"),
                )
                s2_prepared.append(
                    (
                        grid_outer,
                        inner_grid_prod,
                        writes_scalar,
                        base_in,
                        (),
                        inner_names,
                        group_proj,
                        kernels,
                    )
                )

        unchunked_counts = {
            a: math.ceil(self.sizes[a] / tiles[a])
            for a in outer_axes
            if a not in chunked_axes
        }
        batch_starts_iter = itertools.product(
            *(range(0, self.sizes[a], chunks[a]) for a in batch_chunked)
        )
        r_starts = (
            tuple(range(0, self.sizes[fold_axis], chunks[fold_axis]))
            if is_chunked_r
            else (0,)
        )
        num_r_chunks = len(r_starts)

        for b_starts in batch_starts_iter:
            b_start_map = dict(zip(batch_chunked, b_starts, strict=True))
            scalar_prev = scalar_buf_a
            scalar_curr = scalar_buf_b
            for r_idx, r_start in enumerate(r_starts):
                start_map = dict(b_start_map)
                if is_chunked_r:
                    start_map[fold_axis] = r_start
                tile_counts = dict(unchunked_counts)
                scalar_args: list[int] = []
                for a in chunked_axes:
                    c_start = start_map[a]
                    c_len = min(chunks[a], self.sizes[a] - c_start)
                    t_off = c_start // tiles[a]
                    t_cnt = math.ceil(c_len / tiles[a])
                    tile_counts[a] = t_cnt
                    scalar_args.extend((t_off, t_cnt))
                scalar_tuple = tuple(scalar_args)

                grid1 = math.prod(tile_counts[a] for a in outer_axes)
                ct.launch(stream, (grid1, 1, 1), s1_kernel, s1_base_args + scalar_tuple)

                is_first = r_idx == 0
                is_last = r_idx == num_r_chunks - 1
                for (
                    grid_outer,
                    inner_grid_prod,
                    writes_scalar,
                    base_in,
                    direct_extra,
                    inner_names,
                    group_proj,
                    kernels,
                ) in s2_prepared:
                    grid2 = (
                        math.prod(tile_counts[a] for a in grid_outer) * inner_grid_prod
                    )
                    if not is_chunked_r:
                        ct.launch(
                            stream,
                            (grid2, 1, 1),
                            kernels[0],
                            base_in + direct_extra + scalar_tuple,
                        )
                    elif is_first:
                        extra = tuple(carrier_inner_map[c] for c in inner_names)
                        if writes_scalar:
                            extra += tuple(scalar_curr)
                        ct.launch(
                            stream,
                            (grid2, 1, 1),
                            kernels[0],
                            base_in + extra + scalar_tuple,
                        )
                    elif is_last:
                        extra = (
                            tuple(carrier_inner_map[c] for c in inner_names)
                            + tuple(scalar_prev)
                            + tuple(outputs[p] for p in group_proj)
                        )
                        if save_execution and writes_scalar:
                            extra += tuple(saved_carrier[c] for c in scalar_names)
                        ct.launch(
                            stream,
                            (grid2, 1, 1),
                            kernels[2],
                            base_in + extra + scalar_tuple,
                        )
                    else:
                        extra = tuple(carrier_inner_map[c] for c in inner_names) + tuple(
                            scalar_prev
                        )
                        if writes_scalar:
                            extra += tuple(scalar_curr)
                        ct.launch(
                            stream,
                            (grid2, 1, 1),
                            kernels[1],
                            base_in + extra + scalar_tuple,
                        )
                if is_chunked_r:
                    scalar_prev, scalar_curr = scalar_curr, scalar_prev

        return tuple(outputs.values()), saved_carrier

    def forward_values(self, inputs):
        import torch
        if len(inputs) != len(self.problem.spec.inputs):
            raise ValueError("input arity mismatch")
        if not inputs:
            raise ValueError("cuTile runtime requires at least one input")
        device = inputs[0].device
        for tensor, (name, spec) in zip(inputs, self.problem.spec.inputs.items(), strict=True):
            if tensor.device.type != "cuda" or tensor.device != device or not tensor.is_contiguous():
                raise ValueError(f"{name} must be a contiguous tensor on the same CUDA device")
            if tensor.dtype != getattr(torch, spec.dtype) or tensor.shape != tuple(self.sizes[a] for a in spec.axes):
                raise ValueError(f"{name} shape or dtype mismatch")
        outputs = self._allocate(self.problem.project_output, self.problem.project_output.results, device)
        saved_carrier = (self._allocate(self.problem.map_fold, self.problem.map_fold.results, device)
                         if self.backward_schedule is not None else {})
        stages = self.forward_schedule.implementation.stages
        values = dict(zip(self.problem.spec.inputs, inputs, strict=True))
        stream = torch.cuda.current_stream(device)
        if any(
            b.name == "frontier_chunk"
            for b in self.forward_schedule.implementation.buffers
        ):
            return self._forward_chunked_frontier(
                values, outputs, saved_carrier, device, stream
            )
        if len(stages) == 1:
            stage = stages[0]
            args = tuple(values[b.name] for b in stage.bindings) + tuple(outputs.values()) + tuple(saved_carrier.values())
            self._launch(stage, self.forward_module, args, stream)
            return tuple(outputs.values()), saved_carrier
        stage0, stage1 = stages
        partition_count = int(dict(stage1.epilogue[0].attributes)["partition_count"])
        partials = {
            name: torch.empty(
                (partition_count, *(self.sizes[a] for a in self.problem.map_fold.nodes[i].axes)),
                dtype=getattr(torch, self.problem.map_fold.nodes[i].dtype),
                device=device,
            )
            for name, i in self.problem.map_fold.results
        }
        has_ckpt = (
            any(b.name == "checkpoint_execution" for b in self.forward_schedule.implementation.buffers)
            and self.backward_schedule is not None
        )
        checkpoints = (
            {
                f"checkpoint_{name}": torch.empty(
                    (partition_count, *(self.sizes[a] for a in self.problem.map_fold.nodes[i].axes)),
                    dtype=getattr(torch, self.problem.map_fold.nodes[i].dtype),
                    device=device,
                )
                for name, i in self.problem.map_fold.results
            }
            if has_ckpt
            else {}
        )
        args0 = tuple(values[b.name] for b in stage0.bindings) + tuple(partials.values())
        self._launch(stage0, self.forward_module, args0, stream)
        args1 = (
            tuple(partials.values())
            + tuple(outputs.values())
            + tuple(saved_carrier.values())
            + tuple(checkpoints.values())
        )
        self._launch(stage1, self.forward_module, args1, stream)
        return tuple(outputs.values()), dict(saved_carrier) | checkpoints

    def _backward_values_context(self, inputs, saved, cotangents):
        if self.backward_schedule is None:
            raise ValueError("fold was compiled without backward")
        values = dict(zip(self.problem.spec.inputs, inputs, strict=True))
        for name, tensor in saved.items():
            if name.startswith("execution."):
                values[name.replace("execution.", "saved_execution.", 1)] = tensor
            elif name.startswith("checkpoint_execution."):
                values[name.replace("checkpoint_execution.", "prefix.", 1)] = tensor
        for (name, _), cotangent in zip(self.problem.project_output.results, cotangents, strict=True):
            values[f"grad_output.{name.removeprefix('output.')}"] = cotangent.contiguous()
        return values

    def embed_values(self, inputs, saved, cotangents):
        import torch
        from .codegen import _embed_passthrough_aliases

        values = self._backward_values_context(inputs, saved, cotangents)
        device = inputs[0].device
        stream = torch.cuda.current_stream(device)
        assert self.backward_schedule is not None
        embed = self.backward_schedule.implementation.stages[0]
        region = self.problem.embed_output_vjp
        assert region is not None
        aliases = _embed_passthrough_aliases(region)
        materialized_items = tuple(
            (name, idx) for name, idx in region.results if name not in aliases
        )
        accumulator = self._allocate(region, materialized_items, device)
        if materialized_items:
            args = tuple(values[b.name] for b in embed.bindings) + tuple(
                accumulator[name] for name, _ in materialized_items
            )
            self._launch(embed, self.backward_module, args, stream)
        for res_name, arg_name in aliases.items():
            accumulator[res_name] = values[arg_name]
        return accumulator

    def backward_values(self, inputs, saved, cotangents):
        accumulator = self.embed_values(inputs, saved, cotangents)
        return self.finalize_values(inputs, saved, cotangents, accumulator)

    def _finalize_chunked_frontier(self, values, device, stream):
        import cuda.tile as ct
        import torch

        assert self.backward_schedule is not None
        plan = self.backward_schedule.implementation
        stage1 = plan.stages[1]
        stage2_stages = plan.stages[2:]
        s1_attrs = dict(stage1.epilogue[0].attributes)
        chunks = dict(s1_attrs["chunks"])
        s1_destinations = tuple(s1_attrs["stage1_destinations"])
        outer_axes = (*self.problem.spec.batch_axes, *self.problem.spec.fold_axes)
        tiles = {p.axis: p.tile for p in stage1.effective_partitions}
        chunked_axes = tuple(a for a in outer_axes if chunks[a] < self.sizes[a])

        frontier_buf = next(b for b in plan.buffers if b.name == "frontier_chunk")
        frontier_tensors: dict[int, Any] = {}
        frontier_ordered: list[Any] = []
        for fname, sig in frontier_buf.signatures:
            fid = int(fname.split(".", 1)[1])
            padded_shape = tuple(
                math.ceil(chunks[a] / tiles[a]) * tiles[a]
                if a in chunks
                else self.sizes[a]
                for a in sig.axes
            )
            tensor = self._cached_empty(
                ("bwd_frontier", fid),
                padded_shape,
                getattr(torch, sig.dtype),
                device,
            )
            frontier_tensors[fid] = tensor
            frontier_ordered.append(tensor)

        region = self.problem.map_finalize_map_vjp
        assert region is not None
        grad_results = tuple(
            (name, idx)
            for name, idx in region.results
            if name.startswith("partial_grad_input.")
        )
        grad_result_map = dict(grad_results)

        accumulated_dests: set[str] = set()
        stage2_meta = []
        for s2 in stage2_stages:
            attrs = dict(s2.epilogue[0].attributes)
            k_outer = tuple(attrs["k_outer"])
            is_chunked_k = any(chunks[k] < self.sizes[k] for k in k_outer)
            destinations = tuple(attrs["destinations"])
            if is_chunked_k:
                accumulated_dests.update(destinations)
            grid_outer = tuple(attrs["grid_outer"])
            grid_inner = tuple(attrs["grid_inner"])
            inner_grid_prod = math.prod(
                math.ceil(self.sizes[d] / tiles[d]) for d in grid_inner
            )
            stage2_meta.append(
                (
                    s2,
                    grid_outer,
                    k_outer,
                    is_chunked_k,
                    inner_grid_prod,
                    tuple(attrs["frontier_ids"]),
                    destinations,
                )
            )

        fp32_accum_overrides = {
            f"partial_grad_input.{name}": "float32"
            for name in accumulated_dests
            if f"partial_grad_input.{name}" in grad_result_map
            and region.nodes[grad_result_map[f"partial_grad_input.{name}"]].dtype
            in {"bfloat16", "float16"}
        }
        # All outputs are either directly overwritten or use _first overwrite on chunk 0.
        gradients = self._allocate(
            region,
            grad_results,
            device,
            zero=False,
            dtype_overrides=fp32_accum_overrides,
        )

        s1_kernel = getattr(self.backward_module, stage1.name)
        s1_base_args = (
            tuple(values[b.name] for b in stage1.bindings)
            + tuple(frontier_ordered)
            + tuple(gradients[f"partial_grad_input.{d}"] for d in s1_destinations)
        )
        s2_prepared = []
        for (
            s2,
            grid_outer,
            k_outer,
            is_chunked_k,
            inner_grid_prod,
            fids,
            destinations,
        ) in stage2_meta:
            base_args = (
                tuple(frontier_tensors[fid] for fid in fids)
                + tuple(values[b.name] for b in s2.bindings)
                + tuple(gradients[f"partial_grad_input.{d}"] for d in destinations)
            )
            if is_chunked_k:
                k_first = getattr(self.backward_module, f"{s2.name}_first")
                k_accum = getattr(self.backward_module, f"{s2.name}_accum")
            else:
                k_first = getattr(self.backward_module, s2.name)
                k_accum = k_first
            s2_prepared.append(
                (grid_outer, k_outer, is_chunked_k, inner_grid_prod, base_args, k_first, k_accum)
            )

        unchunked_counts = {
            a: math.ceil(self.sizes[a] / tiles[a])
            for a in outer_axes
            if a not in chunked_axes
        }
        chunk_starts_iter = itertools.product(
            *(range(0, self.sizes[a], chunks[a]) for a in chunked_axes)
        )
        for starts in chunk_starts_iter:
            start_map = dict(zip(chunked_axes, starts, strict=True))
            tile_counts = dict(unchunked_counts)
            scalar_args: list[int] = []
            for a in chunked_axes:
                c_start = start_map[a]
                c_len = min(chunks[a], self.sizes[a] - c_start)
                t_off = c_start // tiles[a]
                t_cnt = math.ceil(c_len / tiles[a])
                tile_counts[a] = t_cnt
                scalar_args.extend((t_off, t_cnt))
            scalar_tuple = tuple(scalar_args)

            grid1 = math.prod(tile_counts[a] for a in outer_axes)
            ct.launch(stream, (grid1, 1, 1), s1_kernel, s1_base_args + scalar_tuple)

            for (
                grid_outer,
                k_outer,
                is_chunked_k,
                inner_grid_prod,
                base_args,
                k_first,
                k_accum,
            ) in s2_prepared:
                grid2 = (
                    math.prod(tile_counts[a] for a in grid_outer) * inner_grid_prod
                )
                if is_chunked_k:
                    first_k = all(start_map.get(k, 0) == 0 for k in k_outer)
                    kernel = k_first if first_k else k_accum
                else:
                    kernel = k_first
                ct.launch(stream, (grid2, 1, 1), kernel, base_args + scalar_tuple)

        for key in fp32_accum_overrides:
            target_dtype = getattr(torch, region.nodes[grad_result_map[key]].dtype)
            gradients[key] = gradients[key].to(target_dtype)
        return tuple(
            gradients.get(f"partial_grad_input.{name}")
            for name in self.problem.spec.inputs
        )

    def finalize_values(self, inputs, saved, cotangents, accumulator):
        import torch
        values = self._backward_values_context(inputs, saved, cotangents)
        device = inputs[0].device
        stream = torch.cuda.current_stream(device)
        assert self.backward_schedule is not None
        values.update(accumulator)
        plan = self.backward_schedule.implementation
        if len(plan.stages) > 2 and any(b.name == "frontier_chunk" for b in plan.buffers):
            return self._finalize_chunked_frontier(values, device, stream)
        _, finalize = plan.stages
        region = (
            self.problem.map_finalize_map_vjp_accumulate
            if self.problem.requires_prefix
            else self.problem.map_finalize_map_vjp
        )
        assert region is not None
        grad_results = tuple(
            (name, idx)
            for name, idx in region.results
            if name.startswith("partial_grad_input.")
        )
        inner_set = set(self.problem.spec.resolved_inner_axes)
        tiled_inner_axes = {
            p.axis for p in finalize.effective_partitions if p.axis in inner_set
        }
        atomic_destinations = {
            dict(op.attributes)["destination"]
            for op in (*finalize.loop.body, *finalize.commits)
            if op.op == "atomic_add_relaxed"
        }
        rmw_destinations = {
            dict(op.attributes)["destination"]
            for op in finalize.commits
            if op.op == "store"
            and (set(op.inputs[0].signature.axes) & tiled_inner_axes)
        }
        grad_result_map = dict(grad_results)
        fp32_atomic_overrides = {
            f"partial_grad_input.{name}": "float32"
            for name in (atomic_destinations | rmw_destinations)
            if f"partial_grad_input.{name}" in grad_result_map
            and region.nodes[grad_result_map[f"partial_grad_input.{name}"]].dtype
            in {"bfloat16", "float16"}
        }
        gradients = self._allocate(
            region,
            grad_results,
            device,
            zero=True,
            dtype_overrides=fp32_atomic_overrides,
        )
        destinations = tuple(dict.fromkeys(dict(op.attributes)["destination"]
                             for op in (*finalize.loop.body, *finalize.commits)
                             if op.op in {"store", "atomic_add_relaxed"}))
        args = tuple(values[b.name] for b in finalize.bindings) + tuple(gradients[f"partial_grad_input.{name}"] for name in destinations)
        self._launch(finalize, self.backward_module, args, stream)
        for key in fp32_atomic_overrides:
            target_dtype = getattr(torch, region.nodes[grad_result_map[key]].dtype)
            gradients[key] = gradients[key].to(target_dtype)
        return tuple(gradients.get(f"partial_grad_input.{name}") for name in self.problem.spec.inputs)

    def __call__(self, *inputs):
        if self.backward_schedule is None:
            values, _ = self.forward_values(inputs)
            return values[0] if len(values) == 1 else values
        return _autograd_function().apply(self, *inputs)


def _autograd_function():
    import torch

    class FoldFunction(torch.autograd.Function):
        @staticmethod
        def forward(ctx, compiled, *inputs):
            outputs, saved = compiled.forward_values(inputs)
            ctx.compiled = compiled
            ctx.saved_names = tuple(saved)
            ctx.input_count = len(inputs)
            ctx.save_for_backward(*inputs, *saved.values())
            return outputs[0] if len(outputs) == 1 else outputs

        @staticmethod
        def backward(ctx, *cotangents):
            values = ctx.saved_tensors
            inputs = values[:ctx.input_count]
            saved = dict(zip(ctx.saved_names, values[ctx.input_count:], strict=True))
            return (None, *ctx.compiled.backward_values(inputs, saved, cotangents))

    return FoldFunction


def realize_cutile_candidate(problem, candidate):
    """Bind concrete schedules without emitting source or loading executable code."""
    from dataclasses import replace
    from cutilereduce.planning.primitives import FoldMode
    if problem.target.backend != "cutile":
        raise ValueError("cuTile compilation requires a cuTile planning problem")
    candidate = problem.validate_candidate(candidate)
    p = dict(candidate.parameters)
    sizes = dict(problem.sizes)
    space = build_schedule_space(problem.program)
    template = next(plan for plan in space.forward if plan.name == candidate.family)
    tiles = {a: p[f"tile.{a}"] for a in (*problem.program.spec.batch_axes, *problem.program.spec.fold_axes)}
    fwd_frontier = p.get("forward_frontier", 1)
    fwd_inner_pool = (
        problem.forward_chunked_frontier_inner_axes
        if fwd_frontier == 2
        else problem.forward_tilable_inner_axes
    )
    for a in fwd_inner_pool:
        if f"tile.{a}" in p:
            tiles[a] = p[f"tile.{a}"]
    partition_count = p.get("partition_count", 1)
    fold_mode = FoldMode.FULL if p.get("fold_mode") == 1 else None
    fwd_chunks = (
        {
            a: p.get(f"forward_chunk.{a}", sizes[a])
            for a in (*problem.program.spec.batch_axes, *problem.program.spec.fold_axes)
        }
        if fwd_frontier == 2
        else None
    )
    forward = specialize_cutile_schedule(
        problem.program,
        template,
        sizes,
        tiles=tiles,
        partition_count=partition_count,
        mode=fold_mode,
        forward_frontier=fwd_frontier,
        chunks=fwd_chunks,
    )
    backward = None
    if candidate.backward:
        btiles = {a: p.get(f"backward_tile.{a}", tiles[a]) for a in (*problem.program.spec.batch_axes, *problem.program.spec.fold_axes)}
        for a in problem.backward_tilable_inner_axes:
            if f"backward_tile.{a}" in p:
                btiles[a] = p[f"backward_tile.{a}"]
            elif a in problem.forward_tilable_inner_axes and a in tiles:
                btiles[a] = tiles[a]
        loop_programs = (
            partition_count
            if problem.program.requires_prefix
            else p.get("loop_programs", 1)
        )
        bwd_frontier = p.get("backward_frontier", 1)
        chunks = (
            {
                a: p.get(f"chunk.{a}", sizes[a])
                for a in (*problem.program.spec.batch_axes, *problem.program.spec.fold_axes)
            }
            if bwd_frontier == 2
            else None
        )
        backward = specialize_cutile_backward_schedule(
            problem.program,
            space.backward[0],
            sizes,
            loop_axis=candidate.loop_axis or problem.program.spec.fold_axes[0],
            tiles=btiles,
            loop_programs=loop_programs,
            backward_frontier=bwd_frontier,
            chunks=chunks,
        )
        # Embed has its own batch tiling; it does not traverse the fold axis.
        embed = backward.implementation.stages[0]
        rest_stages = backward.implementation.stages[1:]
        from cutilereduce.planning.scheduled import ScheduledAxis
        from cutilereduce.planning.ssa import AxisPartition
        etiles = {a: p.get(f"embed_tile.{a}", tiles[a]) for a in problem.program.spec.batch_axes}
        embed = replace(embed,
                        parallel_axes=tuple(ScheduledAxis(a, t, sizes[a]) for a, t in etiles.items()),
                        partitions=tuple(AxisPartition(a, sizes[a], t, math.ceil(sizes[a] / t)) for a, t in etiles.items()))
        backward = replace(backward, implementation=replace(backward.implementation, stages=(embed, *rest_stages)))
    existing_buffers = tuple(
        b
        for b in forward.implementation.buffers
        if b.name != "checkpoint_execution" or candidate.backward
    )
    if candidate.backward:
        from cutilereduce.planning.ssa import TiledBuffer
        from cutilereduce.ir.core import TensorSignature
        saved = TiledBuffer("saved_execution", tuple(
            (name, TensorSignature(problem.program.map_fold.nodes[node].axes,
                                   problem.program.map_fold.nodes[node].dtype))
            for name, node in problem.program.map_fold.results))
        existing_buffers = (*existing_buffers, saved)
    forward = replace(
        forward,
        implementation=replace(forward.implementation, buffers=existing_buffers),
    )
    return forward, backward


def compile_cutile_candidate(operator, problem, candidate):
    """Compile the concrete schedules; GPU compilation remains lazy."""
    from .backend import CuTileBackend
    from .target import CuTileTarget
    backend = CuTileBackend(analytical_target=problem.target)
    hardware = CuTileTarget(**dict(problem.target.hardware_identity))
    prepared = backend.specialize(problem.program, hardware, sizes=dict(problem.sizes))
    return backend.compile(backend.realize(prepared, candidate))


def compile_cutile_realization(program, sizes, forward, backward=None):
    """Emit and load previously realized schedules, without selecting again."""
    backward_source = emit_cutile_backward_source(backward) if backward is not None else None
    directory = tempfile.TemporaryDirectory(prefix="cutilereduce-tuned-")
    save_execution = any(buffer.name == "saved_execution" for buffer in forward.implementation.buffers)
    if save_execution != (backward is not None):
        raise ValueError("saved execution buffers do not match backward realization")
    save_checkpoints = (
        any(buffer.name == "checkpoint_execution" for buffer in forward.implementation.buffers)
        and save_execution
    )
    source = emit_cutile_source(
        forward,
        save_execution=save_execution,
        save_checkpoints=save_checkpoints,
    )
    fmodule = _load_source(source, directory.name, "_forward")
    bmodule = _load_source(backward_source, directory.name, "_backward") if backward_source else None
    # cuTile may inspect source lazily; cached modules must retain their files.
    for module in (fmodule, bmodule):
        if module is not None and not hasattr(module, "_generated_directory"):
            module._generated_directory = directory
    return CompiledCuTileFold(program, sizes, forward, fmodule, backward, bmodule, directory)
