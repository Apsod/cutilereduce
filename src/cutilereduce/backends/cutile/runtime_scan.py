"""CuTile GPU runtime and PyTorch autograd wrapper for compiled ScanPrograms."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import tempfile
from typing import Any

from cutilereduce.compiler.scan import ScanProgram
from cutilereduce.planning.scan import ScanCandidate

from ._codegen_scan import (
    emit_cutile_scan_backward_source,
    emit_cutile_scan_forward_source,
)
from .runtime import _load_source


@dataclass
class CompiledCuTileScan:
    """Compiled GPU scan callable supporting forward + LGP suffix-scan backward."""

    program: ScanProgram
    sizes: dict[str, int]
    candidate: ScanCandidate
    forward_module: Any
    backward_module: Any | None
    source_directory: tempfile.TemporaryDirectory[str]
    _scratch_cache: dict[tuple[Any, ...], Any] = field(default_factory=dict, repr=False)

    @property
    def chunk_count(self) -> int:
        tiles = self.candidate.tile_map()
        scan_axis = self.program.spec.scan_axis
        return math.ceil(self.sizes[scan_axis] / tiles[scan_axis])

    @property
    def batch_grid(self) -> int:
        tiles = self.candidate.tile_map()
        return math.prod(
            math.ceil(self.sizes[a] / tiles[a]) for a in self.program.spec.batch_axes
        )

    def _cached_empty(
        self, key: tuple[Any, ...], shape: tuple[int, ...], dtype: Any, device: Any
    ) -> Any:
        import torch

        full_key = (key, shape, dtype, device)
        tensor = self._scratch_cache.get(full_key)
        if tensor is None:
            tensor = torch.empty(shape, dtype=dtype, device=device)
            self._scratch_cache[full_key] = tensor
        return tensor

    def _input_map(self, inputs: tuple[Any, ...]) -> dict[str, Any]:
        names = tuple(self.program.spec.inputs)
        if len(inputs) != len(names):
            raise ValueError(f"expected {len(names)} inputs, got {len(inputs)}")
        result = {}
        for name, tensor in zip(names, inputs, strict=True):
            result[name] = tensor.contiguous()
        return result

    def forward_values(
        self, inputs: tuple[Any, ...]
    ) -> tuple[tuple[Any, ...], tuple[Any, ...]]:
        """Execute forward scan and return ``(outputs_tuple, checkpoint_e_tuple)``."""
        import cuda.tile as ct
        import torch

        in_map = self._input_map(inputs)
        device = next(iter(in_map.values())).device
        stream = torch.cuda.current_stream(device)
        chunk_count = self.chunk_count
        batch_grid = self.batch_grid
        chunk_grid = batch_grid * chunk_count

        map_fold = self.program.map_fold
        scan_proj = self.program.map_scan_project
        exec_items = tuple(map_fold.results)
        out_items = tuple(scan_proj.results)

        outputs = tuple(
            torch.empty(
                tuple(self.sizes[a] for a in scan_proj.nodes[nid].axes),
                dtype=getattr(torch, scan_proj.nodes[nid].dtype),
                device=device,
            )
            for _, nid in out_items
        )

        if chunk_count == 1:
            in_args = tuple(
                in_map[name]
                for name, _ in scan_proj.arguments
                if not name.startswith("prefix.")
            )
            ct.launch(
                stream,
                (chunk_grid, 1, 1),
                self.forward_module.scan_project,
                (*in_args, *outputs),
            )
            return outputs, ()

        partials_e = tuple(
            self._cached_empty(
                ("partial_e", name),
                (chunk_count, *(self.sizes[a] for a in map_fold.nodes[nid].axes)),
                getattr(torch, map_fold.nodes[nid].dtype),
                device,
            )
            for name, nid in exec_items
        )
        # Allocate fresh checkpoints when backward may retain them across calls
        checkpoints_e = tuple(
            torch.empty(
                (chunk_count, *(self.sizes[a] for a in map_fold.nodes[nid].axes)),
                dtype=getattr(torch, map_fold.nodes[nid].dtype),
                device=device,
            )
            for _, nid in exec_items
        )
        in_fold = tuple(in_map[name] for name, _ in map_fold.arguments)
        ct.launch(
            stream,
            (chunk_grid, 1, 1),
            self.forward_module.partial_map_fold,
            (*in_fold, *partials_e),
        )
        ct.launch(
            stream,
            (batch_grid, 1, 1),
            self.forward_module.scan_partials,
            (*partials_e, *checkpoints_e),
        )
        in_proj = tuple(
            in_map[name]
            for name, _ in scan_proj.arguments
            if not name.startswith("prefix.")
        )
        ct.launch(
            stream,
            (chunk_grid, 1, 1),
            self.forward_module.scan_project,
            (*in_proj, *checkpoints_e, *outputs),
        )
        return outputs, checkpoints_e

    def backward_values(
        self,
        inputs: tuple[Any, ...],
        checkpoints_e: tuple[Any, ...],
        cotangents: tuple[Any, ...],
    ) -> tuple[Any, ...]:
        """Execute LGP suffix-scan backward and return gradients for all spec inputs."""
        import cuda.tile as ct
        import torch

        if self.backward_module is None or self.program.finalize_scan_vjp is None:
            raise RuntimeError("this compiled scan was compiled with backward=False")
        assert self.program.embed_scan_fold is not None

        in_map = self._input_map(inputs)
        device = next(iter(in_map.values())).device
        stream = torch.cuda.current_stream(device)
        chunk_count = self.chunk_count
        batch_grid = self.batch_grid
        chunk_grid = batch_grid * chunk_count

        scan_proj = self.program.map_scan_project
        embed_fold = self.program.embed_scan_fold
        fin_reg = self.program.finalize_scan_vjp
        scan_axis = self.program.spec.scan_axis

        out_names = tuple(name for name, _ in scan_proj.results)
        if len(cotangents) != len(out_names):
            raise ValueError(
                f"expected {len(out_names)} cotangents, got {len(cotangents)}"
            )
        cot_map = {
            f"grad_output.{name}": tensor.contiguous()
            for name, tensor in zip(out_names, cotangents, strict=True)
        }
        grad_out_args_embed = tuple(
            cot_map[name]
            for name, _ in embed_fold.arguments
            if name.startswith("grad_output.")
        )
        grad_out_args_fin = tuple(
            cot_map[name]
            for name, _ in fin_reg.arguments
            if name.startswith("grad_output.")
        )

        # Allocate grad_inputs (zero-initialized when scan-invariant atomic_add is used)
        grad_bufs: dict[str, Any] = {}
        fp32_cast_back: dict[str, Any] = {}
        grad_out_ordered: list[Any] = []
        for res_name, nid in fin_reg.results:
            in_name = res_name.removeprefix("partial_grad_input.")
            node = fin_reg.nodes[nid]
            shape = tuple(self.sizes[a] for a in node.axes)
            target_dtype = getattr(torch, node.dtype)
            is_atomic = chunk_count > 1 and scan_axis not in node.axes
            if is_atomic and node.dtype in {"bfloat16", "float16"}:
                buf = torch.zeros(shape, dtype=torch.float32, device=device)
                fp32_cast_back[in_name] = target_dtype
            elif is_atomic:
                buf = torch.zeros(shape, dtype=target_dtype, device=device)
            else:
                buf = torch.empty(shape, dtype=target_dtype, device=device)
            grad_bufs[in_name] = buf
            grad_out_ordered.append(buf)

        in_fin = tuple(
            in_map[name]
            for name, _ in fin_reg.arguments
            if not name.startswith(("prefix.", "suffix_acc.", "grad_output."))
        )
        if chunk_count == 1:
            ct.launch(
                stream,
                (chunk_grid, 1, 1),
                self.backward_module.finalize_scan_vjp,
                (*in_fin, *grad_out_args_fin, *grad_out_ordered),
            )
        else:
            acc_items = tuple(embed_fold.results)
            partials_a = tuple(
                self._cached_empty(
                    ("partial_a", name),
                    (chunk_count, *(self.sizes[a] for a in embed_fold.nodes[nid].axes)),
                    getattr(torch, embed_fold.nodes[nid].dtype),
                    device,
                )
                for name, nid in acc_items
            )
            checkpoints_a = tuple(
                self._cached_empty(
                    ("ckpt_a", name),
                    (chunk_count, *(self.sizes[a] for a in embed_fold.nodes[nid].axes)),
                    getattr(torch, embed_fold.nodes[nid].dtype),
                    device,
                )
                for name, nid in acc_items
            )
            in_embed = tuple(
                in_map[name]
                for name, _ in embed_fold.arguments
                if not name.startswith(("prefix.", "grad_output."))
            )
            ct.launch(
                stream,
                (chunk_grid, 1, 1),
                self.backward_module.embed_suffix_partials,
                (*in_embed, *checkpoints_e, *grad_out_args_embed, *partials_a),
            )
            ct.launch(
                stream,
                (batch_grid, 1, 1),
                self.backward_module.suffix_scan_partials,
                (*partials_a, *checkpoints_a),
            )
            ct.launch(
                stream,
                (chunk_grid, 1, 1),
                self.backward_module.finalize_scan_vjp,
                (
                    *in_fin,
                    *checkpoints_e,
                    *checkpoints_a,
                    *grad_out_args_fin,
                    *grad_out_ordered,
                ),
            )

        for in_name, target_dtype in fp32_cast_back.items():
            grad_bufs[in_name] = grad_bufs[in_name].to(target_dtype)

        return tuple(
            grad_bufs.get(name) for name in self.program.spec.inputs
        )

    def __call__(self, *inputs: Any) -> Any:
        import torch

        if self.backward_module is None or not any(
            getattr(t, "requires_grad", False) for t in inputs
        ):
            outputs, _ = self.forward_values(inputs)
            return outputs[0] if len(outputs) == 1 else outputs

        compiled = self

        class _CuTileScanFn(torch.autograd.Function):
            @staticmethod
            def forward(ctx: Any, *args: Any) -> Any:
                outputs, ckpt_e = compiled.forward_values(args)
                ctx.num_inputs = len(args)
                ctx.save_for_backward(*args, *ckpt_e)
                return outputs[0] if len(outputs) == 1 else outputs

            @staticmethod
            def backward(ctx: Any, *grad_outputs: Any) -> tuple[Any, ...]:
                saved = ctx.saved_tensors
                in_tensors = saved[: ctx.num_inputs]
                ckpt_e = saved[ctx.num_inputs :]
                return compiled.backward_values(in_tensors, ckpt_e, grad_outputs)

        return _CuTileScanFn.apply(*inputs)


def compile_cutile_scan(
    program: ScanProgram,
    sizes: dict[str, int],
    candidate: ScanCandidate,
) -> CompiledCuTileScan:
    """Emit and load forward (and optional backward) CuTile modules for a scan."""
    directory = tempfile.TemporaryDirectory(prefix="cutilereduce_scan_")
    fwd_src = emit_cutile_scan_forward_source(program, sizes, candidate)
    fwd_mod = _load_source(fwd_src, directory.name, "_scan_forward")
    bwd_mod = None
    if candidate.backward and program.finalize_scan_vjp is not None:
        bwd_src = emit_cutile_scan_backward_source(program, sizes, candidate)
        bwd_mod = _load_source(bwd_src, directory.name, "_scan_backward")
    return CompiledCuTileScan(
        program=program,
        sizes=dict(sizes),
        candidate=candidate,
        forward_module=fwd_mod,
        backward_module=bwd_mod,
        source_directory=directory,
    )


__all__ = ["CompiledCuTileScan", "compile_cutile_scan"]
