"""CuTile GPU runtime and PyTorch autograd wrapper for compiled ScanFoldPrograms."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import tempfile
from typing import Any

from cutilereduce.compiler.scan_fold import ScanFoldProgram
from cutilereduce.planning.scan_fold import ScanFoldCandidate

from ._codegen_scan_fold import (
    emit_cutile_scan_fold_backward_source,
    emit_cutile_scan_fold_forward_source,
)
from .runtime import _load_source


@dataclass
class CompiledCuTileScanFold:
    """Compiled GPU Scan-Fold callable keeping wide scan state strictly in SRAM."""

    program: ScanFoldProgram
    sizes: dict[str, int]
    candidate: ScanFoldCandidate
    forward_module: Any
    backward_module: Any | None
    source_directory: tempfile.TemporaryDirectory[str]
    _scratch_cache: dict[tuple[Any, ...], Any] = field(default_factory=dict, repr=False)

    @property
    def fold_chunks(self) -> int:
        tiles = self.candidate.tile_map()
        ax = self.program.spec.fold_axis
        return math.ceil(self.sizes[ax] / tiles[ax])

    @property
    def scan_chunks(self) -> int:
        tiles = self.candidate.tile_map()
        ax = self.program.spec.scan_axis
        return math.ceil(self.sizes[ax] / tiles[ax])

    @property
    def batch_grid(self) -> int:
        tiles = self.candidate.tile_map()
        return math.prod(
            math.ceil(self.sizes[a] / tiles[a]) for a in self.program.spec.batch_axes
        )

    @property
    def saved_checkpoint_bytes(self) -> int:
        """Exact byte size of saved forward tensors (``ckpt_E_S + saved_E_F``)."""
        dtype_bytes = {
            "float16": 2,
            "bfloat16": 2,
            "float32": 4,
            "float64": 8,
            "int32": 4,
            "int64": 8,
            "uint32": 4,
            "bool": 1,
        }
        total = 0
        c_r = self.scan_chunks
        if c_r > 1:
            comb_s = self.program.scan_execution_combine
            for _, nid in comb_s.results:
                node = comb_s.nodes[nid]
                elems = c_r * math.prod(self.sizes[a] for a in node.axes)
                total += elems * dtype_bytes[node.dtype]
        comb_f = self.program.fold_execution_combine
        for _, nid in comb_f.results:
            node = comb_f.nodes[nid]
            elems = math.prod(self.sizes[a] for a in node.axes)
            total += elems * dtype_bytes[node.dtype]
        return total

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
        return {
            name: tensor.contiguous()
            for name, tensor in zip(names, inputs, strict=True)
        }

    def forward_values(
        self, inputs: tuple[Any, ...]
    ) -> tuple[tuple[Any, ...], tuple[Any, ...], tuple[Any, ...]]:
        """Execute forward Scan-Fold and return ``(outputs, ckpt_E_S, saved_E_F)``."""
        import cuda.tile as ct
        import torch

        in_map = self._input_map(inputs)
        device = next(iter(in_map.values())).device
        stream = torch.cuda.current_stream(device)
        c_n = self.fold_chunks
        c_r = self.scan_chunks
        grid_b = self.batch_grid
        grid_bn = grid_b * c_n
        grid_br = grid_b * c_r
        grid_bnr = grid_b * c_n * c_r

        comb_s = self.program.scan_execution_combine
        comb_f = self.program.fold_execution_combine
        proj_f = self.program.fold_project_output
        inner_reg = (
            self.program.scan_fold_inner_project
            if c_n == 1
            else self.program.scan_fold_inner
        )

        # Stage F1 & F2 (when C_R > 1): compact scan checkpoints E_S[C_R, B, N, ...]
        checkpoints_es: tuple[Any, ...] = ()
        if c_r > 1:
            partials_es = tuple(
                self._cached_empty(
                    ("partial_es", name),
                    (c_r, *(self.sizes[a] for a in comb_s.nodes[nid].axes)),
                    getattr(torch, comb_s.nodes[nid].dtype),
                    device,
                )
                for name, nid in comb_s.results
            )
            checkpoints_es = tuple(
                torch.empty(
                    (c_r, *(self.sizes[a] for a in comb_s.nodes[nid].axes)),
                    dtype=getattr(torch, comb_s.nodes[nid].dtype),
                    device=device,
                )
                for _, nid in comb_s.results
            )
            in_mf = tuple(in_map[name] for name, _ in self.program.scan_map_fold.arguments)
            ct.launch(
                stream,
                (grid_bnr, 1, 1),
                self.forward_module.scan_partial_fold,
                (*in_mf, *partials_es),
            )
            ct.launch(
                stream,
                (grid_bn, 1, 1),
                self.forward_module.scan_partials,
                (*partials_es, *checkpoints_es),
            )

        outputs = tuple(
            torch.empty(
                tuple(self.sizes[a] for a in proj_f.nodes[nid].axes),
                dtype=getattr(torch, proj_f.nodes[nid].dtype),
                device=device,
            )
            for _, nid in proj_f.results
        )
        saved_ef = tuple(
            torch.empty(
                tuple(self.sizes[a] for a in comb_f.nodes[nid].axes),
                dtype=getattr(torch, comb_f.nodes[nid].dtype),
                device=device,
            )
            for _, nid in comb_f.results
        )

        in_inner = tuple(
            in_map[name]
            for name, _ in inner_reg.arguments
            if not name.startswith("scan_prefix.")
        )
        if c_n == 1:
            args_f3 = (
                (*in_inner, *checkpoints_es, *outputs, *saved_ef)
                if c_r > 1
                else (*in_inner, *outputs, *saved_ef)
            )
            ct.launch(
                stream,
                (grid_bnr, 1, 1),
                self.forward_module.scan_fold_inner,
                args_f3,
            )
        else:
            partials_ef = tuple(
                self._cached_empty(
                    ("partial_ef", name),
                    (c_n, *(self.sizes[a] for a in comb_f.nodes[nid].axes)),
                    getattr(torch, comb_f.nodes[nid].dtype),
                    device,
                )
                for name, nid in comb_f.results
            )
            args_f3 = (
                (*in_inner, *checkpoints_es, *partials_ef)
                if c_r > 1
                else (*in_inner, *partials_ef)
            )
            ct.launch(
                stream,
                (grid_bnr, 1, 1),
                self.forward_module.scan_fold_inner,
                args_f3,
            )
            ct.launch(
                stream,
                (grid_br, 1, 1),
                self.forward_module.fold_partials_project,
                (*partials_ef, *outputs, *saved_ef),
            )

        return outputs, checkpoints_es, saved_ef

    def backward_values(
        self,
        inputs: tuple[Any, ...],
        checkpoints_es: tuple[Any, ...],
        saved_ef: tuple[Any, ...],
        cotangents: tuple[Any, ...],
    ) -> tuple[Any, ...]:
        """Execute dual-LGP Scan-Fold backward and return gradients for all spec inputs."""
        import cuda.tile as ct
        import torch

        if (
            self.backward_module is None
            or self.program.finalize_scan_fold_vjp is None
            or self.program.embed_fold_vjp is None
        ):
            raise RuntimeError("this compiled scan-fold was compiled with backward=False")
        assert self.program.embed_scan_fold_partials is not None
        assert self.program.scan_accumulator_combine is not None

        in_map = self._input_map(inputs)
        device = next(iter(in_map.values())).device
        stream = torch.cuda.current_stream(device)
        c_n = self.fold_chunks
        c_r = self.scan_chunks
        grid_b = self.batch_grid
        grid_bn = grid_b * c_n
        grid_br = grid_b * c_r
        grid_bnr = grid_b * c_n * c_r

        spec = self.program.spec
        fold_axis = spec.fold_axis
        scan_axis = spec.scan_axis
        proj_f = self.program.fold_project_output
        comb_f = self.program.fold_execution_combine
        embed_f = self.program.embed_fold_vjp
        embed_s = self.program.embed_scan_fold_partials
        comb_as = self.program.scan_accumulator_combine
        fin_reg = self.program.finalize_scan_fold_vjp

        # Stage B0: embed_fold_vjp -> acc_F[B, R, ...]
        saved_ef_map = {
            f"saved_fold_execution.{name.removeprefix('fold_execution.')}": t
            for (name, _), t in zip(comb_f.results, saved_ef, strict=True)
        }
        out_names = tuple(name for name, _ in proj_f.results)
        if len(cotangents) != len(out_names):
            raise ValueError(
                f"expected {len(out_names)} cotangents, got {len(cotangents)}"
            )
        cot_map = {
            f"grad_output.{name}": t.contiguous()
            for name, t in zip(out_names, cotangents, strict=True)
        }
        b0_in_map = {**saved_ef_map, **cot_map}
        b0_in_args = tuple(b0_in_map[name] for name, _ in embed_f.arguments)
        acc_f_ordered = tuple(
            self._cached_empty(
                ("acc_f", name),
                tuple(self.sizes[a] for a in embed_f.nodes[nid].axes),
                getattr(torch, embed_f.nodes[nid].dtype),
                device,
            )
            for name, nid in embed_f.results
        )
        ct.launch(
            stream,
            (grid_br, 1, 1),
            self.backward_module.embed_fold_vjp,
            (*b0_in_args, *acc_f_ordered),
        )
        acc_f_map = {
            name: t
            for (name, _), t in zip(embed_f.results, acc_f_ordered, strict=True)
        }

        # Stages B1 & B2 (when C_R > 1): reverse suffix scan in A_S
        checkpoints_as: tuple[Any, ...] = ()
        if c_r > 1:
            partials_as = tuple(
                self._cached_empty(
                    ("partial_as", name),
                    (c_r, *(self.sizes[a] for a in comb_as.nodes[nid].axes)),
                    getattr(torch, comb_as.nodes[nid].dtype),
                    device,
                )
                for name, nid in comb_as.results
            )
            checkpoints_as = tuple(
                self._cached_empty(
                    ("ckpt_as", name),
                    (c_r, *(self.sizes[a] for a in comb_as.nodes[nid].axes)),
                    getattr(torch, comb_as.nodes[nid].dtype),
                    device,
                )
                for name, nid in comb_as.results
            )
            in_b1 = tuple(
                in_map[name]
                for name, _ in embed_s.arguments
                if not name.startswith(("scan_prefix.", "fold_accumulator."))
            )
            acc_f_b1 = tuple(
                acc_f_map[name]
                for name, _ in embed_s.arguments
                if name.startswith("fold_accumulator.")
            )
            ct.launch(
                stream,
                (grid_bnr, 1, 1),
                self.backward_module.embed_scan_fold_partials,
                (*in_b1, *checkpoints_es, *acc_f_b1, *partials_as),
            )
            ct.launch(
                stream,
                (grid_bn, 1, 1),
                self.backward_module.suffix_scan_partials,
                (*partials_as, *checkpoints_as),
            )

        # Stage B3: finalize_scan_fold_vjp -> grad_inputs
        grad_bufs: dict[str, Any] = {}
        fp32_cast_back: dict[str, Any] = {}
        grad_ordered: list[Any] = []
        for res_name, nid in fin_reg.results:
            in_name = res_name.removeprefix("partial_grad_input.")
            node = fin_reg.nodes[nid]
            shape = tuple(self.sizes[a] for a in node.axes)
            target_dtype = getattr(torch, node.dtype)
            is_atomic = (c_n > 1 and fold_axis not in node.axes) or (
                c_r > 1 and scan_axis not in node.axes
            )
            if is_atomic and node.dtype in {"bfloat16", "float16"}:
                buf = torch.zeros(shape, dtype=torch.float32, device=device)
                fp32_cast_back[in_name] = target_dtype
            elif is_atomic:
                buf = torch.zeros(shape, dtype=target_dtype, device=device)
            else:
                buf = torch.empty(shape, dtype=target_dtype, device=device)
            grad_bufs[in_name] = buf
            grad_ordered.append(buf)

        in_b3 = tuple(
            in_map[name]
            for name, _ in fin_reg.arguments
            if not name.startswith(
                ("scan_prefix.", "scan_suffix_acc.", "fold_accumulator.")
            )
        )
        acc_f_b3 = tuple(
            acc_f_map[name]
            for name, _ in fin_reg.arguments
            if name.startswith("fold_accumulator.")
        )
        args_b3 = (
            (*in_b3, *checkpoints_es, *checkpoints_as, *acc_f_b3, *grad_ordered)
            if c_r > 1
            else (*in_b3, *acc_f_b3, *grad_ordered)
        )
        ct.launch(
            stream,
            (grid_bnr, 1, 1),
            self.backward_module.finalize_scan_fold_vjp,
            args_b3,
        )

        for in_name, target_dtype in fp32_cast_back.items():
            grad_bufs[in_name] = grad_bufs[in_name].to(target_dtype)

        return tuple(grad_bufs.get(name) for name in spec.inputs)

    def __call__(self, *inputs: Any) -> Any:
        import torch

        if self.backward_module is None or not any(
            getattr(t, "requires_grad", False) for t in inputs
        ):
            outputs, _, _ = self.forward_values(inputs)
            return outputs[0] if len(outputs) == 1 else outputs

        compiled = self

        class _CuTileScanFoldFn(torch.autograd.Function):
            @staticmethod
            def forward(ctx: Any, *args: Any) -> Any:
                outputs, ckpt_es, saved_ef = compiled.forward_values(args)
                ctx.num_inputs = len(args)
                ctx.num_ckpt_es = len(ckpt_es)
                ctx.save_for_backward(*args, *ckpt_es, *saved_ef)
                return outputs[0] if len(outputs) == 1 else outputs

            @staticmethod
            def backward(ctx: Any, *grad_outputs: Any) -> tuple[Any, ...]:
                saved = ctx.saved_tensors
                n_in = ctx.num_inputs
                n_es = ctx.num_ckpt_es
                in_tensors = saved[:n_in]
                ckpt_es = saved[n_in : n_in + n_es]
                saved_ef = saved[n_in + n_es :]
                return compiled.backward_values(
                    in_tensors, ckpt_es, saved_ef, grad_outputs
                )

        return _CuTileScanFoldFn.apply(*inputs)


def compile_cutile_scan_fold(
    program: ScanFoldProgram,
    sizes: dict[str, int],
    candidate: ScanFoldCandidate,
) -> CompiledCuTileScanFold:
    """Emit and load forward (and optional backward) CuTile modules for a Scan-Fold."""
    directory = tempfile.TemporaryDirectory(prefix="cutilereduce_scan_fold_")
    fwd_src = emit_cutile_scan_fold_forward_source(program, sizes, candidate)
    fwd_mod = _load_source(fwd_src, directory.name, "_scan_fold_forward")
    bwd_mod = None
    if candidate.backward and program.finalize_scan_fold_vjp is not None:
        bwd_src = emit_cutile_scan_fold_backward_source(program, sizes, candidate)
        bwd_mod = _load_source(bwd_src, directory.name, "_scan_fold_backward")
    return CompiledCuTileScanFold(
        program=program,
        sizes=dict(sizes),
        candidate=candidate,
        forward_module=fwd_mod,
        backward_module=bwd_mod,
        source_directory=directory,
    )


__all__ = ["CompiledCuTileScanFold", "compile_cutile_scan_fold"]
