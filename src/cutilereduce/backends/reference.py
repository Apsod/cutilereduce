"""Deterministic PyTorch interpretation of tensor regions and 5-primitive plans."""

from __future__ import annotations

from collections.abc import Mapping
import itertools
from typing import Any

from cutilereduce.ir.core import TensorRegion
from cutilereduce.compiler.operator import FoldProgram
from cutilereduce.planning.primitives import (
    ChunkedFrontierStage,
    FoldMode,
    FoldStage,
    MapFoldStage,
    MapScanStage,
    MapStage,
    PrimitivePlan,
    ScanStage,
)
from cutilereduce.planning.scheduled import (
    CommitMode,
    LocalLifetime,
    ScheduledAxis,
)
from cutilereduce.planning.ssa import AxisPartition


def _align(value: Any, source: tuple[str, ...], target: tuple[str, ...]):
    present = tuple(axis for axis in target if axis in source)
    if present != source:
        value = value.permute(*(source.index(axis) for axis in present))
    for index, axis in enumerate(target):
        if axis not in source:
            value = value.unsqueeze(index)
    return value


def _execute_region(
    region: TensorRegion,
    arguments: dict[str, Any],
    *,
    axis_origins: dict[str, int] | None = None,
    axis_sizes: dict[str, int] | None = None,
    domain_valid: Any | None = None,
) -> dict[str, Any]:
    import torch

    values = {node_id: arguments[name] for name, node_id in region.arguments}
    tensors = [
        value
        for value in (*arguments.values(), domain_valid)
        if isinstance(value, torch.Tensor)
    ]
    devices = {value.device for value in tensors}
    if len(devices) > 1:
        raise ValueError("reference execution requires tensor inputs on one device")
    device = next(iter(devices), None)
    axis_origins = axis_origins or {}
    axis_sizes = axis_sizes or {}
    alias_roots = dict(region.axis_aliases)

    def _root_axis(axis: str) -> str:
        while axis in alias_roots:
            axis = alias_roots[axis]
        return axis

    dtypes = {
        "float32": torch.float32,
        "float64": torch.float64,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bool": torch.bool,
        "int32": torch.int32,
        "uint32": torch.uint32,
        "int64": torch.int64,
    }

    def axis_extent(axis: str) -> int:
        if axis in axis_sizes:
            return axis_sizes[axis]
        root = _root_axis(axis)
        if root != axis and root in axis_sizes:
            return axis_sizes[root]
        extent = next(
            (
                arguments[name].shape[region.nodes[node_id].axes.index(root)]
                for name, node_id in region.arguments
                if root in region.nodes[node_id].axes
            ),
            None,
        )
        if extent is not None:
            return extent
        # AD can eliminate every primal argument carrying a reduced axis.
        # Explicit validity still supplies that physical domain's extent.
        if domain_valid is not None:
            domain = next(node for node in region.nodes if node.op == "domain_valid")
            if domain_valid.ndim != len(domain.axes):
                raise ValueError("domain validity must match domain axes")
            return domain_valid.shape[domain.axes.index(root)]
        raise ValueError(f"cannot infer the extent of axis {axis!r}")

    for node in region.nodes:
        if node.id in values:
            continue
        inputs = [values[value] for value in node.inputs]
        input_nodes = [region.nodes[value] for value in node.inputs]
        attrs = dict(node.attributes)
        if node.op == "domain_valid":
            shape = tuple(axis_extent(axis) for axis in node.axes)
            if domain_valid is None:
                value = torch.ones(shape, dtype=torch.bool, device=device)
            else:
                if (
                    domain_valid.dtype != torch.bool
                    or tuple(domain_valid.shape) != shape
                ):
                    raise ValueError(
                        "domain validity must be a boolean tensor over domain axes"
                    )
                value = domain_valid
        elif node.op == "axis_index":
            axis = attrs["axis"]
            extent = axis_sizes.get(axis)
            if extent is None:
                extent = axis_extent(axis)
            value = torch.arange(
                axis_origins.get(axis, 0),
                axis_origins.get(axis, 0) + extent,
                dtype=dtypes[node.dtype],
                device=device,
            )
        elif node.op == "constant":
            value = torch.tensor(
                attrs["value"], dtype=dtypes[node.dtype], device=device
            )
        elif node.op in {"zero", "full"}:
            shape = tuple(axis_extent(axis) for axis in node.axes)
            fill = 0 if node.op == "zero" else attrs["value"]
            value = torch.full(shape, fill, dtype=dtypes[node.dtype], device=device)
        elif node.op in {"add", "subtract", "multiply", "divide"}:
            left = _align(inputs[0], input_nodes[0].axes, node.axes)
            right = _align(inputs[1], input_nodes[1].axes, node.axes)
            if node.dtype == "uint32":
                op_fn = {
                    "add": torch.add,
                    "subtract": torch.subtract,
                    "multiply": torch.multiply,
                }[node.op]
                value = (
                    op_fn(left.to(torch.int64), right.to(torch.int64)) & 0xFFFFFFFF
                ).to(torch.uint32)
            else:
                value = {
                    "add": torch.add,
                    "subtract": torch.subtract,
                    "multiply": torch.multiply,
                    "divide": torch.divide,
                }[node.op](left, right)
        elif node.op in {
            "neg",
            "exp",
            "exp2",
            "log",
            "log2",
            "sqrt",
            "rsqrt",
            "abs",
            "sin",
            "cos",
            "floor",
            "tanh",
            "sigmoid",
            "log1p",
            "expm1",
            "logical_not",
        }:
            aligned_unary = _align(inputs[0], input_nodes[0].axes, node.axes)
            if node.op == "neg" and node.dtype == "uint32":
                value = ((-aligned_unary.to(torch.int64)) & 0xFFFFFFFF).to(torch.uint32)
            else:
                value = getattr(torch, node.op)(aligned_unary)
        elif node.op in {
            "minimum",
            "maximum",
            "atan2",
            "logical_and",
            "logical_or",
            "floor_divide",
            "remainder",
        }:
            aligned_binary = [
                _align(item, source.axes, node.axes)
                for item, source in zip(inputs, input_nodes, strict=True)
            ]
            if node.dtype == "uint32":
                value = getattr(torch, node.op)(
                    aligned_binary[0].to(torch.int64),
                    aligned_binary[1].to(torch.int64),
                )
                value = (value & 0xFFFFFFFF).to(torch.uint32)
            else:
                value = getattr(torch, node.op)(*aligned_binary)
        elif node.op == "stop_gradient":
            value = _align(inputs[0], input_nodes[0].axes, node.axes).detach()
        elif node.op == "clamp":
            aligned_clamp = _align(inputs[0], input_nodes[0].axes, node.axes)
            if node.dtype == "uint32":
                value = torch.clamp(
                    aligned_clamp.to(torch.int64),
                    min=attrs["min"],
                    max=attrs["max"],
                ).to(torch.uint32)
            else:
                value = torch.clamp(
                    aligned_clamp,
                    min=attrs["min"],
                    max=attrs["max"],
                )
        elif node.op == "powi":
            from cutilereduce.ir.ops import multiplication_chain

            base = _align(inputs[0], input_nodes[0].axes, node.axes)
            exponent = attrs["exponent"]
            powers = [base]
            for left, right in multiplication_chain(abs(exponent)) if exponent else ():
                powers.append(powers[left] * powers[right])
            value = powers[-1] if exponent else torch.ones_like(base)
            if exponent < 0:
                value = torch.reciprocal(value)
        elif node.op == "rename_axis":
            value = inputs[0]
        elif node.op == "cast":
            if node.dtype == "uint32":
                src = inputs[0]
                if src.is_floating_point():
                    value = (torch.trunc(src).to(torch.int64) & 0xFFFFFFFF).to(
                        torch.uint32
                    )
                else:
                    value = (src.to(torch.int64) & 0xFFFFFFFF).to(torch.uint32)
            else:
                value = inputs[0].to(dtypes[node.dtype])
        elif node.op in {"where", "mask_identity"}:
            aligned = [
                _align(item, source.axes, node.axes)
                for item, source in zip(inputs, input_nodes, strict=True)
            ]
            if node.dtype == "uint32":
                value = torch.where(
                    aligned[0],
                    aligned[1].to(torch.int64),
                    aligned[2].to(torch.int64),
                ).to(torch.uint32)
            else:
                value = torch.where(*aligned)
        elif node.op.startswith("compare_"):
            target = node.axes
            left = _align(inputs[0], input_nodes[0].axes, target)
            right = _align(inputs[1], input_nodes[1].axes, target)
            if input_nodes[0].dtype == "uint32":
                left = left.to(torch.int64)
                right = right.to(torch.int64)
            value = {
                "compare_eq": torch.eq,
                "compare_equal": torch.eq,
                "compare_ne": torch.ne,
                "compare_not_equal": torch.ne,
                "compare_lt": torch.lt,
                "compare_less": torch.lt,
                "compare_le": torch.le,
                "compare_less_equal": torch.le,
                "compare_gt": torch.gt,
                "compare_greater": torch.gt,
                "compare_ge": torch.ge,
                "compare_greater_equal": torch.ge,
            }[node.op](left, right)
        elif node.op == "scan_sum":
            dimension = input_nodes[0].axes.index(attrs["over"])
            raw_source = (
                inputs[0].to(torch.int64) if node.dtype == "uint32" else inputs[0]
            )
            source = raw_source.flip((dimension,)) if attrs.get("reverse", False) else raw_source
            value = source.cumsum(dimension)
            if attrs.get("exclusive", False):
                value = value - source
            if attrs.get("reverse", False):
                value = value.flip((dimension,))
            if node.dtype == "uint32":
                value = (value & 0xFFFFFFFF).to(torch.uint32)
        elif node.op.startswith("reduce_"):
            dims = tuple(input_nodes[0].axes.index(axis) for axis in attrs["over"])
            if node.dtype == "uint32":
                src64 = inputs[0].to(torch.int64)
                value = (
                    (src64.sum(dims) & 0xFFFFFFFF).to(torch.uint32)
                    if node.op == "reduce_sum"
                    else src64.amax(dims).to(torch.uint32)
                )
            else:
                value = (
                    inputs[0].sum(dims) if node.op == "reduce_sum" else inputs[0].amax(dims)
                )
        elif node.op in {"contract", "contract_accumulate"}:
            precision = attrs.get("precision")
            if precision is not None and precision.operand_dtype is not None:
                # Model a low-precision operand conversion while retaining the
                # declared accumulator dtype for the reference reduction.
                lhs = inputs[0].to(dtypes[precision.operand_dtype]).to(
                    dtypes[node.dtype]
                )
                rhs = inputs[1].to(dtypes[precision.operand_dtype]).to(
                    dtypes[node.dtype]
                )
            else:
                lhs, rhs = inputs[:2]
            axes = tuple(dict.fromkeys((*input_nodes[0].axes, *input_nodes[1].axes)))
            letters = dict(
                zip(
                    axes,
                    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ",
                    strict=False,
                )
            )

            def encode(xs: tuple[str, ...]) -> str:
                return "".join(letters[axis] for axis in xs)

            equation = f"{encode(input_nodes[0].axes)},{encode(input_nodes[1].axes)}->{encode(node.axes)}"
            value = torch.einsum(equation, lhs, rhs)
            if node.op == "contract_accumulate":
                value = value + inputs[2]
        elif node.op in {
            "associative_fold",
            "associative_scan_prefix",
            "associative_scan_final",
        }:
            from cutilereduce.ir.passes import program_to_region

            combine_region = program_to_region(attrs["combine_region"])
            over_axes: tuple[str, ...] = tuple(attrs["over"])
            leaf_count = len(inputs) // 2
            val_tensors = inputs[:leaf_count]
            val_nodes = input_nodes[:leaf_count]
            init_tensors = inputs[leaf_count:]
            init_nodes = input_nodes[leaf_count:]
            leaf_names = [
                name.removeprefix("left.")
                for name, _ in combine_region.arguments
                if name.startswith("left.")
            ]
            target_leaf = ".".join(attrs["result_path"])

            def _expand_init(idx: int, target_axes: tuple[str, ...]) -> Any:
                aligned = _align(init_tensors[idx], init_nodes[idx].axes, target_axes)
                shape = tuple(axis_extent(a) for a in target_axes)
                return aligned.expand(shape).clone()

            state_axes = [
                tuple(a for a in vn.axes if a not in over_axes) for vn in val_nodes
            ]
            state = {
                leaf_names[i]: _expand_init(i, state_axes[i])
                for i in range(leaf_count)
            }
            if node.op == "associative_fold":
                coords = itertools.product(*(range(axis_extent(a)) for a in over_axes))
                for coord in coords:
                    coord_map = dict(zip(over_axes, coord, strict=True))
                    step_args: dict[str, Any] = {}
                    for i, lname in enumerate(leaf_names):
                        step_args[f"left.{lname}"] = state[lname]
                        slicer = tuple(
                            coord_map[a] if a in coord_map else slice(None)
                            for a in val_nodes[i].axes
                        )
                        step_args[f"right.{lname}"] = val_tensors[i][slicer]
                    combined = _execute_region(
                        combine_region, step_args, axis_sizes=axis_sizes
                    )
                    state = combined
                value = state[target_leaf]
            else:
                if len(over_axes) != 1:
                    raise ValueError("associative scan requires one axis")
                scan_axis = over_axes[0]
                reverse = bool(attrs.get("reverse", False))
                extent = axis_extent(scan_axis)
                steps = range(extent - 1, -1, -1) if reverse else range(extent)
                prefixes_per_step = []
                for step in steps:
                    prefixes_per_step.append(state[target_leaf])
                    step_args = {}
                    for i, lname in enumerate(leaf_names):
                        slicer = tuple(
                            step if a == scan_axis else slice(None)
                            for a in val_nodes[i].axes
                        )
                        if reverse:
                            step_args[f"left.{lname}"] = val_tensors[i][slicer]
                            step_args[f"right.{lname}"] = state[lname]
                        else:
                            step_args[f"left.{lname}"] = state[lname]
                            step_args[f"right.{lname}"] = val_tensors[i][slicer]
                    state = _execute_region(
                        combine_region, step_args, axis_sizes=axis_sizes
                    )
                if node.op == "associative_scan_final":
                    value = state[target_leaf]
                else:
                    if reverse:
                        prefixes_per_step.reverse()
                    target_idx = leaf_names.index(target_leaf)
                    scan_dim = val_nodes[target_idx].axes.index(scan_axis)
                    value = torch.stack(prefixes_per_step, dim=scan_dim)
        else:
            raise NotImplementedError(f"CPU mock does not support {node.op!r}")
        values[node.id] = value
    return {name: values[node_id] for name, node_id in region.results}


def _ranges(axis: ScheduledAxis):
    return tuple(
        (start, min(axis.tile, axis.extent - start))
        for start in range(0, axis.extent, axis.tile)
    )


def execute_primitive_plan_with_backward(
    problem: FoldProgram,
    plan: PrimitivePlan,
    inputs: dict[str, Any],
    grad_output: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Interpret forward and backward stages of a PrimitivePlan via PyTorch."""
    outputs, gradients = _execute_primitive_stages(
        problem, plan, inputs, grad_output=grad_output
    )
    if gradients is None:
        raise ValueError("PrimitivePlan has no backward stages")
    return outputs, gradients


def execute_primitive_plan(
    problem: FoldProgram,
    plan: PrimitivePlan,
    inputs: dict[str, Any],
    *,
    grad_output: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Directly interpret a canonical 5-primitive PrimitivePlan on PyTorch tensors.

    Returns forward outputs when ``grad_output`` is ``None``, or input cotangents
    when ``grad_output`` is supplied for a plan containing backward stages.
    """
    outputs, gradients = _execute_primitive_stages(
        problem, plan, inputs, grad_output=grad_output
    )
    if grad_output is not None:
        if gradients is None:
            raise ValueError("PrimitivePlan has no backward stages")
        return gradients
    return outputs


def _execute_primitive_stages(
    problem: FoldProgram,
    plan: PrimitivePlan,
    inputs: dict[str, Any],
    *,
    grad_output: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    import torch

    dtypes = {
        "float32": torch.float32,
        "float64": torch.float64,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bool": torch.bool,
        "int32": torch.int32,
        "uint32": torch.uint32,
        "int64": torch.int64,
    }
    sizes = dict(plan.sizes)
    device = next(
        (v.device for v in inputs.values() if isinstance(v, torch.Tensor)),
        None,
    )
    carrier_nodes = {
        name: problem.map_fold.nodes[node_id]
        for name, node_id in problem.map_fold.results
    }
    identity_nodes = {
        name: problem.execution_identity.nodes[node_id]
        for name, node_id in problem.execution_identity.results
    }

    def slice_tensor(
        tensor: Any,
        axes: tuple[str, ...],
        locations: dict[str, tuple[int, int]],
    ) -> Any:
        index = tuple(
            slice(locations[a][0], locations[a][0] + locations[a][1])
            if a in locations
            else slice(None)
            for a in axes
        )
        return tensor[index]

    def expanded_identity(local_sizes: dict[str, int]) -> dict[str, Any]:
        raw = _execute_region(
            problem.execution_identity, {}, axis_sizes=local_sizes
        )
        result: dict[str, Any] = {}
        for name, c_node in carrier_nodes.items():
            val = raw[name]
            if device is not None and isinstance(val, torch.Tensor):
                val = val.to(device)
            aligned = _align(val, identity_nodes[name].axes, c_node.axes)
            shape = tuple(local_sizes[a] for a in c_node.axes)
            result[name] = aligned.expand(shape).clone()
        return result

    def combine_carriers(
        left: dict[str, Any],
        right: dict[str, Any],
        local_sizes: dict[str, int],
    ) -> dict[str, Any]:
        combine_args: dict[str, Any] = {}
        for arg_name, nid in problem.execution_combine.arguments:
            side, suffix = arg_name.split(".", 1)
            res_name = f"execution.{suffix}"
            src = left[res_name] if side == "left" else right[res_name]
            target_axes = problem.execution_combine.nodes[nid].axes
            combine_args[arg_name] = _align(
                src, carrier_nodes[res_name].axes, target_axes
            )
        combined = _execute_region(
            problem.execution_combine, combine_args, axis_sizes=local_sizes
        )
        out: dict[str, Any] = {}
        for res_name, nid in problem.execution_combine.results:
            src_axes = problem.execution_combine.nodes[nid].axes
            out[res_name] = _align(
                combined[res_name], src_axes, carrier_nodes[res_name].axes
            )
        return out

    def combine_many(
        items: list[dict[str, Any]],
        local_sizes: dict[str, int],
        *,
        tree: bool,
    ) -> dict[str, Any]:
        if not items:
            return expanded_identity(local_sizes)
        if not tree:
            acc = items[0]
            for nxt in items[1:]:
                acc = combine_carriers(acc, nxt, local_sizes)
            return acc
        current = list(items)
        while len(current) > 1:
            nxt_level: list[dict[str, Any]] = []
            for idx in range(0, len(current), 2):
                if idx + 1 == len(current):
                    nxt_level.append(current[idx])
                else:
                    nxt_level.append(
                        combine_carriers(
                            current[idx], current[idx + 1], local_sizes
                        )
                    )
            current = nxt_level
        return current[0]

    def alloc_carrier_dict() -> dict[str, Any]:
        return {
            name: torch.empty(
                tuple(sizes[a] for a in node.axes),
                dtype=dtypes[node.dtype],
                device=device,
            )
            for name, node in carrier_nodes.items()
        }

    def project_owner_tile(
        state_tile: dict[str, Any],
        owner_locations: dict[str, tuple[int, int]],
        local_sizes: dict[str, int],
        outputs_buf: dict[str, Any],
    ) -> None:
        proj_args: dict[str, Any] = {}
        for arg_name, nid in problem.project_output.arguments:
            key = arg_name.replace("saved_execution.", "execution.")
            proj_args[arg_name] = _align(
                state_tile[key],
                carrier_nodes[key].axes,
                problem.project_output.nodes[nid].axes,
            )
        tile_out = _execute_region(
            problem.project_output, proj_args, axis_sizes=local_sizes
        )
        for out_name, out_val in tile_out.items():
            res_node = problem.project_output.nodes[
                dict(problem.project_output.results)[out_name]
            ]
            if out_name not in outputs_buf:
                outputs_buf[out_name] = torch.empty(
                    tuple(sizes[a] for a in res_node.axes),
                    dtype=out_val.dtype,
                    device=out_val.device,
                )
            idx = tuple(
                slice(owner_locations[a][0], sum(owner_locations[a]))
                if a in owner_locations
                else slice(None)
                for a in res_node.axes
            )
            outputs_buf[out_name][idx] = out_val

    outputs: dict[str, Any] = {}
    carrier: dict[str, Any] = {}
    partials: list[dict[str, Any]] = []
    checkpoints: list[dict[str, Any]] = []
    accumulator: dict[str, Any] = {}
    gradients: dict[str, Any] | None = None

    for stage in plan.stages:
        if stage.direction == "backward" and grad_output is None:
            continue

        if isinstance(stage, MapFoldStage) and stage.direction == "forward":
            part_count = int(stage.partitions) if stage.partitioned else 1
            fold_part = AxisPartition(
                stage.fold_axis.axis,
                stage.fold_axis.extent,
                stage.fold_axis.tile,
                part_count,
            )
            batch_ranges = tuple(_ranges(ax) for ax in stage.batch_axes)
            if stage.partitioned:
                partials = [alloc_carrier_dict() for _ in range(part_count)]
            else:
                carrier = alloc_carrier_dict()

            for owner_spans in itertools.product(*batch_ranges):
                owner_loc = {
                    ax.axis: span
                    for ax, span in zip(
                        stage.batch_axes, owner_spans, strict=True
                    )
                }
                owner_sizes = sizes | {
                    axis: span[1] for axis, span in owner_loc.items()
                }
                for p_idx in range(part_count):
                    t_start, t_end = fold_part.tile_span(p_idx)
                    if stage.mode is FoldMode.FULL:
                        if t_end - t_start != 1:
                            raise ValueError(
                                "FoldMode.FULL requires a single fold tile"
                            )
                        elem_start = t_start * fold_part.tile
                        elem_size = min(
                            fold_part.tile, fold_part.extent - elem_start
                        )
                        locs = owner_loc | {
                            fold_part.axis: (elem_start, elem_size)
                        }
                        tile_in = {
                            arg_name: slice_tensor(
                                inputs[arg_name],
                                problem.spec.inputs[arg_name].axes,
                                locs,
                            )
                            for arg_name, _ in problem.map_fold.arguments
                        }
                        raw_state = _execute_region(
                            problem.map_fold,
                            tile_in,
                            axis_origins={a: s for a, (s, _) in locs.items()},
                            axis_sizes=sizes
                            | {a: sz for a, (_, sz) in locs.items()},
                        )
                        state = {
                            k: _align(
                                v,
                                problem.map_fold.nodes[
                                    dict(problem.map_fold.results)[k]
                                ].axes,
                                carrier_nodes[k].axes,
                            )
                            for k, v in raw_state.items()
                        }
                    elif stage.mode is FoldMode.ONLINE:
                        state = expanded_identity(owner_sizes)
                        for t_idx in range(t_start, t_end):
                            elem_start = t_idx * fold_part.tile
                            elem_size = min(
                                fold_part.tile, fold_part.extent - elem_start
                            )
                            locs = owner_loc | {
                                fold_part.axis: (elem_start, elem_size)
                            }
                            step_sizes = sizes | {
                                a: sz for a, (_, sz) in locs.items()
                            }
                            step_args: dict[str, Any] = {}
                            for arg_name, nid in problem.map_fold_combine.arguments:
                                target_axes = problem.map_fold_combine.nodes[
                                    nid
                                ].axes
                                if arg_name.startswith("accumulator."):
                                    c_key = "execution." + arg_name.removeprefix(
                                        "accumulator."
                                    )
                                    aligned = _align(
                                        state[c_key],
                                        carrier_nodes[c_key].axes,
                                        target_axes,
                                    )
                                    step_args[arg_name] = aligned.expand(
                                        tuple(step_sizes[a] for a in target_axes)
                                    )
                                else:
                                    sliced = slice_tensor(
                                        inputs[arg_name],
                                        problem.spec.inputs[arg_name].axes,
                                        locs,
                                    )
                                    step_args[arg_name] = _align(
                                        sliced,
                                        problem.spec.inputs[arg_name].axes,
                                        target_axes,
                                    )
                            raw_next = _execute_region(
                                problem.map_fold_combine,
                                step_args,
                                axis_origins={
                                    a: s for a, (s, _) in locs.items()
                                },
                                axis_sizes=step_sizes,
                            )
                            state = {
                                k: _align(
                                    v,
                                    problem.map_fold_combine.nodes[
                                        dict(problem.map_fold_combine.results)[
                                            k
                                        ]
                                    ].axes,
                                    carrier_nodes[k].axes,
                                )
                                for k, v in raw_next.items()
                            }
                    elif stage.mode is FoldMode.INTRA_TREE:
                        chunk_states: list[dict[str, Any]] = []
                        for t_idx in range(t_start, t_end):
                            elem_start = t_idx * fold_part.tile
                            elem_size = min(
                                fold_part.tile, fold_part.extent - elem_start
                            )
                            locs = owner_loc | {
                                fold_part.axis: (elem_start, elem_size)
                            }
                            step_sizes = sizes | {
                                a: sz for a, (_, sz) in locs.items()
                            }
                            tile_in = {
                                arg_name: slice_tensor(
                                    inputs[arg_name],
                                    problem.spec.inputs[arg_name].axes,
                                    locs,
                                )
                                for arg_name, _ in problem.map_fold.arguments
                            }
                            raw_chunk = _execute_region(
                                problem.map_fold,
                                tile_in,
                                axis_origins={
                                    a: s for a, (s, _) in locs.items()
                                },
                                axis_sizes=step_sizes,
                            )
                            chunk_states.append(
                                {
                                    k: _align(
                                        v,
                                        problem.map_fold.nodes[
                                            dict(problem.map_fold.results)[k]
                                        ].axes,
                                        carrier_nodes[k].axes,
                                    )
                                    for k, v in raw_chunk.items()
                                }
                            )
                        state = combine_many(
                            chunk_states, owner_sizes, tree=True
                        )
                    else:
                        raise NotImplementedError(
                            f"unsupported FoldMode {stage.mode!r}"
                        )

                    target_store = (
                        partials[p_idx] if stage.partitioned else carrier
                    )
                    for k, val in state.items():
                        c_idx = tuple(
                            slice(owner_loc[a][0], sum(owner_loc[a]))
                            if a in owner_loc
                            else slice(None)
                            for a in carrier_nodes[k].axes
                        )
                        target_store[k][c_idx] = val

                    if stage.epilogue_region == "project_output":
                        project_owner_tile(
                            state, owner_loc, owner_sizes, outputs
                        )

        elif isinstance(stage, FoldStage):
            part_count = int(stage.partitions)
            carrier = combine_many(
                partials[:part_count],
                sizes,
                tree=problem.execution_commutative,
            )

        elif isinstance(stage, ScanStage):
            part_count = int(stage.partitions)
            checkpoints = []
            running = expanded_identity(sizes)
            for p_idx in range(part_count):
                if stage.save_checkpoints:
                    checkpoints.append(
                        {k: v.clone() for k, v in running.items()}
                    )
                running = combine_carriers(running, partials[p_idx], sizes)
            carrier = running

        elif isinstance(stage, MapStage) and stage.direction == "forward":
            batch_ranges = tuple(_ranges(ax) for ax in stage.axes)
            for owner_spans in itertools.product(*batch_ranges):
                owner_loc = {
                    ax.axis: span
                    for ax, span in zip(stage.axes, owner_spans, strict=True)
                }
                owner_sizes = sizes | {
                    axis: span[1] for axis, span in owner_loc.items()
                }
                state_tile = {
                    k: slice_tensor(v, carrier_nodes[k].axes, owner_loc)
                    for k, v in carrier.items()
                }
                project_owner_tile(state_tile, owner_loc, owner_sizes, outputs)

        elif isinstance(stage, MapStage) and stage.direction == "backward":
            assert grad_output is not None
            embed_region = problem.embed_output_vjp
            if embed_region is None:
                raise ValueError("backward PrimitivePlan requires embed_output_vjp")
            accumulator = {}
            batch_ranges = tuple(_ranges(ax) for ax in stage.axes)
            for owner_spans in itertools.product(*batch_ranges):
                owner_loc = {
                    ax.axis: span
                    for ax, span in zip(stage.axes, owner_spans, strict=True)
                }
                owner_sizes = sizes | {
                    axis: span[1] for axis, span in owner_loc.items()
                }
                embed_args: dict[str, Any] = {}
                for arg_name, nid in embed_region.arguments:
                    arg_axes = embed_region.nodes[nid].axes
                    if arg_name.startswith("saved_execution."):
                        c_key = "execution." + arg_name.removeprefix(
                            "saved_execution."
                        )
                        src = slice_tensor(
                            carrier[c_key], carrier_nodes[c_key].axes, owner_loc
                        )
                        embed_args[arg_name] = _align(
                            src, carrier_nodes[c_key].axes, arg_axes
                        )
                    else:
                        g_key = arg_name.removeprefix("grad_output.")
                        src = slice_tensor(grad_output[g_key], arg_axes, owner_loc)
                        embed_args[arg_name] = src
                tile_acc = _execute_region(
                    embed_region,
                    embed_args,
                    axis_origins={a: s for a, (s, _) in owner_loc.items()},
                    axis_sizes=owner_sizes,
                )
                for acc_name, acc_val in tile_acc.items():
                    acc_node = embed_region.nodes[
                        dict(embed_region.results)[acc_name]
                    ]
                    if acc_name not in accumulator:
                        accumulator[acc_name] = torch.empty(
                            tuple(sizes[a] for a in acc_node.axes),
                            dtype=acc_val.dtype,
                            device=acc_val.device,
                        )
                    idx = tuple(
                        slice(owner_loc[a][0], sum(owner_loc[a]))
                        if a in owner_loc
                        else slice(None)
                        for a in acc_node.axes
                    )
                    accumulator[acc_name][idx] = acc_val

        elif (
            isinstance(stage, (MapFoldStage, MapScanStage))
            and stage.direction == "backward"
        ):
            is_scan = isinstance(stage, MapScanStage)
            finalize_region = (
                problem.map_finalize_map_vjp_accumulate
                if is_scan
                else problem.map_finalize_map_vjp
            )
            if finalize_region is None:
                raise ValueError(
                    "backward PrimitivePlan is missing its finalize region"
                )
            loop_axis = stage.scan_axis if is_scan else stage.fold_axis
            loop_programs = int(stage.partitions)
            loop_part = AxisPartition(
                loop_axis.axis,
                loop_axis.extent,
                loop_axis.tile,
                loop_programs,
            )
            outer_axes = stage.batch_axes
            outer_ranges = tuple(_ranges(ax) for ax in outer_axes)
            results_map = dict(finalize_region.results)
            outputs_meta = {out.name: out for out in stage.outputs}

            gradients = {}
            for in_name, spec in problem.spec.inputs.items():
                if not spec.differentiable:
                    continue
                if f"partial_grad_input.{in_name}" in results_map:
                    gradients[in_name] = torch.zeros_like(inputs[in_name])

            for outer_spans in itertools.product(*outer_ranges):
                outer_loc = {
                    ax.axis: span
                    for ax, span in zip(outer_axes, outer_spans, strict=True)
                }
                outer_sizes = sizes | {
                    axis: span[1] for axis, span in outer_loc.items()
                }
                for lp_idx in range(loop_programs):
                    t_start, t_end = loop_part.tile_span(lp_idx)
                    prefix_state: dict[str, Any] = {}
                    if is_scan:
                        if checkpoints:
                            prefix_state = {
                                k: slice_tensor(
                                    v, carrier_nodes[k].axes, outer_loc
                                )
                                for k, v in checkpoints[lp_idx].items()
                            }
                        else:
                            prefix_state = expanded_identity(outer_sizes)

                    persistent: dict[str, Any] = {}
                    for in_name in gradients:
                        res_name = f"partial_grad_input.{in_name}"
                        res_node = finalize_region.nodes[results_map[res_name]]
                        meta = outputs_meta.get(in_name)
                        is_persistent = (
                            meta.lifetime is LocalLifetime.PERSISTENT
                            if meta is not None
                            else loop_part.axis not in res_node.axes
                        )
                        if is_persistent:
                            persistent[in_name] = torch.zeros(
                                tuple(outer_sizes[a] for a in res_node.axes),
                                dtype=dtypes[res_node.dtype],
                                device=device,
                            )

                    for t_idx in range(t_start, t_end):
                        elem_start = t_idx * loop_part.tile
                        elem_size = min(
                            loop_part.tile, loop_part.extent - elem_start
                        )
                        locs = outer_loc | {
                            loop_part.axis: (elem_start, elem_size)
                        }
                        step_sizes = sizes | {
                            a: sz for a, (_, sz) in locs.items()
                        }
                        step_args = {}
                        for arg_name, nid in finalize_region.arguments:
                            arg_axes = finalize_region.nodes[nid].axes
                            if arg_name.startswith("accumulator."):
                                assert problem.embed_output_vjp is not None
                                acc_node = problem.embed_output_vjp.nodes[
                                    dict(problem.embed_output_vjp.results)[
                                        arg_name
                                    ]
                                ]
                                src = slice_tensor(
                                    accumulator[arg_name], acc_node.axes, locs
                                )
                                step_args[arg_name] = _align(
                                    src, acc_node.axes, arg_axes
                                )
                            elif arg_name.startswith("prefix."):
                                c_key = "execution." + arg_name.removeprefix(
                                    "prefix."
                                )
                                aligned = _align(
                                    prefix_state[c_key],
                                    carrier_nodes[c_key].axes,
                                    arg_axes,
                                )
                                step_args[arg_name] = aligned.expand(
                                    tuple(step_sizes[a] for a in arg_axes)
                                )
                            else:
                                src = slice_tensor(
                                    inputs[arg_name],
                                    problem.spec.inputs[arg_name].axes,
                                    locs,
                                )
                                step_args[arg_name] = _align(
                                    src,
                                    problem.spec.inputs[arg_name].axes,
                                    arg_axes,
                                )

                        step_out = _execute_region(
                            finalize_region,
                            step_args,
                            axis_origins={a: s for a, (s, _) in locs.items()},
                            axis_sizes=step_sizes,
                        )
                        if is_scan:
                            for res_name, val in step_out.items():
                                if res_name.startswith("updated_prefix."):
                                    c_key = (
                                        "execution."
                                        + res_name.removeprefix(
                                            "updated_prefix."
                                        )
                                    )
                                    src_axes = finalize_region.nodes[
                                        results_map[res_name]
                                    ].axes
                                    prefix_state[c_key] = _align(
                                        val,
                                        src_axes,
                                        carrier_nodes[c_key].axes,
                                    )

                        for in_name, dest in gradients.items():
                            res_name = f"partial_grad_input.{in_name}"
                            if res_name not in step_out:
                                continue
                            contrib = step_out[res_name]
                            if in_name in persistent:
                                persistent[in_name] = (
                                    persistent[in_name] + contrib
                                )
                            else:
                                meta = outputs_meta.get(in_name)
                                mode = (
                                    meta.commit_mode
                                    if meta is not None
                                    else CommitMode.ATOMIC_ADD_RELAXED
                                )
                                g_idx = tuple(
                                    slice(locs[a][0], sum(locs[a]))
                                    if a in locs
                                    else slice(None)
                                    for a in problem.spec.inputs[in_name].axes
                                )
                                if mode is CommitMode.STORE:
                                    dest[g_idx] = contrib
                                else:
                                    dest[g_idx] += contrib

                    for in_name, contrib in persistent.items():
                        meta = outputs_meta.get(in_name)
                        mode = (
                            meta.commit_mode
                            if meta is not None
                            else CommitMode.ATOMIC_ADD_RELAXED
                        )
                        if mode is CommitMode.STORE and t_start == t_end:
                            continue
                        g_idx = tuple(
                            slice(outer_loc[a][0], sum(outer_loc[a]))
                            if a in outer_loc
                            else slice(None)
                            for a in problem.spec.inputs[in_name].axes
                        )
                        if mode is CommitMode.STORE:
                            gradients[in_name][g_idx] = contrib
                        else:
                            gradients[in_name][g_idx] += contrib
        elif isinstance(stage, ChunkedFrontierStage) and stage.direction == "forward":
            from cutilereduce.ir.facts import (
                build_forward_chunked_frontier_plan,
                extract_chunked_frontier_subregions,
            )

            batch_axes = problem.spec.batch_axes
            fold_axes = problem.spec.fold_axes
            fold_axis = fold_axes[0]
            tiled_inner = tuple(a for a, _ in stage.inner_tiles)
            outer_tiles_map = dict(stage.outer_tiles)
            cf_plan = build_forward_chunked_frontier_plan(
                problem.map_fold,
                problem.execution_combine,
                problem.project_output,
                batch_axes,
                fold_axes,
                tiled_inner,
                global_arguments=frozenset(problem.spec.inputs),
            )
            p1_region, s2_regions = extract_chunked_frontier_subregions(
                problem.map_fold, cf_plan
            )
            frontier_by_id = cf_plan.frontier_by_id()

            carrier = {
                name: torch.empty(
                    tuple(sizes[a] for a in c_node.axes),
                    dtype=dtypes[c_node.dtype],
                    device=device,
                )
                for name, c_node in carrier_nodes.items()
            }

            batch_chunk_axes = tuple(
                ax for ax in stage.chunk_axes if ax.axis in batch_axes
            )
            fold_chunk_axis = next(
                ax for ax in stage.chunk_axes if ax.axis == fold_axis
            )
            r_tile_size = int(outer_tiles_map[fold_axis])

            def _gather_fwd_args(region_obj, locs, frontier_tensors=None):
                gathered: dict[str, Any] = {}
                for arg_name, nid in region_obj.arguments:
                    arg_axes = region_obj.nodes[nid].axes
                    if frontier_tensors is not None and arg_name in frontier_tensors:
                        gathered[arg_name] = frontier_tensors[arg_name]
                    else:
                        src = slice_tensor(
                            inputs[arg_name],
                            problem.spec.inputs[arg_name].axes,
                            locs,
                        )
                        gathered[arg_name] = _align(
                            src, problem.spec.inputs[arg_name].axes, arg_axes
                        )
                return gathered

            batch_chunk_ranges = tuple(_ranges(ax) for ax in batch_chunk_axes)
            fold_chunk_ranges = _ranges(fold_chunk_axis)
            for b_spans in itertools.product(*batch_chunk_ranges):
                b_loc = {
                    ax.axis: span
                    for ax, span in zip(batch_chunk_axes, b_spans, strict=True)
                }
                b_sizes = sizes | {a: sz for a, (_, sz) in b_loc.items()}
                state = expanded_identity(b_sizes)
                for r_cstart, r_clen in fold_chunk_ranges:
                    for r_start in range(r_cstart, r_cstart + r_clen, r_tile_size):
                        r_len = min(r_tile_size, r_cstart + r_clen - r_start)
                        tile_loc = b_loc | {fold_axis: (r_start, r_len)}
                        tile_sizes = b_sizes | {fold_axis: r_len}
                        tile_origins = {a: s for a, (s, _) in tile_loc.items()}

                        p1_args = _gather_fwd_args(p1_region, tile_loc)
                        p1_out = _execute_region(
                            p1_region,
                            p1_args,
                            axis_origins=tile_origins,
                            axis_sizes=tile_sizes,
                        )
                        frontier_tensors: dict[str, Any] = {}
                        tile_carrier: dict[str, Any] = {}
                        for res_name, val in p1_out.items():
                            if res_name.startswith("frontier."):
                                fid = int(res_name.split(".", 1)[1])
                                fv = frontier_by_id[fid]
                                frontier_tensors[res_name] = val.to(
                                    dtypes[fv.storage_dtype]
                                )
                            elif res_name in carrier_nodes:
                                p1_axes = p1_region.nodes[
                                    dict(p1_region.results)[res_name]
                                ].axes
                                tile_carrier[res_name] = _align(
                                    val, p1_axes, carrier_nodes[res_name].axes
                                )

                        for group in cf_plan.stage2_groups:
                            s2_reg = s2_regions[group.name]
                            s2_args = _gather_fwd_args(
                                s2_reg, tile_loc, frontier_tensors
                            )
                            s2_out = _execute_region(
                                s2_reg,
                                s2_args,
                                axis_origins=tile_origins,
                                axis_sizes=tile_sizes,
                            )
                            s2_res_map = dict(s2_reg.results)
                            for res_name, val in s2_out.items():
                                if res_name in carrier_nodes:
                                    s2_axes = s2_reg.nodes[s2_res_map[res_name]].axes
                                    tile_carrier[res_name] = _align(
                                        val, s2_axes, carrier_nodes[res_name].axes
                                    )

                        state = combine_carriers(state, tile_carrier, b_sizes)

                for k, val in state.items():
                    c_idx = tuple(
                        slice(b_loc[a][0], sum(b_loc[a]))
                        if a in b_loc
                        else slice(None)
                        for a in carrier_nodes[k].axes
                    )
                    carrier[k][c_idx] = val

                project_owner_tile(state, b_loc, b_sizes, outputs)
        elif isinstance(stage, ChunkedFrontierStage) and stage.direction == "backward":
            from cutilereduce.ir.facts import (
                build_chunked_frontier_plan,
                extract_chunked_frontier_subregions,
            )

            finalize_region = getattr(problem, stage.region)
            if finalize_region is None:
                raise ValueError(
                    "backward PrimitivePlan is missing its finalize region"
                )
            outer_axes = tuple(ax.axis for ax in stage.chunk_axes)
            tiled_inner = tuple(a for a, _ in stage.inner_tiles)
            bwd_globals = frozenset(
                name
                for name, _ in finalize_region.arguments
                if not name.startswith("prefix.")
            )
            cf_plan = build_chunked_frontier_plan(
                finalize_region,
                outer_axes,
                tiled_inner,
                global_arguments=bwd_globals,
            )
            p1_region, s2_regions = extract_chunked_frontier_subregions(
                finalize_region, cf_plan
            )
            frontier_by_id = cf_plan.frontier_by_id()
            chunk_sizes_map = {ax.axis: ax.tile for ax in stage.chunk_axes}
            results_map = dict(finalize_region.results)

            # Determine which outputs accumulate across multiple chunks.
            accumulated_grads: set[str] = set()
            for group in cf_plan.stage2_groups:
                if any(chunk_sizes_map[k] < sizes[k] for k in group.k_outer_axes):
                    for res_name, _ in group.results:
                        if res_name.startswith("partial_grad_input."):
                            accumulated_grads.add(
                                res_name.removeprefix("partial_grad_input.")
                            )

            gradients = {}
            fp32_accum_cast: dict[str, Any] = {}
            for in_name, spec in problem.spec.inputs.items():
                if not spec.differentiable:
                    continue
                if f"partial_grad_input.{in_name}" not in results_map:
                    continue
                if in_name in accumulated_grads and spec.dtype in {"bfloat16", "float16"}:
                    gradients[in_name] = torch.empty(
                        inputs[in_name].shape, dtype=torch.float32, device=device
                    )
                    fp32_accum_cast[in_name] = inputs[in_name].dtype
                else:
                    gradients[in_name] = torch.empty_like(inputs[in_name])

            def _gather_region_args(region_obj, locs, frontier_tensors=None):
                gathered: dict[str, Any] = {}
                for arg_name, nid in region_obj.arguments:
                    arg_axes = region_obj.nodes[nid].axes
                    if frontier_tensors is not None and arg_name in frontier_tensors:
                        gathered[arg_name] = frontier_tensors[arg_name]
                    elif arg_name.startswith("accumulator."):
                        assert problem.embed_output_vjp is not None
                        acc_node = problem.embed_output_vjp.nodes[
                            dict(problem.embed_output_vjp.results)[arg_name]
                        ]
                        src = slice_tensor(accumulator[arg_name], acc_node.axes, locs)
                        gathered[arg_name] = _align(src, acc_node.axes, arg_axes)
                    else:
                        src = slice_tensor(
                            inputs[arg_name],
                            problem.spec.inputs[arg_name].axes,
                            locs,
                        )
                        gathered[arg_name] = _align(
                            src, problem.spec.inputs[arg_name].axes, arg_axes
                        )
                return gathered

            chunk_ranges = tuple(_ranges(ax) for ax in stage.chunk_axes)
            for chunk_spans in itertools.product(*chunk_ranges):
                chunk_loc = {
                    ax.axis: span
                    for ax, span in zip(stage.chunk_axes, chunk_spans, strict=True)
                }
                chunk_step_sizes = sizes | {
                    a: sz for a, (_, sz) in chunk_loc.items()
                }
                chunk_origins = {a: s for a, (s, _) in chunk_loc.items()}

                p1_args = _gather_region_args(p1_region, chunk_loc)
                p1_out = _execute_region(
                    p1_region,
                    p1_args,
                    axis_origins=chunk_origins,
                    axis_sizes=chunk_step_sizes,
                )
                frontier_tensors: dict[str, Any] = {}
                for res_name, val in p1_out.items():
                    if res_name.startswith("frontier."):
                        fid = int(res_name.split(".", 1)[1])
                        fv = frontier_by_id[fid]
                        frontier_tensors[res_name] = val.to(dtypes[fv.storage_dtype])
                    elif res_name.startswith("partial_grad_input."):
                        in_name = res_name.removeprefix("partial_grad_input.")
                        g_idx = tuple(
                            slice(chunk_loc[a][0], sum(chunk_loc[a]))
                            if a in chunk_loc
                            else slice(None)
                            for a in problem.spec.inputs[in_name].axes
                        )
                        gradients[in_name][g_idx] = val.to(gradients[in_name].dtype)

                for group in cf_plan.stage2_groups:
                    s2_reg = s2_regions[group.name]
                    s2_args = _gather_region_args(s2_reg, chunk_loc, frontier_tensors)
                    s2_out = _execute_region(
                        s2_reg,
                        s2_args,
                        axis_origins=chunk_origins,
                        axis_sizes=chunk_step_sizes,
                    )
                    first_k_chunk = all(
                        chunk_loc[k][0] == 0 for k in group.k_outer_axes
                    )
                    for res_name, val in s2_out.items():
                        if not res_name.startswith("partial_grad_input."):
                            continue
                        in_name = res_name.removeprefix("partial_grad_input.")
                        g_idx = tuple(
                            slice(chunk_loc[a][0], sum(chunk_loc[a]))
                            if a in chunk_loc
                            else slice(None)
                            for a in problem.spec.inputs[in_name].axes
                        )
                        contrib = val.to(gradients[in_name].dtype)
                        if first_k_chunk:
                            gradients[in_name][g_idx] = contrib
                        else:
                            gradients[in_name][g_idx] += contrib

            for in_name, target_dtype in fp32_accum_cast.items():
                gradients[in_name] = gradients[in_name].to(target_dtype)
        else:
            raise NotImplementedError(
                f"unsupported primitive stage {stage!r}"
            )

    if not outputs and carrier:
        outputs = dict(carrier)
    return outputs, gradients


def execute_scan_program(
    program: Any,
    sizes: Mapping[str, int],
    inputs: Mapping[str, Any],
    cotangents: Mapping[str, Any] | None = None,
    *,
    chunk_size: int | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Reference CPU executor for a ``ScanProgram`` (single-chunk or chunked).

    When ``chunk_size`` is smaller than ``sizes[scan_axis]``, executes the exact
    3+3-stage chunk-checkpointed protocol (including ragged tail padding and
    ``domain_valid`` masking) mirroring the GPU schedule.
    """
    import math
    import torch

    spec = program.spec
    scan_axis = spec.scan_axis
    r_extent = int(sizes[scan_axis])
    tile_r = r_extent if chunk_size is None else int(chunk_size)
    if tile_r <= 0:
        raise ValueError("chunk_size must be positive")
    chunk_count = math.ceil(r_extent / tile_r)
    batch_axes = spec.batch_axes
    size_map = dict(sizes)
    dtypes = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
        "float64": torch.float64,
        "int32": torch.int32,
        "int64": torch.int64,
        "uint32": torch.uint32,
        "bool": torch.bool,
    }

    def _pad_chunk(tensor: Any, axes: tuple[str, ...], start: int, length: int) -> Any:
        if scan_axis not in axes:
            return tensor
        dim = axes.index(scan_axis)
        end = min(r_extent, start + length)
        valid_len = end - start
        sl = [slice(None)] * tensor.ndim
        sl[dim] = slice(start, end)
        part = tensor[tuple(sl)]
        if valid_len == length:
            return part
        pad_shape = list(part.shape)
        pad_shape[dim] = length - valid_len
        zeros = torch.zeros(pad_shape, dtype=part.dtype, device=part.device)
        return torch.cat([part, zeros], dim=dim)

    def _expand_identity(region: Any, result_prefix: str) -> dict[str, Any]:
        raw = _execute_region(region, {}, axis_sizes=size_map)
        out: dict[str, Any] = {}
        for res_name, node_id in region.results:
            leaf = res_name.removeprefix(f"{result_prefix}.")
            inner_axes = region.nodes[node_id].axes
            target_axes = (*batch_axes, *inner_axes)
            target_shape = tuple(size_map[a] for a in target_axes)
            val = raw[res_name]
            out[leaf] = val.reshape(
                (1,) * (len(target_shape) - val.ndim) + tuple(val.shape)
            ).expand(target_shape).clone()
        return out

    def _chunk_valid(start: int, length: int) -> Any:
        coords = torch.arange(start, start + length) < r_extent
        shape = (1,) * len(batch_axes) + (length,)
        target = tuple(size_map[a] for a in batch_axes) + (length,)
        return coords.reshape(shape).expand(target).clone()

    # 1. Forward: compute chunk-boundary checkpoints (E)
    checkpoints_e: list[dict[str, Any]] = []
    if chunk_count == 1:
        checkpoints_e.append(_expand_identity(program.execution_identity, "execution"))
    else:
        partials_e: list[dict[str, Any]] = []
        for c in range(chunk_count):
            start = c * tile_r
            step_sizes = {**size_map, scan_axis: tile_r}
            args = {
                name: _pad_chunk(inputs[name], spec.inputs[name].axes, start, tile_r)
                for name in spec.inputs
            }
            res = _execute_region(
                program.map_fold,
                args,
                axis_sizes=step_sizes,
                domain_valid=_chunk_valid(start, tile_r),
            )
            partials_e.append(
                {k.removeprefix("execution."): v for k, v in res.items()}
            )
        running = _expand_identity(program.execution_identity, "execution")
        for c in range(chunk_count):
            checkpoints_e.append(dict(running))
            comb_args = {
                **{f"left.{k}": v for k, v in running.items()},
                **{f"right.{k}": v for k, v in partials_e[c].items()},
            }
            comb_res = _execute_region(
                program.execution_combine, comb_args, axis_sizes=size_map
            )
            running = {k.removeprefix("execution."): v for k, v in comb_res.items()}

    # 2. Forward: chunk-local map_scan_project -> outputs
    outputs: dict[str, Any] = {}
    out_axes_map = {
        name: program.map_scan_project.nodes[nid].axes
        for name, nid in program.map_scan_project.results
    }
    for name, nid in program.map_scan_project.results:
        node = program.map_scan_project.nodes[nid]
        outputs[name] = torch.empty(
            tuple(size_map[a] for a in node.axes), dtype=dtypes[node.dtype]
        )
    for c in range(chunk_count):
        start = c * tile_r
        end = min(r_extent, start + tile_r)
        valid_len = end - start
        step_sizes = {**size_map, scan_axis: tile_r}
        args = {
            **{
                name: _pad_chunk(inputs[name], spec.inputs[name].axes, start, tile_r)
                for name in spec.inputs
            },
            **{f"prefix.{k}": v for k, v in checkpoints_e[c].items()},
        }
        res = _execute_region(
            program.map_scan_project,
            args,
            axis_sizes=step_sizes,
            domain_valid=_chunk_valid(start, tile_r),
        )
        for name, val in res.items():
            axes = out_axes_map[name]
            dim = axes.index(scan_axis)
            dst_sl = [slice(None)] * val.ndim
            dst_sl[dim] = slice(start, end)
            src_sl = [slice(None)] * val.ndim
            src_sl[dim] = slice(0, valid_len)
            outputs[name][tuple(dst_sl)] = val[tuple(src_sl)]

    if cotangents is None:
        return outputs, {}

    if program.finalize_scan_vjp is None or program.embed_scan_fold is None:
        raise ValueError("ScanProgram was lowered without backward regions")

    # 3. Backward: compute chunk-boundary suffix accumulators (A)
    checkpoints_a: list[dict[str, Any]] = [{} for _ in range(chunk_count)]
    if chunk_count == 1:
        checkpoints_a[0] = _expand_identity(program.accumulator_identity, "accumulator")
    else:
        partials_a: list[dict[str, Any]] = []
        for c in range(chunk_count):
            start = c * tile_r
            step_sizes = {**size_map, scan_axis: tile_r}
            args = {
                **{
                    name: _pad_chunk(inputs[name], spec.inputs[name].axes, start, tile_r)
                    for name in spec.inputs
                },
                **{f"prefix.{k}": v for k, v in checkpoints_e[c].items()},
                **{
                    f"grad_output.{name}": _pad_chunk(
                        cotangents[name], out_axes_map[name], start, tile_r
                    )
                    for name in outputs
                },
            }
            res = _execute_region(
                program.embed_scan_fold,
                args,
                axis_sizes=step_sizes,
                domain_valid=_chunk_valid(start, tile_r),
            )
            partials_a.append(
                {k.removeprefix("accumulator."): v for k, v in res.items()}
            )
        running_a = _expand_identity(program.accumulator_identity, "accumulator")
        for c in range(chunk_count - 1, -1, -1):
            checkpoints_a[c] = dict(running_a)
            comb_args = {
                **{f"left.{k}": v for k, v in partials_a[c].items()},
                **{f"right.{k}": v for k, v in running_a.items()},
            }
            comb_res = _execute_region(
                program.accumulator_combine, comb_args, axis_sizes=size_map
            )
            running_a = {
                k.removeprefix("accumulator."): v for k, v in comb_res.items()
            }

    # 4. Backward: chunk-local finalize_scan_vjp -> grad_inputs
    gradients: dict[str, Any] = {
        name: torch.zeros(
            tuple(size_map[a] for a in in_spec.axes), dtype=dtypes[in_spec.dtype]
        )
        for name, in_spec in spec.inputs.items()
        if in_spec.differentiable
    }
    for c in range(chunk_count):
        start = c * tile_r
        end = min(r_extent, start + tile_r)
        valid_len = end - start
        step_sizes = {**size_map, scan_axis: tile_r}
        args = {
            **{
                name: _pad_chunk(inputs[name], spec.inputs[name].axes, start, tile_r)
                for name in spec.inputs
            },
            **{f"prefix.{k}": v for k, v in checkpoints_e[c].items()},
            **{f"suffix_acc.{k}": v for k, v in checkpoints_a[c].items()},
            **{
                f"grad_output.{name}": _pad_chunk(
                    cotangents[name], out_axes_map[name], start, tile_r
                )
                for name in outputs
            },
        }
        res = _execute_region(
            program.finalize_scan_vjp,
            args,
            axis_sizes=step_sizes,
            domain_valid=_chunk_valid(start, tile_r),
        )
        for res_name, val in res.items():
            in_name = res_name.removeprefix("partial_grad_input.")
            in_axes = spec.inputs[in_name].axes
            if scan_axis in in_axes:
                dim = in_axes.index(scan_axis)
                dst_sl = [slice(None)] * val.ndim
                dst_sl[dim] = slice(start, end)
                src_sl = [slice(None)] * val.ndim
                src_sl[dim] = slice(0, valid_len)
                gradients[in_name][tuple(dst_sl)] = val[tuple(src_sl)]
            else:
                gradients[in_name] = gradients[in_name] + val

    return outputs, gradients


def execute_scan_fold_program(
    program: Any,
    sizes: Mapping[str, int],
    inputs: Mapping[str, Any],
    cotangents: Mapping[str, Any] | None = None,
    *,
    fold_chunk_size: int | None = None,
    scan_chunk_size: int | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Reference CPU executor for a fused ``ScanFoldProgram`` (single or multi-chunk)."""
    import math
    import torch

    spec = program.spec
    batch_axes = spec.batch_axes
    fold_axis = spec.fold_axis
    scan_axis = spec.scan_axis
    n_extent = int(sizes[fold_axis])
    r_extent = int(sizes[scan_axis])
    tile_n = n_extent if fold_chunk_size is None else int(fold_chunk_size)
    tile_r = r_extent if scan_chunk_size is None else int(scan_chunk_size)
    if tile_n <= 0 or tile_r <= 0:
        raise ValueError("chunk sizes must be positive")
    c_n = math.ceil(n_extent / tile_n)
    c_r = math.ceil(r_extent / tile_r)
    size_map = dict(sizes)
    dtypes = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
        "float64": torch.float64,
        "int32": torch.int32,
        "int64": torch.int64,
        "uint32": torch.uint32,
        "bool": torch.bool,
    }

    def _pad_axes(
        tensor: Any,
        axes: tuple[str, ...],
        spans: Mapping[str, tuple[int, int]],
    ) -> Any:
        out = tensor
        for ax, (start, length) in spans.items():
            if ax not in axes:
                continue
            dim = axes.index(ax)
            ext = int(size_map[ax])
            end = min(ext, start + length)
            valid_len = end - start
            sl = [slice(None)] * out.ndim
            sl[dim] = slice(start, end)
            part = out[tuple(sl)]
            if valid_len < length:
                pad_shape = list(part.shape)
                pad_shape[dim] = length - valid_len
                part = torch.cat(
                    [part, torch.zeros(pad_shape, dtype=part.dtype, device=part.device)],
                    dim=dim,
                )
            out = part
        return out

    def _expand_id(
        region: Any, result_prefix: str, outer_axes: tuple[str, ...], local_sizes: Mapping[str, int]
    ) -> dict[str, Any]:
        raw = _execute_region(region, {}, axis_sizes=dict(local_sizes))
        out: dict[str, Any] = {}
        for res_name, nid in region.results:
            leaf = res_name.removeprefix(f"{result_prefix}.")
            inner_axes = region.nodes[nid].axes
            target_axes = (*outer_axes, *inner_axes)
            target_shape = tuple(int(local_sizes[a]) for a in target_axes)
            val = raw[res_name]
            out[leaf] = val.reshape(
                (1,) * (len(target_shape) - val.ndim) + tuple(val.shape)
            ).expand(target_shape).clone()
        return out

    def _valid_bnr(n_start: int, n_len: int, r_start: int, r_len: int) -> Any:
        vn = (torch.arange(n_start, n_start + n_len) < n_extent).reshape(
            (1,) * len(batch_axes) + (n_len, 1)
        )
        vr = (torch.arange(r_start, r_start + r_len) < r_extent).reshape(
            (1,) * len(batch_axes) + (1, r_len)
        )
        target = tuple(int(size_map[a]) for a in batch_axes) + (n_len, r_len)
        return (vn & vr).expand(target).clone()

    # 1. Forward: chunk-boundary scan checkpoints E_S[cn][cr] of shape (*batch, tile_n, *inner)
    ckpt_es: list[list[dict[str, Any]]] = [
        [{} for _ in range(c_r)] for _ in range(c_n)
    ]
    for cn in range(c_n):
        n_start = cn * tile_n
        comb_sizes = {**size_map, fold_axis: tile_n}
        if c_r == 1:
            ckpt_es[cn][0] = _expand_id(
                program.scan_execution_identity,
                "scan_execution",
                spec.scan_batch_axes,
                comb_sizes,
            )
            continue
        partials_s: list[dict[str, Any]] = []
        for cr in range(c_r):
            r_start = cr * tile_r
            step_sizes = {**size_map, fold_axis: tile_n, scan_axis: tile_r}
            spans = {fold_axis: (n_start, tile_n), scan_axis: (r_start, tile_r)}
            args = {
                name: _pad_axes(inputs[name], spec.inputs[name].axes, spans)
                for name in spec.inputs
            }
            res = _execute_region(
                program.scan_map_fold,
                args,
                axis_sizes=step_sizes,
                domain_valid=_valid_bnr(n_start, tile_n, r_start, tile_r),
            )
            part_map: dict[str, Any] = {}
            for k, v in res.items():
                leaf = k.removeprefix("execution.")
                node_axes = program.scan_map_fold.nodes[dict(program.scan_map_fold.results)[k]].axes
                if fold_axis not in node_axes:
                    # Broadcast shared acting leaf across fold_axis
                    target_axes = (*batch_axes, fold_axis, *(a for a in node_axes if a not in batch_axes))
                    v = _align(v, node_axes, target_axes).expand(
                        tuple(int(comb_sizes[a]) for a in target_axes)
                    ).clone()
                part_map[leaf] = v
            partials_s.append(part_map)
        running = _expand_id(
            program.scan_execution_identity,
            "scan_execution",
            spec.scan_batch_axes,
            comb_sizes,
        )
        for cr in range(c_r):
            ckpt_es[cn][cr] = dict(running)
            comb_args = {
                **{f"left.{k}": v for k, v in running.items()},
                **{f"right.{k}": v for k, v in partials_s[cr].items()},
            }
            comb_res = _execute_region(
                program.scan_execution_combine, comb_args, axis_sizes=comb_sizes
            )
            running = {k.removeprefix("scan_execution."): v for k, v in comb_res.items()}

    # 2. Forward: scan_fold_inner over (cn, cr) -> combine over cn -> project outputs + saved E_F
    out_region = program.fold_project_output
    out_axes_map = {
        name: out_region.nodes[nid].axes for name, nid in out_region.results
    }
    outputs: dict[str, Any] = {
        name: torch.empty(
            tuple(int(size_map[a]) for a in out_region.nodes[nid].axes),
            dtype=dtypes[out_region.nodes[nid].dtype],
        )
        for name, nid in out_region.results
    }
    fe_axes_map = {
        name.removeprefix("fold_execution."): program.scan_fold_inner.nodes[nid].axes
        for name, nid in program.scan_fold_inner.results
    }
    saved_ef: dict[str, Any] = {
        name.removeprefix("fold_execution."): torch.empty(
            tuple(int(size_map[a]) for a in program.scan_fold_inner.nodes[nid].axes),
            dtype=dtypes[program.scan_fold_inner.nodes[nid].dtype],
        )
        for name, nid in program.scan_fold_inner.results
    }

    for cr in range(c_r):
        r_start = cr * tile_r
        r_end = min(r_extent, r_start + tile_r)
        r_valid = r_end - r_start
        r_sizes = {**size_map, scan_axis: tile_r}
        if c_n == 1:
            spans = {fold_axis: (0, tile_n), scan_axis: (r_start, tile_r)}
            step_sizes = {**size_map, fold_axis: tile_n, scan_axis: tile_r}
            args = {
                **{
                    name: _pad_axes(inputs[name], spec.inputs[name].axes, spans)
                    for name in spec.inputs
                },
                **{f"scan_prefix.{k}": v for k, v in ckpt_es[0][cr].items()},
            }
            res = _execute_region(
                program.scan_fold_inner_project,
                args,
                axis_sizes=step_sizes,
                domain_valid=_valid_bnr(0, tile_n, r_start, tile_r),
            )
            for name in outputs:
                val = res[name]
                dim = out_axes_map[name].index(scan_axis)
                dst_sl = [slice(None)] * val.ndim
                dst_sl[dim] = slice(r_start, r_end)
                src_sl = [slice(None)] * val.ndim
                src_sl[dim] = slice(0, r_valid)
                outputs[name][tuple(dst_sl)] = val[tuple(src_sl)]
            for leaf in saved_ef:
                val = res[f"fold_execution.{leaf}"]
                dim = fe_axes_map[leaf].index(scan_axis)
                dst_sl = [slice(None)] * val.ndim
                dst_sl[dim] = slice(r_start, r_end)
                src_sl = [slice(None)] * val.ndim
                src_sl[dim] = slice(0, r_valid)
                saved_ef[leaf][tuple(dst_sl)] = val[tuple(src_sl)]
        else:
            running_f = _expand_id(
                program.fold_execution_identity,
                "fold_execution",
                spec.fold_batch_axes,
                r_sizes,
            )
            for cn in range(c_n):
                n_start = cn * tile_n
                spans = {fold_axis: (n_start, tile_n), scan_axis: (r_start, tile_r)}
                step_sizes = {**size_map, fold_axis: tile_n, scan_axis: tile_r}
                args = {
                    **{
                        name: _pad_axes(inputs[name], spec.inputs[name].axes, spans)
                        for name in spec.inputs
                    },
                    **{f"scan_prefix.{k}": v for k, v in ckpt_es[cn][cr].items()},
                }
                res_f = _execute_region(
                    program.scan_fold_inner,
                    args,
                    axis_sizes=step_sizes,
                    domain_valid=_valid_bnr(n_start, tile_n, r_start, tile_r),
                )
                comb_args = {
                    **{f"left.{k}": v for k, v in running_f.items()},
                    **{
                        f"right.{k.removeprefix('fold_execution.')}": v
                        for k, v in res_f.items()
                    },
                }
                comb_f = _execute_region(
                    program.fold_execution_combine, comb_args, axis_sizes=r_sizes
                )
                running_f = {
                    k.removeprefix("fold_execution."): v for k, v in comb_f.items()
                }
            proj_res = _execute_region(
                program.fold_project_output,
                {f"fold_execution.{k}": v for k, v in running_f.items()},
                axis_sizes=r_sizes,
            )
            for name in outputs:
                val = proj_res[name]
                dim = out_axes_map[name].index(scan_axis)
                dst_sl = [slice(None)] * val.ndim
                dst_sl[dim] = slice(r_start, r_end)
                src_sl = [slice(None)] * val.ndim
                src_sl[dim] = slice(0, r_valid)
                outputs[name][tuple(dst_sl)] = val[tuple(src_sl)]
            for leaf in saved_ef:
                val = running_f[leaf]
                dim = fe_axes_map[leaf].index(scan_axis)
                dst_sl = [slice(None)] * val.ndim
                dst_sl[dim] = slice(r_start, r_end)
                src_sl = [slice(None)] * val.ndim
                src_sl[dim] = slice(0, r_valid)
                saved_ef[leaf][tuple(dst_sl)] = val[tuple(src_sl)]

    if cotangents is None:
        return outputs, {}

    if program.finalize_scan_fold_vjp is None or program.embed_fold_vjp is None:
        raise ValueError("ScanFoldProgram was lowered without backward regions")

    # 3. Backward Stage B0: embed_fold_vjp on compact saved_E_F[B, R, ...] -> acc_F[B, R, ...]
    b0_args = {
        **{f"saved_fold_execution.{k}": v for k, v in saved_ef.items()},
        **{f"grad_output.{name}": cotangents[name] for name in outputs},
    }
    b0_res = _execute_region(program.embed_fold_vjp, b0_args, axis_sizes=size_map)
    acc_f = {k.removeprefix("fold_accumulator."): v for k, v in b0_res.items()}
    acc_f_axes = {
        name.removeprefix("fold_accumulator."): program.embed_fold_vjp.nodes[nid].axes
        for name, nid in program.embed_fold_vjp.results
    }

    # 4. Backward Stages B1 & B2: reverse suffix scan over scan chunks in A_S
    ckpt_as: list[list[dict[str, Any]]] = [
        [{} for _ in range(c_r)] for _ in range(c_n)
    ]
    for cn in range(c_n):
        n_start = cn * tile_n
        comb_sizes = {**size_map, fold_axis: tile_n}
        if c_r == 1:
            ckpt_as[cn][0] = _expand_id(
                program.scan_accumulator_identity,
                "scan_accumulator",
                spec.scan_batch_axes,
                comb_sizes,
            )
            continue
        partials_a: list[dict[str, Any]] = []
        for cr in range(c_r):
            r_start = cr * tile_r
            spans = {fold_axis: (n_start, tile_n), scan_axis: (r_start, tile_r)}
            step_sizes = {**size_map, fold_axis: tile_n, scan_axis: tile_r}
            args = {
                **{
                    name: _pad_axes(inputs[name], spec.inputs[name].axes, spans)
                    for name in spec.inputs
                },
                **{f"scan_prefix.{k}": v for k, v in ckpt_es[cn][cr].items()},
                **{
                    f"fold_accumulator.{k}": _pad_axes(
                        acc_f[k], acc_f_axes[k], {scan_axis: (r_start, tile_r)}
                    )
                    for k in acc_f
                },
            }
            res_a = _execute_region(
                program.embed_scan_fold_partials,
                args,
                axis_sizes=step_sizes,
                domain_valid=_valid_bnr(n_start, tile_n, r_start, tile_r),
            )
            partials_a.append(
                {k.removeprefix("scan_accumulator."): v for k, v in res_a.items()}
            )
        running_a = _expand_id(
            program.scan_accumulator_identity,
            "scan_accumulator",
            spec.scan_batch_axes,
            comb_sizes,
        )
        for cr in range(c_r - 1, -1, -1):
            ckpt_as[cn][cr] = dict(running_a)
            comb_args = {
                **{f"left.{k}": v for k, v in partials_a[cr].items()},
                **{f"right.{k}": v for k, v in running_a.items()},
            }
            comb_a = _execute_region(
                program.scan_accumulator_combine, comb_args, axis_sizes=comb_sizes
            )
            running_a = {
                k.removeprefix("scan_accumulator."): v for k, v in comb_a.items()
            }

    # 5. Backward Stage B3: finalize_scan_fold_vjp across (cn, cr) -> grad_inputs
    gradients: dict[str, Any] = {
        name: torch.zeros(
            tuple(int(size_map[a]) for a in in_spec.axes), dtype=dtypes[in_spec.dtype]
        )
        for name, in_spec in spec.inputs.items()
        if in_spec.differentiable
    }
    for cn in range(c_n):
        n_start = cn * tile_n
        n_end = min(n_extent, n_start + tile_n)
        n_valid = n_end - n_start
        for cr in range(c_r):
            r_start = cr * tile_r
            r_end = min(r_extent, r_start + tile_r)
            r_valid = r_end - r_start
            spans = {fold_axis: (n_start, tile_n), scan_axis: (r_start, tile_r)}
            step_sizes = {**size_map, fold_axis: tile_n, scan_axis: tile_r}
            args = {
                **{
                    name: _pad_axes(inputs[name], spec.inputs[name].axes, spans)
                    for name in spec.inputs
                },
                **{f"scan_prefix.{k}": v for k, v in ckpt_es[cn][cr].items()},
                **{f"scan_suffix_acc.{k}": v for k, v in ckpt_as[cn][cr].items()},
                **{
                    f"fold_accumulator.{k}": _pad_axes(
                        acc_f[k], acc_f_axes[k], {scan_axis: (r_start, tile_r)}
                    )
                    for k in acc_f
                },
            }
            res_g = _execute_region(
                program.finalize_scan_fold_vjp,
                args,
                axis_sizes=step_sizes,
                domain_valid=_valid_bnr(n_start, tile_n, r_start, tile_r),
            )
            for res_name, val in res_g.items():
                in_name = res_name.removeprefix("partial_grad_input.")
                in_axes = spec.inputs[in_name].axes
                dst_sl = [slice(None)] * val.ndim
                src_sl = [slice(None)] * val.ndim
                if fold_axis in in_axes:
                    d_n = in_axes.index(fold_axis)
                    dst_sl[d_n] = slice(n_start, n_end)
                    src_sl[d_n] = slice(0, n_valid)
                if scan_axis in in_axes:
                    d_r = in_axes.index(scan_axis)
                    dst_sl[d_r] = slice(r_start, r_end)
                    src_sl[d_r] = slice(0, r_valid)
                gradients[in_name][tuple(dst_sl)] += val[tuple(src_sl)]

    return outputs, gradients
