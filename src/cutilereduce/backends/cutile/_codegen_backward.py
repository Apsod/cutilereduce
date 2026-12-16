"""cuTile backward kernel emission (embed, finalize, inner-tiled, and chunked-frontier)."""

from __future__ import annotations

from typing import Any

from cutilereduce.compiler.operator import FoldProgram
from cutilereduce.ir.core import TensorRegion
from cutilereduce.ir.facts import build_inner_axis_plan
from cutilereduce.planning.ssa import SpecializedSchedule, TiledPlan, TiledStage

from ._codegen_common import (
    _atomic_indices,
    _axis_index_arguments,
    _binding_load,
    _emit_loop_structure,
    _monotonic_loop_upper_bound,
    _outer_coord_axes_for_plan,
    _physical_valid_lines,
    _specialize_stage_region,
    _tile_indices,
    _tile_mask_guard,
    _tiled_inner_axes,
)
from ._codegen_frontier import _emit_chunked_frontier_backward
from .regions import (
    _CT_DTYPE,
    _eligible_mma_accumulator_results,
    _emit_phase2_group,
    _emit_region,
    _identifier,
    _shape,
    _tuple,
)


def _embed_passthrough_aliases(region: TensorRegion) -> dict[str, str]:
    """Return ``{result_name: argument_name}`` for exact argument pass-through results."""
    arg_name_by_id = {node_id: name for name, node_id in region.arguments}
    return {
        res_name: arg_name_by_id[node_id]
        for res_name, node_id in region.results
        if node_id in arg_name_by_id
    }

def _emit_embed_stage(
    problem: FoldProgram,
    stage: TiledStage,
    sizes: dict[str, int],
) -> str:
    if stage.loop is not None or len(stage.epilogue) != 1:
        raise NotImplementedError("embed emission expects one map-only stage")
    region = problem.embed_output_vjp
    if region is None:
        raise ValueError("backward plan requires embed_output_vjp")
    aliases = _embed_passthrough_aliases(region)
    tiles = {partition.axis: partition.tile for partition in stage.effective_partitions}
    destinations = tuple(dict(op.attributes)["destination"] for op in stage.commits)
    materialized = tuple(
        (index, destination, node_id)
        for index, (destination, (_, node_id)) in enumerate(
            zip(destinations, region.results, strict=True)
        )
        if destination not in aliases
    )
    if not materialized:
        return ""
    helper_name = "embed_output_vjp_region"
    helper = _emit_region(helper_name, region, sizes, tiles)
    parameters = tuple(_identifier(binding.name) for binding in stage.bindings) + tuple(
        f"out_{destination.replace('.', '_')}" for _, destination, _ in materialized
    )
    lines = [
        "@ct.kernel",
        f"def {stage.name}({', '.join(parameters)}):",
        "    pid = ct.bid(0)",
    ]
    coordinates: dict[str, str] = {}
    for partition in stage.grid_partitions:
        coordinate = f"program_{partition.axis}"
        lines.extend(
            (
                f"    {coordinate} = pid % {partition.programs}",
                f"    pid = pid // {partition.programs}",
            )
        )
        coordinates[partition.axis] = coordinate
    loaded = []
    for binding in stage.bindings:
        shape = _shape(binding.axes, sizes, tiles)
        indices = _tile_indices(binding.axes, coordinates, tiles)
        name = f"tile_{binding.name.replace('.', '_')}"
        lines.append(
            f"    {name} = ct.load({_identifier(binding.name)}, {_tuple(indices)}, {_tuple(shape)}, "
            "padding_mode=ct.PaddingMode.ZERO)"
        )
        loaded.append(name)
    lines.append(f"    embedded = {helper_name}({', '.join(loaded)})")
    for index, destination, node_id in materialized:
        node = region.nodes[node_id]
        indices = _tile_indices(node.axes, coordinates, tiles)
        lines.append(
            f"    ct.store(out_{destination.replace('.', '_')}, {_tuple(indices)}, "
            f"embedded[{index}])"
        )
    return f"{helper}\n\n" + "\n".join(lines)

def _emit_finalize_stage_inner_tiled(
    problem: FoldProgram,
    stage: TiledStage,
    region: TensorRegion,
    sizes: dict[str, int],
    tiles: dict[str, int],
    tiled_inner: tuple[str, ...],
) -> str:
    """Emit Phase-1 K-loops + Strategy-1 Phase-2 output loops for tiled inner axes."""
    loop = stage.loop
    assert loop is not None
    inner_set = set(problem.spec.resolved_inner_axes)
    tiled_inner_set = set(tiled_inner)
    inner_plan = build_inner_axis_plan(
        region,
        tiled_inner,
        global_arguments=frozenset(
            b.name for b in stage.bindings if not b.name.startswith("prefix.")
        ),
    )
    tiled_arg_set = set(inner_plan.tiled_arguments)
    outer_coord_axes = _outer_coord_axes_for_plan(region, inner_plan, tiles, inner_set)
    call = next(operation for operation in loop.body if operation.op == "call_region")
    call_output_by_id = {value.id: value for value in call.outputs}
    call_output_by_name = {value.name: value for value in call.outputs}
    eligible_acc = _eligible_mma_accumulator_results(region, sizes, tiles)

    phase2_res_names = {
        res_name for group in inner_plan.phase2_groups for res_name, _ in group.results
    }
    persistent_store_dests = {
        dict(op.attributes)["destination"]
        for op in stage.commits
        if op.op == "store"
    }
    streamed_store_dests = {
        dict(op.attributes)["destination"]
        for op in loop.body
        if op.op == "store"
    }
    atomic_dests = {
        dict(op.attributes)["destination"]
        for op in (*loop.body, *stage.commits)
        if op.op == "atomic_add_relaxed"
    }

    # Phase-1 fused persistent carries (for untiled outputs only).
    fused_add_by_res: dict[str, str] = {}
    fused_add_ops: set[int] = set()
    carry_acc_dtype: dict[int, str] = {}
    for op_idx, operation in enumerate(loop.body):
        if operation.op == "add":
            call_out = call_output_by_id.get(operation.inputs[1].id)
            if (
                call_out is not None
                and call_out.name not in phase2_res_names
                and call_out.name in eligible_acc
            ):
                carry_var = f"state_{operation.inputs[0].name.replace('.', '_')}"
                fused_add_by_res[call_out.name] = carry_var
                fused_add_ops.add(op_idx)
                _, acc_dtype, _ = eligible_acc[call_out.name]
                carry_acc_dtype[operation.inputs[0].id] = acc_dtype

    result_id_by_name = dict(region.results)
    phase1_fp32_results = {
        f"partial_grad_input.{dest}"
        for dest in atomic_dests
        if f"partial_grad_input.{dest}" in result_id_by_name
        and f"partial_grad_input.{dest}" not in phase2_res_names
        and region.nodes[result_id_by_name[f"partial_grad_input.{dest}"]].dtype
        in {"bfloat16", "float16"}
    }
    phase1_acc_params = {
        res_name: f"acc_{res_name.replace('.', '_')}"
        for res_name, _ in inner_plan.phase1_results
        if res_name in fused_add_by_res
    }

    # Emit Phase-2 helpers and collect all Phase-1 frontier ids needed by Phase 2.
    phase2_helpers: list[str] = []
    phase2_specs: list[dict[str, Any]] = []
    all_frontier_ids: list[int] = []
    for g_idx, group in enumerate(inner_plan.phase2_groups):
        g_acc_params: dict[str, str] = {}
        g_fp32_results: set[str] = set()
        for res_name, res_nid in group.results:
            dest = res_name.removeprefix("partial_grad_input.")
            if dest in persistent_store_dests and res_name in eligible_acc:
                g_acc_params[res_name] = f"acc_{dest.replace('.', '_')}"
            if (
                dest in persistent_store_dests or dest in atomic_dests
            ) and region.nodes[res_nid].dtype in {"bfloat16", "float16"}:
                g_fp32_results.add(res_name)
        fn_name = f"map_finalize_phase2_{g_idx}"
        fn_src, f_ids, untiled_a_ids, idx_nodes, uses_dom = _emit_phase2_group(
            fn_name,
            region,
            group,
            sizes,
            tiles,
            accumulator_params=g_acc_params or None,
            fp32_results=g_fp32_results or None,
        )
        phase2_helpers.append(fn_src)
        for fid in f_ids:
            if fid not in all_frontier_ids:
                all_frontier_ids.append(fid)
        phase2_specs.append(
            {
                "fn_name": fn_name,
                "group": group,
                "frontier_ids": f_ids,
                "untiled_arg_ids": untiled_a_ids,
                "index_nodes": idx_nodes,
                "uses_domain_valid": uses_dom,
                "acc_params": g_acc_params,
            }
        )

    phase1_helper = _emit_region(
        "map_finalize_phase1",
        region,
        sizes,
        tiles,
        accumulator_params=phase1_acc_params or None,
        fp32_results=phase1_fp32_results or None,
        inner_plan=inner_plan,
        outer_coord_axes=outer_coord_axes,
        extra_return_ids=tuple(all_frontier_ids),
    )

    destinations = tuple(
        dict(operation.attributes)["destination"]
        for operation in (*loop.body, *stage.commits)
        if operation.op in {"store", "atomic_add_relaxed"}
    )
    parameters = tuple(_identifier(binding.name) for binding in stage.bindings) + tuple(
        f"grad_{name.replace('.', '_')}" for name in dict.fromkeys(destinations)
    )
    lines = [
        "@ct.kernel",
        f"def {stage.name}({', '.join(parameters)}):",
        "    pid = ct.bid(0)",
    ]
    coordinates: dict[str, str] = {}
    for partition in stage.grid_partitions:
        coordinate = f"program_{partition.axis}"
        lines.extend(
            (
                f"    {coordinate} = pid % {partition.programs}",
                f"    pid = pid // {partition.programs}",
            )
        )
        coordinates[partition.axis] = coordinate
    partition = next(
        item for item in stage.effective_partitions if item.axis == loop.axis.axis
    )
    partition_by_axis = {item.axis: item for item in stage.effective_partitions}
    loop_coordinate = coordinates.get(partition.axis, "0")
    tightened = _monotonic_loop_upper_bound(
        problem.map_fold, partition, partition_by_axis, coordinates
    )
    preamble, for_header, has_extra, base = _emit_loop_structure(
        partition, loop_coordinate, tightened_bound=tightened
    )
    lines.extend(preamble)

    # Outer register carries ONLY for carries that do not span tiled inner axes.
    for carry in loop.carries:
        if set(carry.argument.signature.axes) & tiled_inner_set:
            continue
        shape = _shape(carry.argument.signature.axes, sizes, tiles)
        init_dtype = carry_acc_dtype.get(
            carry.argument.id, carry.argument.signature.dtype
        )
        lines.append(
            f"    state_{carry.argument.name.replace('.', '_')} = "
            f"ct.zeros({_tuple(shape)}, {_CT_DTYPE[init_dtype]})"
        )

    binding_by_region_arg_id: dict[int, tuple[Any, Any]] = {}
    param_by_arg_name = {
        binding.name: (binding, parameter)
        for binding, parameter in zip(stage.bindings, stage.parameters, strict=True)
    }
    for arg_name, arg_nid in region.arguments:
        if arg_name in param_by_arg_name:
            binding_by_region_arg_id[arg_nid] = param_by_arg_name[arg_name]

    resident_parameters: dict[int, str] = {}
    for binding, parameter in zip(stage.bindings, stage.parameters, strict=True):
        if binding.name in tiled_arg_set:
            resident_parameters[parameter.id] = _identifier(binding.name)
        elif binding.name.startswith("prefix."):
            shape = _shape(binding.axes, sizes, tiles)
            indices = (
                loop_coordinate,
                *_tile_indices(binding.axes, coordinates, tiles),
            )
            state_var = f"state_{_identifier(binding.name)}"
            lines.append(
                f"    {state_var} = ct.reshape(ct.load({_identifier(binding.name)}, "
                f"{_tuple(indices)}, {_tuple((1, *shape))}, "
                f"padding_mode=ct.PaddingMode.ZERO), {_tuple(shape)})"
            )
            resident_parameters[parameter.id] = state_var
        elif binding in stage.resident_bindings:
            lines.append(
                _binding_load(
                    binding,
                    indent="    ",
                    coordinates=coordinates,
                    sizes=sizes,
                    tiles=tiles,
                )
            )
            resident_parameters[parameter.id] = f"tile_{_identifier(binding.name)}"

    has_domain_valid = any(n.op == "domain_valid" for n in region.nodes)

    def emit_iteration(indent: str) -> list[str]:
        tile_coordinates = {**coordinates, partition.axis: "loop_tile"}
        result: list[str] = []
        guard = (
            None
            if tightened is not None
            else _tile_mask_guard(problem.map_fold, partition_by_axis, tile_coordinates)
        )
        body_indent = indent
        if guard is not None:
            result.append(f"{indent}if {guard}:")
            body_indent += "    "
        if has_domain_valid:
            result.extend(
                f"{body_indent}{line}"
                for line in _physical_valid_lines(
                    (*problem.spec.batch_axes, *problem.spec.fold_axes),
                    partition_by_axis,
                    tile_coordinates,
                )
            )
        loaded: dict[int, str] = dict(resident_parameters)
        for binding, parameter in zip(stage.bindings, stage.parameters, strict=True):
            if parameter.id in loaded:
                continue
            name = f"tile_{binding.name.replace('.', '_')}"
            result.append(
                _binding_load(
                    binding,
                    indent=body_indent,
                    coordinates=tile_coordinates,
                    sizes=sizes,
                    tiles=tiles,
                )
            )
            loaded[parameter.id] = name

        # --- Phase 1 call ---
        arguments = [loaded[value.id] for value in call.inputs]
        arguments.extend(
            _axis_index_arguments(region, partition_by_axis, tile_coordinates, sizes)
        )
        if has_domain_valid:
            arguments.append("physical_valid")
        for res_name, _ in inner_plan.phase1_results:
            if res_name in fused_add_by_res:
                arguments.append(fused_add_by_res[res_name])
        arguments.extend(tile_coordinates.get(axis, "0") for axis in outer_coord_axes)

        unpack_vars: list[str] = []
        names: dict[int, str] = {}
        updated_prefixes: list[str] = []
        for res_name, _ in inner_plan.phase1_results:
            if res_name in fused_add_by_res:
                var = fused_add_by_res[res_name]
                names[call_output_by_name[res_name].id] = var
                unpack_vars.append(var)
            elif res_name in call_output_by_name:
                var = f"partial_{res_name.replace('.', '_')}"
                names[call_output_by_name[res_name].id] = var
                unpack_vars.append(var)
            elif res_name.startswith("updated_prefix."):
                suffix = res_name.removeprefix("updated_prefix.").replace(".", "_")
                var = f"next_prefix_{suffix}"
                unpack_vars.append(var)
                updated_prefixes.append(suffix)
            else:
                unpack_vars.append("_")
        for fid in all_frontier_ids:
            unpack_vars.append(f"frontier_{fid}")

        if unpack_vars:
            lhs_unpack = (
                f"{unpack_vars[0]},"
                if len(unpack_vars) == 1
                else ", ".join(unpack_vars)
            )
            result.append(
                f"{body_indent}{lhs_unpack} = map_finalize_phase1({', '.join(arguments)})"
            )
        else:
            result.append(f"{body_indent}map_finalize_phase1({', '.join(arguments)})")

        for suffix in updated_prefixes:
            result.append(f"{body_indent}state_prefix_{suffix} = next_prefix_{suffix}")

        # Phase-1 untiled loop-body updates/commits.
        for op_idx, operation in enumerate(loop.body):
            if operation.op == "add":
                if set(operation.outputs[0].signature.axes) & tiled_inner_set:
                    continue
                carry_name = f"state_{operation.inputs[0].name.replace('.', '_')}"
                if op_idx not in fused_add_ops:
                    result.append(
                        f"{body_indent}{carry_name} += {names[operation.inputs[1].id]}"
                    )
                names[operation.outputs[0].id] = carry_name
            elif operation.op in {"store", "atomic_add_relaxed"}:
                if set(operation.inputs[0].signature.axes) & tiled_inner_set:
                    continue
                destination = dict(operation.attributes)["destination"]
                source = names[operation.inputs[0].id]
                signature = operation.inputs[0].signature
                iteration_coordinates = {
                    **coordinates,
                    partition.axis: "loop_tile",
                }
                if operation.op == "store":
                    indices = _tile_indices(
                        signature.axes, iteration_coordinates, tiles
                    )
                    result.append(
                        f"{body_indent}ct.store(grad_{destination.replace('.', '_')}, "
                        f"{_tuple(indices)}, {source})"
                    )
                else:
                    indices = _atomic_indices(
                        signature.axes, iteration_coordinates, sizes, tiles
                    )
                    result.append(
                        f"{body_indent}ct.atomic_add(grad_{destination.replace('.', '_')}, "
                        f"{_tuple(indices)}, {source}, memory_order=ct.MemoryOrder.RELAXED)"
                    )

        # --- Phase 2 output loops ---
        for g_idx, spec in enumerate(phase2_specs):
            group = spec["group"]
            p2_indent = body_indent
            inner_coords = dict(tile_coordinates)
            for ax in group.out_axes:
                lvar = f"inner_{ax}_{g_idx}"
                tcount = (sizes[ax] + tiles[ax] - 1) // tiles[ax]
                result.append(f"{p2_indent}for {lvar} in range({tcount}):")
                p2_indent += "    "
                inner_coords[ax] = lvar

            p2_args: list[str] = [f"frontier_{fid}" for fid in spec["frontier_ids"]]
            for aid in spec["untiled_arg_ids"]:
                _, param = binding_by_region_arg_id[aid]
                p2_args.append(loaded[param.id])
            for aid in group.tiled_arg_ids:
                binding, _ = binding_by_region_arg_id[aid]
                tvar = f"p2tile_{_identifier(binding.name)}_{g_idx}"
                result.append(
                    f"{p2_indent}{tvar} = ct.load({_identifier(binding.name)}, "
                    f"{_tuple(_tile_indices(binding.axes, inner_coords, tiles))}, "
                    f"{_tuple(_shape(binding.axes, sizes, tiles))}, "
                    "padding_mode=ct.PaddingMode.ZERO)"
                )
                p2_args.append(tvar)
            for inode in spec["index_nodes"]:
                ax = inode.attribute("axis")
                part = partition_by_axis.get(ax)
                if part is None:
                    p2_args.append(f"ct.arange({sizes[ax]}, dtype={_CT_DTYPE[inode.dtype]})")
                else:
                    coord = inner_coords.get(ax, "0")
                    p2_args.append(
                        f"({coord} * {part.tile} + ct.arange({part.tile}, dtype={_CT_DTYPE[inode.dtype]}))"
                    )
            if spec["uses_domain_valid"]:
                p2_args.append("physical_valid")

            prev_vars: dict[str, str] = {}
            for res_name, res_nid in group.results:
                dest = res_name.removeprefix("partial_grad_input.")
                if dest in persistent_store_dests:
                    res_node = region.nodes[res_nid]
                    pvar = f"prev_grad_{dest.replace('.', '_')}_{g_idx}"
                    result.append(
                        f"{p2_indent}{pvar} = ct.load(grad_{dest.replace('.', '_')}, "
                        f"{_tuple(_tile_indices(res_node.axes, inner_coords, tiles))}, "
                        f"{_tuple(_shape(res_node.axes, sizes, tiles))}, "
                        "padding_mode=ct.PaddingMode.ZERO)"
                    )
                    prev_vars[res_name] = pvar
                    if res_name in spec["acc_params"]:
                        p2_args.append(pvar)

            p2_outs = [
                f"p2out_{res_name.replace('.', '_')}_{g_idx}"
                for res_name, _ in group.results
            ]
            p2_lhs = f"{p2_outs[0]}," if len(p2_outs) == 1 else ", ".join(p2_outs)
            result.append(
                f"{p2_indent}{p2_lhs} = {spec['fn_name']}({', '.join(p2_args)})"
            )
            for (res_name, res_nid), out_var in zip(group.results, p2_outs, strict=True):
                dest = res_name.removeprefix("partial_grad_input.")
                res_node = region.nodes[res_nid]
                grad_buf = f"grad_{dest.replace('.', '_')}"
                if dest in persistent_store_dests:
                    val_expr = (
                        out_var
                        if res_name in spec["acc_params"]
                        else f"({prev_vars[res_name]}) + ({out_var})"
                    )
                    indices = _tile_indices(res_node.axes, inner_coords, tiles)
                    result.append(
                        f"{p2_indent}ct.store({grad_buf}, {_tuple(indices)}, {val_expr})"
                    )
                elif dest in streamed_store_dests:
                    indices = _tile_indices(res_node.axes, inner_coords, tiles)
                    result.append(
                        f"{p2_indent}ct.store({grad_buf}, {_tuple(indices)}, {out_var})"
                    )
                else:
                    indices = _atomic_indices(res_node.axes, inner_coords, sizes, tiles)
                    result.append(
                        f"{p2_indent}ct.atomic_add({grad_buf}, {_tuple(indices)}, {out_var}, "
                        "memory_order=ct.MemoryOrder.RELAXED)"
                    )
        return result

    lines.extend(for_header)
    lines.extend(emit_iteration("        "))
    if has_extra:
        lines.extend(("    if loop_extra:", f"        loop_tile = loop_offset + {base}"))
        lines.extend(emit_iteration("        "))
    carry_results = {carry.result.id: carry for carry in loop.carries}
    for operation in stage.commits:
        if set(operation.inputs[0].signature.axes) & tiled_inner_set:
            continue
        destination = dict(operation.attributes)["destination"]
        carry = carry_results[operation.inputs[0].id]
        source = f"state_{carry.argument.name.replace('.', '_')}"
        signature = operation.inputs[0].signature
        acc_dtype = carry_acc_dtype.get(carry.argument.id, signature.dtype)
        if operation.op == "store":
            if acc_dtype != signature.dtype:
                source = f"({source}).astype({_CT_DTYPE[signature.dtype]})"
            indices = _tile_indices(signature.axes, coordinates, tiles)
            lines.append(
                f"    ct.store(grad_{destination.replace('.', '_')}, "
                f"{_tuple(indices)}, {source})"
            )
        else:
            if signature.dtype in {"bfloat16", "float16"} and acc_dtype != "float32":
                source = f"({source}).astype(ct.float32)"
            elif (
                signature.dtype not in {"bfloat16", "float16"}
                and acc_dtype != signature.dtype
            ):
                source = f"({source}).astype({_CT_DTYPE[signature.dtype]})"
            indices = _atomic_indices(signature.axes, coordinates, sizes, tiles)
            lines.append(
                f"    ct.atomic_add(grad_{destination.replace('.', '_')}, "
                f"{_tuple(indices)}, {source}, memory_order=ct.MemoryOrder.RELAXED)"
            )
    return "\n\n".join((phase1_helper, *phase2_helpers, "\n".join(lines)))

def _emit_finalize_stage(
    problem: FoldProgram,
    stage: TiledStage,
    sizes: dict[str, int],
) -> str:
    loop = stage.loop
    if loop is None:
        raise NotImplementedError("finalize emission expects a loop stage")
    raw_region = (
        problem.map_finalize_map_vjp_accumulate
        if problem.requires_prefix
        else problem.map_finalize_map_vjp
    )
    if raw_region is None:
        raise ValueError("backward plan requires a finalize region")
    region = _specialize_stage_region(raw_region, stage, problem)
    tiles = {partition.axis: partition.tile for partition in stage.effective_partitions}
    tiled_inner = _tiled_inner_axes(problem, stage)
    if tiled_inner:
        return _emit_finalize_stage_inner_tiled(
            problem, stage, region, sizes, tiles, tiled_inner
        )
    call = next(operation for operation in loop.body if operation.op == "call_region")
    call_output_by_id = {value.id: value for value in call.outputs}
    eligible_acc = _eligible_mma_accumulator_results(region, sizes, tiles)
    # Map eligible persistent loop-carry additions directly into ct.mma accumulators.
    fused_add_by_res: dict[str, str] = {}
    fused_add_ops: set[int] = set()
    carry_acc_dtype: dict[int, str] = {}
    for op_idx, operation in enumerate(loop.body):
        if operation.op == "add":
            call_out = call_output_by_id.get(operation.inputs[1].id)
            if call_out is not None and call_out.name in eligible_acc:
                carry_var = f"state_{operation.inputs[0].name.replace('.', '_')}"
                fused_add_by_res[call_out.name] = carry_var
                fused_add_ops.add(op_idx)
                _, acc_dtype, _ = eligible_acc[call_out.name]
                carry_acc_dtype[operation.inputs[0].id] = acc_dtype
    atomic_destinations = {
        dict(operation.attributes)["destination"]
        for operation in (*loop.body, *stage.commits)
        if operation.op == "atomic_add_relaxed"
    }
    result_id_by_name = dict(region.results)
    fp32_atomic_results = {
        f"partial_grad_input.{dest}"
        for dest in atomic_destinations
        if f"partial_grad_input.{dest}" in result_id_by_name
        and region.nodes[result_id_by_name[f"partial_grad_input.{dest}"]].dtype
        in {"bfloat16", "float16"}
    }
    accumulator_params = {
        res_name: f"acc_{res_name.replace('.', '_')}"
        for res_name, _ in region.results
        if res_name in fused_add_by_res
    }
    helper = _emit_region(
        "map_finalize_map_vjp",
        region,
        sizes,
        tiles,
        accumulator_params=accumulator_params or None,
        fp32_results=fp32_atomic_results or None,
    )
    destinations = tuple(
        dict(operation.attributes)["destination"]
        for operation in (*loop.body, *stage.commits)
        if operation.op in {"store", "atomic_add_relaxed"}
    )
    parameters = tuple(_identifier(binding.name) for binding in stage.bindings) + tuple(
        f"grad_{name.replace('.', '_')}" for name in dict.fromkeys(destinations)
    )
    lines = [
        "@ct.kernel",
        f"def {stage.name}({', '.join(parameters)}):",
        "    pid = ct.bid(0)",
    ]
    coordinates: dict[str, str] = {}
    for partition in stage.grid_partitions:
        coordinate = f"program_{partition.axis}"
        lines.extend(
            (
                f"    {coordinate} = pid % {partition.programs}",
                f"    pid = pid // {partition.programs}",
            )
        )
        coordinates[partition.axis] = coordinate
    partition = next(
        item for item in stage.effective_partitions if item.axis == loop.axis.axis
    )
    partition_by_axis = {item.axis: item for item in stage.effective_partitions}
    loop_coordinate = coordinates.get(partition.axis, "0")
    tightened = _monotonic_loop_upper_bound(
        problem.map_fold, partition, partition_by_axis, coordinates
    )
    preamble, for_header, has_extra, base = _emit_loop_structure(
        partition, loop_coordinate, tightened_bound=tightened
    )
    lines.extend(preamble)
    for carry in loop.carries:
        shape = _shape(carry.argument.signature.axes, sizes, tiles)
        init_dtype = carry_acc_dtype.get(
            carry.argument.id, carry.argument.signature.dtype
        )
        lines.append(
            f"    state_{carry.argument.name.replace('.', '_')} = "
            f"ct.zeros({_tuple(shape)}, {_CT_DTYPE[init_dtype]})"
        )
    resident_parameters: dict[int, str] = {}
    for binding, parameter in zip(stage.bindings, stage.parameters, strict=True):
        if binding.name.startswith("prefix."):
            shape = _shape(binding.axes, sizes, tiles)
            indices = (
                loop_coordinate,
                *_tile_indices(binding.axes, coordinates, tiles),
            )
            state_var = f"state_{_identifier(binding.name)}"
            lines.append(
                f"    {state_var} = ct.reshape(ct.load({_identifier(binding.name)}, "
                f"{_tuple(indices)}, {_tuple((1, *shape))}, "
                f"padding_mode=ct.PaddingMode.ZERO), {_tuple(shape)})"
            )
            resident_parameters[parameter.id] = state_var
        elif binding in stage.resident_bindings:
            lines.append(
                _binding_load(
                    binding,
                    indent="    ",
                    coordinates=coordinates,
                    sizes=sizes,
                    tiles=tiles,
                )
            )
            resident_parameters[parameter.id] = f"tile_{_identifier(binding.name)}"
    call_output_by_name = {value.name: value for value in call.outputs}
    has_domain_valid = any(n.op == "domain_valid" for n in region.nodes)

    def emit_iteration(indent: str) -> list[str]:
        tile_coordinates = {**coordinates, partition.axis: "loop_tile"}
        result: list[str] = []
        guard = (
            None
            if tightened is not None
            else _tile_mask_guard(problem.map_fold, partition_by_axis, tile_coordinates)
        )
        body_indent = indent
        if guard is not None:
            result.append(f"{indent}if {guard}:")
            body_indent += "    "
        if has_domain_valid:
            result.extend(
                f"{body_indent}{line}"
                for line in _physical_valid_lines(
                    (*problem.spec.batch_axes, *problem.spec.fold_axes),
                    partition_by_axis,
                    tile_coordinates,
                )
            )
        loaded: dict[int, str] = dict(resident_parameters)
        for binding, parameter in zip(stage.bindings, stage.parameters, strict=True):
            if parameter.id in loaded:
                continue
            name = f"tile_{binding.name.replace('.', '_')}"
            result.append(
                _binding_load(
                    binding,
                    indent=body_indent,
                    coordinates=tile_coordinates,
                    sizes=sizes,
                    tiles=tiles,
                )
            )
            loaded[parameter.id] = name
        arguments = [loaded[value.id] for value in call.inputs]
        arguments.extend(
            _axis_index_arguments(region, partition_by_axis, tile_coordinates, sizes)
        )
        if has_domain_valid:
            arguments.append("physical_valid")
        for res_name, _ in region.results:
            if res_name in fused_add_by_res:
                arguments.append(fused_add_by_res[res_name])
        unpack_vars: list[str] = []
        names: dict[int, str] = {}
        updated_prefixes: list[str] = []
        for res_name, _ in region.results:
            if res_name in fused_add_by_res:
                var = fused_add_by_res[res_name]
                names[call_output_by_name[res_name].id] = var
                unpack_vars.append(var)
            elif res_name in call_output_by_name:
                var = f"partial_{res_name.replace('.', '_')}"
                names[call_output_by_name[res_name].id] = var
                unpack_vars.append(var)
            elif res_name.startswith("updated_prefix."):
                suffix = res_name.removeprefix("updated_prefix.").replace(".", "_")
                var = f"next_prefix_{suffix}"
                unpack_vars.append(var)
                updated_prefixes.append(suffix)
            else:
                unpack_vars.append("_")
        lhs_unpack = (
            f"{unpack_vars[0]},"
            if len(unpack_vars) == 1
            else ", ".join(unpack_vars)
        )
        result.append(
            f"{body_indent}{lhs_unpack} = map_finalize_map_vjp({', '.join(arguments)})"
        )
        for suffix in updated_prefixes:
            result.append(f"{body_indent}state_prefix_{suffix} = next_prefix_{suffix}")
        for op_idx, operation in enumerate(loop.body):
            if operation.op == "add":
                carry_name = f"state_{operation.inputs[0].name.replace('.', '_')}"
                if op_idx not in fused_add_ops:
                    result.append(
                        f"{body_indent}{carry_name} += {names[operation.inputs[1].id]}"
                    )
                names[operation.outputs[0].id] = carry_name
            elif operation.op in {"store", "atomic_add_relaxed"}:
                destination = dict(operation.attributes)["destination"]
                source = names[operation.inputs[0].id]
                signature = operation.inputs[0].signature
                iteration_coordinates = {
                    **coordinates,
                    partition.axis: "loop_tile",
                }
                if operation.op == "store":
                    indices = _tile_indices(
                        signature.axes, iteration_coordinates, tiles
                    )
                    result.append(
                        f"{body_indent}ct.store(grad_{destination.replace('.', '_')}, "
                        f"{_tuple(indices)}, {source})"
                    )
                else:
                    indices = _atomic_indices(
                        signature.axes, iteration_coordinates, sizes, tiles
                    )
                    result.append(
                        f"{body_indent}ct.atomic_add(grad_{destination.replace('.', '_')}, "
                        f"{_tuple(indices)}, {source}, memory_order=ct.MemoryOrder.RELAXED)"
                    )
        return result

    lines.extend(for_header)
    lines.extend(emit_iteration("        "))
    if has_extra:
        lines.extend(("    if loop_extra:", f"        loop_tile = loop_offset + {base}"))
        lines.extend(emit_iteration("        "))
    carry_results = {carry.result.id: carry for carry in loop.carries}
    for operation in stage.commits:
        destination = dict(operation.attributes)["destination"]
        carry = carry_results[operation.inputs[0].id]
        source = f"state_{carry.argument.name.replace('.', '_')}"
        signature = operation.inputs[0].signature
        acc_dtype = carry_acc_dtype.get(carry.argument.id, signature.dtype)
        if operation.op == "store":
            if acc_dtype != signature.dtype:
                source = f"({source}).astype({_CT_DTYPE[signature.dtype]})"
            indices = _tile_indices(signature.axes, coordinates, tiles)
            lines.append(
                f"    ct.store(grad_{destination.replace('.', '_')}, "
                f"{_tuple(indices)}, {source})"
            )
        else:
            if signature.dtype in {"bfloat16", "float16"} and acc_dtype != "float32":
                source = f"({source}).astype(ct.float32)"
            elif signature.dtype not in {"bfloat16", "float16"} and acc_dtype != signature.dtype:
                source = f"({source}).astype({_CT_DTYPE[signature.dtype]})"
            indices = _atomic_indices(signature.axes, coordinates, sizes, tiles)
            lines.append(
                f"    ct.atomic_add(grad_{destination.replace('.', '_')}, "
                f"{_tuple(indices)}, {source}, memory_order=ct.MemoryOrder.RELAXED)"
            )
    return f"{helper}\n\n" + "\n".join(lines)

def emit_cutile_backward_source(
    specialized: SpecializedSchedule,
) -> str:
    """Emit inspectable cuTile kernels from a specialized backward schedule."""
    if getattr(specialized.target, "name", specialized.target) != "cutile":
        raise ValueError("emit_cutile_backward_source requires a CuTile schedule")
    if not isinstance(specialized.program, FoldProgram):
        raise TypeError("specialized schedule does not contain a FoldProgram")
    if not isinstance(specialized.implementation, TiledPlan):
        raise TypeError("specialized schedule does not contain a TiledPlan")
    problem = specialized.program
    plan = specialized.implementation
    sizes = dict(specialized.shape)
    if len(plan.stages) > 2 and any(b.name == "frontier_chunk" for b in plan.buffers):
        embed = plan.stages[0]
        stage1 = plan.stages[1]
        stage2_stages = plan.stages[2:]
        embed_src = _emit_embed_stage(problem, embed, sizes)
        parts = [
            "import cuda.tile as ct",
            *( [embed_src] if embed_src else [] ),
            _emit_chunked_frontier_backward(problem, stage1, stage2_stages, sizes),
        ]
        source = "\n\n".join(parts)
        compile(source, "<generated-cutile-backward>", "exec")
        return source
    if len(plan.stages) != 2:
        raise NotImplementedError("backward emission expects embed and finalize stages")
    embed, finalize = plan.stages
    embed_src = _emit_embed_stage(problem, embed, sizes)
    parts = [
        "import cuda.tile as ct",
        *( [embed_src] if embed_src else [] ),
        _emit_finalize_stage(problem, finalize, sizes),
    ]
    source = "\n\n".join(parts)
    compile(source, "<generated-cutile-backward>", "exec")
    return source
