"""cuTile kernel emission for 2-stage chunked-frontier forward and backward."""

from __future__ import annotations

from cutilereduce.compiler.operator import FoldProgram
from cutilereduce.ir.facts import (
    build_chunked_frontier_plan,
    build_forward_chunked_frontier_plan,
    slice_region_by_results,
)
from cutilereduce.ir.passes import realize_contraction_precision
from cutilereduce.planning.ssa import TiledStage

from ._codegen_common import (
    _axis_index_arguments,
    _binding_load,
    _emit_swizzled_grid_coords,
    _outer_coord_axes_for_plan,
    _physical_valid_lines,
    _specialize_stage_region,
    _tile_indices,
    _tile_mask_guard,
)
from .regions import (
    _CT_DTYPE,
    _eligible_mma_accumulator_plans,
    _emit_phase2_group,
    _emit_region,
    _identifier,
    _shape,
    _tuple,
)


def _emit_frontier_stage1_prologue(
    *,
    stage1: TiledStage,
    s1_params: tuple[str, ...],
    phase1_fn_name: str,
    problem: FoldProgram,
    region,
    cf_plan,
    outer_axes: tuple[str, ...],
    chunk_set: set[str],
    sizes: dict[str, int],
    tiles: dict[str, int],
    partition_by_axis: dict,
    tiled_arg_set: set[str],
    outer_coord_axes: tuple[str, ...],
) -> tuple[list[str], dict[str, str], dict[str, str], str, str | None]:
    """Emit shared Stage-1 frontier kernel header, swizzled grid, guard, loads, and phase-1 call."""
    lines = [
        "@ct.kernel",
        f"def {stage1.name}({', '.join(s1_params)}):",
    ]
    s1_grid_specs: list[tuple[str, str, str, str | None]] = []
    for a in outer_axes:
        if a in chunk_set:
            s1_grid_specs.append((a, f"local_{a}", f"count_{a}", f"off_{a}"))
        else:
            tcount = (sizes[a] + tiles[a] - 1) // tiles[a]
            s1_grid_specs.append((a, f"local_{a}", str(tcount), None))
    s1_grid_lines, local_coords, global_coords = _emit_swizzled_grid_coords(
        s1_grid_specs
    )
    lines.extend(s1_grid_lines)

    has_domain_valid = any(n.op == "domain_valid" for n in region.nodes)
    guard1 = _tile_mask_guard(problem.map_fold, partition_by_axis, global_coords)
    body_indent = "    "
    if guard1 is not None:
        lines.append(f"    if {guard1}:")
        body_indent = "        "
    if has_domain_valid:
        lines.extend(
            f"{body_indent}{line}"
            for line in _physical_valid_lines(
                outer_axes, partition_by_axis, global_coords
            )
        )
    p1_arg_exprs: list[str] = []
    for binding in stage1.bindings:
        if binding.name in tiled_arg_set:
            p1_arg_exprs.append(_identifier(binding.name))
        else:
            lines.append(
                _binding_load(
                    binding,
                    indent=body_indent,
                    coordinates=global_coords,
                    sizes=sizes,
                    tiles=tiles,
                )
            )
            p1_arg_exprs.append(f"tile_{_identifier(binding.name)}")
    p1_arg_exprs.extend(
        _axis_index_arguments(region, partition_by_axis, global_coords, sizes)
    )
    if has_domain_valid:
        p1_arg_exprs.append("physical_valid")
    p1_arg_exprs.extend(global_coords.get(a, "0") for a in outer_coord_axes)

    unpack_vars = [
        f"s1out_{idx}" for idx in range(len(cf_plan.stage1_results))
    ] + [f"fval_{fv.node_id}" for fv in cf_plan.frontier_values]
    lhs = f"{unpack_vars[0]}," if len(unpack_vars) == 1 else ", ".join(unpack_vars)
    lines.append(f"{body_indent}{lhs} = {phase1_fn_name}({', '.join(p1_arg_exprs)})")
    return lines, local_coords, global_coords, body_indent, guard1


def _emit_frontier_value_stores(
    lines: list[str],
    *,
    frontier_values,
    sizes: dict[str, int],
    tiles: dict[str, int],
    local_coords: dict[str, str],
    global_coords: dict[str, str],
    body_indent: str,
) -> None:
    """Mask out-of-bounds tail lanes, narrow to storage dtype, and store Stage-1 frontier tiles."""
    for fv in frontier_values:
        fvar = f"fval_{fv.node_id}"
        fshape = _shape(fv.axes, sizes, tiles)
        tail_axes = [a for a in fv.axes if sizes[a] % tiles[a] != 0]
        if tail_axes:
            terms: list[str] = []
            for ta in tail_axes:
                dim = fv.axes.index(ta)
                m_shape = tuple(
                    tiles[ta] if d == dim else 1 for d in range(len(fv.axes))
                )
                tvar = f"fvalid_{fv.node_id}_{ta}"
                lines.append(
                    f"{body_indent}{tvar} = ct.reshape(({global_coords[ta]} * {tiles[ta]} + "
                    f"ct.arange({tiles[ta]}, dtype=ct.int32)) < {sizes[ta]}, {_tuple(m_shape)})"
                )
                terms.append(tvar)
            cond = " & ".join(terms)
            lines.append(
                f"{body_indent}{fvar} = ct.where(ct.broadcast_to({cond}, {_tuple(fshape)}), "
                f"{fvar}, ct.full({_tuple(fshape)}, 0.0, {_CT_DTYPE[fv.ir_dtype]}))"
            )
        if fv.storage_dtype != fv.ir_dtype:
            lines.append(
                f"{body_indent}{fvar} = ({fvar}).astype({_CT_DTYPE[fv.storage_dtype]})"
            )
        local_idx = _tile_indices(fv.axes, local_coords, tiles)
        lines.append(
            f"{body_indent}ct.store(frontier_{fv.node_id}, {_tuple(local_idx)}, {fvar})"
        )


def _emit_chunked_frontier_forward(
    problem: FoldProgram,
    stage1: TiledStage,
    stage2_stages: tuple[TiledStage, ...],
    sizes: dict[str, int],
    *,
    save_execution: bool,
) -> str:
    """Emit Stage-1 frontier + Stage-2 combine/project kernels for chunked-frontier forward."""
    batch_axes = problem.spec.batch_axes
    fold_axes = problem.spec.fold_axes
    fold_axis = fold_axes[0]
    outer_axes = (*batch_axes, *fold_axes)
    inner_set = set(problem.spec.resolved_inner_axes)
    tiles = {p.axis: p.tile for p in stage1.effective_partitions}
    partition_by_axis = {p.axis: p for p in stage1.effective_partitions}
    s1_attrs = dict(stage1.epilogue[0].attributes)
    chunks = dict(s1_attrs["chunks"])
    tiled_inner = tuple(s1_attrs["tiled_inner"])

    region = _specialize_stage_region(problem.map_fold, stage1, problem)
    combine_reg = realize_contraction_precision(problem.execution_combine)
    project_reg = realize_contraction_precision(problem.project_output)
    identity_reg = problem.execution_identity
    cf_plan = build_forward_chunked_frontier_plan(
        region,
        combine_reg,
        project_reg,
        batch_axes,
        fold_axes,
        tiled_inner,
        global_arguments=frozenset(problem.spec.inputs),
    )
    inner_plan = cf_plan.inner_plan
    tiled_arg_set = set(inner_plan.tiled_arguments)
    outer_coord_axes = _outer_coord_axes_for_plan(region, inner_plan, tiles, inner_set)
    arg_name_by_id = {nid: name for name, nid in region.arguments}
    frontier_by_id = cf_plan.frontier_by_id()
    frontier_storage_dtypes = {
        fv.node_id: fv.storage_dtype for fv in cf_plan.frontier_values
    }
    chunked_axes = tuple(a for a in outer_axes if chunks[a] < sizes[a])
    chunk_set = set(chunked_axes)
    scalar_params = tuple(
        item for a in chunked_axes for item in (f"off_{a}", f"count_{a}")
    )
    scalar_names = tuple(rname for rname, _ in cf_plan.stage1_results)
    scalar_nids = tuple(rnid for _, rnid in cf_plan.stage1_results)
    region_res_map = dict(region.results)
    project_res_map = dict(project_reg.results)
    identity_res_map = {
        name: (idx, identity_reg.nodes[nid])
        for idx, (name, nid) in enumerate(identity_reg.results)
    }

    sections: list[str] = ["import cuda.tile as ct"]
    sections.append(_emit_region("execution_identity", identity_reg, sizes, tiles))

    # --- Helper 1: map_fold_phase1 ---
    phase1_helper = _emit_region(
        "map_fold_phase1",
        region,
        sizes,
        tiles,
        inner_plan=inner_plan,
        outer_coord_axes=outer_coord_axes,
        extra_return_ids=tuple(fv.node_id for fv in cf_plan.frontier_values),
    )
    sections.append(phase1_helper)

    # --- Kernel 1: map_fold_frontier ---
    s1_params = (
        tuple(_identifier(b.name) for b in stage1.bindings)
        + tuple(f"frontier_{fv.node_id}" for fv in cf_plan.frontier_values)
        + tuple(f"scalar_{idx}" for idx in range(len(scalar_names)))
        + scalar_params
    )
    lines1, local_coords, global_coords, body_indent, _ = _emit_frontier_stage1_prologue(
        stage1=stage1,
        s1_params=s1_params,
        phase1_fn_name="map_fold_phase1",
        problem=problem,
        region=region,
        cf_plan=cf_plan,
        outer_axes=outer_axes,
        chunk_set=chunk_set,
        sizes=sizes,
        tiles=tiles,
        partition_by_axis=partition_by_axis,
        tiled_arg_set=tiled_arg_set,
        outer_coord_axes=outer_coord_axes,
    )

    for idx, rnid in enumerate(scalar_nids):
        rnode = region.nodes[rnid]
        rshape = _shape(rnode.axes, sizes, tiles)
        s_idx = (
            local_coords[fold_axis],
            *_tile_indices(rnode.axes, local_coords, tiles),
        )
        lines1.append(
            f"{body_indent}ct.store(scalar_{idx}, {_tuple(s_idx)}, "
            f"ct.reshape(s1out_{idx}, {_tuple((1, *rshape))}))"
        )

    _emit_frontier_value_stores(
        lines1,
        frontier_values=cf_plan.frontier_values,
        sizes=sizes,
        tiles=tiles,
        local_coords=local_coords,
        global_coords=global_coords,
        body_indent=body_indent,
    )
    sections.append("\n".join(lines1))

    # --- Helpers & Kernels 2_g: combine + project Stage-2 groups ---
    is_chunked_r = chunks[fold_axis] < sizes[fold_axis]
    scalar_proj_set = set(cf_plan.scalar_project_results)

    for g_idx, (group, s2_stage) in enumerate(
        zip(cf_plan.stage2_groups, stage2_stages, strict=True)
    ):
        scheduled_fids = tuple(dict(s2_stage.epilogue[0].attributes)["frontier_ids"])
        if scheduled_fids != group.frontier_ids:
            raise ValueError(
                f"frontier id mismatch in {s2_stage.name}: schedule={scheduled_fids} vs codegen={group.frontier_ids}"
            )
        inner_names = tuple(rname for rname, _ in group.results)
        group_carriers = (*scalar_names, *inner_names)
        carrier_pos = {cname: i for i, cname in enumerate(group_carriers)}
        group_proj_names = (
            *cf_plan.project_results_by_group[g_idx],
            *(cf_plan.scalar_project_results if g_idx == 0 else ()),
        )
        writes_scalar = (g_idx == 0) and bool(scalar_names)

        combine_g = slice_region_by_results(combine_reg, group_carriers)
        combine_fn = f"execution_combine_{g_idx}"
        sections.append(_emit_region(combine_fn, combine_g, sizes, tiles))

        project_g = (
            slice_region_by_results(project_reg, group_proj_names)
            if group_proj_names
            else None
        )
        project_fn = f"project_output_{g_idx}"
        if project_g is not None:
            sections.append(_emit_region(project_fn, project_g, sizes, tiles))

        p2_fn = f"map_fold_phase2_{g_idx}"
        idx_nodes = tuple(region.nodes[iid] for iid in group.index_node_ids)
        fn_src, f_ids, untiled_a_ids, _, _ = _emit_phase2_group(
            p2_fn,
            region,
            group.as_inner_output_group(),
            sizes,
            tiles,
            frontier_ids_override=group.frontier_ids,
            untiled_arg_ids_override=group.untiled_arg_ids,
            index_nodes_override=idx_nodes,
            uses_domain_valid_override=group.uses_domain_valid,
            frontier_storage_dtypes=frontier_storage_dtypes,
        )
        sections.append(fn_src)

        k_set = set(group.k_outer_axes)
        all_arg_ids = (*untiled_a_ids, *group.tiled_arg_ids)
        base_input_params = (
            tuple(f"frontier_{fid}" for fid in f_ids)
            + tuple(f"scalar_{idx}" for idx in range(len(scalar_names)))
            + tuple(_identifier(arg_name_by_id[aid]) for aid in all_arg_ids)
        )

        def _emit_fwd_s2_kernel(kernel_name: str, *, mode: str) -> str:
            # mode in {"direct", "first", "mid", "last"}
            extra_params: list[str] = []
            if mode == "direct":
                extra_params.extend(
                    f"out_{pname.replace('.', '_')}" for pname in group_proj_names
                )
                if save_execution:
                    if writes_scalar:
                        extra_params.extend(
                            f"saved_{cname.replace('.', '_')}"
                            for cname in scalar_names
                        )
                    extra_params.extend(
                        f"saved_{cname.replace('.', '_')}" for cname in inner_names
                    )
            elif mode == "first":
                extra_params.extend(
                    f"carrier_{cname.replace('.', '_')}" for cname in inner_names
                )
                if writes_scalar:
                    extra_params.extend(
                        f"scalar_curr_{idx}" for idx in range(len(scalar_names))
                    )
            elif mode == "mid":
                extra_params.extend(
                    f"carrier_{cname.replace('.', '_')}" for cname in inner_names
                )
                extra_params.extend(
                    f"scalar_prev_{idx}" for idx in range(len(scalar_names))
                )
                if writes_scalar:
                    extra_params.extend(
                        f"scalar_curr_{idx}" for idx in range(len(scalar_names))
                    )
            else:  # mode == "last"
                extra_params.extend(
                    f"carrier_{cname.replace('.', '_')}" for cname in inner_names
                )
                extra_params.extend(
                    f"scalar_prev_{idx}" for idx in range(len(scalar_names))
                )
                extra_params.extend(
                    f"out_{pname.replace('.', '_')}" for pname in group_proj_names
                )
                if save_execution and writes_scalar:
                    extra_params.extend(
                        f"saved_{cname.replace('.', '_')}" for cname in scalar_names
                    )

            k_params = (*base_input_params, *extra_params, *scalar_params)
            klines = [
                "@ct.kernel",
                f"def {kernel_name}({', '.join(k_params)}):",
            ]
            s2_grid_specs: list[tuple[str, str, str, str | None]] = []
            for a in group.grid_outer_axes:
                if a in chunk_set:
                    s2_grid_specs.append((a, f"local_{a}", f"count_{a}", f"off_{a}"))
                else:
                    tcount = (sizes[a] + tiles[a] - 1) // tiles[a]
                    s2_grid_specs.append((a, f"local_{a}", str(tcount), None))
            for d in group.grid_inner_axes:
                tcount = (sizes[d] + tiles[d] - 1) // tiles[d]
                s2_grid_specs.append((d, f"program_{d}", str(tcount), None))
            s2_grid_lines, g_local, g_global = _emit_swizzled_grid_coords(
                s2_grid_specs
            )
            klines.extend(s2_grid_lines)

            non_trivial_inner = [
                d for d in group.grid_inner_axes if g_global.get(d, "0") != "0"
            ]
            inner_zero_cond = (
                " & ".join(f"({g_global[d]} == 0)" for d in non_trivial_inner)
                if non_trivial_inner
                else None
            )

            # Load K-invariant arguments once before the fold loop.
            resident_args: dict[int, str] = {}
            for aid in all_arg_ids:
                anode = region.nodes[aid]
                if not (set(anode.axes) & k_set):
                    aname = _identifier(arg_name_by_id[aid])
                    tvar = f"res_{aname}"
                    klines.append(
                        f"    {tvar} = ct.load({aname}, "
                        f"{_tuple(_tile_indices(anode.axes, g_global, tiles))}, "
                        f"{_tuple(_shape(anode.axes, sizes, tiles))}, "
                        "padding_mode=ct.PaddingMode.ZERO)"
                    )
                    resident_args[aid] = tvar

            # Initialize running carrier state.
            if mode in {"direct", "first"}:
                klines.append("    _id = execution_identity()")
                init_exprs: list[str] = []
                for cname in group_carriers:
                    id_idx, id_node = identity_res_map[cname]
                    target_node = region.nodes[region_res_map[cname]]
                    src_shape = tuple(
                        tiles.get(a, sizes[a]) if a in id_node.axes else 1
                        for a in target_node.axes
                    )
                    tgt_shape = _shape(target_node.axes, sizes, tiles)
                    init_exprs.append(
                        f"ct.broadcast_to(ct.reshape(_id[{id_idx}], {_tuple(src_shape)}), "
                        f"{_tuple(tgt_shape)})"
                    )
                klines.append(f"    state = {_tuple(tuple(init_exprs))}")
            else:
                state_vars: list[str] = []
                for idx, cname in enumerate(scalar_names):
                    cnode = region.nodes[region_res_map[cname]]
                    cshape = _shape(cnode.axes, sizes, tiles)
                    cidx = _tile_indices(cnode.axes, g_global, tiles)
                    svar = f"init_s_{idx}"
                    klines.append(
                        f"    {svar} = ct.load(scalar_prev_{idx}, {_tuple(cidx)}, "
                        f"{_tuple(cshape)}, padding_mode=ct.PaddingMode.ZERO)"
                    )
                    state_vars.append(svar)
                for idx, cname in enumerate(inner_names):
                    cnode = region.nodes[region_res_map[cname]]
                    cshape = _shape(cnode.axes, sizes, tiles)
                    cidx = _tile_indices(cnode.axes, g_global, tiles)
                    ivar = f"init_i_{idx}"
                    klines.append(
                        f"    {ivar} = ct.load(carrier_{cname.replace('.', '_')}, {_tuple(cidx)}, "
                        f"{_tuple(cshape)}, padding_mode=ct.PaddingMode.ZERO)"
                    )
                    state_vars.append(ivar)
                klines.append(f"    state = {_tuple(tuple(state_vars))}")

            # Fold loop over k_outer_axes (fold_axis).
            indent = "    "
            iter_local = dict(g_local)
            iter_global = dict(g_global)
            for k in group.k_outer_axes:
                if k in chunk_set:
                    klines.append(f"{indent}for local_{k} in range(count_{k}):")
                    indent += "    "
                    klines.append(f"{indent}global_{k} = off_{k} + local_{k}")
                    iter_local[k] = f"local_{k}"
                    iter_global[k] = f"global_{k}"
                else:
                    tcount = (sizes[k] + tiles[k] - 1) // tiles[k]
                    klines.append(f"{indent}for local_{k} in range({tcount}):")
                    indent += "    "
                    iter_local[k] = f"local_{k}"
                    iter_global[k] = f"local_{k}"

            guard2 = _tile_mask_guard(problem.map_fold, partition_by_axis, iter_global)
            if guard2 is not None:
                klines.append(f"{indent}if {guard2}:")
                indent += "    "
            if group.uses_domain_valid:
                klines.extend(
                    f"{indent}{line}"
                    for line in _physical_valid_lines(
                        outer_axes, partition_by_axis, iter_global
                    )
                )

            p2_call_args: list[str] = []
            for fid in f_ids:
                fv = frontier_by_id[fid]
                fvar = f"ftile_{fid}"
                klines.append(
                    f"{indent}{fvar} = ct.load(frontier_{fid}, "
                    f"{_tuple(_tile_indices(fv.axes, iter_local, tiles))}, "
                    f"{_tuple(_shape(fv.axes, sizes, tiles))}, "
                    "padding_mode=ct.PaddingMode.ZERO)"
                )
                p2_call_args.append(fvar)
            for aid in all_arg_ids:
                if aid in resident_args:
                    p2_call_args.append(resident_args[aid])
                else:
                    anode = region.nodes[aid]
                    aname = _identifier(arg_name_by_id[aid])
                    tvar = f"ktile_{aname}"
                    klines.append(
                        f"{indent}{tvar} = ct.load({aname}, "
                        f"{_tuple(_tile_indices(anode.axes, iter_global, tiles))}, "
                        f"{_tuple(_shape(anode.axes, sizes, tiles))}, "
                        "padding_mode=ct.PaddingMode.ZERO)"
                    )
                    p2_call_args.append(tvar)
            for inode in idx_nodes:
                ax = inode.attribute("axis")
                part = partition_by_axis.get(ax)
                if part is None:
                    p2_call_args.append(
                        f"ct.arange({sizes[ax]}, dtype={_CT_DTYPE[inode.dtype]})"
                    )
                else:
                    coord = iter_global.get(ax, "0")
                    p2_call_args.append(
                        f"({coord} * {part.tile} + ct.arange({part.tile}, dtype={_CT_DTYPE[inode.dtype]}))"
                    )
            if group.uses_domain_valid:
                p2_call_args.append("physical_valid")

            p2_vars = [f"p2_{idx}" for idx in range(len(inner_names))]
            p2_lhs = f"{p2_vars[0]}," if len(p2_vars) == 1 else ", ".join(p2_vars)
            klines.append(f"{indent}{p2_lhs} = {p2_fn}({', '.join(p2_call_args)})")

            for idx, rnid in enumerate(scalar_nids):
                rnode = region.nodes[rnid]
                rshape = _shape(rnode.axes, sizes, tiles)
                s_idx = (
                    iter_local[fold_axis],
                    *_tile_indices(rnode.axes, iter_local, tiles),
                )
                klines.append(
                    f"{indent}stile_{idx} = ct.reshape(ct.load(scalar_{idx}, "
                    f"{_tuple(s_idx)}, {_tuple((1, *rshape))}, "
                    f"padding_mode=ct.PaddingMode.ZERO), {_tuple(rshape)})"
                )

            scalar_pos = {cname: idx for idx, cname in enumerate(scalar_names)}
            inner_pos = {cname: idx for idx, cname in enumerate(inner_names)}
            combine_args: list[str] = []
            for arg_name, _ in combine_g.arguments:
                side, suffix = arg_name.split(".", 1)
                cname = f"execution.{suffix}"
                if side == "left":
                    combine_args.append(f"state[{carrier_pos[cname]}]")
                elif cname in scalar_pos:
                    combine_args.append(f"stile_{scalar_pos[cname]}")
                else:
                    combine_args.append(f"p2_{inner_pos[cname]}")
            klines.append(
                f"{indent}state = {combine_fn}({', '.join(combine_args)})"
            )

            # Epilogue stores.
            if mode in {"direct", "last"}:
                if project_g is not None:
                    proj_args = ", ".join(
                        f"state[{carrier_pos[arg_name]}]"
                        for arg_name, _ in project_g.arguments
                    )
                    klines.append(f"    visible = {project_fn}({proj_args})")
                    for p_idx, pname in enumerate(group_proj_names):
                        pnode = project_reg.nodes[project_res_map[pname]]
                        pshape = _shape(pnode.axes, sizes, tiles)
                        pindices = _tile_indices(pnode.axes, g_global, tiles) or ("0",)
                        store_line = (
                            f"ct.store(out_{pname.replace('.', '_')}, {_tuple(pindices)}, "
                            f"ct.reshape(visible[{p_idx}], {_tuple(pshape)}))"
                        )
                        if pname in scalar_proj_set and inner_zero_cond is not None:
                            klines.append(f"    if {inner_zero_cond}:")
                            klines.append(f"        {store_line}")
                        else:
                            klines.append(f"    {store_line}")
                if save_execution:
                    for cname in inner_names:
                        cnode = region.nodes[region_res_map[cname]]
                        cshape = _shape(cnode.axes, sizes, tiles)
                        cidx = _tile_indices(cnode.axes, g_global, tiles)
                        buf_name = (
                            f"saved_{cname.replace('.', '_')}"
                            if mode == "direct"
                            else f"carrier_{cname.replace('.', '_')}"
                        )
                        klines.append(
                            f"    ct.store({buf_name}, {_tuple(cidx)}, "
                            f"ct.reshape(state[{carrier_pos[cname]}], {_tuple(cshape)}))"
                        )
                    if writes_scalar:
                        s_indent = "        " if inner_zero_cond is not None else "    "
                        if inner_zero_cond is not None:
                            klines.append(f"    if {inner_zero_cond}:")
                        for cname in scalar_names:
                            cnode = region.nodes[region_res_map[cname]]
                            cshape = _shape(cnode.axes, sizes, tiles)
                            cidx = _tile_indices(cnode.axes, g_global, tiles)
                            klines.append(
                                f"{s_indent}ct.store(saved_{cname.replace('.', '_')}, {_tuple(cidx)}, "
                                f"ct.reshape(state[{carrier_pos[cname]}], {_tuple(cshape)}))"
                            )
            else:
                for cname in inner_names:
                    cnode = region.nodes[region_res_map[cname]]
                    cshape = _shape(cnode.axes, sizes, tiles)
                    cidx = _tile_indices(cnode.axes, g_global, tiles)
                    klines.append(
                        f"    ct.store(carrier_{cname.replace('.', '_')}, {_tuple(cidx)}, "
                        f"ct.reshape(state[{carrier_pos[cname]}], {_tuple(cshape)}))"
                    )
                if writes_scalar:
                    s_indent = "        " if inner_zero_cond is not None else "    "
                    if inner_zero_cond is not None:
                        klines.append(f"    if {inner_zero_cond}:")
                    for idx, cname in enumerate(scalar_names):
                        cnode = region.nodes[region_res_map[cname]]
                        cshape = _shape(cnode.axes, sizes, tiles)
                        cidx = _tile_indices(cnode.axes, g_global, tiles)
                        klines.append(
                            f"{s_indent}ct.store(scalar_curr_{idx}, {_tuple(cidx)}, "
                            f"ct.reshape(state[{carrier_pos[cname]}], {_tuple(cshape)}))"
                        )
            return "\n".join(klines)

        if not is_chunked_r:
            sections.append(_emit_fwd_s2_kernel(s2_stage.name, mode="direct"))
        else:
            sections.append(_emit_fwd_s2_kernel(f"{s2_stage.name}_first", mode="first"))
            sections.append(_emit_fwd_s2_kernel(f"{s2_stage.name}_mid", mode="mid"))
            sections.append(_emit_fwd_s2_kernel(f"{s2_stage.name}_last", mode="last"))

    source = "\n\n".join(sections)
    compile(source, "<generated-cutile>", "exec")
    return source

def _emit_chunked_frontier_backward(
    problem: FoldProgram,
    stage1: TiledStage,
    stage2_stages: tuple[TiledStage, ...],
    sizes: dict[str, int],
) -> str:
    """Emit Stage-1 frontier kernel + atomic-free Stage-2 kernels for chunked-frontier backward."""
    if problem.map_finalize_map_vjp is None:
        raise ValueError("chunked-frontier backward requires map_finalize_map_vjp")
    s1_attrs = dict(stage1.epilogue[0].attributes)
    chunks = dict(s1_attrs["chunks"])
    tiled_inner = tuple(s1_attrs["tiled_inner"])
    outer_axes = (*problem.spec.batch_axes, *problem.spec.fold_axes)
    inner_set = set(problem.spec.resolved_inner_axes)

    region = _specialize_stage_region(problem.map_finalize_map_vjp, stage1, problem)
    tiles = {p.axis: p.tile for p in stage1.effective_partitions}
    partition_by_axis = {p.axis: p for p in stage1.effective_partitions}
    bwd_globals = frozenset(
        name for name, _ in region.arguments if not name.startswith("prefix.")
    )
    cf_plan = build_chunked_frontier_plan(
        region, outer_axes, tiled_inner, global_arguments=bwd_globals
    )
    inner_plan = cf_plan.inner_plan
    tiled_arg_set = set(inner_plan.tiled_arguments)
    outer_coord_axes = _outer_coord_axes_for_plan(region, inner_plan, tiles, inner_set)
    arg_name_by_id = {nid: name for name, nid in region.arguments}
    frontier_by_id = cf_plan.frontier_by_id()
    frontier_storage_dtypes = {
        fv.node_id: fv.storage_dtype for fv in cf_plan.frontier_values
    }
    chunked_axes = tuple(a for a in outer_axes if chunks[a] < sizes[a])
    chunk_set = set(chunked_axes)
    scalar_params = tuple(
        item for a in chunked_axes for item in (f"off_{a}", f"count_{a}")
    )

    sections: list[str] = []

    # --- Helper 1: map_finalize_phase1 ---
    phase1_helper = _emit_region(
        "map_finalize_phase1",
        region,
        sizes,
        tiles,
        inner_plan=inner_plan,
        outer_coord_axes=outer_coord_axes,
        extra_return_ids=tuple(fv.node_id for fv in cf_plan.frontier_values),
    )
    sections.append(phase1_helper)

    # --- Kernel 1: map_finalize_frontier ---
    s1_grad_dests = tuple(
        res_name.removeprefix("partial_grad_input.")
        for res_name, _ in cf_plan.stage1_results
    )
    s1_params = (
        tuple(_identifier(b.name) for b in stage1.bindings)
        + tuple(f"frontier_{fv.node_id}" for fv in cf_plan.frontier_values)
        + tuple(f"grad_{dest.replace('.', '_')}" for dest in s1_grad_dests)
        + scalar_params
    )
    lines1, local_coords, global_coords, body_indent, guard1 = (
        _emit_frontier_stage1_prologue(
            stage1=stage1,
            s1_params=s1_params,
            phase1_fn_name="map_finalize_phase1",
            problem=problem,
            region=region,
            cf_plan=cf_plan,
            outer_axes=outer_axes,
            chunk_set=chunk_set,
            sizes=sizes,
            tiles=tiles,
            partition_by_axis=partition_by_axis,
            tiled_arg_set=tiled_arg_set,
            outer_coord_axes=outer_coord_axes,
        )
    )

    for idx, (res_name, res_nid) in enumerate(cf_plan.stage1_results):
        dest = res_name.removeprefix("partial_grad_input.")
        res_node = region.nodes[res_nid]
        indices = _tile_indices(res_node.axes, global_coords, tiles)
        lines1.append(
            f"{body_indent}ct.store(grad_{dest.replace('.', '_')}, {_tuple(indices)}, s1out_{idx})"
        )

    _emit_frontier_value_stores(
        lines1,
        frontier_values=cf_plan.frontier_values,
        sizes=sizes,
        tiles=tiles,
        local_coords=local_coords,
        global_coords=global_coords,
        body_indent=body_indent,
    )

    if guard1 is not None:
        lines1.append("    else:")
        for fv in cf_plan.frontier_values:
            fshape = _shape(fv.axes, sizes, tiles)
            local_idx = _tile_indices(fv.axes, local_coords, tiles)
            lines1.append(
                f"        ct.store(frontier_{fv.node_id}, {_tuple(local_idx)}, "
                f"ct.zeros({_tuple(fshape)}, {_CT_DTYPE[fv.storage_dtype]}))"
            )
        for res_name, res_nid in cf_plan.stage1_results:
            dest = res_name.removeprefix("partial_grad_input.")
            res_node = region.nodes[res_nid]
            rshape = _shape(res_node.axes, sizes, tiles)
            indices = _tile_indices(res_node.axes, global_coords, tiles)
            lines1.append(
                f"        ct.store(grad_{dest.replace('.', '_')}, {_tuple(indices)}, "
                f"ct.zeros({_tuple(rshape)}, {_CT_DTYPE[res_node.dtype]}))"
            )
    sections.append("\n".join(lines1))

    # --- Helpers & Kernels 2_g: atomic-free Stage-2 output contractions ---
    eligible_acc = _eligible_mma_accumulator_plans(region, sizes, tiles)
    for g_idx, (group, s2_stage) in enumerate(
        zip(cf_plan.stage2_groups, stage2_stages, strict=True)
    ):
        scheduled_fids = tuple(dict(s2_stage.epilogue[0].attributes)["frontier_ids"])
        if scheduled_fids != group.frontier_ids:
            raise ValueError(
                f"frontier id mismatch in {s2_stage.name}: schedule={scheduled_fids} vs codegen={group.frontier_ids}"
            )
        g_acc_params: dict[str, str] = {}
        g_mma_layout_res: set[str] = set()
        g_acc_shapes: dict[str, tuple[int, ...]] = {}
        g_acc_perms: dict[str, tuple[int, ...]] = {}
        g_fp32_results: set[str] = set()
        for res_name, res_nid in group.results:
            dest = res_name.removeprefix("partial_grad_input.")
            if res_name in eligible_acc:
                _, _, _, canon_shape, out_perm = eligible_acc[res_name]
                g_acc_params[res_name] = f"acc_{dest.replace('.', '_')}"
                if out_perm is not None:
                    g_mma_layout_res.add(res_name)
                    g_acc_shapes[res_name] = canon_shape
                    g_acc_perms[res_name] = out_perm
            if region.nodes[res_nid].dtype in {"bfloat16", "float16"}:
                g_fp32_results.add(res_name)

        fn_name = f"map_finalize_phase2_{g_idx}"
        idx_nodes = tuple(region.nodes[iid] for iid in group.index_node_ids)
        fn_src, f_ids, untiled_a_ids, _, _ = _emit_phase2_group(
            fn_name,
            region,
            group.as_inner_output_group(),
            sizes,
            tiles,
            accumulator_params=g_acc_params or None,
            mma_layout_acc_results=g_mma_layout_res or None,
            fp32_results=g_fp32_results or None,
            frontier_ids_override=group.frontier_ids,
            untiled_arg_ids_override=group.untiled_arg_ids,
            index_nodes_override=idx_nodes,
            uses_domain_valid_override=group.uses_domain_valid,
            frontier_storage_dtypes=frontier_storage_dtypes,
        )
        sections.append(fn_src)

        is_chunked_k = any(chunks[k] < sizes[k] for k in group.k_outer_axes)
        k_set = set(group.k_outer_axes)
        destinations = tuple(
            res_name.removeprefix("partial_grad_input.") for res_name, _ in group.results
        )
        all_arg_ids = (*untiled_a_ids, *group.tiled_arg_ids)
        s2_params = (
            tuple(f"frontier_{fid}" for fid in f_ids)
            + tuple(_identifier(arg_name_by_id[aid]) for aid in all_arg_ids)
            + tuple(f"grad_{dest.replace('.', '_')}" for dest in destinations)
            + scalar_params
        )

        def _emit_s2_kernel(kernel_name: str, *, mode: str) -> str:
            klines = [
                "@ct.kernel",
                f"def {kernel_name}({', '.join(s2_params)}):",
            ]
            s2_grid_specs: list[tuple[str, str, str, str | None]] = []
            for a in group.grid_outer_axes:
                if a in chunk_set:
                    s2_grid_specs.append((a, f"local_{a}", f"count_{a}", f"off_{a}"))
                else:
                    tcount = (sizes[a] + tiles[a] - 1) // tiles[a]
                    s2_grid_specs.append((a, f"local_{a}", str(tcount), None))
            for d in group.grid_inner_axes:
                tcount = (sizes[d] + tiles[d] - 1) // tiles[d]
                s2_grid_specs.append((d, f"program_{d}", str(tcount), None))
            s2_grid_lines, g_local, g_global = _emit_swizzled_grid_coords(
                s2_grid_specs
            )
            klines.extend(s2_grid_lines)

            # Load K-invariant arguments once before the K-loop.
            resident_args: dict[int, str] = {}
            for aid in all_arg_ids:
                anode = region.nodes[aid]
                if not (set(anode.axes) & k_set):
                    aname = _identifier(arg_name_by_id[aid])
                    tvar = f"res_{aname}"
                    klines.append(
                        f"    {tvar} = ct.load({aname}, "
                        f"{_tuple(_tile_indices(anode.axes, g_global, tiles))}, "
                        f"{_tuple(_shape(anode.axes, sizes, tiles))}, "
                        "padding_mode=ct.PaddingMode.ZERO)"
                    )
                    resident_args[aid] = tvar

            # Initialize FP32 register accumulators (in MMA canonical layout if permuted).
            acc_vars: dict[str, str] = {}
            acc_dtypes: dict[str, str] = {}
            for res_name, res_nid in group.results:
                dest = res_name.removeprefix("partial_grad_input.")
                res_node = region.nodes[res_nid]
                adtype = (
                    "float32"
                    if res_node.dtype in {"bfloat16", "float16"}
                    else res_node.dtype
                )
                avar = f"acc_{dest.replace('.', '_')}"
                acc_vars[res_name] = avar
                acc_dtypes[res_name] = adtype
                init_shape = g_acc_shapes.get(
                    res_name, _shape(res_node.axes, sizes, tiles)
                )
                klines.append(
                    f"    {avar} = ct.zeros({_tuple(init_shape)}, {_CT_DTYPE[adtype]})"
                )

            # Nested K-loop(s) over group.k_outer_axes.
            indent = "    "
            iter_local = dict(g_local)
            iter_global = dict(g_global)
            for k in group.k_outer_axes:
                if k in chunk_set:
                    klines.append(f"{indent}for local_{k} in range(count_{k}):")
                    indent += "    "
                    klines.append(f"{indent}global_{k} = off_{k} + local_{k}")
                    iter_local[k] = f"local_{k}"
                    iter_global[k] = f"global_{k}"
                else:
                    tcount = (sizes[k] + tiles[k] - 1) // tiles[k]
                    klines.append(f"{indent}for local_{k} in range({tcount}):")
                    indent += "    "
                    iter_local[k] = f"local_{k}"
                    iter_global[k] = f"local_{k}"

            guard2 = _tile_mask_guard(problem.map_fold, partition_by_axis, iter_global)
            if guard2 is not None:
                klines.append(f"{indent}if {guard2}:")
                indent += "    "
            if group.uses_domain_valid:
                klines.extend(
                    f"{indent}{line}"
                    for line in _physical_valid_lines(
                        outer_axes, partition_by_axis, iter_global
                    )
                )

            call_args: list[str] = []
            for fid in f_ids:
                fv = frontier_by_id[fid]
                fvar = f"ftile_{fid}"
                klines.append(
                    f"{indent}{fvar} = ct.load(frontier_{fid}, "
                    f"{_tuple(_tile_indices(fv.axes, iter_local, tiles))}, "
                    f"{_tuple(_shape(fv.axes, sizes, tiles))}, "
                    "padding_mode=ct.PaddingMode.ZERO)"
                )
                call_args.append(fvar)
            for aid in all_arg_ids:
                if aid in resident_args:
                    call_args.append(resident_args[aid])
                else:
                    anode = region.nodes[aid]
                    aname = _identifier(arg_name_by_id[aid])
                    tvar = f"ktile_{aname}"
                    klines.append(
                        f"{indent}{tvar} = ct.load({aname}, "
                        f"{_tuple(_tile_indices(anode.axes, iter_global, tiles))}, "
                        f"{_tuple(_shape(anode.axes, sizes, tiles))}, "
                        "padding_mode=ct.PaddingMode.ZERO)"
                    )
                    call_args.append(tvar)
            for inode in idx_nodes:
                ax = inode.attribute("axis")
                part = partition_by_axis.get(ax)
                if part is None:
                    call_args.append(
                        f"ct.arange({sizes[ax]}, dtype={_CT_DTYPE[inode.dtype]})"
                    )
                else:
                    coord = iter_global.get(ax, "0")
                    call_args.append(
                        f"({coord} * {part.tile} + ct.arange({part.tile}, dtype={_CT_DTYPE[inode.dtype]}))"
                    )
            if group.uses_domain_valid:
                call_args.append("physical_valid")
            for res_name, _ in group.results:
                if res_name in g_acc_params:
                    call_args.append(acc_vars[res_name])

            out_vars: list[str] = []
            for res_name, _ in group.results:
                if res_name in g_acc_params:
                    out_vars.append(acc_vars[res_name])
                else:
                    out_vars.append(f"p2part_{res_name.replace('.', '_')}")
            out_lhs = f"{out_vars[0]}," if len(out_vars) == 1 else ", ".join(out_vars)
            klines.append(f"{indent}{out_lhs} = {fn_name}({', '.join(call_args)})")
            for (res_name, _), ovar in zip(group.results, out_vars, strict=True):
                if res_name not in g_acc_params:
                    klines.append(f"{indent}{acc_vars[res_name]} = {acc_vars[res_name]} + {ovar}")

            # Epilogue store / chunk-level accumulate.
            for res_name, res_nid in group.results:
                dest = res_name.removeprefix("partial_grad_input.")
                res_node = region.nodes[res_nid]
                grad_buf = f"grad_{dest.replace('.', '_')}"
                g_indices = _tile_indices(res_node.axes, g_global, tiles)
                g_shape = _shape(res_node.axes, sizes, tiles)
                avar = acc_vars[res_name]
                if res_name in g_acc_perms:
                    avar = f"ct.permute({avar}, {_tuple(g_acc_perms[res_name])})"
                if mode == "direct":
                    val_expr = (
                        f"({avar}).astype({_CT_DTYPE[res_node.dtype]})"
                        if acc_dtypes[res_name] != res_node.dtype
                        else avar
                    )
                    klines.append(
                        f"    ct.store({grad_buf}, {_tuple(g_indices)}, {val_expr})"
                    )
                elif mode == "first":
                    klines.append(
                        f"    ct.store({grad_buf}, {_tuple(g_indices)}, {avar})"
                    )
                else:
                    pvar = f"prev_{dest.replace('.', '_')}"
                    klines.append(
                        f"    {pvar} = ct.load({grad_buf}, {_tuple(g_indices)}, "
                        f"{_tuple(g_shape)}, padding_mode=ct.PaddingMode.ZERO)"
                    )
                    klines.append(
                        f"    ct.store({grad_buf}, {_tuple(g_indices)}, {pvar} + {avar})"
                    )
            return "\n".join(klines)

        if not is_chunked_k:
            sections.append(_emit_s2_kernel(s2_stage.name, mode="direct"))
        else:
            sections.append(_emit_s2_kernel(f"{s2_stage.name}_first", mode="first"))
            sections.append(_emit_s2_kernel(f"{s2_stage.name}_accum", mode="accum"))

    return "\n\n".join(sections)
