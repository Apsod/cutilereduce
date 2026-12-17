"""CuTile GPU codegen for chunk-checkpointed associative scans (Milestone 2)."""

from __future__ import annotations

import math

from cutilereduce.compiler.scan import ScanProgram
from cutilereduce.ir.core import TensorRegion
from cutilereduce.ir.passes import realize_contraction_precision, specialize_full_domain
from cutilereduce.planning.scan import ScanCandidate

from ._codegen_common import _atomic_indices
from .regions import _CT_DTYPE, _emit_region, _shape, _tuple


def _specialize_scan_region(
    region: TensorRegion, *, full_domain: bool
) -> TensorRegion:
    region = realize_contraction_precision(region)
    if full_domain:
        region = specialize_full_domain(region)
    return region


def _emit_grid_unpack(
    axes: tuple[str, ...],
    sizes: dict[str, int],
    tiles: dict[str, int],
    *,
    chunk_count: int | None = None,
) -> tuple[list[str], dict[str, str]]:
    """Unpack 1D ``ct.bid(0)`` into batch tile coords and optional ``chunk_idx``."""
    lines: list[str] = []
    coords: dict[str, str] = {}
    active: list[tuple[str, str, int]] = []
    for ax in axes:
        grid_n = math.ceil(sizes[ax] / tiles[ax])
        if grid_n == 1:
            coords[ax] = "0"
        else:
            active.append((ax, f"program_{ax}", grid_n))
    if chunk_count is not None:
        if chunk_count == 1:
            coords["_chunk"] = "0"
        else:
            active.append(("_chunk", "chunk_idx", chunk_count))
    if not active:
        return lines, coords
    lines.append("    pid = ct.bid(0)")
    for idx, (ax, var, grid_n) in enumerate(active):
        if idx == len(active) - 1:
            lines.append(f"    {var} = pid")
        else:
            lines.append(f"    {var} = pid % {grid_n}")
            lines.append(f"    pid = pid // {grid_n}")
        coords[ax] = var
    return lines, coords


def _emit_valid_lines(
    axes: tuple[str, ...],
    sizes: dict[str, int],
    tiles: dict[str, int],
    coords: dict[str, str],
) -> list[str]:
    lines: list[str] = []
    terms: list[str] = []
    for dim, ax in enumerate(axes):
        t = tiles[ax]
        ext = sizes[ax]
        coord = coords[ax]
        shape = tuple(t if i == dim else 1 for i in range(len(axes)))
        vname = f"valid_{ax}"
        lines.append(
            f"    {vname} = ct.reshape(({coord} * {t} + "
            f"ct.arange({t}, dtype=ct.int32)) < {ext}, {_tuple(shape)})"
        )
        terms.append(vname)
    lines.append(f"    physical_valid = {' & '.join(terms)}")
    return lines


def _region_extra_call_args(
    region: TensorRegion,
    sizes: dict[str, int],
    tiles: dict[str, int],
    coords: dict[str, str],
) -> tuple[list[str], list[str]]:
    """Emit axis_index / domain_valid setup lines and return their call args."""
    setup: list[str] = []
    call_args: list[str] = []
    for node in region.nodes:
        if node.op == "axis_index":
            ax = node.attribute("axis")
            if ax in tiles:
                call_args.append(
                    f"({coords[ax]} * {tiles[ax]} + "
                    f"ct.arange({tiles[ax]}, dtype={_CT_DTYPE[node.dtype]}))"
                )
            else:
                call_args.append(f"ct.arange({sizes[ax]}, dtype={_CT_DTYPE[node.dtype]})")
    domain_nodes = [n for n in region.nodes if n.op == "domain_valid"]
    if domain_nodes:
        setup.extend(_emit_valid_lines(domain_nodes[0].axes, sizes, tiles, coords))
        call_args.append("physical_valid")
    return setup, call_args


def _emit_identity_broadcast_lines(
    id_fn_name: str,
    id_region: TensorRegion,
    template_region: TensorRegion,
    result_prefix: str,
    sizes: dict[str, int],
    tiles: dict[str, int],
    var_name: str,
) -> list[str]:
    """Emit ``var_name = id_fn()`` broadcast to batch tile shapes."""
    id_axes = {
        name: id_region.nodes[nid].axes for name, nid in id_region.results
    }
    tmpl_axes = {
        name: template_region.nodes[nid].axes
        for name, nid in template_region.results
        if name.startswith(f"{result_prefix}.")
    }
    lines = [f"    {var_name} = {id_fn_name}()"]
    parts = []
    for idx, (name, _) in enumerate(id_region.results):
        src_axes = id_axes[name]
        dst_axes = tmpl_axes[name]
        if src_axes == dst_axes:
            parts.append(f"{var_name}[{idx}]")
            continue
        dst_shape = _shape(dst_axes, sizes, tiles)
        src_shape = tuple(
            tiles.get(a, sizes[a]) if a in src_axes else 1 for a in dst_axes
        )
        parts.append(
            f"ct.broadcast_to(ct.reshape({var_name}[{idx}], {_tuple(src_shape)}), {_tuple(dst_shape)})"
        )
    lines.append(f"    {var_name} = {_tuple(tuple(parts))}")
    return lines


def _tile_coords_for_axes(axes: tuple[str, ...], coords: dict[str, str]) -> tuple[str, ...]:
    return tuple(coords.get(ax, "0") for ax in axes)


def _carrier_arg_name(prefix: str, leaf: str) -> str:
    return f"{prefix}_{leaf.replace('.', '_')}"


def emit_cutile_scan_forward_source(
    program: ScanProgram,
    sizes: dict[str, int],
    candidate: ScanCandidate,
) -> str:
    """Emit forward CuTile module for a ScanProgram (1 kernel if C=1, 3 if C>1)."""
    batch_axes = program.spec.batch_axes
    scan_axis = program.spec.scan_axis
    tiles = candidate.tile_map()
    chunk_count = math.ceil(sizes[scan_axis] / tiles[scan_axis])
    full_domain = all(sizes[a] % tiles[a] == 0 for a in (*batch_axes, scan_axis))
    batch_tiles = {a: tiles[a] for a in batch_axes}

    map_fold_reg = _specialize_scan_region(program.map_fold, full_domain=full_domain)
    scan_proj_reg = _specialize_scan_region(
        program.map_scan_project, full_domain=full_domain
    )
    exec_id_reg = realize_contraction_precision(program.execution_identity)
    exec_comb_reg = realize_contraction_precision(program.execution_combine)

    sections: list[str] = ["import cuda.tile as ct"]
    sections.append(_emit_region("execution_identity", exec_id_reg, sizes, {}))
    if chunk_count > 1:
        sections.append(
            _emit_region("execution_combine", exec_comb_reg, sizes, batch_tiles)
        )
        sections.append(_emit_region("map_fold_region", map_fold_reg, sizes, tiles))
    sections.append(
        _emit_region("map_scan_project_region", scan_proj_reg, sizes, tiles)
    )

    exec_leaves = tuple(
        name.removeprefix("execution.") for name, _ in map_fold_reg.results
    )
    exec_axes = {
        name.removeprefix("execution."): map_fold_reg.nodes[nid].axes
        for name, nid in map_fold_reg.results
    }
    in_names_fold = tuple(name for name, _ in map_fold_reg.arguments)
    in_names_proj = tuple(
        name for name, _ in scan_proj_reg.arguments if not name.startswith("prefix.")
    )
    out_items = tuple(scan_proj_reg.results)

    if chunk_count > 1:
        # Kernel 1: partial_map_fold
        k1_params = (
            *in_names_fold,
            *(_carrier_arg_name("partial_execution", lf) for lf in exec_leaves),
        )
        k1 = ["@ct.kernel", f"def partial_map_fold({', '.join(k1_params)}):"]
        unpack, coords = _emit_grid_unpack(
            batch_axes, sizes, tiles, chunk_count=chunk_count
        )
        coords[scan_axis] = coords["_chunk"]
        k1.extend(unpack)
        setup, extra_args = _region_extra_call_args(map_fold_reg, sizes, tiles, coords)
        k1.extend(setup)
        call_in = []
        for arg_name, nid in map_fold_reg.arguments:
            node = map_fold_reg.nodes[nid]
            shape = _shape(node.axes, sizes, tiles)
            idx = _tile_coords_for_axes(node.axes, coords)
            tvar = f"tile_{arg_name}"
            k1.append(
                f"    {tvar} = ct.load({arg_name}, {_tuple(idx)}, {_tuple(shape)}, padding_mode=ct.PaddingMode.ZERO)"
            )
            call_in.append(tvar)
        k1.append(f"    part = map_fold_region({', '.join((*call_in, *extra_args))})")
        for idx_l, lf in enumerate(exec_leaves):
            l_axes = exec_axes[lf]
            shape = _shape(l_axes, sizes, batch_tiles)
            st_idx = (coords["_chunk"], *_tile_coords_for_axes(l_axes, coords))
            k1.append(
                f"    ct.store({_carrier_arg_name('partial_execution', lf)}, {_tuple(st_idx)}, "
                f"ct.reshape(part[{idx_l}], {_tuple((1, *shape))}))"
            )
        sections.append("\n".join(k1))

        # Kernel 2: scan_partials (exclusive prefix scan over chunk_count in E)
        k2_params = (
            *(_carrier_arg_name("partial_execution", lf) for lf in exec_leaves),
            *(_carrier_arg_name("checkpoint_execution", lf) for lf in exec_leaves),
        )
        k2 = ["@ct.kernel", f"def scan_partials({', '.join(k2_params)}):"]
        unpack2, coords2 = _emit_grid_unpack(batch_axes, sizes, tiles)
        k2.extend(unpack2)
        k2.extend(
            _emit_identity_broadcast_lines(
                "execution_identity",
                exec_id_reg,
                map_fold_reg,
                "execution",
                sizes,
                batch_tiles,
                "state",
            )
        )
        leaf_pos = {lf: i for i, lf in enumerate(exec_leaves)}
        k2.append(f"    for part_idx in range({chunk_count}):")
        for idx_l, lf in enumerate(exec_leaves):
            l_axes = exec_axes[lf]
            shape = _shape(l_axes, sizes, batch_tiles)
            st_idx = ("part_idx", *_tile_coords_for_axes(l_axes, coords2))
            k2.append(
                f"        ct.store({_carrier_arg_name('checkpoint_execution', lf)}, {_tuple(st_idx)}, "
                f"ct.reshape(state[{idx_l}], {_tuple((1, *shape))}))"
            )
            k2.append(
                f"        part_{idx_l} = ct.reshape(ct.load({_carrier_arg_name('partial_execution', lf)}, "
                f"{_tuple(st_idx)}, {_tuple((1, *shape))}, padding_mode=ct.PaddingMode.ZERO), {_tuple(shape)})"
            )
        comb_args = []
        for arg_name, _ in exec_comb_reg.arguments:
            side, lf = arg_name.split(".", 1)
            i = leaf_pos[lf]
            comb_args.append(f"state[{i}]" if side == "left" else f"part_{i}")
        k2.append(f"        state = execution_combine({', '.join(comb_args)})")
        sections.append("\n".join(k2))

    # Kernel 3 (or only kernel when C == 1): scan_project
    out_params = tuple(f"out_{name.replace('.', '_')}" for name, _ in out_items)
    if chunk_count > 1:
        k3_params = (
            *in_names_proj,
            *(_carrier_arg_name("checkpoint_execution", lf) for lf in exec_leaves),
            *out_params,
        )
    else:
        k3_params = (*in_names_proj, *out_params)
    k3 = ["@ct.kernel", f"def scan_project({', '.join(k3_params)}):"]
    unpack3, coords3 = _emit_grid_unpack(
        batch_axes, sizes, tiles, chunk_count=chunk_count
    )
    coords3[scan_axis] = coords3["_chunk"]
    k3.extend(unpack3)
    if chunk_count == 1:
        k3.extend(
            _emit_identity_broadcast_lines(
                "execution_identity",
                exec_id_reg,
                map_fold_reg,
                "execution",
                sizes,
                batch_tiles,
                "init_e",
            )
        )
        prefix_vars = {lf: f"init_e[{i}]" for i, lf in enumerate(exec_leaves)}
    else:
        prefix_vars = {}
        for idx_l, lf in enumerate(exec_leaves):
            l_axes = exec_axes[lf]
            shape = _shape(l_axes, sizes, batch_tiles)
            ld_idx = (coords3["_chunk"], *_tile_coords_for_axes(l_axes, coords3))
            pvar = f"prefix_{idx_l}"
            k3.append(
                f"    {pvar} = ct.reshape(ct.load({_carrier_arg_name('checkpoint_execution', lf)}, "
                f"{_tuple(ld_idx)}, {_tuple((1, *shape))}, padding_mode=ct.PaddingMode.ZERO), {_tuple(shape)})"
            )
            prefix_vars[lf] = pvar
    setup3, extra3 = _region_extra_call_args(scan_proj_reg, sizes, tiles, coords3)
    k3.extend(setup3)
    proj_call: list[str] = []
    for arg_name, nid in scan_proj_reg.arguments:
        if arg_name.startswith("prefix."):
            proj_call.append(prefix_vars[arg_name.removeprefix("prefix.")])
        else:
            node = scan_proj_reg.nodes[nid]
            shape = _shape(node.axes, sizes, tiles)
            idx = _tile_coords_for_axes(node.axes, coords3)
            tvar = f"tile_{arg_name}"
            k3.append(
                f"    {tvar} = ct.load({arg_name}, {_tuple(idx)}, {_tuple(shape)}, padding_mode=ct.PaddingMode.ZERO)"
            )
            proj_call.append(tvar)
    k3.append(
        f"    outs = map_scan_project_region({', '.join((*proj_call, *extra3))})"
    )
    for idx_o, (name, nid) in enumerate(out_items):
        o_axes = scan_proj_reg.nodes[nid].axes
        st_idx = _tile_coords_for_axes(o_axes, coords3)
        k3.append(
            f"    ct.store(out_{name.replace('.', '_')}, {_tuple(st_idx)}, outs[{idx_o}])"
        )
    sections.append("\n".join(k3))
    return "\n\n".join(sections)


def emit_cutile_scan_backward_source(
    program: ScanProgram,
    sizes: dict[str, int],
    candidate: ScanCandidate,
) -> str:
    """Emit backward CuTile module for a ScanProgram (1 kernel if C=1, 3 if C>1)."""
    assert program.accumulator_identity is not None
    assert program.accumulator_combine is not None
    assert program.embed_scan_fold is not None
    assert program.finalize_scan_vjp is not None

    batch_axes = program.spec.batch_axes
    scan_axis = program.spec.scan_axis
    tiles = candidate.tile_map()
    chunk_count = math.ceil(sizes[scan_axis] / tiles[scan_axis])
    full_domain = all(sizes[a] % tiles[a] == 0 for a in (*batch_axes, scan_axis))
    batch_tiles = {a: tiles[a] for a in batch_axes}

    map_fold_reg = _specialize_scan_region(program.map_fold, full_domain=full_domain)
    exec_id_reg = realize_contraction_precision(program.execution_identity)
    acc_id_reg = realize_contraction_precision(program.accumulator_identity)
    acc_comb_reg = realize_contraction_precision(program.accumulator_combine)
    embed_fold_reg = _specialize_scan_region(
        program.embed_scan_fold, full_domain=full_domain
    )
    fin_reg = _specialize_scan_region(
        program.finalize_scan_vjp, full_domain=full_domain
    )

    sections: list[str] = ["import cuda.tile as ct"]
    if chunk_count == 1:
        sections.append(_emit_region("execution_identity", exec_id_reg, sizes, {}))
    sections.append(_emit_region("accumulator_identity", acc_id_reg, sizes, {}))
    if chunk_count > 1:
        sections.append(
            _emit_region("accumulator_combine", acc_comb_reg, sizes, batch_tiles)
        )
        sections.append(
            _emit_region("embed_scan_fold_region", embed_fold_reg, sizes, tiles)
        )
    sections.append(_emit_region("finalize_scan_vjp_region", fin_reg, sizes, tiles))

    exec_leaves = tuple(
        name.removeprefix("execution.") for name, _ in map_fold_reg.results
    )
    exec_axes = {
        name.removeprefix("execution."): map_fold_reg.nodes[nid].axes
        for name, nid in map_fold_reg.results
    }
    acc_leaves = tuple(
        name.removeprefix("accumulator.") for name, _ in embed_fold_reg.results
    )
    acc_axes = {
        name.removeprefix("accumulator."): embed_fold_reg.nodes[nid].axes
        for name, nid in embed_fold_reg.results
    }
    grad_out_names_embed = tuple(
        name for name, _ in embed_fold_reg.arguments if name.startswith("grad_output.")
    )
    grad_out_names_fin = tuple(
        name for name, _ in fin_reg.arguments if name.startswith("grad_output.")
    )
    in_names_embed = tuple(
        name
        for name, _ in embed_fold_reg.arguments
        if not name.startswith(("prefix.", "grad_output."))
    )
    in_names_fin = tuple(
        name
        for name, _ in fin_reg.arguments
        if not name.startswith(("prefix.", "suffix_acc.", "grad_output."))
    )
    grad_in_items = tuple(fin_reg.results)

    if chunk_count > 1:
        # Kernel B1: embed_suffix_partials
        b1_params = (
            *in_names_embed,
            *(_carrier_arg_name("checkpoint_execution", lf) for lf in exec_leaves),
            *(name.replace(".", "_") for name in grad_out_names_embed),
            *(_carrier_arg_name("partial_accumulator", lf) for lf in acc_leaves),
        )
        b1 = ["@ct.kernel", f"def embed_suffix_partials({', '.join(b1_params)}):"]
        unpack1, coords1 = _emit_grid_unpack(
            batch_axes, sizes, tiles, chunk_count=chunk_count
        )
        coords1[scan_axis] = coords1["_chunk"]
        b1.extend(unpack1)
        prefix_vars1: dict[str, str] = {}
        for idx_l, lf in enumerate(exec_leaves):
            l_axes = exec_axes[lf]
            shape = _shape(l_axes, sizes, batch_tiles)
            ld_idx = (coords1["_chunk"], *_tile_coords_for_axes(l_axes, coords1))
            pvar = f"prefix_{idx_l}"
            b1.append(
                f"    {pvar} = ct.reshape(ct.load({_carrier_arg_name('checkpoint_execution', lf)}, "
                f"{_tuple(ld_idx)}, {_tuple((1, *shape))}, padding_mode=ct.PaddingMode.ZERO), {_tuple(shape)})"
            )
            prefix_vars1[lf] = pvar
        setup1, extra1 = _region_extra_call_args(embed_fold_reg, sizes, tiles, coords1)
        b1.extend(setup1)
        call1: list[str] = []
        for arg_name, nid in embed_fold_reg.arguments:
            if arg_name.startswith("prefix."):
                call1.append(prefix_vars1[arg_name.removeprefix("prefix.")])
            else:
                node = embed_fold_reg.nodes[nid]
                shape = _shape(node.axes, sizes, tiles)
                idx = _tile_coords_for_axes(node.axes, coords1)
                param_var = arg_name.replace(".", "_")
                tvar = f"tile_{param_var}"
                b1.append(
                    f"    {tvar} = ct.load({param_var}, {_tuple(idx)}, {_tuple(shape)}, padding_mode=ct.PaddingMode.ZERO)"
                )
                call1.append(tvar)
        b1.append(
            f"    acc_part = embed_scan_fold_region({', '.join((*call1, *extra1))})"
        )
        for idx_a, lf in enumerate(acc_leaves):
            a_axes = acc_axes[lf]
            shape = _shape(a_axes, sizes, batch_tiles)
            st_idx = (coords1["_chunk"], *_tile_coords_for_axes(a_axes, coords1))
            b1.append(
                f"    ct.store({_carrier_arg_name('partial_accumulator', lf)}, {_tuple(st_idx)}, "
                f"ct.reshape(acc_part[{idx_a}], {_tuple((1, *shape))}))"
            )
        sections.append("\n".join(b1))

        # Kernel B2: suffix_scan_partials (reverse exclusive suffix scan in A)
        b2_params = (
            *(_carrier_arg_name("partial_accumulator", lf) for lf in acc_leaves),
            *(_carrier_arg_name("checkpoint_accumulator", lf) for lf in acc_leaves),
        )
        b2 = ["@ct.kernel", f"def suffix_scan_partials({', '.join(b2_params)}):"]
        unpack2, coords2 = _emit_grid_unpack(batch_axes, sizes, tiles)
        b2.extend(unpack2)
        b2.extend(
            _emit_identity_broadcast_lines(
                "accumulator_identity",
                acc_id_reg,
                embed_fold_reg,
                "accumulator",
                sizes,
                batch_tiles,
                "state",
            )
        )
        acc_pos = {lf: i for i, lf in enumerate(acc_leaves)}
        b2.append(f"    for rev_idx in range({chunk_count}):")
        b2.append(f"        part_idx = {chunk_count - 1} - rev_idx")
        for idx_a, lf in enumerate(acc_leaves):
            a_axes = acc_axes[lf]
            shape = _shape(a_axes, sizes, batch_tiles)
            st_idx = ("part_idx", *_tile_coords_for_axes(a_axes, coords2))
            b2.append(
                f"        ct.store({_carrier_arg_name('checkpoint_accumulator', lf)}, {_tuple(st_idx)}, "
                f"ct.reshape(state[{idx_a}], {_tuple((1, *shape))}))"
            )
            b2.append(
                f"        part_{idx_a} = ct.reshape(ct.load({_carrier_arg_name('partial_accumulator', lf)}, "
                f"{_tuple(st_idx)}, {_tuple((1, *shape))}, padding_mode=ct.PaddingMode.ZERO), {_tuple(shape)})"
            )
        comb_args = []
        for arg_name, _ in acc_comb_reg.arguments:
            side, lf = arg_name.split(".", 1)
            i = acc_pos[lf]
            # Right-to-left suffix combine: left=chunk_part, right=running_suffix
            comb_args.append(f"part_{i}" if side == "left" else f"state[{i}]")
        b2.append(f"        state = accumulator_combine({', '.join(comb_args)})")
        sections.append("\n".join(b2))

    # Kernel B3 (or only backward kernel when C == 1): finalize_scan_vjp
    grad_out_params = tuple(name.replace(".", "_") for name in grad_out_names_fin)
    grad_in_params = tuple(
        f"grad_{name.removeprefix('partial_grad_input.').replace('.', '_')}"
        for name, _ in grad_in_items
    )
    if chunk_count > 1:
        b3_params = (
            *in_names_fin,
            *(_carrier_arg_name("checkpoint_execution", lf) for lf in exec_leaves),
            *(_carrier_arg_name("checkpoint_accumulator", lf) for lf in acc_leaves),
            *grad_out_params,
            *grad_in_params,
        )
    else:
        b3_params = (*in_names_fin, *grad_out_params, *grad_in_params)
    b3 = ["@ct.kernel", f"def finalize_scan_vjp({', '.join(b3_params)}):"]
    unpack3, coords3 = _emit_grid_unpack(
        batch_axes, sizes, tiles, chunk_count=chunk_count
    )
    coords3[scan_axis] = coords3["_chunk"]
    b3.extend(unpack3)
    if chunk_count == 1:
        b3.extend(
            _emit_identity_broadcast_lines(
                "execution_identity",
                exec_id_reg,
                map_fold_reg,
                "execution",
                sizes,
                batch_tiles,
                "init_e",
            )
        )
        b3.extend(
            _emit_identity_broadcast_lines(
                "accumulator_identity",
                acc_id_reg,
                embed_fold_reg,
                "accumulator",
                sizes,
                batch_tiles,
                "init_a",
            )
        )
        prefix_vars3 = {lf: f"init_e[{i}]" for i, lf in enumerate(exec_leaves)}
        suffix_vars3 = {lf: f"init_a[{i}]" for i, lf in enumerate(acc_leaves)}
    else:
        prefix_vars3 = {}
        for idx_l, lf in enumerate(exec_leaves):
            l_axes = exec_axes[lf]
            shape = _shape(l_axes, sizes, batch_tiles)
            ld_idx = (coords3["_chunk"], *_tile_coords_for_axes(l_axes, coords3))
            pvar = f"prefix_{idx_l}"
            b3.append(
                f"    {pvar} = ct.reshape(ct.load({_carrier_arg_name('checkpoint_execution', lf)}, "
                f"{_tuple(ld_idx)}, {_tuple((1, *shape))}, padding_mode=ct.PaddingMode.ZERO), {_tuple(shape)})"
            )
            prefix_vars3[lf] = pvar
        suffix_vars3 = {}
        for idx_a, lf in enumerate(acc_leaves):
            a_axes = acc_axes[lf]
            shape = _shape(a_axes, sizes, batch_tiles)
            ld_idx = (coords3["_chunk"], *_tile_coords_for_axes(a_axes, coords3))
            svar = f"suffix_acc_{idx_a}"
            b3.append(
                f"    {svar} = ct.reshape(ct.load({_carrier_arg_name('checkpoint_accumulator', lf)}, "
                f"{_tuple(ld_idx)}, {_tuple((1, *shape))}, padding_mode=ct.PaddingMode.ZERO), {_tuple(shape)})"
            )
            suffix_vars3[lf] = svar

    setup3, extra3 = _region_extra_call_args(fin_reg, sizes, tiles, coords3)
    b3.extend(setup3)
    call3: list[str] = []
    for arg_name, nid in fin_reg.arguments:
        if arg_name.startswith("prefix."):
            call3.append(prefix_vars3[arg_name.removeprefix("prefix.")])
        elif arg_name.startswith("suffix_acc."):
            call3.append(suffix_vars3[arg_name.removeprefix("suffix_acc.")])
        else:
            node = fin_reg.nodes[nid]
            shape = _shape(node.axes, sizes, tiles)
            idx = _tile_coords_for_axes(node.axes, coords3)
            param_var = arg_name.replace(".", "_")
            tvar = f"tile_{param_var}"
            b3.append(
                f"    {tvar} = ct.load({param_var}, {_tuple(idx)}, {_tuple(shape)}, padding_mode=ct.PaddingMode.ZERO)"
            )
            call3.append(tvar)
    b3.append(
        f"    grads = finalize_scan_vjp_region({', '.join((*call3, *extra3))})"
    )
    for idx_g, (res_name, nid) in enumerate(grad_in_items):
        in_name = res_name.removeprefix("partial_grad_input.")
        g_param = f"grad_{in_name.replace('.', '_')}"
        g_node = fin_reg.nodes[nid]
        g_axes = g_node.axes
        if chunk_count == 1 or scan_axis in g_axes:
            st_idx = _tile_coords_for_axes(g_axes, coords3)
            b3.append(f"    ct.store({g_param}, {_tuple(st_idx)}, grads[{idx_g}])")
        else:
            val_expr = f"grads[{idx_g}]"
            if g_node.dtype in {"bfloat16", "float16"}:
                val_expr = f"({val_expr}).astype(ct.float32)"
            a_idx = _atomic_indices(g_axes, coords3, sizes, tiles)
            b3.append(
                f"    ct.atomic_add({g_param}, {_tuple(a_idx)}, {val_expr}, "
                "memory_order=ct.MemoryOrder.RELAXED)"
            )
    sections.append("\n".join(b3))
    return "\n\n".join(sections)


__all__ = [
    "emit_cutile_scan_backward_source",
    "emit_cutile_scan_forward_source",
]
