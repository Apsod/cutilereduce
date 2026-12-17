"""CuTile GPU codegen for fused Scan-Fold operators (Milestone 3)."""

from __future__ import annotations

import math

from cutilereduce.compiler.scan_fold import ScanFoldProgram
from cutilereduce.ir.core import TensorRegion
from cutilereduce.ir.passes import realize_contraction_precision
from cutilereduce.planning.scan_fold import ScanFoldCandidate

from ._codegen_common import _atomic_indices
from ._codegen_scan import (
    _carrier_arg_name,
    _emit_grid_unpack,
    _region_extra_call_args,
    _specialize_scan_region,
    _tile_coords_for_axes,
)
from .regions import _emit_region, _shape, _tuple


def _emit_broadcast_expr(
    var_expr: str,
    src_axes: tuple[str, ...],
    dst_axes: tuple[str, ...],
    sizes: dict[str, int],
    tiles: dict[str, int],
) -> str:
    if src_axes == dst_axes:
        return var_expr
    dst_shape = _shape(dst_axes, sizes, tiles)
    src_shape = tuple(
        tiles.get(a, sizes[a]) if a in src_axes else 1 for a in dst_axes
    )
    return f"ct.broadcast_to(ct.reshape({var_expr}, {_tuple(src_shape)}), {_tuple(dst_shape)})"


def _emit_identity_for_axes(
    id_fn_name: str,
    id_region: TensorRegion,
    dst_axes_by_leaf: dict[str, tuple[str, ...]],
    result_prefix: str,
    sizes: dict[str, int],
    tiles: dict[str, int],
    var_name: str,
) -> list[str]:
    lines = [f"    {var_name} = {id_fn_name}()"]
    parts = []
    for idx, (res_name, nid) in enumerate(id_region.results):
        leaf = res_name.removeprefix(f"{result_prefix}.")
        src_axes = id_region.nodes[nid].axes
        dst_axes = dst_axes_by_leaf[leaf]
        parts.append(
            _emit_broadcast_expr(
                f"{var_name}[{idx}]", src_axes, dst_axes, sizes, tiles
            )
        )
    lines.append(f"    {var_name} = {_tuple(tuple(parts))}")
    return lines


def _emit_grid_unpack_axes(
    grid_axes: tuple[str, ...],
    sizes: dict[str, int],
    tiles: dict[str, int],
) -> tuple[list[str], dict[str, str]]:
    """Unpack 1D ``ct.bid(0)`` across an ordered tuple of tiled grid axes."""
    lines, coords = _emit_grid_unpack(grid_axes, sizes, tiles)
    return lines, coords


def emit_cutile_scan_fold_forward_source(
    program: ScanFoldProgram,
    sizes: dict[str, int],
    candidate: ScanFoldCandidate,
) -> str:
    """Emit forward CuTile module for a fused ScanFoldProgram."""
    spec = program.spec
    batch_axes = spec.batch_axes
    fold_axis = spec.fold_axis
    scan_axis = spec.scan_axis
    tiles = candidate.tile_map()
    c_n = math.ceil(sizes[fold_axis] / tiles[fold_axis])
    c_r = math.ceil(sizes[scan_axis] / tiles[scan_axis])
    full_domain = all(
        sizes[a] % tiles[a] == 0 for a in (*batch_axes, fold_axis, scan_axis)
    )
    scan_batch_tiles = {a: tiles[a] for a in spec.scan_batch_axes}
    fold_batch_tiles = {a: tiles[a] for a in spec.fold_batch_axes}

    scan_id_reg = realize_contraction_precision(program.scan_execution_identity)
    scan_comb_reg = realize_contraction_precision(program.scan_execution_combine)
    fold_id_reg = realize_contraction_precision(program.fold_execution_identity)
    fold_comb_reg = realize_contraction_precision(program.fold_execution_combine)
    scan_mf_reg = _specialize_scan_region(program.scan_map_fold, full_domain=full_domain)
    inner_reg = _specialize_scan_region(
        program.scan_fold_inner_project if c_n == 1 else program.scan_fold_inner,
        full_domain=full_domain,
    )
    proj_reg = realize_contraction_precision(program.fold_project_output)

    sections: list[str] = ["import cuda.tile as ct"]
    sections.append(_emit_region("scan_execution_identity", scan_id_reg, sizes, {}))
    if c_r > 1:
        sections.append(
            _emit_region("scan_execution_combine", scan_comb_reg, sizes, scan_batch_tiles)
        )
        sections.append(
            _emit_region("scan_map_fold_region", scan_mf_reg, sizes, tiles)
        )
    sections.append(_emit_region("scan_fold_inner_region", inner_reg, sizes, tiles))
    if c_n > 1:
        sections.append(
            _emit_region("fold_execution_identity", fold_id_reg, sizes, {})
        )
        sections.append(
            _emit_region("fold_execution_combine", fold_comb_reg, sizes, fold_batch_tiles)
        )
        sections.append(
            _emit_region("fold_project_output_region", proj_reg, sizes, fold_batch_tiles)
        )

    scan_exec_leaves = tuple(
        name.removeprefix("scan_execution.") for name, _ in scan_comb_reg.results
    )
    scan_exec_axes = {
        name.removeprefix("scan_execution."): scan_comb_reg.nodes[nid].axes
        for name, nid in scan_comb_reg.results
    }
    fold_exec_leaves = tuple(
        name.removeprefix("fold_execution.") for name, _ in fold_comb_reg.results
    )
    fold_exec_axes = {
        name.removeprefix("fold_execution."): fold_comb_reg.nodes[nid].axes
        for name, nid in fold_comb_reg.results
    }
    out_items = tuple(proj_reg.results)

    if c_r > 1:
        # Stage F1: scan_partial_fold (grid = B_g * N_g * C_R)
        in_mf = tuple(name for name, _ in scan_mf_reg.arguments)
        k1_params = (
            *in_mf,
            *(_carrier_arg_name("partial_scan_execution", lf) for lf in scan_exec_leaves),
        )
        k1 = ["@ct.kernel", f"def scan_partial_fold({', '.join(k1_params)}):"]
        u1, coords1 = _emit_grid_unpack_axes(
            (*batch_axes, fold_axis, scan_axis), sizes, tiles
        )
        k1.extend(u1)
        setup1, extra1 = _region_extra_call_args(scan_mf_reg, sizes, tiles, coords1)
        k1.extend(setup1)
        call1: list[str] = []
        for arg_name, nid in scan_mf_reg.arguments:
            node = scan_mf_reg.nodes[nid]
            shape = _shape(node.axes, sizes, tiles)
            idx = _tile_coords_for_axes(node.axes, coords1)
            tvar = f"tile_{arg_name}"
            k1.append(
                f"    {tvar} = ct.load({arg_name}, {_tuple(idx)}, {_tuple(shape)}, padding_mode=ct.PaddingMode.ZERO)"
            )
            call1.append(tvar)
        k1.append(f"    part = scan_map_fold_region({', '.join((*call1, *extra1))})")
        mf_res_map = {
            name.removeprefix("execution."): (idx_r, scan_mf_reg.nodes[nid].axes)
            for idx_r, (name, nid) in enumerate(scan_mf_reg.results)
        }
        for lf in scan_exec_leaves:
            r_idx, src_ax = mf_res_map[lf]
            dst_ax = scan_exec_axes[lf]
            dst_shape = _shape(dst_ax, sizes, scan_batch_tiles)
            val_expr = _emit_broadcast_expr(
                f"part[{r_idx}]", src_ax, dst_ax, sizes, scan_batch_tiles
            )
            st_idx = (coords1[scan_axis], *_tile_coords_for_axes(dst_ax, coords1))
            k1.append(
                f"    ct.store({_carrier_arg_name('partial_scan_execution', lf)}, {_tuple(st_idx)}, "
                f"ct.reshape({val_expr}, {_tuple((1, *dst_shape))}))"
            )
        sections.append("\n".join(k1))

        # Stage F2: scan_partials (grid = B_g * N_g)
        k2_params = (
            *(_carrier_arg_name("partial_scan_execution", lf) for lf in scan_exec_leaves),
            *(_carrier_arg_name("checkpoint_scan_execution", lf) for lf in scan_exec_leaves),
        )
        k2 = ["@ct.kernel", f"def scan_partials({', '.join(k2_params)}):"]
        u2, coords2 = _emit_grid_unpack_axes(spec.scan_batch_axes, sizes, tiles)
        k2.extend(u2)
        k2.extend(
            _emit_identity_for_axes(
                "scan_execution_identity",
                scan_id_reg,
                scan_exec_axes,
                "scan_execution",
                sizes,
                scan_batch_tiles,
                "state",
            )
        )
        s_pos = {lf: i for i, lf in enumerate(scan_exec_leaves)}
        k2.append(f"    for part_idx in range({c_r}):")
        for idx_l, lf in enumerate(scan_exec_leaves):
            dst_ax = scan_exec_axes[lf]
            shape = _shape(dst_ax, sizes, scan_batch_tiles)
            st_idx = ("part_idx", *_tile_coords_for_axes(dst_ax, coords2))
            k2.append(
                f"        ct.store({_carrier_arg_name('checkpoint_scan_execution', lf)}, {_tuple(st_idx)}, "
                f"ct.reshape(state[{idx_l}], {_tuple((1, *shape))}))"
            )
            k2.append(
                f"        part_{idx_l} = ct.reshape(ct.load({_carrier_arg_name('partial_scan_execution', lf)}, "
                f"{_tuple(st_idx)}, {_tuple((1, *shape))}, padding_mode=ct.PaddingMode.ZERO), {_tuple(shape)})"
            )
        comb_args2 = []
        for arg_name, _ in scan_comb_reg.arguments:
            side, lf = arg_name.split(".", 1)
            i = s_pos[lf]
            comb_args2.append(f"state[{i}]" if side == "left" else f"part_{i}")
        k2.append(f"        state = scan_execution_combine({', '.join(comb_args2)})")
        sections.append("\n".join(k2))

    # Stage F3: scan_fold_inner (grid = B_g * N_g * C_R)
    in_inner = tuple(
        name for name, _ in inner_reg.arguments if not name.startswith("scan_prefix.")
    )
    k3_params_list: list[str] = list(in_inner)
    if c_r > 1:
        k3_params_list.extend(
            _carrier_arg_name("checkpoint_scan_execution", lf)
            for lf in scan_exec_leaves
        )
    if c_n == 1:
        k3_params_list.extend(f"out_{name.replace('.', '_')}" for name, _ in out_items)
        k3_params_list.extend(
            _carrier_arg_name("saved_fold_execution", lf) for lf in fold_exec_leaves
        )
    else:
        k3_params_list.extend(
            _carrier_arg_name("partial_fold_execution", lf) for lf in fold_exec_leaves
        )
    k3 = ["@ct.kernel", f"def scan_fold_inner({', '.join(k3_params_list)}):"]
    u3, coords3 = _emit_grid_unpack_axes(
        (*batch_axes, fold_axis, scan_axis), sizes, tiles
    )
    k3.extend(u3)
    if c_r == 1:
        k3.extend(
            _emit_identity_for_axes(
                "scan_execution_identity",
                scan_id_reg,
                scan_exec_axes,
                "scan_execution",
                sizes,
                scan_batch_tiles,
                "init_s",
            )
        )
        prefix_vars3 = {lf: f"init_s[{i}]" for i, lf in enumerate(scan_exec_leaves)}
    else:
        prefix_vars3 = {}
        for idx_l, lf in enumerate(scan_exec_leaves):
            l_ax = scan_exec_axes[lf]
            shape = _shape(l_ax, sizes, scan_batch_tiles)
            ld_idx = (coords3[scan_axis], *_tile_coords_for_axes(l_ax, coords3))
            pvar = f"scan_prefix_{idx_l}"
            k3.append(
                f"    {pvar} = ct.reshape(ct.load({_carrier_arg_name('checkpoint_scan_execution', lf)}, "
                f"{_tuple(ld_idx)}, {_tuple((1, *shape))}, padding_mode=ct.PaddingMode.ZERO), {_tuple(shape)})"
            )
            prefix_vars3[lf] = pvar
    setup3, extra3 = _region_extra_call_args(inner_reg, sizes, tiles, coords3)
    k3.extend(setup3)
    call3: list[str] = []
    for arg_name, nid in inner_reg.arguments:
        if arg_name.startswith("scan_prefix."):
            call3.append(prefix_vars3[arg_name.removeprefix("scan_prefix.")])
        else:
            node = inner_reg.nodes[nid]
            shape = _shape(node.axes, sizes, tiles)
            idx = _tile_coords_for_axes(node.axes, coords3)
            tvar = f"tile_{arg_name}"
            k3.append(
                f"    {tvar} = ct.load({arg_name}, {_tuple(idx)}, {_tuple(shape)}, padding_mode=ct.PaddingMode.ZERO)"
            )
            call3.append(tvar)
    k3.append(f"    res = scan_fold_inner_region({', '.join((*call3, *extra3))})")
    inner_res_pos = {name: i for i, (name, _) in enumerate(inner_reg.results)}
    inner_res_axes = {name: inner_reg.nodes[nid].axes for name, nid in inner_reg.results}
    if c_n == 1:
        for name, _ in out_items:
            i = inner_res_pos[name]
            o_ax = inner_res_axes[name]
            st_idx = _tile_coords_for_axes(o_ax, coords3)
            k3.append(
                f"    ct.store(out_{name.replace('.', '_')}, {_tuple(st_idx)}, res[{i}])"
            )
        for lf in fold_exec_leaves:
            key = f"fold_execution.{lf}"
            i = inner_res_pos[key]
            dst_ax = fold_exec_axes[lf]
            val_expr = _emit_broadcast_expr(
                f"res[{i}]", inner_res_axes[key], dst_ax, sizes, fold_batch_tiles
            )
            st_idx = _tile_coords_for_axes(dst_ax, coords3)
            k3.append(
                f"    ct.store({_carrier_arg_name('saved_fold_execution', lf)}, {_tuple(st_idx)}, {val_expr})"
            )
    else:
        for lf in fold_exec_leaves:
            key = f"fold_execution.{lf}"
            i = inner_res_pos[key]
            dst_ax = fold_exec_axes[lf]
            dst_shape = _shape(dst_ax, sizes, fold_batch_tiles)
            val_expr = _emit_broadcast_expr(
                f"res[{i}]", inner_res_axes[key], dst_ax, sizes, fold_batch_tiles
            )
            st_idx = (coords3[fold_axis], *_tile_coords_for_axes(dst_ax, coords3))
            k3.append(
                f"    ct.store({_carrier_arg_name('partial_fold_execution', lf)}, {_tuple(st_idx)}, "
                f"ct.reshape({val_expr}, {_tuple((1, *dst_shape))}))"
            )
    sections.append("\n".join(k3))

    if c_n > 1:
        # Stage F4: fold_partials_project (grid = B_g * C_R)
        k4_params = (
            *(_carrier_arg_name("partial_fold_execution", lf) for lf in fold_exec_leaves),
            *(f"out_{name.replace('.', '_')}" for name, _ in out_items),
            *(_carrier_arg_name("saved_fold_execution", lf) for lf in fold_exec_leaves),
        )
        k4 = ["@ct.kernel", f"def fold_partials_project({', '.join(k4_params)}):"]
        u4, coords4 = _emit_grid_unpack_axes(spec.fold_batch_axes, sizes, tiles)
        k4.extend(u4)
        k4.extend(
            _emit_identity_for_axes(
                "fold_execution_identity",
                fold_id_reg,
                fold_exec_axes,
                "fold_execution",
                sizes,
                fold_batch_tiles,
                "state_f",
            )
        )
        f_pos = {lf: i for i, lf in enumerate(fold_exec_leaves)}
        k4.append(f"    for part_n in range({c_n}):")
        for idx_f, lf in enumerate(fold_exec_leaves):
            f_ax = fold_exec_axes[lf]
            shape = _shape(f_ax, sizes, fold_batch_tiles)
            ld_idx = ("part_n", *_tile_coords_for_axes(f_ax, coords4))
            k4.append(
                f"        part_{idx_f} = ct.reshape(ct.load({_carrier_arg_name('partial_fold_execution', lf)}, "
                f"{_tuple(ld_idx)}, {_tuple((1, *shape))}, padding_mode=ct.PaddingMode.ZERO), {_tuple(shape)})"
            )
        comb_args4 = []
        for arg_name, _ in fold_comb_reg.arguments:
            side, lf = arg_name.split(".", 1)
            i = f_pos[lf]
            comb_args4.append(f"state_f[{i}]" if side == "left" else f"part_{i}")
        k4.append(f"        state_f = fold_execution_combine({', '.join(comb_args4)})")
        proj_call = [
            f"state_f[{f_pos[arg_name.removeprefix('fold_execution.')]}]"
            for arg_name, _ in proj_reg.arguments
        ]
        k4.append(f"    outs = fold_project_output_region({', '.join(proj_call)})")
        for idx_o, (name, nid) in enumerate(out_items):
            o_ax = proj_reg.nodes[nid].axes
            st_idx = _tile_coords_for_axes(o_ax, coords4)
            k4.append(
                f"    ct.store(out_{name.replace('.', '_')}, {_tuple(st_idx)}, outs[{idx_o}])"
            )
        for idx_f, lf in enumerate(fold_exec_leaves):
            f_ax = fold_exec_axes[lf]
            st_idx = _tile_coords_for_axes(f_ax, coords4)
            k4.append(
                f"    ct.store({_carrier_arg_name('saved_fold_execution', lf)}, {_tuple(st_idx)}, state_f[{idx_f}])"
            )
        sections.append("\n".join(k4))

    return "\n\n".join(sections)


def emit_cutile_scan_fold_backward_source(
    program: ScanFoldProgram,
    sizes: dict[str, int],
    candidate: ScanFoldCandidate,
) -> str:
    """Emit dual-LGP backward CuTile module for a fused ScanFoldProgram."""
    assert program.scan_accumulator_identity is not None
    assert program.scan_accumulator_combine is not None
    assert program.embed_fold_vjp is not None
    assert program.embed_scan_fold_partials is not None
    assert program.finalize_scan_fold_vjp is not None

    spec = program.spec
    batch_axes = spec.batch_axes
    fold_axis = spec.fold_axis
    scan_axis = spec.scan_axis
    tiles = candidate.tile_map()
    c_n = math.ceil(sizes[fold_axis] / tiles[fold_axis])
    c_r = math.ceil(sizes[scan_axis] / tiles[scan_axis])
    full_domain = all(
        sizes[a] % tiles[a] == 0 for a in (*batch_axes, fold_axis, scan_axis)
    )
    scan_batch_tiles = {a: tiles[a] for a in spec.scan_batch_axes}
    fold_batch_tiles = {a: tiles[a] for a in spec.fold_batch_axes}

    scan_id_reg = realize_contraction_precision(program.scan_execution_identity)
    scan_comb_reg = realize_contraction_precision(program.scan_execution_combine)
    acc_s_id_reg = realize_contraction_precision(program.scan_accumulator_identity)
    acc_s_comb_reg = realize_contraction_precision(program.scan_accumulator_combine)
    embed_f_reg = realize_contraction_precision(program.embed_fold_vjp)
    embed_s_reg = _specialize_scan_region(
        program.embed_scan_fold_partials, full_domain=full_domain
    )
    fin_reg = _specialize_scan_region(
        program.finalize_scan_fold_vjp, full_domain=full_domain
    )

    sections: list[str] = ["import cuda.tile as ct"]
    if c_r == 1:
        sections.append(_emit_region("scan_execution_identity", scan_id_reg, sizes, {}))
    sections.append(_emit_region("scan_accumulator_identity", acc_s_id_reg, sizes, {}))
    sections.append(
        _emit_region("embed_fold_vjp_region", embed_f_reg, sizes, fold_batch_tiles)
    )
    if c_r > 1:
        sections.append(
            _emit_region(
                "scan_accumulator_combine", acc_s_comb_reg, sizes, scan_batch_tiles
            )
        )
        sections.append(
            _emit_region("embed_scan_fold_partials_region", embed_s_reg, sizes, tiles)
        )
    sections.append(_emit_region("finalize_scan_fold_vjp_region", fin_reg, sizes, tiles))

    scan_exec_leaves = tuple(
        name.removeprefix("scan_execution.") for name, _ in scan_comb_reg.results
    )
    scan_exec_axes = {
        name.removeprefix("scan_execution."): scan_comb_reg.nodes[nid].axes
        for name, nid in scan_comb_reg.results
    }
    scan_acc_leaves = tuple(
        name.removeprefix("scan_accumulator.") for name, _ in acc_s_comb_reg.results
    )
    scan_acc_axes = {
        name.removeprefix("scan_accumulator."): acc_s_comb_reg.nodes[nid].axes
        for name, nid in acc_s_comb_reg.results
    }
    fold_acc_leaves = tuple(
        name.removeprefix("fold_accumulator.") for name, _ in embed_f_reg.results
    )
    fold_acc_axes = {
        name.removeprefix("fold_accumulator."): embed_f_reg.nodes[nid].axes
        for name, nid in embed_f_reg.results
    }

    # Stage B0: embed_fold_vjp (grid = B_g * C_R)
    b0_in_params = tuple(name.replace(".", "_") for name, _ in embed_f_reg.arguments)
    b0_out_params = tuple(
        _carrier_arg_name("fold_accumulator", lf) for lf in fold_acc_leaves
    )
    b0 = ["@ct.kernel", f"def embed_fold_vjp({', '.join((*b0_in_params, *b0_out_params))}):"]
    u0, coords0 = _emit_grid_unpack_axes(spec.fold_batch_axes, sizes, tiles)
    b0.extend(u0)
    call0: list[str] = []
    for arg_name, nid in embed_f_reg.arguments:
        node = embed_f_reg.nodes[nid]
        shape = _shape(node.axes, sizes, fold_batch_tiles)
        idx = _tile_coords_for_axes(node.axes, coords0)
        pvar = arg_name.replace(".", "_")
        tvar = f"tile_{pvar}"
        b0.append(
            f"    {tvar} = ct.load({pvar}, {_tuple(idx)}, {_tuple(shape)}, padding_mode=ct.PaddingMode.ZERO)"
        )
        call0.append(tvar)
    b0.append(f"    acc_f = embed_fold_vjp_region({', '.join(call0)})")
    for idx_f, lf in enumerate(fold_acc_leaves):
        f_ax = fold_acc_axes[lf]
        st_idx = _tile_coords_for_axes(f_ax, coords0)
        b0.append(
            f"    ct.store({_carrier_arg_name('fold_accumulator', lf)}, {_tuple(st_idx)}, acc_f[{idx_f}])"
        )
    sections.append("\n".join(b0))

    if c_r > 1:
        # Stage B1: embed_scan_fold_partials (grid = B_g * N_g * C_R)
        in_b1 = tuple(
            name
            for name, _ in embed_s_reg.arguments
            if not name.startswith(("scan_prefix.", "fold_accumulator."))
        )
        fold_acc_b1 = tuple(
            name.removeprefix("fold_accumulator.")
            for name, _ in embed_s_reg.arguments
            if name.startswith("fold_accumulator.")
        )
        b1_params = (
            *in_b1,
            *(_carrier_arg_name("checkpoint_scan_execution", lf) for lf in scan_exec_leaves),
            *(_carrier_arg_name("fold_accumulator", lf) for lf in fold_acc_b1),
            *(_carrier_arg_name("partial_scan_accumulator", lf) for lf in scan_acc_leaves),
        )
        b1 = ["@ct.kernel", f"def embed_scan_fold_partials({', '.join(b1_params)}):"]
        u1, coords1 = _emit_grid_unpack_axes(
            (*batch_axes, fold_axis, scan_axis), sizes, tiles
        )
        b1.extend(u1)
        prefix_vars1: dict[str, str] = {}
        for idx_l, lf in enumerate(scan_exec_leaves):
            l_ax = scan_exec_axes[lf]
            shape = _shape(l_ax, sizes, scan_batch_tiles)
            ld_idx = (coords1[scan_axis], *_tile_coords_for_axes(l_ax, coords1))
            pvar = f"scan_prefix_{idx_l}"
            b1.append(
                f"    {pvar} = ct.reshape(ct.load({_carrier_arg_name('checkpoint_scan_execution', lf)}, "
                f"{_tuple(ld_idx)}, {_tuple((1, *shape))}, padding_mode=ct.PaddingMode.ZERO), {_tuple(shape)})"
            )
            prefix_vars1[lf] = pvar
        setup1, extra1 = _region_extra_call_args(embed_s_reg, sizes, tiles, coords1)
        b1.extend(setup1)
        call1: list[str] = []
        for arg_name, nid in embed_s_reg.arguments:
            if arg_name.startswith("scan_prefix."):
                call1.append(prefix_vars1[arg_name.removeprefix("scan_prefix.")])
            else:
                node = embed_s_reg.nodes[nid]
                shape = _shape(node.axes, sizes, tiles)
                idx = _tile_coords_for_axes(node.axes, coords1)
                pvar = arg_name.replace(".", "_")
                tvar = f"tile_{pvar}"
                b1.append(
                    f"    {tvar} = ct.load({pvar}, {_tuple(idx)}, {_tuple(shape)}, padding_mode=ct.PaddingMode.ZERO)"
                )
                call1.append(tvar)
        b1.append(
            f"    acc_part = embed_scan_fold_partials_region({', '.join((*call1, *extra1))})"
        )
        b1_res_map = {
            name.removeprefix("scan_accumulator."): (idx_r, embed_s_reg.nodes[nid].axes)
            for idx_r, (name, nid) in enumerate(embed_s_reg.results)
        }
        for lf in scan_acc_leaves:
            r_idx, src_ax = b1_res_map[lf]
            dst_ax = scan_acc_axes[lf]
            dst_shape = _shape(dst_ax, sizes, scan_batch_tiles)
            val_expr = _emit_broadcast_expr(
                f"acc_part[{r_idx}]", src_ax, dst_ax, sizes, scan_batch_tiles
            )
            st_idx = (coords1[scan_axis], *_tile_coords_for_axes(dst_ax, coords1))
            b1.append(
                f"    ct.store({_carrier_arg_name('partial_scan_accumulator', lf)}, {_tuple(st_idx)}, "
                f"ct.reshape({val_expr}, {_tuple((1, *dst_shape))}))"
            )
        sections.append("\n".join(b1))

        # Stage B2: suffix_scan_partials (grid = B_g * N_g, reverse in A_S)
        b2_params = (
            *(_carrier_arg_name("partial_scan_accumulator", lf) for lf in scan_acc_leaves),
            *(_carrier_arg_name("checkpoint_scan_accumulator", lf) for lf in scan_acc_leaves),
        )
        b2 = ["@ct.kernel", f"def suffix_scan_partials({', '.join(b2_params)}):"]
        u2, coords2 = _emit_grid_unpack_axes(spec.scan_batch_axes, sizes, tiles)
        b2.extend(u2)
        b2.extend(
            _emit_identity_for_axes(
                "scan_accumulator_identity",
                acc_s_id_reg,
                scan_acc_axes,
                "scan_accumulator",
                sizes,
                scan_batch_tiles,
                "state_a",
            )
        )
        a_pos = {lf: i for i, lf in enumerate(scan_acc_leaves)}
        b2.append(f"    for rev_idx in range({c_r}):")
        b2.append(f"        part_idx = {c_r - 1} - rev_idx")
        for idx_a, lf in enumerate(scan_acc_leaves):
            a_ax = scan_acc_axes[lf]
            shape = _shape(a_ax, sizes, scan_batch_tiles)
            st_idx = ("part_idx", *_tile_coords_for_axes(a_ax, coords2))
            b2.append(
                f"        ct.store({_carrier_arg_name('checkpoint_scan_accumulator', lf)}, {_tuple(st_idx)}, "
                f"ct.reshape(state_a[{idx_a}], {_tuple((1, *shape))}))"
            )
            b2.append(
                f"        part_{idx_a} = ct.reshape(ct.load({_carrier_arg_name('partial_scan_accumulator', lf)}, "
                f"{_tuple(st_idx)}, {_tuple((1, *shape))}, padding_mode=ct.PaddingMode.ZERO), {_tuple(shape)})"
            )
        comb_args_a = []
        for arg_name, _ in acc_s_comb_reg.arguments:
            side, lf = arg_name.split(".", 1)
            i = a_pos[lf]
            comb_args_a.append(f"part_{i}" if side == "left" else f"state_a[{i}]")
        b2.append(
            f"        state_a = scan_accumulator_combine({', '.join(comb_args_a)})"
        )
        sections.append("\n".join(b2))

    # Stage B3: finalize_scan_fold_vjp (grid = B_g * N_g * C_R)
    in_b3 = tuple(
        name
        for name, _ in fin_reg.arguments
        if not name.startswith(("scan_prefix.", "scan_suffix_acc.", "fold_accumulator."))
    )
    fold_acc_b3 = tuple(
        name.removeprefix("fold_accumulator.")
        for name, _ in fin_reg.arguments
        if name.startswith("fold_accumulator.")
    )
    grad_in_items = tuple(fin_reg.results)
    grad_in_params = tuple(
        f"grad_{name.removeprefix('partial_grad_input.').replace('.', '_')}"
        for name, _ in grad_in_items
    )
    b3_params_list: list[str] = list(in_b3)
    if c_r > 1:
        b3_params_list.extend(
            _carrier_arg_name("checkpoint_scan_execution", lf)
            for lf in scan_exec_leaves
        )
        b3_params_list.extend(
            _carrier_arg_name("checkpoint_scan_accumulator", lf)
            for lf in scan_acc_leaves
        )
    b3_params_list.extend(
        _carrier_arg_name("fold_accumulator", lf) for lf in fold_acc_b3
    )
    b3_params_list.extend(grad_in_params)

    b3 = ["@ct.kernel", f"def finalize_scan_fold_vjp({', '.join(b3_params_list)}):"]
    u3, coords3 = _emit_grid_unpack_axes(
        (*batch_axes, fold_axis, scan_axis), sizes, tiles
    )
    b3.extend(u3)
    if c_r == 1:
        b3.extend(
            _emit_identity_for_axes(
                "scan_execution_identity",
                scan_id_reg,
                scan_exec_axes,
                "scan_execution",
                sizes,
                scan_batch_tiles,
                "init_s",
            )
        )
        b3.extend(
            _emit_identity_for_axes(
                "scan_accumulator_identity",
                acc_s_id_reg,
                scan_acc_axes,
                "scan_accumulator",
                sizes,
                scan_batch_tiles,
                "init_a",
            )
        )
        prefix_vars3 = {lf: f"init_s[{i}]" for i, lf in enumerate(scan_exec_leaves)}
        suffix_vars3 = {lf: f"init_a[{i}]" for i, lf in enumerate(scan_acc_leaves)}
    else:
        prefix_vars3 = {}
        for idx_l, lf in enumerate(scan_exec_leaves):
            l_ax = scan_exec_axes[lf]
            shape = _shape(l_ax, sizes, scan_batch_tiles)
            ld_idx = (coords3[scan_axis], *_tile_coords_for_axes(l_ax, coords3))
            pvar = f"scan_prefix_{idx_l}"
            b3.append(
                f"    {pvar} = ct.reshape(ct.load({_carrier_arg_name('checkpoint_scan_execution', lf)}, "
                f"{_tuple(ld_idx)}, {_tuple((1, *shape))}, padding_mode=ct.PaddingMode.ZERO), {_tuple(shape)})"
            )
            prefix_vars3[lf] = pvar
        suffix_vars3 = {}
        for idx_a, lf in enumerate(scan_acc_leaves):
            a_ax = scan_acc_axes[lf]
            shape = _shape(a_ax, sizes, scan_batch_tiles)
            ld_idx = (coords3[scan_axis], *_tile_coords_for_axes(a_ax, coords3))
            svar = f"scan_suffix_acc_{idx_a}"
            b3.append(
                f"    {svar} = ct.reshape(ct.load({_carrier_arg_name('checkpoint_scan_accumulator', lf)}, "
                f"{_tuple(ld_idx)}, {_tuple((1, *shape))}, padding_mode=ct.PaddingMode.ZERO), {_tuple(shape)})"
            )
            suffix_vars3[lf] = svar
    setup3, extra3 = _region_extra_call_args(fin_reg, sizes, tiles, coords3)
    b3.extend(setup3)
    call3: list[str] = []
    for arg_name, nid in fin_reg.arguments:
        if arg_name.startswith("scan_prefix."):
            call3.append(prefix_vars3[arg_name.removeprefix("scan_prefix.")])
        elif arg_name.startswith("scan_suffix_acc."):
            call3.append(suffix_vars3[arg_name.removeprefix("scan_suffix_acc.")])
        else:
            node = fin_reg.nodes[nid]
            shape = _shape(node.axes, sizes, tiles)
            idx = _tile_coords_for_axes(node.axes, coords3)
            pvar = arg_name.replace(".", "_")
            tvar = f"tile_{pvar}"
            b3.append(
                f"    {tvar} = ct.load({pvar}, {_tuple(idx)}, {_tuple(shape)}, padding_mode=ct.PaddingMode.ZERO)"
            )
            call3.append(tvar)
    b3.append(
        f"    grads = finalize_scan_fold_vjp_region({', '.join((*call3, *extra3))})"
    )
    for idx_g, (res_name, nid) in enumerate(grad_in_items):
        in_name = res_name.removeprefix("partial_grad_input.")
        g_param = f"grad_{in_name.replace('.', '_')}"
        g_node = fin_reg.nodes[nid]
        g_axes = g_node.axes
        needs_atomic = (c_n > 1 and fold_axis not in g_axes) or (
            c_r > 1 and scan_axis not in g_axes
        )
        if not needs_atomic:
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
    "emit_cutile_scan_fold_backward_source",
    "emit_cutile_scan_fold_forward_source",
]
