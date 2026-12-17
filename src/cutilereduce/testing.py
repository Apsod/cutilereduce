"""Algebraic law and VJP verification harness for FoldAlgebra implementations."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, cast

from .algebra import (
    AlgebraStructure,
    AlgebraValue,
    CompositeStructure,
    FinalizeContext,
    FoldAlgebra,
    Monoid,
    PartialSemigroup,
    TensorField,
    TensorStructure,
    value_leaves,
)
from .algebra.lowering import (
    lower_fold,
    lower_fold_accumulate,
    lower_inclusive_scan,
    lower_scan,
)
from .backends.reference import _execute_region
from .compiler.fold import FoldSpec, TensorSpec
from .compiler.operator import FoldMaps, FoldOperator
from .ir import TensorRegionBuilder, TensorSignature, trace_scope


def _structure_fields(
    structure: AlgebraStructure, prefix: tuple[str, ...] = ()
) -> list[tuple[tuple[str, ...], TensorField]]:
    if isinstance(structure, TensorStructure):
        return [((*prefix, name), field) for name, field in structure.fields.items()]
    if isinstance(structure, CompositeStructure):
        items: list[tuple[tuple[str, ...], TensorField]] = []
        for name, sub in structure.components.items():
            items.extend(_structure_fields(sub, (*prefix, name)))
        return items
    raise TypeError(f"unknown structure: {type(structure)!r}")


def _expect_from_structure(
    ctx: TensorRegionBuilder,
    structure: AlgebraStructure,
    outer_axes: tuple[str, ...],
    prefix: str,
) -> AlgebraValue:
    if isinstance(structure, TensorStructure):
        return structure.construct(
            {
                name: ctx.expect(
                    f"{prefix}.{name}",
                    TensorSignature((*outer_axes, *field.inner_axes), field.dtype),
                )
                for name, field in structure.fields.items()
            }
        )
    if isinstance(structure, CompositeStructure):
        return structure.construct(
            {
                name: _expect_from_structure(
                    ctx, sub, outer_axes, f"{prefix}.{name}"
                )
                for name, sub in structure.components.items()
            }
        )
    raise TypeError(f"unknown structure: {type(structure)!r}")


def _yield_algebra_value(
    ctx: TensorRegionBuilder, value: AlgebraValue, prefix: str
) -> None:
    for path, leaf in value_leaves(value):
        ctx.yield_value(f"{prefix}.{'.'.join(path)}", leaf)


def _sample_structure(
    generator: Any,
    structure: AlgebraStructure,
    outer_axes: tuple[str, ...],
    sizes: Mapping[str, int],
    prefix: str,
    *,
    positive_fields: set[str] | None = None,
) -> dict[str, Any]:
    import torch

    dtypes = {
        "float32": torch.float32,
        "float64": torch.float64,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "int32": torch.int32,
        "int64": torch.int64,
        "uint32": torch.uint32,
    }
    positive_fields = positive_fields or set()
    tensors: dict[str, Any] = {}
    for path, field in _structure_fields(structure):
        leaf_name = ".".join(path)
        arg_name = f"{prefix}.{leaf_name}"
        shape = tuple(sizes[a] for a in (*outer_axes, *field.inner_axes))
        if field.dtype == "uint32":
            t = torch.randint(
                0, 1 << 32, shape, generator=generator, dtype=torch.int64
            ).to(torch.uint32)
        elif field.dtype in {"int32", "int64"}:
            t = torch.randint(
                -100, 100, shape, generator=generator, dtype=dtypes[field.dtype]
            )
        else:
            t = torch.randn(
                shape, generator=generator, dtype=dtypes[field.dtype]
            ) * 0.5
            if path[-1] in positive_fields:
                t = t.exp() + 0.1
        tensors[arg_name] = t
    return tensors


def _check_semigroup_laws(
    semigroup: PartialSemigroup[Any],
    sizes: Mapping[str, int],
    generator: Any,
    *,
    positive_fields: set[str],
    rtol: float,
    atol: float,
) -> None:
    import torch

    all_axes = tuple(sizes.keys())
    outer = ("b",)
    ctx = TensorRegionBuilder(all_axes)
    with trace_scope(ctx):
        a = _expect_from_structure(ctx, semigroup.structure, outer, "a")
        b = _expect_from_structure(ctx, semigroup.structure, outer, "b")
        c = _expect_from_structure(ctx, semigroup.structure, outer, "c")
        lhs = semigroup.combine(semigroup.combine(a, b), c)
        rhs = semigroup.combine(a, semigroup.combine(b, c))
        _yield_algebra_value(ctx, lhs, "lhs")
        _yield_algebra_value(ctx, rhs, "rhs")
        if semigroup.commutative:
            ab = semigroup.combine(a, b)
            ba = semigroup.combine(b, a)
            _yield_algebra_value(ctx, ab, "ab")
            _yield_algebra_value(ctx, ba, "ba")
    region = ctx.finish_region()
    args = {
        **_sample_structure(
            generator, semigroup.structure, outer, sizes, "a", positive_fields=positive_fields
        ),
        **_sample_structure(
            generator, semigroup.structure, outer, sizes, "b", positive_fields=positive_fields
        ),
        **_sample_structure(
            generator, semigroup.structure, outer, sizes, "c", positive_fields=positive_fields
        ),
    }
    out = _execute_region(region, args, axis_sizes=dict(sizes))
    for path, _ in _structure_fields(semigroup.structure):
        leaf = ".".join(path)
        torch.testing.assert_close(
            out[f"lhs.{leaf}"], out[f"rhs.{leaf}"], rtol=rtol, atol=atol
        )
        if semigroup.commutative:
            torch.testing.assert_close(
                out[f"ab.{leaf}"], out[f"ba.{leaf}"], rtol=rtol, atol=atol
            )


def _check_monoid_laws(
    monoid: Monoid[Any],
    sizes: Mapping[str, int],
    generator: Any,
    *,
    positive_fields: set[str],
    rtol: float,
    atol: float,
) -> None:
    import torch

    _check_semigroup_laws(
        monoid, sizes, generator, positive_fields=positive_fields, rtol=rtol, atol=atol
    )
    all_axes = tuple(sizes.keys())
    ctx = TensorRegionBuilder(all_axes)
    with trace_scope(ctx):
        x = _expect_from_structure(ctx, monoid.structure, ("b",), "x")
        ident = monoid.identity()
        left_id = monoid.combine(ident, x)
        right_id = monoid.combine(x, ident)
        _yield_algebra_value(ctx, left_id, "left_id")
        _yield_algebra_value(ctx, right_id, "right_id")
    region = ctx.finish_region()
    args = _sample_structure(
        generator, monoid.structure, ("b",), sizes, "x", positive_fields=positive_fields
    )
    out = _execute_region(region, args, axis_sizes=dict(sizes))
    for path, _ in _structure_fields(monoid.structure):
        leaf = ".".join(path)
        torch.testing.assert_close(
            out[f"left_id.{leaf}"], args[f"x.{leaf}"], rtol=rtol, atol=atol
        )
        torch.testing.assert_close(
            out[f"right_id.{leaf}"], args[f"x.{leaf}"], rtol=rtol, atol=atol
        )

    # Verify lower_fold and lower_fold_accumulate (unmasked, ragged, and all-masked row).
    fold_ctx = TensorRegionBuilder(all_axes)
    with trace_scope(fold_ctx):
        tile = _expect_from_structure(
            fold_ctx, monoid.structure, ("b", "r"), "tile"
        )
        init = _expect_from_structure(
            fold_ctx, monoid.structure, ("b",), "init"
        )
        valid = fold_ctx.domain_valid(("b", "r"))
        folded_unmasked = lower_fold(fold_ctx, monoid, tile, fold_axes=("r",))
        folded_masked = lower_fold(
            fold_ctx, monoid, tile, fold_axes=("r",), domain_valid=valid
        )
        accum_masked = lower_fold_accumulate(
            fold_ctx, monoid, init, tile, fold_axes=("r",), domain_valid=valid
        )
        scan_fwd = lower_scan(
            fold_ctx, monoid, tile, scan_axis="r", initial=init, reverse=False
        )
        scan_rev = lower_scan(
            fold_ctx, monoid, tile, scan_axis="r", initial=init, reverse=True
        )
        scan_fwd_masked = lower_scan(
            fold_ctx,
            monoid,
            tile,
            scan_axis="r",
            initial=init,
            reverse=False,
            domain_valid=valid,
        )
        scan_rev_masked = lower_scan(
            fold_ctx,
            monoid,
            tile,
            scan_axis="r",
            initial=init,
            reverse=True,
            domain_valid=valid,
        )
        _yield_algebra_value(fold_ctx, folded_unmasked, "unmasked")
        _yield_algebra_value(fold_ctx, folded_masked, "masked")
        _yield_algebra_value(fold_ctx, accum_masked, "accum")
        _yield_algebra_value(fold_ctx, scan_fwd.prefixes, "scan_fwd_prefix")
        _yield_algebra_value(fold_ctx, scan_fwd.final, "scan_fwd_final")
        _yield_algebra_value(fold_ctx, scan_rev.prefixes, "scan_rev_prefix")
        _yield_algebra_value(fold_ctx, scan_rev.final, "scan_rev_final")
        _yield_algebra_value(
            fold_ctx, scan_fwd_masked.prefixes, "scan_fwd_masked_prefix"
        )
        _yield_algebra_value(
            fold_ctx, scan_fwd_masked.final, "scan_fwd_masked_final"
        )
        _yield_algebra_value(
            fold_ctx, scan_rev_masked.prefixes, "scan_rev_masked_prefix"
        )
        _yield_algebra_value(
            fold_ctx, scan_rev_masked.final, "scan_rev_masked_final"
        )
    fold_region = fold_ctx.finish_region()

    step_ctx = TensorRegionBuilder(all_axes)
    with trace_scope(step_ctx):
        left_s = _expect_from_structure(step_ctx, monoid.structure, ("b",), "left")
        right_s = _expect_from_structure(step_ctx, monoid.structure, ("b",), "right")
        _yield_algebra_value(step_ctx, monoid.combine(left_s, right_s), "combined")
        _yield_algebra_value(step_ctx, monoid.identity(), "identity")
    step_region = step_ctx.finish_region()

    tile_args = _sample_structure(
        generator, monoid.structure, ("b", "r"), sizes, "tile", positive_fields=positive_fields
    )
    init_args = _sample_structure(
        generator, monoid.structure, ("b",), sizes, "init", positive_fields=positive_fields
    )
    b_ext, r_ext = sizes["b"], sizes["r"]
    mask = torch.ones((b_ext, r_ext), dtype=torch.bool)
    mask[0, -1] = False  # ragged row
    if b_ext > 1:
        mask[1, :] = False  # completely empty (all-masked) row!

    fold_out = _execute_region(
        fold_region,
        {**tile_args, **init_args},
        axis_sizes=dict(sizes),
        domain_valid=mask,
    )

    # Reference sequential combine over r = 0..R-1
    ident_raw = _execute_region(
        step_region,
        {
            **{f"left.{'.'.join(p)}": init_args[f"init.{'.'.join(p)}"] for p, _ in _structure_fields(monoid.structure)},
            **{f"right.{'.'.join(p)}": init_args[f"init.{'.'.join(p)}"] for p, _ in _structure_fields(monoid.structure)},
        },
        axis_sizes=dict(sizes),
    )
    ref_unmasked: dict[str, Any] = {}
    ref_masked: dict[str, Any] = {}
    for path, _ in _structure_fields(monoid.structure):
        leaf = ".".join(path)
        id_val = ident_raw[f"identity.{leaf}"]
        target_shape = init_args[f"init.{leaf}"].shape
        expanded_id = id_val.reshape(
            (1,) * (len(target_shape) - id_val.ndim) + tuple(id_val.shape)
        ).expand(target_shape).clone()
        ref_unmasked[leaf] = expanded_id.clone()
        ref_masked[leaf] = expanded_id.clone()

    for r_idx in range(r_ext):
        step_unmasked = _execute_region(
            step_region,
            {
                **{f"left.{leaf}": ref_unmasked[leaf] for leaf in ref_unmasked},
                **{f"right.{leaf}": tile_args[f"tile.{leaf}"][:, r_idx] for leaf in ref_unmasked},
            },
            axis_sizes=dict(sizes),
        )
        step_masked = _execute_region(
            step_region,
            {
                **{f"left.{leaf}": ref_masked[leaf] for leaf in ref_masked},
                **{f"right.{leaf}": tile_args[f"tile.{leaf}"][:, r_idx] for leaf in ref_masked},
            },
            axis_sizes=dict(sizes),
        )
        row_valid = mask[:, r_idx]
        for leaf in ref_unmasked:
            ref_unmasked[leaf] = step_unmasked[f"combined.{leaf}"]
            cond = row_valid.reshape(
                (b_ext,) + (1,) * (ref_masked[leaf].ndim - 1)
            )
            if ref_masked[leaf].dtype == torch.uint32:
                ref_masked[leaf] = torch.where(
                    cond,
                    step_masked[f"combined.{leaf}"].to(torch.int64),
                    ref_masked[leaf].to(torch.int64),
                ).to(torch.uint32)
            else:
                ref_masked[leaf] = torch.where(
                    cond, step_masked[f"combined.{leaf}"], ref_masked[leaf]
                )

    ref_accum = _execute_region(
        step_region,
        {
            **{f"left.{leaf}": init_args[f"init.{leaf}"] for leaf in ref_masked},
            **{f"right.{leaf}": ref_masked[leaf] for leaf in ref_masked},
        },
        axis_sizes=dict(sizes),
    )

    for leaf in ref_unmasked:
        torch.testing.assert_close(
            fold_out[f"unmasked.{leaf}"], ref_unmasked[leaf], rtol=rtol, atol=atol
        )
        torch.testing.assert_close(
            fold_out[f"masked.{leaf}"], ref_masked[leaf], rtol=rtol, atol=atol
        )
        torch.testing.assert_close(
            fold_out[f"accum.{leaf}"],
            ref_accum[f"combined.{leaf}"],
            rtol=rtol,
            atol=atol,
        )

    # Reference sequential forward & reverse exclusive scan (unmasked + masked)
    for reverse, tag in ((False, "fwd"), (True, "rev")):
        for use_mask, mtag in ((False, ""), (True, "_masked")):
            state = {leaf: init_args[f"init.{leaf}"].clone() for leaf in ref_unmasked}
            prefixes_by_step: dict[str, list[Any]] = {
                leaf: [None] * r_ext for leaf in ref_unmasked
            }
            indices = range(r_ext - 1, -1, -1) if reverse else range(r_ext)
            for r_idx in indices:
                for leaf in ref_unmasked:
                    prefixes_by_step[leaf][r_idx] = state[leaf].clone()
                elem = {
                    leaf: tile_args[f"tile.{leaf}"][:, r_idx] for leaf in ref_unmasked
                }
                if reverse:
                    comb_args = {
                        **{f"left.{leaf}": elem[leaf] for leaf in ref_unmasked},
                        **{f"right.{leaf}": state[leaf] for leaf in ref_unmasked},
                    }
                else:
                    comb_args = {
                        **{f"left.{leaf}": state[leaf] for leaf in ref_unmasked},
                        **{f"right.{leaf}": elem[leaf] for leaf in ref_unmasked},
                    }
                step_out = _execute_region(step_region, comb_args, axis_sizes=dict(sizes))
                row_valid = mask[:, r_idx]
                for leaf in ref_unmasked:
                    updated = step_out[f"combined.{leaf}"]
                    if use_mask:
                        cond = row_valid.reshape(
                            (b_ext,) + (1,) * (state[leaf].ndim - 1)
                        )
                        if state[leaf].dtype == torch.uint32:
                            state[leaf] = torch.where(
                                cond, updated.to(torch.int64), state[leaf].to(torch.int64)
                            ).to(torch.uint32)
                        else:
                            state[leaf] = torch.where(cond, updated, state[leaf])
                    else:
                        state[leaf] = updated
            for leaf in ref_unmasked:
                ref_prefix = torch.stack(prefixes_by_step[leaf], dim=1)
                torch.testing.assert_close(
                    fold_out[f"scan_{tag}{mtag}_prefix.{leaf}"],
                    ref_prefix,
                    rtol=rtol,
                    atol=atol,
                )
                torch.testing.assert_close(
                    fold_out[f"scan_{tag}{mtag}_final.{leaf}"],
                    state[leaf],
                    rtol=rtol,
                    atol=atol,
                )


def verify_algebra(
    algebra: FoldAlgebra[Any, Any, Any],
    *,
    sizes: Mapping[str, int] | None = None,
    seed: int = 0,
    rtol: float = 1e-4,
    atol: float = 1e-4,
) -> None:
    """Verify monoid laws, carrier homomorphism, domain-masked fold, and autograd VJP."""
    import torch

    inner_axes: list[str] = []
    for structure in (
        algebra.semantic.structure,
        algebra.execution.structure,
        algebra.accumulator.structure,
    ):
        for _, field in _structure_fields(structure):
            for axis in field.inner_axes:
                if axis not in inner_axes:
                    inner_axes.append(axis)

    resolved_sizes: dict[str, int] = {"b": 3, "r": 4}
    for axis in inner_axes:
        resolved_sizes[axis] = 3
    if sizes is not None:
        resolved_sizes.update(sizes)

    generator = torch.Generator().manual_seed(seed)
    positive_exec = {"normalizer"}

    # 1. Semantic, execution, and accumulator algebraic laws + masked lower_fold
    _check_monoid_laws(
        algebra.semantic,
        resolved_sizes,
        generator,
        positive_fields=set(),
        rtol=rtol,
        atol=atol,
    )
    _check_monoid_laws(
        algebra.execution,
        resolved_sizes,
        generator,
        positive_fields=positive_exec,
        rtol=rtol,
        atol=atol,
    )
    _check_semigroup_laws(
        algebra.accumulator,
        resolved_sizes,
        generator,
        positive_fields=set(),
        rtol=rtol,
        atol=atol,
    )

    # 2. Homomorphism: Psi(Phi(s)) == s and Psi(combine_E(Phi(a), Phi(b))) == combine_S(a, b)
    all_axes = tuple(resolved_sizes.keys())
    hom_ctx = TensorRegionBuilder(all_axes)
    with trace_scope(hom_ctx):
        sa = _expect_from_structure(hom_ctx, algebra.semantic.structure, ("b",), "sa")
        sb = _expect_from_structure(hom_ctx, algebra.semantic.structure, ("b",), "sb")
        roundtrip = algebra.to_semantic(algebra.to_execution(sa))
        via_exec = algebra.to_semantic(
            algebra.execution.combine(
                algebra.to_execution(sa), algebra.to_execution(sb)
            )
        )
        via_sem = algebra.semantic.combine(sa, sb)
        _yield_algebra_value(hom_ctx, roundtrip, "roundtrip")
        _yield_algebra_value(hom_ctx, via_exec, "via_exec")
        _yield_algebra_value(hom_ctx, via_sem, "via_sem")
    hom_args = {
        **_sample_structure(generator, algebra.semantic.structure, ("b",), resolved_sizes, "sa"),
        **_sample_structure(generator, algebra.semantic.structure, ("b",), resolved_sizes, "sb"),
    }
    hom_out = _execute_region(
        hom_ctx.finish_region(), hom_args, axis_sizes=resolved_sizes
    )
    for path, _ in _structure_fields(algebra.semantic.structure):
        leaf = ".".join(path)
        torch.testing.assert_close(
            hom_out[f"roundtrip.{leaf}"], hom_args[f"sa.{leaf}"], rtol=rtol, atol=atol
        )
        torch.testing.assert_close(
            hom_out[f"via_exec.{leaf}"],
            hom_out[f"via_sem.{leaf}"],
            rtol=rtol,
            atol=atol,
        )

    # 3. End-to-end embed + finalize VJP parity against PyTorch autograd
    semantic_fields = _structure_fields(algebra.semantic.structure)
    input_specs = {
        "_".join(path): TensorSpec(("b", "r", *field.inner_axes), field.dtype)
        for path, field in semantic_fields
    }
    spec = FoldSpec(input_specs, batch_axes=("b",), fold_axes=("r",))

    def build_map(structure: AlgebraStructure, inputs: Mapping[str, Any], prefix: tuple[str, ...] = ()) -> Any:
        if isinstance(structure, TensorStructure):
            return structure.construct(
                {name: inputs["_".join((*prefix, name))] for name in structure.fields}
            )
        assert isinstance(structure, CompositeStructure)
        return structure.construct(
            {
                name: build_map(sub, inputs, (*prefix, name))
                for name, sub in structure.components.items()
            }
        )

    op = FoldOperator(
        spec,
        algebra,
        FoldMaps(lambda inputs: build_map(algebra.semantic.structure, inputs)),
    )
    program = op.lower(backward=True)

    raw_samples = _sample_structure(
        generator, algebra.semantic.structure, ("b", "r"), resolved_sizes, "in"
    )
    primal_inputs: dict[str, Any] = {}
    for path, _ in semantic_fields:
        in_key = "_".join(path)
        primal_inputs[in_key] = (
            raw_samples[f"in.{'.'.join(path)}"].clone().requires_grad_(True)
        )

    exec_state = _execute_region(
        program.map_fold, primal_inputs, axis_sizes=resolved_sizes
    )
    project_args = {
        name: exec_state[name.replace("saved_execution.", "execution.")]
        for name, _ in program.project_output.arguments
    }
    outputs = _execute_region(
        program.project_output, project_args, axis_sizes=resolved_sizes
    )
    cotangents = {
        name: torch.randn_like(tensor) for name, tensor in outputs.items()
    }
    has_discrete_exec = any(
        field.dtype not in {"float16", "bfloat16", "float32", "float64"}
        for _, field in _structure_fields(algebra.execution.structure)
    )
    if has_discrete_exec:
        # Execution carrier has discrete fields (e.g. uint32 modular angle) that
        # are not PyTorch-differentiable; differentiate the semantic fold directly
        # and also verify forward parity between semantic and execution folds.
        sem_ctx = TensorRegionBuilder(all_axes)
        with trace_scope(sem_ctx):
            sem_factors = _expect_from_structure(
                sem_ctx, algebra.semantic.structure, ("b", "r"), "in"
            )
            sem_folded = lower_fold(
                sem_ctx, algebra.semantic, sem_factors, fold_axes=("r",)
            )
            for path, leaf in value_leaves(sem_folded):
                sem_ctx.yield_value(".".join(path), leaf)
        sem_args = {
            f"in.{'.'.join(path)}": primal_inputs["_".join(path)]
            for path, _ in semantic_fields
        }
        sem_outputs = _execute_region(
            sem_ctx.finish_region(), sem_args, axis_sizes=resolved_sizes
        )
        for name in outputs:
            torch.testing.assert_close(
                outputs[name], sem_outputs[name], rtol=rtol, atol=atol
            )
        loss = sum((sem_outputs[name] * cotangents[name]).sum() for name in outputs)
    else:
        loss = sum((outputs[name] * cotangents[name]).sum() for name in outputs)
    expected_grads = torch.autograd.grad(
        loss, tuple(primal_inputs.values()), create_graph=False
    )

    assert program.embed_output_vjp is not None
    detached_inputs = {k: v.detach() for k, v in primal_inputs.items()}
    detached_exec = {k: v.detach() for k, v in exec_state.items()}
    embed_args = {}
    for name, _ in program.embed_output_vjp.arguments:
        if name.startswith("saved_execution."):
            embed_args[name] = detached_exec[
                "execution." + name.removeprefix("saved_execution.")
            ]
        elif name.startswith("grad_output."):
            embed_args[name] = cotangents[name.removeprefix("grad_output.")]
        else:
            embed_args[name] = detached_inputs[name]
    accumulator = _execute_region(
        program.embed_output_vjp, embed_args, axis_sizes=resolved_sizes
    )

    if algebra.finalize_context is FinalizeContext.NONE:
        assert program.map_finalize_map_vjp is not None
        fin_args = {**detached_inputs, **accumulator}
        fin_out = _execute_region(
            program.map_finalize_map_vjp, fin_args, axis_sizes=resolved_sizes
        )
    else:
        assert program.map_finalize_map_vjp_accumulate is not None
        id_out = _execute_region(
            program.execution_identity, {}, axis_sizes=resolved_sizes
        )
        prefix_args: dict[str, Any] = {}
        for name, node_id in program.map_finalize_map_vjp_accumulate.arguments:
            if name.startswith("prefix."):
                exec_key = "execution." + name.removeprefix("prefix.")
                raw_id = id_out[exec_key]
                target_axes = program.map_finalize_map_vjp_accumulate.nodes[node_id].axes
                target_shape = tuple(resolved_sizes[a] for a in target_axes)
                prefix_args[name] = raw_id.reshape(
                    (1,) * (len(target_shape) - raw_id.ndim) + tuple(raw_id.shape)
                ).expand(target_shape).clone()
        fin_args = {**detached_inputs, **accumulator, **prefix_args}
        fin_out = _execute_region(
            program.map_finalize_map_vjp_accumulate,
            fin_args,
            axis_sizes=resolved_sizes,
        )

    for (in_name, _), expected_grad in zip(
        primal_inputs.items(), expected_grads, strict=True
    ):
        actual_grad = fin_out[f"partial_grad_input.{in_name}"]
        torch.testing.assert_close(
            actual_grad, expected_grad, rtol=rtol, atol=atol
        )

    if isinstance(algebra.accumulator, Monoid):
        _check_scan_lgp_vjp(
            algebra,
            resolved_sizes,
            generator,
            rtol=rtol,
            atol=atol,
            positive_fields=set(),
        )


def _check_scan_lgp_vjp(
    algebra: FoldAlgebra[Any, Any, Any],
    resolved_sizes: Mapping[str, int],
    generator: Any,
    *,
    rtol: float,
    atol: float,
    positive_fields: set[str],
) -> None:
    """Verify inclusive scan forward + LGP reverse suffix-scan backward over A."""
    import torch

    assert isinstance(algebra.accumulator, Monoid)
    acc_monoid = cast(Monoid[Any], algebra.accumulator)
    all_axes = tuple(resolved_sizes.keys())
    semantic_fields = _structure_fields(algebra.semantic.structure)

    primal_inputs: dict[str, Any] = {}
    for path, field in semantic_fields:
        in_name = "_".join(path)
        shape = tuple(resolved_sizes[a] for a in ("b", "r", *field.inner_axes))
        t = torch.randn(shape, generator=generator, dtype=getattr(torch, field.dtype)) * 0.5
        if path[-1] in positive_fields:
            t = t.exp() + 0.1
        primal_inputs[in_name] = t.requires_grad_(True)

    # 1. Inclusive scan in execution carrier + semantic projection
    fwd_ctx = TensorRegionBuilder(all_axes)
    with trace_scope(fwd_ctx):
        factors = _expect_from_structure(
            fwd_ctx, algebra.semantic.structure, ("b", "r"), "in"
        )
        lifted = algebra.to_execution(factors)
        exec_init = algebra.execution.identity()
        excl_exec, incl_exec, _ = lower_inclusive_scan(
            fwd_ctx,
            algebra.execution,
            lifted,
            scan_axis="r",
            initial=exec_init,
            reverse=False,
        )
        sem_out = algebra.to_semantic(incl_exec)
        _yield_algebra_value(fwd_ctx, excl_exec, "excl")
        _yield_algebra_value(fwd_ctx, incl_exec, "incl")
        _yield_algebra_value(fwd_ctx, sem_out, "out")
    fwd_region = fwd_ctx.finish_region()

    in_args = {
        f"in.{'.'.join(path)}": primal_inputs["_".join(path)]
        for path, _ in semantic_fields
    }
    fwd_res = _execute_region(fwd_region, in_args, axis_sizes=dict(resolved_sizes))
    out_keys = [f"out.{'.'.join(path)}" for path, _ in semantic_fields]
    cotangents = {k: torch.randn_like(fwd_res[k]) for k in out_keys}

    has_discrete_exec = any(
        field.dtype not in {"float16", "bfloat16", "float32", "float64"}
        for _, field in _structure_fields(algebra.execution.structure)
    )
    if has_discrete_exec:
        sem_ctx = TensorRegionBuilder(all_axes)
        with trace_scope(sem_ctx):
            sem_factors = _expect_from_structure(
                sem_ctx, algebra.semantic.structure, ("b", "r"), "in"
            )
            _, sem_incl, _ = lower_inclusive_scan(
                sem_ctx,
                algebra.semantic,
                sem_factors,
                scan_axis="r",
                initial=algebra.semantic.identity(),
                reverse=False,
            )
            _yield_algebra_value(sem_ctx, sem_incl, "out")
        sem_res = _execute_region(
            sem_ctx.finish_region(), in_args, axis_sizes=dict(resolved_sizes)
        )
        for k in out_keys:
            torch.testing.assert_close(fwd_res[k], sem_res[k], rtol=rtol, atol=atol)
        loss = sum((sem_res[k] * cotangents[k]).sum() for k in out_keys)
    else:
        loss = sum((fwd_res[k] * cotangents[k]).sum() for k in out_keys)
    expected_grads = torch.autograd.grad(
        loss, tuple(primal_inputs.values()), create_graph=False
    )

    # 2. LGP backward: embed(y_t, Δ_t) -> reverse inclusive suffix scan over A -> finalize
    bwd_ctx = TensorRegionBuilder(all_axes)
    with trace_scope(bwd_ctx):
        b_factors = _expect_from_structure(
            bwd_ctx, algebra.semantic.structure, ("b", "r"), "in"
        )
        b_excl = _expect_from_structure(
            bwd_ctx, algebra.execution.structure, ("b", "r"), "excl"
        )
        b_incl = _expect_from_structure(
            bwd_ctx, algebra.execution.structure, ("b", "r"), "incl"
        )
        b_cot = _expect_from_structure(
            bwd_ctx, algebra.semantic.structure, ("b", "r"), "cot"
        )
        embedded = algebra.embed(b_incl, b_cot)
        _, suffix_acc, _ = lower_inclusive_scan(
            bwd_ctx,
            acc_monoid,
            embedded,
            scan_axis="r",
            initial=acc_monoid.identity(),
            reverse=True,
        )
        if algebra.finalize_context is FinalizeContext.PREFIX:
            grad_factors = algebra.finalize(b_factors, suffix_acc, prefix=b_excl)
        else:
            grad_factors = algebra.finalize(b_factors, suffix_acc)
        _yield_algebra_value(bwd_ctx, grad_factors, "grad")
    bwd_region = bwd_ctx.finish_region()

    bwd_args: dict[str, Any] = {
        f"in.{'.'.join(path)}": primal_inputs["_".join(path)].detach()
        for path, _ in semantic_fields
    }
    for k, v in fwd_res.items():
        if k.startswith(("excl.", "incl.")):
            bwd_args[k] = v.detach()
    for path, _ in semantic_fields:
        leaf = ".".join(path)
        bwd_args[f"cot.{leaf}"] = cotangents[f"out.{leaf}"]

    bwd_res = _execute_region(bwd_region, bwd_args, axis_sizes=dict(resolved_sizes))
    for (path, _), expected_grad in zip(
        semantic_fields, expected_grads, strict=True
    ):
        actual_grad = bwd_res[f"grad.{'.'.join(path)}"]
        torch.testing.assert_close(actual_grad, expected_grad, rtol=rtol, atol=atol)


__all__ = ["verify_algebra"]
