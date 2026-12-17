"""First-class fused Scan-Fold operators and their dual-LGP symbolic programs.

Implements Section 6.3 (Efficient Scan-Fold) of theory.tex:
- Fuses an associative Scan (monoid ``S`` over ordered ``scan_axis`` = ``R``)
  with a Commutative Fold (commutative algebra ``F`` over wide ``fold_axis`` = ``N``).
- The wide scan state ``S^{B x N x R x D}`` and scan accumulator
  ``A_S^{B x N x R x D}`` remain strictly tile-local in SRAM and are never
  materialized in global memory during forward or backward.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, fields
from functools import cached_property
from types import MappingProxyType
from typing import Any, cast

from cutilereduce.algebra import (
    AlgebraStructure,
    AlgebraValue,
    CompositeStructure,
    FinalizeContext,
    FoldAlgebra,
    Monoid,
    TensorStructure,
    value_leaves,
)
from cutilereduce.algebra.lowering import lower_fold, lower_inclusive_scan
from cutilereduce.compiler.fold import (
    FoldFactor,
    FoldSpec,
    MapFunction,
    OutputFunction,
    TensorSpec,
    _apply_output,
    _coerce_raw_value,
    _finish_program,
    _inputs,
    _invoke_map,
    _mapped_factor,
    _mask_algebra_value,
    _output_vjp,
    _value_inputs,
    compile_masked_map_fold_region,
)
from cutilereduce.compiler.operator import _yield_value
from cutilereduce.compiler.scan import _state_inputs_from_structure
from cutilereduce.core.poly import Polynomial, mono
from cutilereduce.ir.autodiff import vjp
from cutilereduce.ir.core import (
    TensorBuilder,
    TensorProgram,
    TensorRegion,
    TensorRegionBuilder,
    TensorSignature,
    TensorValue,
    trace_scope,
)
from cutilereduce.ir.passes import program_to_region
from cutilereduce.ir.precision import PrecisionPolicy

type FoldMapFunction[ScanT: AlgebraValue, FoldT: AlgebraValue] = Callable[
    [Mapping[str, TensorValue], ScanT], Any
]


@dataclass(frozen=True)
class ScanFoldSpec:
    """Logical axis and input specification for a fused Scan-Fold operator."""

    inputs: Mapping[str, TensorSpec]
    batch_axes: tuple[str, ...]
    fold_axis: str
    scan_axis: str
    inner_axes: tuple[str, ...] | None = None

    @property
    def scan_batch_axes(self) -> tuple[str, ...]:
        """Batch axes from the scan's perspective: ``(*batch_axes, fold_axis)``."""
        return (*self.batch_axes, self.fold_axis)

    @property
    def fold_batch_axes(self) -> tuple[str, ...]:
        """Batch axes from the fold's perspective: ``(*batch_axes, scan_axis)``."""
        return (*self.batch_axes, self.scan_axis)

    def _inferred_inner_axes(self) -> tuple[str, ...]:
        outer = set(self.batch_axes) | {self.fold_axis, self.scan_axis}
        ordered: list[str] = []
        for spec in self.inputs.values():
            for axis in spec.axes:
                if axis not in outer and axis not in ordered:
                    ordered.append(axis)
        return tuple(ordered)

    @property
    def resolved_inner_axes(self) -> tuple[str, ...]:
        if self.inner_axes is not None:
            return self.inner_axes
        return self._inferred_inner_axes()

    @property
    def axes(self) -> tuple[str, ...]:
        ordered: list[str] = []
        for axis in (
            *self.batch_axes,
            self.fold_axis,
            self.scan_axis,
            *self.resolved_inner_axes,
        ):
            if axis not in ordered:
                ordered.append(axis)
        return tuple(ordered)

    def as_scan_fold_spec(self) -> FoldSpec:
        """FoldSpec view for scanning/folding along ``scan_axis`` over ``(*batch, fold)``."""
        return FoldSpec(
            inputs=self.inputs,
            batch_axes=self.scan_batch_axes,
            fold_axes=(self.scan_axis,),
            inner_axes=self.inner_axes,
        )

    def shape_polynomial(self) -> Polynomial:
        self.check()
        result = Polynomial.zero()
        for spec in self.inputs.values():
            result = result + mono(1, **{axis: 1 for axis in spec.axes})
        return result

    def check(self) -> None:
        if not self.fold_axis:
            raise ValueError("a scan-fold requires a non-empty fold_axis")
        if not self.scan_axis:
            raise ValueError("a scan-fold requires a non-empty scan_axis")
        if self.fold_axis == self.scan_axis:
            raise ValueError("fold_axis and scan_axis must be distinct")
        if self.fold_axis in self.batch_axes or self.scan_axis in self.batch_axes:
            raise ValueError("fold_axis and scan_axis cannot overlap batch_axes")
        self.as_scan_fold_spec().check()


@dataclass(frozen=True)
class ScanFoldMaps[
    ScanSemanticT: AlgebraValue,
    FoldSemanticT: AlgebraValue,
    OutputT: AlgebraValue,
]:
    """The user-authored symbolic maps of a fused scan-fold operator."""

    to_scan_factor: MapFunction[ScanSemanticT]
    to_fold_factor: FoldMapFunction[ScanSemanticT, FoldSemanticT]
    to_output: OutputFunction[FoldSemanticT, OutputT] | None = None


@dataclass(frozen=True)
class ScanFoldProgram:
    """Normalized symbolic regions and laws presented to a scan-fold planner."""

    spec: ScanFoldSpec
    scan_execution_structure: AlgebraStructure
    fold_execution_structure: AlgebraStructure
    scan_accumulator_structure: AlgebraStructure | None
    fold_accumulator_structure: AlgebraStructure | None
    scan_requires_prefix: bool
    scan_execution_identity: TensorRegion
    scan_execution_combine: TensorRegion
    fold_execution_identity: TensorRegion
    fold_execution_combine: TensorRegion
    scan_map_fold: TensorRegion
    scan_fold_inner: TensorRegion
    scan_fold_inner_project: TensorRegion
    fold_project_output: TensorRegion
    scan_accumulator_identity: TensorRegion | None = None
    scan_accumulator_combine: TensorRegion | None = None
    embed_fold_vjp: TensorRegion | None = None
    embed_scan_fold_partials: TensorRegion | None = None
    finalize_scan_fold_vjp: TensorRegion | None = None

    @cached_property
    def region_facts(self):
        """DSL-derived facts shared by planners and backends."""
        from cutilereduce.ir.facts import analyze_region_facts

        return MappingProxyType(
            {
                field.name: analyze_region_facts(region)
                for field in fields(self)
                if isinstance(region := getattr(self, field.name), TensorRegion)
            }
        )


def _identity_region(
    all_axes: tuple[str, ...], monoid: Monoid[Any], *, prefix: str
) -> TensorRegion:
    ctx = TensorRegionBuilder(all_axes)
    with trace_scope(ctx):
        _yield_value(ctx, monoid.identity(), prefix=prefix)
    return program_to_region(ctx.finish_region().as_program())


def _structure_combine_region(
    all_axes: tuple[str, ...],
    monoid: Monoid[Any],
    outer_axes: tuple[str, ...],
    *,
    prefix: str,
) -> TensorRegion:
    """Build a pointwise monoid combine region with exact ``(*outer_axes, *inner)`` leaves."""
    ctx = TensorRegionBuilder(all_axes)

    def make_template(schema: AlgebraStructure, path: str) -> AlgebraValue:
        if isinstance(schema, TensorStructure):
            return schema.construct(
                {
                    name: ctx.expect(
                        f"{path}.{name}",
                        TensorSignature((*outer_axes, *field.inner_axes), field.dtype),
                    )
                    for name, field in schema.fields.items()
                }
            )
        if isinstance(schema, CompositeStructure):
            return schema.construct(
                {
                    name: make_template(comp, f"{path}.{name}")
                    for name, comp in schema.components.items()
                }
            )
        raise TypeError(f"unsupported structure: {type(schema)!r}")

    left = make_template(monoid.structure, "left")
    right = make_template(monoid.structure, "right")
    with trace_scope(ctx):
        _yield_value(ctx, monoid.combine(left, right), prefix=prefix)
    return program_to_region(ctx.finish_region().as_program())


def _bind_scan_fold_algebras[
    ScanSemT: AlgebraValue,
    ScanExecT: AlgebraValue,
    ScanAccT: AlgebraValue,
    FoldSemT: AlgebraValue,
    FoldExecT: AlgebraValue,
    FoldAccT: AlgebraValue,
](
    spec: ScanFoldSpec,
    scan_algebra: FoldAlgebra[ScanSemT, ScanExecT, ScanAccT],
    fold_algebra: FoldAlgebra[FoldSemT, FoldExecT, FoldAccT],
    to_scan_factor: MapFunction[ScanSemT],
    to_fold_factor: FoldMapFunction[ScanSemT, FoldSemT],
) -> tuple[
    FoldAlgebra[ScanSemT, ScanExecT, ScanAccT],
    FoldAlgebra[FoldSemT, FoldExecT, FoldAccT],
]:
    outer = set(spec.batch_axes) | {spec.fold_axis, spec.scan_axis}
    fold_view = spec.as_scan_fold_spec()
    if scan_algebra.has_unbound_axes:
        probe = TensorBuilder(spec.axes)
        raw_s = _invoke_map(probe, to_scan_factor, _inputs(probe, fold_view))
        raw_val = raw_s.value if isinstance(raw_s, FoldFactor) else raw_s
        coerced_s = _coerce_raw_value(raw_val)
        inferred_s: list[str] = []
        for _, leaf in value_leaves(coerced_s):
            for ax in leaf.axes:
                if ax not in outer and ax not in inferred_s:
                    inferred_s.append(ax)
        scan_algebra = scan_algebra.bind_axes(tuple(inferred_s))

    if fold_algebra.has_unbound_axes:
        probe = TensorBuilder(spec.axes)
        in_map = _inputs(probe, fold_view)
        s_factors = _mapped_factor(
            probe, fold_view, scan_algebra, _invoke_map(probe, to_scan_factor, in_map)
        )
        with trace_scope(probe):
            lifted_s = scan_algebra.to_execution(s_factors)
            init_s = cast(
                ScanExecT,
                _state_inputs_from_structure(
                    probe,
                    scan_algebra.execution.structure,
                    spec.scan_batch_axes,
                    prefix="scan_prefix",
                ),
            )
            _, incl_s, _ = lower_inclusive_scan(
                probe,
                scan_algebra.execution,
                lifted_s,
                scan_axis=spec.scan_axis,
                initial=init_s,
                reverse=False,
            )
            scan_sem = scan_algebra.to_semantic(incl_s)
            raw_f = to_fold_factor(in_map, scan_sem)
        raw_val_f = raw_f.value if isinstance(raw_f, FoldFactor) else raw_f
        coerced_f = _coerce_raw_value(raw_val_f)
        inferred_f: list[str] = []
        for _, leaf in value_leaves(coerced_f):
            for ax in leaf.axes:
                if ax not in outer and ax not in inferred_f:
                    inferred_f.append(ax)
        fold_algebra = fold_algebra.bind_axes(tuple(inferred_f))

    return scan_algebra, fold_algebra


def _mapped_fold_factor[
    FoldSemT: AlgebraValue,
    FoldExecT: AlgebraValue,
    FoldAccT: AlgebraValue,
](
    ctx: TensorBuilder,
    spec: ScanFoldSpec,
    fold_algebra: FoldAlgebra[FoldSemT, FoldExecT, FoldAccT],
    mapped: Any,
) -> FoldSemT:
    return _mapped_factor(ctx, spec.as_scan_fold_spec(), fold_algebra, mapped)


def _trace_scan_fold_templates[
    ScanSemT: AlgebraValue,
    ScanExecT: AlgebraValue,
    ScanAccT: AlgebraValue,
    FoldSemT: AlgebraValue,
    FoldExecT: AlgebraValue,
    FoldAccT: AlgebraValue,
    OutputT: AlgebraValue,
](
    spec: ScanFoldSpec,
    scan_algebra: FoldAlgebra[ScanSemT, ScanExecT, ScanAccT],
    fold_algebra: FoldAlgebra[FoldSemT, FoldExecT, FoldAccT],
    to_scan_factor: MapFunction[ScanSemT],
    to_fold_factor: FoldMapFunction[ScanSemT, FoldSemT],
    *,
    output_function: OutputFunction[FoldSemT, OutputT] | None = None,
    precision: PrecisionPolicy | None = None,
) -> tuple[FoldExecT, AlgebraValue]:
    """Trace one scan-fold pass to get exact fold-execution and output templates."""
    fold_view = spec.as_scan_fold_spec()
    ctx = TensorBuilder(spec.axes, precision_policy=precision)
    in_map = _inputs(ctx, fold_view)
    s_factors = _mapped_factor(
        ctx, fold_view, scan_algebra, _invoke_map(ctx, to_scan_factor, in_map)
    )
    with trace_scope(ctx):
        lifted_s = scan_algebra.to_execution(s_factors)
        init_s = cast(
            ScanExecT,
            _state_inputs_from_structure(
                ctx,
                scan_algebra.execution.structure,
                spec.scan_batch_axes,
                prefix="scan_prefix",
            ),
        )
        _, incl_s, _ = lower_inclusive_scan(
            ctx,
            scan_algebra.execution,
            lifted_s,
            scan_axis=spec.scan_axis,
            initial=init_s,
            reverse=False,
        )
        scan_sem = scan_algebra.to_semantic(incl_s)
        raw_f = to_fold_factor(in_map, scan_sem)
    f_factors = _mapped_fold_factor(ctx, spec, fold_algebra, raw_f)
    with trace_scope(ctx):
        lifted_f = fold_algebra.to_execution(f_factors)
    fold_exec = lower_fold(
        ctx, fold_algebra.execution, lifted_f, fold_axes=(spec.fold_axis,)
    )
    with trace_scope(ctx):
        fold_sem = fold_algebra.to_semantic(fold_exec)
    output = _apply_output(ctx, fold_sem, output_function)
    return fold_exec, output


def compile_scan_fold_inner_region[
    ScanSemT: AlgebraValue,
    ScanExecT: AlgebraValue,
    ScanAccT: AlgebraValue,
    FoldSemT: AlgebraValue,
    FoldExecT: AlgebraValue,
    FoldAccT: AlgebraValue,
    OutputT: AlgebraValue,
](
    spec: ScanFoldSpec,
    scan_algebra: FoldAlgebra[ScanSemT, ScanExecT, ScanAccT],
    fold_algebra: FoldAlgebra[FoldSemT, FoldExecT, FoldAccT],
    to_scan_factor: MapFunction[ScanSemT],
    to_fold_factor: FoldMapFunction[ScanSemT, FoldSemT],
    *,
    output_function: OutputFunction[FoldSemT, OutputT] | None = None,
    project: bool = False,
    precision: PrecisionPolicy | None = None,
) -> TensorProgram:
    """Lower SRAM-resident scan over ``scan_axis`` fused with inner fold over ``fold_axis``."""
    spec.check()
    fold_view = spec.as_scan_fold_spec()
    ctx = TensorBuilder(spec.axes, precision_policy=precision)
    in_map = _inputs(ctx, fold_view)
    scan_prefix = cast(
        ScanExecT,
        _state_inputs_from_structure(
            ctx,
            scan_algebra.execution.structure,
            spec.scan_batch_axes,
            prefix="scan_prefix",
        ),
    )
    valid = ctx.domain_valid((*spec.batch_axes, spec.fold_axis, spec.scan_axis))
    s_factors = _mapped_factor(
        ctx, fold_view, scan_algebra, _invoke_map(ctx, to_scan_factor, in_map)
    )
    with trace_scope(ctx):
        lifted_s = scan_algebra.to_execution(s_factors)
        _, incl_s, _ = lower_inclusive_scan(
            ctx,
            scan_algebra.execution,
            lifted_s,
            scan_axis=spec.scan_axis,
            initial=scan_prefix,
            reverse=False,
            domain_valid=valid,
        )
        scan_sem = scan_algebra.to_semantic(incl_s)
        raw_f = to_fold_factor(in_map, scan_sem)
    f_factors = _mapped_fold_factor(ctx, spec, fold_algebra, raw_f)
    with trace_scope(ctx):
        lifted_f = fold_algebra.to_execution(f_factors)
    fold_exec = lower_fold(
        ctx,
        fold_algebra.execution,
        lifted_f,
        fold_axes=(spec.fold_axis,),
        domain_valid=valid,
    )
    if project:
        with trace_scope(ctx):
            fold_sem = fold_algebra.to_semantic(fold_exec)
        output = _apply_output(ctx, fold_sem, output_function)
        for path, value in value_leaves(output):
            ctx.materialize(".".join(path), value)
        for path, value in value_leaves(fold_exec):
            ctx.materialize(f"fold_execution.{'.'.join(path)}", value)
    else:
        for path, value in value_leaves(fold_exec):
            ctx.materialize(f"fold_execution.{'.'.join(path)}", value)
    return _finish_program(ctx, precision)


def compile_scan_fold_project_region[
    ScanSemT: AlgebraValue,
    ScanExecT: AlgebraValue,
    ScanAccT: AlgebraValue,
    FoldSemT: AlgebraValue,
    FoldExecT: AlgebraValue,
    FoldAccT: AlgebraValue,
    OutputT: AlgebraValue,
](
    spec: ScanFoldSpec,
    scan_algebra: FoldAlgebra[ScanSemT, ScanExecT, ScanAccT],
    fold_algebra: FoldAlgebra[FoldSemT, FoldExecT, FoldAccT],
    to_scan_factor: MapFunction[ScanSemT],
    to_fold_factor: FoldMapFunction[ScanSemT, FoldSemT],
    *,
    output_function: OutputFunction[FoldSemT, OutputT] | None = None,
    precision: PrecisionPolicy | None = None,
) -> TensorProgram:
    """Lower ``read o Psi_F`` on reduced ``fold_execution`` carriers (no ``fold_axis``)."""
    spec.check()
    fold_exec_tmpl, _ = _trace_scan_fold_templates(
        spec,
        scan_algebra,
        fold_algebra,
        to_scan_factor,
        to_fold_factor,
        output_function=output_function,
        precision=precision,
    )
    ctx = TensorBuilder(spec.axes, precision_policy=precision)
    fold_exec = cast(
        FoldExecT, _value_inputs(ctx, fold_exec_tmpl, prefix="fold_execution")
    )
    with trace_scope(ctx):
        fold_sem = fold_algebra.to_semantic(fold_exec)
    output = _apply_output(ctx, fold_sem, output_function)
    for path, value in value_leaves(output):
        ctx.materialize(".".join(path), value)
    return _finish_program(ctx, precision)


def compile_scan_fold_embed_fold_region[
    ScanSemT: AlgebraValue,
    ScanExecT: AlgebraValue,
    ScanAccT: AlgebraValue,
    FoldSemT: AlgebraValue,
    FoldExecT: AlgebraValue,
    FoldAccT: AlgebraValue,
    OutputT: AlgebraValue,
](
    spec: ScanFoldSpec,
    scan_algebra: FoldAlgebra[ScanSemT, ScanExecT, ScanAccT],
    fold_algebra: FoldAlgebra[FoldSemT, FoldExecT, FoldAccT],
    to_scan_factor: MapFunction[ScanSemT],
    to_fold_factor: FoldMapFunction[ScanSemT, FoldSemT],
    *,
    output_function: OutputFunction[FoldSemT, OutputT] | None = None,
    precision: PrecisionPolicy | None = None,
) -> TensorProgram:
    """Lower Stage B0: ``embed_F(saved_fold_execution, read*(grad_output))``."""
    spec.check()
    fold_exec_tmpl, output_tmpl = _trace_scan_fold_templates(
        spec,
        scan_algebra,
        fold_algebra,
        to_scan_factor,
        to_fold_factor,
        output_function=output_function,
        precision=precision,
    )
    ctx = TensorBuilder(spec.axes, precision_policy=precision)
    saved_fold = cast(
        FoldExecT,
        _value_inputs(ctx, fold_exec_tmpl, prefix="saved_fold_execution"),
    )
    grad_out = cast(
        OutputT, _value_inputs(ctx, output_tmpl, prefix="grad_output")
    )
    with trace_scope(ctx):
        fold_sem = fold_algebra.to_semantic(saved_fold)
    output = _apply_output(ctx, fold_sem, output_function)
    fold_sem_cot = _output_vjp(ctx, fold_sem, output, grad_out)
    with trace_scope(ctx):
        acc_f = fold_algebra.embed(saved_fold, fold_sem_cot)
    for path, value in value_leaves(acc_f):
        ctx.materialize(f"fold_accumulator.{'.'.join(path)}", value)
    return _finish_program(ctx, precision)


def compile_scan_fold_embed_scan_partials_region[
    ScanSemT: AlgebraValue,
    ScanExecT: AlgebraValue,
    ScanAccT: AlgebraValue,
    FoldSemT: AlgebraValue,
    FoldExecT: AlgebraValue,
    FoldAccT: AlgebraValue,
](
    spec: ScanFoldSpec,
    scan_algebra: FoldAlgebra[ScanSemT, ScanExecT, ScanAccT],
    fold_algebra: FoldAlgebra[FoldSemT, FoldExecT, FoldAccT],
    to_scan_factor: MapFunction[ScanSemT],
    to_fold_factor: FoldMapFunction[ScanSemT, FoldSemT],
    *,
    precision: PrecisionPolicy | None = None,
) -> TensorProgram:
    """Lower Stage B1: reconstruct scan state -> fold VJP wrt scan state -> embed_S -> fold in A_S."""
    spec.check()
    if not isinstance(scan_algebra.accumulator, Monoid):
        raise TypeError("differentiable scan-fold requires scan_algebra.accumulator to be a Monoid")
    fold_view = spec.as_scan_fold_spec()
    ctx = TensorBuilder(spec.axes, precision_policy=precision)
    in_map = _inputs(ctx, fold_view)
    scan_prefix = cast(
        ScanExecT,
        _state_inputs_from_structure(
            ctx,
            scan_algebra.execution.structure,
            spec.scan_batch_axes,
            prefix="scan_prefix",
        ),
    )
    fold_acc = cast(
        FoldAccT,
        _state_inputs_from_structure(
            ctx,
            fold_algebra.accumulator.structure,
            spec.fold_batch_axes,
            prefix="fold_accumulator",
        ),
    )
    valid = ctx.domain_valid((*spec.batch_axes, spec.fold_axis, spec.scan_axis))
    s_factors = _mapped_factor(
        ctx, fold_view, scan_algebra, _invoke_map(ctx, to_scan_factor, in_map)
    )
    with trace_scope(ctx):
        lifted_s = scan_algebra.to_execution(s_factors)
        _, incl_s, _ = lower_inclusive_scan(
            ctx,
            scan_algebra.execution,
            lifted_s,
            scan_axis=spec.scan_axis,
            initial=scan_prefix,
            reverse=False,
            domain_valid=valid,
        )
        scan_sem = scan_algebra.to_semantic(incl_s)
        raw_f = to_fold_factor(in_map, scan_sem)
    f_factors = _mapped_fold_factor(ctx, spec, fold_algebra, raw_f)
    with trace_scope(ctx):
        d_f = fold_algebra.finalize(f_factors, fold_acc)
    f_primal = dict(value_leaves(f_factors))
    f_cot = {
        path: ctx.where(valid, val, ctx.full(val.axes, 0.0, val.dtype))
        for path, val in value_leaves(d_f)
    }
    scan_sem_leaves = dict(value_leaves(scan_sem))
    wrt_scan = {".".join(path): val for path, val in scan_sem_leaves.items()}
    delta_p_map = vjp(
        ctx,
        ((f_primal[path], f_cot[path]) for path in f_primal),
        wrt=wrt_scan,
    )
    delta_p_full = {
        ".".join(path): delta_p_map.get(
            ".".join(path), ctx.zero(val.axes, val.dtype)
        )
        for path, val in scan_sem_leaves.items()
    }
    delta_p = _rebuild_from_flat_map(scan_algebra.semantic.structure, delta_p_full)
    with trace_scope(ctx):
        embedded_s = scan_algebra.embed(incl_s, delta_p)
        acc_s_id = cast(AlgebraValue, scan_algebra.accumulator.identity())
    masked_embedded_s = cast(
        ScanAccT, _mask_algebra_value(ctx, embedded_s, acc_s_id, valid)
    )
    chunk_acc_s = lower_fold(
        ctx,
        scan_algebra.accumulator,
        masked_embedded_s,
        fold_axes=(spec.scan_axis,),
    )
    for path, value in value_leaves(chunk_acc_s):
        ctx.materialize(f"scan_accumulator.{'.'.join(path)}", value)
    return _finish_program(ctx, precision)


def _rebuild_from_flat_map(
    structure: AlgebraStructure,
    flat: Mapping[str, TensorValue],
    prefix: tuple[str, ...] = (),
) -> Any:
    if isinstance(structure, TensorStructure):
        return structure.construct(
            {
                name: flat[".".join((*prefix, name))]
                for name in structure.fields
            }
        )
    if isinstance(structure, CompositeStructure):
        return structure.construct(
            {
                name: _rebuild_from_flat_map(comp, flat, (*prefix, name))
                for name, comp in structure.components.items()
            }
        )
    raise TypeError(f"unsupported structure: {type(structure)!r}")


def compile_scan_fold_finalize_vjp_region[
    ScanSemT: AlgebraValue,
    ScanExecT: AlgebraValue,
    ScanAccT: AlgebraValue,
    FoldSemT: AlgebraValue,
    FoldExecT: AlgebraValue,
    FoldAccT: AlgebraValue,
](
    spec: ScanFoldSpec,
    scan_algebra: FoldAlgebra[ScanSemT, ScanExecT, ScanAccT],
    fold_algebra: FoldAlgebra[FoldSemT, FoldExecT, FoldAccT],
    to_scan_factor: MapFunction[ScanSemT],
    to_fold_factor: FoldMapFunction[ScanSemT, FoldSemT],
    *,
    precision: PrecisionPolicy | None = None,
) -> TensorProgram:
    """Lower Stage B3: dual-LGP SRAM backward producing ``delta_x_fold + delta_x_scan``."""
    spec.check()
    if not isinstance(scan_algebra.accumulator, Monoid):
        raise TypeError("differentiable scan-fold requires scan_algebra.accumulator to be a Monoid")
    fold_view = spec.as_scan_fold_spec()
    ctx = TensorBuilder(spec.axes, precision_policy=precision)
    in_map = _inputs(ctx, fold_view)
    scan_prefix = cast(
        ScanExecT,
        _state_inputs_from_structure(
            ctx,
            scan_algebra.execution.structure,
            spec.scan_batch_axes,
            prefix="scan_prefix",
        ),
    )
    scan_suffix_acc = cast(
        ScanAccT,
        _state_inputs_from_structure(
            ctx,
            scan_algebra.accumulator.structure,
            spec.scan_batch_axes,
            prefix="scan_suffix_acc",
        ),
    )
    fold_acc = cast(
        FoldAccT,
        _state_inputs_from_structure(
            ctx,
            fold_algebra.accumulator.structure,
            spec.fold_batch_axes,
            prefix="fold_accumulator",
        ),
    )
    valid = ctx.domain_valid((*spec.batch_axes, spec.fold_axis, spec.scan_axis))
    s_factors = _mapped_factor(
        ctx, fold_view, scan_algebra, _invoke_map(ctx, to_scan_factor, in_map)
    )
    with trace_scope(ctx):
        lifted_s = scan_algebra.to_execution(s_factors)
        excl_s, incl_s, _ = lower_inclusive_scan(
            ctx,
            scan_algebra.execution,
            lifted_s,
            scan_axis=spec.scan_axis,
            initial=scan_prefix,
            reverse=False,
            domain_valid=valid,
        )
        scan_sem = scan_algebra.to_semantic(incl_s)
        raw_f = to_fold_factor(in_map, scan_sem)
    f_factors = _mapped_fold_factor(ctx, spec, fold_algebra, raw_f)
    with trace_scope(ctx):
        d_f = fold_algebra.finalize(f_factors, fold_acc)
    f_primal = dict(value_leaves(f_factors))
    f_cot = {
        path: ctx.where(valid, val, ctx.full(val.axes, 0.0, val.dtype))
        for path, val in value_leaves(d_f)
    }

    diff_inputs = {
        name: in_map[name]
        for name, in_spec in spec.inputs.items()
        if in_spec.differentiable
    }
    scan_sem_leaves = dict(value_leaves(scan_sem))
    wrt_fold: dict[str, TensorValue] = {
        **{f"__in__.{name}": val for name, val in diff_inputs.items()},
        **{f"__scan__.{'.'.join(path)}": val for path, val in scan_sem_leaves.items()},
    }
    fold_vjps = vjp(
        ctx,
        ((f_primal[path], f_cot[path]) for path in f_primal),
        wrt=wrt_fold,
    )
    delta_p_map = {
        ".".join(path): fold_vjps.get(
            f"__scan__.{'.'.join(path)}", ctx.zero(val.axes, val.dtype)
        )
        for path, val in scan_sem_leaves.items()
    }
    delta_p = _rebuild_from_flat_map(scan_algebra.semantic.structure, delta_p_map)

    with trace_scope(ctx):
        embedded_s = scan_algebra.embed(incl_s, delta_p)
        acc_s_id = cast(AlgebraValue, scan_algebra.accumulator.identity())
    masked_embedded_s = cast(
        ScanAccT, _mask_algebra_value(ctx, embedded_s, acc_s_id, valid)
    )
    _, suffix_incl_s, _ = lower_inclusive_scan(
        ctx,
        scan_algebra.accumulator,
        masked_embedded_s,
        scan_axis=spec.scan_axis,
        initial=scan_suffix_acc,
        reverse=True,
    )
    with trace_scope(ctx):
        if scan_algebra.finalize_context is FinalizeContext.PREFIX:
            d_s = scan_algebra.finalize(s_factors, suffix_incl_s, prefix=excl_s)
        else:
            d_s = scan_algebra.finalize(s_factors, suffix_incl_s)

    s_primal = dict(value_leaves(s_factors))
    s_cot = {
        path: ctx.where(valid, val, ctx.full(val.axes, 0.0, val.dtype))
        for path, val in value_leaves(d_s)
    }
    scan_vjps = vjp(
        ctx,
        ((s_primal[path], s_cot[path]) for path in s_primal),
        wrt=diff_inputs,
    )
    for name, in_val in diff_inputs.items():
        g_fold = fold_vjps.get(f"__in__.{name}")
        g_scan = scan_vjps.get(name)
        if g_fold is not None and g_scan is not None:
            total_grad = g_fold + g_scan
        elif g_fold is not None:
            total_grad = g_fold
        elif g_scan is not None:
            total_grad = g_scan
        else:
            total_grad = ctx.zero(in_val.axes, in_val.dtype)
        ctx.materialize(f"partial_grad_input.{name}", total_grad)
    return _finish_program(ctx, precision)


@dataclass(frozen=True)
class ScanFoldOperator[
    ScanSemT: AlgebraValue,
    ScanExecT: AlgebraValue,
    ScanAccT: AlgebraValue,
    FoldSemT: AlgebraValue,
    FoldExecT: AlgebraValue,
    FoldAccT: AlgebraValue,
    OutputT: AlgebraValue,
]:
    """A complete fused Scan-Fold definition before execution planning."""

    spec: ScanFoldSpec
    scan_algebra: FoldAlgebra[ScanSemT, ScanExecT, ScanAccT]
    fold_algebra: FoldAlgebra[FoldSemT, FoldExecT, FoldAccT]
    maps: ScanFoldMaps[ScanSemT, FoldSemT, OutputT]
    precision: PrecisionPolicy | None = None

    def __post_init__(self) -> None:
        self.spec.check()
        if not self.fold_algebra.semantic.commutative:
            raise ValueError("ScanFoldOperator requires a commutative fold_algebra")
        if self.fold_algebra.finalize_context is not FinalizeContext.NONE:
            raise ValueError("ScanFoldOperator requires a prefix-free fold_algebra")

    def lower(
        self,
        *,
        backward: bool = True,
        precision: PrecisionPolicy | None = None,
    ) -> ScanFoldProgram:
        """Symbolically lower this Scan-Fold DSL definition into schedule-independent regions."""
        effective_precision = precision or self.precision
        bound_scan, bound_fold = _bind_scan_fold_algebras(
            self.spec,
            self.scan_algebra,
            self.fold_algebra,
            self.maps.to_scan_factor,
            self.maps.to_fold_factor,
        )
        fold_view = self.spec.as_scan_fold_spec()
        scan_map_fold = program_to_region(
            compile_masked_map_fold_region(
                fold_view,
                bound_scan,
                self.maps.to_scan_factor,
                precision=effective_precision,
            )
        )
        scan_fold_inner = program_to_region(
            compile_scan_fold_inner_region(
                self.spec,
                bound_scan,
                bound_fold,
                self.maps.to_scan_factor,
                self.maps.to_fold_factor,
                output_function=self.maps.to_output,
                project=False,
                precision=effective_precision,
            )
        )
        scan_fold_inner_project = program_to_region(
            compile_scan_fold_inner_region(
                self.spec,
                bound_scan,
                bound_fold,
                self.maps.to_scan_factor,
                self.maps.to_fold_factor,
                output_function=self.maps.to_output,
                project=True,
                precision=effective_precision,
            )
        )
        fold_project_output = program_to_region(
            compile_scan_fold_project_region(
                self.spec,
                bound_scan,
                bound_fold,
                self.maps.to_scan_factor,
                self.maps.to_fold_factor,
                output_function=self.maps.to_output,
                precision=effective_precision,
            )
        )

        # Monoid identity and combine regions
        scan_exec_id = _identity_region(
            self.spec.axes, bound_scan.execution, prefix="scan_execution"
        )
        scan_exec_comb = _structure_combine_region(
            self.spec.axes,
            bound_scan.execution,
            self.spec.scan_batch_axes,
            prefix="scan_execution",
        )
        fold_exec_id = _identity_region(
            self.spec.axes, bound_fold.execution, prefix="fold_execution"
        )
        fold_exec_comb = _structure_combine_region(
            self.spec.axes,
            bound_fold.execution,
            self.spec.fold_batch_axes,
            prefix="fold_execution",
        )

        scan_acc_struct: AlgebraStructure | None = None
        fold_acc_struct: AlgebraStructure | None = None
        scan_acc_id: TensorRegion | None = None
        scan_acc_comb: TensorRegion | None = None
        embed_fold_vjp: TensorRegion | None = None
        embed_scan_fold_partials: TensorRegion | None = None
        finalize_scan_fold_vjp: TensorRegion | None = None

        if backward:
            if not isinstance(bound_scan.accumulator, Monoid):
                raise TypeError(
                    "differentiable scan-fold requires scan_algebra.accumulator to be a Monoid"
                )
            scan_acc_struct = bound_scan.accumulator.structure
            fold_acc_struct = bound_fold.accumulator.structure
            scan_acc_id = _identity_region(
                self.spec.axes, bound_scan.accumulator, prefix="scan_accumulator"
            )
            scan_acc_comb = _structure_combine_region(
                self.spec.axes,
                bound_scan.accumulator,
                self.spec.scan_batch_axes,
                prefix="scan_accumulator",
            )
            embed_fold_vjp = program_to_region(
                compile_scan_fold_embed_fold_region(
                    self.spec,
                    bound_scan,
                    bound_fold,
                    self.maps.to_scan_factor,
                    self.maps.to_fold_factor,
                    output_function=self.maps.to_output,
                    precision=effective_precision,
                )
            )
            embed_scan_fold_partials = program_to_region(
                compile_scan_fold_embed_scan_partials_region(
                    self.spec,
                    bound_scan,
                    bound_fold,
                    self.maps.to_scan_factor,
                    self.maps.to_fold_factor,
                    precision=effective_precision,
                )
            )
            finalize_scan_fold_vjp = program_to_region(
                compile_scan_fold_finalize_vjp_region(
                    self.spec,
                    bound_scan,
                    bound_fold,
                    self.maps.to_scan_factor,
                    self.maps.to_fold_factor,
                    precision=effective_precision,
                )
            )

        return ScanFoldProgram(
            spec=self.spec,
            scan_execution_structure=bound_scan.execution.structure,
            fold_execution_structure=bound_fold.execution.structure,
            scan_accumulator_structure=scan_acc_struct,
            fold_accumulator_structure=fold_acc_struct,
            scan_requires_prefix=bound_scan.finalize_context is FinalizeContext.PREFIX,
            scan_execution_identity=scan_exec_id,
            scan_execution_combine=scan_exec_comb,
            fold_execution_identity=fold_exec_id,
            fold_execution_combine=fold_exec_comb,
            scan_map_fold=scan_map_fold,
            scan_fold_inner=scan_fold_inner,
            scan_fold_inner_project=scan_fold_inner_project,
            fold_project_output=fold_project_output,
            scan_accumulator_identity=scan_acc_id,
            scan_accumulator_combine=scan_acc_comb,
            embed_fold_vjp=embed_fold_vjp,
            embed_scan_fold_partials=embed_scan_fold_partials,
            finalize_scan_fold_vjp=finalize_scan_fold_vjp,
        )


def scan_fold(
    *,
    spec: ScanFoldSpec,
    scan_algebra: FoldAlgebra[Any, Any, Any],
    fold_algebra: FoldAlgebra[Any, Any, Any],
    fold_map: Callable[..., Any],
    read: Callable[..., Any] | None = None,
    precision: PrecisionPolicy | None = None,
) -> Callable[[Callable[..., Any]], ScanFoldOperator[Any, Any, Any, Any, Any, Any, Any]]:
    """Decorator constructing a fused ScanFoldOperator around ``to_scan_factor``."""

    def decorator(
        to_scan_fn: Callable[..., Any],
    ) -> ScanFoldOperator[Any, Any, Any, Any, Any, Any, Any]:
        return ScanFoldOperator(
            spec=spec,
            scan_algebra=scan_algebra,
            fold_algebra=fold_algebra,
            maps=ScanFoldMaps(to_scan_fn, fold_map, read),
            precision=precision,
        )

    return decorator


__all__ = [
    "FoldMapFunction",
    "ScanFoldMaps",
    "ScanFoldOperator",
    "ScanFoldProgram",
    "ScanFoldSpec",
    "compile_scan_fold_embed_fold_region",
    "compile_scan_fold_embed_scan_partials_region",
    "compile_scan_fold_finalize_vjp_region",
    "compile_scan_fold_inner_region",
    "compile_scan_fold_project_region",
    "scan_fold",
]
