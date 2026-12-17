"""First-class differentiable scan operators and their symbolic scan programs.

Implements Section 6.2 (Efficient Scans) of theory.tex using the existing
``FoldAlgebra`` triple ``(S, E, A)`` + ``embed`` + ``finalize``:

- Forward: inclusive prefix scan ``y_t = Psi(bigodot_{k <= t}^E Phi(l_k))``
  with optional output projection ``read(y_t)``.
- Backward: LGP finalize-embed reverse suffix scan over the accumulator
  monoid ``A``: ``a_i^Sigma = bigoplus_{t >= i}^A embed(y_t^E, Delta_t)``,
  followed by ``finalize(l_i, a_i^Sigma, prefix=p_{<i}^E)``.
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
    FoldSpec,
    MapFunction,
    OutputFunction,
    TensorSpec,
    _apply_output,
    _bind_algebra_if_needed,
    _finish_program,
    _inputs,
    _invoke_map,
    _mapped_factor,
    _mask_algebra_value,
    _output_vjp,
    _value_inputs,
    compile_masked_map_fold_region,
)
from cutilereduce.compiler.operator import (
    _expect_value,
    _value_from_region_results,
    _yield_value,
)
from cutilereduce.core.poly import Polynomial, mono
from cutilereduce.ir.autodiff import vjp
from cutilereduce.ir.core import (
    TensorBuilder,
    TensorProgram,
    TensorRegion,
    TensorRegionBuilder,
    trace_scope,
)
from cutilereduce.ir.passes import program_to_region
from cutilereduce.ir.precision import PrecisionPolicy


@dataclass(frozen=True)
class ScanSpec:
    """Logical axis and input specification for a 1-axis associative scan."""

    inputs: Mapping[str, TensorSpec]
    batch_axes: tuple[str, ...]
    scan_axis: str
    inner_axes: tuple[str, ...] | None = None

    @property
    def fold_axes(self) -> tuple[str, ...]:
        """Single-element tuple matching ``FoldSpec.fold_axes`` for shared helpers."""
        return (self.scan_axis,)

    def _inferred_inner_axes(self) -> tuple[str, ...]:
        outer = set(self.batch_axes) | {self.scan_axis}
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
        for axis in (*self.batch_axes, self.scan_axis, *self.resolved_inner_axes):
            if axis not in ordered:
                ordered.append(axis)
        return tuple(ordered)

    def as_fold_spec(self) -> FoldSpec:
        return FoldSpec(
            inputs=self.inputs,
            batch_axes=self.batch_axes,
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
        if not self.scan_axis:
            raise ValueError("a scan requires a non-empty scan_axis")
        self.as_fold_spec().check()


@dataclass(frozen=True)
class ScanMaps[SemanticT: AlgebraValue, OutputT: AlgebraValue]:
    """The user-authored symbolic maps of a scan operator."""

    to_factor: MapFunction[SemanticT]
    to_output: OutputFunction[SemanticT, OutputT] | None = None


@dataclass(frozen=True)
class ScanProgram:
    """Normalized symbolic regions and laws presented to a scan planner."""

    spec: ScanSpec
    execution_structure: AlgebraStructure
    accumulator_structure: AlgebraStructure | None
    semantic_commutative: bool
    execution_commutative: bool
    accumulator_commutative: bool
    requires_prefix: bool
    execution_identity: TensorRegion
    execution_combine: TensorRegion
    map_fold: TensorRegion
    map_scan_project: TensorRegion
    project_output: TensorRegion
    accumulator_identity: TensorRegion | None = None
    accumulator_combine: TensorRegion | None = None
    embed_scan_fold: TensorRegion | None = None
    finalize_scan_vjp: TensorRegion | None = None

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


def _monoid_identity_region(
    spec: ScanSpec, monoid: Monoid[Any], *, prefix: str
) -> TensorRegion:
    ctx = TensorRegionBuilder(spec.axes)
    with trace_scope(ctx):
        _yield_value(ctx, monoid.identity(), prefix=prefix)
    return program_to_region(ctx.finish_region().as_program())


def _monoid_combine_region(
    spec: ScanSpec, monoid: Monoid[Any], template: AlgebraValue, *, prefix: str
) -> TensorRegion:
    ctx = TensorRegionBuilder(spec.axes)
    left = _expect_value(ctx, monoid.structure, template, prefix="left")
    right = _expect_value(ctx, monoid.structure, template, prefix="right")
    with trace_scope(ctx):
        _yield_value(ctx, monoid.combine(left, right), prefix=prefix)
    return program_to_region(ctx.finish_region().as_program())


def _state_inputs_from_structure(
    ctx: TensorBuilder,
    structure: AlgebraStructure,
    outer_axes: tuple[str, ...],
    *,
    prefix: str,
) -> AlgebraValue:
    if isinstance(structure, TensorStructure):
        return structure.construct(
            {
                name: ctx.input(
                    f"{prefix}.{name}",
                    (*outer_axes, *field.inner_axes),
                    field.dtype,
                )
                for name, field in structure.fields.items()
            }
        )
    if isinstance(structure, CompositeStructure):
        return structure.construct(
            {
                name: _state_inputs_from_structure(
                    ctx,
                    component,
                    outer_axes,
                    prefix=f"{prefix}.{name}",
                )
                for name, component in structure.components.items()
            }
        )
    raise TypeError(f"unsupported algebra structure: {type(structure)!r}")


def _trace_scan_output_template[
    SemanticT: AlgebraValue,
    ExecutionT: AlgebraValue,
    AccumulatorT: AlgebraValue,
    OutputT: AlgebraValue,
](
    spec: ScanSpec,
    algebra: FoldAlgebra[SemanticT, ExecutionT, AccumulatorT],
    map_function: MapFunction[SemanticT],
    *,
    output_function: OutputFunction[SemanticT, OutputT] | None = None,
    precision: PrecisionPolicy | None = None,
) -> tuple[ExecutionT, AlgebraValue]:
    """Trace one scan pass to obtain exact execution and output axis templates."""
    fold_spec = spec.as_fold_spec()
    ctx = TensorBuilder(spec.axes, precision_policy=precision)
    inputs = _inputs(ctx, fold_spec)
    factors = _mapped_factor(
        ctx, fold_spec, algebra, _invoke_map(ctx, map_function, inputs)
    )
    with trace_scope(ctx):
        lifted = algebra.to_execution(factors)
        init = cast(
            ExecutionT,
            _state_inputs_from_structure(
                ctx, algebra.execution.structure, spec.batch_axes, prefix="prefix"
            ),
        )
        _, inclusive, _ = lower_inclusive_scan(
            ctx,
            algebra.execution,
            lifted,
            scan_axis=spec.scan_axis,
            initial=init,
            reverse=False,
        )
        semantic = algebra.to_semantic(inclusive)
    output = _apply_output(ctx, semantic, output_function)
    return inclusive, output


def compile_scan_project_region[
    SemanticT: AlgebraValue,
    ExecutionT: AlgebraValue,
    AccumulatorT: AlgebraValue,
    OutputT: AlgebraValue,
](
    spec: ScanSpec,
    algebra: FoldAlgebra[SemanticT, ExecutionT, AccumulatorT],
    map_function: MapFunction[SemanticT],
    *,
    output_function: OutputFunction[SemanticT, OutputT] | None = None,
    precision: PrecisionPolicy | None = None,
) -> TensorProgram:
    """Lower ``read o Psi o inclusive_scan(prefix, Phi o map)`` for one chunk."""
    spec.check()
    fold_spec = spec.as_fold_spec()
    algebra = _bind_algebra_if_needed(fold_spec, algebra, map_function)
    ctx = TensorBuilder(spec.axes, precision_policy=precision)
    inputs = _inputs(ctx, fold_spec)
    boundary_prefix = cast(
        ExecutionT,
        _state_inputs_from_structure(
            ctx, algebra.execution.structure, spec.batch_axes, prefix="prefix"
        ),
    )
    valid = ctx.domain_valid((*spec.batch_axes, spec.scan_axis))
    factors = _mapped_factor(
        ctx, fold_spec, algebra, _invoke_map(ctx, map_function, inputs)
    )
    with trace_scope(ctx):
        lifted = algebra.to_execution(factors)
        _, inclusive, _ = lower_inclusive_scan(
            ctx,
            algebra.execution,
            lifted,
            scan_axis=spec.scan_axis,
            initial=boundary_prefix,
            reverse=False,
            domain_valid=valid,
        )
        semantic = algebra.to_semantic(inclusive)
    output = _apply_output(ctx, semantic, output_function)
    for path, value in value_leaves(output):
        ctx.materialize(".".join(path), value)
    return _finish_program(ctx, precision)


def compile_scan_standalone_project_region[
    SemanticT: AlgebraValue,
    ExecutionT: AlgebraValue,
    AccumulatorT: AlgebraValue,
    OutputT: AlgebraValue,
](
    spec: ScanSpec,
    algebra: FoldAlgebra[SemanticT, ExecutionT, AccumulatorT],
    map_function: MapFunction[SemanticT],
    *,
    output_function: OutputFunction[SemanticT, OutputT] | None = None,
    precision: PrecisionPolicy | None = None,
) -> TensorProgram:
    """Lower ``read o Psi`` on full scanned execution states retaining ``scan_axis``."""
    spec.check()
    fold_spec = spec.as_fold_spec()
    algebra = _bind_algebra_if_needed(fold_spec, algebra, map_function)
    exec_template, _ = _trace_scan_output_template(
        spec,
        algebra,
        map_function,
        output_function=output_function,
        precision=precision,
    )
    ctx = TensorBuilder(spec.axes, precision_policy=precision)
    execution = cast(
        ExecutionT, _value_inputs(ctx, exec_template, prefix="execution")
    )
    with trace_scope(ctx):
        semantic = algebra.to_semantic(execution)
    output = _apply_output(ctx, semantic, output_function)
    for path, value in value_leaves(output):
        ctx.materialize(".".join(path), value)
    return _finish_program(ctx, precision)


def compile_scan_embed_fold_region[
    SemanticT: AlgebraValue,
    ExecutionT: AlgebraValue,
    AccumulatorT: AlgebraValue,
    OutputT: AlgebraValue,
](
    spec: ScanSpec,
    algebra: FoldAlgebra[SemanticT, ExecutionT, AccumulatorT],
    map_function: MapFunction[SemanticT],
    *,
    output_function: OutputFunction[SemanticT, OutputT] | None = None,
    precision: PrecisionPolicy | None = None,
) -> TensorProgram:
    """Lower chunk-local ``fold_A(embed(y_tile, read*(grad_out)))``."""
    spec.check()
    fold_spec = spec.as_fold_spec()
    algebra = _bind_algebra_if_needed(fold_spec, algebra, map_function)
    if not isinstance(algebra.accumulator, Monoid):
        raise TypeError(
            "differentiable scan requires algebra.accumulator to be a Monoid with identity()"
        )
    _, output_template = _trace_scan_output_template(
        spec,
        algebra,
        map_function,
        output_function=output_function,
        precision=precision,
    )
    ctx = TensorBuilder(spec.axes, precision_policy=precision)
    inputs = _inputs(ctx, fold_spec)
    boundary_prefix = cast(
        ExecutionT,
        _state_inputs_from_structure(
            ctx, algebra.execution.structure, spec.batch_axes, prefix="prefix"
        ),
    )
    grad_output = cast(
        OutputT, _value_inputs(ctx, output_template, prefix="grad_output")
    )
    valid = ctx.domain_valid((*spec.batch_axes, spec.scan_axis))
    factors = _mapped_factor(
        ctx, fold_spec, algebra, _invoke_map(ctx, map_function, inputs)
    )
    with trace_scope(ctx):
        lifted = algebra.to_execution(factors)
        _, inclusive, _ = lower_inclusive_scan(
            ctx,
            algebra.execution,
            lifted,
            scan_axis=spec.scan_axis,
            initial=boundary_prefix,
            reverse=False,
            domain_valid=valid,
        )
        semantic = algebra.to_semantic(inclusive)
    output = _apply_output(ctx, semantic, output_function)
    semantic_cot = _output_vjp(ctx, semantic, output, grad_output)
    with trace_scope(ctx):
        embedded = algebra.embed(inclusive, semantic_cot)
        acc_identity = cast(AlgebraValue, algebra.accumulator.identity())
    # Critical for ragged tails: embed(y, 0) need not equal A.identity()
    # (e.g. LWS/Affine/AffineLWS produce finite log_weight instead of -inf).
    masked_embedded = cast(
        AccumulatorT, _mask_algebra_value(ctx, embedded, acc_identity, valid)
    )
    chunk_acc = lower_fold(
        ctx,
        algebra.accumulator,
        masked_embedded,
        fold_axes=(spec.scan_axis,),
    )
    for path, value in value_leaves(chunk_acc):
        ctx.materialize(f"accumulator.{'.'.join(path)}", value)
    return _finish_program(ctx, precision)


def compile_scan_finalize_vjp_region[
    SemanticT: AlgebraValue,
    ExecutionT: AlgebraValue,
    AccumulatorT: AlgebraValue,
    OutputT: AlgebraValue,
](
    spec: ScanSpec,
    algebra: FoldAlgebra[SemanticT, ExecutionT, AccumulatorT],
    map_function: MapFunction[SemanticT],
    *,
    output_function: OutputFunction[SemanticT, OutputT] | None = None,
    precision: PrecisionPolicy | None = None,
) -> TensorProgram:
    """Lower chunk-local reconstruct -> reverse suffix scan in A -> finalize -> map*."""
    spec.check()
    fold_spec = spec.as_fold_spec()
    algebra = _bind_algebra_if_needed(fold_spec, algebra, map_function)
    if not isinstance(algebra.accumulator, Monoid):
        raise TypeError(
            "differentiable scan requires algebra.accumulator to be a Monoid with identity()"
        )
    _, output_template = _trace_scan_output_template(
        spec,
        algebra,
        map_function,
        output_function=output_function,
        precision=precision,
    )
    ctx = TensorBuilder(spec.axes, precision_policy=precision)
    inputs = _inputs(ctx, fold_spec)
    boundary_prefix = cast(
        ExecutionT,
        _state_inputs_from_structure(
            ctx, algebra.execution.structure, spec.batch_axes, prefix="prefix"
        ),
    )
    boundary_suffix_acc = cast(
        AccumulatorT,
        _state_inputs_from_structure(
            ctx, algebra.accumulator.structure, spec.batch_axes, prefix="suffix_acc"
        ),
    )
    grad_output = cast(
        OutputT, _value_inputs(ctx, output_template, prefix="grad_output")
    )
    valid = ctx.domain_valid((*spec.batch_axes, spec.scan_axis))
    factors = _mapped_factor(
        ctx, fold_spec, algebra, _invoke_map(ctx, map_function, inputs)
    )
    with trace_scope(ctx):
        lifted = algebra.to_execution(factors)
        exclusive, inclusive, _ = lower_inclusive_scan(
            ctx,
            algebra.execution,
            lifted,
            scan_axis=spec.scan_axis,
            initial=boundary_prefix,
            reverse=False,
            domain_valid=valid,
        )
        semantic = algebra.to_semantic(inclusive)
    output = _apply_output(ctx, semantic, output_function)
    semantic_cot = _output_vjp(ctx, semantic, output, grad_output)
    with trace_scope(ctx):
        embedded = algebra.embed(inclusive, semantic_cot)
        acc_identity = cast(AlgebraValue, algebra.accumulator.identity())
    masked_embedded = cast(
        AccumulatorT, _mask_algebra_value(ctx, embedded, acc_identity, valid)
    )
    _, suffix_inclusive, _ = lower_inclusive_scan(
        ctx,
        algebra.accumulator,
        masked_embedded,
        scan_axis=spec.scan_axis,
        initial=boundary_suffix_acc,
        reverse=True,
    )
    with trace_scope(ctx):
        if algebra.finalize_context is FinalizeContext.PREFIX:
            local_cotangent = algebra.finalize(
                factors, suffix_inclusive, prefix=exclusive
            )
        else:
            local_cotangent = algebra.finalize(factors, suffix_inclusive)

    primal_by_path = dict(value_leaves(factors))
    cotangent_by_path = dict(value_leaves(local_cotangent))
    if primal_by_path.keys() != cotangent_by_path.keys():
        raise ValueError("finalize result does not match semantic factor structure")
    cotangent_by_path = {
        path: ctx.where(valid, value, ctx.full(value.axes, 0.0, value.dtype))
        for path, value in cotangent_by_path.items()
    }
    differentiable_inputs = {
        name: inputs[name]
        for name, input_spec in spec.inputs.items()
        if input_spec.differentiable
    }
    input_cotangents = vjp(
        ctx,
        ((primal_by_path[path], cotangent_by_path[path]) for path in primal_by_path),
        wrt=differentiable_inputs,
    )
    for name, value in input_cotangents.items():
        ctx.materialize(f"partial_grad_input.{name}", value)
    return _finish_program(ctx, precision)


@dataclass(frozen=True)
class ScanOperator[
    SemanticT: AlgebraValue,
    ExecutionT: AlgebraValue,
    AccumulatorT: AlgebraValue,
    OutputT: AlgebraValue,
]:
    """A complete observable scan definition, before execution planning."""

    spec: ScanSpec
    algebra: FoldAlgebra[SemanticT, ExecutionT, AccumulatorT]
    maps: ScanMaps[SemanticT, OutputT]
    precision: PrecisionPolicy | None = None

    def __post_init__(self) -> None:
        self.spec.check()
        if (
            self.algebra.semantic.commutative
            and self.algebra.finalize_context is FinalizeContext.PREFIX
        ):
            raise ValueError(
                "a commutative semantic monoid must have prefix-free finalize"
            )

    def lower(
        self,
        *,
        backward: bool = True,
        precision: PrecisionPolicy | None = None,
    ) -> ScanProgram:
        """Symbolically lower this scan DSL definition into schedule-independent regions."""
        effective_precision = precision or self.precision
        fold_spec = self.spec.as_fold_spec()
        bound_algebra = _bind_algebra_if_needed(
            fold_spec, self.algebra, self.maps.to_factor
        )
        map_fold = program_to_region(
            compile_masked_map_fold_region(
                fold_spec,
                bound_algebra,
                self.maps.to_factor,
                precision=effective_precision,
            )
        )
        exec_template = cast(
            ExecutionT,
            _value_from_region_results(
                map_fold, bound_algebra.execution.structure, "execution"
            ),
        )
        map_scan_project = program_to_region(
            compile_scan_project_region(
                self.spec,
                bound_algebra,
                self.maps.to_factor,
                output_function=self.maps.to_output,
                precision=effective_precision,
            )
        )
        project_output = program_to_region(
            compile_scan_standalone_project_region(
                self.spec,
                bound_algebra,
                self.maps.to_factor,
                output_function=self.maps.to_output,
                precision=effective_precision,
            )
        )
        exec_id = _monoid_identity_region(
            self.spec, bound_algebra.execution, prefix="execution"
        )
        exec_comb = _monoid_combine_region(
            self.spec, bound_algebra.execution, exec_template, prefix="execution"
        )

        acc_structure: AlgebraStructure | None = None
        acc_id: TensorRegion | None = None
        acc_comb: TensorRegion | None = None
        embed_scan_fold: TensorRegion | None = None
        finalize_scan_vjp: TensorRegion | None = None
        if backward:
            if not isinstance(bound_algebra.accumulator, Monoid):
                raise TypeError(
                    "differentiable scan requires algebra.accumulator to be a Monoid"
                )
            embed_scan_fold = program_to_region(
                compile_scan_embed_fold_region(
                    self.spec,
                    bound_algebra,
                    self.maps.to_factor,
                    output_function=self.maps.to_output,
                    precision=effective_precision,
                )
            )
            acc_template = cast(
                AccumulatorT,
                _value_from_region_results(
                    embed_scan_fold, bound_algebra.accumulator.structure, "accumulator"
                ),
            )
            acc_structure = bound_algebra.accumulator.structure
            acc_id = _monoid_identity_region(
                self.spec, bound_algebra.accumulator, prefix="accumulator"
            )
            acc_comb = _monoid_combine_region(
                self.spec,
                bound_algebra.accumulator,
                acc_template,
                prefix="accumulator",
            )
            finalize_scan_vjp = program_to_region(
                compile_scan_finalize_vjp_region(
                    self.spec,
                    bound_algebra,
                    self.maps.to_factor,
                    output_function=self.maps.to_output,
                    precision=effective_precision,
                )
            )

        return ScanProgram(
            spec=self.spec,
            execution_structure=bound_algebra.execution.structure,
            accumulator_structure=acc_structure,
            semantic_commutative=bound_algebra.semantic.commutative,
            execution_commutative=bound_algebra.execution.commutative,
            accumulator_commutative=bound_algebra.accumulator.commutative,
            requires_prefix=bound_algebra.finalize_context is FinalizeContext.PREFIX,
            execution_identity=exec_id,
            execution_combine=exec_comb,
            map_fold=map_fold,
            map_scan_project=map_scan_project,
            project_output=project_output,
            accumulator_identity=acc_id,
            accumulator_combine=acc_comb,
            embed_scan_fold=embed_scan_fold,
            finalize_scan_vjp=finalize_scan_vjp,
        )


def scan(
    *,
    spec: ScanSpec,
    algebra: FoldAlgebra[Any, Any, Any],
    read: Callable[..., Any] | None = None,
    precision: PrecisionPolicy | None = None,
) -> Callable[[Callable[..., Any]], ScanOperator[Any, Any, Any, Any]]:
    """Decorator constructing a 3-part ScanOperator from (spec, algebra, map)."""

    def decorator(map_fn: Callable[..., Any]) -> ScanOperator[Any, Any, Any, Any]:
        return ScanOperator(
            spec=spec,
            algebra=algebra,
            maps=ScanMaps(map_fn, read),
            precision=precision,
        )

    return decorator


__all__ = [
    "ScanMaps",
    "ScanOperator",
    "ScanProgram",
    "ScanSpec",
    "compile_scan_embed_fold_region",
    "compile_scan_finalize_vjp_region",
    "compile_scan_project_region",
    "compile_scan_standalone_project_region",
    "scan",
]
