"""Symbolically lower logical fold specifications to tensor IR."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, cast

from cutilereduce.core.poly import Polynomial, mono
from cutilereduce.algebra import (
    AlgebraStructure,
    AlgebraValue,
    CompositeStructure,
    CompositeValue,
    FinalizeContext,
    FoldAlgebra,
    StructuredValue,
    TensorStructure,
    rebuild_like,
    value_leaves,
)
from cutilereduce.ir.autodiff import vjp
from cutilereduce.ir.core import (
    TensorBuilder,
    TensorProgram,
    TensorValue,
    trace_scope,
)
from cutilereduce.ir.precision import (
    PrecisionPolicy,
    apply_precision_policy,
)
from cutilereduce.algebra.lowering import (
    lower_fold,
    lower_fold_accumulate,
    lower_scan,
)
from cutilereduce.ir.passes import optimize_program


@dataclass(frozen=True)
class TensorSpec:
    axes: tuple[str, ...]
    dtype: str = "float32"
    requires_grad: bool | None = None

    @property
    def differentiable(self) -> bool:
        if self.requires_grad is not None:
            return self.requires_grad
        return self.dtype not in {
            "bool",
            "int8",
            "int16",
            "int32",
            "int64",
            "uint8",
            "uint16",
            "uint32",
            "uint64",
        }


@dataclass(frozen=True)
class FoldFactor[ValueT: AlgebraValue]:
    """One semantic factor and an optional whole-interaction validity mask."""

    value: ValueT
    where: TensorValue | None = None


type MapFunction[ValueT: AlgebraValue] = Callable[[Mapping[str, TensorValue]], Any]
type OutputFunction[SemanticT: AlgebraValue, OutputT: AlgebraValue] = Callable[
    [SemanticT], Any
]


@dataclass(frozen=True)
class FoldSpec:
    inputs: Mapping[str, TensorSpec]
    batch_axes: tuple[str, ...]
    fold_axes: tuple[str, ...]
    inner_axes: tuple[str, ...] | None = None

    def _inferred_inner_axes(self) -> tuple[str, ...]:
        outer = set(self.batch_axes) | set(self.fold_axes)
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
        for axis in (*self.batch_axes, *self.fold_axes, *self.resolved_inner_axes):
            if axis not in ordered:
                ordered.append(axis)
        return tuple(ordered)

    def shape_polynomial(self) -> Polynomial:
        """Return the symbolic input-element polynomial over named logical axes."""
        self.check()
        result = Polynomial.zero()
        for spec in self.inputs.values():
            result = result + mono(1, **{axis: 1 for axis in spec.axes})
        return result

    def check(self) -> None:
        if not self.fold_axes:
            raise ValueError("a fold requires at least one fold axis")
        if len(set(self.batch_axes)) != len(self.batch_axes):
            raise ValueError(f"duplicate batch axes: {self.batch_axes}")
        if len(set(self.fold_axes)) != len(self.fold_axes):
            raise ValueError(f"duplicate fold axes: {self.fold_axes}")
        overlap = set(self.batch_axes) & set(self.fold_axes)
        if overlap:
            raise ValueError(f"axes cannot be both batch and fold: {sorted(overlap)}")
        if self.inner_axes is not None:
            if len(set(self.inner_axes)) != len(self.inner_axes):
                raise ValueError(f"duplicate inner axes: {self.inner_axes}")
            inner_overlap = set(self.inner_axes) & (
                set(self.batch_axes) | set(self.fold_axes)
            )
            if inner_overlap:
                raise ValueError(
                    f"inner axes cannot overlap batch or fold axes: {sorted(inner_overlap)}"
                )
            inferred = set(self._inferred_inner_axes())
            declared = set(self.inner_axes)
            if declared != inferred:
                raise ValueError(
                    f"explicit inner_axes {sorted(declared)} do not match "
                    f"non-(batch|fold) input axes {sorted(inferred)}"
                )
        unused = {
            axis
            for axis in (*self.batch_axes, *self.fold_axes)
            if sum(axis in spec.axes for spec in self.inputs.values()) == 0
        }
        if unused:
            raise ValueError(f"unused batch or fold axes: {sorted(unused)}")
        for name, spec in self.inputs.items():
            if len(set(spec.axes)) != len(spec.axes):
                raise ValueError(f"input {name!r} has duplicate axes: {spec.axes}")


def _coerce_raw_value(
    raw: Any, structure: AlgebraStructure | None = None
) -> AlgebraValue:
    if isinstance(raw, TensorValue):
        if isinstance(structure, TensorStructure) and len(structure.fields) == 1:
            only_name = next(iter(structure.fields))
            return structure.construct({only_name: raw})
        return StructuredValue({"value": raw})
    if isinstance(raw, dict):
        if isinstance(structure, TensorStructure):
            return structure.construct(raw)
        if isinstance(structure, CompositeStructure):
            return structure.construct(
                {
                    k: _coerce_raw_value(v, structure.components.get(k))
                    for k, v in raw.items()
                }
            )
        if all(isinstance(v, TensorValue) for v in raw.values()):
            return StructuredValue(raw)
        return CompositeValue({k: _coerce_raw_value(v) for k, v in raw.items()})
    if (
        type(raw) is StructuredValue
        and isinstance(structure, TensorStructure)
        and structure.record_type is not None
    ):
        return structure.construct(raw.fields)
    if isinstance(raw, (StructuredValue, CompositeValue)):
        return raw
    raise TypeError(f"unsupported map/output return value: {type(raw)!r}")


def _invoke_map(
    ctx: TensorBuilder,
    map_function: MapFunction[Any],
    inputs: Mapping[str, TensorValue],
) -> Any:
    with trace_scope(ctx):
        return map_function(inputs)


def _bind_algebra_if_needed[
    ValueT: AlgebraValue,
    ExecutionT: AlgebraValue,
    AccumulatorT: AlgebraValue,
](
    spec: FoldSpec,
    algebra: FoldAlgebra[ValueT, ExecutionT, AccumulatorT],
    map_function: MapFunction[ValueT],
) -> FoldAlgebra[ValueT, ExecutionT, AccumulatorT]:
    if not algebra.has_unbound_axes:
        return algebra
    probe_ctx = TensorBuilder(spec.axes)
    raw = _invoke_map(probe_ctx, map_function, _inputs(probe_ctx, spec))
    raw_factor = raw.value if isinstance(raw, FoldFactor) else raw
    coerced = _coerce_raw_value(raw_factor)
    outer = set(spec.batch_axes) | set(spec.fold_axes)
    inferred: list[str] = []
    for _, leaf in value_leaves(coerced):
        for axis in leaf.axes:
            if axis not in outer and axis not in inferred:
                inferred.append(axis)
    return algebra.bind_axes(tuple(inferred))


def _inputs(ctx: TensorBuilder, spec: FoldSpec) -> dict[str, TensorValue]:
    return {
        name: ctx.input(name, input_spec.axes, input_spec.dtype)
        for name, input_spec in spec.inputs.items()
    }


def _mapped_factor[
    ValueT: AlgebraValue,
    ExecutionT: AlgebraValue,
    AccumulatorT: AlgebraValue,
](
    ctx: TensorBuilder,
    spec: FoldSpec,
    algebra: FoldAlgebra[ValueT, ExecutionT, AccumulatorT],
    mapped: Any,
) -> ValueT:
    raw_factor = mapped.value if isinstance(mapped, FoldFactor) else mapped
    factor = cast(ValueT, _coerce_raw_value(raw_factor, algebra.semantic.structure))
    semantic_valid = mapped.where if isinstance(mapped, FoldFactor) else None
    algebra.semantic.validate(factor, label="map result")
    allowed_axes = set(spec.batch_axes) | set(spec.fold_axes)
    if semantic_valid is not None:
        if semantic_valid.dtype != "bool":
            raise ValueError("factor mask must have bool dtype")
        if set(semantic_valid.axes) - allowed_axes:
            raise ValueError("factor mask may only use batch and fold axes")
    if semantic_valid is None:
        return factor
    condition = semantic_valid
    with trace_scope(ctx):
        identity = algebra.semantic.identity()
    group = len(ctx.nodes)

    def mask(value: AlgebraValue, neutral: AlgebraValue) -> AlgebraValue:
        if isinstance(value, StructuredValue):
            if not isinstance(neutral, StructuredValue):
                raise TypeError("semantic value and identity structures disagree")
            return rebuild_like(
                value,
                {
                    name: ctx.mask_identity(
                        condition, field, neutral[name], mask_group=group
                    )
                    for name, field in value.fields.items()
                },
            )
        if not isinstance(neutral, CompositeValue):
            raise TypeError("semantic value and identity structures disagree")
        return rebuild_like(
            value,
            {
                name: mask(component, neutral[name])
                for name, component in value.components.items()
            },
        )

    return cast(ValueT, mask(factor, identity))


def _mask_algebra_value(
    ctx: TensorBuilder,
    value: AlgebraValue,
    neutral: AlgebraValue,
    condition: TensorValue,
) -> AlgebraValue:
    """Select an algebra value or its neutral element over a validity domain."""
    if isinstance(value, StructuredValue):
        if not isinstance(neutral, StructuredValue):
            raise TypeError("algebra value and neutral structures disagree")
        group = len(ctx.nodes)
        return rebuild_like(
            value,
            {
                name: ctx.mask_identity(
                    condition, field, neutral[name], mask_group=group
                )
                for name, field in value.fields.items()
            },
        )
    if not isinstance(neutral, CompositeValue):
        raise TypeError("algebra value and neutral structures disagree")
    return rebuild_like(
        value,
        {
            name: _mask_algebra_value(ctx, item, neutral[name], condition)
            for name, item in value.components.items()
        },
    )


def _zero_like_value(ctx: TensorBuilder, value: AlgebraValue) -> AlgebraValue:
    if isinstance(value, StructuredValue):
        return rebuild_like(
            value,
            {
                name: ctx.full(item.axes, 0.0, item.dtype)
                for name, item in value.fields.items()
            },
        )
    return rebuild_like(
        value,
        {name: _zero_like_value(ctx, item) for name, item in value.components.items()},
    )


def _value_inputs(
    ctx: TensorBuilder,
    template: AlgebraValue,
    *,
    prefix: str,
) -> AlgebraValue:
    if isinstance(template, StructuredValue):
        return rebuild_like(
            template,
            {
                name: ctx.input(f"{prefix}.{name}", value.axes, value.dtype)
                for name, value in template.fields.items()
            },
        )
    return rebuild_like(
        template,
        {
            name: _value_inputs(ctx, component, prefix=f"{prefix}.{name}")
            for name, component in template.components.items()
        },
    )


def _apply_output[SemanticT: AlgebraValue, OutputT: AlgebraValue](
    ctx: TensorBuilder,
    semantic: SemanticT,
    output_function: OutputFunction[SemanticT, OutputT] | None,
) -> AlgebraValue:
    if output_function is None:
        return semantic
    with trace_scope(ctx):
        raw = output_function(semantic)
    return _coerce_raw_value(raw)


def _cotangent_value(
    ctx: TensorBuilder,
    primal: AlgebraValue,
    cotangents: Mapping[tuple[str, ...], TensorValue],
    prefix: tuple[str, ...] = (),
) -> AlgebraValue:
    if isinstance(primal, StructuredValue):
        return rebuild_like(
            primal,
            {
                name: cotangents[(*prefix, name)]
                if (*prefix, name) in cotangents
                else ctx.zero(value.axes, value.dtype)
                for name, value in primal.fields.items()
            },
        )
    return rebuild_like(
        primal,
        {
            name: _cotangent_value(
                ctx,
                component,
                cotangents,
                (*prefix, name),
            )
            for name, component in primal.components.items()
        },
    )


def _output_vjp[
    SemanticT: AlgebraValue,
    OutputT: AlgebraValue,
](
    ctx: TensorBuilder,
    semantic: SemanticT,
    output: AlgebraValue,
    output_cotangent: OutputT,
) -> SemanticT:
    primal_outputs = dict(value_leaves(output))
    cotangent_outputs = dict(value_leaves(output_cotangent))
    if primal_outputs.keys() != cotangent_outputs.keys():
        raise ValueError("output cotangent does not match output structure")
    semantic_leaves = dict(value_leaves(semantic))
    gradients = vjp(
        ctx,
        ((primal_outputs[path], cotangent_outputs[path]) for path in primal_outputs),
        wrt={".".join(path): value for path, value in semantic_leaves.items()},
    )
    by_path = {tuple(name.split(".")): value for name, value in gradients.items()}
    return cast(SemanticT, _cotangent_value(ctx, semantic, by_path))


def _finish_program(
    ctx: TensorBuilder, precision: PrecisionPolicy | None
) -> TensorProgram:
    return apply_precision_policy(optimize_program(ctx.finish()), precision)


def _lower_forward_values[
    SemanticT: AlgebraValue,
    ExecutionT: AlgebraValue,
    AccumulatorT: AlgebraValue,
](
    ctx: TensorBuilder,
    spec: FoldSpec,
    algebra: FoldAlgebra[SemanticT, ExecutionT, AccumulatorT],
    map_function: MapFunction[SemanticT],
    inputs: Mapping[str, TensorValue],
) -> tuple[ExecutionT, SemanticT]:
    algebra = _bind_algebra_if_needed(spec, algebra, map_function)
    factors = _mapped_factor(ctx, spec, algebra, _invoke_map(ctx, map_function, inputs))
    with trace_scope(ctx):
        lifted = algebra.to_execution(factors)
    execution = lower_fold(ctx, algebra.execution, lifted, fold_axes=spec.fold_axes)
    for path, value in value_leaves(execution):
        remaining = set(value.axes) & set(spec.fold_axes)
        if remaining:
            raise ValueError(
                f"execution field {'.'.join(path)!r} retains fold axes "
                f"{sorted(remaining)}"
            )
    with trace_scope(ctx):
        return execution, algebra.to_semantic(execution)


def compile_fold_forward[
    SemanticT: AlgebraValue,
    ExecutionT: AlgebraValue,
    AccumulatorT: AlgebraValue,
    OutputT: AlgebraValue,
](
    spec: FoldSpec,
    algebra: FoldAlgebra[SemanticT, ExecutionT, AccumulatorT],
    map_function: MapFunction[SemanticT],
    *,
    output_function: OutputFunction[SemanticT, OutputT] | None = None,
    save_for_backward: bool = True,
    precision: PrecisionPolicy | None = None,
) -> TensorProgram:
    """Lower the forward fold and its explicit saved-state boundary."""
    spec.check()
    algebra = _bind_algebra_if_needed(spec, algebra, map_function)
    ctx = TensorBuilder(spec.axes, precision_policy=precision)
    execution, semantic = _lower_forward_values(
        ctx, spec, algebra, map_function, _inputs(ctx, spec)
    )
    output = _apply_output(ctx, semantic, output_function)
    for path, value in value_leaves(output):
        ctx.materialize(".".join(path), value)
    if save_for_backward:
        for path, value in value_leaves(execution):
            ctx.materialize(f"saved_execution.{'.'.join(path)}", value)
    return _finish_program(ctx, precision)


def compile_map_fold_region[
    SemanticT: AlgebraValue,
    ExecutionT: AlgebraValue,
    AccumulatorT: AlgebraValue,
](
    spec: FoldSpec,
    algebra: FoldAlgebra[SemanticT, ExecutionT, AccumulatorT],
    map_function: MapFunction[SemanticT],
    *,
    precision: PrecisionPolicy | None = None,
) -> TensorProgram:
    """Lower ``E.fold o Phi^F o map`` for an arbitrary fold region."""
    spec.check()
    algebra = _bind_algebra_if_needed(spec, algebra, map_function)
    ctx = TensorBuilder(spec.axes, precision_policy=precision)
    factors = _mapped_factor(
        ctx, spec, algebra, _invoke_map(ctx, map_function, _inputs(ctx, spec))
    )
    with trace_scope(ctx):
        lifted = algebra.to_execution(factors)
    execution = lower_fold(
        ctx,
        algebra.execution,
        lifted,
        fold_axes=spec.fold_axes,
    )
    for path, value in value_leaves(execution):
        ctx.materialize(f"execution.{'.'.join(path)}", value)
    return _finish_program(ctx, precision)


def compile_masked_map_fold_region[
    SemanticT: AlgebraValue,
    ExecutionT: AlgebraValue,
    AccumulatorT: AlgebraValue,
](
    spec: FoldSpec,
    algebra: FoldAlgebra[SemanticT, ExecutionT, AccumulatorT],
    map_function: MapFunction[SemanticT],
    *,
    precision: PrecisionPolicy | None = None,
) -> TensorProgram:
    """Lower map-fold with validity supplied by its scheduled execution domain."""
    spec.check()
    algebra = _bind_algebra_if_needed(spec, algebra, map_function)
    ctx = TensorBuilder(spec.axes, precision_policy=precision)
    valid = ctx.domain_valid((*spec.batch_axes, *spec.fold_axes))
    factors = _mapped_factor(
        ctx, spec, algebra, _invoke_map(ctx, map_function, _inputs(ctx, spec))
    )
    with trace_scope(ctx):
        lifted = algebra.to_execution(factors)
    execution = lower_fold(
        ctx,
        algebra.execution,
        lifted,
        fold_axes=spec.fold_axes,
        domain_valid=valid,
    )
    for path, value in value_leaves(execution):
        ctx.materialize(f"execution.{'.'.join(path)}", value)
    return _finish_program(ctx, precision)


def compile_map_fold_combine_region[
    SemanticT: AlgebraValue,
    ExecutionT: AlgebraValue,
    AccumulatorT: AlgebraValue,
](
    spec: FoldSpec,
    algebra: FoldAlgebra[SemanticT, ExecutionT, AccumulatorT],
    map_function: MapFunction[SemanticT],
    *,
    precision: PrecisionPolicy | None = None,
) -> TensorProgram:
    """Lower ``combine(state, fold(Phi(map(tile))))`` as one region."""
    spec.check()
    algebra = _bind_algebra_if_needed(spec, algebra, map_function)
    ctx = TensorBuilder(spec.axes, precision_policy=precision)
    inputs = _inputs(ctx, spec)

    def state_inputs(
        structure: AlgebraStructure, prefix: tuple[str, ...] = ()
    ) -> AlgebraValue:
        name = ".".join(prefix)
        if isinstance(structure, TensorStructure):
            return structure.construct(
                {
                    field: ctx.input(
                        f"accumulator.{name + '.' if name else ''}{field}",
                        (*spec.batch_axes, *schema.inner_axes),
                        schema.dtype,
                    )
                    for field, schema in structure.fields.items()
                }
            )
        if isinstance(structure, CompositeStructure):
            return structure.construct(
                {
                    component: state_inputs(value, (*prefix, component))
                    for component, value in structure.components.items()
                }
            )
        raise TypeError("unknown algebra structure")

    initial = cast(ExecutionT, state_inputs(algebra.execution.structure))
    valid = ctx.domain_valid((*spec.batch_axes, *spec.fold_axes))
    factors = _mapped_factor(ctx, spec, algebra, _invoke_map(ctx, map_function, inputs))
    with trace_scope(ctx):
        lifted = algebra.to_execution(factors)
    result = lower_fold_accumulate(
        ctx,
        algebra.execution,
        initial,
        lifted,
        fold_axes=spec.fold_axes,
        domain_valid=valid,
    )
    algebra.execution.validate(result, label="map-fold-combine result")
    for path, value in value_leaves(result):
        if set(value.axes) & set(spec.fold_axes):
            raise ValueError(
                f"map-fold-combine result {'.'.join(path)!r} retains fold axes"
            )
        ctx.materialize(f"execution.{'.'.join(path)}", value)
    return _finish_program(ctx, precision)


def compile_project_output_region[
    SemanticT: AlgebraValue,
    ExecutionT: AlgebraValue,
    AccumulatorT: AlgebraValue,
    OutputT: AlgebraValue,
](
    spec: FoldSpec,
    algebra: FoldAlgebra[SemanticT, ExecutionT, AccumulatorT],
    map_function: MapFunction[SemanticT],
    *,
    output_function: OutputFunction[SemanticT, OutputT] | None = None,
    precision: PrecisionPolicy | None = None,
) -> TensorProgram:
    """Lower ``to_output o Psi`` from a completed execution carrier."""
    spec.check()
    algebra = _bind_algebra_if_needed(spec, algebra, map_function)
    shape_ctx = TensorBuilder(spec.axes, precision_policy=precision)
    execution_template, _ = _lower_forward_values(
        shape_ctx,
        spec,
        algebra,
        map_function,
        _inputs(shape_ctx, spec),
    )
    ctx = TensorBuilder(spec.axes, precision_policy=precision)
    execution = cast(
        ExecutionT,
        _value_inputs(ctx, execution_template, prefix="execution"),
    )
    with trace_scope(ctx):
        semantic = algebra.to_semantic(execution)
    output = _apply_output(ctx, semantic, output_function)
    for path, value in value_leaves(output):
        ctx.materialize(".".join(path), value)
    return _finish_program(ctx, precision)


def compile_fold_backward[
    SemanticT: AlgebraValue,
    ExecutionT: AlgebraValue,
    AccumulatorT: AlgebraValue,
    OutputT: AlgebraValue,
](
    spec: FoldSpec,
    algebra: FoldAlgebra[SemanticT, ExecutionT, AccumulatorT],
    map_function: MapFunction[SemanticT],
    *,
    output_function: OutputFunction[SemanticT, OutputT] | None = None,
    precision: PrecisionPolicy | None = None,
) -> TensorProgram:
    """Lower a standalone backward program for a commutative fold."""
    spec.check()
    algebra = _bind_algebra_if_needed(spec, algebra, map_function)
    if algebra.finalize_context is FinalizeContext.PREFIX:
        raise ValueError(
            "standalone fold backward cannot supply required prefix context"
        )
    shape_ctx = TensorBuilder(spec.axes, precision_policy=precision)
    execution_template, semantic_template = _lower_forward_values(
        shape_ctx,
        spec,
        algebra,
        map_function,
        _inputs(shape_ctx, spec),
    )
    output_template = _apply_output(shape_ctx, semantic_template, output_function)

    ctx = TensorBuilder(spec.axes, precision_policy=precision)
    inputs = _inputs(ctx, spec)
    execution = cast(
        ExecutionT,
        _value_inputs(ctx, execution_template, prefix="saved_execution"),
    )
    output_cotangent = cast(
        OutputT,
        _value_inputs(ctx, output_template, prefix="grad_output"),
    )
    with trace_scope(ctx):
        semantic = algebra.to_semantic(execution)
    output = _apply_output(ctx, semantic, output_function)
    semantic_cotangent = _output_vjp(ctx, semantic, output, output_cotangent)
    with trace_scope(ctx):
        accumulator = algebra.embed(execution, semantic_cotangent)

    recomputed_factors = _mapped_factor(
        ctx, spec, algebra, _invoke_map(ctx, map_function, inputs)
    )
    with trace_scope(ctx):
        local_cotangent = algebra.finalize(recomputed_factors, accumulator)
    primal_by_path = dict(value_leaves(recomputed_factors))
    cotangent_by_path = dict(value_leaves(local_cotangent))
    if primal_by_path.keys() != cotangent_by_path.keys():
        raise ValueError("finalize result does not match semantic factor structure")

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
        ctx.materialize(f"grad_input.{name}", value)
    return _finish_program(ctx, precision)


def compile_embed_region[
    SemanticT: AlgebraValue,
    ExecutionT: AlgebraValue,
    AccumulatorT: AlgebraValue,
    OutputT: AlgebraValue,
](
    spec: FoldSpec,
    algebra: FoldAlgebra[SemanticT, ExecutionT, AccumulatorT],
    map_function: MapFunction[SemanticT],
    *,
    output_function: OutputFunction[SemanticT, OutputT] | None = None,
    precision: PrecisionPolicy | None = None,
) -> TensorProgram:
    """Lower ``embed o output_function*`` as an independent region."""
    spec.check()
    algebra = _bind_algebra_if_needed(spec, algebra, map_function)
    shape_ctx = TensorBuilder(spec.axes, precision_policy=precision)
    execution_template, semantic_template = _lower_forward_values(
        shape_ctx,
        spec,
        algebra,
        map_function,
        _inputs(shape_ctx, spec),
    )
    output_template = _apply_output(shape_ctx, semantic_template, output_function)

    ctx = TensorBuilder(spec.axes, precision_policy=precision)
    execution = cast(
        ExecutionT,
        _value_inputs(ctx, execution_template, prefix="saved_execution"),
    )
    output_cotangent = cast(
        OutputT,
        _value_inputs(ctx, output_template, prefix="grad_output"),
    )
    with trace_scope(ctx):
        semantic = algebra.to_semantic(execution)
    output = _apply_output(ctx, semantic, output_function)
    semantic_cotangent = _output_vjp(ctx, semantic, output, output_cotangent)
    with trace_scope(ctx):
        accumulator = algebra.embed(execution, semantic_cotangent)
    for path, value in value_leaves(accumulator):
        ctx.materialize(f"accumulator.{'.'.join(path)}", value)
    return _finish_program(ctx, precision)


def compile_map_finalize_vjp_region[
    SemanticT: AlgebraValue,
    ExecutionT: AlgebraValue,
    AccumulatorT: AlgebraValue,
    OutputT: AlgebraValue,
](
    spec: FoldSpec,
    algebra: FoldAlgebra[SemanticT, ExecutionT, AccumulatorT],
    map_function: MapFunction[SemanticT],
    *,
    output_function: OutputFunction[SemanticT, OutputT] | None = None,
    precision: PrecisionPolicy | None = None,
) -> TensorProgram:
    """Lower ``map -> finalize -> map*`` over an arbitrary input region."""
    spec.check()
    algebra = _bind_algebra_if_needed(spec, algebra, map_function)

    shape_ctx = TensorBuilder(spec.axes, precision_policy=precision)
    execution_template, semantic_template = _lower_forward_values(
        shape_ctx,
        spec,
        algebra,
        map_function,
        _inputs(shape_ctx, spec),
    )
    output_template = _apply_output(shape_ctx, semantic_template, output_function)
    output_cotangent_template = cast(
        OutputT,
        _value_inputs(shape_ctx, output_template, prefix="unused_grad_output"),
    )
    semantic_cotangent_template = _output_vjp(
        shape_ctx,
        semantic_template,
        output_template,
        output_cotangent_template,
    )
    with trace_scope(shape_ctx):
        accumulator_template = algebra.embed(
            execution_template, semantic_cotangent_template
        )

    ctx = TensorBuilder(spec.axes, precision_policy=precision)
    inputs = _inputs(ctx, spec)
    accumulator = cast(
        AccumulatorT,
        _value_inputs(ctx, accumulator_template, prefix="accumulator"),
    )
    boundary_prefix = (
        cast(
            ExecutionT,
            _value_inputs(ctx, execution_template, prefix="prefix"),
        )
        if algebra.finalize_context is FinalizeContext.PREFIX
        else None
    )
    mapped = _invoke_map(ctx, map_function, inputs)
    valid = ctx.domain_valid((*spec.batch_axes, *spec.fold_axes))
    factors = _mapped_factor(ctx, spec, algebra, mapped)
    prefix = boundary_prefix
    updated_prefix = None
    if boundary_prefix is not None:
        if len(spec.fold_axes) != 1:
            raise ValueError(
                "prefix-dependent region lowering requires one ordered axis"
            )
        with trace_scope(ctx):
            lifted = algebra.to_execution(factors)
            identity = algebra.execution.identity()
        lifted = cast(ExecutionT, _mask_algebra_value(ctx, lifted, identity, valid))
        scan = lower_scan(
            ctx,
            algebra.execution,
            lifted,
            scan_axis=spec.fold_axes[0],
            initial=boundary_prefix,
        )
        prefix = scan.prefixes
        updated_prefix = scan.final
    with trace_scope(ctx):
        local_cotangent = algebra.finalize(factors, accumulator, prefix=prefix)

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
    if updated_prefix is not None:
        for path, value in value_leaves(updated_prefix):
            ctx.materialize(f"updated_prefix.{'.'.join(path)}", value)
    return _finish_program(ctx, precision)


__all__ = [
    "FoldFactor",
    "FoldSpec",
    "MapFunction",
    "OutputFunction",
    "TensorSpec",
    "_bind_algebra_if_needed",
    "compile_fold_backward",
    "compile_fold_forward",
    "compile_embed_region",
    "compile_map_fold_region",
    "compile_map_fold_combine_region",
    "compile_map_finalize_vjp_region",
    "compile_project_output_region",
]
