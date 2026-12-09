"""C++ emission for scheduled CPU stages, loops, storage, and gradient writes."""

from __future__ import annotations

from dataclasses import dataclass, field
import itertools
import math

from cutilereduce.experimental.backends.cpu.schedule import (
    CpuExpr,
    CpuLeaf,
    CpuLoop,
    CpuScheduledPlan,
)
from cutilereduce.experimental.ir.core import TensorProgram, TensorRegion
from cutilereduce.experimental.compiler.operator import FoldProgram
from cutilereduce.experimental.planning.templates import (
    FoldTopology,
    MapFoldRegion,
)
from cutilereduce.experimental.ir.passes import (
    CompoundIntervalGuard,
    IntervalEndpoint,
    IntervalGuard,
    build_tile_mask_guard,
    program_to_region,
)
from cutilereduce.experimental.planning.scheduled import (
    CommitMode,
    LocalLifetime,
    ScheduledBackwardProgram,
)
from cutilereduce.experimental.planning.ssa import liveness, lower_backward_stage


from .regions import (
    _CPP_DTYPE,
    _align,
    _attr,
    _axes_literal,
    _cpp_name,
    _eligible_gemm_destination_results,
    _emit_region as _emit_region_raw,
    _region_index_axes,
)
from .realization import CpuRegionRealizations


@dataclass(frozen=True)
class CpuEmitContext:
    realizations: CpuRegionRealizations = field(default_factory=CpuRegionRealizations)


def _emit_region(
    name: str,
    region: TensorRegion,
    sizes: dict[str, int],
    *,
    emit_context: CpuEmitContext,
    **kwargs,
) -> str:
    kwargs["implementation"] = emit_context.realizations.realize(region)
    kwargs.setdefault("include_headers", False)
    return _emit_region_raw(name, region, sizes, **kwargs)


_CPP_GUARD_OPS = {"lt": "<", "le": "<=", "gt": ">", "ge": ">=", "eq": "==", "ne": "!="}


def _cpu_tile_mask_guard(
    region: TensorRegion,
    axis_bounds: dict[str, tuple[str, str]],
    sizes: dict[str, int],
) -> str | None:
    """Return a C++ boolean expression that is false when a tile is 100% masked out."""
    guard = build_tile_mask_guard(region)
    if guard is None:
        return None

    def render_endpoint(endpoint: IntervalEndpoint) -> str | None:
        if endpoint.axis is None:
            return str(int(endpoint.offset))
        bounds = axis_bounds.get(endpoint.axis)
        if bounds is None:
            if endpoint.axis not in sizes:
                return None
            bound = str(sizes[endpoint.axis] - 1) if endpoint.is_upper else "int64_t(0)"
        else:
            bound = bounds[1] if endpoint.is_upper else bounds[0]
        if endpoint.offset:
            return f"(({bound}) + ({int(endpoint.offset)}))"
        return bound

    def render_atomic(atom: IntervalGuard) -> str | None:
        left = render_endpoint(atom.left)
        right = render_endpoint(atom.right)
        if left is None or right is None:
            return None
        return f"(({left}) {_CPP_GUARD_OPS[atom.op]} ({right}))"

    if isinstance(guard, IntervalGuard):
        return render_atomic(guard)
    assert isinstance(guard, CompoundIntervalGuard)
    rendered = [render_atomic(term) for term in guard.terms]
    if any(item is None for item in rendered):
        return None
    joiner = " && " if guard.op == "and" else " || "
    return "(" + joiner.join(item for item in rendered if item is not None) + ")"


def _scheduled_local_sizes(
    program: ScheduledBackwardProgram,
    sizes: dict[str, int],
) -> tuple[dict[str, int], ...]:
    axes = (*program.program_axes, program.loop_axis)
    choices = []
    for axis in axes:
        remainder = axis.extent % axis.tile
        choices.append((axis.tile,) if remainder == 0 else (axis.tile, remainder))
    variants = []
    for extents in itertools.product(*choices):
        local = dict(sizes)
        for axis, extent in zip(axes, extents, strict=True):
            local[axis.axis] = extent
        if local not in variants:
            variants.append(local)
    return tuple(variants)


def _emit_scheduled_backward(
    problem: FoldProgram,
    program: ScheduledBackwardProgram,
    sizes: dict[str, int],
    *,
    nested_names: dict[int, str],
    emit_context: CpuEmitContext,
) -> tuple[list[str], str]:
    """Emit a program-local loop with tile-resident gradients and commits."""
    if not liveness(lower_backward_stage(program)):
        raise ValueError("scheduled backward must define SSA values")
    if problem.requires_prefix or program.threads_prefix:
        raise NotImplementedError(
            "scheduled CPU lowering initially supports prefix-free backward"
        )
    region = problem.map_finalize_map_vjp
    if region is None:
        raise ValueError("scheduled CPU backward requires a commutative region")
    if tuple(name for name, _ in region.arguments) != tuple(
        binding.name for binding in program.arguments
    ):
        raise ValueError("scheduled arguments do not match backward region")
    result_indices = {name: index for index, (name, _) in enumerate(region.results)}
    for gradient in program.gradients:
        if gradient.result_name not in result_indices:
            raise ValueError(f"missing scheduled result {gradient.result_name!r}")
        node = region.nodes[dict(region.results)[gradient.result_name]]
        if (
            gradient.commit_mode is CommitMode.ATOMIC_ADD_RELAXED
            and node.dtype != "float32"
        ):
            raise ValueError(
                "scheduled CPU atomic gradients initially require float32, got "
                f"{gradient.input_name!r}: {node.dtype}"
            )

    program_count = math.prod(axis.count for axis in program.program_axes)
    local_sizes = _scheduled_local_sizes(program, sizes)
    single_full_tile = (
        program.loop_programs == 1
        and program.loop_axis.count == 1
        and all(axis.count == 1 for axis in program.program_axes)
        and len(local_sizes) == 1
    )
    loop = program.loop_axis
    loop_name = _cpp_name(loop.axis)
    scheduled_axes = {axis.axis: axis for axis in (*program.program_axes, loop)}
    bwd_axis_bounds = {
        axis: (f"start_{_cpp_name(axis)}", f"(start_{_cpp_name(axis)} + size_{_cpp_name(axis)} - 1)")
        for axis in scheduled_axes
    }
    bwd_mask_guard = (
        None if single_full_tile else _cpu_tile_mask_guard(region, bwd_axis_bounds, sizes)
    )

    direct_dests: dict[str, tuple[str, str]] = {}
    direct_by_input: dict[str, str] = {}
    if not single_full_tile:
        eligible = _eligible_gemm_destination_results(
            region, emit_context.realizations.realize(region)
        )
        for gradient in program.gradients:
            if gradient.result_name not in eligible:
                continue
            g_cpp = _cpp_name(gradient.input_name)
            if gradient.lifetime is LocalLifetime.PERSISTENT and loop.count > 1:
                direct_dests[gradient.result_name] = (f"dest_{g_cpp}", "accumulate")
                direct_by_input[gradient.input_name] = "accumulate"
            elif (
                gradient.lifetime is not LocalLifetime.PERSISTENT
                and gradient.commit_mode is CommitMode.STORE
            ):
                direct_dests[gradient.result_name] = (f"dest_{g_cpp}", "store")
                direct_by_input[gradient.input_name] = "store"

    variant_names = [
        f"scheduled_backward_region_{index}" for index in range(len(local_sizes))
    ]
    variants = [
        _emit_region(
            name,
            region,
            shape,
            emit_context=emit_context,
            nested_names=nested_names,
            offset_axes=_region_index_axes(region),
            serial=(program_count > 1),
            result_destinations=direct_dests or None,
        )
        for name, shape in zip(variant_names, local_sizes, strict=True)
    ]

    parameters = ", ".join(
        f"const torch::Tensor& {_cpp_name(name)}" for name, _ in region.arguments
    )
    lines = [f"std::vector<torch::Tensor> scheduled_backward({parameters}) {{"]
    if single_full_tile:
        # One complete region already owns every returned gradient. Forward its
        # results directly instead of allocating/copying destination buffers.
        arguments = ", ".join(_cpp_name(name) for name, _ in region.arguments)
        lines.append(f"  auto partial = {variant_names[0]}({arguments});")
        results = ", ".join(f"partial[{result_indices[g.result_name]}]" for g in program.gradients)
        lines.extend((f"  return {{{results}}};", "}"))
        return variants, "\n".join(lines)
    for gradient in program.gradients:
        node = region.nodes[dict(region.results)[gradient.result_name]]
        direct_mode = direct_by_input.get(gradient.input_name)
        needs_zero = (
            gradient.commit_mode is not CommitMode.STORE
            or bwd_mask_guard is not None
            or direct_mode == "accumulate"
        )
        factory = "zeros" if needs_zero else "empty"
        lines.append(
            f"  auto grad_{_cpp_name(gradient.input_name)} = at::{factory}("
            f"{_axes_literal(gradient.axes, sizes)}, "
            f"at::TensorOptions().dtype({_CPP_DTYPE[node.dtype]}));"
        )
    lines.append("  auto run_programs = [&](int64_t begin, int64_t end) {")
    lines.append("    at::NoGradGuard no_grad;")
    lines.append(
        "    for (int64_t program_id = begin; program_id < end; ++program_id) {"
    )
    active_prog_axes = [ax for ax in program.program_axes if ax.count > 1]
    if active_prog_axes:
        lines.append("      int64_t program_remainder = program_id;")
    for axis in reversed(program.program_axes):
        name = _cpp_name(axis.axis)
        if axis.count == 1:
            lines.extend(
                (
                    f"      constexpr int64_t start_{name} = 0;",
                    f"      constexpr int64_t size_{name} = {axis.extent};",
                )
            )
        else:
            lines.extend(
                (
                    f"      const int64_t index_{name} = program_remainder % {axis.count};",
                    f"      program_remainder /= {axis.count};",
                    f"      const int64_t start_{name} = index_{name} * {axis.tile};",
                    f"      const int64_t size_{name} = std::min<int64_t>({axis.tile}, {axis.extent} - start_{name});",
                )
            )
    prog_axes_map = {ax.axis: ax for ax in program.program_axes}
    for binding in program.arguments:
        variable = _cpp_name(binding.name)
        prog_slices = [
            ax for ax in binding.sliced_axes
            if ax != loop.axis and prog_axes_map[ax].count > 1
        ]
        if prog_slices:
            lines.append(f"      auto base_{variable} = {variable};")
            for axis in prog_slices:
                dimension = binding.axes.index(axis)
                axis_name = _cpp_name(axis)
                lines.append(
                    f"      base_{variable} = base_{variable}.narrow({dimension}, "
                    f"start_{axis_name}, size_{axis_name});"
                )

    for gradient in program.gradients:
        if gradient.lifetime is not LocalLifetime.PERSISTENT:
            continue
        g_cpp = _cpp_name(gradient.input_name)
        direct_mode = direct_by_input.get(gradient.input_name)
        if direct_mode == "accumulate":
            if gradient.commit_mode is CommitMode.STORE:
                lines.append(f"      auto local_{g_cpp} = grad_{g_cpp};")
                for axis in gradient.axes:
                    if axis in prog_axes_map and prog_axes_map[axis].count > 1:
                        dimension = gradient.axes.index(axis)
                        axis_name = _cpp_name(axis)
                        lines.append(
                            f"      local_{g_cpp} = local_{g_cpp}.narrow({dimension}, "
                            f"start_{axis_name}, size_{axis_name});"
                        )
            else:
                node = region.nodes[dict(region.results)[gradient.result_name]]
                local_dims = ", ".join(
                    f"size_{_cpp_name(ax)}" if ax in prog_axes_map else str(sizes[ax])
                    for ax in gradient.axes
                )
                lines.append(
                    f"      auto local_{g_cpp} = at::zeros({{{local_dims}}}, "
                    f"at::TensorOptions().dtype({_CPP_DTYPE[node.dtype]}));"
                )
        else:
            lines.append(f"      torch::Tensor local_{g_cpp};")

    lines.extend(
        (
            f"      for (int64_t start_{loop_name} = 0; start_{loop_name} < {loop.extent}; start_{loop_name} += {loop.tile}) {{",
            f"        const int64_t size_{loop_name} = std::min<int64_t>({loop.tile}, {loop.extent} - start_{loop_name});",
        )
    )
    if bwd_mask_guard is not None:
        lines.append(f"        if (!{bwd_mask_guard}) continue;")

    arg_exprs: list[str] = []
    for binding in program.arguments:
        variable = _cpp_name(binding.name)
        has_prog_slice = any(
            ax != loop.axis and prog_axes_map[ax].count > 1
            for ax in binding.sliced_axes
        )
        base_expr = f"base_{variable}" if has_prog_slice else variable
        if loop.axis in binding.sliced_axes and loop.count > 1:
            dimension = binding.axes.index(loop.axis)
            lines.append(
                f"        auto tile_{variable} = {base_expr}.narrow({dimension}, "
                f"start_{loop_name}, size_{loop_name});"
            )
            arg_exprs.append(f"tile_{variable}")
        else:
            arg_exprs.append(base_expr)

    dest_call_args: list[str] = []
    for gradient in program.gradients:
        direct_mode = direct_by_input.get(gradient.input_name)
        if direct_mode is None:
            continue
        g_cpp = _cpp_name(gradient.input_name)
        if direct_mode == "accumulate":
            dest_call_args.append(f"local_{g_cpp}")
        elif direct_mode == "store":
            dest_var = f"destination_{g_cpp}"
            lines.append(f"        auto {dest_var} = grad_{g_cpp};")
            for axis in gradient.axes:
                if axis not in scheduled_axes:
                    continue
                if axis in prog_axes_map and prog_axes_map[axis].count == 1:
                    continue
                if axis == loop.axis and loop.count == 1:
                    continue
                dimension = gradient.axes.index(axis)
                axis_name = _cpp_name(axis)
                lines.append(
                    f"        {dest_var} = {dest_var}.narrow({dimension}, "
                    f"start_{axis_name}, size_{axis_name});"
                )
            dest_call_args.append(dest_var)

    region_index_axes = _region_index_axes(region)
    call_arg_list = list(arg_exprs)
    call_arg_list.extend(
        f"start_{_cpp_name(axis)}" if axis in scheduled_axes else "0"
        for axis in region_index_axes
    )
    call_arg_list.extend(dest_call_args)
    call_arguments = ", ".join(call_arg_list)

    def destination_lines(gradient, source: str, indent: str) -> list[str]:
        destination = f"destination_{_cpp_name(gradient.input_name)}"
        result = [
            f"{indent}auto {destination} = grad_{_cpp_name(gradient.input_name)};"
        ]
        for axis in gradient.axes:
            if axis not in scheduled_axes:
                continue
            if axis in prog_axes_map and prog_axes_map[axis].count == 1:
                continue
            if axis == loop.axis and loop.count == 1:
                continue
            dimension = gradient.axes.index(axis)
            axis_name = _cpp_name(axis)
            result.append(
                f"{indent}{destination} = {destination}.narrow({dimension}, "
                f"start_{axis_name}, size_{axis_name});"
            )
        if gradient.commit_mode is CommitMode.STORE:
            result.append(f"{indent}{destination}.copy_({source});")
        elif gradient.commit_mode is CommitMode.ATOMIC_ADD_RELAXED:
            result.append(f"{indent}atomic_add_relaxed({destination}, {source});")
        else:
            raise ValueError("scheduled write policy is unresolved")
        return result

    active_cond_axes = [
        axis for axis in scheduled_axes
        if (axis in prog_axes_map and prog_axes_map[axis].count > 1)
        or (axis == loop.axis and loop.count > 1)
    ]
    for index, (name, shape) in enumerate(zip(variant_names, local_sizes, strict=True)):
        conditions = (
            " && ".join(
                f"size_{_cpp_name(axis)} == {shape[axis]}" for axis in active_cond_axes
            )
            or "true"
        )
        keyword = "if" if index == 0 else "else if"
        lines.append(f"        {keyword} ({conditions}) {{")
        needs_partial = any(
            direct_by_input.get(g.input_name) is None for g in program.gradients
        )
        if needs_partial:
            lines.append(f"          auto partial = {name}({call_arguments});")
        else:
            lines.append(f"          (void){name}({call_arguments});")

        for gradient in program.gradients:
            if direct_by_input.get(gradient.input_name) is not None:
                continue
            result_index = result_indices[gradient.result_name]
            source = f"partial[{result_index}]"
            local = f"local_{_cpp_name(gradient.input_name)}"
            if gradient.lifetime is LocalLifetime.PERSISTENT:
                if loop.count == 1:
                    lines.append(f"          {local} = {source};")
                else:
                    lines.append(f"          if (!{local}.defined()) {local} = {source}.clone();")
                    lines.append(f"          else {local}.add_({source});")
            else:
                lines.extend(destination_lines(gradient, source, "          "))
        lines.append("        }")
    if len(local_sizes) > 1 or active_cond_axes:
        lines.append(
            '        else { TORCH_CHECK(false, "missing scheduled tile variant"); }'
        )
    lines.append("      }")
    for gradient in program.gradients:
        if gradient.lifetime is not LocalLifetime.PERSISTENT:
            continue
        direct_mode = direct_by_input.get(gradient.input_name)
        if direct_mode == "accumulate":
            if gradient.commit_mode is CommitMode.ATOMIC_ADD_RELAXED:
                local = f"local_{_cpp_name(gradient.input_name)}"
                lines.extend(destination_lines(gradient, local, "      "))
            continue
        local = f"local_{_cpp_name(gradient.input_name)}"
        if bwd_mask_guard is not None:
            lines.append(f"      if ({local}.defined()) {{")
            lines.extend(destination_lines(gradient, local, "        "))
            lines.append("      }")
        else:
            lines.extend(destination_lines(gradient, local, "      "))
    lines.extend(("    }", "  };"))
    if program_count == 1:
        # A serial owner can still use intra-op parallelism inside its GEMMs
        # and fused regions. parallel_for's serial fallback installs a guard.
        lines.append("  run_programs(0, 1);")
    else:
        lines.append(f"  at::parallel_for(0, {program_count}, 1, run_programs);")
    results = ", ".join(
        f"grad_{_cpp_name(gradient.input_name)}" for gradient in program.gradients
    )
    lines.extend((f"  return {{{results}}};", "}"))
    return variants, "\n".join(lines)


@dataclass(frozen=True)
class _ForwardScheduleUsage:
    uses_leaf_map: bool
    uses_accumulate: bool
    uses_initial_state: bool
    uses_raw_identity: bool
    uses_combine_carriers: bool
    uses_combine_many: bool
    uses_parallel_fold: bool

    @property
    def uses_identity_region(self) -> bool:
        return self.uses_initial_state or self.uses_raw_identity

    @property
    def uses_combine_region(self) -> bool:
        return self.uses_combine_carriers or self.uses_combine_many


def _analyze_forward_schedule_usage(
    scheduled: CpuScheduledPlan,
    *,
    has_tile_mask: bool = False,
) -> _ForwardScheduleUsage:
    uses_leaf_map = False
    uses_accumulate = False
    uses_initial_state = False
    uses_raw_identity = False
    uses_combine_carriers = False
    uses_combine_many = False
    uses_parallel_fold = False

    def visit(expr: CpuExpr) -> None:
        nonlocal uses_leaf_map, uses_accumulate, uses_initial_state
        nonlocal uses_combine_carriers, uses_combine_many, uses_parallel_fold
        if isinstance(expr, CpuLeaf):
            uses_leaf_map = True
        elif isinstance(expr, CpuLoop) and expr.operation == "carrier_fold":
            if expr.iteration.loop.value == "parallel" and expr.iteration.count > 1:
                uses_parallel_fold = True
            if (
                expr.iteration.loop.value != "parallel"
                and expr.topology is FoldTopology.ONLINE
            ):
                if isinstance(expr.body, CpuLeaf):
                    if expr.iteration.count <= 1:
                        uses_leaf_map = True
                        if has_tile_mask:
                            uses_initial_state = True
                    elif has_tile_mask:
                        uses_initial_state = True
                        uses_accumulate = True
                    else:
                        uses_leaf_map = True
                        uses_accumulate = True
                else:
                    if expr.iteration.count <= 1 and not has_tile_mask:
                        visit(expr.body)
                    elif has_tile_mask:
                        uses_initial_state = True
                        uses_combine_carriers = True
                        visit(expr.body)
                    else:
                        uses_combine_carriers = True
                        visit(expr.body)
            else:
                uses_combine_many = True
                uses_combine_carriers = True
                visit(expr.body)

    root = scheduled.forward[0].bindings[0].expression
    if isinstance(root, CpuLoop) and root.operation == "map":
        if root.iteration.loop.value == "parallel" and root.iteration.count > 1:
            uses_parallel_fold = True
        visit(root.body)
        uses_combine_many = True
        uses_combine_carriers = True
        combine_expression = scheduled.forward[1].bindings[0].expression
        if (
            isinstance(combine_expression, CpuLoop)
            and combine_expression.operation == "exclusive_scan"
        ):
            uses_raw_identity = True
    else:
        visit(root)
    if has_tile_mask and uses_leaf_map:
        uses_initial_state = True
    return _ForwardScheduleUsage(
        uses_leaf_map=uses_leaf_map,
        uses_accumulate=uses_accumulate,
        uses_initial_state=uses_initial_state,
        uses_raw_identity=uses_raw_identity,
        uses_combine_carriers=uses_combine_carriers,
        uses_combine_many=uses_combine_many,
        uses_parallel_fold=uses_parallel_fold,
    )


def _emit_scheduled_forward_tile(
    problem: FoldProgram,
    scheduled: CpuScheduledPlan,
    sizes: dict[str, int],
    extents: tuple[int, ...],
    *,
    usage: _ForwardScheduleUsage,
    nested_names: dict[int, str],
    emit_context: CpuEmitContext,
    function_name: str,
    name_suffix: str,
    map_fold_name: str,
    combine_name: str,
    identity_name: str,
    project_name: str,
    serial: bool = False,
) -> tuple[list[str], str, int]:
    """Emit the scheduled fold for one independently owned output tile."""
    fold_axis = problem.spec.fold_axes[0]
    full_extent = sizes[fold_axis]
    variants = []
    variant_names = {}
    if usage.uses_leaf_map:
        for extent in extents:
            if extent == full_extent:
                variant_names[extent] = map_fold_name
                continue
            local_sizes = dict(sizes)
            local_sizes[fold_axis] = extent
            name = f"scheduled_map_fold_{extent}_{name_suffix}"
            variant_names[extent] = name
            variants.append(
                _emit_region(
                    name,
                    problem.map_fold,
                    local_sizes,
                    emit_context=emit_context,
                    nested_names=nested_names,
                    offset_axes=_region_index_axes(problem.map_fold),
                    serial=serial,
                )
            )

    accumulate_names = {}
    if usage.uses_accumulate:
        for extent in extents:
            local_sizes = dict(sizes)
            local_sizes[fold_axis] = extent
            name = f"scheduled_map_fold_combine_{extent}_{name_suffix}"
            accumulate_names[extent] = name
            variants.append(
                _emit_region(
                    name,
                    problem.map_fold_combine,
                    local_sizes,
                    emit_context=emit_context,
                    nested_names=nested_names,
                    offset_axes=_region_index_axes(problem.map_fold_combine),
                    serial=serial,
                )
            )

    owner_axes = problem.spec.batch_axes
    driver_index_axes = tuple(
        dict.fromkeys(
            axis
            for axis in (
                *_region_index_axes(problem.map_fold),
                *_region_index_axes(problem.map_fold_combine),
                *_region_index_axes(problem.project_output),
            )
            if axis in owner_axes
        )
    )
    param_list = [
        f"const torch::Tensor& {_cpp_name(name)}" for name in problem.spec.inputs
    ]
    param_list.extend(
        f"int64_t offset_{_cpp_name(axis)} = 0" for axis in driver_index_axes
    )
    parameters = ", ".join(param_list)
    lines = [f"std::vector<torch::Tensor> {function_name}({parameters}) {{"]
    input_indices = {name: index for index, name in enumerate(problem.spec.inputs)}
    carrier_indices = {
        name: index for index, (name, _) in enumerate(problem.map_fold.results)
    }
    carrier_nodes = {
        name: problem.map_fold.nodes[node_id]
        for name, node_id in problem.map_fold.results
    }
    fwd_bounds = {fold_axis: ("start", "(start + extent - 1)")}
    for axis in driver_index_axes:
        ax_name = _cpp_name(axis)
        fwd_bounds[axis] = (f"offset_{ax_name}", f"(offset_{ax_name} + {sizes[axis]} - 1)")
    map_guard = _cpu_tile_mask_guard(problem.map_fold, fwd_bounds, sizes)
    acc_guard = _cpu_tile_mask_guard(problem.map_fold_combine, fwd_bounds, sizes)

    if usage.uses_initial_state:
        identity_indices = {
            name: index
            for index, (name, _) in enumerate(problem.execution_identity.results)
        }
        identity_nodes = dict(problem.execution_identity.results)
        identity_parts = []
        for name, node_id in problem.map_fold.results:
            carrier = problem.map_fold.nodes[node_id]
            identity_node = problem.execution_identity.nodes[identity_nodes[name]]
            aligned = _align(
                f"identity[{identity_indices[name]}]", identity_node.axes, carrier.axes
            )
            identity_parts.append(
                f"({aligned}).expand({_axes_literal(carrier.axes, sizes)})"
            )
        identity_values = ", ".join(identity_parts)
        lines.extend(
            (
                "  auto initial_state = [&]() -> std::vector<torch::Tensor> {",
                f"    auto identity = {identity_name}();",
                f"    return {{{identity_values}}};",
                "  };",
            )
        )

    if usage.uses_leaf_map:
        lines.append(
            "  auto run_map_fold = [&](int64_t start, int64_t extent) "
            "-> std::vector<torch::Tensor> {"
        )
        if map_guard is not None and usage.uses_initial_state:
            lines.append(f"    if (!{map_guard}) return initial_state();")
        for index, (name, spec) in enumerate(problem.spec.inputs.items()):
            variable = _cpp_name(name)
            if fold_axis in spec.axes:
                dimension = spec.axes.index(fold_axis)
                lines.append(
                    f"    auto sliced_{index} = {variable}.narrow({dimension}, start, extent).contiguous();"
                )
            else:
                lines.append(f"    const auto& sliced_{index} = {variable};")
        map_arguments = []
        for name, _ in problem.map_fold.arguments:
            if name not in input_indices:
                raise ValueError(f"map_fold argument {name!r} is not an operator input")
            map_arguments.append(f"sliced_{input_indices[name]}")
        for axis in _region_index_axes(problem.map_fold):
            if axis == fold_axis:
                map_arguments.append("start")
            elif axis in driver_index_axes:
                map_arguments.append(f"offset_{_cpp_name(axis)}")
            else:
                map_arguments.append("0")
        for extent in extents:
            lines.append(
                f"    if (extent == {extent}) return {variant_names[extent]}("
                f"{', '.join(map_arguments)});"
            )
        lines.extend(
            (
                '    TORCH_CHECK(false, "missing scheduled map-fold tile variant");',
                "  };",
            )
        )

    if usage.uses_accumulate:
        lines.append(
            "  auto run_map_fold_combine = [&](int64_t start, int64_t extent, "
            "const std::vector<torch::Tensor>& state) -> std::vector<torch::Tensor> {"
        )
        if acc_guard is not None:
            lines.append(f"    if (!{acc_guard}) return state;")
        for index, (name, spec) in enumerate(problem.spec.inputs.items()):
            variable = _cpp_name(name)
            if fold_axis in spec.axes:
                lines.append(
                    f"    auto sliced_{index} = {variable}.narrow("
                    f"{spec.axes.index(fold_axis)}, start, extent).contiguous();"
                )
            else:
                lines.append(f"    const auto& sliced_{index} = {variable};")
        accumulate_arguments = []
        for name, node_id in problem.map_fold_combine.arguments:
            target_axes = problem.map_fold_combine.nodes[node_id].axes
            if name in input_indices:
                accumulate_arguments.append(
                    _align(
                        f"sliced_{input_indices[name]}",
                        problem.spec.inputs[name].axes,
                        target_axes,
                    )
                )
            elif name.startswith("accumulator."):
                result_name = "execution." + name.removeprefix("accumulator.")
                accumulate_arguments.append(
                    _align(
                        f"state[{carrier_indices[result_name]}]",
                        carrier_nodes[result_name].axes,
                        target_axes,
                    )
                )
            else:
                raise ValueError(f"unrecognized map_fold_combine argument {name!r}")
        for axis in _region_index_axes(problem.map_fold_combine):
            if axis == fold_axis:
                accumulate_arguments.append("start")
            elif axis in driver_index_axes:
                accumulate_arguments.append(f"offset_{_cpp_name(axis)}")
            else:
                accumulate_arguments.append("0")
        accumulate_indices = {
            name: index for index, (name, _) in enumerate(problem.map_fold_combine.results)
        }
        accumulate_nodes = dict(problem.map_fold_combine.results)
        reordered = ", ".join(
            _align(
                f"result[{accumulate_indices[name]}]",
                problem.map_fold_combine.nodes[accumulate_nodes[name]].axes,
                carrier_nodes[name].axes,
            )
            for name in carrier_indices
        )
        for extent in extents:
            lines.extend(
                (
                    f"    if (extent == {extent}) {{",
                    f"      auto result = {accumulate_names[extent]}({', '.join(accumulate_arguments)});",
                    f"      return {{{reordered}}};",
                    "    }",
                )
            )
        lines.extend(
            ('    TORCH_CHECK(false, "missing scheduled accumulate tile variant");', "  };")
        )
    if usage.uses_combine_carriers:
        combine_arguments = []
        for name, node_id in problem.execution_combine.arguments:
            side, suffix = name.split(".", 1)
            result_name = f"execution.{suffix}"
            if result_name not in carrier_indices or side not in {"left", "right"}:
                raise ValueError(
                    "execution_combine arguments do not match map_fold results"
                )
            combine_arguments.append(
                _align(
                    f"{side}[{carrier_indices[result_name]}]",
                    carrier_nodes[result_name].axes,
                    problem.execution_combine.nodes[node_id].axes,
                )
            )
        combine_indices = {
            name: index for index, (name, _) in enumerate(problem.execution_combine.results)
        }
        combine_nodes = dict(problem.execution_combine.results)
        combined_values = ", ".join(
            _align(
                f"result[{combine_indices[name]}]",
                problem.execution_combine.nodes[combine_nodes[name]].axes,
                carrier_nodes[name].axes,
            )
            for name in carrier_indices
        )
        lines.extend(
            (
                "  auto combine_carriers = [&](const std::vector<torch::Tensor>& left,",
                "                              const std::vector<torch::Tensor>& right) -> std::vector<torch::Tensor> {",
                f"    auto result = {combine_name}({', '.join(combine_arguments)});",
                f"    return {{{combined_values}}};",
                "  };",
            )
        )
    if usage.uses_combine_many:
        lines.extend(
            (
                "  auto combine_many = [&](std::vector<std::vector<torch::Tensor>> values, bool tree) {",
                '    TORCH_CHECK(!values.empty(), "scheduled fold produced no carriers");',
                "    if (!tree) {",
                "      auto state = std::move(values[0]);",
                "      for (size_t i = 1; i < values.size(); ++i)",
                "        state = combine_carriers(state, values[i]);",
                "      return state;",
                "    }",
                "    while (values.size() > 1) {",
                "      std::vector<std::vector<torch::Tensor>> next;",
                "      next.reserve((values.size() + 1) / 2);",
                "      for (size_t i = 0; i < values.size(); i += 2) {",
                "        if (i + 1 == values.size()) next.push_back(std::move(values[i]));",
                "        else next.push_back(combine_carriers(values[i], values[i + 1]));",
                "      }",
                "      values = std::move(next);",
                "    }",
                "    return std::move(values[0]);",
                "  };",
            )
        )

    lambda_names: dict[int, str] = {}
    lambda_definitions: list[str] = []

    def emit_expression(expression: CpuExpr) -> str:
        key = id(expression)
        if key in lambda_names:
            return lambda_names[key]
        name = f"eval_carrier_{len(lambda_names)}"
        lambda_names[key] = name
        if isinstance(expression, CpuLeaf):
            if not isinstance(expression.expression, MapFoldRegion):
                raise TypeError("scheduled forward carrier leaf must call map_fold")
            body = ["    return run_map_fold(start, extent);"]
        elif isinstance(expression, CpuLoop) and expression.operation == "carrier_fold":
            if (
                expression.iteration.loop.value != "parallel"
                and expression.topology is FoldTopology.ONLINE
            ):
                grain = expression.iteration.grain
                has_mask = (map_guard is not None) or (acc_guard is not None)
                if isinstance(expression.body, CpuLeaf):
                    if not isinstance(expression.body.expression, MapFoldRegion):
                        raise TypeError("online fold leaf must call map_fold")
                    if expression.iteration.count <= 1:
                        body = ["    return run_map_fold(start, extent);"]
                    elif has_mask:
                        body = [
                            "    auto state = initial_state();",
                            f"    for (int64_t offset = 0; offset < extent; offset += {grain}) {{",
                            f"      const int64_t local = std::min<int64_t>({grain}, extent - offset);",
                            "      state = run_map_fold_combine(start + offset, local, state);",
                            "    }",
                            "    return state;",
                        ]
                    else:
                        body = [
                            f"    const int64_t first_local = std::min<int64_t>({grain}, extent);",
                            "    auto state = run_map_fold(start, first_local);",
                            f"    for (int64_t offset = {grain}; offset < extent; offset += {grain}) {{",
                            f"      const int64_t local = std::min<int64_t>({grain}, extent - offset);",
                            "      state = run_map_fold_combine(start + offset, local, state);",
                            "    }",
                            "    return state;",
                        ]
                else:
                    child = emit_expression(expression.body)
                    if expression.iteration.count <= 1 and not has_mask:
                        body = [f"    return {child}(start, extent);"]
                    elif has_mask:
                        body = [
                            "    auto state = initial_state();",
                            f"    for (int64_t offset = 0; offset < extent; offset += {grain}) {{",
                            f"      const int64_t local = std::min<int64_t>({grain}, extent - offset);",
                            f"      state = combine_carriers(state, {child}(start + offset, local));",
                            "    }",
                            "    return state;",
                        ]
                    else:
                        body = [
                            f"    const int64_t first_local = std::min<int64_t>({grain}, extent);",
                            f"    auto state = {child}(start, first_local);",
                            f"    for (int64_t offset = {grain}; offset < extent; offset += {grain}) {{",
                            f"      const int64_t local = std::min<int64_t>({grain}, extent - offset);",
                            f"      state = combine_carriers(state, {child}(start + offset, local));",
                            "    }",
                            "    return state;",
                        ]
                definition = [
                    f"  std::function<std::vector<torch::Tensor>(int64_t, int64_t)> {name};",
                    f"  {name} = [&](int64_t start, int64_t extent) {{",
                    *body,
                    "  };",
                ]
                lambda_definitions.extend(definition)
                return name
            child = emit_expression(expression.body)
            grain = expression.iteration.grain
            tree = "true" if expression.topology is FoldTopology.TREE else "false"
            body = [
                f"    const int64_t count = (extent + {grain} - 1) / {grain};",
                f"    if (count == 1) return {child}(start, extent);",
                "    std::vector<std::vector<torch::Tensor>> values(count);",
            ]
            loop_body = [
                f"const int64_t offset = index * {grain};",
                f"const int64_t local = std::min<int64_t>({grain}, extent - offset);",
                f"values[index] = {child}(start + offset, local);",
            ]
            if expression.iteration.loop.value == "parallel":
                body.extend(
                    [
                        "    at::parallel_for(0, count, 1, [&](int64_t begin, int64_t end) {",
                        "      at::NoGradGuard no_grad;",
                        "      for (int64_t index = begin; index < end; ++index) {",
                        *(f"        {line}" for line in loop_body),
                        "      }",
                        "    });",
                    ]
                )
            else:
                body.extend(
                    [
                        "    for (int64_t index = 0; index < count; ++index) {",
                        *(f"      {line}" for line in loop_body),
                        "    }",
                    ]
                )
            body.append(f"    return combine_many(std::move(values), {tree});")
        else:
            raise TypeError("unsupported scheduled forward carrier expression")
        definition = [
            f"  std::function<std::vector<torch::Tensor>(int64_t, int64_t)> {name};",
            f"  {name} = [&](int64_t start, int64_t extent) {{",
            *body,
            "  };",
        ]
        lambda_definitions.extend(definition)
        return name

    root = scheduled.forward[0].bindings[0].expression
    prefix_count = 0
    if isinstance(root, CpuLoop) and root.operation == "map":
        child = emit_expression(root.body)
        grain = root.iteration.grain
        lines.extend(lambda_definitions)
        lines.extend(
            (
                f"  const int64_t partition_count = ({full_extent} + {grain} - 1) / {grain};",
                "  std::vector<std::vector<torch::Tensor>> partials(partition_count);",
            )
        )
        map_body = [
            f"const int64_t start = index * {grain};",
            f"const int64_t extent = std::min<int64_t>({grain}, {full_extent} - start);",
            f"partials[index] = {child}(start, extent);",
        ]
        if root.iteration.loop.value == "parallel":
            lines.extend(
                (
                    "  at::parallel_for(0, partition_count, 1, [&](int64_t begin, int64_t end) {",
                    "    at::NoGradGuard no_grad;",
                    "    for (int64_t index = begin; index < end; ++index) {",
                    *(f"      {line}" for line in map_body),
                    "    }",
                    "  });",
                )
            )
        else:
            lines.extend(
                (
                    "  for (int64_t index = 0; index < partition_count; ++index) {",
                    *(f"    {line}" for line in map_body),
                    "  }",
                )
            )
        combine_expression = scheduled.forward[1].bindings[0].expression
        if (
            isinstance(combine_expression, CpuLoop)
            and combine_expression.operation == "exclusive_scan"
        ):
            prefix_count = root.iteration.count
            if problem.execution_identity.arguments:
                raise ValueError("execution identity must not take arguments")
            lines.extend(
                (
                    f"  auto identity = {identity_name}();",
                    "  std::vector<std::vector<torch::Tensor>> prefixes;",
                    "  prefixes.reserve(partials.size());",
                    "  std::vector<torch::Tensor> prefix_state;",
                    "  prefix_state.reserve(identity.size());",
                    "  for (size_t i = 0; i < identity.size(); ++i) {",
                    "    std::vector<int64_t> shape(partials[0][i].dim() - identity[i].dim(), 1);",
                    "    shape.insert(shape.end(), identity[i].sizes().begin(), identity[i].sizes().end());",
                    "    prefix_state.push_back(identity[i].reshape(shape).expand_as(partials[0][i]).clone());",
                    "  }",
                    "  for (const auto& partial : partials) {",
                    "    prefixes.push_back(prefix_state);",
                    "    prefix_state = combine_carriers(prefix_state, partial);",
                    "  }",
                )
            )
        topology = (
            combine_expression.topology
            if isinstance(combine_expression, CpuLoop)
            and combine_expression.topology is not None
            else FoldTopology.ONLINE
        )
        tree = "true" if topology is FoldTopology.TREE else "false"
        lines.append(f"  auto execution = combine_many(partials, {tree});")
    else:
        evaluator = emit_expression(root)
        lines.extend(lambda_definitions)
        lines.append(f"  auto execution = {evaluator}(0, {full_extent});")

    project_arguments = []
    for name, node_id in problem.project_output.arguments:
        candidate = name.replace("saved_execution.", "execution.")
        if candidate not in carrier_indices:
            raise ValueError("project_output arguments do not match the carrier")
        project_arguments.append(
            _align(
                f"execution[{carrier_indices[candidate]}]",
                carrier_nodes[candidate].axes,
                problem.project_output.nodes[node_id].axes,
            )
        )
    for axis in _region_index_axes(problem.project_output):
        project_arguments.append(
            f"offset_{_cpp_name(axis)}" if axis in driver_index_axes else "0"
        )
    lines.append(f"  auto outputs = {project_name}({', '.join(project_arguments)});")
    lines.extend(
        (
            "  std::vector<torch::Tensor> result;",
            "  result.insert(result.end(), outputs.begin(), outputs.end());",
            "  result.insert(result.end(), execution.begin(), execution.end());",
        )
    )
    if prefix_count:
        lines.extend(
            (
                "  for (const auto& prefix : prefixes)",
                "    result.insert(result.end(), prefix.begin(), prefix.end());",
            )
        )
    lines.extend(("  return result;", "}"))
    return variants, "\n".join(lines), prefix_count


def _emit_scheduled_forward(
    problem: FoldProgram,
    scheduled: CpuScheduledPlan,
    sizes: dict[str, int],
    extents: tuple[int, ...],
    *,
    nested_names: dict[int, str],
    emit_context: CpuEmitContext,
) -> tuple[list[str], str]:
    """Tile all forward batch axes and emit one native owner-program grid."""
    owner_axes = problem.spec.batch_axes
    stage_tiles = dict(scheduled.forward[0].tile_sizes)
    tile_sizes = {
        axis: min(sizes[axis], stage_tiles.get(axis, sizes[axis]))
        for axis in owner_axes
    }
    extent_choices = []
    for axis in owner_axes:
        tile = tile_sizes[axis]
        remainder = sizes[axis] % tile
        extent_choices.append((tile,) if remainder == 0 else (tile, remainder))
    owner_shapes = tuple(itertools.product(*extent_choices)) if owner_axes else ((),)

    has_tile_mask = (
        build_tile_mask_guard(problem.map_fold) is not None
        or build_tile_mask_guard(problem.map_fold_combine) is not None
    )
    usage = _analyze_forward_schedule_usage(scheduled, has_tile_mask=has_tile_mask)
    fold_axis = problem.spec.fold_axes[0]
    owner_count = math.prod(
        math.ceil(sizes[axis] / tile_sizes[axis]) for axis in owner_axes
    )
    serial_regions = (owner_count > 1) or usage.uses_parallel_fold
    functions: list[str] = []
    tile_functions: dict[tuple[int, ...], str] = {}
    prefix_count: int | None = None
    for shape_index, shape in enumerate(owner_shapes):
        local_sizes = dict(sizes)
        local_sizes.update(zip(owner_axes, shape, strict=True))
        suffix = f"owner_{shape_index}"
        names = {
            "map": f"map_fold_{suffix}",
            "combine": f"execution_combine_{suffix}",
            "identity": f"execution_identity_{suffix}",
            "project": f"project_output_{suffix}",
            "driver": f"scheduled_forward_{suffix}",
        }
        owner_regions: list[tuple[str, TensorRegion]] = []
        if usage.uses_leaf_map and local_sizes[fold_axis] in extents:
            owner_regions.append(("map", problem.map_fold))
        if usage.uses_combine_region:
            owner_regions.append(("combine", problem.execution_combine))
        if usage.uses_identity_region:
            owner_regions.append(("identity", problem.execution_identity))
        owner_regions.append(("project", problem.project_output))
        functions.extend(
            _emit_region(
                names[key],
                region,
                local_sizes,
                emit_context=emit_context,
                nested_names=nested_names,
                offset_axes=_region_index_axes(region),
                serial=serial_regions,
            )
            for key, region in owner_regions
        )
        variants, driver, local_prefix_count = _emit_scheduled_forward_tile(
            problem,
            scheduled,
            local_sizes,
            extents,
            usage=usage,
            nested_names=nested_names,
            emit_context=emit_context,
            function_name=names["driver"],
            name_suffix=suffix,
            map_fold_name=names["map"],
            combine_name=names["combine"],
            identity_name=names["identity"],
            project_name=names["project"],
            serial=serial_regions,
        )
        functions.extend((*variants, driver))
        tile_functions[shape] = names["driver"]
        if prefix_count is None:
            prefix_count = local_prefix_count
        elif prefix_count != local_prefix_count:
            raise ValueError("owner-tile variants disagree on prefix count")
    prefix_count = prefix_count or 0

    parameters = ", ".join(
        f"const torch::Tensor& {_cpp_name(name)}" for name in problem.spec.inputs
    )
    lines = [f"std::vector<torch::Tensor> scheduled_forward({parameters}) {{"]
    if all(tile_sizes[axis] == sizes[axis] for axis in owner_axes):
        arguments = ", ".join(_cpp_name(name) for name in problem.spec.inputs)
        lines.extend((f"  return {tile_functions[owner_shapes[0]]}({arguments});", "}"))
        return functions, "\n".join(lines)
    output_nodes = [
        problem.project_output.nodes[node_id]
        for _, node_id in problem.project_output.results
    ]
    carrier_nodes = [
        problem.map_fold.nodes[node_id] for _, node_id in problem.map_fold.results
    ]
    for index, node in enumerate(output_nodes):
        lines.append(
            f"  auto output_{index} = at::empty({_axes_literal(node.axes, sizes)}, "
            f"at::TensorOptions().dtype({_CPP_DTYPE[node.dtype]}));"
        )
    for index, node in enumerate(carrier_nodes):
        lines.append(
            f"  auto carrier_{index} = at::empty({_axes_literal(node.axes, sizes)}, "
            f"at::TensorOptions().dtype({_CPP_DTYPE[node.dtype]}));"
        )
    for prefix in range(prefix_count):
        for index, node in enumerate(carrier_nodes):
            lines.append(
                f"  auto prefix_{prefix}_{index} = at::empty("
                f"{_axes_literal(node.axes, sizes)}, "
                f"at::TensorOptions().dtype({_CPP_DTYPE[node.dtype]}));"
            )
    owner_count = math.prod(
        math.ceil(sizes[axis] / tile_sizes[axis]) for axis in owner_axes
    )
    lines.extend(
        (
            f"  at::parallel_for(0, {owner_count}, 1, [&](int64_t begin, int64_t end) {{",
            "    at::NoGradGuard no_grad;",
            "    for (int64_t owner = begin; owner < end; ++owner) {",
            "      int64_t owner_remainder = owner;",
        )
    )
    for axis in reversed(owner_axes):
        axis_name = _cpp_name(axis)
        count = math.ceil(sizes[axis] / tile_sizes[axis])
        lines.extend(
            (
                f"      const int64_t tile_index_{axis_name} = owner_remainder % {count};",
                f"      owner_remainder /= {count};",
                f"      const int64_t start_{axis_name} = tile_index_{axis_name} * {tile_sizes[axis]};",
                f"      const int64_t extent_{axis_name} = std::min<int64_t>({tile_sizes[axis]}, {sizes[axis]} - start_{axis_name});",
            )
        )
    input_arguments = []
    for input_index, (input_name, spec) in enumerate(problem.spec.inputs.items()):
        variable = _cpp_name(input_name)
        sliced_owner = [axis for axis in owner_axes if axis in spec.axes]
        if not sliced_owner:
            input_arguments.append(variable)
            continue
        lines.append(f"      auto tile_input_{input_index} = {variable};")
        for axis in sliced_owner:
            dimension = spec.axes.index(axis)
            axis_name = _cpp_name(axis)
            lines.append(
                f"      tile_input_{input_index} = tile_input_{input_index}.narrow("
                f"{dimension}, start_{axis_name}, extent_{axis_name});"
            )
        lines.append(
            f"      tile_input_{input_index} = tile_input_{input_index}.contiguous();"
        )
        input_arguments.append(f"tile_input_{input_index}")
    driver_index_axes = tuple(
        dict.fromkeys(
            axis
            for axis in (
                *_region_index_axes(problem.map_fold),
                *_region_index_axes(problem.map_fold_combine),
                *_region_index_axes(problem.project_output),
            )
            if axis in owner_axes
        )
    )
    driver_call_args = [
        *input_arguments,
        *(f"start_{_cpp_name(axis)}" for axis in driver_index_axes),
    ]
    for shape_index, shape in enumerate(owner_shapes):
        condition = (
            " && ".join(
                f"extent_{_cpp_name(axis)} == {extent}"
                for axis, extent in zip(owner_axes, shape, strict=True)
            )
            or "true"
        )
        keyword = "if" if shape_index == 0 else "else if"
        lines.append(f"      {keyword} ({condition}) {{")
        lines.append(
            f"        auto local = {tile_functions[shape]}({', '.join(driver_call_args)});"
        )
        result_nodes = [
            *output_nodes,
            *carrier_nodes,
            *(node for _ in range(prefix_count) for node in carrier_nodes),
        ]
        result_variables = [
            *(f"output_{index}" for index in range(len(output_nodes))),
            *(f"carrier_{index}" for index in range(len(carrier_nodes))),
            *(
                f"prefix_{prefix}_{index}"
                for prefix in range(prefix_count)
                for index in range(len(carrier_nodes))
            ),
        ]
        for result_index, (node, destination) in enumerate(
            zip(result_nodes, result_variables, strict=True)
        ):
            lines.append(f"        auto destination_{result_index} = {destination};")
            for axis in owner_axes:
                if axis not in node.axes:
                    continue
                dimension = node.axes.index(axis)
                axis_name = _cpp_name(axis)
                lines.append(
                    f"        destination_{result_index} = destination_{result_index}.narrow("
                    f"{dimension}, start_{axis_name}, extent_{axis_name});"
                )
            lines.append(
                f"        destination_{result_index}.copy_(local[{result_index}]);"
            )
        lines.append("      }")
    lines.extend(
        (
            '      else { TORCH_CHECK(false, "missing scheduled owner-tile variant"); }',
            "    }",
            "  });",
            "  std::vector<torch::Tensor> result;",
        )
    )
    for index in range(len(output_nodes)):
        lines.append(f"  result.push_back(output_{index});")
    for index in range(len(carrier_nodes)):
        lines.append(f"  result.push_back(carrier_{index});")
    for prefix in range(prefix_count):
        for index in range(len(carrier_nodes)):
            lines.append(f"  result.push_back(prefix_{prefix}_{index});")
    lines.extend(("  return result;", "}"))
    return functions, "\n".join(lines)


def emit_cpp_embed_source(
    region: TensorRegion,
    sizes: dict[str, int],
    *,
    function_name: str = "stage_embed",
    emit_context: CpuEmitContext | None = None,
) -> str:
    """Emit a standalone C++ source string for one backward embed region."""
    context = emit_context or CpuEmitContext()
    nested: dict[int, str] = {}
    helpers: list[str] = []

    def visit(current: TensorRegion) -> None:
        for node in current.nodes:
            program = _attr(node, "combine_region")
            if isinstance(program, TensorProgram) and id(program) not in nested:
                child = program_to_region(program)
                visit(child)
                name = f"stage_combine_{len(nested)}"
                nested[id(program)] = name
                helpers.append(
                    _emit_region(
                        name,
                        child,
                        sizes,
                        emit_context=context,
                        nested_names=nested,
                    )
                )

    from .fusion import HEADERS

    visit(region)
    return "\n\n".join(
        (
            HEADERS.strip(),
            *helpers,
            _emit_region(
                function_name,
                region,
                sizes,
                emit_context=context,
                nested_names=nested,
            ),
        )
    )


def emit_cpp_source(
    problem: FoldProgram,
    sizes: dict[str, int],
    *,
    backward: bool,
    emit_forward: bool = True,
    emit_embed: bool = True,
    scheduled_backward: ScheduledBackwardProgram | None = None,
    scheduled_forward: CpuScheduledPlan | None = None,
    forward_extents: tuple[int, ...] = (),
    emit_context: CpuEmitContext | None = None,
    region_realizations: CpuRegionRealizations | None = None,
) -> str:
    """Emit one extension containing the independently callable plan regions."""
    context = emit_context or (
        CpuEmitContext(region_realizations)
        if region_realizations is not None
        else CpuEmitContext()
    )
    regions: dict[str, TensorRegion] = {}
    scan_regions: list[TensorRegion] = []
    if emit_forward:
        scan_regions.extend(
            (
                problem.map_fold,
                problem.map_fold_combine,
                problem.project_output,
                problem.execution_identity,
                problem.execution_combine,
            )
        )
        if scheduled_forward is None:
            regions.update(
                {
                    "map_fold": problem.map_fold,
                    "project_output": problem.project_output,
                    "execution_identity": problem.execution_identity,
                    "execution_combine": problem.execution_combine,
                }
            )
    if backward:
        if problem.embed_output_vjp is None:
            raise ValueError("planning problem has no backward regions")
        backward_region = (
            problem.map_finalize_map_vjp or problem.map_finalize_map_vjp_accumulate
        )
        if backward_region is None:
            raise ValueError("planning problem has no map-finalize region")
        scan_regions.extend((problem.embed_output_vjp, backward_region))
        if emit_embed:
            regions["embed_output_vjp"] = problem.embed_output_vjp
        if scheduled_backward is None:
            regions["map_finalize_map_vjp"] = backward_region
    nested_programs = []
    for region in scan_regions:
        for node in region.nodes:
            combine = _attr(node, "combine_region")
            if isinstance(combine, TensorProgram) and all(
                combine != existing for existing in nested_programs
            ):
                nested_programs.append(combine)
    nested_names = {
        id(program): f"combine_region_{index}"
        for index, program in enumerate(nested_programs)
    }
    nested_functions = [
        _emit_region(
            nested_names[id(program)],
            program_to_region(program),
            sizes,
            emit_context=context,
            nested_names=nested_names,
        )
        for program in nested_programs
    ]
    region_functions = [
        *(
            _emit_region(
                name,
                region,
                sizes,
                emit_context=context,
                nested_names=nested_names,
            )
            for name, region in regions.items()
        )
    ]
    scheduled_functions: list[str] = []
    if scheduled_forward is not None:
        variants, kernel = _emit_scheduled_forward(
            problem,
            scheduled_forward,
            sizes,
            forward_extents,
            nested_names=nested_names,
            emit_context=context,
        )
        scheduled_functions.extend((*variants, kernel))
    if scheduled_backward is not None:
        variants, kernel = _emit_scheduled_backward(
            problem,
            scheduled_backward,
            sizes,
            nested_names=nested_names,
            emit_context=context,
        )
        scheduled_functions.extend((*variants, kernel))
    functions = "\n\n".join(
        [
            *nested_functions,
            *region_functions,
            *scheduled_functions,
        ]
    )
    binding_lines = [
        f'  m.def("{name}", &{_cpp_name(name)}, '
        "py::call_guard<py::gil_scoped_release>());"
        for name in regions
    ]
    if scheduled_backward is not None:
        binding_lines.append(
            '  m.def("scheduled_backward", &scheduled_backward, '
            "py::call_guard<py::gil_scoped_release>());"
        )
    if scheduled_forward is not None:
        binding_lines.append(
            '  m.def("scheduled_forward", &scheduled_forward, '
            "py::call_guard<py::gil_scoped_release>());"
        )
    bindings = "\n".join(binding_lines)
    atomic_helper = ""
    if scheduled_backward is not None and any(
        "atomic_add_relaxed(" in fn for fn in scheduled_functions
    ):
        atomic_helper = """
void atomic_add_relaxed(torch::Tensor destination, torch::Tensor source) {
  TORCH_CHECK(destination.scalar_type() == at::kFloat, "atomic destination must be float32");
  TORCH_CHECK(source.scalar_type() == at::kFloat, "atomic source must be float32");
  auto contiguous = source.contiguous();
  TORCH_CHECK(destination.sizes() == contiguous.sizes(), "atomic tile shape mismatch");
  auto* destination_ptr = destination.data_ptr<float>();
  const auto* source_ptr = contiguous.data_ptr<float>();
  for (int64_t linear = 0; linear < contiguous.numel(); ++linear) {
    int64_t remainder = linear;
    int64_t offset = 0;
    for (int64_t dimension = contiguous.dim() - 1; dimension >= 0; --dimension) {
      const int64_t coordinate = remainder % contiguous.size(dimension);
      remainder /= contiguous.size(dimension);
      offset += coordinate * destination.stride(dimension);
    }
    std::atomic_ref<float>(destination_ptr[offset]).fetch_add(
        source_ptr[linear], std::memory_order_relaxed);
  }
}
"""
    from .fusion import HEADERS
    return f"""#include <torch/extension.h>
#include <ATen/Parallel.h>
#include <ATen/core/grad_mode.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <functional>
#include <limits>
#include <vector>
{HEADERS}
{atomic_helper}

{functions}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {{
{bindings}
}}
"""


__all__ = ["CpuEmitContext", "emit_cpp_embed_source", "emit_cpp_source"]
