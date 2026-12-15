"""cuTile executable units are the forward, embed and finalize kernel launches."""

import tempfile

from cutilereduce.planning.stages import standard_plan
from ..staging import RunnableStage, StageFixture, ComposedFold


def stage_plan(prepared, candidate):
    return standard_plan(
        prepared,
        candidate,
        namespace_key=prepared.stage_namespace,
        embed_tiled=True,
        layout="gpu-contiguous-carrier-v1",
    )


def compile_stage(backend, prepared, stage):
    from .runtime import CompiledCuTileFold, _load_source
    from .codegen import emit_cutile_source, emit_cutile_backward_source

    implementation = backend.realize(prepared, stage.representative)
    forward, backward = implementation.forward, implementation.backward
    directory = tempfile.TemporaryDirectory(prefix="cutilereduce-stage-")
    if stage.slot == "forward":
        save_ckpt = (
            any(
                b.name == "checkpoint_execution"
                for b in forward.implementation.buffers
            )
            and backward is not None
        )
        module = _load_source(
            emit_cutile_source(
                forward,
                save_execution=backward is not None,
                save_checkpoints=save_ckpt,
            ),
            directory.name,
            "_forward",
        )
        compiled = CompiledCuTileFold(
            prepared.program,
            dict(prepared.sizes),
            forward,
            module,
            backward,
            None,
            directory,
        )

        def run(context):
            outputs, execution = compiled.forward_values(context["inputs"])
            return {
                "outputs": outputs,
                "execution": execution,
                "carrier": {
                    n: t for n, t in execution.items() if n.startswith("execution.")
                },
            }

        f_plan = forward.implementation
        if len(f_plan.stages) == 1 and not any(
            b.name == "frontier_chunk" for b in f_plan.buffers
        ):
            def _fwd_kernel_spec(context):
                import math

                inputs = context["inputs"]
                device = inputs[0].device
                f_stage = f_plan.stages[0]
                values = dict(zip(prepared.program.spec.inputs, inputs, strict=True))
                outputs = compiled._allocate(
                    prepared.program.project_output,
                    prepared.program.project_output.results,
                    device,
                )
                saved = (
                    compiled._allocate(
                        prepared.program.map_fold,
                        prepared.program.map_fold.results,
                        device,
                    )
                    if backward is not None
                    else {}
                )
                grid = (math.prod(p.programs for p in f_stage.grid_partitions), 1, 1)
                kernel = getattr(module, f_stage.name)
                args = (
                    tuple(values[b.name] for b in f_stage.bindings)
                    + tuple(outputs.values())
                    + tuple(saved.values())
                )
                return grid, kernel, args

            setattr(run, "_cutile_single_kernel", _fwd_kernel_spec)
    else:
        module = _load_source(
            emit_cutile_backward_source(backward), directory.name, "_backward"
        )
        compiled = CompiledCuTileFold(
            prepared.program,
            dict(prepared.sizes),
            forward,
            None,
            backward,
            module,
            directory,
        )
        if stage.slot == "embed":

            def run(context):
                return {
                    "accumulator": compiled.embed_values(
                        context["inputs"], context["carrier"], context["cotangents"]
                    )
                }

            def _embed_kernel_spec(context):
                import math
                from .codegen import _embed_passthrough_aliases

                inputs = context["inputs"]
                device = inputs[0].device
                values = compiled._backward_values_context(
                    inputs, context["carrier"], context["cotangents"]
                )
                embed = backward.implementation.stages[0]
                region = prepared.program.embed_output_vjp
                assert region is not None
                aliases = _embed_passthrough_aliases(region)
                materialized_items = tuple(
                    (name, idx) for name, idx in region.results if name not in aliases
                )
                if not materialized_items:
                    return None
                accumulator = compiled._allocate(region, materialized_items, device)
                grid = (math.prod(p.programs for p in embed.grid_partitions), 1, 1)
                kernel = getattr(module, embed.name)
                args = tuple(values[b.name] for b in embed.bindings) + tuple(
                    accumulator[name] for name, _ in materialized_items
                )
                return grid, kernel, args

            setattr(run, "_cutile_single_kernel", _embed_kernel_spec)
        elif stage.slot == "finalize":

            def run(context):
                return {
                    "gradients": compiled.finalize_values(
                        context["inputs"],
                        context["execution"],
                        context["cotangents"],
                        context["accumulator"],
                    )
                }

            b_plan = backward.implementation
            if not (
                len(b_plan.stages) > 2
                and any(b.name == "frontier_chunk" for b in b_plan.buffers)
            ):
                _, fin_stage = b_plan.stages
                has_atomics = any(
                    op.op == "atomic_add_relaxed"
                    for op in (*fin_stage.loop.body, *fin_stage.commits)
                )
                inner_set = set(prepared.program.spec.resolved_inner_axes)
                tiled_inner = {
                    p.axis
                    for p in fin_stage.effective_partitions
                    if p.axis in inner_set
                }
                has_rmw = any(
                    op.op == "store"
                    and (set(op.inputs[0].signature.axes) & tiled_inner)
                    for op in fin_stage.commits
                )
                if not has_atomics and not has_rmw:
                    def _fin_kernel_spec(context):
                        import math

                        inputs = context["inputs"]
                        device = inputs[0].device
                        values = compiled._backward_values_context(
                            inputs, context["execution"], context["cotangents"]
                        )
                        values.update(context["accumulator"])
                        region = (
                            prepared.program.map_finalize_map_vjp_accumulate
                            if prepared.program.requires_prefix
                            else prepared.program.map_finalize_map_vjp
                        )
                        assert region is not None
                        grad_results = tuple(
                            (name, idx)
                            for name, idx in region.results
                            if name.startswith("partial_grad_input.")
                        )
                        gradients = compiled._allocate(
                            region, grad_results, device, zero=True
                        )
                        destinations = tuple(
                            dict.fromkeys(
                                dict(op.attributes)["destination"]
                                for op in (*fin_stage.loop.body, *fin_stage.commits)
                                if op.op in {"store", "atomic_add_relaxed"}
                            )
                        )
                        grid = (
                            math.prod(p.programs for p in fin_stage.grid_partitions),
                            1,
                            1,
                        )
                        kernel = getattr(module, fin_stage.name)
                        args = tuple(values[b.name] for b in fin_stage.bindings) + tuple(
                            gradients[f"partial_grad_input.{name}"]
                            for name in destinations
                        )
                        return grid, kernel, args

                    setattr(run, "_cutile_single_kernel", _fin_kernel_spec)
        else:
            raise NotImplementedError(f"unknown cuTile stage {stage.slot!r}")
    return RunnableStage(stage, run, compiled)


def fixture(prepared, inputs, reference, **kwargs):
    return StageFixture(prepared, inputs, reference, **kwargs)


def assemble(prepared, stages):
    return ComposedFold(prepared, stages)
