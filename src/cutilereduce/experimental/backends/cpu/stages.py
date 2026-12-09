"""CPU callable stage boundaries: fused forward, embed, scheduled finalize."""

import hashlib

from cutilereduce.experimental.planning.stages import standard_plan
from ..staging import RunnableStage, StageFixture, ComposedFold


def stage_plan(prepared, candidate):
    return standard_plan(
        prepared,
        candidate,
        namespace_key=prepared.stage_namespace,
        embed_tiled=False,
        layout="cpu-strided-tensor-carrier-v1",
    )


def compile_stage(backend, prepared, stage):
    from .codegen import CpuEmitContext, emit_cpp_embed_source
    from .runtime import (
        bind_results,
        compile_cpu_implementation,
        cpu_build_flags,
        region_arguments,
    )

    implementation = backend.realize(prepared, stage.representative)
    emit_context = CpuEmitContext(backend.region_provider)
    sizes = dict(prepared.sizes)
    if stage.slot == "embed":
        from torch.utils.cpp_extension import load_inline

        region = prepared.program.embed_output_vjp
        source = emit_cpp_embed_source(
            region,
            sizes,
            function_name="stage_embed",
            emit_context=emit_context,
        )
        flags, link = cpu_build_flags()
        key = hashlib.sha256((source + repr((flags, link))).encode()).hexdigest()[:20]
        module = load_inline(
            "cutilereduce_embed_" + key,
            cpp_sources=source,
            functions=["stage_embed"],
            extra_cflags=flags,
            extra_ldflags=link,
            with_cuda=False,
        )

        def run(context):
            values = dict(
                zip(prepared.program.spec.inputs, context["inputs"], strict=True)
            )
            values.update(context["carrier"])
            values.update(
                {
                    f"grad_output.{name}": tensor
                    for (name, _), tensor in zip(
                        prepared.program.project_output.results,
                        context["cotangents"],
                        strict=True,
                    )
                }
            )
            accumulator = bind_results(
                region, list(module.stage_embed(*region_arguments(region, values)))
            )
            return {"accumulator": accumulator}

        return RunnableStage(stage, run, module)
    if stage.slot not in {"forward", "finalize"}:
        raise NotImplementedError(f"unknown CPU stage {stage.slot!r}")
    compiled = compile_cpu_implementation(
        implementation,
        emit_forward=stage.slot == "forward",
        emit_backward=stage.slot == "finalize",
        emit_embed=False,
    )
    if stage.slot == "forward":

        def run(context):
            outputs, execution = compiled.forward_values(*context["inputs"])
            return {
                "outputs": outputs,
                "execution": execution,
                "carrier": {
                    n: t for n, t in execution.items() if n.startswith("execution.")
                },
            }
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
    else:
        raise NotImplementedError(f"unknown CPU stage {stage.slot!r}")
    return RunnableStage(stage, run, compiled)


def fixture(prepared, inputs, reference, **kwargs):
    return StageFixture(prepared, inputs, reference, **kwargs)


def assemble(prepared, stages):
    return ComposedFold(prepared, stages)
