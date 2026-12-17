"""cuTile implementation of the shared backend extension contract."""

from cutilereduce.planning.analysis import PlanningProblem
from cutilereduce.planning.backend import BackendProgram, Implementation
from cutilereduce.planning.primitives import (
    ChunkedFrontierStage,
    FoldMode,
    FoldStage,
    MapFoldStage,
    MapScanStage,
    MapStage,
    PrimitivePlan,
    PrimitiveStage,
    ScanStage,
    StageOutput,
)
from cutilereduce.planning.scheduled import (
    CommitMode,
    LocalLifetime,
    ScheduledAxis,
)
from cutilereduce.planning.templates import build_schedule_space
from .runtime import compile_cutile_realization, realize_cutile_candidate


def _cutile_primitive_plan(program, forward, backward) -> PrimitivePlan:
    f_stages = forward.implementation.stages
    save_carrier = any(
        b.name == "saved_execution" for b in forward.implementation.buffers
    )
    inner_set = set(program.spec.resolved_inner_axes)
    stages: list[PrimitiveStage] = []
    if any(b.name == "frontier_chunk" for b in forward.implementation.buffers):
        stage1 = f_stages[0]
        s1_attrs = dict(stage1.epilogue[0].attributes)
        chunks_map = dict(s1_attrs["chunks"])
        outer_axes = (*program.spec.batch_axes, *program.spec.fold_axes)
        sizes_map = dict(forward.shape)
        part_by_axis = {p.axis: p for p in stage1.effective_partitions}
        chunk_axes = tuple(
            ScheduledAxis(a, chunks_map[a], sizes_map[a]) for a in outer_axes
        )
        outer_tiles = tuple((a, part_by_axis[a].tile) for a in outer_axes)
        f_inner_tiles = tuple(
            (a, part_by_axis[a].tile) for a in s1_attrs["tiled_inner"]
        )
        stages.append(
            ChunkedFrontierStage(
                name="map_fold",
                region="map_fold",
                chunk_axes=chunk_axes,
                outer_tiles=outer_tiles,
                inner_tiles=f_inner_tiles,
                direction="forward",
                tiled_stages=f_stages,
            )
        )
    elif len(f_stages) == 1:
        (f_stage,) = f_stages
        f_inner_tiles = tuple(
            (p.axis, p.tile)
            for p in f_stage.effective_partitions
            if p.axis in inner_set
        )
        if f_stage.loop is None:
            fold_name = program.spec.fold_axes[0]
            fold_part = next(
                p
                for p in f_stage.effective_partitions
                if p.axis == fold_name
            )
            stages.append(
                MapFoldStage(
                    name="map_fold_online",
                    region="map_fold",
                    batch_axes=f_stage.parallel_axes,
                    fold_axis=ScheduledAxis(
                        fold_name, fold_part.tile, fold_part.extent
                    ),
                    mode=FoldMode.FULL,
                    partitions=1,
                    partitioned=False,
                    epilogue_region="project_output",
                    save_carrier=save_carrier,
                    direction="forward",
                    tiled_stage=f_stage,
                    inner_tiles=f_inner_tiles,
                )
            )
        else:
            stages.append(
                MapFoldStage(
                    name="map_fold_online",
                    region="map_fold_combine",
                    batch_axes=f_stage.parallel_axes,
                    fold_axis=f_stage.loop.axis,
                    mode=FoldMode.ONLINE,
                    partitions=1,
                    partitioned=False,
                    epilogue_region="project_output",
                    save_carrier=save_carrier,
                    direction="forward",
                    tiled_stage=f_stage,
                    inner_tiles=f_inner_tiles,
                )
            )
    elif len(f_stages) == 2:
        stage0, stage1 = f_stages
        assert stage0.loop is not None
        f_inner_tiles = tuple(
            (p.axis, p.tile)
            for p in stage0.effective_partitions
            if p.axis in inner_set
        )
        combine_attrs = dict(stage1.epilogue[0].attributes)
        partition_count = int(combine_attrs["partition_count"])
        is_scan = bool(combine_attrs["scan"])
        stages.append(
            MapFoldStage(
                name="map_fold",
                region="map_fold_combine",
                batch_axes=stage0.parallel_axes,
                fold_axis=stage0.loop.axis,
                mode=FoldMode.ONLINE,
                partitions=partition_count,
                partitioned=True,
                epilogue_region=None,
                save_carrier=True,
                direction="forward",
                tiled_stage=stage0,
                inner_tiles=f_inner_tiles,
            )
        )
        if is_scan:
            stages.append(
                ScanStage(
                    name="scan_partials",
                    region="execution_combine",
                    batch_axes=stage0.parallel_axes,
                    fold_axis=stage0.loop.axis,
                    partitions=partition_count,
                    save_checkpoints=backward is not None,
                )
            )
        else:
            stages.append(
                FoldStage(
                    name="combine_partials",
                    region="execution_combine",
                    batch_axes=stage0.parallel_axes,
                    fold_axis=stage0.loop.axis,
                    partitions=partition_count,
                )
            )
        context_tiles = tuple(
            (p.axis, p.tile) for p in stage0.effective_partitions
        )
        stages.append(
            MapStage(
                name="project_output",
                region="project_output",
                axes=stage0.parallel_axes,
                direction="forward",
                scope_name="project_owner",
                context_tiles=context_tiles,
                reads_carrier=True,
            )
        )
    else:
        raise NotImplementedError("unexpected forward CuTile stage count")

    if backward is not None:
        b_plan = backward.implementation
        embed_stage = b_plan.stages[0]
        stages.append(
            MapStage(
                name="embed_output_vjp",
                region="embed_output_vjp",
                axes=embed_stage.parallel_axes,
                direction="backward",
                scope_name="embed_owner",
                tiled_stage=embed_stage,
            )
        )
        if len(b_plan.stages) > 2 and any(
            b.name == "frontier_chunk" for b in b_plan.buffers
        ):
            stage1 = b_plan.stages[1]
            s1_attrs = dict(stage1.epilogue[0].attributes)
            chunks_map = dict(s1_attrs["chunks"])
            outer_axes = (*program.spec.batch_axes, *program.spec.fold_axes)
            sizes_map = dict(forward.shape)
            part_by_axis = {p.axis: p for p in stage1.effective_partitions}
            chunk_axes = tuple(
                ScheduledAxis(a, chunks_map[a], sizes_map[a]) for a in outer_axes
            )
            outer_tiles = tuple((a, part_by_axis[a].tile) for a in outer_axes)
            b_inner_tiles = tuple(
                (a, part_by_axis[a].tile) for a in s1_attrs["tiled_inner"]
            )
            stages.append(
                ChunkedFrontierStage(
                    name="map_finalize_map_vjp",
                    region="map_finalize_map_vjp",
                    chunk_axes=chunk_axes,
                    outer_tiles=outer_tiles,
                    inner_tiles=b_inner_tiles,
                    direction="backward",
                    tiled_stages=b_plan.stages[1:],
                )
            )
        else:
            final_stage = b_plan.stages[1]
            assert final_stage.loop is not None
            loop_programs = next(
                p.programs
                for p in final_stage.effective_partitions
                if p.axis == final_stage.loop.axis.axis
            )
            streamed_outputs = tuple(
                StageOutput(
                    dict(op.attributes)["destination"],
                    op.inputs[0].signature.axes,
                    op.inputs[0].signature.dtype,
                    LocalLifetime.STREAMED,
                    CommitMode.STORE
                    if op.op == "store"
                    else CommitMode.ATOMIC_ADD_RELAXED,
                )
                for op in final_stage.loop.body
                if op.op in {"store", "atomic_add_relaxed"}
            )
            persistent_outputs = tuple(
                StageOutput(
                    dict(op.attributes)["destination"],
                    op.inputs[0].signature.axes,
                    op.inputs[0].signature.dtype,
                    LocalLifetime.PERSISTENT,
                    CommitMode.STORE
                    if op.op == "store"
                    else CommitMode.ATOMIC_ADD_RELAXED,
                )
                for op in final_stage.commits
                if op.op in {"store", "atomic_add_relaxed"}
            )
            b_inner_tiles = tuple(
                (p.axis, p.tile)
                for p in final_stage.effective_partitions
                if p.axis in inner_set
            )
            outputs = (*streamed_outputs, *persistent_outputs)
            if program.requires_prefix:
                stages.append(
                    MapScanStage(
                        name="map_finalize_map_vjp",
                        region="map_finalize_map_vjp_accumulate",
                        batch_axes=final_stage.parallel_axes,
                        scan_axis=final_stage.loop.axis,
                        partitions=loop_programs,
                        direction="backward",
                        outputs=outputs,
                        tiled_stage=final_stage,
                        inner_tiles=b_inner_tiles,
                    )
                )
            else:
                stages.append(
                    MapFoldStage(
                        name="map_finalize_map_vjp",
                        region="map_finalize_map_vjp",
                        batch_axes=final_stage.parallel_axes,
                        fold_axis=final_stage.loop.axis,
                        mode=FoldMode.ONLINE,
                        partitions=loop_programs,
                        direction="backward",
                        outputs=outputs,
                        tiled_stage=final_stage,
                        inner_tiles=b_inner_tiles,
                    )
                )
    return PrimitivePlan(
        stages=tuple(stages),
        sizes=forward.shape,
        buffers=forward.implementation.buffers,
        dependencies=forward.implementation.dependencies,
        convention="CuTile pipelined MMA/SMEM/TMA/L2 analytical model",
    )


class CuTileBackend:
    def __init__(self, *, analytical_target=None):
        self.analytical_target = analytical_target

    def specialize(self, program, hardware, *, sizes):
        from dataclasses import asdict, replace
        from .analysis import cutile_analytical_target

        if hardware.device_count != 1:
            raise NotImplementedError(
                "distributed GPU execution is not implemented"
            )
        target = (
            cutile_analytical_target(hardware)
            if self.analytical_target is None
            else replace(
                self.analytical_target,
                hardware_identity=asdict(hardware),
                workers=hardware.multiprocessor_count,
            )
        )
        return BackendProgram(
            program,
            hardware,
            target,
            build_schedule_space(program),
            tuple(sorted(sizes.items())),
        )

    def realize(self, program, candidate):
        problem = PlanningProblem(
            program.program,
            program.analytical_target,
            dict(program.sizes),
            program.schedule_space,
        )
        forward, backward = realize_cutile_candidate(problem, candidate)
        return Implementation(
            program,
            problem.canonical_candidate(candidate),
            forward,
            backward,
            execution=_cutile_primitive_plan(program.program, forward, backward),
        )

    def compile(self, implementation):
        program = implementation.backend_program
        execution = implementation.execution
        first_tiled = (
            execution.stages[0].tiled_stages[0]
            if isinstance(execution, PrimitivePlan)
            and isinstance(execution.stages[0], ChunkedFrontierStage)
            else execution.stages[0].tiled_stage
            if isinstance(execution, PrimitivePlan)
            else None
        )
        if (
            not isinstance(execution, PrimitivePlan)
            or first_tiled is not implementation.forward.implementation.stages[0]
        ):
            raise ValueError(
                "cuTile implementation and analyzed execution IR disagree"
            )
        return compile_cutile_realization(
            program.program,
            dict(program.sizes),
            implementation.forward,
            implementation.backward,
        )

    def execution_adapter(self):
        from .execution import CuTileExecution

        return CuTileExecution()

    def stage_plan(self, program, candidate):
        from .stages import stage_plan

        return stage_plan(program, candidate)

    def compile_stage(self, program, stage):
        from .stages import compile_stage

        return compile_stage(self, program, stage)

    def stage_fixture(self, program, inputs, reference, **kwargs):
        from .stages import fixture

        return fixture(program, inputs, reference, **kwargs)

    def assemble(self, program, stages):
        from .stages import assemble

        return assemble(program, stages)

    def stage_candidates(self, program, problem, parameter_domains=None):
        from cutilereduce.planning.stages import stage_candidates

        return stage_candidates(problem, parameter_domains)

    def scan_analytical_target(self, hardware):
        from dataclasses import asdict, replace
        from .analysis import cutile_analytical_target

        if hardware.device_count != 1:
            raise NotImplementedError(
                "distributed GPU execution is not implemented"
            )
        return (
            cutile_analytical_target(hardware)
            if self.analytical_target is None
            else replace(
                self.analytical_target,
                hardware_identity=asdict(hardware),
                workers=hardware.multiprocessor_count,
            )
        )

    def compile_scan(self, program, sizes, candidate):
        from .runtime_scan import compile_cutile_scan

        return compile_cutile_scan(program, dict(sizes), candidate)

    def compile_scan_fold(self, program, sizes, candidate):
        from .runtime_scan_fold import compile_cutile_scan_fold

        return compile_cutile_scan_fold(program, dict(sizes), candidate)
