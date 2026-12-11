"""Validate and benchmark CPU fold workloads against native PyTorch baselines.

Supports:
  - attention        (default; compares against eager PyTorch and ATen SDPA)
  - causal_attention (compares against eager PyTorch and causal ATen SDPA)
  - xentropy         (1D int64 target; compares against F.cross_entropy)
  - attention_matmul (batched fold-axis contraction; compares against einsum)

Compile every candidate before timing, then randomize measurement order.

Examples:
  uv run -m examples.experimental_cpu_tiles --json /tmp/cpu-tiles.json
  uv run -m examples.experimental_cpu_tiles --workload xentropy --length 1024 --vocab 16384 --dimension 256 --threads 4 --analytical-shortlist 3
  uv run -m examples.experimental_cpu_tiles --workload causal_attention --length 512 --dimension 64 --threads 4 --only full online_query_128_fold_256
  uv run -m examples.experimental_cpu_tiles --workload attention_matmul --length 64 --fold-length 256 --dimension 32 --threads 4 --only full
"""

import argparse
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, replace
import json
import platform
from pathlib import Path
import random
import statistics
import time

import torch
import torch.nn.functional as F

from cutilereduce.experimental import (
    Add,
    FoldSpec,
    LogSumExp,
    LogWeightedSum,
    Product,
    TensorSpec,
    fold,
)
from cutilereduce.experimental.algebra.add import ScalarRecord
from cutilereduce.experimental.algebra.lws import LWSFactor
from cutilereduce.experimental.backends.cpu.backend import CpuBackend
from cutilereduce.experimental.backends.cpu.schedule import CpuTarget
from cutilereduce.experimental.backends.cpu.tuning import (
    compile_cpu_candidate,
    cpu_analytical_target,
)
from cutilereduce.experimental.ir import axis_index, contract, where
from cutilereduce.experimental.planning.analysis import PlanningProblem, ScheduleCandidate
from cutilereduce.experimental.planning.driver import analyze, tune_report
from examples.experimental_cpu_single_tile import attention_operator, reference


def sdpa_reference(query, key, value):
    # Inputs use (H,L,1,D), (H,R,D), (H,R,Dv); Q is already scaled by 1/sqrt(D).
    # Explicit scale=1 avoids applying that scale twice. A singleton batch gives
    # SDPA its standard four-dimensional layout and automatic CPU dispatch.
    return torch.nn.functional.scaled_dot_product_attention(
        query.squeeze(2).unsqueeze(0), key.unsqueeze(0), value.unsqueeze(0),
        dropout_p=0.0, is_causal=False, scale=1.0,
    ).squeeze(0).unsqueeze(2)


def causal_eager_reference(query, key, value):
    d = query.shape[-1]
    scores = torch.matmul(query, key.transpose(-1, -2)) * (d ** -0.5)
    l_len, r_len = scores.shape[-2], scores.shape[-1]
    mask = torch.arange(r_len)[None, :] <= torch.arange(l_len)[:, None]
    scores = scores.masked_fill(~mask, float("-inf"))
    return torch.matmul(scores.softmax(dim=-1), value)


def causal_sdpa_reference(query, key, value):
    return F.scaled_dot_product_attention(
        query.unsqueeze(0), key.unsqueeze(0), value.unsqueeze(0),
        dropout_p=0.0, is_causal=True,
    ).squeeze(0)


def xentropy_reference(context, weights, target):
    return F.cross_entropy(context @ weights.T, target, reduction="none")


def attention_matmul_reference(query, key, value):
    scores = torch.einsum("lkd,rkd->lrk", query, key)
    return torch.einsum("lrk,kv->lrv", scores.softmax(dim=-1), value)


def causal_attention_operator(dimension: int):
    spec = FoldSpec(
        {
            "query": TensorSpec(("h", "l", "dqk"), "float32"),
            "key": TensorSpec(("h", "r", "dqk"), "float32"),
            "value": TensorSpec(("h", "r", "dv"), "float32"),
        },
        batch_axes=("h", "l"),
        fold_axes=("r",),
    )

    @fold(spec=spec, algebra=LogWeightedSum(("dv",)), read=lambda s: s.value)
    def op(inputs):
        scores = contract(inputs["query"], inputs["key"], over=("dqk",)) * (dimension ** -0.5)
        masked = where(axis_index("r") <= axis_index("l"), scores, float("-inf"))
        return LWSFactor(log_weight=masked, value=inputs["value"])

    return op


def xentropy_operator():
    spec = FoldSpec(
        {
            "context": TensorSpec(("l", "d"), "float32"),
            "weights": TensorSpec(("v", "d"), "float32"),
            "target": TensorSpec(("l",), "int64"),
        },
        batch_axes=("l",),
        fold_axes=("v",),
    )
    alg = Product(normalizer=LogSumExp(), target=Add())

    @fold(spec=spec, algebra=alg, read=lambda s: s["normalizer"].value - s["target"].value)
    def op(inputs):
        logits = contract(inputs["context"], inputs["weights"], over=("d",))
        return alg.value(
            normalizer=ScalarRecord(value=logits),
            target=ScalarRecord(
                value=where(axis_index("v") == inputs["target"], logits, 0.0)
            ),
        )

    return op


def attention_matmul_operator():
    spec = FoldSpec(
        {
            "query": TensorSpec(("l", "k", "dq"), "float32"),
            "key": TensorSpec(("r", "k", "dq"), "float32"),
            "value": TensorSpec(("k", "dv"), "float32"),
        },
        batch_axes=("l", "r"),
        fold_axes=("k",),
    )

    @fold(spec=spec, algebra=LogWeightedSum(("dv",)), read=lambda s: s.value)
    def op(inputs):
        return LWSFactor(
            log_weight=contract(inputs["query"], inputs["key"], over=("dq",)),
            value=inputs["value"],
        )

    return op


def hardware_report():
    target = CpuTarget.detect()
    cpu_name = platform.processor() or target.architecture
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu_name = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    return target, {**asdict(target), "cpu_name": cpu_name,
                    "platform": platform.platform()}


def candidates(length):
    def make(name, family, query, fold_tile, backward_query=None, backward_fold=None, loop="r"):
        parameters = {"tile.h": 1, "tile.g": 1, "tile.l": query, "tile.r": fold_tile}
        if backward_query is not None:
            parameters["backward_tile.l"] = backward_query
        if backward_fold is not None:
            parameters["backward_tile.r"] = backward_fold
        return name, ScheduleCandidate(family, tuple(sorted(parameters.items())), True, loop)

    yield make("full", "fused_tree", length, length)
    for q in (256, 128, 64, 32):
        if q < length:
            yield make(f"query_{q}", "fused_tree", q, length,
                       backward_query=q, backward_fold=length, loop="l")
    for q in (128, 64, 32):
        if q < length:
            yield make(f"full_forward_backward_query_{q}", "fused_tree", length, length,
                       backward_query=q, backward_fold=length, loop="l")
    if length >= 256:
        yield make("tree_fold_256", "fused_tree", length, 256)
        yield make("online_query_128_fold_256", "online", 128, 256,
                   backward_query=128, backward_fold=length, loop="l")
        yield make("online_query_64_fold_128", "online", 64, 128,
                   backward_query=64, backward_fold=length, loop="l")
        yield make("atomic_query_128", "fused_tree", 128, length, loop="r")


def causal_attention_candidates(length):
    def make(name, family, query, fold_tile, backward_query=None, backward_fold=None, loop="r"):
        parameters = {"tile.h": 1, "tile.l": query, "tile.r": fold_tile}
        if backward_query is not None:
            parameters["backward_tile.l"] = backward_query
        if backward_fold is not None:
            parameters["backward_tile.r"] = backward_fold
        return name, ScheduleCandidate(family, tuple(sorted(parameters.items())), True, loop)

    yield make("full", "fused_tree", length, length)
    if length >= 256:
        yield make("online_query_128_fold_256", "online", 128, 256,
                   backward_query=128, backward_fold=length, loop="l")
        yield make("online_query_64_fold_128", "online", 64, 128,
                   backward_query=64, backward_fold=length, loop="l")


def xentropy_candidates(length, vocab):
    def make(name, family, l_tile, v_tile, bwd_l=None, bwd_v=None, loop="v", partitions=None):
        parameters: dict[str, int] = {"tile.l": l_tile, "tile.v": v_tile}
        if bwd_l is not None:
            parameters["backward_tile.l"] = bwd_l
        if bwd_v is not None:
            parameters["backward_tile.v"] = bwd_v
        if partitions is not None:
            parameters["partition_count"] = partitions
        return name, ScheduleCandidate(family, tuple(sorted(parameters.items())), True, loop)

    yield make("full", "fused_tree", length, vocab)
    if vocab >= 128:
        yield make("online_v128", "online", length, 128, bwd_l=length, bwd_v=128, loop="v")
        yield make("partial_v128", "partial_fold", length, 128, bwd_l=length, bwd_v=128, loop="v", partitions=4)
    if vocab >= 2048 and length >= 256:
        yield make("bwd_prog_v2048", "online", min(64, length), 2048, bwd_l=256, bwd_v=2048, loop="l")


def attention_matmul_candidates(length, fold_length):
    def make(name, family, l_tile, r_tile, k_tile, loop="k"):
        parameters = {"tile.l": l_tile, "tile.r": r_tile, "tile.k": k_tile}
        return name, ScheduleCandidate(family, tuple(sorted(parameters.items())), True, loop)

    yield make("full", "fused_tree", length, length, fold_length)
    if fold_length >= 128:
        yield make("online_k128", "online", length, length, 128)
        yield make("tree_k128", "fused_tree", length, length, 128)


@dataclass(frozen=True)
class BenchmarkWorkload:
    name: str
    op: object
    sizes: dict[str, int]
    inputs: tuple[torch.Tensor, ...]
    cotangent: torch.Tensor
    references: dict[str, Callable[..., torch.Tensor]]
    candidates: tuple[tuple[str, ScheduleCandidate], ...]
    rtol: float = 2e-4
    atol: float = 2e-5
    description: str = ""
    metadata: dict[str, object] | None = None


def build_workload(
    workload: str,
    *,
    length: int,
    dimension: int,
    vocab: int,
    fold_length: int | None = None,
) -> BenchmarkWorkload:
    if workload == "attention":
        sizes = {"h": 1, "l": length, "g": 1, "r": length, "dqk": dimension, "dv": dimension}
        inputs = (
            (torch.randn(1, length, 1, dimension) / dimension ** 0.5).requires_grad_(),
            torch.randn(1, length, dimension, requires_grad=True),
            torch.randn(1, length, dimension, requires_grad=True),
        )
        cotangent = torch.randn(1, length, 1, dimension)
        return BenchmarkWorkload(
            name="attention",
            op=attention_operator(),
            sizes=sizes,
            inputs=inputs,
            cotangent=cotangent,
            references={"torch_eager": reference, "torch_sdpa": sdpa_reference},
            candidates=tuple(candidates(length)),
            description=f"FP32 attention L=R={length}, D={dimension}",
            metadata={"sdpa": {"dispatch": "automatic", "scale": 1.0, "dropout_p": 0.0, "is_causal": False}},
        )
    if workload == "causal_attention":
        sizes = {"h": 1, "l": length, "r": length, "dqk": dimension, "dv": dimension}
        inputs = (
            torch.randn(1, length, dimension, requires_grad=True),
            torch.randn(1, length, dimension, requires_grad=True),
            torch.randn(1, length, dimension, requires_grad=True),
        )
        cotangent = torch.randn(1, length, dimension)
        return BenchmarkWorkload(
            name="causal_attention",
            op=causal_attention_operator(dimension),
            sizes=sizes,
            inputs=inputs,
            cotangent=cotangent,
            references={"torch_eager": causal_eager_reference, "torch_sdpa": causal_sdpa_reference},
            candidates=tuple(causal_attention_candidates(length)),
            description=f"FP32 causal_attention L=R={length}, D={dimension}",
            metadata={"sdpa": {"dispatch": "automatic", "dropout_p": 0.0, "is_causal": True}},
        )
    if workload == "xentropy":
        sizes = {"l": length, "v": vocab, "d": dimension}
        inputs = (
            (torch.randn(length, dimension) / dimension ** 0.5).requires_grad_(),
            torch.randn(vocab, dimension, requires_grad=True),
            torch.randint(0, vocab, (length,), dtype=torch.int64),
        )
        cotangent = torch.randn(length)
        return BenchmarkWorkload(
            name="xentropy",
            op=xentropy_operator(),
            sizes=sizes,
            inputs=inputs,
            cotangent=cotangent,
            references={"torch_eager": xentropy_reference},
            candidates=tuple(xentropy_candidates(length, vocab)),
            rtol=1e-3,
            atol=1e-3,
            description=f"FP32 xentropy L={length}, V={vocab}, D={dimension}",
        )
    if workload == "attention_matmul":
        k_len = fold_length if fold_length is not None else length
        sizes = {"l": length, "r": length, "k": k_len, "dq": dimension, "dv": dimension}
        inputs = (
            torch.randn(length, k_len, dimension, requires_grad=True),
            torch.randn(length, k_len, dimension, requires_grad=True),
            torch.randn(k_len, dimension, requires_grad=True),
        )
        cotangent = torch.randn(length, length, dimension)
        return BenchmarkWorkload(
            name="attention_matmul",
            op=attention_matmul_operator(),
            sizes=sizes,
            inputs=inputs,
            cotangent=cotangent,
            references={"torch_eager": attention_matmul_reference},
            candidates=tuple(attention_matmul_candidates(length, k_len)),
            rtol=5e-4,
            atol=1e-4,
            description=f"FP32 attention_matmul L=R={length}, K={k_len}, D={dimension}",
        )
    raise ValueError(f"unknown workload: {workload!r}")


WORKLOAD_NAMES: tuple[str, ...] = ("attention", "causal_attention", "xentropy", "attention_matmul")


def _validate_outputs(
    function: Callable[..., torch.Tensor],
    inputs: tuple[torch.Tensor, ...],
    grad_inputs: tuple[torch.Tensor, ...],
    cotangent: torch.Tensor,
    expected: torch.Tensor,
    expected_gradients: tuple[torch.Tensor, ...],
    *,
    rtol: float,
    atol: float,
) -> None:
    output = function(*inputs)
    torch.testing.assert_close(output, expected, rtol=rtol, atol=atol)
    gradients = torch.autograd.grad(output, grad_inputs, cotangent)
    for actual, wanted in zip(gradients, expected_gradients, strict=True):
        torch.testing.assert_close(actual, wanted, rtol=rtol, atol=atol)


def _format_speedups(
    value: float,
    baselines: Iterable[tuple[str, float]],
) -> str:
    return ", ".join(f"{base / value:.3f}x {label}" for label, base in baselines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workload", choices=WORKLOAD_NAMES, default="attention")
    parser.add_argument("--length", type=int, default=512)
    parser.add_argument("--dimension", type=int, default=32)
    parser.add_argument("--vocab", type=int, default=16384,
                        help="vocabulary size V for --workload xentropy")
    parser.add_argument("--fold-length", type=int, default=None,
                        help="fold axis size K for --workload attention_matmul (defaults to --length)")
    parser.add_argument("--threads", type=int, nargs="+", default=[1, 4])
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--only", nargs="+")
    parser.add_argument("--analytical-shortlist", type=int, default=0,
                        help="also benchmark analytically selected independent training schedules per thread count")
    parser.add_argument("--tune-shortlist", type=int, default=0,
                        help="empirically tune this many choices per stage/interface at each thread count; 0 disables tuning")
    parser.add_argument("--tune-iterations", type=int, default=10)
    parser.add_argument("--tune-warmup", type=int, default=2)
    parser.add_argument("--max-candidates", type=int, default=1_000_000)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args(argv)
    if (
        min(args.length, args.dimension, args.vocab, args.iterations, *args.threads) <= 0
        or (args.fold_length is not None and args.fold_length <= 0)
        or args.warmup < 0
    ):
        parser.error("dimensions, iterations and threads must be positive; warmup nonnegative")
    if args.analytical_shortlist < 0 or args.tune_shortlist < 0 or args.max_candidates <= 0:
        parser.error("shortlists must be nonnegative and candidate cap positive")
    if args.tune_iterations <= 0 or args.tune_warmup < 0:
        parser.error("tuning iterations must be positive; tuning warmup nonnegative")
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
    hardware, detected = hardware_report()
    torch.set_num_threads(1)
    torch.manual_seed(42)
    spec = build_workload(
        args.workload,
        length=args.length,
        dimension=args.dimension,
        vocab=args.vocab,
        fold_length=args.fold_length,
    )
    print("Hardware:", json.dumps(detected), flush=True)
    print(f"PyTorch {torch.__version__}; ATen {torch.backends.cpu.get_cpu_capability()}; "
          f"{spec.description}; threads={args.threads}", flush=True)
    if args.workload == "attention":
        print("SDPA: automatic CPU dispatch, dropout=0, causal=False, scale=1 (Q pre-scaled)", flush=True)
    print("Compilation, search and tuning are excluded from final comparison timing.", flush=True)

    sizes = spec.sizes
    op = spec.op
    inputs = spec.inputs
    grad_inputs = tuple(t for t in inputs if t.requires_grad)
    cotangent = spec.cotangent
    primary_reference = spec.references["torch_eager"]
    target = replace(hardware, worker_count=1)
    problem = PlanningProblem(op.lower(), cpu_analytical_target(target), sizes)
    expected = primary_reference(*inputs)
    expected_gradients = torch.autograd.grad(expected, grad_inputs, cotangent)
    functions: dict[str, Callable[..., torch.Tensor]] = dict(spec.references)
    baseline_count = len(functions)
    records = {}
    chosen = list(spec.candidates)
    if args.only:
        unknown = set(args.only) - {name for name, _ in chosen}
        if unknown:
            parser.error(f"unknown candidates for {args.workload}: {sorted(unknown)}")
        chosen = [(name, candidate) for name, candidate in chosen if name in args.only]
    analytical_searches = {}
    if args.analytical_shortlist:
        for threads in args.threads:
            analytical = PlanningProblem(op.lower(), cpu_analytical_target(
                replace(hardware, worker_count=threads)), sizes)
            search_start = time.perf_counter()
            sweep = analytical.sweep(backward=True, max_candidates=args.max_candidates)
            search_seconds = time.perf_counter() - search_start
            selected = sweep.shortlist(args.analytical_shortlist, per_family=0)
            analytical_searches[str(threads)] = {
                "candidate_count": len(sweep.estimates), "truncated": sweep.truncated,
                "elapsed_seconds": search_seconds, "evaluation": dict(sweep.evaluation_metadata),
                "model": dict(sweep.model_metadata),
                "selected": [e.candidate.to_dict() for e in selected],
            }
            print(f"Analytical threads={threads}: {len(sweep.estimates)} candidates; "
                  f"truncated={sweep.truncated}; search={search_seconds:.3f}s", flush=True)
            chosen.extend((f"analytical_t{threads}_{i}", e.candidate)
                          for i, e in enumerate(selected, 1))
    for name, candidate in chosen:
        print(f"Compiling {name}: {candidate.to_dict()}", flush=True)
        start = time.perf_counter()
        try:
            executable = compile_cpu_candidate(op, problem, candidate, target=target)
            _validate_outputs(
                executable, inputs, grad_inputs, cotangent,
                expected, expected_gradients, rtol=spec.rtol, atol=spec.atol,
            )
        except Exception as error:
            records[name] = {"candidate": candidate.to_dict(), "failure": f"{type(error).__name__}: {error}"}
            print(f"FAILED {name}: {error}", flush=True)
            continue
        functions[name] = executable
        records[name] = {
            "candidate": candidate.to_dict(), "compile_seconds": time.perf_counter() - start,
            "gradient_commits": {g.input_name: g.commit_mode.value for g in executable.backward_program.gradients},
        }
        print(f"Validated {name} ({records[name]['compile_seconds']:.1f}s)", flush=True)
    report: dict[str, object] = {
        "workload": spec.name, "sizes": sizes, "dtype": "float32", "iterations": args.iterations,
        "validation": "outputs and random-cotangent input VJPs",
        "hardware": asdict(hardware), "hardware_details": detected, "torch_version": torch.__version__,
        "aten_cpu_capability": torch.backends.cpu.get_cpu_capability(), "candidates": records,
        "analytical_searches": analytical_searches, "tuning_searches": {}, "results": {},
    }
    if spec.metadata:
        report.update(spec.metadata)
    if len(functions) == baseline_count and not args.tune_shortlist:
        if args.json:
            args.json.write_text(json.dumps(report, indent=2) + "\n")
        raise RuntimeError("no experimental candidate compiled and validated")
    fixed_functions = dict(functions)
    for threads in args.threads:
        torch.set_num_threads(threads)
        functions = dict(fixed_functions)
        if args.tune_shortlist:
            backend = CpuBackend()
            tuning_target = replace(hardware, worker_count=threads)
            search_start = time.perf_counter()
            analysis = analyze(op, sizes, backend=backend, hardware=tuning_target,
                backward=True, stagewise=True, max_candidates=args.max_candidates)
            search_seconds = time.perf_counter() - search_start
            print(f"Staged analytical threads={threads}: {len(analysis.sweep.estimates)} candidates; "
                  f"truncated={analysis.sweep.truncated}; search={search_seconds:.3f}s", flush=True)
            print(f"Tuning threads={threads}: up to {args.tune_shortlist} choices per stage/interface; "
                  f"iterations={args.tune_iterations}; embed has one CPU implementation", flush=True)
            tuning_start = time.perf_counter()
            tuned = tune_report(analysis, inputs, reference=primary_reference,
                execution=backend.execution_adapter(), backward=True,
                candidate_count=args.tune_shortlist, per_family=0,
                warmup=args.tune_warmup, iterations=args.tune_iterations,
                rtol=spec.rtol, atol=spec.atol)
            tuning_seconds = time.perf_counter() - tuning_start
            name = f"tuned_t{threads}"
            functions[name] = tuned.executable
            records[name] = {"candidate": tuned.selected.to_dict(), "mode": tuned.mode,
                             "tuned_threads": threads}
            report["tuning_searches"][str(threads)] = {  # type: ignore[index]
                **tuned.to_dict(), "search_seconds": search_seconds,
                "tuning_seconds": tuning_seconds, "warmup": args.tune_warmup,
                "iterations": args.tune_iterations,
                "analytical": {"candidate_count": len(analysis.sweep.estimates),
                    "truncated": analysis.sweep.truncated,
                    "evaluation": dict(analysis.sweep.evaluation_metadata),
                    "model": dict(analysis.sweep.model_metadata)},
            }
            for slot in dict.fromkeys(m.slot for m in tuned.stage_measurements):
                measurements = [m for m in tuned.stage_measurements if m.slot == slot]
                successful = sum(m.seconds is not None for m in measurements)
                print(f"  Measured {slot}: {successful}/{len(measurements)} candidates", flush=True)
            for stage in tuned.selected_stages:
                measurement = next(m for m in tuned.stage_measurements if m.key == stage.key)
                print(f"  Selected {stage.slot}: {dict(stage.parameters)}; "
                      f"{measurement.seconds * 1e3:.4f} ms", flush=True)
            if args.json:
                args.json.write_text(json.dumps(report, indent=2) + "\n")
        rng = random.Random(42)
        # Parallel execution must satisfy the same random-cotangent checks.
        for name, function in functions.items():
            _validate_outputs(
                function, inputs, grad_inputs, cotangent,
                expected, expected_gradients, rtol=spec.rtol, atol=spec.atol,
            )
        timing = {}
        for mode in ("forward", "forward_backward"):
            def run(function):
                if mode == "forward":
                    with torch.no_grad():
                        function(*inputs)
                else:
                    value = function(*inputs)
                    torch.autograd.grad(value, grad_inputs, cotangent)
            for _ in range(args.warmup):
                for function in functions.values():
                    run(function)
            samples = {name: [] for name in functions}
            for _ in range(args.iterations):
                order = list(functions)
                rng.shuffle(order)
                for name in order:
                    start = time.perf_counter()
                    run(functions[name])
                    samples[name].append(time.perf_counter() - start)
            timing[mode] = {}
            for name, values in samples.items():
                timing[mode][name] = {"median_ms": statistics.median(values) * 1e3,
                                      "p25_ms": sorted(values)[len(values) // 4] * 1e3,
                                      "p75_ms": sorted(values)[3 * len(values) // 4] * 1e3}
            baseline = timing[mode]["torch_eager"]["median_ms"]
            baselines = [("eager", baseline)]
            header = f"threads={threads} {mode}: eager={baseline:.4f} ms"
            if "torch_sdpa" in timing[mode]:
                sdpa_baseline = timing[mode]["torch_sdpa"]["median_ms"]
                baselines.append(("SDPA", sdpa_baseline))
                header += f"; SDPA={sdpa_baseline:.4f} ms"
            print(header, flush=True)
            for name in sorted(functions, key=lambda n: timing[mode][n]["median_ms"]):
                value = timing[mode][name]["median_ms"]
                timing[mode][name]["speedup_over_eager"] = baseline / value
                if "torch_sdpa" in timing[mode]:
                    timing[mode][name]["speedup_over_sdpa"] = timing[mode]["torch_sdpa"]["median_ms"] / value
                print(f"  {name}: {value:.4f} ms ({_format_speedups(value, baselines)})", flush=True)
        report["results"][str(threads)] = timing  # type: ignore[index]
        if args.json:
            args.json.write_text(json.dumps(report, indent=2) + "\n")
    if args.json:
        args.json.write_text(json.dumps(report, indent=2) + "\n")
        print(f"Report: {args.json}", flush=True)


if __name__ == "__main__":
    main()
