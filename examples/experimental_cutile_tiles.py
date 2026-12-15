"""Compare CUDA attention references with a fixed and tuned cuTile plan.

Run with ``make bench_cuda`` or ``uv run -m examples.experimental_cutile_tiles``.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import platform

import torch

from cutilereduce.experimental import (
    ContractionPrecision,
    FoldMaps,
    FoldOperator,
    FoldSpec,
    LogWeightedSum,
    StructuredValue,
    TensorSpec,
)
from cutilereduce.experimental.backends.cutile.backend import CuTileBackend
from cutilereduce.experimental.backends.cutile.execution import CuTileExecution
from cutilereduce.experimental.backends.cutile.target import CuTileTarget
from cutilereduce.experimental.planning.analysis import ScheduleCandidate
from cutilereduce.experimental.planning.driver import analyze, tune_report


def _positive(value: str) -> int:
    result = int(value)
    if result <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return result


def _nonnegative(value: str) -> int:
    result = int(value)
    if result < 0:
        raise argparse.ArgumentTypeError("must be nonnegative")
    return result


def attention_operator() -> FoldOperator:
    precision = ContractionPrecision(
        operand_dtype="bfloat16",
        accumulator_dtype="float32",
        allow_operand_rounding=True,
    )
    spec = FoldSpec(
        inputs={
            "query": TensorSpec(("h", "l", "g", "dqk"), "bfloat16"),
            "key": TensorSpec(("h", "r", "dqk"), "bfloat16"),
            "value": TensorSpec(("h", "r", "dv"), "bfloat16"),
        },
        batch_axes=("h", "l", "g"),
        fold_axes=("r",),
    )

    def factor(ctx, inputs):
        return StructuredValue({
            "log_weight": ctx.contract(
                inputs["query"], inputs["key"], over=("dqk",), dtype="float32",
                precision=precision,
            ),
            "value": ctx.cast(inputs["value"], "float32"),
        })

    return FoldOperator(
        spec,
        LogWeightedSum(("dv",), contraction_precision=precision),
        FoldMaps(factor, lambda ctx, state: StructuredValue({"value": state["value"]})),
    )


def eager_reference(query, key, value):
    scores = torch.einsum("hlgd,hrd->hlgr", query.float(), key.float())
    return torch.einsum("hlgr,hrv->hlgv", scores.softmax(-1), value.float())


def sdpa_reference(query, key, value):
    h, length, g, d = query.shape
    r = key.shape[1]
    q = query.permute(0, 2, 1, 3).reshape(1, h * g, length, d)
    k = key.reshape(1, h, r, d)
    v = value.reshape(1, h, r, value.shape[-1])
    output = torch.nn.functional.scaled_dot_product_attention(
        q, k, v, enable_gqa=True, scale=1.0, dropout_p=0.0
    )
    return output.reshape(h, g, length, value.shape[-1]).permute(0, 2, 1, 3).float()


def hardware_report(device_index: int):
    properties = torch.cuda.get_device_properties(device_index)
    architecture = f"sm_{properties.major}{properties.minor}"
    hardware = CuTileTarget(
        architecture,
        properties.multi_processor_count,
        contraction_flops_per_second=1e13,
        scalar_ops_per_second=1e12,
        transcendental_ops_per_second=1e11,
        bytes_per_second=1e12,
    )
    details = asdict(hardware) | {
        "name": properties.name,
        "total_memory": properties.total_memory,
        "device_index": device_index,
        "platform": platform.platform(),
    }
    return hardware, details


def _check(output, expected, *, label):
    try:
        torch.testing.assert_close(output, expected, rtol=5e-2, atol=7e-2)
    except AssertionError as error:
        raise AssertionError(f"{label} output check failed: {error}") from error


def _check_gradients(function, inputs, cotangent, expected, *, label):
    output = function(*inputs)
    actual = torch.autograd.grad(output, inputs, cotangent, allow_unused=True)
    for index, (value, wanted) in enumerate(zip(actual, expected, strict=True)):
        value = torch.zeros_like(inputs[index]) if value is None else value
        torch.testing.assert_close(
            value, wanted, rtol=5e-2, atol=7e-2, check_dtype=False,
            msg=f"{label} gradient {index} differs from eager reference",
        )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--length", type=_positive, default=1024)
    parser.add_argument("--right", type=_positive)
    parser.add_argument("--dimension", type=_positive, default=128)
    parser.add_argument("--heads", type=_positive, default=4)
    parser.add_argument("--groups", type=_positive, default=8)
    parser.add_argument("--device", type=_nonnegative, default=0)
    parser.add_argument("--iterations", type=_positive, default=100)
    parser.add_argument("--warmup", type=_nonnegative, default=10)
    parser.add_argument("--tune-shortlist", type=_nonnegative, default=5)
    parser.add_argument("--tune-iterations", type=_positive, default=10)
    parser.add_argument("--tune-warmup", type=_nonnegative, default=2)
    parser.add_argument("--max-candidates", type=_positive, default=100_000)
    parser.add_argument("--forward-only", action="store_true",
                        help="skip backward validation and timings")
    parser.add_argument("--json", type=Path, default=Path("results/bench_cuda.json"))
    args = parser.parse_args(argv)
    if not torch.cuda.is_available():
        raise RuntimeError("bench_cuda requires a CUDA-capable PyTorch installation")
    if args.device >= torch.cuda.device_count():
        parser.error(f"CUDA device {args.device} is unavailable")

    torch.cuda.set_device(args.device)
    device = torch.device("cuda", args.device)
    torch.manual_seed(42)
    right = args.right or args.length
    sizes = {"h": args.heads, "l": args.length, "g": args.groups,
             "r": right, "dqk": args.dimension, "dv": args.dimension}
    hardware, details = hardware_report(args.device)
    operator = attention_operator()
    inputs = (
        (torch.randn((args.heads, args.length, args.groups, args.dimension),
                     device=device, dtype=torch.bfloat16)
         * args.dimension ** -0.25).requires_grad_(),
        (torch.randn((args.heads, right, args.dimension),
                     device=device, dtype=torch.bfloat16)
         * args.dimension ** -0.25).requires_grad_(),
        torch.randn((args.heads, right, args.dimension), device=device,
                    dtype=torch.bfloat16, requires_grad=True),
    )
    training = not args.forward_only
    cotangent = torch.randn(
        (args.heads, args.length, args.groups, args.dimension),
        device=device, dtype=torch.float32,
    ) if training else None

    # The eager reference intentionally materializes scores; avoid retaining its
    # autograd graph while keeping the same workload and output for checks.
    with torch.no_grad():
        expected = eager_reference(*inputs)
    expected_gradients = None
    if training:
        expected_gradients = torch.autograd.grad(
            eager_reference(*inputs), inputs, cotangent
        )

    functions = {"torch_eager": eager_reference, "torch_sdpa": sdpa_reference}
    records = {}
    report = {
        "sizes": sizes,
        "dtype": "bfloat16 inputs, float32 accumulation/output",
        "hardware": details,
        "torch_version": torch.__version__,
        "validation": "outputs" + (" and random-cotangent VJPs" if training else " (forward only)"),
        "iterations": args.iterations,
        "candidates": records,
        "results": {},
    }

    params = {"tile.h": 1, "tile.l": min(128, args.length),
              "tile.g": 1, "tile.r": min(128, right)}
    baseline = ScheduleCandidate(
        "online", tuple(sorted(params.items())), training,
        "r" if training else None,
    )
    backend = CuTileBackend()
    print(f"CUDA device: {json.dumps(details)}", flush=True)
    print(f"Workload: {sizes}; training={training}", flush=True)
    fixed = analyze(operator, sizes, backend=backend, hardware=hardware,
                    backward=training, candidates=[baseline])
    compiled = fixed.backend.compile(fixed.realize(baseline))
    output = compiled(*inputs)
    _check(output, expected, label="cuTile baseline")
    functions["cutile_baseline"] = compiled
    records["cutile_baseline"] = {"candidate": baseline.to_dict(), "validated": True}

    if args.tune_shortlist:
        analysis = analyze(operator, sizes, backend=backend, hardware=hardware,
                           backward=training, stagewise=training,
                           max_candidates=args.max_candidates)
        tuning = tune_report(
            analysis, inputs, reference=eager_reference,
            execution=backend.execution_adapter(), backward=training,
            candidate_count=args.tune_shortlist, per_family=0,
            warmup=args.tune_warmup, iterations=args.tune_iterations,
            rtol=5e-2, atol=7e-2,
        )
        _check(tuning.executable(*inputs), expected, label="tuned cuTile")
        functions["cutile_tuned"] = tuning.executable
        records["cutile_tuned"] = {
            "candidate": tuning.selected.to_dict(), "mode": tuning.mode,
            "selected_stages": [stage.slot for stage in tuning.selected_stages],
            "validated": True,
        }
        report["tuning"] = {
            **tuning.to_dict(),
            "analytical": {
                "candidate_count": len(analysis.sweep.estimates),
                "truncated": analysis.sweep.truncated,
                "evaluation": dict(analysis.sweep.evaluation_metadata),
                "model": dict(analysis.sweep.model_metadata),
            },
        }
        for stage in tuning.selected_stages:
            measurement = next(m for m in tuning.stage_measurements if m.key == stage.key)
            print(f"Selected {stage.slot}: {dict(stage.parameters)}; "
                  f"{measurement.seconds * 1e3:.4f} ms", flush=True)

    for name, function in functions.items():
        with torch.no_grad():
            _check(function(*inputs), expected, label=name)
        if training:
            _check_gradients(function, inputs, cotangent, expected_gradients,
                             label=name)
        print(f"Validated {name}", flush=True)

    execution = CuTileExecution()
    modes = ("forward",) if args.forward_only else ("forward", "forward_backward")
    for mode in modes:
        timing = {}
        for name, function in functions.items():
            def run(function=function):
                if mode == "forward":
                    with torch.no_grad():
                        function(*inputs)
                else:
                    output = function(*inputs)
                    torch.autograd.grad(
                        output, inputs, cotangent, allow_unused=True
                    )

            seconds = execution.measure_stage(
                run, inputs, warmup=args.warmup, iterations=args.iterations
            )
            timing[name] = {"median_ms": seconds * 1e3}
        baseline_eager = timing["torch_eager"]["median_ms"]
        baseline_sdpa = timing["torch_sdpa"]["median_ms"]
        for values in timing.values():
            values["speedup_over_eager"] = baseline_eager / values["median_ms"]
            values["speedup_over_sdpa"] = baseline_sdpa / values["median_ms"]
        report["results"][mode] = timing
        print(f"{mode}: " + ", ".join(
            f"{name}={result['median_ms']:.4f} ms"
            for name, result in sorted(timing.items(), key=lambda item: item[1]["median_ms"])
        ), flush=True)

    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(report, indent=2, default=str) + "\n")
    print(f"Report: {args.json}", flush=True)


if __name__ == "__main__":
    main()
