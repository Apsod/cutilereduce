# CutileReduce

CutileReduce is an algebra-driven, multi-target compiler for memory-efficient
tiled reductions (monoidal folds) with automatic forward and backward
generation. You describe **what** a fold computes — its named-axis inputs, a
logical map, and an associative algebra — and the compiler decides **how**:
backward VJPs, tiling, loops, intra-tile fusion, buffer reuse, and write
strategy.

## Documentation

- [Package overview & API contract](src/cutilereduce/README.md) — `@fold`, `FoldSpec`, built-in algebras, `PrecisionPolicy`, and extension contracts.
- [Design notes](src/cutilereduce/DESIGN.md) — IR layers, scoped tensor DSL, autodiff, and backend architecture.
- [Analytical planning & tuning](src/cutilereduce/PLANNING.md) — `PlanningProblem`, `PrimitivePlan`, `TiledStage` SSA, CPU/CuTile cost models, and stagewise autotuning.
- [Structural accounting](src/cutilereduce/ACCOUNTING.md) — `RegionFacts`, `ScheduleDomain`, and write ownership.

## Quick Example

```python
from cutilereduce import (
    CpuBackend, CpuTarget, FoldSpec, LogWeightedSum,
    TensorSpec, compile, fold, jit_fold, tune,
)
from cutilereduce.algebra.lws import LWSFactor
from cutilereduce.ir import contract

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
def attention(inputs):
    return LWSFactor(
        log_weight=contract(inputs["query"], inputs["key"], over=("dqk",)),
        value=inputs["value"],
    )

sizes = {"h": 1, "l": 1024, "r": 1024, "dqk": 64, "dv": 64}
fn = compile(attention, sizes, backend=CpuBackend(), hardware=CpuTarget.detect(), backward=True)
```

## Architecture

- **`cutilereduce.core`**: Symbolic expressions, polynomials, and accounting measures.
- **`cutilereduce.ir`**: Named-axis SSA (`TensorProgram`, `TensorRegion`), reverse-mode `vjp`, `PrecisionPolicy`, algebraic/mask passes (`TileMaskGuard`), target-neutral intra-tile `RegionPlan` (fusion, row pipelines, liveness, buffer reuse), and `ContractionPlan`.
- **`cutilereduce.algebra`**: Built-in monoids & fold algebras (`Add`, `LogSumExp`, `LogWeightedSum`, `Affine`, `AffineLWS`, `Product`, `SemidirectProduct`) and law verification (`verify_algebra`).
- **`cutilereduce.compiler`**: `@fold`, `FoldSpec`, `FoldOperator`, lowering to closed symbolic `TensorRegion`s.
- **`cutilereduce.planning`**: Schedule templates, 5-primitive `PrimitivePlan`, `TiledStage` SSA, analytical cost sweeps, and stagewise tuning.
- **`cutilereduce.backends`**:
  - `reference.py`: Pure-PyTorch oracle interpreter.
  - `cpu/`: Native C++ `at::vec` SIMD + 16-row L1 strip-mining, OpenMP loops, in-place ATen GEMMs, and `load_inline` autograd runtime.
  - `cutile/`: `@ct.kernel` / `@ct.function` emitter, `ct.mma` with FP32 persistent/atomic gradient accumulation, and CuTile launch runtime.

## Running Tests, Examples, and Benchmarks

```console
# Lint (ruff), test suite (pytest), and static typecheck (ty)
make quality

# CPU multi-workload benchmark (attention, causal_attention, xentropy, attention_matmul)
make bench_cpu BENCH_CPU_WORKLOAD=attention
make bench_cpu BENCH_CPU_WORKLOAD=xentropy BENCH_CPU_LENGTH=1024 BENCH_CPU_DIMENSION=256

# Target-free analytical planning & accounting examples
uv run -m examples.planning --backend cutile --length 1024 --backward --json /tmp/sweep.json
uv run -m examples.accounting
uv run -m examples.attention --length 4096 --right 4096 --validate
```
