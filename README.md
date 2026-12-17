# CutileReduce

CutileReduce is an algebra-driven compiler for memory-efficient tiled reductions
(monoidal **folds**), differentiable **scans**, and fused **scan-folds** (such as
Mamba-style and nonlinear log-space state-space models) targeting NVIDIA **CUDA
Tile (`cuda.tile`)** GPUs, with automatic forward and reverse-mode LGP backward
generation. You describe **what** an operator computes — its named-axis inputs,
logical maps, and associative algebra(s) — and the compiler derives **how**:
backward VJPs, outer and inner tiling, 2-stage chunked-frontier schedules,
SRAM-resident scan-fold fusion, L2-aware analytical planning, and autotuning.

## Quick Example (CuTile GPU)

```python
import torch
import torch.nn.functional as F
from cutilereduce import (
    CuTileBackend, CuTileTarget, FoldSpec, LogWeightedSum,
    PrecisionPolicy, TensorSpec, compile, fold, tune,
)
from cutilereduce.algebra.lws import LWSFactor
from cutilereduce.ir import cast, contract

spec = FoldSpec(
    {
        "query": TensorSpec(("h", "l", "dqk"), "bfloat16"),
        "key": TensorSpec(("h", "r", "dqk"), "bfloat16"),
        "value": TensorSpec(("h", "r", "dv"), "bfloat16"),
    },
    batch_axes=("h", "l"),
    fold_axes=("r",),
)

@fold(
    spec=spec,
    algebra=LogWeightedSum(("dv",)),
    read=lambda s: s.value,
    precision=PrecisionPolicy(
        matmul_operand_dtype="bfloat16",
        matmul_accumulator_dtype="float32",
        allow_matmul_rounding=True,
    ),
)
def attention(inputs):
    return LWSFactor(
        log_weight=contract(inputs["query"], inputs["key"], over=("dqk",), dtype="float32")
        * (128.0 ** -0.5),
        value=cast(inputs["value"], "float32"),
    )

sizes = {"h": 8, "l": 2048, "r": 2048, "dqk": 128, "dv": 128}
hardware = CuTileTarget.detect(
    contraction_flops_per_second=2.25e14,
    scalar_ops_per_second=5.6e13,
    transcendental_ops_per_second=7.0e12,
    bytes_per_second=9.6e11,
)
backend = CuTileBackend()

# 1) Zero-tuning stagewise analytical compile (forward + backward autograd)
fn = compile(attention, sizes, backend=backend, hardware=hardware, backward=True)

q = (torch.randn(8, 2048, 128, device="cuda") * 0.1).to(torch.bfloat16).requires_grad_(True)
k = (torch.randn(8, 2048, 128, device="cuda") * 0.1).to(torch.bfloat16).requires_grad_(True)
v = (torch.randn(8, 2048, 128, device="cuda") * 0.1).to(torch.bfloat16).requires_grad_(True)
y = fn(q, k, v)
y.backward(torch.randn_like(y))

# 2) Optional disjoint shortlist empirical tuning (forward / embed / finalize tuned independently)
ref = lambda q, k, v: F.scaled_dot_product_attention(
    q.float().unsqueeze(0), k.float().unsqueeze(0), v.float().unsqueeze(0)
).squeeze(0)
tuned = tune(
    attention, sizes, (q, k, v),
    backend=backend, hardware=hardware, reference=ref,
    backward=True, candidate_count=8, per_family=2, rtol=5e-2, atol=5e-2,
)
y_tuned = tuned.executable(q, k, v)
```

## CuTile Backend Highlights

- **Forward & Backward 2-Stage Chunked-Frontier Schedules (`forward_frontier=2`, `backward_frontier=2`)**:
  Decomposes high-SMEM or wide-inner-dimension folds into an atomic-free 2-stage
  pipeline inside a serial multi-axis outer-chunk loop (`forward_chunk.<axis>`,
  `chunk.<axis>`), keeping frontier intermediates (`P`, `dS`, `W`) in L2 cache
  with automatic storage narrowing (`float32 → bfloat16` when every Stage-2
  consumer is a BF16 MMA) and double-buffered scalar carrier updates across fold
  chunks.
- **Inner-Axis Tiling**: K-tiling over reduced inner dimensions (e.g., `dqk`, `d`)
  and grid-parallel tiling over free inner dimensions (e.g., `dv`), with fused
  permuted 3D `ct.mma` accumulation inside K-loops and 2D group-M CTA swizzling.
- **Schedule Families**: Supports single-pass `online`, partitioned `partial_fold`,
  ordered `partial_scan_checkpoints` (for prefix-dependent algebras like `Affine` /
  `AffineLWS`), chunked-frontier schedules, first-class chunked `@scan`
  (with $O(R/T_R)$ checkpointing and LGP reverse suffix-scan backward), and fused
  `@scan_fold` (keeping wide `(B, N, R, D)` scan states and accumulators strictly
  in SRAM across both forward and dual-LGP backward).
- **SSD-Style Vectorized `lower_scan`**: Built-in monoids (`Affine`, `AffineLWS`,
  `LogWeightedSum`, `LogSumExp`, `LogScaledSumMonoid`, `Add`, `LogPolar`) lower
  intra-tile forward and reverse scans via tile-local axis aliasing
  (`rename_axis`) + triangular `ct.mma` / `ct.cumsum` with zero serial scatter
  loops.
- **L2- & SMEM-Aware Analytical Planner + Disjoint Stagewise Autotuning**:
  `CuTileCostModel` models Tensor Core MMA tile efficiency, SMEM residency and
  occupancy, pipelined stream/compute overlap, and L2 broadcast vs. chunk scratch
  residency. Forward, `embed`, and `finalize` stages are searched and empirically
  tuned independently and composed over artifact contracts, using
  `cuda.tile.tune.exhaustive_search` for single-kernel stages and L2-flushed
  adaptive trimmed-CI timing for multi-kernel stages.

## RTX 5080 Benchmark Snapshot

Measured on an NVIDIA GeForce RTX 5080 (`sm_120`, BF16 inputs, FP32 accumulation,
L2-flushed timings, accuracy verified against FP32 PyTorch references) with
disjoint stagewise shortlist tuning (`candidate_count=8, per_family=2`; full
per-stage breakdown in [benchmarks/experimental_cutile/rtx5080/report.md](benchmarks/experimental_cutile/rtx5080/report.md)):

| Workload | Shape | Tuned (`fwd / bwd / tot`, ms) | PyTorch BF16 Ref (`fwd / bwd / tot`, ms) | vs. PyTorch |
| :--- | :--- | :--- | :--- | :--- |
| `attention` | `H=8, L=2048, R=2048, d=128` | `0.314 / 0.973 / 1.287` | `0.225 / 0.550 / 0.775` (cuDNN SDPA) | `1.66×` (`1.40×` fwd) |
| `causal_attention` | `H=8, L=2048, R=2048, d=128` | `0.209 / 0.747 / 0.956` | `0.164 / 0.307 / 0.471` (cuDNN SDPA) | `2.03×` (`1.27×` fwd) |
| `attention` (wide `dv`) | `H=8, L=2048, R=2048, dqk=128, dv=512` | `0.851 / 1.993 / 2.844` | `1.445 / 9.702 / 11.147` (SDPA) | **`0.26×` (3.92× faster)** |
| `attention_matmul` | `L=256, R=256, K=512, dq=64, dv=64` | `0.427 / 1.887 / 2.315` | `1.474 / 3.614 / 5.089` | **`0.45×` (2.20× faster)** |
| `attention_matmul` (wide `dv`) | `L=256, R=256, K=512, dq=64, dv=256` | `0.800 / 2.713 / 3.513` | `1.558 / 3.878 / 5.436` | **`0.65×` (1.55× faster)** |
| `xentropy` | `L=2048, D=4096, V=16384` | `2.745 / 10.133 / 12.878` | `2.946 / 5.780 / 8.727` | `1.48×` (**`0.93×` fwd**) |
| `mamba_scan_fold` *(FP32)* | `B=8, N=128, R=1024, D=32` | `0.663 / 1.149 / 1.812` | `4.299` (`torch.compile` SSD) | **`0.42×` (2.37× faster, 17.9× less VRAM)** |
| `mamba_scan_fold` *(FP32)* | `B=4, N=256, R=2048, D=16` | `0.687 / 1.043 / 1.730` | `6.213` (`torch.compile` SSD) | **`0.28×` (3.59× faster, 16.0× less VRAM)** |
| `affine_lws_scan_fold` *(FP32)* | `B=4, N=128, R=512, D=16` | `0.282 / 0.536 / 0.819` | `270.979` (PyTorch online) | **`331×` faster** (`6.5×` less VRAM) |

## Architecture

- **`cutilereduce.core`**: Symbolic expressions, polynomials, and accounting measures.
- **`cutilereduce.ir`**: Named-axis SSA (`TensorProgram`, `TensorRegion`), tile-local axis aliasing (`rename_axis`), `uint32` modular arithmetic, reverse-mode `vjp`, `PrecisionPolicy`, constant/mask passes (`TileMaskGuard`), contraction planning (`ContractionPlan`), and target-neutral `InnerAxisPlan` / `ChunkedFrontierPlan` decompositions.
- **`cutilereduce.algebra`**: Built-in monoids & fold algebras (`Add`, `LogSumExp`, `LogWeightedSum`, `LogScaledSumMonoid`, `LogPolarComplexProduct`, `Affine`, `AffineLWS`, `Product`, `SemidirectProduct`), SSD-style vectorized `lower_scan`, and property-based law verification (`verify_algebra` covering fold-LGP, scan-LGP, and `lower_scan`).
- **`cutilereduce.compiler`**: `@fold` (`FoldSpec`, `FoldOperator`), `@scan` (`ScanSpec`, `ScanOperator`), and `@scan_fold` (`ScanFoldSpec`, `ScanFoldOperator`), lowering to closed symbolic `TensorRegion`s.
- **`cutilereduce.planning`**: Schedule templates, canonical primitive stages (`MapStage`, `FoldStage`, `MapFoldStage`, `ScanStage`, `MapScanStage`, `ChunkedFrontierStage`), `TiledStage` SSA, batched NumPy analytical sweeps, disjoint stagewise fold tuning, and scan / scan-fold planners (`planning/scan.py`, `planning/scan_fold.py`).
- **`cutilereduce.backends`**:
  - `cutile/`: Primary GPU backend — `@ct.kernel` / `@ct.function` emitters for folds (`_codegen_forward`, `_codegen_backward`, `_codegen_frontier`), scans (`_codegen_scan`), and fused scan-folds (`_codegen_scan_fold`), `ct.mma` contractions, `CuTileCostModel`, `cuda.tile.tune.exhaustive_search` + L2-flushed adaptive benchmarking, and PyTorch autograd runtimes.
  - `cpu/`: Secondary native C++ backend (`CpuBackend`, `CpuTarget`) for folds using `at::vec` SIMD, L1 strip-mining, OpenMP loops, and `load_inline` autograd execution.
  - `reference.py`: Pure-PyTorch oracle interpreter for all primitive stages (folds, chunked-frontier, scans, and scan-folds).

## Documentation

- [Package overview & API contract](src/cutilereduce/README.md) — `@fold`, `FoldSpec`, built-in algebras, `PrecisionPolicy`, and extension contracts.
- [Design notes](src/cutilereduce/DESIGN.md) — IR layers, scoped tensor DSL, autodiff, and backend architecture.
- [Analytical planning & tuning](src/cutilereduce/PLANNING.md) — `PlanningProblem`, `PrimitivePlan`, `TiledStage` SSA, cost models, and stagewise autotuning.
- [Structural accounting](src/cutilereduce/ACCOUNTING.md) — `RegionFacts`, `ScheduleDomain`, and write ownership.

## Requirements, Tests, and Examples

Requires Python ≥ 3.13, PyTorch with CUDA, and `cuda-tile[tileiras]==1.8.1` (see [pyproject.toml](pyproject.toml)).

```console
# Lint (ruff), test suite (pytest), and static typecheck (ty)
make quality

# CuTile chunked-frontier & GPU correctness tests
PYTHONPATH=src:. uv run pytest -v tests/test_chunked_frontier.py

# Target-free analytical planning & accounting examples
uv run -m examples.planning --backend cutile --length 1024 --backward --json /tmp/sweep.json
uv run -m examples.accounting
uv run -m examples.attention --length 4096 --right 4096 --validate

# Non-commutative folds, differentiable scans, and fused Mamba / nonlinear scan-folds (CuTile GPU)
PYTHONPATH=src:. uv run python -m examples.affine_fold
PYTHONPATH=src:. uv run python -m examples.affine_scan
PYTHONPATH=src:. uv run python -m examples.mamba_scan_fold

# CPU backend benchmark (optional)
make bench_cpu BENCH_CPU_WORKLOAD=attention
```
