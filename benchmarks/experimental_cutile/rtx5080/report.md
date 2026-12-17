# CuTile RTX 5080 Benchmark Report

Measured on **2026-12-15** (commutative folds) and **2026-12-17** (scans and
fused scan-folds) on an **NVIDIA GeForce RTX 5080** (`sm_120`, 84 SMs,
16 GB VRAM, 64 MB L2, 102,400 B SMEM/SM) with Python 3.13.7, PyTorch
`2.10.0+cu130`, and `cuda-tile==1.8.1` (`tileiras 13.2`).

## Methodology

- **Precision & Accuracy Reference:** All workloads use `bfloat16` inputs with
  `PrecisionPolicy(matmul_operand_dtype="bfloat16", matmul_accumulator_dtype="float32", allow_matmul_rounding=True)`
  and `float32` outputs/accumulators. Numerical accuracy (`max_err`) is verified
  against an **FP32 PyTorch reference** (same `bfloat16` inputs cast via
  `.float()` before all ops; leaf gradients cast back to `bfloat16` by PyTorch
  autograd).
- **Speed Baseline (`Ref`):** Native **BF16 PyTorch** paths — cuDNN
  `F.scaled_dot_product_attention` for `attention` / `causal_attention`, BF16
  `einsum` for `attention_matmul`, and `F.cross_entropy((x @ w.T).float(), ...)`
  for `xentropy`.
- **Auto-Planner (`Auto`):** Zero-tuning disjoint stagewise analytical selection
  via `analyze(..., backend=CuTileBackend(), hardware=hw, backward=True, stagewise=True)`
  using `CuTileCostModel` (`cutile_pipelined_v3`, L2- & SMEM-aware) with rate
  priors (`225 TFLOP/s` MMA, `56 TOP/s` scalar, `7 TOP/s` transcendental,
  `960 GB/s` HBM/GDDR7, detected 64 MB L2).
- **Shortlist Empirical Tuning (`Tuned`):** Disjoint stagewise tuning via
  `tune_report(..., candidate_count=8, per_family=2)` — forward, `embed`, and
  `finalize` are timed independently and composed over artifact contracts.
  Single-kernel pure-store stages use `cuda.tile.tune.exhaustive_search(..., flush_l2=True)`;
  multi-kernel / atomic stages and reference baselines use L2-flushed adaptive
  lower-band `[10%..60%]` trimmed-CI timing (`CuTileExecution(flush_l2=True)`).
  Every shortlisted stage (`132 / 132` across all 6 workloads) compiled and
  passed validation with zero failures.

---

## Summary Table (`fwd / bwd / total`, ms)

| Workload | Shape | Plan / Tune (shortlist) | Auto (`fwd / bwd / tot`) | Tuned (`fwd / bwd / tot`) | PyTorch BF16 Ref (`fwd / bwd / tot`) | Tuned vs. Ref | Tuned vs. Auto | Max Error (`y` / `grads`) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **`attention`** | `H=8, L=2048, R=2048, d=128` | `3.7s / 28.2s` (21) | `0.413 / 1.006 / 1.419` | **`0.314 / 0.973 / 1.287`** | `0.225 / 0.550 / 0.775` | `1.66×` (`1.40×` fwd) | `1.10×` | `1.24e-5` / `4.88e-4` |
| **`causal_attention`** | `H=8, L=2048, R=2048, d=128` | `4.1s / 27.1s` (21) | `0.236 / 0.850 / 1.086` | **`0.209 / 0.747 / 0.956`** | `0.164 / 0.307 / 0.471` | `2.03×` (`1.27×` fwd) | `1.14×` | `2.41e-4` / `1.56e-2` |
| **`attention` (wide `dv`)** | `H=8, L=2048, R=2048, dqk=128, dv=512` | `4.7s / 70.7s` (21) | `2.983 / 2.551 / 5.534` | **`0.851 / 1.993 / 2.844`** | `1.445 / 9.702 / 11.147` | **`0.26×` (3.92× faster)** | `1.95×` | `1.40e-5` / `4.88e-4` |
| **`attention_matmul`** | `L=256, R=256, K=512, dq=64, dv=64` | `4.0s / 76.3s` (24) | `3.191 / 2.359 / 5.549` | **`0.427 / 1.887 / 2.315`** | `1.474 / 3.614 / 5.089` | **`0.45×` (2.20× faster)** | `2.40×` | `3.48e-5` / `7.81e-3` |
| **`attention_matmul` (wide `dv`)** | `L=256, R=256, K=512, dq=64, dv=256` | `5.6s / 245.0s` (24) | `1.026 / 33.803 / 34.829` | **`0.800 / 2.713 / 3.513`** | `1.558 / 3.878 / 5.436` | **`0.65×` (1.55× faster)** | `9.91×` | `3.25e-5` / `7.81e-3` |
| **`xentropy`** | `L=2048, D=4096, V=16384` | `1.5s / 48.7s` (21) | `3.259 / 12.620 / 15.879` | **`2.745 / 10.133 / 12.878`** | `2.946 / 5.780 / 8.727` | `1.48×` (**`0.93×` fwd**) | `1.23×` | `3.81e-6` / `3.91e-3` |

Every workload and individual stage is strictly monotonic (`Tuned < Auto` on
forward, backward, and total).

---

## Per-Workload Breakdown

### 1. `attention` (`H=8, L=2048, R=2048, dqk=128, dv=128`)

- **Search space:** `3,804` analytical candidates → `2,305` unique stages → `21` shortlisted (`8` forward, `5` embed, `8` finalize).
- **Auto selected:** `online` fwd `(tile.h=1, tile.l=64, tile.r=32)` + `embed_tile.l=16` + `backward_frontier=2` `(backward_tile.l=64, backward_tile.r=64, chunk.l=1024, chunk.r=1024)`.
- **Tuned selected:** `online` fwd `(tile.h=1, tile.l=32, tile.r=64)` (`0.314 ms`) + `embed_tile.l=128` (`0.028 ms`) + `backward_frontier=2` `(backward_tile.l=64, backward_tile.r=64, chunk.l=1024, chunk.r=1024)` (`0.944 ms`).
- **Stage highlights:** `backward_frontier=2` (`1.011 ms` stage time) beat single-kernel `loop=l` (`2.508 ms`) and `loop=r` (`2.670 ms`) by **2.5×**.

### 2. `causal_attention` (`H=8, L=2048, R=2048, dqk=128, dv=128`)

- **Search space:** `3,804` candidates → `2,305` unique stages → `21` shortlisted.
- **Auto selected:** `online` fwd `(1, 64, 32)` + `embed_tile.l=16` + `backward_frontier=2` `(64, 64, chunk.l=1024, chunk.r=1024)`.
- **Tuned selected:** `online` fwd `(1, 32, 64)` (`0.209 ms`) + `embed_tile.l=128` (`0.028 ms`) + single-kernel `loop=r` `(64, 16)` (`0.719 ms`).
- **Stage highlights:** Single-kernel `loop=r` (`0.728 ms`) slightly edged out `backward_frontier=2` (`0.840 ms`) on causal attention because single-kernel `loop=r` tightens the loop upper bound directly via `_monotonic_loop_upper_bound`, whereas `backward_frontier=2` Stage 2 currently checks `if guard2:` inside the full chunk loop.

### 3. `attention` wide `dv=512` (`H=8, L=2048, R=2048, dqk=128, dv=512`)

- **Search space:** `14,488` candidates → `8,810` unique stages → `21` shortlisted.
- **Auto selected:** `forward_frontier=2` `(tile.h=1, tile.l=64, tile.r=32, tile.dv=128, forward_chunk.h=1)` + `embed_tile.l=16` + `backward_frontier=2` `(64, 64, dv=64, chunk=1024)`.
- **Tuned selected:** `online` fwd `(1, 32, 32)` (`0.851 ms`) + `embed_tile.l=64` (`0.140 ms`) + `backward_frontier=2` `(32, 128, dv=64, chunk=1024)` (`1.853 ms`).
- **Stage highlights:** Total training time (`2.844 ms`) is **3.92× faster** than PyTorch SDPA (`11.147 ms`). `forward_frontier=2` `(tile.l=64, tile.r=64, tile.dv=128)` also beat PyTorch forward (`0.907 ms` vs. `1.445 ms`), just behind `online (32, 32)` (`0.873 ms`). In backward, `backward_frontier=2` (`1.791 ms`) beat single-kernel `loop=l` (`5.390 ms`) by **3.0×**.

### 4. `attention_matmul` (`L=256, R=256, K=512, dq=64, dv=64`)

- **Search space:** `7,450` candidates → `5,290` unique stages → `24` shortlisted (`8` per slot).
- **Auto selected:** `forward_frontier=2` `(16, 16, 16, forward_chunk.l=128, forward_chunk.r=128)` + `embed_tile.l=1` + `backward_frontier=2` `(16, 16, 16, chunk.l=128, chunk.r=128)`.
- **Tuned selected:** `online` fwd `(16, 16, 16)` (`0.427 ms`) + `embed_tile=(1, 64)` (`0.048 ms`) + `backward_frontier=2` `(16, 16, 16, chunk.l=128)` (`1.839 ms`).
- **Stage highlights:** **2.20× faster** than PyTorch (`2.315 ms` vs. `5.089 ms`). Disjoint composition paired `online` forward (`0.427 ms`) with `backward_frontier=2` (`1.839 ms`, vs. `3.108 ms` single-kernel `loop=l`).

### 5. `attention_matmul` wide `dv=256` (`L=256, R=256, K=512, dq=64, dv=256`)

- **Search space:** `26,773` candidates → `19,485` unique stages → `24` shortlisted.
- **Auto selected:** `forward_frontier=2` `(16, 16, k=16, dv=32, forward_chunk=128)` + `embed_tile.l=1` + `backward_frontier=2` `(16, 16, k=16, dv=16, chunk=128)`.
- **Tuned selected:** **`forward_frontier=2` `(16, 16, k=32, dv=32, forward_chunk=128)` (`0.800 ms`)** + `embed_tile=(128, 1)` (`0.204 ms`) + **`backward_frontier=2` `(16, 16, k=16, dv=32, chunk=128)` (`2.509 ms`)**.
- **Stage highlights:** Both forward and backward won with **2-stage chunked-frontier**, achieving **`3.513 ms`** (**1.55× faster** than PyTorch `5.436 ms`). In forward, `forward_frontier=2` (`0.800 ms`) avoided the ~10 ms SMEM/register spill of single-kernel `forward_frontier=1`; in backward, shortlist tuning avoided Auto's spilling `backward_tile.dv=16` (`33.6 ms` → `2.51 ms`, **13.4×** faster) and beat single-kernel `loop=r` (`4.959 ms`) by **1.98×**.

### 6. `xentropy` (`L=2048, D=4096, V=16384`)

- **Search space:** `6,625` candidates → `3,605` unique stages → `21` shortlisted.
- **Auto selected:** `partial_fold` `(p=128, tile.l=128, tile.v=128, tile.d=32)` + `embed_tile.l=32` + `backward_frontier=2` `(backward_tile.l=64, backward_tile.v=128, backward_tile.d=64, chunk.l=1024)`.
- **Tuned selected:** `partial_fold` `(p=128, tile.l=64, tile.v=128, tile.d=64)` (**`2.745 ms`, 1.07× faster than PyTorch `2.946 ms`**) + `embed_tile.l=32` (`0.004 ms`, pass-through aliased) + `backward_frontier=2` `(backward_tile.l=128, backward_tile.v=64, backward_tile.d=64, chunk.l=1024)` (`10.129 ms`).

---

## Observations & Next Opportunities

1. **Cost-model blind spots identified:**
   - `attention_matmul dv=256` backward: `backward_tile.dv=16` spilled registers (`33.6 ms` vs. `2.51 ms` at `dv=32`).
   - `attention dv=512` & `attention_matmul dv=64` forward: `forward_frontier=2` underestimated Stage-2 double-accumulator pressure (`state` + `ct.mma` output live simultaneously) and multi-kernel launch cost.
   - `xentropy` forward: `tile.d=64` (`2.75 ms`) beat `tile.d=32` (`3.26 ms`), suggesting extending the `k/32` MMA knee / K-loop overhead model toward `k/64`.
2. **Codegen opportunities:**
   - Tightening `k_outer` loop bounds in `backward_frontier=2` Stage 2 for causal masks (currently `if guard2:` inside the full chunk loop).
   - Fusing `LogWeightedSum` rescaling into `ct.mma(..., acc)` in forward Stage 2 to halve accumulator register pressure on wide `dv`.
   - Sweeping CuTile compiler hints (`occupancy`, `num_ctas`) via `cuda.tile.tune.exhaustive_search(..., hints_fn=...)` on shortlisted kernels.

---

## Differentiable Scans & Fused Scan-Fold (`2026-12-17`)

Measured on the same RTX 5080 (`sm_120`, FP32 inputs and accumulators, CUDA-event
timing over 20 steady-state iterations after 5 warmups, accuracy verified against
PyTorch references) using first-class `@scan` and `@scan_fold` operators with
SSD-style vectorized `lower_scan` (`rename_axis` + triangular `ct.mma`) and
unnormalized `LogScaledSumMonoid` LGP accumulators.

### Fused Mamba-Style Scan-Fold (`Affine × Add`) vs. PyTorch Chunked-SSD

Compares CutileReduce's fused `ScanFoldOperator` (wide `(B, N, R, D)` scan state
and backward accumulator stay strictly tile-local in SRAM; only chunk-boundary
checkpoints hit HBM) against a PyTorch chunked-SSD baseline (`matmul(L, u)`
compiled with `torch.compile` and eager):

| Shape `(B, N, R, D)` | Wide State | Saved HBM | CuTile Serial Scan (`tot`, ms) | **CuTile Vectorized (`fwd / bwd / tot`, ms)** | PyTorch `compile` SSD (ms / Peak VRAM) | PyTorch Eager (ms) | Vectorized vs. `compile` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `8×128×512×16` | `32.0 MB` | `2.38 MB` (`13.5×`) | `0.875` | **`0.242 / 0.356 / 0.599`** *(0.412 in example)* | `1.291` (`237.8 MB`) | `11.488` | **`2.16×` faster**, `15.5×` less VRAM |
| `8×128×1024×32` | `128.0 MB` | `9.25 MB` (`13.8×`) | `5.367` | **`0.663 / 1.149 / 1.812`** | `4.299` (`667.0 MB`) | `15.562` | **`2.37×` faster**, `17.9×` less VRAM |
| `4×256×2048×16` | `128.0 MB` | `9.00 MB` (`14.2×`) | `2.791` | **`0.687 / 1.043 / 1.730`** | `6.213` (`945.6 MB`) | `25.318` | **`3.59×` faster**, `16.0×` less VRAM |

**Per-kernel profile on `8×128×1024×32` (`tile.b=1, tile.n=4, tile.r=16`):**

| Stage | Serial `ct.where` Fallback (ms) | Vectorized `lower_scan` + `LogScaledSumMonoid` (ms) | Speedup |
| :--- | ---: | ---: | ---: |
| `scan_partial_fold` | `0.196` | `0.202` | `0.97×` |
| `scan_partials` | `0.025` | `0.016` | `1.56×` |
| `scan_fold_inner` | `0.331` | `0.342` | `0.97×` |
| `fold_partials_project` | `0.026` | `0.010` | `2.60×` |
| `embed_fold_vjp` | `0.015` | `0.001` | `15.0×` |
| `embed_scan_fold_partials` | `0.255` | `0.234` | `1.09×` |
| `suffix_scan_partials` | `0.035` | `0.019` | `1.84×` |
| **`finalize_scan_fold_vjp`** | **`4.542`** | **`0.910`** | **`4.99×`** |

Replacing the dual serial `ct.where` loops and per-step `log`/division in `A_S`
with `rename_axis` + triangular `ct.mma` + `LogScaledSumMonoid` cut the
dominant `finalize_scan_fold_vjp` kernel by **5.0×** without modifying
`ScanFoldOperator` or its codegen.

### Nonlinear Scan-Fold (`AffineLWS × LogWeightedSum`) & Standalone `Scan`

Because `AffineLWS` combines log-weighted softmax states nonlinearly across time
and folds them nonlinearly across `N`, it has no linear-SSM matmul shortcut in
PyTorch; CutileReduce fuses both log-space carriers in SRAM:

| Workload | Shape | CuTile (`fwd / bwd / tot`, ms) | PyTorch Online Recurrence (ms) | Speedup / Memory |
| :--- | :--- | ---: | ---: | :--- |
| `AffineLWS × LogWeightedSum` | `4×64×256×16` | **`0.152 / 0.401 / 0.553`** | `135.863` (`16.1 MB`) | **`246×` faster** (`10.9×` checkpoint reduction) |
| `AffineLWS × LogWeightedSum` | `4×128×512×16` | **`0.282 / 0.536 / 0.819`** | `270.979` (`63.7 MB`) | **`331×` faster** (`6.5×` less VRAM) |
| Standalone `Affine` `@scan` | `B=32, R=512, D=32` | **`0.066` tot** (`tile.b=2, tile.r=32`) | — | `32×` smaller saved state vs. full `E[B, R, D]` |
