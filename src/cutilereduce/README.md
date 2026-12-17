# `cutilereduce`

You describe **what** a fold, scan, or fused scan-fold computes — its inputs,
maps, and algebra(s) — and the compiler decides **how**: backward, tiling,
loops, kernel boundaries, storage, and write strategy. Correctness comes from
the algebra's laws; performance from the planner and backend.

Design rationale and longer worked examples are in [DESIGN.md](DESIGN.md);
analytical planning and tuning details are in [PLANNING.md](PLANNING.md).

**Scope:** commutative and non-commutative folds (`@fold`), differentiable
inclusive scans (`@scan`), and SRAM-fused scan-folds (`@scan_fold`), with
forward and reverse-mode LGP backward written in the named-axis DSL.
Multi-operator DAG planning, multi-device execution, and order-sensitive
numerics remain future milestones.

## What you write

| Piece | Form | Meaning |
|---|---|---|
| `FoldSpec` / `ScanSpec` / `ScanFoldSpec` | `inputs={name: TensorSpec(axes, dtype)}`, `batch_axes`, `fold_axes` / `scan_axis`, optional `inner_axes` | Axes express *dependence*, not layout. `fold_axes` are eliminated by the fold algebra; `scan_axis` is scanned in order (`ScanFoldSpec` fuses a scan along `scan_axis` with a commutative fold along `fold_axis`). `.shape_polynomial()` summarizes the problem domain. |
| `map` (`to_factor` / `to_scan_factor` / `to_fold_factor`) | `(inputs) -> S` (or `(inputs, scan_state) -> F` in `ScanFold`), optional `FoldFactor(value, where=mask)` | One logical interaction in the scoped tensor DSL. A masked factor *is* the semantic identity (zero cotangent). |
| `read` (`to_output`) | `(S) -> O` (default identity; bare `TensorValue` returns auto-wrap) | What the caller observes. Unobserved fields are pruned from backward. |
| `algebra` | built-in (`Add`, `LogSumExp`, `LogWeightedSum`, `LogScaledSumMonoid`, `LogPolarComplexProduct`, `Affine`, `AffineLWS`, `Product(...)`) or a custom `FoldAlgebra` | How factors combine. |
| `precision` | optional `PrecisionPolicy(...)` | Explicit contraction operand/accumulator dtypes and rounding policy, kept orthogonal to algebra semantics. |

```python
from cutilereduce import (
    CuTileBackend, CuTileTarget, FoldSpec, LogWeightedSum, PrecisionPolicy,
    TensorSpec, compile, fold, jit_fold, tune,
)
from cutilereduce.algebra.lws import LWSFactor
from cutilereduce.ir import contract

@fold(spec=spec, algebra=LogWeightedSum(dtype="float32"),
      read=lambda semantic: semantic.value, precision=precision)
def op(inputs):
    return LWSFactor(
        log_weight=contract(inputs["query"], inputs["key"], over=("dqk",), dtype="float32"),
        value=inputs["value"].cast("float32"),
    )

hardware = CuTileTarget.detect(  # explicit discovery at the application boundary
    contraction_flops_per_second=2.25e14,
    scalar_ops_per_second=5.6e13,
    transcendental_ops_per_second=7.0e12,
    bytes_per_second=9.6e11,
)
backend = CuTileBackend()
f = compile(op, sizes, backend=backend, hardware=hardware, backward=True)
# Or shape-polymorphic cached dispatch across dynamic batch/fold extents:
fast_op = jit_fold(op, backend=backend, hardware=hardware, backward=True)
# Optional: disjoint stagewise analytical shortlist, validation, and empirical tuning.
result = tune(op, sizes, inputs, backend=backend, hardware=hardware,
              reference=reference, backward=True, candidate_count=8, per_family=2)
```

**You never write:** backward code, tile sizes, loops, kernels, layouts, or
store/atomic decisions. Schedule choices may be *overridden*, never required.

## Defining an algebra (optional)

```text
@record             typed carrier record deriving TensorStructure automatically
Monoid[T]           structure, identity(), combine(left, right), commutative
                    lower_fold / lower_fold_accumulate / lower_scan   optional
FoldAlgebra[S,E,A]  semantic: Monoid S        what the map produces
                    execution: Monoid E       numerically useful carrier
                    accumulator: semigroup A  combines embedded cotangents
                    Phi: S→E   Psi: E→S
                    embed:    E × S* → A
                    finalize: [E_prefix ×] S × A → S*
                    finalize_context: NONE | PREFIX
verify_algebra(...) property-based law checker (associativity, identity,
                    commutativity, homomorphism, lower_fold/scan, backward VJP)
```

A `TensorField` (or `@record` field annotation) declares the *inner* axes that
belong to one algebra element (e.g. `LogWeightedSum(("dv",))`: one weighting
shared by a `dv`-vector payload). Values may carry further axes; algebra
operations execute under an implicit `trace_scope`, act pointwise over every
axis they do not eliminate, and never see batch axes, tiles, or the map.

## Your obligations

1. `combine` is associative and `identity` exact; a fully masked fold returns
   the identity without NaNs.
2. An optimized fold equals `fold_E ∘ Phi` applied factorwise — **not**
   `Phi ∘ fold_S` — and is valid over *any* sub-region, not only the full fold.
3. `embed`/`finalize` give the true gradient of `Psi ∘ fold`. `S.commutative`
   requires `finalize_context=NONE`.
4. `E.commutative` is declared honestly; the planner reorders partial carriers
   only when it is true.
5. Invalid mathematical domains are yours to avoid.
6. Floating-point expressions may be reassociated or contracted.

## Pipeline and ownership

| Stage | Package | In → Out | Owns | Never |
|---|---|---|---|---|
| Trace | `compiler` | `FoldOperator` / `ScanOperator` / `ScanFoldOperator` → `*Program` | Symbolic regions (fold, scan, and dual-LGP scan-fold regions), map VJPs, commutativity facts | Sizes, target, storage |
| Optimize | `ir` | `TensorProgram` → `TensorProgram` / `RegionPlan` | Simplification, DCE, tile-local axis aliasing (`rename_axis`), contraction discovery/views (`ContractionPlan`), `PrecisionPolicy`, tile-mask guards (`TileMaskGuard`), target-neutral `InnerAxisPlan` / `ChunkedFrontierPlan` decompositions, and intra-tile fusion/liveness/buffer reuse (`RegionPlan`) | Materialization beyond declared outputs |
| Plan | `planning` | `*Program` → `ScheduleSpace` / `PrimitivePlan` | Hardware-independent templates and the canonical primitive stage vocabulary (`MapStage`, `FoldStage`, `MapFoldStage`, `ScanStage`, `MapScanStage`, `ChunkedFrontierStage`), scan & scan-fold planners (`planning/scan.py`, `planning/scan_fold.py`), owner/loop partitions, resident vs streamed inputs, store vs atomic commits | Blocks, warps, threads, SIMD |
| Specialize | `backends/<t>` | template + sizes + target → `Implementation` | Concrete tiles, program counts, buffers, `PrimitivePlan` lowering, selection | Semantics or algebra |
| Emit / run | `backends/<t>` | `Implementation` → callable | Codegen, compilation, launch, autograd binding | Silent fallbacks |

## Invariants

- **Dependencies point one way:** backends → planning → compiler → algebra → IR.
- **No hidden materialization.** Only inputs, declared outputs, saved `E`, and
  planner-chosen buffers become memory; broadcasts stay lazy.
- **A region is not a kernel.** Region boundaries are logical; kernel and stage
  boundaries come only from the schedule.
- **Masking ≠ padding.** User masks map to the *semantic* identity; tiling
  out-of-bounds lanes map to the *execution* identity and belong to the planner.
- **Forward and backward are planned separately.** Prefix-free backward
  composes with any forward plan; prefix-dependent backward requires a forward
  plan that persists compatible checkpoints.
- **Unsupported is an explicit error** — no placeholder or numerically
  unstable substitutions (e.g. `log1p`/`expm1` on cuTile).

## Public surface

The top-level module exports operator/algebra authoring (`@fold`, `@scan`,
`@scan_fold`, `@record`, `FoldSpec`, `ScanSpec`, `ScanFoldSpec`,
`PrecisionPolicy`, `verify_algebra`), core scoped tensor DSL types,
`CpuBackend` / `CpuTarget`, `CuTileBackend` / `CuTileTarget`, and unified
`analyze` / `compile` / `jit_fold` / `tune` entry points (dispatching across
`FoldOperator`, `ScanOperator`, and `ScanFoldOperator`). Compilation selects
analytically; tuning is explicit. Both return autograd-compatible execution when
backward is requested and supported.

Inspection and overrides live in their owning packages: `planning.analysis` for
candidates/reports, `planning.driver` for report selection/tuning,
`planning.primitives` (`PrimitivePlan`) and `planning.ssa` (`TiledStage`) for
scheduled IR, `ir.region_plan` / `ir.contraction` for intra-tile plans, and
each backend's emission modules for generated source.

## Analytical planning and tuning

`PlanningProblem` derives symbolic region costs from the IR and composes them
with parameterized `PrimitivePlan` schedules. It supports CPU-only analytical sweeps, resource
pruning, empirical CPU/cuTile tuning, and saved concrete decisions. See
[PLANNING.md](PLANNING.md) for formulas, assumptions, examples, and backend limits.

## Status

| | Reference | CPU | cuTile |
|---|---|---|---|
| Forward: full / online | ✓ | ✓ | ✓ |
| Forward: partial / checkpoint | ✓ | ✓ | ✓ |
| Forward: intra-tile tree | ✓ | ✓ | ✗ |
| Forward: inner-axis K-tiling & 2-stage chunked-frontier | ✓ | ✗ | ✓ |
| Backward: prefix-free (single-kernel & 2-stage chunked-frontier) | ✓ | ✓ (single-kernel) | ✓ |
| Backward: prefix-dependent (`MapScanStage`) | ✓ | ✓ | ✓ |
| Differentiable `Scan` (`@scan`, forward + LGP suffix-scan backward) | ✓ | ✗ | ✓ |
| Fused `ScanFold` (`@scan_fold`, SRAM wide state + dual-LGP backward) | ✓ | ✗ | ✓ |
| Vectorized `lower_scan` (`rename_axis` + triangular `ct.mma` / `cumsum`) | ✓ | ✓ | ✓ |
| Launch + autograd runtime + tuning | — | ✓ (folds) | ✓ |

Not yet supported: multi-operator DAG fusion/planning; multi-device distributed
scheduling; CPU codegen for `@scan` / `@scan_fold`; VJPs outside the current
DSL subset; automatic derivation of fused fold-accumulate updates; numerical
rewrite policies (strict order, compensated sums).

### Extension contracts

Algebra authors supply `@record` carriers, identity/combine, execution conversions
and embed/finalize using the scoped tensor DSL, verified with `verify_algebra`.
Backend authors supply specialization, legal schedule domains/constraints,
realization into `PrimitivePlan`, physical region refinements, compilation and
an execution/timing adapter.

The shared planner enumerates choices. Shared cost visitors analyze the
canonical `PrimitivePlan` (`MapStage`, `FoldStage`, `MapFoldStage`,
`ScanStage`, `MapScanStage`, `ChunkedFrontierStage`), combining region
work/dependencies with repetition, storage and commits across both symbolic and
concrete schedules. Backends specialize physical cost rules without replacing
the entire costing system. Analytical selection retains the implementations that
empirical tuning later compiles; emission does not independently choose a new
schedule.

Hardware descriptions are separate from model policy. `CpuTarget` describes CPU
resources; `CuTileTarget` describes a single GPU (SMs, SMEM/SM, L2 size, and
optional throughput priors). `BackendModel` in `planning.analysis` holds
estimator assumptions and scheduling capabilities. `ExecutionTarget` in
`planning.target` is a low-level tile-binding capability record, with no cost
hooks or selection methods.

Multi-operator DAG planning and distributed execution remain future milestones.
Scope names and dependency/ownership accounting can support hierarchical
placement later; they do not imply an implemented cluster/node/device scheduler.
CuTile GPU execution, stagewise tuning, scans, fused scan-folds, and accuracy
are verified on RTX 5080 (`sm_120`); see [benchmarks/experimental_cutile/rtx5080/report.md](../../benchmarks/experimental_cutile/rtx5080/report.md).
