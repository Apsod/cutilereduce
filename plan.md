# Implementation Plan: Reformulated `cutilereduce.experimental` Refactor

## Goal Description

Execute an incremental, bottom-up refactor of [`src/cutilereduce/experimental`](src/cutilereduce/experimental) on a dedicated git branch off clean `experimental` (`ef449e2`, stashing uncommitted working-tree WIP while keeping `plan.md`) around three interlocking ideas:

1. **The 3-Part User Specification:** An ML researcher specifies **(a)** a `FoldAlgebra`, **(b)** a pointwise `map` over `(batch, fold)` coordinates (plus an optional `read` epilogue defaulting to identity), and **(c)** a typed `FoldSpec` partitioning axes into `(batch, fold, inner)` with an inspectable `.shape_polynomial()`—keeping mixed-precision rules (`PrecisionPolicy`) outside the mathematical algebra.
2. **Ergonomic Expression & Carrier Authoring (Decision 1B):** Re-entrant scoped builder resolution (`trace_scope`) + operand-derived builder resolution + rich `TensorValue` methods and full PyTorch/JAX-style symbolic comparisons (`<, <=, >, >=, ==, !=` plus `.same_node()`) + typed `@record` algebra values, compiling down to the dependency-free [`TensorProgram`](src/cutilereduce/experimental/ir/core.py) SSA IR and canonical leaf paths.
3. **Pure 5-Primitive Scheduled Stage IR in `planning/` (Decision 2B):** Replace `BoundExecution` and `TiledExecution` in `planning/` with a single canonical `PrimitivePlan` over five stage archetypes (`Map`, `Fold`, `MapFold`, `Scan`, `MapScan`) parameterized by shape-derived `(LocalLifetime, CommitMode)` and `FoldMode` (`FULL | ONLINE | INTRA_TREE`)—treating backward `embed` as `Map` and `finalize` as multi-output `MapFold` / `MapScan` under `Add` with `STORE` or `ATOMIC_ADD_RELAXED` commits.

---

## Locked Design Decisions & Audit Findings

Auditing [`ir/core.py`](src/cutilereduce/experimental/ir/core.py), [`ir/autodiff.py`](src/cutilereduce/experimental/ir/autodiff.py), [`algebra/lws.py`](src/cutilereduce/experimental/algebra/lws.py), [`algebra/lowering.py`](src/cutilereduce/experimental/algebra/lowering.py), [`planning/backend.py`](src/cutilereduce/experimental/planning/backend.py), [`planning/execution_cost.py`](src/cutilereduce/experimental/planning/execution_cost.py), [`planning/parametric.py`](src/cutilereduce/experimental/planning/parametric.py), [`backends/cpu/`](src/cutilereduce/experimental/backends/cpu), and [`backends/cutile/regions.py`](src/cutilereduce/experimental/backends/cutile/regions.py) resolved seven concrete technical issues and all three open questions:

### 1. Symbolic `TensorValue` Comparisons (`==` / `!=` via Decision 1B) & Scoped Builder Safety
* **Audit Finding A:** Compiler passes (`ir/passes.py`, `ir/autodiff.py`, `ir/cost.py`) key maps by integer `node_id: int`, and `algebra/` / `compiler/` key maps by `str` or leaf-path `tuple[str, ...]`; `TensorValue` is never used as a `dict` key, `set` member, or `in list` target anywhere in `src/` or `tests/`. Meanwhile, keeping `@dataclass` structural `==` while making `<, <=, >, >=` symbolic creates a silent bug: `axis_index("r") == target` or `x == 0` silently returns Python `False` (and `if x == 0:` silently takes the `else` branch at trace time instead of hitting `TensorValue.__bool__`).
* **Audit Finding B:** `algebra/lowering.py:_combine_region` constructs a **nested** `TensorBuilder` while an outer `TensorBuilder` is active. Using a flat `ContextVar` when operands already carry `operand.builder` cross-contaminates outer and inner `TensorProgram`s.
* **Locked Decision (1B):**
  1. `TensorValue` uses `@dataclass(frozen=True, eq=False)` and implements symbolic `<, <=, >, >=, ==, !=` (emitting `compare_less`, `compare_less_equal`, `compare_greater`, `compare_greater_equal`, `compare_equal`, `compare_not_equal` when compared against `TensorValue | int | float | bool`, and returning `NotImplemented` for `None` or unrelated objects), alongside `.eq()`, `.ne()`, and `.same_node(other)` for explicit SSA node identity.
  2. Enforce strict `bool` vs `int | float` literal validation in `TensorBuilder.compare` so Python `True` is never coerced to `1.0` on numeric tensors, and set `eq=False` on `@record` carrier dataclasses so carrier equality never calls `bool(TensorValue)`.
  3. Derive the builder from `TensorValue` operands whenever at least one operand is a `TensorValue` (verifying consistency with any active `trace_scope`), and use a re-entrant `with trace_scope(ctx):` stack strictly for nullary constructors (`constant`, `full`, `zeros`, `axis_index`).

### 2. Single-Branch Scalar Coercion in `where` & Inner-Axis Identity Validation
* **Flaw:** In `where(cond, 1.0, 0.0)`, `cond` has `dtype="bool"`, so the numeric dtype (`float32` vs `bfloat16` vs `float64`) cannot be inferred. Furthermore, in `Monoid.identity()`, returning a 0-D scalar `0.0` for a payload field with `inner_axes=("dv",)` fails `TensorStructure.validate` (`missing inner axes ['dv']`).
* **Fix:** `where(cond, x, y)` coerces a scalar branch when the other branch is a `TensorValue` (or accepts an explicit `dtype=` keyword). `TensorField` gains `.zeros()` / `.full(value)` helpers using the active `trace_scope` so `identity()` stays concise while preserving `inner_axes`.

### 3. Kind-Aware `PrecisionPolicy` & CuTile `batched_dot` Non-MMA Lowering
* **Flaw:** Applying `PrecisionPolicy(operand_dtype="bfloat16", allow_operand_rounding=True)` globally to all contractions would round `LogWeightedSum.embed`'s FP32 `batched_dot` (`dO · O`, where `lhs_free=(), rhs_free=()`), degrading backward softmax accuracy. Conversely, `ir/autodiff.py:_contract_vjp` and `LogWeightedSum.finalize` currently emit backward contractions with `precision=None`, **and** `backends/cutile/regions.py:_contract` unconditionally emits `ct.mma(...)` even for `m=1, n=1` `batched_dot` contractions.
* **Fix:**
  1. Make `PrecisionPolicy` **contraction-kind aware**: matrix contractions (`gemm`, `batched_gemm`) receive MMA precision rules across forward, `finalize`, and VJP (`_contract_vjp`), while vector reductions (`dot`, `batched_dot`, `gemv`, `batched_gemv`) retain exact FP32 multiply-reduce.
  2. Fix `backends/cutile/regions.py:_contract` so `dot` / `batched_dot` (and non-MMA shapes) lower to aligned elementwise multiply + `ct.sum` (plus accumulator addition for `contract_accumulate`) instead of `ct.mma`.

### 4. `FoldSpec` Axis Partitioning, Derived `.shape_polynomial()`, & Auto-Bound `inner_axes`
* **Flaw:** Collapsing `FoldSpec` into an unnamed algebraic `Polynomial` merges distinct inputs with identical axes (e.g., $K_{h,r,d} + V_{h,r,d} = 2 h r d$ when $d_{qk} = d_v = d$), losing per-input names, dtypes, and `differentiable` flags. Meanwhile, users repeat inner axes in both `FoldSpec` and `LogWeightedSum(("dv",))` / `Affine(("d",))`.
* **Fix:** `FoldSpec` explicitly partitions axes into `(batch_axes, fold_axes, inner_axes)` (inferring `inner_axes = all_input_axes - (batch ∪ fold)` when omitted) and exposes `.shape_polynomial()` as a derived symbolic inspection view. Built-in single-payload algebras (`LogWeightedSum()`, `Affine()`, `AffineLWS()`) allow `value_axes=None` and bind their payload `inner_axes` automatically during `lower()` from `factor_field.axes - (batch ∪ fold)`.

### 5. Pure 5-Primitive Scheduled Stage IR in `planning/` (Decision 2B)
* **Audit Finding:** `BoundPlan` and `BoundExecution` are not exported in `cutilereduce.experimental.__all__`; outside `backends/cpu/`, their only caller is `PythonSumBackend` in [`tests/test_experimental_backend_contract.py`](tests/test_experimental_backend_contract.py). Maintaining both `BoundExecution` and `TiledExecution` in `planning/` duplicated cost visitors in `execution_cost.py` and symbolic lifters in `parametric.py`. Meanwhile, single-tile `fused_tree` (`tile == extent, partitions == 1`) won on CPU because `map_fold` avoids `online`'s redundant `identity()` init + zero-rescale.
* **Locked Decision (2B):**
  1. Define the **5 Primitive Stage Archetypes** (`MapStage`, `FoldStage`, `MapFoldStage`, `ScanStage`, `MapScanStage`) and `PrimitivePlan` as the **sole** `Implementation.execution` type in `planning/`.
  2. Give `MapFoldStage` an explicit `FoldMode` (`FULL` single-tile `map_fold` with no carry when `tile == extent`, `ONLINE` loop carry via `map_fold_combine`, or `INTRA_TREE` chunk tree) plus optional fused `epilogue_region` (`project_output`).
  3. Remove `planning/bound.py`, `BoundExecution`, and `TiledExecution` from `planning/`; move CPU's C++ loop-tree representation privately into `backends/cpu/_loops.py` so C++ OpenMP/SIMD emission needs no risky rewrite while `planning/` has a single cost visitor (`analyze_primitive_plan`) and single parametric CSE lifter verified 100% against `tests/fixtures/experimental_cost_parity.json`.
  4. Migrate `PythonSumBackend` in [`tests/test_experimental_backend_contract.py`](tests/test_experimental_backend_contract.py) directly to `PrimitivePlan`.

### 6. Consolidating 4x `Monoid` Fold-Lowering Hooks Into 2
* **Flaw:** `LWSExecutionMonoid` implements four near-identical methods (`lower_fold`, `lower_fold_domain`, `lower_fold_accumulate`, `lower_fold_accumulate_domain`) solely to prevent `domain_valid` `(h, l, g, r)` from broadcasting onto `numerator` `(h, r, dv)`.
* **Fix:** Collapse the four hooks on `Monoid` into **two** (`lower_fold(values, *, fold_axes, domain_valid=None)` and `lower_fold_accumulate(initial, values, *, fold_axes, domain_valid=None)`), cutting ~120 lines of duplicate algebra code while preserving non-broadcasting `domain_valid` masking.

### 7. Canonical Leaf-Path Stability, Zero Implicit Hardware Probing, & Clean Git Baseline
* **Fix:**
  1. `@record` carriers preserve canonical leaf names (`value`, `log_weight`, `maximum`, `normalizer`, `numerator`), and `analyze` / `compile` / `tune` remain free of implicit hardware probing; eager PyTorch dispatch lives on an explicit `jit_fold(op)` wrapper.
  2. Create branch `refactor/experimental-primitives` off `experimental` (`ef449e2`) and stash uncommitted working-tree WIP (`git stash push -u -m "wip: pre-refactor working tree" -- . ':(exclude)plan.md'`), targeting Phase 0 cleanly at `HEAD` (`ef449e2`).

---

## Architecture Diagram

```mermaid
flowchart TD
    subgraph User["User-Facing Surface (Levels 1 & 2)"]
        Spec["FoldSpec: inputs + (batch, fold, inner) + shape_polynomial()"]
        Maps["@fold map (pointwise in batch,fold) + optional read=identity"]
        Alg["FoldAlgebra (S, E, A) authored via @record + trace_scope"]
        Pol["PrecisionPolicy (GEMM vs dot aware, compile-time)"]
    end

    subgraph Frontend["Symbolic Compiler (ir/ + algebra/ + compiler/)"]
        IR["TensorProgram / TensorRegion (Named-Axis SSA)"]
        AD["autodiff.vjp + Passes + RegionFacts"]
        FP["FoldProgram (map_fold, map_fold_combine, project_output, embed, finalize)"]
    end

    subgraph Planner["Unified Planner (planning/)"]
        Prims["PrimitivePlan: Map | Fold | MapFold | Scan | MapScan"]
        Own["FoldMode (FULL|ONLINE|INTRA_TREE) + PERSISTENT|STREAMED x STORE|ATOMIC_ADD"]
        Cost["Single Primitive Cost Visitor + Parametric CSE + Stage DP Tuner"]
    end

    subgraph Backends["Target Backends (backends/)"]
        Ref["Reference Interpreter (executes PrimitivePlan)"]
        CuTile["CuTile Backend (FULL, online, partial+fold, checkpoint+scan, dot fix)"]
        CPU["CPU Backend (explicit CpuEmitContext + private _loops.py C++ emitter)"]
    end

    Spec --> FP
    Maps --> IR
    Alg --> IR
    Pol --> FP
    IR --> AD --> FP
    FP --> Prims --> Own --> Cost
    Cost --> Ref & CuTile & CPU
```

---

## Proposed Changes

Changes are ordered strictly bottom-up (`git baseline` $\to$ `backends` hygiene $\to$ `ir` $\to$ `algebra` $\to$ `compiler` $\to$ `planning` $\to$ `backends`) so every phase lands cleanly with green tests and preserves the AST-enforced layer DAG (`backends -> planning -> compiler -> algebra -> ir`).

### Step 0: Clean Branch & Baseline Verification
- Create branch and stash WIP (keeping `plan.md` in the working tree):
  ```sh
  git switch -c refactor/experimental-primitives
  git stash push -u -m "wip: pre-refactor working tree" -- . ':(exclude)plan.md'
  make quality
  ```

### Phase 0: Backend & Stage-Tuning Hygiene (`backends/cpu/` + `planning/`)
- **`backends/cpu/codegen.py`:** Replace `_realizations: ContextVar` and `_with_realizations` with an explicit `@dataclass(frozen=True) class CpuEmitContext(realizations)` parameter threaded through `emit_cpp_source`, `emit_cpp_backward_source`, and `_emit_region`.
- **`backends/cpu/backend.py` & `runtime.py`:** Add an explicit `region_provider: CpuRegionRealizations` attribute on `CpuBackend` (removing `getattr(program.analytical_target.region_analyzer, "__self__", None)`), and extract `compile_cpu_implementation(implementation, *, region_provider, emit_forward=True)` so `CpuBackend.compile()` does not pass private `_program` / `_forward_scheduled` / `_backward_scheduled` / `_region_realizations` kwargs into public `compile_cpu`.
- **`backends/cpu/stages.py`:** Consume `backend.region_provider` and `CpuEmitContext` instead of importing private `_` helpers across modules.
- **`planning/stages.py` & `planning/stage_tuning.py`:** Add a structured `requires_checkpoints: bool` property on stage artifact representations, replacing `"checkpoints" in repr(a.representation)`.

### Phase 1: Scoped Expression Frontend & Symbolic Comparisons (`ir/`)
- **`ir/core.py`:**
  - Add a re-entrant `trace_scope(builder)` context manager (`ContextVar` tuple stack) and `current_builder()` (used strictly for nullary constructors).
  - Add `_resolve_builder(*values)` deriving `.builder` from `TensorValue` operands and checking consistency against `_BUILDER_STACK` when active.
  - Set `@dataclass(frozen=True, eq=False)` on `TensorValue` and add symbolic comparisons `<`, `<=`, `>`, `>=`, `==`, `!=` (emitting `compare_less`, `compare_less_equal`, `compare_greater`, `compare_greater_equal`, `compare_equal`, `compare_not_equal` against `TensorValue | int | float | bool`, returning `NotImplemented` otherwise), plus `.eq()`, `.ne()`, and `.same_node(other)` (with strict `bool` vs `int | float` literal validation in `TensorBuilder.compare`).
  - Add method forms on `TensorValue` (`.exp()`, `.exp2()`, `.log()`, `.log2()`, `.sqrt()`, `.rsqrt()`, `.sin()`, `.cos()`, `.tanh()`, `.sigmoid()`, `.log1p()`, `.expm1()`, `.clamp(...)`, `.cast(...)`, `.detach()`, `.sum(over)`, `.max(over)`, `.contract(other, over=...)`) and single-branch scalar coercion in `TensorBuilder.where`.
- **`ir/ops_api.py` (new):** Functional namespace (`where`, `contract`, `contract_accumulate`, `reduce_sum`, `reduce_max`, `scan_sum`, `exp`, `exp2`, `log`, `log2`, `sqrt`, `rsqrt`, `minimum`, `maximum`, `logaddexp`, `softplus`, `equal`, `not_equal`, `cast`, `constant`, `full`, `zeros`, `axis_index`, `stop_gradient`).

### Phase 2: Typed `@record` Carriers & Consolidated `Monoid` Hooks (`algebra/`)
- **`algebra/base.py`:**
  - Add `@record` (`@dataclass(frozen=True, eq=False)`) / `AlgebraRecord` supporting both attribute and `["field"]` access, `value_leaves`, region reconstruction, and `TensorStructure` / `CompositeStructure` validation with canonical leaf field names.
  - Add `.zeros()` and `.full(value)` on `TensorField`.
  - Collapse `Monoid` optional fold hooks into `lower_fold(values, *, fold_axes, domain_valid=None)` and `lower_fold_accumulate(initial, values, *, fold_axes, domain_valid=None)`.
  - Support both `(self, ...)` (`ctx`-free) and `(self, ctx, ...)` (compatibility shim) signatures on `PartialSemigroup`, `Monoid`, and `FoldAlgebra` methods, plus optional `inner_axes=None` binding via `algebra.bind_axes(...)`.
- **`algebra/lowering.py`:** Scope nested `_combine_region` and fold/scan lowerings with `with trace_scope(ctx):`.
- **Built-in algebras (`lws.py`, `lse.py`, `add.py`, `affine.py`, `affine_lws.py`, `product.py`, `semidirect.py`):** Migrate to `@record`, the scoped expression API, and consolidated `domain_valid` hooks while preserving exact SSA output and canonical field names.
- **`algebra/testing.py` (new):** Add `verify_algebra(algebra, sizes=..., seed=0)` checking identity, associativity, `lower_fold` / `lower_fold_accumulate` vs repeated `combine` (including ragged and all-masked tiles), and `embed`/`finalize` VJP parity against PyTorch autograd of `Psi ∘ fold` via `backends/reference.py`.

### Phase 3: The 3-Part User Spec & Kind-Aware `PrecisionPolicy` (`compiler/` + `ir/`)
- **`compiler/fold.py`:**
  - Extend `FoldSpec` with explicit `inner_axes: tuple[str, ...] | None = None` (inferred as `all_input_axes - (batch ∪ fold)` when omitted) and `.shape_polynomial() -> Polynomial`.
  - Automatically bind omitted single-payload algebra `inner_axes` from `factor_leaf.axes - (batch ∪ fold)` during lowering.
  - Default `read` (`to_output`) to identity everywhere and accept plain `@record` / `dict` / `TensorValue` returns inside `with trace_scope(ctx):`.
- **`ir/precision.py` (new) & `ir/autodiff.py`:**
  - Introduce `PrecisionPolicy(matmul_operand_dtype, matmul_accumulator_dtype, allow_matmul_rounding)` targeting `gemm` / `batched_gemm` contractions across forward, `finalize`, and `_contract_vjp`, while leaving `dot` / `batched_dot` (`embed`'s `dO · O`) in exact accumulator precision.
  - Keep `contraction_precision` on `LogWeightedSum` as a deprecated compatibility shim in favor of `PrecisionPolicy` passed to `lower()` / `analyze()` / `compile()` / `tune()`.
- **`compiler/operator.py` & `api.py`:** Add `@fold(spec=..., algebra=..., read=None)` decorator and an explicit `jit_fold(op)` PyTorch wrapper (keeping `analyze` / `compile` / `tune` free of implicit hardware probing).

### Phase 4: Pure 5-Primitive Scheduled Stage IR (`planning/`)
- **`planning/primitives.py` (new):** Define `StageKind` (`MAP`, `FOLD`, `MAP_FOLD`, `SCAN`, `MAP_SCAN`), `FoldMode` (`FULL`, `ONLINE`, `INTRA_TREE`), `StageOutput`, `MapStage`, `FoldStage`, `MapFoldStage`, `ScanStage`, `MapScanStage`, and `PrimitivePlan` with optional fused `epilogue_region`.
- **`planning/bound.py` (delete) $\to$ `backends/cpu/_loops.py` (new):** Move CPU's recursive C++ loop tree privately into `backends/cpu/_loops.py`.
- **`planning/backend.py`, `planning/scheduled.py`, `planning/execution_cost.py`, `planning/parametric.py`, `planning/driver.py`:**
  - Remove `BoundExecution` and `TiledExecution`; make `PrimitivePlan` the sole `Implementation.execution` type.
  - Lower forward templates (`full`, `online`, `fused_tree`, `partial_fold`, `partial_scan_checkpoints`) and backward schedules (`embed` = `MapStage`; prefix-free `finalize` = `MapFoldStage(Add)`; prefix-dependent `finalize` = `MapScanStage(E) + Add`) into `PrimitivePlan`.
  - Unify costing in `analyze_primitive_plan` and parametric lifting in `parametric.py` across all 5 stage kinds, verifying 0.0 diff against `tests/fixtures/experimental_cost_parity.json`.
  - Replace `Any` fields in `planning/backend.py` and `hasattr` checks in `planning/driver.py` with typed `Protocol`s.
- **`tests/test_experimental_backend_contract.py`:** Migrate `PythonSumBackend` directly to `PrimitivePlan` (verifying custom backend costing and `extra_parameter_domains` without planner changes) and update CPU forward-only test metadata access.

### Phase 5: Backend Alignment & CuTile Feature Parity (`backends/` + `examples/`)
- **`backends/reference.py`:** Execute `PrimitivePlan` directly across all 5 `StageKind`s (`MapStage`, `FoldStage`, `MapFoldStage` in `FULL`/`ONLINE`/`INTRA_TREE`, `ScanStage`, `MapScanStage`).
- **`backends/cutile/{regions,schedule,codegen,runtime,backend}.py`:**
  - Fix `_contract` in `regions.py` to lower `dot` / `batched_dot` (and non-MMA shapes) via aligned multiply + `ct.sum` rather than `ct.mma`.
  - Migrate `CuTileBackend` onto `PrimitivePlan` and add schedule/codegen/runtime support for `FoldMode.FULL`, two-stage `partial_fold` (`MapFoldStage` $\to$ `FoldStage`), and `partial_scan_checkpoints` + `MapScanStage` prefix-dependent backward (`Affine`, `AffineLWS`).
- **Examples & Housekeeping (`examples/`, `Makefile`, `README.md`, `test/`):**
  - Migrate experimental examples to the 3-part `@fold` + `FoldSpec.shape_polynomial()` + `PrecisionPolicy` API.
  - Reconcile `BENCH_CPU_LENGTH` (`Makefile` vs `README.md`) and remove the empty `test/` directory.

---

## Verification Plan

```sh
# 1. Lint, typecheck, and full test suite (every phase)
make quality

# 2. Enforce one-way package dependency DAG (backends -> planning -> compiler -> algebra -> ir)
PYTHONPATH=. uv run pytest tests/test_experimental_package_structure.py

# 3. Verify frozen analytical cost parity, batched CSE parity, and custom backend contract
PYTHONPATH=. uv run pytest tests/test_experimental_cost_parity.py tests/test_experimental_batched_sweep.py tests/test_experimental_backend_contract.py

# 4. Verify algebra laws and autograd VJP parity across all built-in algebras (Phase 2+)
PYTHONPATH=. uv run pytest tests/test_experimental_algebra_laws.py

# 5. Short end-to-end CPU attention validation + benchmark smoke run
make bench_cpu BENCH_CPU_LENGTH=64 BENCH_CPU_HEADS=2 BENCH_CPU_GROUPS=2 \
  BENCH_CPU_THREADS="1 2" BENCH_CPU_SHORTLIST=2 BENCH_CPU_ITERATIONS=2 \
  BENCH_CPU_TUNE_ITERATIONS=2 BENCH_CPU_JSON=/tmp/bench_cpu_verify.json
```

On a CUDA host (`cuda-toolkit < 13.5`), run `PYTHONPATH=. uv run pytest` and `scripts/scale_experimental_attention.sh 1024 2048 4096 --validate` (plus `AffineLWS` prefix-scan validation) before retiring `src/cutilereduce/fold`.
