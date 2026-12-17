"""User-facing compilation and tuning; backend-specific mechanics stay behind adapters."""

from __future__ import annotations

from typing import Any

from .compiler.scan import ScanOperator
from .compiler.scan_fold import ScanFoldOperator
from .planning.driver import analyze as _analyze_fold, compile_report, tune_report
from .planning.scan import analyze_scan, compile_scan, tune_scan
from .planning.scan_fold import (
    analyze_scan_fold,
    compile_scan_fold,
    tune_scan_fold,
)


def analyze(
    operator,
    sizes,
    *,
    backend,
    hardware,
    backward=False,
    **kwargs,
):
    if isinstance(operator, ScanOperator):
        return analyze_scan(
            operator,
            sizes,
            backend=backend,
            hardware=hardware,
            backward=backward,
            **kwargs,
        )
    if isinstance(operator, ScanFoldOperator):
        return analyze_scan_fold(
            operator,
            sizes,
            backend=backend,
            hardware=hardware,
            backward=backward,
            **kwargs,
        )
    return _analyze_fold(
        operator,
        sizes,
        backend=backend,
        hardware=hardware,
        backward=backward,
        **kwargs,
    )


def compile(
    operator,
    sizes,
    *,
    backend,
    hardware,
    backward=False,
    candidate=None,
    max_candidates=1_000_000,
    parameter_domains=None,
    precision=None,
):
    """Analytically select and compile without running a benchmark."""
    if isinstance(operator, ScanOperator):
        return compile_scan(
            operator,
            sizes,
            backend=backend,
            hardware=hardware,
            backward=backward,
            candidate=candidate,
            max_candidates=max_candidates,
            parameter_domains=parameter_domains,
            precision=precision,
        )
    if isinstance(operator, ScanFoldOperator):
        return compile_scan_fold(
            operator,
            sizes,
            backend=backend,
            hardware=hardware,
            backward=backward,
            candidate=candidate,
            max_candidates=max_candidates,
            parameter_domains=parameter_domains,
            precision=precision,
        )
    if candidate is not None and candidate.backward != backward:
        raise ValueError("candidate direction does not match requested workload")
    report = analyze(
        operator,
        sizes,
        backend=backend,
        hardware=hardware,
        backward=backward,
        max_candidates=max_candidates,
        parameter_domains=parameter_domains,
        candidates=[candidate] if candidate is not None else None,
        stagewise=candidate is None,
        precision=precision,
        require_bound_rates=candidate is None,
    )
    return compile_report(report, candidate=candidate)


def tune(
    operator,
    sizes,
    inputs,
    *,
    backend,
    hardware,
    reference,
    backward=False,
    candidate_count=20,
    per_family=1,
    max_candidates=1_000_000,
    parameter_domains=None,
    candidates=None,
    warmup=3,
    iterations=20,
    rtol=1e-4,
    atol=1e-5,
    precision=None,
):
    """Analytical pruning/top-k followed by validation and empirical selection."""
    if isinstance(operator, ScanOperator):
        return tune_scan(
            operator,
            sizes,
            inputs,
            backend=backend,
            hardware=hardware,
            reference=reference,
            backward=backward,
            candidate_count=candidate_count,
            max_candidates=max_candidates,
            parameter_domains=parameter_domains,
            candidates=candidates,
            warmup=warmup,
            iterations=iterations,
            rtol=rtol,
            atol=atol,
            precision=precision,
        )
    if isinstance(operator, ScanFoldOperator):
        return tune_scan_fold(
            operator,
            sizes,
            inputs,
            backend=backend,
            hardware=hardware,
            reference=reference,
            backward=backward,
            candidate_count=candidate_count,
            max_candidates=max_candidates,
            parameter_domains=parameter_domains,
            candidates=candidates,
            warmup=warmup,
            iterations=iterations,
            rtol=rtol,
            atol=atol,
            precision=precision,
        )
    report = analyze(
        operator,
        sizes,
        backend=backend,
        hardware=hardware,
        backward=backward,
        max_candidates=max_candidates,
        parameter_domains=parameter_domains,
        candidates=candidates,
        stagewise=True,
        precision=precision,
        require_bound_rates=True,
    )
    return tune_report(
        report,
        inputs,
        reference=reference,
        execution=backend.execution_adapter(),
        backward=backward,
        candidate_count=candidate_count,
        per_family=per_family,
        warmup=warmup,
        iterations=iterations,
        rtol=rtol,
        atol=atol,
    )


def jit_fold(
    operator,
    *,
    backend=None,
    hardware=None,
    backward: bool = True,
    precision=None,
):
    """Explicit shape-specialized PyTorch JIT wrapper around ``compile``.

    Unlike ``analyze``, ``compile``, and ``tune`` (which never probe hardware),
    ``jit_fold`` lazily inspects concrete input tensor shapes/devices on call
    when ``backend`` / ``hardware`` are omitted, caching compiled callables.
    """
    cache: dict[tuple[Any, ...], Any] = {}
    spec_items = tuple(operator.spec.inputs.items())

    def run(*inputs: Any):
        if len(inputs) != len(spec_items):
            raise ValueError(
                f"expected {len(spec_items)} inputs, got {len(inputs)}"
            )
        sizes: dict[str, int] = {}
        devices = set()
        for tensor, (name, tensor_spec) in zip(inputs, spec_items, strict=True):
            if tensor.ndim != len(tensor_spec.axes):
                raise ValueError(
                    f"input {name!r} has rank {tensor.ndim}, "
                    f"expected {len(tensor_spec.axes)} for axes {tensor_spec.axes}"
                )
            devices.add(tensor.device.type)
            for axis, extent in zip(tensor_spec.axes, tensor.shape, strict=True):
                existing = sizes.get(axis)
                if existing is not None and existing != int(extent):
                    raise ValueError(
                        f"inconsistent extent for axis {axis!r}: "
                        f"{existing} != {int(extent)}"
                    )
                sizes[axis] = int(extent)
        if len(devices) != 1:
            raise ValueError("jit_fold requires all inputs on a single device")
        device_type = next(iter(devices))
        key = (device_type, tuple(sorted(sizes.items())))
        if key not in cache:
            resolved_backend = backend
            resolved_hardware = hardware
            if resolved_backend is None:
                if device_type == "cuda":
                    from .backends.cutile.backend import CuTileBackend

                    if resolved_hardware is None:
                        raise ValueError(
                            "CUDA jit_fold requires an explicit CuTileTarget hardware specification"
                        )
                    resolved_backend = CuTileBackend()
                elif device_type == "cpu":
                    from .backends.cpu.backend import CpuBackend
                    from .backends.cpu.schedule import CpuTarget

                    resolved_backend = CpuBackend()
                    resolved_hardware = resolved_hardware or CpuTarget.detect()
                else:
                    raise NotImplementedError(
                        f"no default backend for device {device_type!r}"
                    )
            elif resolved_hardware is None:
                if device_type == "cuda":
                    raise ValueError(
                        "CUDA jit_fold requires an explicit CuTileTarget hardware specification"
                    )
                from .backends.cpu.schedule import CpuTarget

                resolved_hardware = CpuTarget.detect()
            cache[key] = compile(
                operator,
                sizes,
                backend=resolved_backend,
                hardware=resolved_hardware,
                backward=backward,
                precision=precision,
            )
        return cache[key](*inputs)

    return run


__all__ = ["analyze", "compile", "jit_fold", "tune"]
