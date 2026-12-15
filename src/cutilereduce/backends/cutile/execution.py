"""Synchronized GPU workload measurement, independent of schedule selection."""

from __future__ import annotations

from functools import partial
import math
import statistics
import time


class CuTileExecution:
    def __init__(self, *, flush_l2: bool = True):
        self.flush_l2 = flush_l2
        self._l2_buffers: dict[int, object] = {}

    def _l2_flush_buffer(self, device):
        import torch

        idx = device.index if device.index is not None else torch.cuda.current_device()
        buf = self._l2_buffers.get(idx)
        if buf is None:
            l2_bytes = getattr(
                torch.cuda.get_device_properties(idx), "L2_cache_size", 0
            ) or (32 * 1024 * 1024)
            # Allocate at least the L2 size (min 4 MB) to evict resident lines.
            n_int32 = max(4 * 1024 * 1024, int(l2_bytes)) // 4
            buf = torch.empty(n_int32, dtype=torch.int32, device=device)
            self._l2_buffers[idx] = buf
        return buf

    def measure(self, executable, inputs, *, backward, warmup, iterations):
        import torch

        if warmup < 0 or iterations <= 0:
            raise ValueError("invalid benchmark iteration counts")

        def run():
            outputs = executable(*inputs)
            if backward:
                outputs = outputs if isinstance(outputs, tuple) else (outputs,)
                differentiable = tuple(x for x in inputs if x.requires_grad)
                torch.autograd.grad(
                    outputs,
                    differentiable,
                    tuple(torch.ones_like(x) for x in outputs),
                    allow_unused=True,
                )

        return self.measure_stage(run, inputs, warmup=warmup, iterations=iterations)

    def _try_single_kernel_exhaustive_search(self, run, device) -> float | None:
        if not isinstance(run, partial):
            return None
        spec_fn = getattr(run.func, "_cutile_single_kernel", None)
        if spec_fn is None or not run.args:
            return None
        spec = spec_fn(run.args[0])
        if spec is None:
            return None
        grid, kernel, args = spec
        import cuda.tile.tune as ctt
        import torch

        stream = torch.cuda.current_stream(device)
        res = ctt.exhaustive_search(
            [0],
            stream,
            lambda _: grid,
            kernel,
            lambda _: args,
            quiet=True,
            flush_l2=self.flush_l2,
        )
        return float(res.best.mean_us) * 1e-6

    def measure_stage(self, run, inputs, *, warmup, iterations):
        import torch

        if warmup < 0 or iterations <= 0:
            raise ValueError("invalid benchmark iteration counts")
        device = inputs[0].device
        with torch.cuda.device(device):
            single_s = self._try_single_kernel_exhaustive_search(run, device)
            if single_s is not None:
                return single_s

            flush_buf = self._l2_flush_buffer(device) if self.flush_l2 else None
            effective_warmup = max(warmup, 3) if warmup > 0 else 0
            for _ in range(effective_warmup):
                if flush_buf is not None:
                    flush_buf.zero_()  # type: ignore[union-attr]
                run()
            torch.cuda.synchronize(device)

            min_samples = max(iterations, 10)
            max_samples = max(iterations * 4, 40)
            batch_size = 5
            max_wall_s = 0.5
            samples: list[float] = []
            t_start = time.perf_counter()

            while len(samples) < max_samples:
                take = min(batch_size, max_samples - len(samples))
                for _ in range(take):
                    if flush_buf is not None:
                        flush_buf.zero_()  # type: ignore[union-attr]
                    start = torch.cuda.Event(enable_timing=True)
                    end = torch.cuda.Event(enable_timing=True)
                    start.record()
                    run()
                    end.record()
                    end.synchronize()
                    samples.append(start.elapsed_time(end) * 1e-3)
                if len(samples) >= min_samples:
                    ordered = sorted(samples)
                    lo = int(0.1 * len(ordered))
                    hi = max(lo + 1, int(0.6 * len(ordered)))
                    band = ordered[lo:hi]
                    mean_s = statistics.fmean(band)
                    if len(band) >= 3:
                        stdev = statistics.stdev(band)
                        margin = 1.96 * stdev / math.sqrt(len(band))
                        if margin <= 0.015 * mean_s or margin <= 1e-6:
                            return mean_s
                    if (time.perf_counter() - t_start) >= max_wall_s:
                        return mean_s

            ordered = sorted(samples)
            lo = int(0.1 * len(ordered))
            hi = max(lo + 1, int(0.6 * len(ordered)))
            return statistics.fmean(ordered[lo:hi])
