"""Batch-1 latency microbenchmark: each decision on one window timed alone with `time.perf_counter_ns`,
garbage collector off, after untimed warm-up calls.
"""

import gc
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from typing import Any

import numpy as np
import psutil
import torch
from threadpoolctl import threadpool_info, threadpool_limits

NS_PER_MS = 1e6


def sleep_pause(seconds: float) -> Callable[[], None]:
    """A pause that sleeps (the core may idle)."""
    if seconds <= 0:
        raise ValueError(f"need a positive pause, got {seconds}")
    return lambda: time.sleep(seconds)


def spin_pause(seconds: float) -> Callable[[], None]:
    """A pause that busy-waits (the core stays awake)."""
    if seconds <= 0:
        raise ValueError(f"need a positive pause, got {seconds}")
    ns = int(seconds * 1e9)

    def spin() -> None:
        end = time.perf_counter_ns() + ns
        while time.perf_counter_ns() < end:
            pass

    return spin


def time_calls(decide: Callable[[np.ndarray], Any], windows: np.ndarray, order: Sequence[int], n_warmup: int,
               n_timed: int, pause: Callable[[], None] | None = None) -> np.ndarray:
    """Durations (ns) of `n_timed` calls of `decide` cycling through `order`, after `n_warmup` untimed calls.
    `pause` runs before every call, outside the timed span."""
    order = np.asarray(order)
    if n_warmup < 0 or n_timed < 1:
        raise ValueError(f"need n_warmup >= 0 and n_timed >= 1, got {n_warmup} and {n_timed}")
    if order.size == 0:
        raise ValueError("empty call order")
    if order.min() < 0 or order.max() >= len(windows):
        raise ValueError(f"call order indexes outside the {len(windows)} windows")
    inputs = (windows[order[i % order.size]] for i in range(n_warmup + n_timed))
    times = np.empty(n_timed, dtype=np.int64)
    gc_was_enabled = gc.isenabled()
    gc.collect()
    gc.disable()
    try:
        for _ in range(n_warmup):
            if pause is not None:
                pause()
            decide(next(inputs))
        for j in range(n_timed):
            window = next(inputs)
            if pause is not None:
                pause()
            start = time.perf_counter_ns()
            decide(window)
            times[j] = time.perf_counter_ns() - start
    finally:
        if gc_was_enabled:
            gc.enable()
    return times


def summarize(times_ns: Sequence[int], percentiles: Sequence[float]) -> dict[str, float]:
    """Keys n_timed, min_ms, p<q>_ms per percentile, mean_ms, max_ms."""
    times = np.asarray(times_ns, dtype=np.float64)
    if times.ndim != 1 or times.size == 0:
        raise ValueError(f"need a non-empty 1-d array of durations, got shape {times.shape}")
    if np.any(times < 0):
        raise ValueError("negative duration")
    if any(not 0 <= q <= 100 for q in percentiles):
        raise ValueError(f"percentiles must lie in [0, 100], got {list(percentiles)}")
    ms = times / NS_PER_MS
    summary: dict[str, float] = {"n_timed": int(ms.size), "min_ms": float(ms.min())}
    summary |= {f"p{q:g}_ms": float(np.percentile(ms, q)) for q in percentiles}
    return summary | {"mean_ms": float(ms.mean()), "max_ms": float(ms.max())}


@contextmanager
def thread_setting(n_threads: int, pinned_cpu: int | None) -> Iterator[None]:
    """Torch and BLAS/OpenMP threads limited to `n_threads`, process pinned to `pinned_cpu` (None: unchanged);
    restored on exit."""
    if n_threads < 1:
        raise ValueError(f"need at least 1 thread, got {n_threads}")
    process = psutil.Process()
    old_affinity = process.cpu_affinity()
    if pinned_cpu is not None and pinned_cpu not in old_affinity:
        raise ValueError(f"CPU {pinned_cpu} is not in this process's affinity {old_affinity}")
    old_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(n_threads)
        if pinned_cpu is not None:
            process.cpu_affinity([pinned_cpu])
        with threadpool_limits(limits=n_threads):
            yield
    finally:
        torch.set_num_threads(old_threads)
        process.cpu_affinity(old_affinity)


def thread_state() -> dict[str, Any]:
    """Thread settings in force, for the results row."""
    pools = sorted(f"{p['internal_api']}:{p['prefix']}={p['num_threads']}" for p in threadpool_info())
    return {"torch_threads": torch.get_num_threads(), "threadpools": ";".join(pools),
            "affinity": ",".join(map(str, sorted(psutil.Process().cpu_affinity())))}
