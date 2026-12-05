"""Statistics of the evaluation protocol (research doc, Section 9.1)."""

from __future__ import annotations

import math
import platform
import random
import threading
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor

import numpy as np


def percentiles(values: Sequence[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=float)
    return {
        "n": int(array.size),
        "p50": float(np.percentile(array, 50)),
        "p95": float(np.percentile(array, 95)),
        "p99": float(np.percentile(array, 99)),
        "p99_9": float(np.percentile(array, 99.9)),
        "mean": float(array.mean()),
    }


def bootstrap_ci(
    values: Sequence[float], statistic: Callable[[np.ndarray], float] = np.mean,
    resamples: int = 2000, seed: int = 376,
) -> tuple[float, float]:
    """95% bootstrap confidence interval."""
    array = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    samples = [statistic(rng.choice(array, array.size, replace=True)) for _ in range(resamples)]
    return float(np.percentile(samples, 2.5)), float(np.percentile(samples, 97.5))


def summarize_runs(runs: Sequence[Sequence[float]]) -> dict[str, dict[str, float]]:
    """Across independent runs: each percentile's mean and 95% bootstrap CI."""
    per_run = [percentiles(run) for run in runs]
    summary: dict[str, dict[str, float]] = {}
    for key in ("p50", "p95", "p99", "p99_9"):
        series = [run[key] for run in per_run]
        low, high = bootstrap_ci(series) if len(series) > 1 else (series[0], series[0])
        summary[key] = {"mean": float(np.mean(series)), "ci95_low": low, "ci95_high": high}
    summary["samples_per_run"] = {"mean": float(np.mean([run["n"] for run in per_run]))}
    return summary


def mann_whitney_u(left: Sequence[float], right: Sequence[float]) -> dict[str, float]:
    """Two-sided Mann-Whitney U with the normal approximation and tie correction."""
    a, b = np.asarray(left, dtype=float), np.asarray(right, dtype=float)
    combined = np.concatenate([a, b])
    order = combined.argsort()
    ranks = np.empty(len(combined))
    ranks[order] = np.arange(1, len(combined) + 1)
    values, inverse, counts = np.unique(combined, return_inverse=True, return_counts=True)
    for index, count in enumerate(counts):
        if count > 1:
            ranks[inverse == index] = ranks[inverse == index].mean()
    u = float(ranks[: len(a)].sum() - len(a) * (len(a) + 1) / 2)
    n = len(combined)
    tie_term = float(((counts**3 - counts).sum()) / (n * (n - 1))) if n > 1 else 0.0
    variance = len(a) * len(b) / 12 * ((n + 1) - tie_term)
    if variance <= 0:
        return {"u": u, "p_value": 1.0}
    z = (u - len(a) * len(b) / 2) / math.sqrt(variance)
    return {"u": u, "z": z, "p_value": float(math.erfc(abs(z) / math.sqrt(2)))}


def environment() -> dict[str, str | int | None]:
    import os

    import z3

    return {
        "machine": platform.platform(),
        "processor": platform.processor(),
        "logical_cpus": os.cpu_count(),
        "python": platform.python_version(),
        "z3": z3.get_version_string(),
        "note": "Developer laptop, CPU governor not pinned to performance: not the doc's reference machine.",
    }


def open_loop(
    call: Callable[[int], object], rate: float, duration: float, *, workers: int = 32, warmup: float = 0.0,
    jitter_seed: int | None = None,
) -> dict[str, object]:
    """Constant-arrival-rate load (open model): latency runs from each request's scheduled
    time, not from when a worker got to it, so queueing is not hidden (coordinated omission)."""
    interval = 1.0 / rate
    total = int((duration + warmup) * rate)
    first = int(warmup * rate)
    latencies: list[float] = []
    errors = [0]
    lock = threading.Lock()
    rng = random.Random(jitter_seed)
    start = time.perf_counter() + 0.05
    schedule = [start + i * interval + (rng.uniform(0, interval) if jitter_seed is not None else 0) for i in range(total)]

    def worker(index: int) -> None:
        delay = schedule[index] - time.perf_counter()
        if delay > 0:
            time.sleep(delay)
        try:
            call(index)
        except Exception:
            with lock:
                errors[0] += 1
            return
        elapsed = (time.perf_counter() - schedule[index]) * 1000
        if index >= first:
            with lock:
                latencies.append(elapsed)

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(worker, range(total)))
    wall = time.perf_counter() - start
    return {
        "latencies_ms": latencies,
        "errors": errors[0],
        "offered_rps": rate,
        "achieved_rps": total / wall,
        "requests": total,
    }
