"""Model-independent tok/s batch-size auto-tuner (`cerebro_core.autotune.quick_tune`).

Benchmarks candidate per-device batch sizes using any caller-supplied step factory,
gracefully traps OOM errors (RESOURCE_EXHAUSTED / CUDA OOM / HBM OOM), and returns
the fastest OOM-free batch size with measured throughput.
"""

from __future__ import annotations

import gc
import time
from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence, Tuple

import jax

from .fallback import is_oom_error


@dataclass(frozen=True)
class QuickTuneResult:
    batch_per_chip: int
    tok_per_sec: float
    step_ms: float
    tested: List[Tuple[int, float, float]]


def auto_tune_batch_size(
    benchmark_one: Callable[[int], Tuple[float, float]],
    candidates: Sequence[int] = (1, 2, 4, 8, 16, 32, 64, 128),
    *,
    fallback_batch: int = 1,
    verbose: bool = True,
) -> QuickTuneResult:
    """Evaluate candidate per-device batch sizes and pick the peak `tok/s` OOM-free choice.

    Args:
        benchmark_one: Callable taking `batch_per_chip: int` and returning
            `(tok_per_sec, step_ms)` after warmup + timed step(s).
        candidates: Ordered candidate batch sizes (ascending; stops immediately on first OOM).
        fallback_batch: Returned if all candidates fail.
        verbose: Print per-candidate results.
    """
    best_bs = int(fallback_batch)
    best_tps = -1.0
    best_ms = 0.0
    tested: List[Tuple[int, float, float]] = []

    for bs in sorted(set(int(b) for b in candidates if int(b) >= 1)):
        try:
            tps, step_ms = benchmark_one(bs)
            tps_f, ms_f = float(tps), float(step_ms)
            tested.append((bs, tps_f, ms_f))
            if verbose:
                print(f"[autotune] batch/chip={bs:3d} -> {tps_f:10,.0f} tok/s ({ms_f:6.1f} ms/step)", flush=True)
            if tps_f > best_tps:
                best_bs, best_tps, best_ms = bs, tps_f, ms_f
        except Exception as exc:
            if is_oom_error(exc):
                if verbose:
                    print(f"[autotune] batch/chip={bs:3d} -> OOM (stopping ladder)", flush=True)
                gc.collect()
                jax.clear_caches()
                break
            if verbose:
                print(f"[autotune] batch/chip={bs:3d} -> error ({exc}), skipping", flush=True)
            gc.collect()

    if verbose and best_tps > 0.0:
        print(f"[autotune] SELECTED batch/chip={best_bs} ({best_tps:,.0f} tok/s, {best_ms:.1f} ms/step)", flush=True)
    return QuickTuneResult(
        batch_per_chip=best_bs,
        tok_per_sec=max(0.0, best_tps),
        step_ms=best_ms,
        tested=tested,
    )


__all__ = ["QuickTuneResult", "auto_tune_batch_size"]
