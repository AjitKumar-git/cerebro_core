"""Model-independent JAX training wrapper & canonical V5 pretraining log schema.

Lives in `cerebro_core` so every CerebroSpheroid architecture (V5, V6, future V7+)
stays strictly isolated from optimizer steps, LR scheduling, gradient clipping,
host/HBM memory telemetry, and log formatting.
"""

from __future__ import annotations

import math
import time
from typing import Any, Dict, Mapping, Optional, Tuple

import jax
import jax.numpy as jnp


def get_host_rss_gb() -> float:
    """Return current process resident memory in GB from /proc/self/status (0.0 if unavailable)."""
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    return float(line.split()[1]) / (1024.0 ** 2)
    except OSError:
        pass
    return 0.0


def format_memory_str() -> str:
    """Format canonical `Host RSS` + optional accelerator `HBM` telemetry segment."""
    rss_gb = get_host_rss_gb()
    devs = jax.devices()
    ms = devs[0].memory_stats() if (devs and hasattr(devs[0], "memory_stats")) else None
    if ms and "bytes_in_use" in ms:
        used = ms["bytes_in_use"] / (1024.0 ** 3)
        limit = ms.get("bytes_limit", 0) / (1024.0 ** 3)
        return f"Host RSS: {rss_gb:.2f} GB | HBM: {used:.1f}/{limit:.1f} GB | "
    return f"Host RSS: {rss_gb:.2f} GB | "


def cosine_lr(
    step: int,
    total_steps: int,
    warmup_steps: int,
    peak_lr: float,
    min_lr: float,
) -> float:
    """Linear warmup followed by cosine decay from `peak_lr` down to `min_lr`."""
    if step < warmup_steps:
        return float(peak_lr) * float(step) / float(max(1, warmup_steps))
    prog = min(1.0, float(step - warmup_steps) / float(max(1, total_steps - warmup_steps)))
    return float(min_lr) + 0.5 * float(peak_lr - min_lr) * (1.0 + math.cos(math.pi * prog))


def clip_grads_by_global_norm(
    grads: Any,
    max_norm: float,
) -> Tuple[Any, float, bool, bool]:
    """Compute global L2 norm, guard non-finite values, and clip to `max_norm`.

    Returns:
        `(grads_out, grad_norm, is_finite, was_clipped)`
    """
    gn = float(
        jnp.sqrt(
            sum(jnp.sum(jnp.square(x.astype(jnp.float32))) for x in jax.tree_util.tree_leaves(grads))
        )
    )
    if not math.isfinite(gn):
        return grads, gn, False, False
    if max_norm > 0.0 and gn > max_norm:
        scale = float(max_norm) / (gn + 1e-6)
        return jax.tree_util.tree_map(lambda x: x * scale, grads), gn, True, True
    return grads, gn, True, False


@jax.jit
def adamw_step(
    params: Any,
    m: Any,
    v: Any,
    grads: Any,
    step: int,
    lr: float,
    weight_decay: float = 0.01,
    b1: float = 0.9,
    b2: float = 0.95,
    eps: float = 1e-8,
) -> Tuple[Any, Any, Any]:
    """Model-independent decoupled AdamW update (weight decay on ndim >= 2 tensors only)."""
    m_new = jax.tree_util.tree_map(lambda a, b: b1 * a + (1.0 - b1) * b, m, grads)
    v_new = jax.tree_util.tree_map(lambda a, b: b2 * a + (1.0 - b2) * b * b, v, grads)
    bc1 = 1.0 - b1 ** step
    bc2 = 1.0 - b2 ** step
    p_new = jax.tree_util.tree_map(
        lambda w, a, b: w - lr * ((a / bc1) / (jnp.sqrt(b / bc2) + eps) + (weight_decay * w if w.ndim >= 2 else 0.0)),
        params,
        m_new,
        v_new,
    )
    return p_new, m_new, v_new


class V5LogTracker:
    """Tracks throughput, clipping, ETA, and formats the canonical V5 pretraining log schema."""

    def __init__(
        self,
        total_steps: int,
        target_tokens: int,
        tokens_per_step: int,
        start_step: int = 0,
        scmer_lambda: float = 0.05,
        scmer_margin: float = 0.12,
        initial_real_tokens: Optional[int] = None,
    ) -> None:
        self.total_steps = max(1, int(total_steps))
        self.target_tokens = max(1, int(target_tokens))
        self.tokens_per_step = max(1, int(tokens_per_step))
        self.start_step = int(start_step)
        self.scmer_lambda = float(scmer_lambda)
        self.scmer_margin = float(scmer_margin)
        self.t_start = self.t_last_log = time.time()
        self.win_steps = 0
        self.win_clips = 0
        self.skips = 0
        self.win_real_tokens = 0
        self.win_pad_tokens = 0
        self._has_initial_real_tokens = initial_real_tokens is not None
        self.cum_real_tokens = (
            int(initial_real_tokens)
            if initial_real_tokens is not None
            else int(start_step) * self.tokens_per_step
        )
        self.cum_pad_tokens = 0
        self.session_real_tokens = 0

    def record_step(
        self,
        *,
        clipped: bool = False,
        skipped: bool = False,
        real_tokens: Optional[int] = None,
        pad_tokens: int = 0,
    ) -> None:
        if skipped:
            self.skips += 1
            return
        self.win_steps += 1
        if clipped:
            self.win_clips += 1
        rt = int(self.tokens_per_step if real_tokens is None else real_tokens)
        pt = int(max(0, pad_tokens))
        self.win_real_tokens += rt
        self.win_pad_tokens += pt
        self.cum_real_tokens += rt
        self.cum_pad_tokens += pt
        self.session_real_tokens += rt

    def format_step(
        self,
        *,
        step: int,
        loss: float,
        lr: float,
        grad_norm: float,
        scmer: float = 0.0,
        phase_tag: str = "ALL_TRAINABLE",
        loop_budget: Optional[int] = None,
        dc_ratio: Optional[float] = None,
        engram_shards: int = 0,
        engram_util: float = 0.0,
        extra: Optional[Mapping[str, Any]] = None,
    ) -> str:
        now = time.time()
        dt = max(1e-6, now - self.t_last_log)
        self.t_last_log = now
        ws = max(1, self.win_steps)
        sps = self.win_steps / dt
        step_ms = (dt / ws) * 1000.0
        tps = (self.win_real_tokens if self.win_real_tokens > 0 else self.win_steps * self.tokens_per_step) / dt
        wall_avg = (
            self.session_real_tokens
            if self.session_real_tokens > 0
            else (step - self.start_step) * self.tokens_per_step
        ) / max(1e-6, now - self.t_start)
        clip_pct = (self.win_clips / ws) * 100.0
        win_tot = self.win_real_tokens + self.win_pad_tokens
        pad_pct = (self.win_pad_tokens / win_tot) * 100.0 if win_tot > 0 else 0.0
        self.win_steps = 0
        self.win_clips = 0
        self.win_real_tokens = 0
        self.win_pad_tokens = 0

        cum_tok = (
            self.cum_real_tokens
            if (self._has_initial_real_tokens or self.session_real_tokens > 0 or self.cum_pad_tokens > 0)
            else (step * self.tokens_per_step)
        )
        pct = (cum_tok / self.target_tokens) * 100.0
        eta_h = max(0.0, self.target_tokens - cum_tok) / max(wall_avg, 1e-6) / 3600.0

        extras = []
        if loop_budget is not None:
            extras.append(f"C: {loop_budget}")
        if dc_ratio is not None:
            extras.append(f"DC: {dc_ratio:.2f}x")
        if engram_shards > 0:
            extras.append(f"Engram: {engram_shards}s/{engram_util * 100:4.1f}%")
        if extra:
            extras.extend(f"{k}: {v}" for k, v in extra.items())
        extra_str = (" | " + " | ".join(extras)) if extras else ""

        scmer_str = (
            f"SCMER: {scmer:.4f} (λ={self.scmer_lambda}, m={self.scmer_margin})"
            if self.scmer_lambda > 0.0
            else "SCMER: OFF"
        )
        return (
            f"[Step {step:6d}/{self.total_steps}] [{phase_tag}] "
            f"RealTok: {cum_tok / 1e9:5.3f}B/{self.target_tokens / 1e9:4.2f}B ({pct:5.2f}%) "
            f"[Loss: {cum_tok / 1e9:5.3f}B, Prompt: 0.000B | Pad: {pad_pct:4.1f}%] | ETA: {eta_h:4.1f}h | "
            f"Loss: {loss:6.4f} | Steps/s: {sps:5.2f} ({step_ms:6.1f} ms) | Tok/s: {tps:7,.0f} | "
            f"{format_memory_str()}LR: {lr:.2e}{extra_str}"
            f"\n       ↳ [Optimizer Diag] GradNorm: {grad_norm:5.2f} (Clip: {clip_pct:4.1f}%) | "
            f"Skips: {self.skips} | {scmer_str} | WallAvg: {wall_avg:,.0f} tok/s"
        )


__all__ = [
    "V5LogTracker",
    "adamw_step",
    "clip_grads_by_global_norm",
    "cosine_lr",
    "format_memory_str",
    "get_host_rss_gb",
]
