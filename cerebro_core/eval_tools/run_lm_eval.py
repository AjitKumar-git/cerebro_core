#!/usr/bin/env python3
"""
Official EleutherAI lm-evaluation-harness runner for CerebroSpheroid V5 & V6 (Pure JAX).

Wraps either V5's `JAXCerebroEngine` or a lightweight V6 `v6_full_forward_jax` adapter
in `lm_eval.api.model.LM` and invokes `lm_eval.simple_evaluate` directly so all prompt
formatting, few-shot sampling, and metric aggregation come verbatim from EleutherAI's
`lm-eval` library.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

from tqdm import tqdm

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
if os.getcwd() not in sys.path:
    sys.path.insert(0, os.getcwd())

import lm_eval
from lm_eval.api.model import LM
from lm_eval.utils import make_table


class _V6LiteEngine:
    """Minimal fixed-shape JIT inference/scoring adapter for CerebroSpheroid V6 bare-BF16 checkpoints."""

    def __init__(
        self,
        checkpoint_path: str,
        preset: str = "v6_micro",
        thinking_cycles: Optional[int] = None,
        seq_len: int = 256,
    ):
        import jax
        import jax.numpy as jnp
        import numpy as np
        from cerebro_core.sync.website_ckpt_sync import _read_bare_bf16_safetensors
        from cerebro_core.model_registry import (
            get_engram_shard_spec,
            get_forward_fn,
            get_init_params_fn,
            get_model_config_cls,
            get_presets,
        )

        ModelConfigV6 = get_model_config_cls(required=True)
        PRESETS_V6 = get_presets(required=True)
        init_params_v6 = get_init_params_fn(required=True)
        v6_full_forward_jax = get_forward_fn(required=True)
        EngramShardSpec, GROWABLE_SHARD_SEEDS = get_engram_shard_spec()
        assert ModelConfigV6 is not None and PRESETS_V6 is not None
        assert init_params_v6 is not None and v6_full_forward_jax is not None

        raw_t, meta = _read_bare_bf16_safetensors(checkpoint_path)
        self.meta: Dict[str, Any] = dict(meta or {})
        self.config = ModelConfigV6(**PRESETS_V6[preset], use_engram=False, thinking_bptt_cycles=2, enable_multimodal=True)
        if thinking_cycles is not None:
            self.config.thinking_cycles = int(thinking_cycles)
        self.seq_len = max(64, int(seq_len))
        self._loop_budget = int(thinking_cycles) if thinking_cycles is not None else 2

        params, bufs = init_params_v6(jax.random.PRNGKey(2026), self.config)
        si = raw_t.pop("core.src_indices", None)
        di = raw_t.pop("core.dst_indices", None)
        for k, v in raw_t.items():
            if (k in params and params[k].shape == v.shape) or k.startswith("gengram."):
                params[k] = jnp.asarray(v)
        if si is not None and di is not None:
            si_np = np.asarray(si, dtype=np.int32)
            di_np = np.asarray(di, dtype=np.int32)
            if (
                si_np.shape == bufs[0].shape
                and di_np.shape == bufs[1].shape
                and int(si_np.min()) >= 0
                and int(si_np.max()) < self.config.num_shells
                and int(di_np.min()) >= 0
                and int(di_np.max()) < self.config.num_shells
            ):
                bufs = (jnp.asarray(si_np), jnp.asarray(di_np))

        specs = []
        sid = 0
        while f"gengram.s{sid}.table" in params:
            tbl = params[f"gengram.s{sid}.table"]
            specs.append(
                EngramShardSpec(
                    shard_id=sid,
                    num_rows=int(tbl.shape[0]),
                    head_dim=int(tbl.shape[1]),
                    hash_seed=int(GROWABLE_SHARD_SEEDS[sid % len(GROWABLE_SHARD_SEEDS)]),
                )
            )
            sid += 1
        specs_t = tuple(specs)
        self._params = params
        self._bufs = bufs
        self._jnp = jnp
        self._np = np
        cfg = self.config
        lb = self._loop_budget

        @jax.jit
        def _fwd_logits(p, b, x):
            lg, _ = v6_full_forward_jax(p, b, x, cfg, loop_budget=lb, engram_specs=specs_t, is_training=False)
            return lg[:, :, :256].astype(jnp.float32)

        self._fwd_logits = _fwd_logits

    def score_continuation(self, ctx_ids: List[int], cont_ids: List[int], pad_id: int = 256) -> Tuple[float, bool]:
        full = list(ctx_ids) + list(cont_ids)
        if len(full) > self.seq_len:
            keep = max(1, self.seq_len - len(cont_ids))
            ctx_ids = list(ctx_ids)[-keep:]
            full = (ctx_ids + list(cont_ids))[: self.seq_len]
        p_len = len(ctx_ids)
        n = len(full)
        padded = (full + [pad_id] * self.seq_len)[: self.seq_len]
        x = self._jnp.asarray([padded], dtype=self._jnp.int32)
        import jax
        lp = self._np.asarray(jax.nn.log_softmax(self._fwd_logits(self._params, self._bufs, x)[0], axis=-1))
        s = max(0, p_len - 1)
        e = max(s + 1, n - 1)
        tgt = padded[s + 1 : e + 1]
        vals = lp[self._np.arange(s, s + len(tgt)), tgt]
        return float(vals.sum()), False

    def generate_text(
        self,
        prompt: str,
        tokenizer: Any,
        max_new_tokens: int = 64,
        temperature: float = 0.0,
        repetition_penalty: float = 1.0,
        raw_prompt: bool = True,
    ) -> str:
        del raw_prompt
        gen = list(tokenizer.encode(prompt, add_bos=False, add_eos=False))
        pad_id = int(getattr(tokenizer, "pad_token_id", 256))
        for _ in range(int(max_new_tokens)):
            win = gen[-(self.seq_len - 1) :]
            pos = len(win) - 1
            buf = (win + [pad_id] * self.seq_len)[: self.seq_len]
            lg = self._np.array(self._fwd_logits(self._params, self._bufs, self._jnp.asarray([buf], dtype=self._jnp.int32))[0, pos], dtype=self._np.float32, copy=True)
            if repetition_penalty != 1.0:
                for tid in set(gen[-32:]):
                    if tid < 256:
                        lg[tid] = lg[tid] / repetition_penalty if lg[tid] > 0 else lg[tid] * repetition_penalty
            nxt = int(self._np.argmax(lg)) if temperature <= 0.0 else int(self._np.argmax(lg))
            gen.append(nxt)
        return bytes(t for t in gen[len(tokenizer.encode(prompt, add_bos=False, add_eos=False)) :] if t < 256).decode("utf-8", errors="replace")


class CerebroSpheroidLM(LM):
    """EleutherAI lm-evaluation-harness adapter for CerebroSpheroid V5 & V6 (Pure JAX)."""

    def __init__(
        self,
        checkpoint_path: str,
        dtype: str = "auto",
        mp_size: int = 1,
        max_gen_toks: int = 256,
        thinking_cycles: Optional[int] = None,
        family: str = "auto",
        preset: str = "v6_micro",
        seq_len: int = 256,
    ):
        super().__init__()
        resolved_family = str(family).lower()
        if resolved_family == "auto":
            base = os.path.basename(checkpoint_path).lower()
            if "v6" in base or os.path.exists(os.path.join(os.getcwd(), "src", "v6_config.py")):
                resolved_family = "v6"
            else:
                resolved_family = "v5"
        self.family = resolved_family

        if self.family == "v6":
            from cerebro_core.model_registry import get_tokenizer_cls
            ByteTokenizerV6 = get_tokenizer_cls(required=True)
            assert ByteTokenizerV6 is not None
            self.engine = _V6LiteEngine(
                checkpoint_path=checkpoint_path,
                preset=preset,
                thinking_cycles=thinking_cycles,
                seq_len=seq_len,
            )
            self.tokenizer = ByteTokenizerV6()
            self.pad_id = int(getattr(self.tokenizer, "pad_token_id", 256))
            self.bos_id = getattr(self.tokenizer, "bos_token_id", None)
            self.eos_id = int(getattr(self.tokenizer, "eos_token_id", 257))
            self._max_length = self.engine.seq_len
        else:
            from cerebro_core.corpus import build_tokenizer
            from cerebro_core.model_registry import get_eval_engine_cls
            JAXCerebroEngine = get_eval_engine_cls(required=True)
            assert JAXCerebroEngine is not None
            self.engine = JAXCerebroEngine.from_checkpoint(
                checkpoint_path,
                default_preset="v6_small",
                dtype=dtype,
                mp_size=mp_size,
            )
            if thinking_cycles is not None:
                self.engine.config.thinking_cycles = int(thinking_cycles)
            tok_dir = os.path.join(REPO_ROOT, "data", "tokenizer")
            self.tokenizer = build_tokenizer(tok_dir if os.path.exists(tok_dir) else "llama")
            self.pad_id = getattr(self.tokenizer, "pad_token_id", 0) or 0
            self.bos_id = getattr(self.tokenizer, "bos_token_id", None)
            self.eos_id = getattr(self.tokenizer, "eos_token_id", 2) or 2
            self._max_length = max(256, int(getattr(self.engine.config, "max_seq_len", 2048)) - 64)
        self._max_gen_toks = int(max_gen_toks)

    @property
    def eot_token_id(self) -> int:
        return int(self.eos_id)

    @property
    def max_length(self) -> int:
        return self._max_length

    @property
    def max_gen_toks(self) -> int:
        return self._max_gen_toks

    @property
    def batch_size(self) -> int:
        return 1

    @property
    def device(self) -> str:
        return "jax"

    def tok_encode(self, string: str, **kwargs) -> List[int]:
        del kwargs
        if self.family == "v6":
            return list(self.tokenizer.encode(string, add_bos=False, add_eos=False))
        return list(self.tokenizer.encode(string, add_special_tokens=False))

    def tok_decode(self, tokens: List[int], **kwargs) -> str:
        del kwargs
        if self.family == "v6":
            return bytes(int(t) for t in tokens if 0 <= int(t) < 256).decode("utf-8", errors="replace")
        return self.tokenizer.decode(tokens, skip_special_tokens=True)

    def _encode_pair(self, context: str, continuation: str) -> Tuple[List[int], List[int]]:
        """Encodes (context, continuation) without SentencePiece boundary artifacts."""
        n_spaces = len(context) - len(context.rstrip(" "))
        if n_spaces > 0:
            continuation = context[-n_spaces:] + continuation
            context = context[:-n_spaces]

        if context:
            whole_enc = self.tok_encode(context + continuation)
            ctx_enc = self.tok_encode(context)
            ctx_len = len(ctx_enc)
            if ctx_len > len(whole_enc) or whole_enc[:ctx_len] != ctx_enc:
                cont_enc = self.tok_encode(continuation)
            else:
                cont_enc = whole_enc[ctx_len:]
        else:
            ctx_enc = [int(self.bos_id)] if self.bos_id is not None else [1]
            cont_enc = self.tok_encode(continuation)

        if self.bos_id is not None and (not ctx_enc or ctx_enc[0] != int(self.bos_id)):
            ctx_enc = [int(self.bos_id)] + ctx_enc

        if len(ctx_enc) + len(cont_enc) > self._max_length:
            max_ctx = max(1, self._max_length - len(cont_enc))
            if self.bos_id is not None and max_ctx > 1:
                ctx_enc = [int(self.bos_id)] + ctx_enc[-(max_ctx - 1) :]
            else:
                ctx_enc = ctx_enc[-max_ctx:]
        return ctx_enc, cont_enc

    def loglikelihood(self, requests) -> List[Tuple[float, bool]]:
        results: List[Tuple[float, bool]] = []
        for req in tqdm(requests, desc="lm_eval loglikelihood", leave=False):
            context, continuation = req.args
            ctx_ids, cont_ids = self._encode_pair(context, continuation)
            if not cont_ids:
                results.append((0.0, True))
                continue
            sum_lp, _ = self.engine.score_continuation(ctx_ids, cont_ids, pad_id=self.pad_id)
            results.append((float(sum_lp), False))
        return results

    def loglikelihood_rolling(self, requests) -> List[float]:
        results: List[float] = []
        bos = [int(self.bos_id)] if self.bos_id is not None else [1]
        win = max(64, self._max_length - 16)
        for req in tqdm(requests, desc="lm_eval loglikelihood_rolling", leave=False):
            (text,) = req.args
            toks = self.tok_encode(text)
            if not toks:
                results.append(0.0)
                continue
            total_lp = 0.0
            for start in range(0, len(toks), win):
                chunk = toks[start : start + win]
                sum_lp, _ = self.engine.score_continuation(bos, chunk, pad_id=self.pad_id)
                total_lp += float(sum_lp)
            results.append(total_lp)
        return results

    def generate_until(self, requests) -> List[str]:
        results: List[str] = []
        for req in tqdm(requests, desc="lm_eval generate_until", leave=False):
            context, gen_kwargs = req.args
            gen_kwargs = dict(gen_kwargs or {})
            max_new = int(gen_kwargs.get("max_gen_toks", self._max_gen_toks))
            until = gen_kwargs.get("until", [])
            if isinstance(until, str):
                until = [until]
            text = self.engine.generate_text(
                prompt=context,
                tokenizer=self.tokenizer,
                max_new_tokens=max_new,
                temperature=0.0,
                repetition_penalty=1.0,
                raw_prompt=True,
            )
            if isinstance(text, dict):
                text = text.get("answer", "") or text.get("raw", "")
            for stop in until:
                if stop and stop in text:
                    text = text.split(stop, 1)[0]
            results.append(text)
        return results


def main():
    parser = argparse.ArgumentParser(description="Run EleutherAI lm-evaluation-harness on CerebroSpheroid V5 (Pure JAX)")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to .safetensors, .safetensors.zip, or .pt checkpoint")
    parser.add_argument("--tasks", type=str, default="arc_challenge,arc_easy,hellaswag,winogrande,openbookqa", help="Comma-separated lm-eval task names")
    parser.add_argument("--num-fewshot", type=int, default=0, help="Number of few-shot examples (default: 0)")
    parser.add_argument("--limit", type=int, default=200, help="Max samples per task (0 or negative for full dataset)")
    parser.add_argument("--dtype", type=str, default="auto", choices=["auto", "bf16", "fp16", "fp32"])
    parser.add_argument("--mp-size", type=int, default=1)
    parser.add_argument("--thinking-cycles", type=int, default=None, help="Deliberation cycles override (default: preset-inferred; midtrain checkpoints were trained at 2, base at 1)")
    parser.add_argument("--family", type=str, default="auto", choices=["auto", "v5", "v6"], help="Model family (auto detects v6 vs v5)")
    parser.add_argument("--preset", type=str, default="v6_micro", help="V6 preset name (default: v6_micro)")
    parser.add_argument("--seq-len", type=int, default=256, help="Fixed padded sequence length for V6 JIT evaluation")
    parser.add_argument("--export-json", type=str, default=None, help="Optional path to save lm_eval results JSON")
    args = parser.parse_args()

    ckpt_path = os.path.abspath(args.checkpoint)
    task_list = [t.strip() for t in args.tasks.split(",") if t.strip()]
    limit: Optional[int] = None if (args.limit is None or args.limit <= 0) else int(args.limit)

    t0 = time.time()
    lm = CerebroSpheroidLM(
        checkpoint_path=ckpt_path,
        dtype=args.dtype,
        mp_size=args.mp_size,
        thinking_cycles=args.thinking_cycles,
        family=args.family,
        preset=args.preset,
        seq_len=args.seq_len,
    )
    out = lm_eval.simple_evaluate(
        model=lm,
        tasks=task_list,
        num_fewshot=args.num_fewshot,
        limit=limit,
        log_samples=False,
    )
    elapsed = time.time() - t0
    print("\n" + make_table(out))
    print(f"\nElapsed: {elapsed:.1f}s ({elapsed / 60:.2f}m)")

    if args.export_json:
        out_path = os.path.join(REPO_ROOT, args.export_json) if not os.path.isabs(args.export_json) else args.export_json
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        meta = lm.engine.meta or {}
        serializable = {
            "checkpoint": os.path.basename(ckpt_path),
            "step": meta.get("step", meta.get("global_step")),
            "loss": meta.get("loss", meta.get("eval_loss")),
            "tasks": task_list,
            "num_fewshot": args.num_fewshot,
            "limit": limit,
            "thinking_cycles": args.thinking_cycles if args.thinking_cycles is not None else int(getattr(lm.engine.config, "thinking_cycles", 0)),
            "elapsed_sec": elapsed,
            "results": out.get("results", {}),
        }
        with open(out_path, "w") as f:
            json.dump(serializable, f, indent=2, default=str)
        print(f"Exported to: {out_path}")


if __name__ == "__main__":
    main()
