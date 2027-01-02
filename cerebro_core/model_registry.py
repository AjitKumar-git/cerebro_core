"""
Lightweight runtime registry so shared `cerebro_core` modules (e.g., `cloud_sync`,
`spheroid_optimizer`, `scmer_optimizer`, `autotune`, `eval_tools`) work across
V5, V6, and future versions without importing any version-specific `src.*` or
`scripts.*` module.

Host repositories register either eagerly via `register_model_adapter(...)` or
lazily via `register_lazy_adapter(provider_fn)`. Lazy providers keep host
imports fast (zero JAX/model imports until a hook is actually requested).
"""

from __future__ import annotations

import os
from typing import Any, Callable, Dict, Optional

_ACTIVE_MODEL_FAMILY: Optional[str] = None
_ACTIVE_REPO_ROOT: Optional[str] = None
_ROLLOUT_FN: Optional[Callable[..., Any]] = None
_MODEL_CONFIG_CLS: Optional[type] = None
_PRESETS: Optional[Dict[str, Dict[str, Any]]] = None
_ENGRAM_LAYOUT_RESOLVER: Optional[Callable[[Any], Dict[str, Any]]] = None
_INIT_PARAMS_FN: Optional[Callable[..., Any]] = None
_FORWARD_FN: Optional[Callable[..., Any]] = None
_CHECKPOINT_OPS: Dict[str, Callable[..., Any]] = {}
_TOKENIZER_CLS: Optional[type] = None
_EVAL_ENGINE_CLS: Optional[type] = None
_ENGRAM_SHARD_SPEC_CLS: Optional[type] = None
_ENGRAM_SHARD_SEEDS: Optional[Any] = None
_DATASET_BUILDERS: Dict[str, Callable[..., Any]] = {}

_LAZY_PROVIDER: Optional[Callable[[], None]] = None
_LAZY_PROVIDER_LOADED: bool = False


def _ensure_lazy_loaded() -> None:
    """Invokes the registered lazy adapter provider once on first demand."""
    global _LAZY_PROVIDER_LOADED
    if _LAZY_PROVIDER_LOADED or _LAZY_PROVIDER is None:
        return
    _LAZY_PROVIDER_LOADED = True
    _LAZY_PROVIDER()


def register_lazy_adapter(provider: Callable[[], None]) -> None:
    """Registers a zero-arg callable that calls `register_model_adapter(...)` on demand."""
    global _LAZY_PROVIDER, _LAZY_PROVIDER_LOADED
    _LAZY_PROVIDER = provider
    _LAZY_PROVIDER_LOADED = False


def set_repo_root(path: str) -> None:
    """Sets the active repository root (used to locate data/, checkpoints/, configs/, etc.)."""
    global _ACTIVE_REPO_ROOT
    _ACTIVE_REPO_ROOT = os.path.abspath(path)


def get_repo_root() -> str:
    """Returns the active repository root.

    Precedence:
      1. Explicitly registered via `set_repo_root(...)`
      2. Environment variable `CEREBRO_REPO_ROOT`
      3. Current working directory
    """
    if _ACTIVE_REPO_ROOT:
        return _ACTIVE_REPO_ROOT
    env_root = os.environ.get("CEREBRO_REPO_ROOT", "").strip()
    if env_root:
        return os.path.abspath(env_root)
    return os.getcwd()


def set_model_family(family: str) -> None:
    """Sets the default model family prefix (e.g. 'v5', 'v6', 'v7')."""
    global _ACTIVE_MODEL_FAMILY
    _ACTIVE_MODEL_FAMILY = str(family).strip().lower()


def get_model_family(default: str = "v5") -> str:
    """Returns the active model family prefix.

    Precedence:
      1. Explicitly registered via `set_model_family(...)`
      2. Environment variable `CEREBRO_MODEL_FAMILY`
      3. `default` argument
    """
    if _ACTIVE_MODEL_FAMILY:
        return _ACTIVE_MODEL_FAMILY
    env_fam = os.environ.get("CEREBRO_MODEL_FAMILY", "").strip().lower()
    if env_fam:
        return env_fam
    return default


def register_model_adapter(
    *,
    family: Optional[str] = None,
    rollout_fn: Optional[Callable[..., Any]] = None,
    config_cls: Optional[type] = None,
    presets: Optional[Dict[str, Dict[str, Any]]] = None,
    engram_layout_resolver: Optional[Callable[[Any], Dict[str, Any]]] = None,
    init_params_fn: Optional[Callable[..., Any]] = None,
    forward_fn: Optional[Callable[..., Any]] = None,
    checkpoint_ops: Optional[Dict[str, Callable[..., Any]]] = None,
    tokenizer_cls: Optional[type] = None,
    eval_engine_cls: Optional[type] = None,
    engram_shard_spec_cls: Optional[type] = None,
    engram_shard_seeds: Optional[Any] = None,
    dataset_builders: Optional[Dict[str, Callable[..., Any]]] = None,
) -> None:
    """Registers the active model family's hooks with `cerebro_core`."""
    global _ROLLOUT_FN, _MODEL_CONFIG_CLS, _PRESETS, _ENGRAM_LAYOUT_RESOLVER
    global _INIT_PARAMS_FN, _FORWARD_FN, _TOKENIZER_CLS, _EVAL_ENGINE_CLS
    global _ENGRAM_SHARD_SPEC_CLS, _ENGRAM_SHARD_SEEDS
    if family is not None:
        set_model_family(family)
    if rollout_fn is not None:
        _ROLLOUT_FN = rollout_fn
    if config_cls is not None:
        _MODEL_CONFIG_CLS = config_cls
    if presets is not None:
        _PRESETS = dict(presets)
    if engram_layout_resolver is not None:
        _ENGRAM_LAYOUT_RESOLVER = engram_layout_resolver
    if init_params_fn is not None:
        _INIT_PARAMS_FN = init_params_fn
    if forward_fn is not None:
        _FORWARD_FN = forward_fn
    if checkpoint_ops:
        _CHECKPOINT_OPS.update(checkpoint_ops)
    if tokenizer_cls is not None:
        _TOKENIZER_CLS = tokenizer_cls
    if eval_engine_cls is not None:
        _EVAL_ENGINE_CLS = eval_engine_cls
    if engram_shard_spec_cls is not None:
        _ENGRAM_SHARD_SPEC_CLS = engram_shard_spec_cls
    if engram_shard_seeds is not None:
        _ENGRAM_SHARD_SEEDS = engram_shard_seeds
    if dataset_builders:
        _DATASET_BUILDERS.update(dataset_builders)


def _missing(label: str) -> RuntimeError:
    return RuntimeError(
        f"No {label} registered with cerebro_core.model_registry. "
        "Call `cerebro_core.model_registry.register_model_adapter(...)` "
        "from your model repository's adapter before invoking this function."
    )


def get_rollout_fn() -> Callable[..., Any]:
    """Returns the registered `training_rollout` callable for the active model."""
    if _ROLLOUT_FN is None:
        _ensure_lazy_loaded()
    if _ROLLOUT_FN is not None:
        return _ROLLOUT_FN
    raise _missing("training rollout function (`rollout_fn`)")


def get_model_config_cls(*, required: bool = False) -> Optional[type]:
    """Returns the registered model config class."""
    if _MODEL_CONFIG_CLS is None:
        _ensure_lazy_loaded()
    if _MODEL_CONFIG_CLS is None and required:
        raise _missing("model config class (`config_cls`)")
    return _MODEL_CONFIG_CLS


def get_presets(*, required: bool = False) -> Optional[Dict[str, Dict[str, Any]]]:
    """Returns the registered model preset dictionary."""
    if _PRESETS is None:
        _ensure_lazy_loaded()
    if _PRESETS is None and required:
        raise _missing("model presets dict (`presets`)")
    return _PRESETS


def get_engram_layout_resolver() -> Optional[Callable[[Any], Dict[str, Any]]]:
    """Returns the registered engram layout resolver, if any."""
    if _ENGRAM_LAYOUT_RESOLVER is None:
        _ensure_lazy_loaded()
    return _ENGRAM_LAYOUT_RESOLVER


def get_init_params_fn(*, required: bool = False) -> Optional[Callable[..., Any]]:
    """Returns the registered `init_params` callable."""
    if _INIT_PARAMS_FN is None:
        _ensure_lazy_loaded()
    if _INIT_PARAMS_FN is None and required:
        raise _missing("parameter initializer (`init_params_fn`)")
    return _INIT_PARAMS_FN


def get_forward_fn(*, required: bool = False) -> Optional[Callable[..., Any]]:
    """Returns the registered forward callable."""
    if _FORWARD_FN is None:
        _ensure_lazy_loaded()
    if _FORWARD_FN is None and required:
        raise _missing("forward function (`forward_fn`)")
    return _FORWARD_FN


def get_checkpoint_op(name: str, *, required: bool = False) -> Optional[Callable[..., Any]]:
    """Returns a registered checkpoint helper (`load_raw_checkpoint_dict`, `serialize_meta_dict`, `discover_latest_checkpoint`)."""
    if name not in _CHECKPOINT_OPS:
        _ensure_lazy_loaded()
    fn = _CHECKPOINT_OPS.get(name)
    if fn is None and required:
        raise _missing(f"checkpoint operation (`checkpoint_ops['{name}']`)")
    return fn


def get_tokenizer_cls(*, required: bool = False) -> Optional[type]:
    """Returns the registered tokenizer class."""
    if _TOKENIZER_CLS is None:
        _ensure_lazy_loaded()
    if _TOKENIZER_CLS is None and required:
        raise _missing("tokenizer class (`tokenizer_cls`)")
    return _TOKENIZER_CLS


def get_eval_engine_cls(*, required: bool = False) -> Optional[type]:
    """Returns the registered evaluation engine class."""
    if _EVAL_ENGINE_CLS is None:
        _ensure_lazy_loaded()
    if _EVAL_ENGINE_CLS is None and required:
        raise _missing("eval engine class (`eval_engine_cls`)")
    return _EVAL_ENGINE_CLS


def get_engram_shard_spec() -> tuple[Optional[type], Optional[Any]]:
    """Returns `(engram_shard_spec_cls, engram_shard_seeds)`."""
    if _ENGRAM_SHARD_SPEC_CLS is None or _ENGRAM_SHARD_SEEDS is None:
        _ensure_lazy_loaded()
    return _ENGRAM_SHARD_SPEC_CLS, _ENGRAM_SHARD_SEEDS


def get_dataset_builder(name: str) -> Optional[Callable[..., Any]]:
    """Returns a registered dataset builder callable (e.g. 'chat_thinking', 'layman_sft')."""
    if name not in _DATASET_BUILDERS:
        _ensure_lazy_loaded()
    return _DATASET_BUILDERS.get(name)


def reset_registry() -> None:
    """Clears registered state (intended for tests)."""
    global _ACTIVE_MODEL_FAMILY, _ACTIVE_REPO_ROOT, _ROLLOUT_FN, _MODEL_CONFIG_CLS
    global _PRESETS, _ENGRAM_LAYOUT_RESOLVER, _INIT_PARAMS_FN, _FORWARD_FN
    global _TOKENIZER_CLS, _EVAL_ENGINE_CLS, _ENGRAM_SHARD_SPEC_CLS, _ENGRAM_SHARD_SEEDS
    global _LAZY_PROVIDER, _LAZY_PROVIDER_LOADED
    _ACTIVE_MODEL_FAMILY = None
    _ACTIVE_REPO_ROOT = None
    _ROLLOUT_FN = None
    _MODEL_CONFIG_CLS = None
    _PRESETS = None
    _ENGRAM_LAYOUT_RESOLVER = None
    _INIT_PARAMS_FN = None
    _FORWARD_FN = None
    _CHECKPOINT_OPS.clear()
    _TOKENIZER_CLS = None
    _EVAL_ENGINE_CLS = None
    _ENGRAM_SHARD_SPEC_CLS = None
    _ENGRAM_SHARD_SEEDS = None
    _DATASET_BUILDERS.clear()
    _LAZY_PROVIDER = None
    _LAZY_PROVIDER_LOADED = False
