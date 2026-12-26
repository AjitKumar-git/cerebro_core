"""
Lightweight runtime registry so shared `cerebro_core` modules (e.g., `cloud_sync`,
`spheroid_optimizer`, `scmer_optimizer`) work across V5, V6, and future versions
without importing any version-specific `v*_model` or `v*_config` module.
"""

from __future__ import annotations

import os
from typing import Any, Callable, Optional

_ACTIVE_MODEL_FAMILY: Optional[str] = None
_ACTIVE_REPO_ROOT: Optional[str] = None
_ROLLOUT_FN: Optional[Callable[..., Any]] = None
_MODEL_CONFIG_CLS: Optional[type] = None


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
) -> None:
    """Registers the active model's training rollout callable and config class."""
    global _ROLLOUT_FN, _MODEL_CONFIG_CLS
    if family is not None:
        set_model_family(family)
    if rollout_fn is not None:
        _ROLLOUT_FN = rollout_fn
    if config_cls is not None:
        _MODEL_CONFIG_CLS = config_cls


def get_rollout_fn() -> Callable[..., Any]:
    """Returns the registered `training_rollout` callable for the active model."""
    if _ROLLOUT_FN is not None:
        return _ROLLOUT_FN
    raise RuntimeError(
        "No training rollout function registered with cerebro_core.model_registry. "
        "Pass `rollout_fn=...` explicitly or call "
        "`cerebro_core.model_registry.register_model_adapter(rollout_fn=training_rollout)` "
        "(importing your version's `src.jax.spheroid_optimizer` shim does this automatically)."
    )


def get_model_config_cls() -> Optional[type]:
    """Returns the registered model config class, if any."""
    return _MODEL_CONFIG_CLS


def reset_registry() -> None:
    """Clears registered state (intended for tests)."""
    global _ACTIVE_MODEL_FAMILY, _ACTIVE_REPO_ROOT, _ROLLOUT_FN, _MODEL_CONFIG_CLS
    _ACTIVE_MODEL_FAMILY = None
    _ACTIVE_REPO_ROOT = None
    _ROLLOUT_FN = None
    _MODEL_CONFIG_CLS = None
