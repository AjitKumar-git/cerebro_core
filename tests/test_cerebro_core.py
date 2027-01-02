"""Smoke, hygiene, and guard tests for cerebro_core."""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
PKG_ROOT = REPO_ROOT / "cerebro_core"

INTERNAL_MODULES = {
    "cloud_sync",
    "corpus",
    "elastic_window",
    "hf_utils",
    "identity_sanitizer",
    "model_registry",
    "rectified_streamer",
    "graded_curriculum",
    "smart_mixture",
    "agentic_harness",
    "jax.sharding",
    "jax.spheroid_optimizer",
    "jax.scmer",
    "jax.rendezvous",
}


def _iter_pkg_files():
    return sorted(p for p in PKG_ROOT.rglob("*.py") if "__pycache__" not in p.parts)


def test_all_modules_parse_cleanly():
    files = _iter_pkg_files()
    assert len(files) >= 60
    for path in files:
        source = path.read_text(encoding="utf-8")
        ast.parse(source, filename=str(path))


def test_no_host_repo_src_or_scripts_imports():
    offenders = []
    pattern = re.compile(r"^\s*(?:from|import)\s+(?:src|scripts)\.")
    for path in _iter_pkg_files():
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if pattern.search(line):
                offenders.append(f"{path.relative_to(REPO_ROOT)}:{lineno}: {line.strip()}")
    assert not offenders, "Host-repo src.*/scripts.* imports found in cerebro_core:\n" + "\n".join(offenders)


def test_no_bare_excepts():
    bare = []
    for path in _iter_pkg_files():
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ExceptHandler) and node.type is None:
                bare.append(f"{path.relative_to(REPO_ROOT)}:{node.lineno}")
    assert not bare, f"Bare except handlers found: {bare}"


def test_negative_covariance_compat_shim():
    from cerebro_core.jax import negative_covariance, scmer

    assert negative_covariance.negative_covariance_loss is scmer.scmer_loss
    assert negative_covariance.compute_vocab_centroid is scmer.compute_vocab_centroid


def test_ast_math_evaluator_shared_and_bounded():
    from cerebro_core.agentic_harness import SandboxedToolExecutor
    from cerebro_core.tools.unified_tool_dispatcher import UnifiedToolDispatcher

    exec_calc = SandboxedToolExecutor().execute_calculator
    disp_calc = UnifiedToolDispatcher().execute_calculator

    assert exec_calc("2 + 3 * 4") == "14"
    assert disp_calc("2 + 3 * 4") == "14"
    assert float(disp_calc("sqrt(16)")) == 4.0
    assert exec_calc("pow(2, 10)") == "1024"

    # Reject unsafe constructs and unbounded exponents
    for bad in ("__import__('os').system('id')", "2 ** 5000", "open('/etc/passwd')"):
        res_e = exec_calc(bad)
        res_d = disp_calc(bad)
        assert "Error" in res_e, f"Expected error for {bad!r} in SandboxedToolExecutor, got {res_e!r}"
        assert "Error" in res_d, f"Expected error for {bad!r} in UnifiedToolDispatcher, got {res_d!r}"

    # Verify direct delegation to single source of truth
    node = ast.parse("1 + 2", mode="eval")
    assert SandboxedToolExecutor._eval_math_ast(node, {}) == UnifiedToolDispatcher._eval_math_ast(node, {}) == 3


def test_hf_utils_clean_and_env_token(monkeypatch):
    from cerebro_core import hf_utils

    assert hf_utils._clean_token(None) is None
    assert hf_utils._clean_token("") is None
    assert hf_utils._clean_token("null") is None
    assert hf_utils._clean_token('  "hf_test123"  ') == "hf_test123"

    monkeypatch.setenv("HF_TOKEN", "hf_from_env_abc")
    assert hf_utils.get_hf_token() == "hf_from_env_abc"


def test_cloud_sync_normalize_and_fail_closed(monkeypatch):
    from cerebro_core import cloud_sync

    assert cloud_sync.normalize_model_name("V5_Small") == "v5_small"
    assert cloud_sync.get_sync_token("explicit_tok") == "explicit_tok"

    for key in ("BIOFLO_SYNC_TOKEN", "CEREBRO_SYNC_TOKEN", "BIOFLO_PAIR_CODE"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(cloud_sync, "_read_token_from_dotenv", lambda _p: "")
    monkeypatch.setattr("os.path.isfile", lambda _p: False)
    with pytest.raises(ValueError, match="Missing sync token"):
        cloud_sync.get_sync_token(fail_closed=True)


def test_model_registry_repo_root():
    from cerebro_core.model_registry import get_repo_root

    root = get_repo_root()
    assert isinstance(root, str) and len(root) > 0


def test_model_registry_lazy_adapter_and_hooks():
    from cerebro_core import model_registry as mr

    mr.reset_registry()
    called = []

    def _provider():
        called.append(True)
        mr.register_model_adapter(
            family="v7",
            presets={"v7_tiny": {"dim": 64}},
            engram_layout_resolver=lambda cfg: {"total_params": 123},
            checkpoint_ops={"discover_latest_checkpoint": lambda d: (f"{d}/ckpt", None)},
            dataset_builders={"chat_thinking": lambda: "built"},
        )

    mr.register_lazy_adapter(_provider)
    assert called == []
    assert mr.get_presets(required=True) == {"v7_tiny": {"dim": 64}}
    assert called == [True]
    # Provider only invoked once even across multiple slot lookups
    assert mr.get_engram_layout_resolver()(object()) == {"total_params": 123}
    assert mr.get_checkpoint_op("discover_latest_checkpoint", required=True)("dir") == ("dir/ckpt", None)
    assert mr.get_dataset_builder("chat_thinking")() == "built"
    assert called == [True]
    assert mr.get_model_family() == "v7"
    with pytest.raises(RuntimeError, match="register_model_adapter"):
        mr.get_model_config_cls(required=True)
    mr.reset_registry()
