"""v14.5 engine fixes F1-F6 (plan: Conversation/phd_connectome_rl_v14.5_Carbon_SOTA_Automation_and_Fixes_Plan.md)."""

from __future__ import annotations

import json
import shutil
import uuid
from collections.abc import Iterator
from dataclasses import fields, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar

import numpy as np
import pytest
import torch

import biocrrl.preprocessing as prep
from biocrrl import rl
from biocrrl.app import runner, sweeps
from biocrrl.connectome.cache import ConnectomeCache
from biocrrl.connectome.cache_store import load_circuit_from_disk, save_circuit_to_disk
from biocrrl.connectome.scaling import quick_esp_check_cpu
from biocrrl.connectome.snowball import sample_connected_snowball
from biocrrl.core.config import BioCRRLConfig
from biocrrl.core.contracts import PlasticEdgeIndexMap
from biocrrl.core.exceptions import SelectionValidationError
from biocrrl.estimators.base import _json_safe
from biocrrl.estimators.classifier import BioCRRLClassifier
from biocrrl.experiments import shard_runner
from biocrrl.experiments.dual_backend_runner import _align_forecast_target
from biocrrl.strategies._shared import _early_normaliser
from tests.test_ci_golden_e2e import _make_regional_circuit
from tests.test_patch_plan_rl import _routing_env

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def folder() -> Iterator[Path]:
    path = ROOT / ".tmp" / f"test_v145_{uuid.uuid4().hex[:8]}"
    path.mkdir(parents=True)
    yield path
    shutil.rmtree(path, ignore_errors=True)


# ---------------------------------------------------------------- F1
def test_f1_snowball_of_the_whole_brain_is_refused() -> None:
    with pytest.raises(SelectionValidationError, match="proper subcircuit smaller than ALL"):
        sample_connected_snowball(SimpleNamespace(n_neurons=7), target_n=7)


def test_f1_sweep_reports_the_refusal_as_its_skip_reason(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(_: str, params: dict[str, Any]) -> Any:
        if params["null_model"] == "snowball":
            raise SelectionValidationError("null_model='snowball' requires a proper subcircuit smaller than ALL")
        return SimpleNamespace(root_ids=np.arange(3))

    monkeypatch.setattr(runner, "resolve_circuit", refuse)
    reason = sweeps.snowball_skip_reason("classification", {"null_model": "snowball", "null_index": 0})
    assert reason.startswith("Not a surrogate:") and "smaller than ALL" in reason


# ---------------------------------------------------------------- F2
def test_f2_dual_backend_scores_the_steps_right_after_training() -> None:
    y_test = np.arange(30.0)[None]
    np.testing.assert_array_equal(_align_forecast_target(y_test, (1, 5)), y_test[:, :5])
    np.testing.assert_array_equal(_align_forecast_target(np.arange(30.0), (2, 4)), np.tile(np.arange(4.0), (2, 1)))


class _FakeForecaster:
    """Forecasts the true test values: an aligned target gives zero error, a misaligned one does not."""

    made: ClassVar[list[dict[str, Any]]] = []

    def __init__(self, **params: Any) -> None:
        self.made.append(params)
        self.diagnostics_: dict[str, Any] = {}

    def fit(self, y: Any, X: Any = None, circuit: Any = None) -> _FakeForecaster:
        return self

    def predict(self, fh: list[int]) -> np.ndarray:
        return 100.0 + np.asarray(fh, dtype=np.float64)[None] - 1


def test_f2_shard_runner_filters_params_and_aligns_the_target(monkeypatch: pytest.MonkeyPatch, folder: Path) -> None:
    monkeypatch.setattr(shard_runner, "estimator_class", lambda task: _FakeForecaster)
    params = {"task_type": "forecasting", "horizon": 5, "device": "cpu", "class_weight": "balanced"}
    spec = shard_runner.ShardSpec("CX", "toy", "static_ridge", "pytorch", 1, params)
    data = {"y_train": np.arange(100.0)[None], "y_test": 100.0 + np.arange(40.0)[None], "X_train": None}
    path = shard_runner.AtomicShardRunner(folder).run_shard(spec, dataset_loader=lambda _: data)
    record = json.loads(path.read_text(encoding="utf-8"))
    assert record["metrics"]["nrmse"] == pytest.approx(0.0, abs=1e-12)  # First 5 test steps, not the last 5.
    assert set(record["ignored_params"]) == {"task_type", "class_weight"}  # class_weight: classifier only.
    assert "task_type" not in _FakeForecaster.made[-1] and _FakeForecaster.made[-1]["horizon"] == 5


# ---------------------------------------------------------------- F3
def test_f3_echo_state_result_follows_the_leak_rate(monkeypatch: pytest.MonkeyPatch, folder: Path) -> None:
    base = _make_regional_circuit(n_neurons=24, seed=42)
    old = {f.name: getattr(base.kc_mbon_map, f.name) for f in fields(PlasticEdgeIndexMap)}
    kc = PlasticEdgeIndexMap(**{k: None if v is None else torch.as_tensor(np.asarray(v)) for k, v in old.items()})
    circuit = replace(base, kc_mbon_map=kc, esp_alpha=0.2)
    npz, meta = folder / "c.npz", folder / "c.json"
    save_circuit_to_disk(circuit, npz, meta, esp_checked=True)
    cache, calls = ConnectomeCache(cache_dir=str(folder)), []
    real = quick_esp_check_cpu

    def counting(*args: Any, **kwargs: Any) -> tuple[float, bool]:
        calls.append(kwargs["alpha"])
        return real(*args, **kwargs)

    monkeypatch.setattr("biocrrl.connectome.cache.quick_esp_check_cpu", counting)
    same = cache._for_alpha(circuit, BioCRRLConfig.from_flat_params(alpha=0.2), meta)
    assert same is circuit and calls == []
    other = cache._for_alpha(circuit, BioCRRLConfig.from_flat_params(alpha=0.9), meta)
    assert other.esp_alpha == 0.9 and calls == [0.9]
    assert other.w_init_csr_cpu is circuit.w_init_csr_cpu  # Same weights; only the check is redone.
    cache._for_alpha(circuit, BioCRRLConfig.from_flat_params(alpha=0.9), meta)
    assert calls == [0.9]  # Remembered.
    assert json.loads(meta.read_text(encoding="utf-8"))["esp_alpha"] == 0.9
    reloaded, _ = load_circuit_from_disk(npz, meta, circuit.cache_key, circuit.manifest_hash)
    assert reloaded.esp_alpha == 0.9 and reloaded.esp_delta == pytest.approx(other.esp_delta)
    assert sorted(p.name for p in folder.iterdir()) == ["c.json", "c.npz"]  # No second weight file.


# ---------------------------------------------------------------- F4
def test_f4_checkpoint_metadata_is_strict_json() -> None:
    safe = _json_safe({"a": float("nan"), "b": [np.float32(np.inf), 1.5], "c": np.array([1.0, np.nan]), "d": 2})
    assert safe == {"a": None, "b": [None, 1.5], "c": [1.0, None], "d": 2}
    json.dumps(safe, allow_nan=False)


# ---------------------------------------------------------------- F5
def test_f5_greedy_routing_reports_each_region_share() -> None:
    _, cache, _, fracs = _routing_env("step")
    pattern = np.array([0, 0, 3, 1])
    out = rl.evaluate_routing_policy_greedy(cache, lambda obs, mask: pattern[np.arange(obs.shape[0]) % 4], fracs)
    usage, steps = out["expert_usage_fractions"], np.concatenate(out["selected_experts"])
    assert usage.shape == (4,) and usage.sum() == pytest.approx(1.0)
    np.testing.assert_allclose(usage, np.bincount(steps, minlength=4) / steps.size)
    assert usage[2] == 0.0


# ---------------------------------------------------------------- F6
def test_f6_causal_imputation_never_looks_ahead() -> None:
    x = np.array([[np.nan, 2.0, np.nan, 5.0, np.nan]])
    items, mask = prep.causal_impute_missing_temporal([x], append_observed_mask=True)
    np.testing.assert_array_equal(items[0][0], [2.0, 2.0, 2.0, 5.0, 5.0])  # Leading gap: first observation.
    np.testing.assert_array_equal(items[0][1], [0, 1, 0, 1, 0]) and np.testing.assert_array_equal(mask, [False, True])
    later = x.copy()
    later[0, 3] = 50.0
    assert prep.causal_impute_missing_temporal([later])[0][0][0, 2] == 2.0
    empty = prep.causal_impute_missing_temporal([np.full((1, 3), np.nan)])[0][0]
    np.testing.assert_array_equal(empty, np.zeros((1, 3)))


def test_f6_full_mode_z_normalises_whole_series() -> None:
    x = np.random.default_rng(0).normal(3.0, 2.0, size=(2, 40))
    x[1, 5] = np.nan
    items, _ = prep.full_normalise_series([x])
    filled = prep.causal_impute_missing_temporal([x])[0][0]
    np.testing.assert_allclose(items[0], prep.znormalise_series([filled])[0], atol=1e-6)
    np.testing.assert_allclose(items[0].mean(axis=1), 0.0, atol=1e-5)


def test_f6_option_selects_the_early_normaliser() -> None:
    assert BioCRRLConfig().input.early_norm_mode == "causal"
    cfg = BioCRRLConfig.from_flat_params(early_norm_mode="full")
    assert _early_normaliser(cfg) is prep.full_normalise_series
    assert _early_normaliser(BioCRRLConfig()) is prep.causal_normalise_series
    assert BioCRRLClassifier(early_norm_mode="full").get_params()["early_norm_mode"] == "full"
