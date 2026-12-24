"""Regression tests for S5 routing: bounded harvest, step calibration, isolated region, label_permute (bug A6)."""

from __future__ import annotations

import dataclasses
import json
import math
import tracemalloc
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import biocrrl.preprocessing as prep
from biocrrl import rl
from biocrrl.core import BioCRRLConfig, ExtractedCircuit
from biocrrl.core.exceptions import BioCRRLError, SelectionValidationError
from biocrrl.core.hardware import HardwareFallbackChain
from biocrrl.estimators import BioCRRLClassifier
from biocrrl.readouts import ColumnChunkedDualRidge, IdentityProjector, StandardOSNAP, TemperatureCalibrator
from biocrrl.rl.routing_experts import _load_super_regions
from biocrrl.strategies import _shared as sh
from tests.test_ci_golden_e2e import _make_regional_circuit, _make_separable_3class

SUPER_REGIONS = _load_super_regions("configs/taxonomy/default.yaml")
CX_MB = tuple(SUPER_REGIONS["CX"] + SUPER_REGIONS["MB"])
FAST = {
    "strategy": "s5_routing", "device": "cpu", "d_proj": 32, "k_proj": 2, "batch_size": 8,
    "n_envs": 4, "rollout_steps": 16, "max_steps": 32, "hidden_dim": 16,
}


def _layer4_circuit(**changes: Any) -> ExtractedCircuit:
    return dataclasses.replace(_make_regional_circuit(24), **{"canonical_layer": 4, "neuropils": CX_MB, **changes})


def _region_circuit() -> ExtractedCircuit:
    """Stand-in for an extracted region: half its neurons are based in CX, half in MB."""
    return dataclasses.replace(_make_regional_circuit(16, seed=7), cache_key="synth_region", canonical_layer=2)


def _noisy_series(y: np.ndarray, t_max: int, seed: int = 1) -> list[np.ndarray]:
    """Variable-length series whose class shows in a noisy offset, so step logits are far noisier than means."""
    rng = np.random.default_rng(seed)
    lengths = rng.integers(t_max // 2, t_max + 1, size=y.size)
    return [(0.6 * (c - 1.0) + rng.normal(0, 0.3) + rng.normal(0, 1.5, (1, n))).astype(np.float32) for c, n in zip(y, lengths, strict=True)]


def _bank_run(y: np.ndarray, folds: Any, backend: str = "pytorch", n_neurons: int = 24, t_max: int = 40, d_proj: int = 8) -> dict[str, Any]:
    circuit = _make_regional_circuit(n_neurons)
    cfg = BioCRRLConfig.from_flat_params(task_type="classification", **{**FAST, "backend": backend, "d_proj": d_proj})
    items = _noisy_series(y, t_max)
    plan = HardwareFallbackChain().resolve(cfg, circuit=circuit, n_samples=len(items), median_length=t_max, n_classes=3)
    _, _, _, stepper, projector = sh._build_base_pipeline(cfg, circuit, 1, plan)
    bank = rl.RegionExpertBank(circuit, ("CX", "MB"), d_expert=n_neurons, k_proj=2, seed=5)

    def batches() -> Any:
        return prep.iter_padded_batches(items, batch_size=8)

    return {
        "bank": bank, "stepper": stepper, "projector": projector, "batches": batches, "y": y, "folds": folds,
        "fit": lambda: bank.fit_and_harvest_oof(stepper, projector, batches, y.size, y, 3, folds),
    }


def _reference_logits(run: dict[str, Any]) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Held-out step and sequence logits from the full stored state trajectory (the memory-hungry way)."""
    y, folds, bank = run["y"], run["folds"], run["bank"]
    full = rl.JaggedTrajectoryCache.harvest(run["stepper"], IdentityProjector(bank.n_neurons), run["batches"](), y.size)
    onehot, everyone = np.eye(3)[y], np.arange(y.size)
    step_ref, seq_ref = [], []
    for k, (_, idx) in enumerate(bank.partition):
        phi = StandardOSNAP(idx.size, d_proj=min(bank.d_expert, idx.size), k_proj=2, seed=5 + 101 * k)
        z = np.asarray(phi.project_nb(full.z_flat[:, idx].T)).T
        means = np.stack([z[full.offsets[i] : full.offsets[i + 1]].mean(axis=0, dtype=np.float64) for i in everyone])
        step, seq = np.empty((len(z), 3)), np.empty((y.size, 3))
        for train, held in folds or [(everyone, everyone)]:
            solver = ColumnChunkedDualRidge(lambda0=1e-4).fit(means[train], onehot[train])
            seq[held] = solver.predict_raw(means[held])
            for i in held:
                rows = slice(full.offsets[i], full.offsets[i + 1])
                step[rows] = solver.predict_raw(z[rows])
        step_ref.append(step)
        seq_ref.append(seq)
    return step_ref, seq_ref


def _log_softmax(x: np.ndarray) -> np.ndarray:
    x = x - x.max(axis=-1, keepdims=True)
    return x - np.log(np.exp(x).sum(axis=-1, keepdims=True))


def _sequence_averaged_nll(logits: np.ndarray, beta: float, y: np.ndarray, offsets: np.ndarray) -> float:
    lp = _log_softmax(beta * logits)
    return -float(np.mean([lp[offsets[i] : offsets[i + 1], c].mean() for i, c in enumerate(y)]))


Y_BALANCED = np.arange(24) % 3
FOLD_MODES = {
    "stratified_kfold": Y_BALANCED,
    "loo": np.array([0] * 6 + [1] * 5 + [2]),
    "none": Y_BALANCED,
}


@pytest.mark.parametrize("backend", ["pytorch", "tensorflow"])
@pytest.mark.parametrize("mode", FOLD_MODES)
def test_streamed_harvest_matches_the_stored_trajectory_computation(mode: str, backend: str) -> None:
    y = FOLD_MODES[mode]
    folds = () if mode == "none" else prep.resolve_s5_crossfit_splits(y).folds
    if mode == "loo":
        assert len(folds) == y.size
    run = _bank_run(y, folds, backend)
    step_ref, seq_ref = _reference_logits(run)
    cache = run["fit"]()

    plain = rl.JaggedTrajectoryCache.harvest(run["stepper"], run["projector"], run["batches"](), y.size)
    np.testing.assert_array_equal(cache.z_flat, plain.z_flat)
    np.testing.assert_array_equal(cache.offsets, plain.offsets)
    assert len(set(cache.t_eff.tolist())) > 1  # Lengths really vary.
    for k, expert in enumerate(run["bank"].experts):
        np.testing.assert_allclose(cache.oof_log_probs[:, k], _log_softmax(expert.temperature * step_ref[k]), atol=2e-5)
        assert expert.oof_seq_accuracy == np.mean(seq_ref[k].argmax(axis=1) == y)
        if mode == "none":
            assert expert.temperature == 10.0

    again = run["bank"].harvest_inference_cache(run["stepper"], run["projector"], run["batches"], y.size)
    np.testing.assert_array_equal(again.z_flat, cache.z_flat)
    if mode == "none":  # Without folds the training log-probs already come from the final experts.
        np.testing.assert_array_equal(again.oof_log_probs, cache.oof_log_probs)


def test_harvest_never_holds_per_step_regional_features() -> None:
    y = np.arange(30) % 3
    run = _bank_run(y, prep.resolve_s5_crossfit_splits(y).folds, n_neurons=240, t_max=240)
    run["fit"]()  # Warm lazy imports and projector caches before measuring.
    tracemalloc.start()
    try:
        cache = run["fit"]()
        extra = tracemalloc.get_traced_memory()[1] - cache.z_flat.nbytes - cache.oof_log_probs.nbytes
    finally:
        tracemalloc.stop()
    dense = 4 * int(cache.offsets[-1]) * sum(e.projector.d_proj for e in run["bank"].experts)
    assert extra < 0.5 * dense, f"working memory {extra / 1e6:.2f} MB vs dense regional buffer {dense / 1e6:.2f} MB"


def test_temperature_minimises_the_step_nll_the_router_accumulates() -> None:
    y = np.arange(45) % 3
    run = _bank_run(y, prep.resolve_s5_crossfit_splits(y).folds, t_max=60)
    step_ref, seq_ref = _reference_logits(run)
    cache = run["fit"]()
    for k, expert in enumerate(run["bank"].experts):
        old_beta = TemperatureCalibrator().fit(seq_ref[k], y)

        def nll(beta: float, logits: np.ndarray = step_ref[k]) -> float:
            return _sequence_averaged_nll(logits, beta, y, cache.offsets)

        assert nll(expert.temperature) < nll(old_beta) - 1e-3
        assert nll(expert.temperature) <= min(nll(expert.temperature * f) for f in (0.8, 1.25)) + 1e-9


def test_calibrator_sample_weights(monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(3)
    y = rng.integers(0, 3, 200)
    logits = rng.normal(0, 0.4, (200, 3))
    logits[np.arange(200), y] += 0.3
    counts = rng.integers(1, 4, 200)
    plain = TemperatureCalibrator().fit(logits, y)
    assert TemperatureCalibrator().fit(logits, y, sample_weights=np.full(200, 0.25)) == pytest.approx(plain, rel=1e-4)
    weighted = TemperatureCalibrator().fit(logits, y, sample_weights=counts)
    assert weighted == pytest.approx(TemperatureCalibrator().fit(np.repeat(logits, counts, 0), np.repeat(y, counts)), rel=1e-4)
    monkeypatch.setattr("biocrrl.readouts.calibration._CHUNK_ELEMENTS", 21)
    assert TemperatureCalibrator().fit(logits, y, sample_weights=counts) == pytest.approx(weighted, rel=1e-4)
    for bad in (np.ones(5), np.zeros(200), np.full(200, -1.0), np.full(200, np.nan)):
        with pytest.raises(BioCRRLError):
            TemperatureCalibrator().fit(logits, y, sample_weights=bad)


def _patch_extraction(monkeypatch: pytest.MonkeyPatch, active: ExtractedCircuit, region: Any) -> list[BioCRRLConfig]:
    """Replace connectome access; `region` is the region circuit, or an exception to raise."""
    seen: list[BioCRRLConfig] = []

    def resolve(self: Any, cfg: BioCRRLConfig, circuit: ExtractedCircuit | None = None) -> ExtractedCircuit:
        if circuit is not None:
            return circuit
        seen.append(cfg)
        if len(seen) == 1:
            return active
        if isinstance(region, Exception):
            raise region
        return region

    monkeypatch.setattr(BioCRRLClassifier, "_resolve_circuit", resolve)
    return seen


@pytest.mark.parametrize("backend", ["pytorch", "tensorflow"])
def test_isolated_region_is_a_matched_out_of_fold_run(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, backend: str) -> None:
    region = _region_circuit()
    seen = _patch_extraction(monkeypatch, _layer4_circuit(), region)
    X, y, X_te, _ = _make_separable_3class(n_per_cls=6)
    X = X + np.random.default_rng(0).normal(0, 2.0, X.shape).astype(np.float32)  # Keeps accuracies away from 1.
    clf = BioCRRLClassifier(selection="CX+MB", backend=backend, weight_norm="in_strength", null_model="ms", null_index=3, seed=11, **FAST).fit(X, y)
    diag = clf.diagnostics_

    k = int(np.argmax([e.oof_seq_accuracy for e in clf.strategy_.expert_bank_.experts]))
    name = clf.strategy_.expert_bank_.experts[k].name
    assert [c.selection.query for c in seen] == ["CX+MB", name]
    active_cfg, region_cfg = (c.model_dump() for c in seen)
    active_cfg["selection"]["query"] = region_cfg["selection"]["query"]
    assert active_cfg == region_cfg  # Only the query changed: seed, null model, and weight norm did not.

    # Independent recomputation from the stored trajectory of the isolated circuit.
    items = prep.normalize_input_collection(prep.znormalise_series(X))
    _, _, _, stepper, _ = sh._build_base_pipeline(clf.config_, region, 2, clf.plan_)
    states = rl.JaggedTrajectoryCache.harvest(stepper, IdentityProjector(16), prep.iter_padded_batches(items, batch_size=8), len(items), clf.plan_.k_sub)
    idx = np.flatnonzero(np.isin(region.primary_neuropils, SUPER_REGIONS[name]))
    assert idx.size == 8
    means = np.stack([states.get_sequence_z(i)[:, idx].mean(axis=0, dtype=np.float64) for i in range(len(items))])
    hits = np.empty(y.size, dtype=bool)
    for tr, va in prep.resolve_s5_crossfit_splits(y, seed=11).folds:
        hits[va] = ColumnChunkedDualRidge(lambda0=1e-4).fit(means[tr], np.eye(3)[y[tr]]).predict_raw(means[va]).argmax(1) == y[va]
    assert diag["controls"]["best_isolated_region_acc"] == pytest.approx(hits.mean())
    assert diag["isolated_region_evaluated"] is True and diag["isolated_region_reason"] == ""
    assert (diag["isolated_region_name"], diag["isolated_region_n_neurons"], diag["isolated_region_n_readout_neurons"]) == (name, 16, 8)
    assert diag["isolated_region_matched_expert_oof_acc"] == max(clf.strategy_.expert_bank_.expert_oof_accs)

    # The injected callable is dropped after use and never reaches the archive; predictions survive the round trip.
    assert clf.strategy_._region_resolver is None
    path = clf.save(tmp_path / "s5.biocrrl")
    with zipfile.ZipFile(path) as zf:
        assert "resolver" not in zf.read("metadata.json").decode()
    loaded = BioCRRLClassifier.load(path, circuit=_layer4_circuit())
    np.testing.assert_allclose(loaded.predict_proba(X_te), clf.predict_proba(X_te), atol=1e-6)
    assert loaded.diagnostics_["controls"] == diag["controls"]


def _fit_reason(monkeypatch: pytest.MonkeyPatch, active: ExtractedCircuit, region: Any, y: np.ndarray | None = None, **params: Any) -> tuple[dict[str, Any], int]:
    seen = _patch_extraction(monkeypatch, active, region)
    X, y_default, _, _ = _make_separable_3class(n_per_cls=5)
    clf = BioCRRLClassifier(selection="CX+MB", **{**FAST, **params}).fit(X, y_default if y is None else y)
    return clf.diagnostics_, len(seen)


@pytest.mark.parametrize(
    ("changes", "params", "expected"),
    [
        ({"canonical_layer": 3}, {}, "is layer 3"),
        ({"canonical_layer": 2}, {}, "is layer 2"),
        ({"neuropils": ("SAD", "PRW")}, {}, "is not part of selection"),
        ({"primary_neuropils": np.array(["GNG"] * 24)}, {}, "arbitrary neuron block"),
        ({}, {"null_model": "snowball"}, "snowball"),
    ],
)
def test_region_that_is_not_part_of_the_circuit_is_not_evaluated(
    monkeypatch: pytest.MonkeyPatch, changes: dict[str, Any], params: dict[str, Any], expected: str
) -> None:
    diag, extractions = _fit_reason(monkeypatch, _layer4_circuit(**changes), _region_circuit(), **params)
    assert expected in diag["isolated_region_reason"]
    assert diag["isolated_region_evaluated"] is False and math.isnan(diag["controls"]["best_isolated_region_acc"])
    assert extractions == 1  # No wasted extraction.


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (MemoryError("Unable to allocate 3 GiB"), "Not enough memory"),
        (RuntimeError("DefaultCPUAllocator: not enough memory: you tried to allocate 9 bytes."), "Not enough memory"),
        (SelectionValidationError("empty graph after pruning"), "Extraction of"),
        (FileNotFoundError("connections.feather"), "Extraction of"),
    ],
)
def test_expected_failures_become_a_reason_and_not_a_number(monkeypatch: pytest.MonkeyPatch, error: Exception, expected: str) -> None:
    diag, extractions = _fit_reason(monkeypatch, _layer4_circuit(), error)
    assert extractions == 2
    assert expected in diag["isolated_region_reason"] and str(error) in diag["isolated_region_reason"]
    assert diag["isolated_region_evaluated"] is False and math.isnan(diag["controls"]["best_isolated_region_acc"])


@pytest.mark.parametrize("error", [TypeError("bug"), RuntimeError("shape mismatch"), KeyError("bug")])
def test_programming_errors_are_not_swallowed(monkeypatch: pytest.MonkeyPatch, error: Exception) -> None:
    with pytest.raises(type(error)):
        _fit_reason(monkeypatch, _layer4_circuit(), error)


def test_unevaluated_control_survives_every_consumer(tmp_path: Path) -> None:
    from biocrrl.app.experiment_figures import s5_control_rows
    from biocrrl.tracking.mlflow_observer import _to_json_safe

    X, y, X_te, _ = _make_separable_3class(n_per_cls=5)
    clf = BioCRRLClassifier(selection="CX+MB", **FAST).fit(X, y, circuit=_layer4_circuit())
    controls = clf.diagnostics_["controls"]
    assert "passed explicitly" in clf.diagnostics_["isolated_region_reason"]
    assert math.isnan(controls["best_isolated_region_acc"])
    assert all(0.0 <= v <= 1.0 for name, v in controls.items() if name != "best_isolated_region_acc")

    logged = json.loads(json.dumps(_to_json_safe(clf.diagnostics_), allow_nan=False))
    assert logged["controls"]["best_isolated_region_acc"] is None and logged["isolated_region_evaluated"] is False
    assert len(s5_control_rows(0.5, controls)) == 7
    loaded = BioCRRLClassifier.load(clf.save(tmp_path / "m.biocrrl"), circuit=_layer4_circuit())
    # v14.5 F4: checkpoint metadata is strict JSON, so the unevaluated control comes back as None, not NaN.
    assert loaded.diagnostics_["controls"]["best_isolated_region_acc"] is None
    rows = s5_control_rows(0.5, loaded.diagnostics_["controls"])
    assert len(rows) == 7 and sum(r["Accuracy"] is None for r in rows) == 1
    np.testing.assert_array_equal(loaded.predict(X_te), clf.predict(X_te))


def test_no_fold_labels_have_no_isolated_accuracy(monkeypatch: pytest.MonkeyPatch) -> None:
    y = np.array([0] * 60 + [1] * 60 + [2])
    X = np.stack([np.full((1, 12), c, dtype=np.float32) for c in y]) + np.random.default_rng(0).normal(0, 1, (y.size, 1, 12)).astype(np.float32)
    _patch_extraction(monkeypatch, _layer4_circuit(), _region_circuit())
    diag = BioCRRLClassifier(selection="CX+MB", **FAST).fit(X, y).diagnostics_
    assert diag["crossfit_mode"] == "disabled_tiny_class"
    assert "Cross-fitting is disabled" in diag["isolated_region_reason"]


def test_label_permute_gives_experts_and_oracle_the_same_labels(monkeypatch: pytest.MonkeyPatch) -> None:
    from biocrrl.core.seeds import SeedRegistry
    from biocrrl.rl.oracle import CleanRewardOracle

    seen: dict[str, np.ndarray] = {}
    bank_fit, oracle_init = rl.RegionExpertBank.fit_and_harvest_oof, CleanRewardOracle.__init__

    def spy_fit(self: Any, stepper: Any, proj: Any, batches: Any, m: int, y_enc: np.ndarray, *args: Any, **kw: Any) -> Any:
        seen["experts"] = np.array(y_enc)
        return bank_fit(self, stepper, proj, batches, m, y_enc, *args, **kw)

    def spy_init(self: Any, **kw: Any) -> None:
        seen["oracle"] = np.array(kw["y_labels"])
        oracle_init(self, **kw)

    monkeypatch.setattr(rl.RegionExpertBank, "fit_and_harvest_oof", spy_fit)
    monkeypatch.setattr(CleanRewardOracle, "__init__", spy_init)
    X, y, _, _ = _make_separable_3class(n_per_cls=8)
    clf = BioCRRLClassifier(selection="CX+MB", permutation_control="label_permute", seed=5, **FAST).fit(X, y, circuit=_make_regional_circuit(24))
    np.testing.assert_array_equal(seen["experts"], rl.permute_labels(y, SeedRegistry(5).int_seed("ppo")))
    np.testing.assert_array_equal(seen["experts"], seen["oracle"])
    assert not np.array_equal(seen["experts"], y)
    assert clf.diagnostics_["oracle_audit"]["permutation_mode"] == "label_permute"
    assert clf.diagnostics_["label_reference"] == "permuted_training_labels"

    clean = BioCRRLClassifier(selection="CX+MB", seed=5, **FAST).fit(X, y, circuit=_make_regional_circuit(24)).diagnostics_
    np.testing.assert_array_equal(seen["experts"], y)
    np.testing.assert_array_equal(seen["oracle"], y)
    assert clean["label_reference"] == "true_training_labels"
    assert clean["train_accuracy"] == clean["train_accuracy_true_labels"]


def test_label_permute_collapses_test_accuracy_to_chance() -> None:
    """Permuted fits map each of the 3 tight clusters to an arbitrary class, so one fit's accuracy has sd <= 0.28.

    That spread comes from the permutation, not the test size, hence 20 seeds: band = 1/3 +- 3 standard errors.
    """
    n_seeds = 20
    circuit = _make_regional_circuit(24)
    X, y, _, _ = _make_separable_3class(seed=1, n_per_cls=10)
    X_te, y_te, _, _ = _make_separable_3class(seed=2, n_per_cls=60)

    def accuracy(seed: int, control: str) -> float:
        clf = BioCRRLClassifier(selection="CX+MB", permutation_control=control, seed=seed, **{**FAST, "batch_size": 64})
        return float(np.mean(clf.fit(X, y, circuit=circuit).predict(X_te) == y_te))

    assert min(accuracy(s, "none") for s in range(3)) >= 0.9
    permuted = [accuracy(s, "label_permute") for s in range(n_seeds)]
    band = 3.0 * 0.28 / math.sqrt(n_seeds)
    assert abs(float(np.mean(permuted)) - 1.0 / 3.0) <= band, f"mean {np.mean(permuted):.3f}, accuracies {np.round(permuted, 2)}"
