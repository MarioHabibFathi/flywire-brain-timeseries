"""Regression tests for patch-plan items A2, A4, B4, B5, and B7."""

from __future__ import annotations

import shutil
import uuid
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
import torch

from biocrrl.connectome import ConnectomeCache, SelectionParser, TaxonomyRegistry
from biocrrl.connectome.scaling import apply_weight_normalisation
from biocrrl.core import BioCRRLConfig, DataCorruptionError
from biocrrl.data import discover_local_ucr_datasets, load_ucr_dataset_by_name, load_ucr_tsv_split
from biocrrl.estimators import BioCRRLClassifier, BioCRRLForecaster
from biocrrl.eval import compute_canonical_auc_pareto, one_sided_null_z_and_phipson_smyth
from tests.test_circuit_cache_key import _config, cache_dir, connectome  # noqa: F401 - pytest fixtures

UCR_ROOT = Path("F:/Stage/UCRArchive_2018")
needs_ucr = pytest.mark.skipif(not UCR_ROOT.is_dir(), reason="local UCR archive is not mounted")


@pytest.fixture
def folder() -> Iterator[Path]:
    path = Path(__file__).resolve().parent.parent / ".tmp" / f"test_plan_{uuid.uuid4().hex[:8]}"
    path.mkdir(parents=True)
    yield path
    shutil.rmtree(path, ignore_errors=True)


# ---------------------------------------------------------------- A2
@pytest.mark.parametrize("estimator", [BioCRRLClassifier, BioCRRLForecaster])
def test_a2_every_searchable_selection_is_a_valid_query(estimator) -> None:
    parser = SelectionParser(TaxonomyRegistry())
    options = estimator.get_search_space()["selection"]
    assert len(options) >= 10
    assert all(parser.parse(token).neuropils for token in options)


# ---------------------------------------------------------------- A4
def _write_split(folder: Path, name: str, train: list[str], test: list[str]) -> tuple[Path, Path]:
    paths = folder / f"{name}_TRAIN.tsv", folder / f"{name}_TEST.tsv"
    for path, rows in zip(paths, (train, test), strict=True):
        path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return paths


def test_a4_summary_check_applies_without_a_dataset_name(folder: Path) -> None:
    """CricketX must have 390 training rows; one row is a corrupt file whatever the caller passes."""
    with pytest.raises(DataCorruptionError, match="Row count mismatch"):
        load_ucr_tsv_split(*_write_split(folder, "CricketX", ["1\t0.1\t0.2"], ["1\t0.1\t0.2"]))


def test_a4_nan_padding_is_trimmed_for_unknown_datasets(folder: Path) -> None:
    ds = load_ucr_tsv_split(*_write_split(
        folder, "Unknown", ["1\t1\t2\t3\t4", "2\t1\tNaN\t3\tNaN"], ["1\t5\t6\tNaN\tNaN", "2\t1\t2\t3\t4"]))
    assert [x.shape[1] for x in ds.X_train] == [4, 3] and [x.shape[1] for x in ds.X_test] == [2, 4]
    assert np.isnan(ds.X_train[1][0, 1])  # An interior gap is missing data, not padding.


def test_a4_equal_length_data_keeps_its_shape(folder: Path) -> None:
    rows = ["1\t1\tNaN\t3", "2\t4\t5\t6"]
    assert load_ucr_tsv_split(*_write_split(folder, "Unknown", rows, rows)).X_train.shape == (2, 1, 3)


def test_a4_discovery_lists_complete_datasets_only(folder: Path) -> None:
    for name in ("Whole", "Half"):
        (folder / name).mkdir()
        _write_split(folder / name, name, ["1\t1\t2", "2\t3\t4"], ["1\t1\t2", "2\t3\t4"])
    (folder / "Half" / "Half_TEST.tsv").unlink()
    assert discover_local_ucr_datasets(folder) == ["Whole"]
    assert load_ucr_dataset_by_name("Whole", folder).X_train.shape == (2, 1, 2)
    assert discover_local_ucr_datasets(folder / "none") == []


@needs_ucr
def test_a4_real_archive() -> None:
    assert len(discover_local_ucr_datasets(UCR_ROOT)) == 128
    base = UCR_ROOT / "PLAID" / "PLAID"
    plaid = load_ucr_tsv_split(f"{base}_TRAIN.tsv", f"{base}_TEST.tsv")
    assert plaid.is_variable_length and len({x.shape[1] for x in plaid.X_train}) > 10
    assert load_ucr_dataset_by_name("ECG200", UCR_ROOT).X_train.shape == (100, 1, 96)
    with pytest.raises(DataCorruptionError):
        load_ucr_dataset_by_name("CricketX", UCR_ROOT)


# ---------------------------------------------------------------- B4
def test_b4_low_errors_beat_the_null_when_lower_is_better() -> None:
    null = np.array([0.50, 0.52, 0.48, 0.51, 0.49])
    good = one_sided_null_z_and_phipson_smyth(0.30, null, higher_is_better=False)
    assert good["z_score"] > 3 and good["p_z_one_sided"] < 0.01 and good["p_rank_one_sided"] == pytest.approx(1 / 6)
    bad = one_sided_null_z_and_phipson_smyth(0.70, null, higher_is_better=False)
    assert bad["z_score"] < -3 and bad["p_rank_one_sided"] == 1.0
    mirrored = one_sided_null_z_and_phipson_smyth(-0.30, -null)
    assert good["z_score"] == pytest.approx(mirrored["z_score"]) and good["p_z_one_sided"] == pytest.approx(mirrored["p_z_one_sided"])
    constant = one_sided_null_z_and_phipson_smyth(0.1, np.full(3, 0.2), higher_is_better=False)
    assert constant["z_score"] == np.inf and constant["p_z_one_sided"] == 0.0


def test_b4_pareto_rules() -> None:
    points = [0.6, 0.2], [0.9, 0.7]  # Order must not matter.
    assert compute_canonical_auc_pareto(*points, 0.4) == pytest.approx(0.2 * 0.55 + 0.4 * 0.8 + 0.4 * 0.9)
    assert compute_canonical_auc_pareto(*points, 0.4, rule="step") == pytest.approx(0.2 * 0.4 + 0.4 * 0.7 + 0.4 * 0.9)
    for rule in ("trapezoid", "step"):
        assert compute_canonical_auc_pareto([0.5], [0.1], 0.4, rule=rule) == pytest.approx(0.4)  # Never below the prior.
        assert compute_canonical_auc_pareto([], [], 0.4, rule=rule) == 0.4
    with pytest.raises(ValueError, match="rule"):
        compute_canonical_auc_pareto(*points, 0.4, rule="simpson")


# ---------------------------------------------------------------- B5
def _dense(circuit) -> np.ndarray:
    return circuit.w_init_csr_cpu.to_dense().numpy().astype(np.float64)


@pytest.mark.parametrize("kind", ["er", "ws", "ms"])
def test_b5_normalised_nulls_start_from_biological_weights(connectome, cache_dir, kind) -> None:  # noqa: F811
    """With one seed the null has the same edges and magnitudes either way, so normalising afterwards must agree."""
    import scipy.sparse as sp

    cache = ConnectomeCache(cache_dir=cache_dir)
    raw, normed = (
        _dense(cache.get_circuit(_config(connectome, 1, null_model=kind, weight_norm=norm), run_esp=False))
        for norm in ("none", "in_strength")
    )
    expected = apply_weight_normalisation(sp.csr_matrix(raw), "in_strength").toarray()
    assert np.array_equal(raw != 0, normed != 0)
    scale = np.abs(normed).sum() / np.abs(expected).sum()
    np.testing.assert_allclose(normed, expected * scale, atol=1e-5)


def test_b5_old_normalised_cache_entries_are_extracted_again(connectome, cache_dir) -> None:  # noqa: F811
    cfg = _config(connectome, 1, weight_norm="in_strength")
    first = ConnectomeCache(cache_dir=cache_dir).get_circuit(cfg, run_esp=False)
    path = cache_dir / f"{first.cache_key}.npz"
    with np.load(path) as data:
        old = {k: data[k] for k in data.files if k != "raw_edge_magnitudes"}
    np.savez(path, **old)
    again = ConnectomeCache(cache_dir=cache_dir).get_circuit(cfg, run_esp=False)
    np.testing.assert_array_equal(again.raw_edge_magnitudes, first.raw_edge_magnitudes)
    assert ConnectomeCache(cache_dir=cache_dir).get_circuit(_config(connectome, 1), run_esp=False).raw_edge_magnitudes is None


def test_b5_weak_distant_activity_counts_as_arrival() -> None:
    """A chain with weak links: the last region sits near 1e-5, below the old 1e-4 threshold, but it does respond."""
    from biocrrl.backends import BackendFactory
    from biocrrl.core.config import InputConfig, ReservoirConfig
    from biocrrl.core.seeds import SeedRegistry
    from biocrrl.reservoir import InputEncoder, ReservoirStepper
    from biocrrl.reservoir.diagnostics import compute_perturbation_and_snr_diagnostics
    from tests.test_ci_golden_e2e import _make_regional_circuit

    circuit, seeds = _make_regional_circuit(60), SeedRegistry(1)
    circuit.sensory_indices["olfactory"] = torch.arange(20)  # 20 is the smallest pool that is not widened to all neurons.
    encoder = InputEncoder.build(circuit, 1, InputConfig(), seeds)
    distant = int(np.setdiff1d(np.arange(60), encoder.spec.injected_indices)[0])
    circuit.primary_neuropils[:] = "NO"
    circuit.primary_neuropils[distant] = "MB_CA_L"
    w = circuit.w_init_csr_cpu
    row = np.repeat(np.arange(60), np.diff(w.crow_indices().numpy()))
    w.values()[np.flatnonzero(row == distant)] *= 2e-4  # One neuron without direct input and with very weak synapses.
    stepper = ReservoirStepper(circuit, encoder,
                               BackendFactory.create("pytorch", device="cpu"), ReservoirConfig(sigma_noise=1e-5), seeds)
    latency = compute_perturbation_and_snr_diagnostics(stepper, np.ones((1, 40)))["arrival_latency_by_neuropil"]
    assert latency["NO"] == 1 and latency["MB_CA_L"] is not None and latency["MB_CA_L"] > 1


# ---------------------------------------------------------------- B7
def test_b7_unquoted_no_in_yaml_means_the_neuropil(folder: Path) -> None:
    path = folder / "exp.yaml"
    path.write_text("selection:\n  query: NO\nseed: 3\n", encoding="utf-8")
    cfg = BioCRRLConfig.from_yaml(path)
    assert cfg.selection.query == "NO" and cfg.seed == 3
    path.write_text("selection:\n  query: CX+MB\n", encoding="utf-8")
    assert BioCRRLConfig.from_yaml(path).selection.query == "CX+MB"


@pytest.mark.parametrize("name", ["run_ui.bat", "run_tensorboard.bat", "run_mlflow.bat"])
def test_b7_launchers_hold_no_fixed_drive(name: str) -> None:
    text = (Path(__file__).resolve().parent.parent / name).read_text(encoding="utf-8")
    assert "%~dp0" in text and ":\\Time" not in text and ":/Time" not in text
