"""Step 10 Final CI Golden E2E Verification Gate (S5, Dual-Backend, Shards, FlyWire NO/ALL)."""

from __future__ import annotations

import json
import os
import shutil
import uuid
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp
import torch

from biocrrl.app import get_tracking_launch_commands
from biocrrl.core import (
    BioCRRLConfig,
    ExtractedCircuit,
    ManifestMismatchError,
    PlasticEdgeIndexMap,
)
from biocrrl.estimators import BioCRRLClassifier
from biocrrl.experiments import (
    AtomicShardRunner,
    ProvenanceMerger,
    ShardSpec,
    load_ucr_datasummary_baselines,
    run_dual_backend_comparison,
)
from biocrrl.rl.routing_experts import _load_super_regions, resolve_region_partition

REPO_ROOT = Path(__file__).resolve().parent.parent
EXPECTED_CONTROLS = frozenset({
    "best_full_brain_expert_acc",
    "best_isolated_region_acc",
    "uniform_logp_average_acc",
    "calibrated_confidence_routing_acc",
    "switching_matched_random_acc",
    "oracle_ceiling_acc",
})


@pytest.fixture
def d_tmp_dir() -> Path:
    base = REPO_ROOT / ".tmp" / f"test_e2e_{uuid.uuid4().hex[:10]}"
    base.mkdir(parents=True, exist_ok=True)
    try:
        yield base
    finally:
        shutil.rmtree(base, ignore_errors=True)


def _make_regional_circuit(n_neurons: int = 24, seed: int = 42) -> ExtractedCircuit:
    rng = np.random.default_rng(seed)
    dale = np.where(np.arange(n_neurons) % 3 == 2, -1.0, 1.0).astype(np.float32)
    rows, cols, vals = [], [], []
    for post in range(n_neurons):
        for pre in range(n_neurons):
            if post != pre and rng.random() < 0.25:
                rows.append(post)
                cols.append(pre)
                vals.append(dale[pre] * float(rng.uniform(0.05, 0.2)))

    w_csr = sp.csr_matrix(
        (np.asarray(vals, dtype=np.float32), (np.asarray(rows, dtype=np.int32), np.asarray(cols, dtype=np.int32))),
        shape=(n_neurons, n_neurons),
        dtype=np.float32,
    )
    w_csr.sort_indices()
    rho_raw = max(float(np.max(np.abs(np.linalg.eigvals(w_csr.toarray().astype(np.float64))))), 1e-3)
    w_csr.data = (w_csr.data * np.float32(0.85 / rho_raw)).astype(np.float32)
    crow = np.ascontiguousarray(w_csr.indptr, dtype=np.int32)
    col = np.ascontiguousarray(w_csr.indices, dtype=np.int32)
    val = np.ascontiguousarray(w_csr.data, dtype=np.float32)
    row_of_edge = np.repeat(np.arange(n_neurons, dtype=np.int32), np.diff(crow))
    w0_sq = np.bincount(row_of_edge, weights=val.astype(np.float64) ** 2, minlength=n_neurons).astype(np.float32)
    primary_np = np.array(["NO" if i < n_neurons // 2 else "MB_CA_L" for i in range(n_neurons)])
    empty_i64, empty_i32 = torch.empty(0, dtype=torch.int64), torch.empty(0, dtype=torch.int32)
    return ExtractedCircuit(
        cache_key=f"synth_s5_{n_neurons}_{seed}",
        selection_query="CX+MB",
        canonical_layer=1,
        member_of_layers=(1, 2),
        neuropils=("NO", "MB_CA_L"),
        n_neurons=n_neurons,
        n_edges=int(val.size),
        root_ids=np.arange(n_neurons, dtype=np.int64) + 100,
        primary_neuropils=primary_np,
        dale_signs=torch.from_numpy(dale),
        sensory_indices={"olfactory": torch.arange(0, 4, dtype=torch.int64), "all": torch.arange(0, 4, dtype=torch.int64)},
        output_neuron_indices=torch.arange(n_neurons - 6, n_neurons, dtype=torch.int64),
        kc_mbon_map=PlasticEdgeIndexMap(empty_i64, empty_i32, empty_i32, empty_i32, w0_sq.copy()),
        w_init_csr_cpu=torch.sparse_csr_tensor(
            torch.from_numpy(crow.copy()), torch.from_numpy(col.copy()), torch.from_numpy(val.copy()),
            size=(n_neurons, n_neurons), dtype=torch.float32,
        ),
        w_0_row_norms=torch.from_numpy(np.sqrt(np.maximum(w0_sq, 0.0)).astype(np.float32)),
        spectral_radius_raw=rho_raw,
        spectral_radius_scaled=0.85,
        esp_delta=0.1,
        esp_passed=True,
        associative_indices=torch.arange(4, n_neurons - 4, dtype=torch.int64),
        dan_indices={"PAM": empty_i64, "PPL1": empty_i64},
        manifest_hash="synthetic_s5_manifest",
    )


def _make_separable_3class(
    seed: int = 42, n_per_cls: int = 10, t_len: int = 24
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, 2.0 * np.pi, t_len, dtype=np.float32)
    patterns = ((1.4, 0.0, 1.0), (-1.4, 0.0, 2.6), (0.0, 1.6, 4.2))

    def _split(n_pc: int) -> tuple[np.ndarray, np.ndarray]:
        xs, ys = [], []
        for cls, (dc0, dc1, freq) in enumerate(patterns):
            for _ in range(n_pc):
                ph = float(rng.uniform(-0.1, 0.1))
                ch0 = dc0 + 0.4 * np.sin(freq * t + ph) + 0.05 * rng.standard_normal(t_len)
                ch1 = dc1 + 0.4 * np.cos(freq * t + ph) + 0.05 * rng.standard_normal(t_len)
                xs.append(np.stack([ch0, ch1], axis=0).astype(np.float32))
                ys.append(cls)
        return np.stack(xs, axis=0), np.asarray(ys, dtype=np.int64)

    return (*_split(n_per_cls), *_split(max(4, n_per_cls // 2)))


def test_s5_routing_no_preservation_controls_and_permutation_gate() -> None:
    """Verify NO string preservation, S5 step/sequence modes, 6 controls, ARNF/TRCF, & label_permute."""
    super_regions = _load_super_regions("configs/taxonomy/default.yaml")
    assert "CX" in super_regions
    assert "NO" in super_regions["CX"]
    assert all(isinstance(item, str) for item in super_regions["CX"])
    assert False not in super_regions["CX"]

    circuit = _make_regional_circuit(n_neurons=24, seed=42)
    part = resolve_region_partition(circuit, ("CX", "MB"), taxonomy_path="configs/taxonomy/default.yaml")
    assert [name for name, _ in part] == ["CX", "MB"]
    assert np.array_equal(part[0][1], np.arange(0, 12, dtype=np.int32))

    X_tr, y_tr, X_te, y_te = _make_separable_3class(seed=42, n_per_cls=10, t_len=24)

    for backend in ("pytorch", "tensorflow"):
        for route_every in ("step", "sequence"):
            clf = BioCRRLClassifier(
                selection="CX+MB",
                strategy="s5_routing",
                backend=backend,
                device="cpu",
                route_every=route_every,
                d_proj=32,
                k_proj=2,
                batch_size=8,
                n_envs=4,
                rollout_steps=16,
                max_steps=64,
                hidden_dim=16,
                seed=42,
            ).fit(X_tr, y_tr, circuit=circuit)
            diag = clf.diagnostics_
            assert set(diag["controls"].keys()) == EXPECTED_CONTROLS
            # The circuit is passed explicitly, so no isolated region can be extracted: the control must say so.
            assert diag["isolated_region_evaluated"] is False and np.isnan(diag["controls"]["best_isolated_region_acc"])
            measured = {k: v for k, v in diag["controls"].items() if k != "best_isolated_region_acc"}
            assert all(0.0 <= float(v) <= 1.0 for v in measured.values())
            assert 0.0 < float(diag["arnf"]) <= 1.0
            assert float(diag["trcf"]) == 1.0
            if route_every == "sequence":
                assert float(diag["mean_switch_rate"]) == 0.0
            proba = clf.predict_proba(X_te)
            assert proba.shape == (len(y_te), 3) and np.allclose(proba.sum(axis=-1), 1.0, atol=1e-5)

    # Label permutation negative control: S5 oracle audit + S1 end-to-end chance collapse
    clf_s5_perm = BioCRRLClassifier(
        selection="CX+MB", strategy="s5_routing", backend="pytorch", device="cpu",
        permutation_control="label_permute", d_proj=32, k_proj=2, batch_size=8,
        n_envs=4, rollout_steps=16, max_steps=64, hidden_dim=16, seed=42,
    ).fit(X_tr, y_tr, circuit=circuit)
    assert clf_s5_perm.diagnostics_["oracle_audit"]["permutation_mode"] == "label_permute"
    assert clf_s5_perm.diagnostics_["oracle_audit"]["labels_exposed"] is False
    assert clf_s5_perm.diagnostics_["oracle_audit"]["routing_queries"] > 0

    clf_s1_clean = BioCRRLClassifier(
        selection="CX+MB", strategy="s1_active_rl", backend="pytorch", device="cpu",
        d_proj=32, k_proj=2, batch_size=10, n_envs=8, rollout_steps=32, max_steps=1024, seed=42,
    ).fit(X_tr, y_tr, circuit=circuit)
    assert float(np.mean(clf_s1_clean.predict(X_te) == y_te)) >= 0.80

    perm_accs = []
    for s in (101, 102, 103):
        clf_p = BioCRRLClassifier(
            selection="CX+MB", strategy="s1_active_rl", backend="pytorch", device="cpu",
            permutation_control="label_permute", d_proj=32, k_proj=2, batch_size=10,
            n_envs=8, rollout_steps=32, max_steps=1024, seed=s,
        ).fit(X_tr, y_tr, circuit=circuit)
        assert clf_p.diagnostics_["oracle_audit"]["permutation_mode"] == "label_permute"
        perm_accs.append(float(np.mean(clf_p.predict(X_te) == y_te)))
    assert float(np.mean(perm_accs)) <= 0.55


def test_dual_backend_comparison_and_d_drive_tracking(d_tmp_dir: Path) -> None:
    """Verify run_dual_backend_comparison parity (<1e-5, agree=1.0) & D: TB/MLflow runs."""
    os.environ["MLFLOW_DISABLE_AGENT_HINT"] = "1"
    from mlflow.tracking import MlflowClient

    circuit = _make_regional_circuit(n_neurons=24, seed=42)
    X_tr, y_tr, X_te, y_te = _make_separable_3class(seed=42, n_per_cls=6, t_len=24)

    tb_cls = d_tmp_dir / "tb_cls"
    tb_fc = d_tmp_dir / "tb_fc"
    ml_uri = f"sqlite:///{(d_tmp_dir / 'mlflow.db').as_posix()}"
    ml_art = f"file:///{(d_tmp_dir / 'mlruns').as_posix()}"

    res_cls = run_dual_backend_comparison(
        task_type="classification",
        X_train=X_tr,
        y_train=y_tr,
        X_test=X_te,
        y_test=y_te,
        circuit=circuit,
        tracking=("tensorboard", "mlflow"),
        selection="CX+MB",
        strategy="static_ridge",
        device="cpu",
        batch_size=8,
        d_proj=32,
        seed=42,
        tensorboard_dir=str(tb_cls),
        mlflow_tracking_uri=ml_uri,
        mlflow_artifact_location=ml_art,
        experiment_name="e2e_dual_cls",
        run_name="dual_cls",
    )
    assert res_cls.prediction_max_abs_diff < 1e-5
    assert res_cls.agreement_rate == 1.0
    assert len(list(tb_cls.rglob("*tfevents*"))) >= 2

    t = np.linspace(0.0, 6.0 * np.pi, 96, dtype=np.float32)
    y_series = (np.sin(t) + 0.25 * np.cos(2.0 * t)).astype(np.float32)
    res_fc = run_dual_backend_comparison(
        task_type="forecasting",
        y_train=y_series[:84],
        y_test=y_series[84:87],
        fh=[1, 2, 3],
        circuit=circuit,
        tracking=("tensorboard", "mlflow"),
        selection="CX+MB",
        strategy="static_ridge",
        device="cpu",
        horizon=3,
        d_proj=32,
        seed=42,
        tensorboard_dir=str(tb_fc),
        mlflow_tracking_uri=ml_uri,
        mlflow_artifact_location=ml_art,
        experiment_name="e2e_dual_fc",
        run_name="dual_fc",
    )
    assert res_fc.prediction_max_abs_diff < 1e-5
    assert res_fc.agreement_rate == 1.0
    assert len(list(tb_fc.rglob("*tfevents*"))) >= 2

    client = MlflowClient(tracking_uri=ml_uri)
    for exp_name in ("e2e_dual_cls", "e2e_dual_fc"):
        exp = client.get_experiment_by_name(exp_name)
        assert exp is not None
        runs = client.search_runs([exp.experiment_id])
        assert len(runs) == 2
        assert all(r.info.status == "FINISHED" for r in runs)
        assert {r.data.tags["backend"] for r in runs} == {"pytorch", "tensorflow"}


def test_shards_merger_baselines_dashboard_and_launchers(d_tmp_dir: Path) -> None:
    """Verify AtomicShardRunner, ProvenanceMerger, UCR baselines, dashboard cmds, & root launchers."""
    circuit = _make_regional_circuit(n_neurons=24, seed=42)
    shard_dir = d_tmp_dir / "shards"
    runner = AtomicShardRunner(shard_dir)
    specs = [
        ShardSpec("CX+MB", "synth_cls", "static_ridge", "pytorch", 42, {"device": "cpu", "d_proj": 16}),
        ShardSpec("CX+MB", "synth_cls", "static_ridge", "tensorflow", 42, {"device": "cpu", "d_proj": 16}),
    ]
    first = runner.run_shards(specs, circuit=circuit)
    second = runner.run_shards(specs, circuit=circuit)
    assert len(first) == 2
    assert second == []

    merged_path = d_tmp_dir / "merged" / "all_results.json"
    merged = ProvenanceMerger.merge_results(
        [shard_dir],
        expected_connectome_manifest=circuit.manifest_hash,
        output_path=merged_path,
    )
    assert len(merged) == 2 and merged_path.is_file()

    # Tamper manifest hash in one shard and verify ManifestMismatchError
    tampered_data = json.loads(first[0].read_text(encoding="utf-8"))
    tampered_data["connectome_manifest_hash"] = "tampered_hash_xyz"
    first[0].write_text(json.dumps(tampered_data), encoding="utf-8")
    with pytest.raises(ManifestMismatchError):
        ProvenanceMerger.merge_results([shard_dir])

    ucr = load_ucr_datasummary_baselines()
    assert len(ucr) >= 128
    assert "ECG200" in ucr

    cmds = get_tracking_launch_commands(BioCRRLConfig())
    assert "d:/Time sereis RL/artifacts/tensorboard" in cmds["tensorboard_cli"]
    assert "d:/Time sereis RL/artifacts/mlflow/mlflow.db" in cmds["mlflow_cli"]

    for fname in ("run_ui.bat", "run_tensorboard.bat", "run_mlflow.bat", "README.md"):
        fpath = REPO_ROOT / fname
        assert fpath.is_file(), f"Missing root file: {fname}"
        txt = fpath.read_text(encoding="utf-8")
        assert ".venv" in txt
        if fname.endswith(".bat"):
            assert "%~dp0" in txt and "time sereis rl" not in txt.lower()


def test_real_flywire_no_golden_and_all_cuda_vram_gate(d_tmp_dir: Path) -> None:
    """Verify deterministic FlyWire NO golden parity and < 1.5 GB CUDA VRAM on FlyWire ALL."""
    cache_dir = str(d_tmp_dir / "flywire_cache")
    X_tr, y_tr, X_te, _ = _make_separable_3class(seed=42, n_per_cls=6, t_len=24)

    clf_pt_1 = BioCRRLClassifier(
        selection="NO", strategy="static_ridge", backend="pytorch", device="cpu",
        batch_size=8, d_proj=64, seed=42, cache_dir=cache_dir,
    ).fit(X_tr, y_tr)
    clf_pt_2 = BioCRRLClassifier(
        selection="NO", strategy="static_ridge", backend="pytorch", device="cpu",
        batch_size=8, d_proj=64, seed=42, cache_dir=cache_dir,
    ).fit(X_tr, y_tr)
    clf_tf = BioCRRLClassifier(
        selection="NO", strategy="static_ridge", backend="tensorflow", device="cpu",
        batch_size=8, d_proj=64, seed=42, cache_dir=cache_dir,
    ).fit(X_tr, y_tr)

    p_pt_1 = clf_pt_1.predict_proba(X_te)
    p_pt_2 = clf_pt_2.predict_proba(X_te)
    p_tf = clf_tf.predict_proba(X_te)
    assert np.allclose(p_pt_1, p_pt_2, atol=0.0, rtol=0.0)
    assert float(np.max(np.abs(p_pt_1 - p_tf))) < 1e-5

    if torch.cuda.is_available():
        rng = np.random.default_rng(7)
        X_all = rng.standard_normal((12, 1, 24)).astype(np.float32)
        y_all = np.arange(12, dtype=np.int64) % 2
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        clf_all = BioCRRLClassifier(
            selection="ALL",
            strategy="static_ridge",
            pooling="projected_multiscale",
            d_proj=256,
            batch_size=8,
            backend="pytorch",
            device="cuda",
            seed=42,
            cache_dir=cache_dir,
        ).fit(X_all, y_all)
        proba_all = clf_all.predict_proba(X_all)
        torch.cuda.synchronize()
        peak_mb = float(torch.cuda.max_memory_allocated()) / float(1024**2)
        assert clf_all.circuit_.n_neurons == 136482
        assert clf_all.circuit_.n_edges == 4916231
        assert proba_all.shape == (12, 2)
        assert peak_mb < 1536.0, f"Peak CUDA VRAM {peak_mb:.1f} MB exceeded 1536 MB gate."
