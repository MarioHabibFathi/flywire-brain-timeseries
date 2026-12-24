"""Step 10 Final Verification Gate: sklearn>=1.4 clone, zero-pickle .biocrrl, & cross-backend parity."""

from __future__ import annotations

import ast
import shutil
import uuid
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import scipy.sparse as sp
import torch
from sklearn.base import clone

from biocrrl.core import (
    DataCorruptionError,
    ExtractedCircuit,
    PlasticEdgeIndexMap,
    ResourceEstimate,
)
from biocrrl.estimators import BioCRRLClassifier, BioCRRLForecaster, UIProgressObserver

REPO_ROOT = Path(__file__).resolve().parent.parent
ALL_STRATEGIES = (
    "static_ridge",
    "s1_active_rl",
    "s2_plasticity",
    "s3_hybrid",
    "s4_feedback",
    "s5_routing",
)


@pytest.fixture
def d_tmp_dir() -> Path:
    base = REPO_ROOT / ".tmp" / f"test_clone_export_{uuid.uuid4().hex[:10]}"
    base.mkdir(parents=True, exist_ok=True)
    try:
        yield base
    finally:
        shutil.rmtree(base, ignore_errors=True)


def _make_synthetic_circuit(n_neurons: int = 24, seed: int = 42) -> ExtractedCircuit:
    rng = np.random.default_rng(seed)
    dale = np.where(np.arange(n_neurons) % 3 == 2, -1.0, 1.0).astype(np.float32)
    rows, cols, vals = [], [], []
    for post in range(n_neurons):
        for pre in range(n_neurons):
            if post == pre:
                continue
            is_kc_mbon = (4 <= pre < 12) and (12 <= post < 18)
            is_dan_mbon = (20 <= pre < n_neurons) and (12 <= post < 18)
            if is_kc_mbon or is_dan_mbon or rng.random() < 0.25:
                rows.append(post)
                cols.append(pre)
                vals.append(dale[pre] * float(rng.uniform(0.05, 0.2)))

    w_csr = sp.csr_matrix(
        (np.asarray(vals, dtype=np.float32), (np.asarray(rows, dtype=np.int32), np.asarray(cols, dtype=np.int32))),
        shape=(n_neurons, n_neurons),
        dtype=np.float32,
    )
    w_csr.sort_indices()
    eigvals = np.linalg.eigvals(w_csr.toarray().astype(np.float64))
    rho_raw = max(float(np.max(np.abs(eigvals))), 1e-3)
    w_csr.data = (w_csr.data * np.float32(0.85 / rho_raw)).astype(np.float32)

    crow = np.ascontiguousarray(w_csr.indptr, dtype=np.int32)
    col = np.ascontiguousarray(w_csr.indices, dtype=np.int32)
    val = np.ascontiguousarray(w_csr.data, dtype=np.float32)
    row_of_edge = np.repeat(np.arange(n_neurons, dtype=np.int32), np.diff(crow))
    csr_val_idx = np.flatnonzero((col >= 4) & (col < 12) & (row_of_edge >= 12) & (row_of_edge < 18)).astype(np.int64)
    post_row_idx = row_of_edge[csr_val_idx].astype(np.int32)
    pre_col_idx = col[csr_val_idx].astype(np.int32)
    unique_post = np.unique(post_row_idx).astype(np.int32)
    w0_sq = np.bincount(row_of_edge, weights=val.astype(np.float64) ** 2, minlength=n_neurons)
    pl_sq = np.bincount(post_row_idx, weights=val[csr_val_idx].astype(np.float64) ** 2, minlength=n_neurons)
    w_static_sq = np.maximum(w0_sq - pl_sq, 0.0).astype(np.float32)
    w_0_norms = np.sqrt(np.maximum(w0_sq, 0.0)).astype(np.float32)

    primary_np = np.array(["NO" if i < n_neurons // 2 else "MB_CA_L" for i in range(n_neurons)])
    return ExtractedCircuit(
        cache_key=f"synth_all6_{n_neurons}_{seed}",
        selection_query="CX+MB",
        canonical_layer=1,
        member_of_layers=(1, 2),
        neuropils=("NO", "MB_CA_L"),
        n_neurons=n_neurons,
        n_edges=int(val.size),
        root_ids=np.arange(n_neurons, dtype=np.int64) + 1000,
        primary_neuropils=primary_np,
        dale_signs=torch.from_numpy(dale),
        sensory_indices={"olfactory": torch.arange(0, 4, dtype=torch.int64), "all": torch.arange(0, 4, dtype=torch.int64)},
        output_neuron_indices=torch.arange(12, 18, dtype=torch.int64),
        kc_mbon_map=PlasticEdgeIndexMap(
            csr_val_idx=torch.from_numpy(csr_val_idx),
            post_row_idx=torch.from_numpy(post_row_idx),
            pre_col_idx=torch.from_numpy(pre_col_idx),
            unique_post_neurons=torch.from_numpy(unique_post),
            w_static_row_norm_sq=torch.from_numpy(w_static_sq),
        ),
        w_init_csr_cpu=torch.sparse_csr_tensor(
            torch.from_numpy(crow.copy()), torch.from_numpy(col.copy()), torch.from_numpy(val.copy()),
            size=(n_neurons, n_neurons), dtype=torch.float32,
        ),
        w_0_row_norms=torch.from_numpy(w_0_norms),
        spectral_radius_raw=rho_raw,
        spectral_radius_scaled=0.85,
        esp_delta=0.1,
        esp_passed=True,
        associative_indices=torch.arange(4, 18, dtype=torch.int64),
        dan_indices={"PAM": torch.tensor([20, 21], dtype=torch.int64), "PPL1": torch.tensor([22, 23], dtype=torch.int64)},
        manifest_hash="synthetic_manifest_v14_4",
    )


def _make_cls_data(seed: int = 42, n_per_cls: int = 6, t_len: int = 20) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, 2.0 * np.pi, t_len, dtype=np.float32)
    xs, ys = [], []
    for cls, (dc0, dc1, freq) in enumerate(((1.3, 0.0, 1.0), (-1.3, 0.0, 2.5), (0.0, 1.4, 4.0))):
        for _ in range(n_per_cls):
            ph = float(rng.uniform(-0.1, 0.1))
            ch0 = dc0 + 0.35 * np.sin(freq * t + ph) + 0.04 * rng.standard_normal(t_len)
            ch1 = dc1 + 0.35 * np.cos(freq * t + ph) + 0.04 * rng.standard_normal(t_len)
            xs.append(np.stack([ch0, ch1], axis=0).astype(np.float32))
            ys.append(cls)
    return np.stack(xs, axis=0), np.asarray(ys, dtype=np.int64)


def _make_fc_data(seed: int = 42, t_len: int = 72) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, 6.0 * np.pi, t_len, dtype=np.float32)
    return (np.sin(t) + 0.25 * np.cos(2.1 * t) + 0.01 * rng.standard_normal(t_len)).astype(np.float32)


def test_sklearn_clone_params_capabilities_and_observer() -> None:
    """Verify sklearn.base.clone(), get_params/set_params, capabilities, search space, and UIProgressObserver."""
    circuit = _make_synthetic_circuit()
    X_cls, y_cls = _make_cls_data(n_per_cls=4, t_len=18)
    y_fc = _make_fc_data(t_len=60)

    clf = BioCRRLClassifier(
        selection="CX+MB",
        strategy="s2_plasticity",
        backend="tensorflow",
        tracking=("tensorboard", "mlflow"),
        seed=17,
        alpha=0.33,
        d_proj=32,
        enable_fallbacks=False,
    )
    cloned_clf = clone(clf)
    assert cloned_clf is not clf
    assert cloned_clf.tracking == ("tensorboard", "mlflow")
    assert isinstance(cloned_clf.tracking, tuple)
    assert cloned_clf.strategy == "s2_plasticity"
    assert cloned_clf.backend == "tensorflow"
    assert cloned_clf.selection == "CX+MB"
    assert cloned_clf.alpha == 0.33
    assert cloned_clf.enable_fallbacks is False

    clf.set_params(seed=99, backend="pytorch", strategy="static_ridge", tracking=["tensorboard"])
    assert clf.get_params(deep=False)["seed"] == 99
    assert clf.get_params(deep=False)["tracking"] == ["tensorboard"]
    recloned = clone(clf)
    assert recloned.get_params(deep=False)["seed"] == 99
    assert recloned.tracking == ["tensorboard"]

    fc = BioCRRLForecaster(
        selection="NO",
        strategy="s2_plasticity",
        backend="tensorflow",
        tracking=["tensorboard", "mlflow"],
        smdp_horizons=(1, 2, 4),
        horizon=6,
        seed=23,
    )
    cloned_fc = clone(fc)
    assert cloned_fc is not fc
    assert cloned_fc.tracking == ["tensorboard", "mlflow"]
    assert isinstance(cloned_fc.tracking, list)
    assert cloned_fc.smdp_horizons == (1, 2, 4)
    assert cloned_fc.horizon == 6

    assert BioCRRLClassifier.capabilities["task_type"] == "classification"
    assert BioCRRLForecaster.capabilities["task_type"] == "forecasting"
    assert set(ALL_STRATEGIES).issubset(BioCRRLClassifier.get_search_space()["strategy"])
    assert set(ALL_STRATEGIES).issubset(BioCRRLForecaster.get_search_space()["strategy"])

    est_cls = clf.estimate_resources(X_cls, circuit=circuit)
    est_fc = fc.estimate_resources(y_fc, circuit=circuit)
    assert isinstance(est_cls, ResourceEstimate) and est_cls.ram_mb > 0.0 and est_cls.vram_mb >= 0.0
    assert isinstance(est_fc, ResourceEstimate) and est_fc.ram_mb > 0.0 and est_fc.vram_mb >= 0.0

    events: list[tuple[str, dict[str, Any]]] = []
    obs = UIProgressObserver(on_event=lambda name, payload: events.append((name, payload)))
    BioCRRLClassifier(
        selection="CX+MB", strategy="static_ridge", backend="pytorch", device="cpu", d_proj=16, seed=42
    ).fit(X_cls, y_cls, circuit=circuit, observers=[obs])
    event_names = [e[0] for e in events]
    assert "fit_start" in event_names and "fit_end" in event_names


def test_classifier_input_format_versatility() -> None:
    """Verify 3D (M,D,T), 2D (M,T), jagged list of (D,T_i), and string vs int labels."""
    circuit = _make_synthetic_circuit()
    X_3d, y_int = _make_cls_data(seed=42, n_per_cls=5, t_len=20)
    lbl_map = np.array(["alpha", "beta", "gamma"])
    y_str = lbl_map[y_int]

    clf_3d = BioCRRLClassifier(strategy="static_ridge", backend="pytorch", device="cpu", d_proj=16, seed=42)
    clf_3d.fit(X_3d, y_int, circuit=circuit)
    p_3d = clf_3d.predict(X_3d)
    assert p_3d.shape == (len(y_int),)
    assert np.issubdtype(p_3d.dtype, np.integer)

    X_2d = X_3d[:, 0, :]
    clf_2d = BioCRRLClassifier(strategy="static_ridge", backend="pytorch", device="cpu", d_proj=16, seed=42)
    clf_2d.fit(X_2d, y_str, circuit=circuit)
    p_2d = clf_2d.predict(X_2d)
    proba_2d = clf_2d.predict_proba(X_2d)
    assert set(p_2d.tolist()).issubset({"alpha", "beta", "gamma"})
    assert proba_2d.shape == (len(y_str), 3)
    assert np.allclose(proba_2d.sum(axis=-1), 1.0, atol=1e-5)

    X_jagged = [X_3d[i, :, : 14 + (i % 7)] for i in range(X_3d.shape[0])]
    clf_jag = BioCRRLClassifier(strategy="static_ridge", backend="pytorch", device="cpu", d_proj=16, seed=42)
    clf_jag.fit(X_jagged, y_str, circuit=circuit)
    p_jag, tau_jag = clf_jag.predict_early(X_jagged)
    assert p_jag.shape == (len(y_str),)
    assert set(p_jag.tolist()).issubset({"alpha", "beta", "gamma"})
    assert np.all((tau_jag > 0.0) & (tau_jag <= 1.0))


def test_estimators_ast_no_forbidden_imports_and_zero_pickle_archive(d_tmp_dir: Path) -> None:
    """Enforce zero pickle/joblib/aeon/streamlit/higher-tier imports in estimators and reject .pkl archives."""
    forbidden_roots = {"pickle", "joblib", "data", "eval", "experiments", "app", "streamlit", "aeon"}
    for py_file in sorted((REPO_ROOT / "biocrrl" / "estimators").glob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                roots = [alias.name.split(".", 1)[0] for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                parts = node.module.split(".")
                roots = [parts[1]] if (parts[0] == "biocrrl" and len(parts) >= 2) else [parts[0]]
            else:
                roots = []
            hits = [r for r in roots if r in forbidden_roots]
            assert not hits, f"{py_file.name}:{node.lineno} has forbidden imports {hits}"

    circuit = _make_synthetic_circuit()
    X_cls, y_cls = _make_cls_data(n_per_cls=4, t_len=18)
    clf = BioCRRLClassifier(strategy="static_ridge", backend="pytorch", device="cpu", d_proj=16, seed=42)
    clf.fit(X_cls, y_cls, circuit=circuit)

    ckpt_path = d_tmp_dir / "clean.biocrrl"
    clf.save(ckpt_path)
    with zipfile.ZipFile(ckpt_path, "r") as zf:
        assert set(zf.namelist()) == {"metadata.json", "weights.safetensors"}
        meta_bytes = zf.read("metadata.json")
        weights_bytes = zf.read("weights.safetensors")

    tampered = d_tmp_dir / "tampered.biocrrl"
    with zipfile.ZipFile(tampered, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("metadata.json", meta_bytes)
        zf.writestr("weights.safetensors", weights_bytes)
        zf.writestr("evil.pkl", b"not-allowed")

    with pytest.raises(DataCorruptionError):
        BioCRRLClassifier.load(tampered, circuit=circuit)


@pytest.mark.parametrize("strategy", ALL_STRATEGIES)
def test_cross_backend_biocrrl_roundtrip_all_strategies(d_tmp_dir: Path, strategy: str) -> None:
    """Save pytorch estimator as .biocrrl, load onto tensorflow, and verify < 1e-4 (< 1e-5 static) parity."""
    circuit = _make_synthetic_circuit()
    X_cls, y_cls = _make_cls_data(seed=42, n_per_cls=6, t_len=20)
    y_fc = _make_fc_data(seed=42, t_len=72)
    tol = 1e-5 if strategy == "static_ridge" else 1e-4

    common_kwargs: dict[str, Any] = {
        "strategy": strategy,
        "backend": "pytorch",
        "device": "cpu",
        "d_proj": 16,
        "k_proj": 2,
        "batch_size": 8,
        "max_epochs": 2,
        "k_refine": 1,
        "n_envs": 4,
        "rollout_steps": 16,
        "max_steps": 48,
        "hidden_dim": 16,
        "seed": 42,
    }
    if strategy == "s5_routing":
        common_kwargs["route_every"] = "sequence"

    clf_pt = BioCRRLClassifier(**common_kwargs).fit(X_cls, y_cls, circuit=circuit)
    ckpt_cls = d_tmp_dir / f"cls_{strategy}.biocrrl"
    clf_pt.save(ckpt_cls)
    clf_tf = BioCRRLClassifier.load(ckpt_cls, backend="tensorflow", circuit=circuit)

    proba_pt = clf_pt.predict_proba(X_cls)
    proba_tf = clf_tf.predict_proba(X_cls)
    assert float(np.max(np.abs(proba_pt - proba_tf))) < tol
    assert np.array_equal(clf_pt.predict(X_cls), clf_tf.predict(X_cls))
    early_pt, tau_pt = clf_pt.predict_early(X_cls)
    early_tf, tau_tf = clf_tf.predict_early(X_cls)
    assert np.array_equal(early_pt, early_tf)
    assert np.allclose(tau_pt, tau_tf, atol=1e-5)

    fc_kwargs = {k: v for k, v in common_kwargs.items() if k != "route_every"}
    fc_kwargs.update({"horizon": 3, "smdp_horizons": (1, 2, 3)})
    fc_pt = BioCRRLForecaster(**fc_kwargs).fit(y_fc, circuit=circuit)
    ckpt_fc = d_tmp_dir / f"fc_{strategy}.biocrrl"
    fc_pt.save(ckpt_fc)
    fc_tf = BioCRRLForecaster.load(ckpt_fc, backend="tensorflow", circuit=circuit)

    pred_pt = fc_pt.predict(fh=[1, 2, 3])
    pred_tf = fc_tf.predict(fh=[1, 2, 3])
    assert pred_pt.shape == pred_tf.shape == (1, 3)
    assert float(np.max(np.abs(pred_pt - pred_tf))) < tol
