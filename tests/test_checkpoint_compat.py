"""Checkpoints that would predict silently wrong values must be refused."""

from __future__ import annotations

import json
import shutil
import uuid
import zipfile
from pathlib import Path

import numpy as np
import pytest

from biocrrl.app.contracts import TMP_DIR
from biocrrl.core.exceptions import ManifestMismatchError
from biocrrl.estimators import BioCRRLClassifier

_PARAMS = {"selection": "NO", "device": "cpu", "batch_size": 8, "max_steps": 64, "n_envs": 4, "rollout_steps": 8, "d_proj": 16}


@pytest.fixture
def folder() -> Path:
    path = TMP_DIR / f"test_compat_{uuid.uuid4().hex[:8]}"
    path.mkdir(parents=True)
    yield path
    shutil.rmtree(path, ignore_errors=True)


def _saved(folder: Path, **params: object) -> tuple[Path, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    X, y = rng.normal(size=(12, 1, 20)).astype(np.float32), np.arange(12) % 2
    clf = BioCRRLClassifier(**_PARAMS, **params).fit(X, y)
    return clf.save(folder / "m.biocrrl"), X, clf.predict_proba(X)


def _edit_metadata(path: Path, **changes: object) -> None:
    with zipfile.ZipFile(path) as zf:
        meta, weights = json.loads(zf.read("metadata.json")), zf.read("weights.safetensors")
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("metadata.json", json.dumps({**meta, **changes}))
        zf.writestr("weights.safetensors", weights)


def test_old_early_stopping_checkpoint_is_refused(folder: Path) -> None:
    path, X, proba = _saved(folder, strategy="s1_active_rl")
    np.testing.assert_allclose(BioCRRLClassifier.load(path).predict_proba(X), proba, atol=1e-6)
    _edit_metadata(path, format_version="14.4.0")
    with pytest.raises(ManifestMismatchError, match="Retrain"):
        BioCRRLClassifier.load(path)


def test_checkpoint_from_another_graph_is_refused_unless_circuit_is_given(folder: Path) -> None:
    path, X, proba = _saved(folder, strategy="static_ridge")
    _edit_metadata(path, format_version="14.4.0")  # Static checkpoints stay valid across the format change.
    clf = BioCRRLClassifier.load(path)
    np.testing.assert_allclose(clf.predict_proba(X), proba, atol=1e-6)
    _edit_metadata(path, selection_cache_key="0" * 64)
    with pytest.raises(ManifestMismatchError, match="trained on circuit"):
        BioCRRLClassifier.load(path)
    BioCRRLClassifier.load(path, circuit=clf.circuit_)
