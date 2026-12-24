"""Circuit cache keys: the seed identifies random circuits and is ignored for deterministic ones."""

from __future__ import annotations

import shutil
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from pyarrow import feather

from biocrrl.backends import BackendFactory
from biocrrl.connectome import ConnectomeCache, TaxonomyRegistry, compute_selection_cache_key
from biocrrl.connectome.ingest import FlyWireIngestor
from biocrrl.core import BioCRRLConfig, ExtractedCircuit

REPO_ROOT = Path(__file__).resolve().parent.parent
N_NEURONS, N_NO_NEURONS = 240, 60
RANDOM_CIRCUITS: tuple[dict[str, Any], ...] = (
    *({"null_model": kind} for kind in ("er", "ws", "ms", "snowball")),
    {"synaptic_dropout": 0.3},
    {"null_model": "er", "synaptic_dropout": 0.3},
)
random_circuits = pytest.mark.parametrize("circuit", RANDOM_CIRCUITS, ids=str)


def _write_connectome(folder: Path) -> dict[str, str]:
    """A 240-neuron connectome in the real file format, so the real ingest/extract/cache path runs in milliseconds."""
    neuropils = TaxonomyRegistry(REPO_ROOT / "configs/taxonomy/default.yaml").neuropils
    rng = np.random.default_rng(0)
    pre, post = rng.integers(0, N_NEURONS, (2, 4000))
    region = np.array(neuropils)[np.arange(4000) % len(neuropils)]
    local = rng.integers(0, N_NO_NEURONS, (2, 500))  # A dense "NO" circuit inside the first 60 neurons.
    pre, post = np.concatenate([pre, local[0]]), np.concatenate([post, local[1]])
    region = np.concatenate([region, np.full(500, "NO")])
    roots = 720575940600000000 + np.arange(N_NEURONS)
    transmitters = rng.dirichlet(np.ones(6), N_NEURONS)[pre]
    names = ("ach_avg", "gaba_avg", "glut_avg", "oct_avg", "ser_avg", "da_avg")
    edges = pd.DataFrame({
        "pre_pt_root_id": roots[pre], "post_pt_root_id": roots[post], "neuropil": region,
        "syn_count": rng.integers(3, 30, pre.size), **{n: transmitters[:, i] for i, n in enumerate(names)}})
    feather.write_feather(edges, str(folder / "edges.feather"))
    annotations = pd.DataFrame({"root_id": roots, "super_class": "central", "cell_class": "", "cell_type": "",
                                "top_nt": "acetylcholine"})
    annotations.to_csv(folder / "annotations.tsv", sep="\t", index=False)
    return {"connections_path": str(folder / "edges.feather"), "annotations_path": str(folder / "annotations.tsv")}


@pytest.fixture(scope="module")
def connectome() -> Iterator[dict[str, str]]:
    folder = REPO_ROOT / ".tmp" / f"test_cache_key_{uuid.uuid4().hex[:10]}"
    folder.mkdir(parents=True)
    try:
        yield _write_connectome(folder)
    finally:
        for key in [k for k in FlyWireIngestor._STORE_CACHE if folder.name in k[0]]:
            del FlyWireIngestor._STORE_CACHE[key]
        shutil.rmtree(folder, ignore_errors=True)


@pytest.fixture
def cache_dir(connectome: dict[str, str]) -> Path:
    return Path(connectome["connections_path"]).parent / uuid.uuid4().hex[:8]


def _config(connectome: dict[str, str], seed: int, **params: Any) -> BioCRRLConfig:
    return BioCRRLConfig.from_flat_params(selection="NO", seed=seed, **connectome, **params)


def _edges(circuit: ExtractedCircuit) -> tuple[np.ndarray, ...]:
    w = circuit.w_init_csr_cpu
    return circuit.root_ids, w.crow_indices().numpy(), w.col_indices().numpy(), w.values().numpy()


def _same(a: ExtractedCircuit, b: ExtractedCircuit) -> bool:
    return all(np.array_equal(x, y) for x, y in zip(_edges(a), _edges(b), strict=True))


@random_circuits
def test_random_circuits_differ_by_seed_and_are_reproducible(connectome, cache_dir, circuit) -> None:
    cache = ConnectomeCache(cache_dir=cache_dir)
    first, second = (cache.get_circuit(_config(connectome, seed, **circuit), run_esp=False) for seed in (1, 2))
    assert not _same(first, second) and first.cache_key != second.cache_key
    # Memory, then disk, then a rebuild after another seed: the order of runs must not matter.
    assert cache.get_circuit(_config(connectome, 1, **circuit), run_esp=False) is first
    from_disk = ConnectomeCache(cache_dir=cache_dir).get_circuit(_config(connectome, 1, **circuit), run_esp=False)
    rebuilt = ConnectomeCache(cache_dir=cache_dir / "new").get_circuit(_config(connectome, 1, **circuit), run_esp=False)
    assert _same(from_disk, first) and _same(rebuilt, first)


@pytest.mark.parametrize("kind", ["er", "ws", "ms", "snowball"])
def test_null_index_still_varies_the_graph(connectome, cache_dir, kind) -> None:
    cache = ConnectomeCache(cache_dir=cache_dir)
    draws = [cache.get_circuit(_config(connectome, 1, null_model=kind, null_index=i), run_esp=False) for i in (0, 1)]
    assert not _same(*draws)


def test_deterministic_circuit_has_one_entry_for_all_seeds(connectome, cache_dir) -> None:
    cache = ConnectomeCache(cache_dir=cache_dir)
    first, second = (cache.get_circuit(_config(connectome, seed), run_esp=False) for seed in (1, 2))
    assert first is second and len(list(cache_dir.glob("*.npz"))) == 1


def test_null_of_a_thinned_circuit_starts_from_the_same_seeds_dropout_mask(connectome, cache_dir) -> None:
    """The base circuit drawn on the way to a null graph is the one a direct request for that seed returns."""
    cache = ConnectomeCache(cache_dir=cache_dir)
    for seed in (1, 2):
        null = cache.get_circuit(_config(connectome, seed, null_model="er", synaptic_dropout=0.3), run_esp=False)
        files = set(cache_dir.glob("*.npz"))
        base = cache.get_circuit(_config(connectome, seed, synaptic_dropout=0.3), run_esp=False)
        assert set(cache_dir.glob("*.npz")) == files  # Already cached under the seed's own key.
        assert (null.n_neurons, null.n_edges) == (base.n_neurons, base.n_edges)
    assert len(files) == 4


def test_device_views_follow_the_seed(connectome, cache_dir) -> None:
    cache, backend = ConnectomeCache(cache_dir=cache_dir), BackendFactory.create("pytorch", device="cpu")
    views = [cache.get_backend_sparse_view(
        cache.get_circuit(_config(connectome, seed, null_model="er"), run_esp=False), backend) for seed in (1, 2)]
    assert views[0] is not views[1] and len(cache._device_views) == 2


def _key(seed: int, **params: Any) -> str:
    cfg = BioCRRLConfig.from_flat_params(seed=seed, **params)
    return compute_selection_cache_key("m", "t", ("NO", "EB"), cfg.connectome, cfg.selection,
                                       cfg.reservoir.rho_target, cfg.seed)


@pytest.mark.parametrize(("params", "expected"), [
    ({}, "e695fe9f19a5293e538bcd5ddb7d6b45c20abe266aca07761a9fea8e603bc1c1"),
    ({"null_index": 3}, "8f24b44696e6fb314865ff01a7de08e4f2b1771e0c4524adcfac65dc81adbc6c"),
    ({"theta_syn": 5, "weight_norm": "in_strength", "membership": "neuron", "rho_target": 0.9,
      "exclude_modulatory": True}, "bd297e5cecad2d9aabe65a4b87be4258393e775f1b9ca8392bdfb8c811a33f7c"),
])
def test_deterministic_keys_match_the_pre_seed_code(params, expected) -> None:
    """Keys computed by the code before the seed was added, so circuits already on disk stay valid."""
    assert _key(1, **params) == _key(2, **params) == expected


@random_circuits
def test_random_keys_depend_on_the_seed(circuit) -> None:
    assert _key(1, **circuit) != _key(2, **circuit) and _key(1, **circuit) == _key(1, **circuit)
