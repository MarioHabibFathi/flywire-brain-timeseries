"""Flyweight CPU/disk/device connectome cache with safe .npz/.json persistence."""

from __future__ import annotations

import hashlib
import json
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import scipy.sparse
import torch

from biocrrl.connectome.cache_store import (
    EXTRACTION_CODE_VERSION,
    load_circuit_from_disk,
    save_circuit_to_disk,
    write_esp_result,
)
from biocrrl.connectome.extractor import SubcircuitBuilder, _resolve_manifest_hash
from biocrrl.connectome.ingest import FlyWireIngestor
from biocrrl.connectome.nulls import NullGraphFactory
from biocrrl.connectome.parser import SelectionParser
from biocrrl.connectome.scaling import quick_esp_check_cpu
from biocrrl.connectome.snowball import sample_connected_snowball
from biocrrl.connectome.taxonomy import TaxonomyRegistry
from biocrrl.core.config import BioCRRLConfig, ConnectomeConfig, SelectionConfig
from biocrrl.core.contracts import ExtractedCircuit
from biocrrl.core.protocols import ComputeBackend
from biocrrl.core.seeds import SeedRegistry

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _resolve_repo_path(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else (_REPO_ROOT / p)


_REWIRED_NULLS = ("er", "ws", "ms")


def is_stochastic_circuit(connectome_cfg: ConnectomeConfig, selection_cfg: SelectionConfig) -> bool:
    """Whether the circuit's edges are drawn at random, so that the seed is part of its identity."""
    return selection_cfg.null_model != "none" or connectome_cfg.synaptic_dropout > 0.0


def compute_selection_cache_key(
    manifest_hash: str,
    taxonomy_hash: str,
    resolved_neuropils: Sequence[str],
    connectome_cfg: ConnectomeConfig,
    selection_cfg: SelectionConfig,
    rho_target: float,
    seed: int,
) -> str:
    """Compute canonical SHA-256 cache key; seed only counts for stochastic circuits, so other keys never change."""
    payload = {
        "version": EXTRACTION_CODE_VERSION,
        "manifest_hash": str(manifest_hash),
        "taxonomy_hash": str(taxonomy_hash),
        "neuropils": sorted(resolved_neuropils),
        "membership": selection_cfg.membership,
        "theta_syn": int(connectome_cfg.theta_syn),
        "nt_signs": connectome_cfg.nt_signs.model_dump(mode="json"),
        "exclude_modulatory": bool(connectome_cfg.exclude_modulatory),
        "weight_norm": connectome_cfg.weight_norm,
        "synaptic_dropout": float(connectome_cfg.synaptic_dropout),
        "rho_target": float(rho_target),
        "null_model": selection_cfg.null_model,
        "null_index": int(selection_cfg.null_index),
    }
    if is_stochastic_circuit(connectome_cfg, selection_cfg):
        payload["seed"] = int(seed)
    if selection_cfg.null_model in _REWIRED_NULLS and connectome_cfg.weight_norm != "none":
        payload["null_edge_values"] = "raw"  # Older entries were built from rows that were already normalised.
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


class ConnectomeCache:
    """Three-tier flyweight cache (CPU LRU, disk .npz/.json, bounded device views)."""

    def __init__(
        self,
        cache_dir: str | Path = "data/connectome/cache_v14",
        max_cpu_entries: int = 8,
        max_device_slots: int = 2,
    ) -> None:
        self.cache_dir = _resolve_repo_path(cache_dir)
        self.max_cpu_entries = int(max_cpu_entries)
        self.max_device_slots = int(max_device_slots)
        self._cpu_lru: OrderedDict[str, ExtractedCircuit] = OrderedDict()
        self._device_views: OrderedDict[tuple[str, str, str], Any] = OrderedDict()
        self._esp_checked: dict[str, bool] = {}
        self._esp_by_alpha: dict[tuple[str, float], tuple[float, bool]] = {}

    def _put_cpu(self, cache_key: str, circuit: ExtractedCircuit, esp_checked: bool) -> None:
        self._cpu_lru[cache_key] = circuit
        self._cpu_lru.move_to_end(cache_key)
        self._esp_checked[cache_key] = esp_checked
        while self.max_cpu_entries > 0 and len(self._cpu_lru) > self.max_cpu_entries:
            old_key, _ = self._cpu_lru.popitem(last=False)
            self._esp_checked.pop(old_key, None)

    def get_circuit(self, cfg: BioCRRLConfig, run_esp: bool = True) -> ExtractedCircuit:
        """Retrieve or extract the immutable ExtractedCircuit for cfg."""
        taxonomy = TaxonomyRegistry(_resolve_repo_path(cfg.connectome.taxonomy_path))
        resolved = SelectionParser(taxonomy).parse(cfg.selection.query)
        store = FlyWireIngestor.load(cfg.connectome, taxonomy)
        manifest_hash = _resolve_manifest_hash(store.manifest)
        cache_key = compute_selection_cache_key(
            manifest_hash=manifest_hash, taxonomy_hash=taxonomy.sha256,
            resolved_neuropils=resolved.neuropils, connectome_cfg=cfg.connectome,
            selection_cfg=cfg.selection, rho_target=cfg.reservoir.rho_target, seed=cfg.seed,
        )

        json_path = self.cache_dir / f"{cache_key}.json"
        if cache_key in self._cpu_lru and (not run_esp or self._esp_checked.get(cache_key, True)):
            self._cpu_lru.move_to_end(cache_key)
            return self._for_alpha(self._cpu_lru[cache_key], cfg, json_path) if run_esp else self._cpu_lru[cache_key]

        npz_path = self.cache_dir / f"{cache_key}.npz"
        if npz_path.exists() and json_path.exists():
            circuit, esp_checked = load_circuit_from_disk(npz_path, json_path, cache_key, manifest_hash)
            # Normalised real circuits saved before raw magnitudes existed are extracted again.
            needs_raw = cfg.connectome.weight_norm != "none" and cfg.selection.null_model == "none"
            is_complete = circuit.raw_edge_magnitudes is not None or not needs_raw
            if is_complete and (not run_esp or esp_checked):
                self._put_cpu(cache_key, circuit, esp_checked)
                return self._for_alpha(circuit, cfg, json_path) if run_esp else circuit

        null_model = cfg.selection.null_model
        if null_model == "none":
            circuit = SubcircuitBuilder().build(
                store=store, taxonomy=taxonomy, resolved=resolved,
                connectome_cfg=cfg.connectome, reservoir_cfg=cfg.reservoir,
                cache_key=cache_key, membership=cfg.selection.membership,
                seed=cfg.seed, run_esp=run_esp,
            )
        else:
            base_cfg = cfg.model_copy(
                update={"selection": cfg.selection.model_copy(update={"null_model": "none", "null_index": 0})}
            )
            base_circuit = self.get_circuit(base_cfg, run_esp=False)
            null_seed = SeedRegistry(cfg.seed).fork(cfg.selection.null_index).int_seed("nulls")
            if null_model in ("er", "ws", "ms"):
                circuit = NullGraphFactory.generate(
                    base_circuit, kind=null_model, seed=null_seed,
                    weight_norm=cfg.connectome.weight_norm, rho_target=cfg.reservoir.rho_target,
                    cache_key=cache_key, run_esp=run_esp,
                )
            elif null_model == "snowball":
                all_cfg = base_cfg.model_copy(
                    update={"selection": base_cfg.selection.model_copy(update={"query": "ALL"})}
                )
                all_circuit = self.get_circuit(all_cfg, run_esp=False)
                circuit = sample_connected_snowball(
                    all_circuit, target_n=base_circuit.n_neurons, seed=null_seed,
                    weight_norm=cfg.connectome.weight_norm, rho_target=cfg.reservoir.rho_target,
                    cache_key=cache_key, run_esp=run_esp,
                )
            else:
                raise ValueError(f"Unsupported null_model: {null_model!r}")

        save_circuit_to_disk(circuit, npz_path, json_path, esp_checked=run_esp)
        self._put_cpu(cache_key, circuit, esp_checked=run_esp)
        return self._for_alpha(circuit, cfg, json_path) if run_esp else circuit

    def _for_alpha(self, circuit: ExtractedCircuit, cfg: BioCRRLConfig, json_path: Path) -> ExtractedCircuit:
        """Return the circuit with an echo-state result for cfg's leak rate, checking it again if needed.

        alpha is not part of the cache key, so one set of weights serves every leak rate; only the check is redone.
        The newest result is written to the metadata, and every result is kept in memory.
        """
        alpha = float(cfg.reservoir.alpha)
        if circuit.esp_alpha is not None and abs(circuit.esp_alpha - alpha) <= 1e-12:
            return circuit
        key = (circuit.cache_key, alpha)
        if key not in self._esp_by_alpha:
            w = circuit.w_init_csr_cpu
            csr = scipy.sparse.csr_matrix(
                (w.values().numpy().astype(np.float64), w.col_indices().numpy(), w.crow_indices().numpy()),
                shape=(circuit.n_neurons, circuit.n_neurons))
            self._esp_by_alpha[key] = quick_esp_check_cpu(csr, alpha=alpha, n_steps=500, seed=cfg.seed)
            if json_path.is_file():
                write_esp_result(json_path, alpha, *self._esp_by_alpha[key])
        delta, passed = self._esp_by_alpha[key]
        return replace(circuit, esp_delta=float(delta), esp_passed=bool(passed), esp_alpha=alpha)

    def get_backend_sparse_view(self, circuit: ExtractedCircuit, backend: ComputeBackend) -> Any:
        """Return bounded-LRU sparse CSR matrix view on the target backend device."""
        key = (circuit.cache_key, backend.name, backend.device_name)
        if key in self._device_views:
            self._device_views.move_to_end(key)
            return self._device_views[key]

        while self.max_device_slots > 0 and len(self._device_views) >= self.max_device_slots:
            old_key, old_view = self._device_views.popitem(last=False)
            del old_view
            if "cuda" in old_key[2].lower() and torch.cuda.is_available():
                torch.cuda.empty_cache()

        view = backend.build_sparse_csr(
            circuit.w_init_csr_cpu.crow_indices(),
            circuit.w_init_csr_cpu.col_indices(),
            circuit.w_init_csr_cpu.values(),
            (circuit.n_neurons, circuit.n_neurons),
        )
        if self.max_device_slots > 0:
            self._device_views[key] = view
        return view


DEFAULT_CONNECTOME_CACHE = ConnectomeCache()


def get_default_cache() -> ConnectomeCache:
    """Return the process-wide default flyweight ConnectomeCache."""
    return DEFAULT_CONNECTOME_CACHE
