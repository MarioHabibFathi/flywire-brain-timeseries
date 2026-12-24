"""Disk persistence of extracted circuits (.npz arrays + .json metadata), written atomically."""

from __future__ import annotations

import json
import os
import uuid
from pathlib import Path

import numpy as np
import torch

from biocrrl.core.assertions import assert_csr_int32
from biocrrl.core.contracts import ExtractedCircuit, PlasticEdgeIndexMap
from biocrrl.core.exceptions import DataCorruptionError, ManifestMismatchError

EXTRACTION_CODE_VERSION = "14.4.0"


def save_circuit_to_disk(
    circuit: ExtractedCircuit, npz_path: Path, json_path: Path, esp_checked: bool
) -> None:
    npz_path.parent.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, np.ndarray] = {
        "root_ids": circuit.root_ids.astype(np.int64, copy=False),
        "dale_signs": circuit.dale_signs.detach().cpu().numpy().astype(np.float32, copy=False),
        "output_neuron_indices": circuit.output_neuron_indices.detach().cpu().numpy().astype(np.int32),
        "associative_indices": (
            circuit.associative_indices.detach().cpu().numpy().astype(np.int32)
            if circuit.associative_indices is not None
            else np.empty(0, dtype=np.int32)
        ),
        "w_crow_indices": circuit.w_init_csr_cpu.crow_indices().detach().cpu().numpy().astype(np.int32),
        "w_col_indices": circuit.w_init_csr_cpu.col_indices().detach().cpu().numpy().astype(np.int32),
        "w_values": circuit.w_init_csr_cpu.values().detach().cpu().numpy().astype(np.float32),
        "w_0_row_norms": circuit.w_0_row_norms.detach().cpu().numpy().astype(np.float32),
        "kc_csr_val_idx": circuit.kc_mbon_map.csr_val_idx.detach().cpu().numpy().astype(np.int64),
        "kc_post_row_idx": circuit.kc_mbon_map.post_row_idx.detach().cpu().numpy().astype(np.int32),
        "kc_pre_col_idx": circuit.kc_mbon_map.pre_col_idx.detach().cpu().numpy().astype(np.int32),
        "kc_unique_post_neurons": circuit.kc_mbon_map.unique_post_neurons.detach().cpu().numpy().astype(np.int32),
        "kc_w_static_row_norm_sq": circuit.kc_mbon_map.w_static_row_norm_sq.detach().cpu().numpy().astype(np.float32),
    }
    if circuit.raw_edge_magnitudes is not None:
        arrays["raw_edge_magnitudes"] = circuit.raw_edge_magnitudes.astype(np.float32, copy=False)
    sensory_keys = sorted(circuit.sensory_indices.keys())
    for k in sensory_keys:
        arrays[f"sensory_{k}"] = circuit.sensory_indices[k].detach().cpu().numpy().astype(np.int32)
    dan_dict = circuit.dan_indices or {}
    dan_keys = sorted(dan_dict.keys())
    for k in dan_keys:
        arrays[f"dan_{k}"] = dan_dict[k].detach().cpu().numpy().astype(np.int32)

    meta = {
        "cache_key": circuit.cache_key,
        "extraction_code_version": EXTRACTION_CODE_VERSION,
        "manifest_hash": circuit.manifest_hash,
        "selection_query": circuit.selection_query,
        "canonical_layer": int(circuit.canonical_layer),
        "member_of_layers": list(circuit.member_of_layers),
        "neuropils": list(circuit.neuropils),
        "n_neurons": int(circuit.n_neurons),
        "n_edges": int(circuit.n_edges),
        "spectral_radius_raw": float(circuit.spectral_radius_raw),
        "spectral_radius_scaled": float(circuit.spectral_radius_scaled),
        "esp_delta": float(circuit.esp_delta),
        "esp_passed": bool(circuit.esp_passed),
        "esp_checked": bool(esp_checked),
        "esp_alpha": circuit.esp_alpha,
        "sensory_keys": sensory_keys,
        "dan_keys": dan_keys,
        "root_ids": [str(int(rid)) for rid in circuit.root_ids],
        "primary_neuropils": [str(x) for x in circuit.primary_neuropils.tolist()],
    }

    token = uuid.uuid4().hex
    tmp_npz = npz_path.with_name(f"{npz_path.name}.{token}.tmp")
    tmp_json = json_path.with_name(f"{json_path.name}.{token}.tmp")
    try:
        with tmp_npz.open("wb") as fh:
            np.savez(fh, **arrays)
        tmp_json.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        os.replace(tmp_npz, npz_path)
        os.replace(tmp_json, json_path)
    finally:
        for tmp in (tmp_npz, tmp_json):
            if tmp.exists():
                tmp.unlink(missing_ok=True)


def load_circuit_from_disk(
    npz_path: Path, json_path: Path, expected_key: str, expected_manifest_hash: str
) -> tuple[ExtractedCircuit, bool]:
    meta = json.loads(json_path.read_text(encoding="utf-8"))
    if meta.get("cache_key") != expected_key:
        raise ManifestMismatchError(f"Cache key mismatch: expected {expected_key}, got {meta.get('cache_key')}")
    if meta.get("manifest_hash") != expected_manifest_hash:
        raise ManifestMismatchError(
            f"Manifest hash mismatch for {expected_key}: "
            f"expected {expected_manifest_hash}, got {meta.get('manifest_hash')}"
        )

    with np.load(npz_path, allow_pickle=False) as data:
        root_ids_npz = np.array(data["root_ids"], dtype=np.int64, copy=True)
        root_ids_json = np.array([int(s) for s in meta["root_ids"]], dtype=np.int64)
        if not np.array_equal(root_ids_npz, root_ids_json):
            raise DataCorruptionError(f"Corrupted int64 root_ids between .npz and .json for {expected_key}.")

        n_neurons = int(meta["n_neurons"])
        w_init_csr_cpu = torch.sparse_csr_tensor(
            torch.from_numpy(np.array(data["w_crow_indices"], dtype=np.int32, copy=True)),
            torch.from_numpy(np.array(data["w_col_indices"], dtype=np.int32, copy=True)),
            torch.from_numpy(np.array(data["w_values"], dtype=np.float32, copy=True)),
            size=(n_neurons, n_neurons),
        )
        assert_csr_int32(w_init_csr_cpu, name="w_init_csr_cpu")

        sensory_indices = {
            k: torch.from_numpy(np.array(data[f"sensory_{k}"], dtype=np.int32, copy=True))
            for k in meta["sensory_keys"]
        }
        dan_indices = {
            k: torch.from_numpy(np.array(data[f"dan_{k}"], dtype=np.int32, copy=True))
            for k in meta["dan_keys"]
        }
        kc_mbon_map = PlasticEdgeIndexMap(
            csr_val_idx=torch.from_numpy(np.array(data["kc_csr_val_idx"], dtype=np.int64, copy=True)),
            post_row_idx=torch.from_numpy(np.array(data["kc_post_row_idx"], dtype=np.int32, copy=True)),
            pre_col_idx=torch.from_numpy(np.array(data["kc_pre_col_idx"], dtype=np.int32, copy=True)),
            unique_post_neurons=torch.from_numpy(np.array(data["kc_unique_post_neurons"], dtype=np.int32, copy=True)),
            w_static_row_norm_sq=torch.from_numpy(np.array(data["kc_w_static_row_norm_sq"], dtype=np.float32, copy=True)),
        )
        circuit = ExtractedCircuit(
            cache_key=expected_key,
            selection_query=str(meta["selection_query"]),
            canonical_layer=meta["canonical_layer"],
            member_of_layers=tuple(int(x) for x in meta["member_of_layers"]),
            neuropils=tuple(str(x) for x in meta["neuropils"]),
            n_neurons=n_neurons,
            n_edges=int(meta["n_edges"]),
            root_ids=root_ids_npz,
            primary_neuropils=np.array(meta["primary_neuropils"], dtype=str),
            dale_signs=torch.from_numpy(np.array(data["dale_signs"], dtype=np.float32, copy=True)),
            sensory_indices=sensory_indices,
            output_neuron_indices=torch.from_numpy(np.array(data["output_neuron_indices"], dtype=np.int32, copy=True)),
            kc_mbon_map=kc_mbon_map,
            w_init_csr_cpu=w_init_csr_cpu,
            w_0_row_norms=torch.from_numpy(np.array(data["w_0_row_norms"], dtype=np.float32, copy=True)),
            spectral_radius_raw=float(meta["spectral_radius_raw"]),
            spectral_radius_scaled=float(meta["spectral_radius_scaled"]),
            esp_delta=float(meta["esp_delta"]),
            esp_passed=bool(meta["esp_passed"]),
            associative_indices=torch.from_numpy(np.array(data["associative_indices"], dtype=np.int32, copy=True)),
            dan_indices=dan_indices,
            manifest_hash=str(meta["manifest_hash"]),
            raw_edge_magnitudes=np.array(data["raw_edge_magnitudes"]) if "raw_edge_magnitudes" in data else None,
            esp_alpha=None if meta.get("esp_alpha") is None else float(meta["esp_alpha"]),
        )
    return circuit, bool(meta.get("esp_checked", True))


def write_esp_result(json_path: Path, alpha: float, delta: float, passed: bool) -> None:
    """Record an echo-state check for another leak rate in the metadata only; the weights are not rewritten."""
    meta = json.loads(json_path.read_text(encoding="utf-8"))
    meta.update(esp_alpha=float(alpha), esp_delta=float(delta), esp_passed=bool(passed), esp_checked=True)
    tmp = json_path.with_name(f"{json_path.name}.{uuid.uuid4().hex}.tmp")
    try:
        tmp.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        os.replace(tmp, json_path)
    finally:
        tmp.unlink(missing_ok=True)
