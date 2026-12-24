"""Memory-mapped FlyWire 783 ingestion, annotation alignment, and Dale's-law signs."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.feather as pf

from biocrrl.connectome.taxonomy import TaxonomyRegistry
from biocrrl.core.config import ConnectomeConfig, NTSignConfig
from biocrrl.core.exceptions import DataCorruptionError, ManifestMismatchError

_CHUNK_BYTES = 8 * 1024 * 1024
_NT_COLS: tuple[str, ...] = ("ach_avg", "gaba_avg", "glut_avg", "oct_avg", "ser_avg", "da_avg")
_NT_NAMES: tuple[str, ...] = ("acetylcholine", "gaba", "glutamate", "octopamine", "serotonin", "dopamine")
_MODULATORY_NTS = ("dopamine", "serotonin", "octopamine")
_REQUIRED_FEATHER_COLS = frozenset(
    {"pre_pt_root_id", "post_pt_root_id", "neuropil", "syn_count", *_NT_COLS}
)
_ANNOT_COLS = ["root_id", "super_class", "cell_class", "cell_type", "top_nt"]


def _resolve_data_path(path_str: str) -> Path:
    candidate = Path(path_str)
    if candidate.exists():
        return candidate
    if not candidate.is_absolute():
        repo_candidate = Path(__file__).resolve().parents[2] / candidate
        if repo_candidate.exists():
            return repo_candidate
    return candidate


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def _to_unicode_array(series: pd.Series, min_width: int = 32) -> np.ndarray:
    vals = series.fillna("").astype(str).tolist()
    max_len = max((len(v) for v in vals), default=0)
    width = max(min_width, max_len)
    return np.asarray(vals, dtype=f"<U{width}")


@dataclass(frozen=True)
class FlyWireRawStore:
    """Process-cached FlyWire 783 raw edges and per-neuron global metadata."""

    all_root_ids: np.ndarray
    edge_pre_idx: np.ndarray
    edge_post_idx: np.ndarray
    edge_neuropil_id: np.ndarray
    edge_syn_count: np.ndarray
    global_nt_name: np.ndarray
    is_modulatory: np.ndarray
    primary_neuropil: np.ndarray
    super_class: np.ndarray
    cell_class: np.ndarray
    cell_type: np.ndarray
    manifest: dict[str, Any]

    def resolve_dale_signs(
        self,
        nt_signs: NTSignConfig,
        exclude_modulatory: bool = False,
    ) -> np.ndarray:
        """Resolve float32 Dale's-law signs in {-1.0, 0.0, +1.0} for all neurons."""
        signs = np.ones(self.all_root_ids.shape[0], dtype=np.float32)
        sign_map: dict[str, float] = {
            "acetylcholine": float(nt_signs.acetylcholine),
            "gaba": float(nt_signs.gaba),
            "glutamate": float(nt_signs.glutamate),
            "dopamine": float(nt_signs.dopamine),
            "serotonin": float(nt_signs.serotonin),
            "octopamine": float(nt_signs.octopamine),
            "none": 1.0,
        }
        for nt_name, sign_val in sign_map.items():
            signs[self.global_nt_name == nt_name] = sign_val
        if exclude_modulatory:
            signs[self.is_modulatory] = 0.0
        return signs


class FlyWireIngestor:
    """Singleton-cached ingestor for FlyWire materialization 783 connectome data."""

    _STORE_CACHE: ClassVar[dict[tuple[str, str, str], FlyWireRawStore]] = {}

    @classmethod
    def load(cls, cfg: ConnectomeConfig, taxonomy: TaxonomyRegistry) -> FlyWireRawStore:
        """Load FlyWire connections and annotations once per process and validate."""
        conn_path = _resolve_data_path(cfg.connections_path)
        annot_path = _resolve_data_path(cfg.annotations_path)
        if not conn_path.exists():
            raise DataCorruptionError(f"Connections feather file not found: {conn_path}")
        if not annot_path.exists():
            raise DataCorruptionError(f"Annotations TSV file not found: {annot_path}")

        cache_key = (str(conn_path.resolve()), str(annot_path.resolve()), taxonomy.sha256)
        if cache_key in cls._STORE_CACHE:
            return cls._STORE_CACHE[cache_key]

        table = pf.read_table(conn_path, memory_map=True)
        missing_cols = _REQUIRED_FEATHER_COLS - set(table.column_names)
        if missing_cols or table.num_rows == 0:
            raise DataCorruptionError(
                f"Invalid connections feather schema or empty table; missing={sorted(missing_cols)}"
            )

        np_dict = pa.array(table["neuropil"].combine_chunks()).dictionary_encode()
        unique_nps = {str(x) for x in np_dict.dictionary.to_pylist()}
        if unique_nps != set(taxonomy.neuropils):
            raise ManifestMismatchError(
                "Neuropil set in connections feather does not match 79-neuropil taxonomy."
            )

        dict_lookup = np.asarray(
            [taxonomy.neuropil_to_id[str(x)] for x in np_dict.dictionary.to_pylist()],
            dtype=np.int16,
        )
        edge_np_id_raw = dict_lookup[np_dict.indices.to_numpy(zero_copy_only=False)]

        pre_raw = table["pre_pt_root_id"].to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
        post_raw = table["post_pt_root_id"].to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
        syn_raw = table["syn_count"].to_numpy(zero_copy_only=False).astype(np.int32, copy=False)

        # Strip autapses before any aggregation (v14.3 §3.3).
        non_autapse = pre_raw != post_raw
        if not np.any(non_autapse):
            raise DataCorruptionError("No non-autapse edges present in connections table.")

        pre_id = pre_raw[non_autapse]
        post_id = post_raw[non_autapse]
        edge_syn_count = syn_raw[non_autapse]
        edge_neuropil_id = edge_np_id_raw[non_autapse]

        all_root_ids = np.unique(np.concatenate([pre_id, post_id])).astype(np.int64, copy=False)
        n_all = int(all_root_ids.shape[0])
        edge_pre_idx = np.searchsorted(all_root_ids, pre_id).astype(np.int32)
        edge_post_idx = np.searchsorted(all_root_ids, post_id).astype(np.int32)

        annot_df = pd.read_csv(annot_path, sep="\t", usecols=_ANNOT_COLS, low_memory=False)
        annot_df["root_id"] = annot_df["root_id"].astype(np.int64)
        annot_df = annot_df.drop_duplicates(subset=["root_id"], keep="first")

        annot_roots = annot_df["root_id"].to_numpy(dtype=np.int64, copy=False)
        coverage = float(np.mean(np.isin(all_root_ids, annot_roots)))
        if coverage < 0.99:
            raise ManifestMismatchError(
                f"Annotation root_id coverage {coverage:.4f} is below required 0.99."
            )

        aligned = pd.DataFrame({"root_id": all_root_ids}).merge(
            annot_df, on="root_id", how="left", sort=False
        )

        global_nt_name = cls._compute_global_nt(
            table, non_autapse, edge_pre_idx, edge_syn_count, aligned["top_nt"], n_all
        )
        is_modulatory = np.isin(global_nt_name, _MODULATORY_NTS)
        primary_neuropil = cls._compute_primary_neuropil(
            edge_pre_idx, edge_post_idx, edge_neuropil_id, edge_syn_count, taxonomy, n_all
        )

        manifest_core: dict[str, Any] = {
            "materialization": int(cfg.version),
            "extraction_code_version": "14.4.0",
            "connections_sha256": _sha256_file(conn_path),
            "annotations_sha256": _sha256_file(annot_path),
            "taxonomy_sha256": taxonomy.sha256,
            "annotation_coverage": coverage,
            "n_connected_raw": n_all,
            "neuropils": list(taxonomy.neuropils),
        }
        manifest_hash = hashlib.sha256(
            json.dumps(manifest_core, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        manifest = {**manifest_core, "manifest_hash": manifest_hash}

        store = FlyWireRawStore(
            all_root_ids=all_root_ids,
            edge_pre_idx=edge_pre_idx,
            edge_post_idx=edge_post_idx,
            edge_neuropil_id=edge_neuropil_id,
            edge_syn_count=edge_syn_count,
            global_nt_name=global_nt_name,
            is_modulatory=is_modulatory,
            primary_neuropil=primary_neuropil,
            super_class=_to_unicode_array(aligned["super_class"]),
            cell_class=_to_unicode_array(aligned["cell_class"]),
            cell_type=_to_unicode_array(aligned["cell_type"]),
            manifest=manifest,
        )
        cls._STORE_CACHE[cache_key] = store
        return store

    @staticmethod
    def _compute_global_nt(
        table: pa.Table,
        mask: np.ndarray,
        edge_pre_idx: np.ndarray,
        edge_syn_count: np.ndarray,
        top_nt_series: pd.Series,
        n_all: int,
    ) -> np.ndarray:
        syn_f64 = edge_syn_count.astype(np.float64, copy=False)
        nt_sums = np.zeros((n_all, len(_NT_COLS)), dtype=np.float64)
        for col_idx, col_name in enumerate(_NT_COLS):
            col_arr = table[col_name].to_numpy(zero_copy_only=False)[mask]
            weights = np.nan_to_num(col_arr.astype(np.float64, copy=False), nan=0.0) * syn_f64
            nt_sums[:, col_idx] = np.bincount(
                edge_pre_idx, weights=weights, minlength=n_all
            )

        out_syn_totals = np.bincount(edge_pre_idx, weights=syn_f64, minlength=n_all)
        nt_row_totals = nt_sums.sum(axis=1)
        nt_lookup = np.asarray(_NT_NAMES, dtype="<U16")
        result = np.full(n_all, "none", dtype="<U16")

        has_nt = (out_syn_totals > 0.0) & (nt_row_totals > 0.0)
        result[has_nt] = nt_lookup[np.argmax(nt_sums[has_nt], axis=1)]

        needs_fallback = (out_syn_totals > 0.0) & (nt_row_totals <= 0.0)
        if np.any(needs_fallback):
            top_nt_arr = np.asarray(top_nt_series.fillna("").astype(str).tolist(), dtype="<U16")
            valid_top = np.isin(top_nt_arr, _NT_NAMES)
            fill_mask = needs_fallback & valid_top
            result[fill_mask] = top_nt_arr[fill_mask]
        return result

    @staticmethod
    def _compute_primary_neuropil(
        edge_pre_idx: np.ndarray,
        edge_post_idx: np.ndarray,
        edge_neuropil_id: np.ndarray,
        edge_syn_count: np.ndarray,
        taxonomy: TaxonomyRegistry,
        n_all: int,
    ) -> np.ndarray:
        n_np = len(taxonomy.neuropils)
        np_id_i64 = edge_neuropil_id.astype(np.int64, copy=False)
        syn_f64 = edge_syn_count.astype(np.float64, copy=False)

        total_flat = np.bincount(
            edge_pre_idx.astype(np.int64) * n_np + np_id_i64,
            weights=syn_f64,
            minlength=n_all * n_np,
        ) + np.bincount(
            edge_post_idx.astype(np.int64) * n_np + np_id_i64,
            weights=syn_f64,
            minlength=n_all * n_np,
        )
        named_counts = total_flat.reshape(n_all, n_np)
        unasgd_id = taxonomy.neuropil_to_id["UNASGD"]
        named_counts[:, unasgd_id] = 0.0

        best_np_id = np.argmax(named_counts, axis=1)
        best_np_id[named_counts.sum(axis=1) <= 0.0] = unasgd_id
        np_lookup = np.asarray(taxonomy.neuropils, dtype="<U8")
        return np_lookup[best_np_id]
