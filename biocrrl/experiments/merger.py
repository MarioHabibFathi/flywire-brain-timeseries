"""Provenance-checked shard result merger (v14.3 §9.6)."""

from __future__ import annotations

import json
import os
import uuid
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from biocrrl.core.exceptions import ManifestMismatchError


def _expand_shard_paths(shard_paths: Sequence[str | Path]) -> list[Path]:
    resolved: list[Path] = []
    for item in shard_paths:
        p = Path(item)
        if p.is_dir():
            resolved.extend(sorted(p.glob("*.json")))
        else:
            resolved.append(p)
    return resolved


class ProvenanceMerger:
    """Validate provenance hashes, deduplicate by shard_id, and merge shard JSONs."""

    @staticmethod
    def merge_results(
        shard_paths: Sequence[str | Path],
        *,
        expected_schema_version: str = "14.4.0",
        expected_connectome_manifest: str | None = None,
        expected_data_manifest: str | None = None,
        output_path: str | Path | None = None,
    ) -> list[dict[str, Any]]:
        """Validate schema & manifest hashes across shard JSON files and merge."""
        records_by_id: dict[str, dict[str, Any]] = {}
        observed_connectome: str | None = expected_connectome_manifest
        observed_data_by_dataset: dict[str, str] = {}

        for path in _expand_shard_paths(shard_paths):
            record = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(record, dict):
                raise ManifestMismatchError(f"Shard file {path} does not contain a JSON object.")

            schema_ver = record.get("schema_version")
            if schema_ver != expected_schema_version:
                raise ManifestMismatchError(
                    f"Schema version mismatch in {path}: "
                    f"{schema_ver!r} != {expected_schema_version!r}"
                )

            conn_hash = record.get("connectome_manifest_hash")
            if expected_connectome_manifest is not None:
                if conn_hash != expected_connectome_manifest:
                    raise ManifestMismatchError(
                        f"Connectome manifest mismatch in {path}: "
                        f"{conn_hash!r} != {expected_connectome_manifest!r}"
                    )
            elif conn_hash is not None:
                if observed_connectome is None:
                    observed_connectome = str(conn_hash)
                elif str(conn_hash) != observed_connectome:
                    raise ManifestMismatchError(
                        f"Cross-shard connectome manifest mismatch in {path}: "
                        f"{conn_hash!r} != {observed_connectome!r}"
                    )

            data_hash = record.get("data_manifest_hash")
            if expected_data_manifest is not None:
                if data_hash != expected_data_manifest:
                    raise ManifestMismatchError(
                        f"Data manifest mismatch in {path}: "
                        f"{data_hash!r} != {expected_data_manifest!r}"
                    )
            elif data_hash is not None:
                ds_key = str(record.get("dataset_name", ""))
                prev = observed_data_by_dataset.get(ds_key)
                if prev is None:
                    observed_data_by_dataset[ds_key] = str(data_hash)
                elif str(data_hash) != prev:
                    raise ManifestMismatchError(
                        f"Cross-shard data manifest mismatch for {ds_key!r} in {path}: "
                        f"{data_hash!r} != {prev!r}"
                    )

            shard_id = str(record.get("shard_id", "")).strip()
            if not shard_id:
                raise ManifestMismatchError(f"Missing shard_id in {path}")
            records_by_id.setdefault(shard_id, record)

        merged = sorted(
            records_by_id.values(),
            key=lambda r: (
                str(r.get("dataset_name", "")),
                str(r.get("selection_query", "")),
                str(r.get("strategy", "")),
                str(r.get("backend", "")),
                int(r.get("seed", 0)),
                str(r.get("shard_id", "")),
            ),
        )

        if output_path is not None:
            out_p = Path(output_path)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            tmp = out_p.with_name(f"{out_p.name}.{uuid.uuid4().hex[:8]}.tmp")
            with tmp.open("w", encoding="utf-8") as fh:
                json.dump(merged, fh, indent=2, sort_keys=True)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, out_p)

        return merged
