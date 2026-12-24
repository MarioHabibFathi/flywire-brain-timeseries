"""FlyWire 79-neuropil and 11-super-region taxonomy registry."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import yaml

from biocrrl.core.exceptions import TaxonomyValidationError

EXPECTED_NEUROPIL_COUNT = 79
_EXCLUDED_DEEP_OPTIC = frozenset({"LO_L", "LO_R", "LOP_L", "LOP_R"})
_REQUIRED_SENSORY_KEYS = ("olfactory", "mechanosensory", "visual", "relay_fallback")
_DEFAULT_ASSOCIATIVE_SRS = ("MB", "CX", "SNP")


def _resolve_repo_path(path: str | Path) -> Path:
    candidate = Path(path)
    if candidate.exists():
        return candidate
    if not candidate.is_absolute():
        repo_candidate = Path(__file__).resolve().parents[2] / candidate
        if repo_candidate.exists():
            return repo_candidate
    return candidate


def _validate_str_list(raw: Any, label: str) -> tuple[str, ...]:
    if not isinstance(raw, (list, tuple)) or not raw:
        raise TaxonomyValidationError(f"{label} must be a non-empty list of strings.")
    out: list[str] = []
    for item in raw:
        if not isinstance(item, str) or not item.strip():
            raise TaxonomyValidationError(f"{label} contains invalid entry {item!r}.")
        out.append(item)
    return tuple(out)


class TaxonomyRegistry:
    """Validated immutable-style registry for FlyWire neuropils and super-regions."""

    def __init__(self, yaml_path: str | Path = "configs/taxonomy/default.yaml") -> None:
        resolved = _resolve_repo_path(yaml_path)
        if not resolved.exists():
            raise TaxonomyValidationError(f"Taxonomy YAML file not found: {yaml_path!r}")
        try:
            with resolved.open("r", encoding="utf-8") as fh:
                raw_data = yaml.load(fh, Loader=yaml.BaseLoader)
        except yaml.YAMLError as exc:
            raise TaxonomyValidationError(f"Failed to parse taxonomy YAML: {exc}") from exc

        if not isinstance(raw_data, dict):
            raise TaxonomyValidationError("Taxonomy YAML root must be a mapping.")

        self.sha256: str = hashlib.sha256(
            json.dumps(raw_data, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()

        raw_sr = raw_data.get("super_regions")
        if not isinstance(raw_sr, dict) or not raw_sr:
            raise TaxonomyValidationError("'super_regions' must be a non-empty mapping.")

        super_regions: dict[str, tuple[str, ...]] = {}
        neuropil_to_sr: dict[str, str] = {}
        all_nps: list[str] = []
        seen_nps: set[str] = set()

        for sr_name, members_raw in raw_sr.items():
            if not isinstance(sr_name, str) or not sr_name.strip():
                raise TaxonomyValidationError(f"Invalid super-region key: {sr_name!r}")
            members = _validate_str_list(members_raw, f"super_regions.{sr_name}")
            for np_name in members:
                if np_name in seen_nps:
                    raise TaxonomyValidationError(
                        f"Duplicate neuropil {np_name!r} across super_regions."
                    )
                seen_nps.add(np_name)
                all_nps.append(np_name)
                neuropil_to_sr[np_name] = sr_name
            super_regions[sr_name] = members

        if len(all_nps) != EXPECTED_NEUROPIL_COUNT:
            raise TaxonomyValidationError(
                f"Expected exactly {EXPECTED_NEUROPIL_COUNT} distinct neuropils, "
                f"got {len(all_nps)}."
            )

        sr_keys = set(super_regions.keys())
        collisions = sr_keys & seen_nps
        if collisions:
            raise TaxonomyValidationError(
                f"Identifier collision between super_regions and neuropils: {sorted(collisions)}"
            )

        if "MB" not in super_regions:
            raise TaxonomyValidationError("'MB' super-region is required in taxonomy.")

        raw_sp = raw_data.get("sensory_periphery")
        if not isinstance(raw_sp, dict):
            raise TaxonomyValidationError("'sensory_periphery' must be a mapping.")

        sensory_periphery: dict[str, tuple[str, ...]] = {}
        for key in _REQUIRED_SENSORY_KEYS:
            if key not in raw_sp:
                raise TaxonomyValidationError(
                    f"sensory_periphery missing required key {key!r}."
                )
            vals = _validate_str_list(raw_sp[key], f"sensory_periphery.{key}")
            unknown = set(vals) - seen_nps
            if unknown:
                raise TaxonomyValidationError(
                    f"sensory_periphery.{key} references unknown neuropils: {sorted(unknown)}"
                )
            if key in ("olfactory", "mechanosensory", "visual"):
                forbidden = _EXCLUDED_DEEP_OPTIC & set(vals)
                if forbidden:
                    raise TaxonomyValidationError(
                        f"sensory_periphery.{key} must not contain deep optic neuropils: "
                        f"{sorted(forbidden)}"
                    )
            sensory_periphery[key] = vals

        assoc_raw = raw_data.get("associative_feedback_super_regions", _DEFAULT_ASSOCIATIVE_SRS)
        assoc_srs = _validate_str_list(assoc_raw, "associative_feedback_super_regions")
        missing_assoc = set(assoc_srs) - sr_keys
        if missing_assoc:
            raise TaxonomyValidationError(
                f"associative_feedback_super_regions unknown keys: {sorted(missing_assoc)}"
            )

        sorted_nps = tuple(sorted(all_nps))
        self.neuropils: tuple[str, ...] = sorted_nps
        self.neuropil_to_id: dict[str, int] = {
            name: idx for idx, name in enumerate(sorted_nps)
        }
        self.super_regions: dict[str, tuple[str, ...]] = super_regions
        self.neuropil_to_super_region: dict[str, str] = neuropil_to_sr
        self.sensory_periphery: dict[str, tuple[str, ...]] = sensory_periphery
        self.associative_super_regions: tuple[str, ...] = assoc_srs
        self.associative_neuropils: frozenset[str] = frozenset(
            np_name for sr in assoc_srs for np_name in super_regions[sr]
        )
        self.mb_neuropils: frozenset[str] = frozenset(super_regions["MB"])
