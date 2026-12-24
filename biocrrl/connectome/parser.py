"""Boolean union/difference selection parser for FlyWire neuropil hierarchy."""

from __future__ import annotations

import itertools
import re
from dataclasses import dataclass
from typing import Literal

from biocrrl.connectome.taxonomy import TaxonomyRegistry
from biocrrl.core.exceptions import SelectionValidationError

_SPLIT_RE = re.compile(r"([+-])")


@dataclass(frozen=True)
class ResolvedSelection:
    """Resolved set of neuropils and its 5-layer hierarchical membership."""

    query: str
    neuropils: tuple[str, ...]
    canonical_layer: Literal[1, 2, 3, 4, 5]
    member_of_layers: tuple[int, ...]


class SelectionParser:
    """Left-to-right '+' / '-' parser over FlyWire super-regions and neuropils."""

    def __init__(self, taxonomy: TaxonomyRegistry) -> None:
        self._taxonomy = taxonomy
        self._all_set: frozenset[str] = frozenset(taxonomy.neuropils)
        self._sr_sets: dict[str, frozenset[str]] = {
            sr: frozenset(members) for sr, members in taxonomy.super_regions.items()
        }
        self._np_sets: dict[str, frozenset[str]] = {
            np_name: frozenset((np_name,)) for np_name in taxonomy.neuropils
        }

    def _resolve_token(self, token: str) -> frozenset[str]:
        if not token or any(ch.isspace() for ch in token):
            raise SelectionValidationError(f"Invalid selection token: {token!r}")
        if token == "ALL":
            return self._all_set
        if token.startswith("sr:"):
            code = token[3:]
            if code not in self._sr_sets:
                raise SelectionValidationError(f"Unknown super-region token: {token!r}")
            return self._sr_sets[code]
        if token.startswith("np:"):
            np_name = token[3:]
            if np_name not in self._np_sets:
                raise SelectionValidationError(f"Unknown neuropil token: {token!r}")
            return self._np_sets[np_name]
        if token in self._sr_sets:
            return self._sr_sets[token]
        if token in self._np_sets:
            return self._np_sets[token]
        raise SelectionValidationError(f"Unknown selection token: {token!r}")

    def parse(self, query: str) -> ResolvedSelection:
        """Parse selection query string into a validated ResolvedSelection."""
        if not isinstance(query, str):
            raise SelectionValidationError(
                f"Selection query must be a string, got {type(query).__name__}."
            )
        stripped = query.strip()
        if not stripped:
            raise SelectionValidationError("Selection query must not be empty.")

        parts = _SPLIT_RE.split(stripped)
        first_term = parts[0].strip()
        if not first_term:
            raise SelectionValidationError(
                f"Selection query cannot start with an operator: {query!r}"
            )

        acc: frozenset[str] = self._resolve_token(first_term)
        idx = 1
        while idx < len(parts):
            op = parts[idx]
            if idx + 1 >= len(parts):
                raise SelectionValidationError(
                    f"Selection query has trailing operator {op!r}: {query!r}"
                )
            rhs_raw = parts[idx + 1].strip()
            if not rhs_raw:
                raise SelectionValidationError(
                    f"Selection query has consecutive or trailing operators: {query!r}"
                )
            rhs = self._resolve_token(rhs_raw)
            if op == "+":
                acc = acc | rhs
            elif op == "-":
                acc = acc - rhs
            else:
                raise SelectionValidationError(f"Unsupported operator {op!r} in {query!r}")
            idx += 2

        if not acc:
            raise SelectionValidationError(
                f"Selection query resolved to an empty neuropil set: {query!r}"
            )

        is_l5 = len(acc) == len(self._all_set)
        is_l2 = any(acc == members for members in self._sr_sets.values())
        is_l1 = len(acc) == 1
        is_exact_sr_union = all(
            (members <= acc) or members.isdisjoint(acc)
            for members in self._sr_sets.values()
        )

        layers: list[int] = []
        if is_l1:
            layers.append(1)
        if is_l2:
            layers.append(2)
        layers.append(3)
        if is_exact_sr_union:
            layers.append(4)
        if is_l5:
            layers.append(5)

        canonical_layer: Literal[1, 2, 3, 4, 5] = (
            5 if is_l5 else 2 if is_l2 else 1 if is_l1 else 4 if is_exact_sr_union else 3
        )

        return ResolvedSelection(
            query=stripped,
            neuropils=tuple(sorted(acc)),
            canonical_layer=canonical_layer,
            member_of_layers=tuple(layers),
        )

    def enumerate_layer4_selections(self) -> list[ResolvedSelection]:
        """Return all 2^11 - 1 = 2,047 non-empty super-region union selections."""
        sr_names = tuple(self._taxonomy.super_regions.keys())
        selections: list[ResolvedSelection] = []
        for r in range(1, len(sr_names) + 1):
            for combo in itertools.combinations(sr_names, r):
                selections.append(self.parse("+".join(combo)))
        return selections
