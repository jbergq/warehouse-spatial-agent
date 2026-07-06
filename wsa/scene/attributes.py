"""Perception-derived attribute model with provenance.

A small, self-contained data model for per-object semantic attributes
(``fragile``, ``damaged``, …) carrying provenance: where/when an observation
came from, who produced it, and how confident it was.

This module imports NOTHING from other ``wsa`` modules (only stdlib/typing), so
it sits at the very bottom of the dependency graph; ``scene`` wraps it just as
it wraps ``structure``.

Design seams (declared but intentionally unused now): ``Source.DERIVED`` /
``Source.OPERATIONAL`` (non-perception provenance), the index ``_meta`` block
(coverage denominator), and ``Observation.from_json`` flexibility (accepts both
the nested shape and the legacy flat row). No aging/decay, no fusion/history,
no DB, just the honest record of a single observation per (object, attribute).
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Optional


class Source(str, Enum):
    """Where an attribute observation originated."""

    PERCEPTION = "perception"
    DERIVED = "derived"          # declared seam: rules over perception (unused)
    OPERATIONAL = "operational"  # declared seam: WMS/operator input (unused)


@dataclass(frozen=True)
class Observation:
    """A single observation of one attribute value, with provenance.

    Fields:
        value:       The observed value (e.g. ``"yes"`` / ``"no"`` / ``"unknown"``).
        source:      Where it came from (PERCEPTION by default).
        confidence:  Model/operator confidence in [0, 1].
        observed_by: Free-form provenance string, e.g. ``"walk_007/frame 3671"``.
        observed_at: Frame timestamp from ``Trajectory.ts`` (may be a frame index
                     for synthetic scenes; treat as an opaque integer stamp).
    """

    value: Any
    source: Source = Source.PERCEPTION
    confidence: float = 1.0
    observed_by: Optional[str] = None
    observed_at: Optional[int] = None

    def to_json(self) -> dict:
        """Serialize to a plain JSON-able dict (nested-row shape)."""
        return {
            "value": self.value,
            "source": self.source.value,
            "confidence": self.confidence,
            "observed_by": self.observed_by,
            "observed_at": self.observed_at,
        }

    @classmethod
    def from_json(cls, d: dict) -> "Observation":
        """Parse a nested Observation dict.

        Accepts a dict carrying at least ``value``.  Missing optional fields fall
        back to the dataclass defaults.  (Legacy flat rows are not single
        observations; they are handled by :class:`AttributeIndex`, which
        synthesizes per-attribute Observations from a shared row confidence.)
        """
        src = d.get("source", Source.PERCEPTION.value)
        return cls(
            value=d.get("value"),
            source=Source(src) if not isinstance(src, Source) else src,
            confidence=float(d.get("confidence", 1.0)),
            observed_by=d.get("observed_by"),
            observed_at=d.get("observed_at"),
        )


@dataclass(frozen=True)
class AttrSpec:
    """Declaration of one attribute the system understands."""

    name: str
    source: Source
    values: Optional[tuple[str, ...]] = None  # allowed categoricals; None = free
    filterable: bool = True


# The registry of known attributes.  Adding a new attribute later = one entry.
REGISTRY: dict[str, AttrSpec] = {
    "fragile": AttrSpec(
        name="fragile", source=Source.PERCEPTION, values=("yes", "no", "unknown")
    ),
    "damaged": AttrSpec(
        name="damaged", source=Source.PERCEPTION, values=("yes", "no", "unknown")
    ),
}


@dataclass(frozen=True)
class Coverage:
    """How well an attribute is covered across the indexed objects."""

    attr: str
    n: int                    # number of objects carrying this attribute
    by_value: dict[Any, int]  # value → count
    mean_conf: float          # mean confidence over those n observations


def _is_flat_row(row: dict) -> bool:
    """True if *row* is a legacy flat attribute row (no nested Observation dicts).

    A nested row maps attribute names to Observation dicts (which carry a
    ``value`` key); a flat row maps attribute names directly to plain
    strings/numbers (plus a shared ``confidence``).
    """
    for v in row.values():
        if isinstance(v, dict):
            return False
    return True


class AttributeIndex:
    """Read model over a raw attribute dict ``{object_id: {attr: Observation|flat}}``.

    Parses both the nested shape (each attr → an Observation dict) and the
    legacy flat shape (``{oid: {"fragile": "...", "damaged": "...", "confidence":
    float}}``), where the per-object confidence is shared across attributes and
    there is no per-attribute nesting.  For a flat row the index synthesizes one
    PERCEPTION ``Observation`` per attribute (skipping the shared ``confidence``
    key) sharing that confidence, with ``observed_by``/``observed_at`` unset.

    Keys starting with ``_`` (e.g. ``_meta``) are reserved index metadata and are
    IGNORED here.
    """

    def __init__(self, raw: Optional[dict] = None) -> None:
        self._rows: dict[str, dict[str, Observation]] = {}
        raw = raw or {}
        for oid, row in raw.items():
            if isinstance(oid, str) and oid.startswith("_"):
                continue  # reserved metadata (e.g. _meta)
            if not isinstance(row, dict):
                continue
            self._rows[oid] = self._parse_row(row)

    @staticmethod
    def _parse_row(row: dict) -> dict[str, Observation]:
        if _is_flat_row(row):
            conf = float(row.get("confidence", 1.0))
            obs: dict[str, Observation] = {}
            for attr, value in row.items():
                if attr == "confidence":
                    continue  # the shared per-row confidence, not an attribute
                obs[attr] = Observation(
                    value=value,
                    source=Source.PERCEPTION,
                    confidence=conf,
                    observed_by=None,
                    observed_at=None,
                )
            return obs
        # Nested shape: each attr → an Observation dict. Skip any non-dict value
        # so a hand-edited / partially-migrated row can't crash the whole index.
        return {
            attr: Observation.from_json(d)
            for attr, d in row.items()
            if isinstance(d, dict)
        }

    # ------------------------------------------------------------ accessors

    def get(self, oid: str, attr: str) -> Optional[Observation]:
        """Return the Observation for (oid, attr), or None if absent."""
        return self._rows.get(oid, {}).get(attr)

    def value(self, oid: str, attr: str) -> Optional[Any]:
        """Return the observed value for (oid, attr), or None if absent."""
        obs = self.get(oid, attr)
        return obs.value if obs is not None else None

    def has(self, oid: str, attr: str) -> bool:
        """True iff (oid, attr) carries an observation."""
        return attr in self._rows.get(oid, {})

    def rows_for(self, oid: str) -> dict[str, Observation]:
        """Return the attr→Observation mapping for one object (empty if none)."""
        return dict(self._rows.get(oid, {}))

    def coverage(self, attr: str) -> Coverage:
        """Compute coverage for *attr* across all indexed objects."""
        by_value: dict[Any, int] = {}
        confs: list[float] = []
        for row in self._rows.values():
            obs = row.get(attr)
            if obs is None:
                continue
            by_value[obs.value] = by_value.get(obs.value, 0) + 1
            confs.append(obs.confidence)
        n = sum(by_value.values())
        mean_conf = (sum(confs) / len(confs)) if confs else 0.0
        return Coverage(attr=attr, n=n, by_value=by_value, mean_conf=mean_conf)

    def attrs_present(self) -> list[str]:
        """Sorted union of attribute names across all indexed rows (data-driven)."""
        names: set[str] = set()
        for row in self._rows.values():
            names.update(row.keys())
        return sorted(names)
