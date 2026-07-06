"""TDD tests for wsa.attributes: the provenance/attribute model (Layer A1).

All synthetic; this module imports nothing from other wsa modules, so it is
unit-testable in complete isolation (no Scene required).

Covers:
  - Observation round-trip (to_json/from_json) for the NEW nested shape.
  - AttributeIndex parses the OLD flat row → synthesized fragile/damaged
    Observations sharing the row confidence (observed_by/at None).
  - AttributeIndex parses the NEW nested shape.
  - AttributeIndex ignores `_`-prefixed keys (e.g. _meta).
  - coverage() n / by_value / mean_conf correct.
  - attrs_present() reflects the data (not a hardcode).
  - REGISTRY has fragile + damaged.
"""
from __future__ import annotations

from wsa.scene.attributes import (
    REGISTRY,
    AttributeIndex,
    AttrSpec,
    Observation,
    Source,
)


# --------------------------------------------------------- Observation -------


class TestObservation:
    def test_round_trip_nested_shape(self):
        obs = Observation(
            value="yes",
            source=Source.PERCEPTION,
            confidence=0.78,
            observed_by="walk_007/frame 3671",
            observed_at=123456,
        )
        d = obs.to_json()
        assert d == {
            "value": "yes",
            "source": "perception",
            "confidence": 0.78,
            "observed_by": "walk_007/frame 3671",
            "observed_at": 123456,
        }
        back = Observation.from_json(d)
        assert back == obs

    def test_from_json_defaults(self):
        obs = Observation.from_json({"value": "no"})
        assert obs.value == "no"
        assert obs.source is Source.PERCEPTION
        assert obs.confidence == 1.0
        assert obs.observed_by is None
        assert obs.observed_at is None

    def test_source_enum_serializes_as_string_value(self):
        # str-Enum: members ARE strings so equality with the raw value holds.
        assert Source.PERCEPTION == "perception"
        assert Source.DERIVED.value == "derived"
        assert Source.OPERATIONAL.value == "operational"


# ----------------------------------------------------------- AttrSpec --------


class TestRegistry:
    def test_registry_has_fragile_and_damaged(self):
        assert "fragile" in REGISTRY
        assert "damaged" in REGISTRY

    def test_registry_entries_are_perception_filterable(self):
        for name in ("fragile", "damaged"):
            spec = REGISTRY[name]
            assert isinstance(spec, AttrSpec)
            assert spec.source is Source.PERCEPTION
            assert spec.filterable is True
            assert spec.values == ("yes", "no", "unknown")


# ------------------------------------------------- AttributeIndex (flat) -----


class TestAttributeIndexOldFlat:
    """The OLD flat shape must still load (back-compat)."""

    FLAT = {
        "obj_a": {"fragile": "yes", "damaged": "no", "confidence": 0.78},
        "obj_b": {"fragile": "no", "damaged": "yes", "confidence": 0.87},
    }

    def test_flat_row_synthesizes_per_attribute_observations(self):
        idx = AttributeIndex(self.FLAT)
        frag = idx.get("obj_a", "fragile")
        dmg = idx.get("obj_a", "damaged")
        assert frag is not None and dmg is not None
        assert frag.value == "yes"
        assert dmg.value == "no"

    def test_flat_row_shares_confidence_across_attributes(self):
        idx = AttributeIndex(self.FLAT)
        assert idx.get("obj_a", "fragile").confidence == 0.78
        assert idx.get("obj_a", "damaged").confidence == 0.78

    def test_flat_row_provenance_is_none(self):
        idx = AttributeIndex(self.FLAT)
        frag = idx.get("obj_a", "fragile")
        assert frag.observed_by is None
        assert frag.observed_at is None
        assert frag.source is Source.PERCEPTION

    def test_confidence_key_not_treated_as_attribute(self):
        idx = AttributeIndex(self.FLAT)
        assert idx.has("obj_a", "confidence") is False
        assert "confidence" not in idx.attrs_present()

    def test_value_helper(self):
        idx = AttributeIndex(self.FLAT)
        assert idx.value("obj_a", "fragile") == "yes"
        assert idx.value("obj_b", "fragile") == "no"
        assert idx.value("missing", "fragile") is None


# ----------------------------------------------- AttributeIndex (nested) -----


class TestAttributeIndexNested:
    """The NEW nested shape (per-attribute Observation dicts)."""

    NESTED = {
        "obj_a": {
            "fragile": {
                "value": "yes",
                "source": "perception",
                "confidence": 0.78,
                "observed_by": "walk_007/frame 3671",
                "observed_at": 3671,
            },
            "damaged": {
                "value": "no",
                "source": "perception",
                "confidence": 0.78,
                "observed_by": "walk_007/frame 3671",
                "observed_at": 3671,
            },
        },
    }

    def test_nested_round_trip(self):
        idx = AttributeIndex(self.NESTED)
        frag = idx.get("obj_a", "fragile")
        assert frag.value == "yes"
        assert frag.confidence == 0.78
        assert frag.observed_by == "walk_007/frame 3671"
        assert frag.observed_at == 3671
        assert frag.source is Source.PERCEPTION

    def test_has(self):
        idx = AttributeIndex(self.NESTED)
        assert idx.has("obj_a", "fragile") is True
        assert idx.has("obj_a", "missing") is False
        assert idx.has("missing", "fragile") is False


# -------------------------------------------------- _meta / coverage ---------


class TestAttributeIndexMetaIgnored:
    def test_ignores_underscore_prefixed_keys(self):
        raw = {
            "_meta": {"selection": {"cls": "pallet"}, "candidates": 42},
            "obj_a": {"fragile": "yes", "confidence": 0.9},
        }
        idx = AttributeIndex(raw)
        assert idx.has("_meta", "selection") is False
        assert "_meta" not in idx.attrs_present()
        assert idx.value("obj_a", "fragile") == "yes"


class TestCoverage:
    RAW = {
        "obj_a": {"fragile": "yes", "damaged": "no", "confidence": 0.8},
        "obj_b": {"fragile": "yes", "damaged": "yes", "confidence": 0.6},
        "obj_c": {"fragile": "no", "damaged": "no", "confidence": 1.0},
    }

    def test_coverage_n(self):
        idx = AttributeIndex(self.RAW)
        cov = idx.coverage("fragile")
        assert cov.attr == "fragile"
        assert cov.n == 3

    def test_coverage_by_value(self):
        idx = AttributeIndex(self.RAW)
        cov = idx.coverage("fragile")
        assert cov.by_value == {"yes": 2, "no": 1}

    def test_coverage_mean_conf(self):
        idx = AttributeIndex(self.RAW)
        cov = idx.coverage("fragile")
        # (0.8 + 0.6 + 1.0) / 3
        assert abs(cov.mean_conf - 0.8) < 1e-9

    def test_coverage_absent_attr(self):
        idx = AttributeIndex(self.RAW)
        cov = idx.coverage("nonexistent")
        assert cov.n == 0
        assert cov.by_value == {}
        assert cov.mean_conf == 0.0


class TestAttrsPresent:
    def test_attrs_present_reflects_data_not_hardcode(self):
        # Only `fragile` appears; `damaged` must NOT be reported.
        raw = {"obj_a": {"fragile": "yes", "confidence": 0.9}}
        idx = AttributeIndex(raw)
        assert idx.attrs_present() == ["fragile"]

    def test_attrs_present_union_sorted(self):
        raw = {
            "obj_a": {"fragile": "yes", "confidence": 0.9},
            "obj_b": {"damaged": "no", "confidence": 0.9},
        }
        idx = AttributeIndex(raw)
        assert idx.attrs_present() == ["damaged", "fragile"]

    def test_empty_index(self):
        idx = AttributeIndex({})
        assert idx.attrs_present() == []
        assert idx.coverage("fragile").n == 0
