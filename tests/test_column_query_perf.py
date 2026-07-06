"""column_above()/stacked_below() must be fast enough for bulk sweeps.

A "which pallet is most buried" style question naturally maps to one column query
per candidate over thousands of candidates; at python-lambda speed that is minutes
of compute, which starves the agent's whole turn budget. The queries must be
vectorized -- and stay exactly equivalent to the definitional per-entity filter.
"""
import time

import pytest

from wsa.scene import Scene


@pytest.fixture(scope="module")
def scene():
    return Scene.load("scene01", walks=["009"])


def _reference_column_above(e, tol=0.1):
    """The definitional filter, evaluated the slow way."""
    return sorted(o.id for o in e._s.goods()
                  if o.id != e.id and o.overlaps(e) and o.bottom >= e.top - tol)


def _reference_stacked_below(e, tol=0.1):
    return sorted(o.id for o in e._s.goods()
                  if o.id != e.id and o.overlaps(e) and o.top <= e.bottom + tol)


def test_column_above_matches_definitional_filter(scene):
    for e in scene.goods("pallet").all()[:25]:
        assert sorted(e.column_above().ids()) == _reference_column_above(e)


def test_stacked_below_matches_definitional_filter(scene):
    for e in scene.goods("pallet").all()[:25]:
        assert sorted(e.stacked_below().ids()) == _reference_stacked_below(e)


def test_bulk_column_sweep_is_fast(scene):
    pallets = scene.goods("pallet").all()[:200]
    t0 = time.perf_counter()
    for p in pallets:
        p.column_above().count()
    dt = time.perf_counter() - t0
    # 200 queries in well under a second; the lambda implementation takes ~18s.
    assert dt < 2.0, f"200 column_above() calls took {dt:.1f}s -- not vectorized?"
