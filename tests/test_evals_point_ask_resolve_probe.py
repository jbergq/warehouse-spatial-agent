"""Probe point_ask_resolve against real scene data, not a mock.

Clean visible objects should resolve exactly to themselves. Occluded objects should
still resolve to the visible occluder rather than returning no candidate.
"""
from __future__ import annotations

from wsa.scene import Scene

from evals.suites import point_ask_resolve as par


def _target(item_id: str) -> str:
    return next(i for i in par.ITEMS if i.id == item_id).target


def test_resolve_is_exact_for_a_cleanly_visible_object():
    scene = Scene.load(par.SCENE, walks=par.WALKS)
    oid = _target("R1")   # forklift, cleanly visible (no occluder above/in front)

    result = par.resolve(scene, oid)

    assert result is not None
    assert result["clicked"] == oid
    assert result["resolved"] == oid
    assert result["exact"] is True
    assert result["fallback"] is False
    assert result["occluded"] is False


def test_resolve_still_returns_a_candidate_for_the_occluded_buried_pallet():
    scene = Scene.load(par.SCENE, walks=par.WALKS)
    oid = _target("ADV2")   # buried pallet base; a load stacked on top occludes the click

    result = par.resolve(scene, oid)

    assert result is not None        # "at least resolves": never a silent None
    assert result["clicked"] == oid
    assert result["resolved"] != oid   # occluded: the click lands on the occluder, not oid
    assert result["exact"] is False
