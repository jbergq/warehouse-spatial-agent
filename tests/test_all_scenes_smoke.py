"""All-15-scenes smoke test: the Scene API loads every Staer scene (scene01..scene15)
and its core 2D/3D/relational/nav ops return sensible values.

A hard failure fails the test (no swallow-and-print), covering the gap that no other
test in this suite loads more than scene01/02/05 plus synthetic layouts.
"""
from __future__ import annotations

import math
import os

import pytest

from wsa.scene import Scene

from _scenes import require_scene

DATA_DIR = "data"

# Scenes with no row/gap structure for derive_aisles to find (open floor, no racking
# aisles): confirmed by inspection, not a blanket try/except.
SCENES_WITHOUT_AISLES = {3, 8, 9, 13, 14, 15}


def _first_walk(scene: str) -> str:
    """The first walkthrough available for `scene`, matching Scene.load's own
    auto-discovery so the smoke test pins exactly one (any) walk per scene."""
    wd = os.path.join(DATA_DIR, scene, "walkthroughs")
    return sorted(os.listdir(wd))[0]


@pytest.mark.parametrize("n", range(1, 16))
def test_scene_smoke(n):
    scene = f"scene{n:02d}"
    require_scene(scene)
    s = Scene.load(scene, walks=[_first_walk(scene)])

    assert s.objects().count() > 0, f"{scene}: no objects loaded"

    # structure derivation must not raise, and the named regions must be sensible
    zones = s.zones()
    docks = s.docks()
    blocks = s.blocks()
    aisles = s.aisles()

    assert zones, f"{scene}: expected at least one zone"
    assert docks, f"{scene}: expected at least one dock"
    assert blocks, f"{scene}: expected at least one block"
    if n not in SCENES_WITHOUT_AISLES:
        assert aisles, f"{scene}: expected at least one aisle"

    # stacks: vertical footprint-columns of goods; max height must be finite
    stacks = s.stacks()
    tallest = max((st.height for st in stacks), default=0.0)
    assert math.isfinite(tallest), f"{scene}: non-finite stack height"

    # nav smoke, relative to a real dock: nearest goods + forklift reachability
    dock = docks[0]
    goods = s.objects("box", "crate", "pallet")
    assert goods.exists(), f"{scene}: expected goods (box/crate/pallet)"
    nearest = goods.nearest_to(dock)
    assert nearest is not None

    forklifts = s.objects("forklift")
    assert forklifts.exists(), f"{scene}: expected at least one forklift"
    reachable = forklifts.reachable_from(dock)
    assert 0 <= reachable.count() <= forklifts.count()
