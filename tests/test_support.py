"""Pallet.support classification + stack_above/column_above (Scene API, additive). No LLM."""
from __future__ import annotations

import numpy as np

from wsa import structs
from wsa.scene.world import World
from wsa.scene import Scene

from _scenes import require_scene

_CAM = structs.Camera(K=np.eye(3, dtype=float), width=640, height=480)
_BOUNDS = (0.0, 0.0, 30.0, 30.0)


def _obj(oid, cx, cy, cz, hz, cls="pallet", hx=0.6, hy=0.4):
    c = np.array([cx, cy, cz], float)
    h = np.array([hx, hy, hz], float)
    obb = structs.Obb(center=c, half_sizes=h, quat=np.array([1.0, 0.0, 0.0, 0.0], float))
    return structs.Object(id=oid, cls=cls, subclass="", obb=obb, aabb_min=c - h, aabb_max=c + h)


def _scene(objs):
    return Scene(World(objects=objs, camera=_CAM, walks={}, bounds=_BOUNDS))


def test_support_floor():
    s = _scene([_obj("p", 5, 5, cz=0.25, hz=0.25)])   # bottom 0, nothing beneath
    assert s["p"].support() == "floor"


def test_support_stacked():
    s = _scene([
        _obj("base", 5, 5, cz=0.25, hz=0.25),   # bottom 0, top 0.5, no load
        _obj("top", 5, 5, cz=0.75, hz=0.25),    # bottom 0.5 == base top -> rests on base
    ])
    assert s["top"].support() == "stacked"
    assert s["top"].resting_on().id == "base"


def test_support_racked():
    s = _scene([
        _obj("floorp", 5, 5, cz=0.25, hz=0.25),                 # top 0.5
        _obj("beam", 5, 5, cz=0.97, hz=0.03, cls="rack"),       # beam top 1.0
        _obj("shelf", 5, 5, cz=1.25, hz=0.25),                  # bottom 1.0 == beam top; 0.5 m air below
    ])
    assert s["shelf"].support() == "racked"          # on the beam, not on floorp (air gap)
    assert s["shelf"]._beam_under().id == "beam"
    assert s["shelf"].resting_on() is None


def test_support_uncertain_beam_and_unit():
    s = _scene([
        _obj("b", 6, 6, cz=0.25, hz=0.25),                      # top 0.5
        _obj("beam", 6, 6, cz=0.47, hz=0.03, cls="rack"),       # beam top 0.5
        _obj("amb", 6, 6, cz=0.75, hz=0.25),                    # bottom 0.5 == both beam top AND b top
    ])
    assert s["amb"].support() == "uncertain"


def test_stack_above_is_contact_chain():
    s = _scene([
        _obj("base", 5, 5, cz=0.25, hz=0.25),
        _obj("m", 5, 5, cz=0.75, hz=0.25),
        _obj("t", 5, 5, cz=1.25, hz=0.25),
    ])
    assert s["base"].stack_above().ids() == ["m", "t"]     # both rest up the chain


def test_stack_above_empty_for_racked_floor_pallet():
    # floor pallet under a rack: shelf pallet above sits on a beam with air below -> NOT on floorp
    s = _scene([
        _obj("floorp", 5, 5, cz=0.25, hz=0.25),                 # top 0.5
        _obj("beam", 5, 5, cz=0.97, hz=0.03, cls="rack"),       # beam top 1.0
        _obj("shelf", 5, 5, cz=1.25, hz=0.25),                  # bottom 1.0, 0.5 m air below
    ])
    assert s["floorp"].stack_above().count() == 0
    assert s["shelf"].stack_above().count() == 0


def test_column_above_is_positional():
    # column_above counts the shelf pallet (positionally above) even though nothing rests on floorp
    s = _scene([
        _obj("floorp", 5, 5, cz=0.25, hz=0.25),
        _obj("beam", 5, 5, cz=0.97, hz=0.03, cls="rack"),
        _obj("shelf", 5, 5, cz=1.25, hz=0.25),
    ])
    assert s["floorp"].column_above().ids() == ["shelf"]        # rack is not a "good", excluded


# ── real-scene contract guards (the plan's "one real-scene validation") ──────────────
def test_support_real_racked_pallet():
    """A bottom-of-rack pallet in a beam-modelled rack (scene05) is 'racked' with an EMPTY
    stack_above (nothing genuinely rests on it), even though its shelf neighbours sit
    positionally above it; this is the retrieval bug the feature guards against."""
    require_scene("scene05")
    s = Scene.load("scene05")
    t = s["obj_007569"]
    assert t.support() == "racked"
    assert t.stack_above().count() == 0                          # nothing to relocate; pull directly
    assert t.column_above().of_class("pallet").count() > 0       # shelf neighbours ARE positionally above


def test_support_real_floor_stack():
    """A genuine floor-storage stack (scene01, no racks) is a real contact chain."""
    s = Scene.load("scene01")
    t = s["obj_005173"]
    assert t.support() == "floor"                                # the base sits on the ground
    assert t.stack_above().count() == 1                          # one pallet-unit genuinely rests on it
