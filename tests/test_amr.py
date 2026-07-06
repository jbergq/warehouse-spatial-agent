"""scene.amr: the lightweight AMR value the plan carries (position + disk width + onboard view)."""
from __future__ import annotations

import numpy as np

from wsa import config, structs
from wsa.scene import Scene
from wsa.scene.world import World

_CAM = structs.Camera(K=np.eye(3, dtype=float), width=64, height=48)
_BOUNDS = (-2.0, -2.0, 22.0, 22.0)


def _obj(oid, cx, cy):
    c = np.array([cx, cy, 0.5], float)
    h = np.array([0.4, 0.6, 0.5], float)
    obb = structs.Obb(center=c, half_sizes=h, quat=np.array([1.0, 0.0, 0.0, 0.0], float))
    return structs.Object(id=oid, cls="pallet", subclass="", obb=obb,
                          aabb_min=c - h, aabb_max=c + h)


def _scene():
    w = World(objects=[_obj("p_a", 8.0, 10.0), _obj("p_b", 12.0, 10.0)],
              camera=_CAM, walks={}, bounds=_BOUNDS)
    w.docks = [structs.Dock(name="dock_1", position=(10.0, 0.0))]
    return Scene(w)


def test_fresh_scene_has_no_amr():
    assert _scene().amr is None


def test_starting_at_sets_pos_width_radius():
    s = _scene().starting_at((10.0, 20.0))
    assert s.amr is not None
    assert s.amr.pos == (10.0, 20.0)
    assert s.amr.width == config.ROBOT_RADIUS_M * 2.0
    assert s.amr.radius == config.ROBOT_RADIUS_M


def test_starting_at_accepts_explicit_width_and_view():
    sentinel = object()
    s = _scene().starting_at((1.0, 2.0), width=1.5, view=sentinel)
    assert s.amr.width == 1.5
    assert s.amr.view is sentinel


def test_fork_preserves_amr():
    s = _scene().starting_at((10.0, 20.0))
    forked = s.move(s["p_a"], (6.0, 14.0)).pick(s["p_b"])
    assert forked.amr == s.amr           # amr survives move + pick (fork propagation)
    assert forked.amr.pos == (10.0, 20.0)


def test_starting_at_inherits_width_and_view_when_omitted():
    s = _scene().starting_at((1.0, 2.0), width=1.5, view="cam")
    s2 = s.starting_at((5.0, 6.0))       # reposition only
    assert s2.amr.pos == (5.0, 6.0)
    assert s2.amr.width == 1.5 and s2.amr.view == "cam"


def test_starting_at_accepts_an_entity_as_pos():
    s = _scene()
    s2 = s.starting_at(s["p_a"])         # an Entity reduces to its (x, y)
    assert s2.amr.pos == (8.0, 10.0)


def test_amr_xy_aliases_pos():
    # scene.amr.xy mirrors Entity.xy, so reading a position works the same for the AMR.
    s = _scene().starting_at((3.0, 4.0))
    assert s.amr.xy == s.amr.pos == (3.0, 4.0)
