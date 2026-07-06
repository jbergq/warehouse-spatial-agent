"""Tests for wsa.picking: resolve a frame-pixel click to a scene object.

Synthetic scenes carry the logic (round-trip, occlusion ordering, miss/fallback);
one scene01 anchor confirms the real pose/projection wiring end-to-end.
"""
from __future__ import annotations

import numpy as np
import pytest

from wsa import config, geometry, structs
from wsa.scene import picking
from wsa.scene.world import World
from wsa.scene import Scene

from _scenes import require_scene

# Pinhole + a camera at z=+10 looking straight down -Z (gl): floor objects project
# predictably and depth grows with distance below the camera.
_K = np.array([[200.0, 0.0, 100.0], [0.0, 200.0, 100.0], [0.0, 0.0, 1.0]])
_W = _H = 200
_BOUNDS = (-20.0, -20.0, 20.0, 20.0)
_CX, _CY = 100.0, 100.0   # principal point = where the optical axis (0,0) lands


def _obj(oid, cx, cy, cz=0.5, hx=0.5, hy=0.5, hz=0.5, cls="box") -> structs.Object:
    c = np.array([cx, cy, cz], float)
    h = np.array([hx, hy, hz], float)
    obb = structs.Obb(center=c, half_sizes=h, quat=np.array([1.0, 0.0, 0.0, 0.0], float))
    return structs.Object(id=oid, cls=cls, subclass="", obb=obb,
                        aabb_min=c - h, aabb_max=c + h)


def _scene(objects) -> Scene:
    cam = structs.Camera(K=_K, width=_W, height=_H)
    traj = structs.Trajectory(ts=np.array([0], np.int64),
                            pos=np.array([[0.0, 0.0, 10.0]], float),
                            quat=np.array([[1.0, 0.0, 0.0, 0.0]], float))
    return Scene(World(objects=objects, camera=cam,
                          walks={"w1": traj}, bounds=_BOUNDS))


class TestResolveSynthetic:
    def test_roundtrip_center_resolves(self):
        """Project an object's centre into the frame, click there → it resolves."""
        s = _scene([_obj("a", 0, 0), _obj("b", 5, 4)])
        for oid in ("a", "b"):
            c = s[oid].center
            uv, _ = geometry.project(_K, s._raw.walks["w1"].T_cw(0), c[None], optical="gl")
            res = picking.resolve_click(s, "w1", 0, float(uv[0, 0]), float(uv[0, 1]))
            assert res and res[0]["id"] == oid
            assert res[0]["hull"] is not None and not res[0].get("fallback")

    def test_occlusion_nearer_first(self):
        """Two boxes on the same camera ray → the NEARER one ranks first."""
        s = _scene([_obj("near", 0, 0, cz=3.0), _obj("far", 0, 0, cz=0.5)])
        res = picking.resolve_click(s, "w1", 0, _CX, _CY)
        ids = [r["id"] for r in res]
        assert "near" in ids and "far" in ids
        assert ids[0] == "near"
        assert res[0]["depth"] < res[1]["depth"]

    def test_miss_far_from_geometry(self):
        """A click in an empty corner returns nothing (or a flagged fallback)."""
        s = _scene([_obj("a", 0, 0)])
        res = picking.resolve_click(s, "w1", 0, 1.0, 1.0)   # top-left corner, far off
        assert res == [] or (len(res) == 1 and res[0].get("fallback"))

    def test_fallback_near_miss(self):
        """A click just OUTSIDE an object's box still resolves via the fallback."""
        s = _scene([_obj("a", 0, 0, hx=0.2, hy=0.2)])       # small box at image centre
        c = s["a"].center
        uv, _ = geometry.project(_K, s._raw.walks["w1"].T_cw(0), c[None], optical="gl")
        # nudge ~30 px off the projected centre, outside the tiny box, inside fallback_radius
        res = picking.resolve_click(s, "w1", 0, float(uv[0, 0]) + 30.0, float(uv[0, 1]))
        assert res and res[0]["id"] == "a"
        assert res[0].get("fallback") and res[0]["hull"] is None

    def test_class_filter(self):
        s = _scene([_obj("p", 0, 0, cls="pallet"), _obj("b", 0, 0, cz=3.0, cls="box")])
        res = picking.resolve_click(s, "w1", 0, _CX, _CY, classes=("pallet",))
        assert [r["id"] for r in res] == ["p"]

    def test_excludes_building_shell(self):
        """A huge 'floor' slab under the click is ignored by default (it would
        otherwise pollute every click); a real object beneath it still resolves."""
        s = _scene([_obj("flr", 0, 0, cz=0.0, hx=20, hy=20, hz=0.05, cls="floor"),
                    _obj("box", 0, 0, cz=0.5, cls="box")])
        ids = [r["id"] for r in picking.resolve_click(s, "w1", 0, _CX, _CY)]
        assert "flr" not in ids and "box" in ids
        # opting out of the shell filter brings it back
        ids2 = [r["id"] for r in picking.resolve_click(s, "w1", 0, _CX, _CY, exclude=set())]
        assert "flr" in ids2

    def test_excludes_column_in_front_of_goods(self):
        """A floor-to-ceiling COLUMN in front of a good must not steal the click: its
        thin pillar projects over the goods behind it. The good behind resolves instead."""
        s = _scene([_obj("col", 0, 0, cz=5.0, hx=0.45, hy=0.45, hz=5.0, cls="column"),
                    _obj("crate", 0, 0, cz=0.5, cls="crate")])
        ids = [r["id"] for r in picking.resolve_click(s, "w1", 0, _CX, _CY)]
        assert "col" not in ids and "crate" in ids
        # column class is in the picking shell exclusion (but NOT in costmap EXCLUDE_CLASSES,
        # so it still blocks navigation)
        assert "column" in picking._SHELL and "column" not in config.EXCLUDE_CLASSES


@pytest.fixture(scope="module")
def real_scene():
    # walk 009 sees the demo pallet obj_004240.
    return Scene.load("scene01", walks=["009"])


class TestResolveReal:
    def test_real_click_resolves_object(self, real_scene):
        from wsa.scene import viewsearch as views
        oid = "obj_004240"
        vs = views.best_views(real_scene._raw, oid, k=1)
        assert vs, "obj_004240 should be visible in walk 009"
        walk, frame = vs[0].walk, vs[0].frame
        T_cw = real_scene._raw.walks[walk].T_cw(frame)
        uv, _ = geometry.project(real_scene._raw.camera.K, T_cw,
                                 real_scene[oid].center[None], optical="gl")
        res = picking.resolve_click(real_scene, walk, frame, float(uv[0, 0]), float(uv[0, 1]))
        assert oid in [r["id"] for r in res]


def test_pickable_from_uses_disk_radius_not_full_width():
    require_scene("scene02")
    s = Scene.load("scene02")
    t = s["obj_004793"]
    # As-is both short sides are boxed in.
    assert t.pickable_from(1.0) == []
    # Move ONLY the west neighbour: the west approach opens to ~0.60 m clearance,
    # which a width=1.0 disk (radius 0.5) fits, so the pallet is pickable with one move.
    s1 = s.pick(s["obj_004791"])
    assert s1[t.id].pickable_from(1.0), "disk of width 1.0 should fit the 0.60 m west approach after one move"
