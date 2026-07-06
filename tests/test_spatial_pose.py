"""Entity pose (up axis = Z): heading / length / width / aligned_with.

Synthetic oracle scenes (no dataset needed) give deterministic headings; the
real scene01 case checks the axis-aligned cluster property.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from wsa import geometry, structs
from wsa.scene.world import World
from wsa.scene import Scene


_CAMERA = structs.Camera(K=np.eye(3, dtype=float), width=640, height=480)
_WALKS: dict[str, structs.Trajectory] = {}
_BOUNDS = (0.0, 0.0, 10.0, 9.0)


def _yaw_quat(theta: float) -> np.ndarray:
    """Hamilton wxyz quaternion for a yaw of theta radians about +Z."""
    return np.array([math.cos(theta / 2), 0.0, 0.0, math.sin(theta / 2)], float)


def _obj(oid, cx, cy, hx, hy, theta=0.0, cls="box") -> structs.Object:
    center = np.array([cx, cy, 0.5], float)
    half = np.array([hx, hy, 0.5], float)
    obb = structs.Obb(center=center, half_sizes=half, quat=_yaw_quat(theta))
    return structs.Object(id=oid, cls=cls, subclass="", obb=obb,
                        aabb_min=center - half, aabb_max=center + half)


def _scene(objects) -> Scene:
    raw = World(objects=objects, camera=_CAMERA, walks=_WALKS, bounds=_BOUNDS)
    return Scene(raw, name="synthetic")


# --------------------------------------------------------------- heading oracle
@pytest.mark.parametrize("deg", [0.0, 30.0, 45.0, 90.0, 135.0, -60.0])
def test_heading_matches_quaternion_oracle(deg):
    theta = math.radians(deg)
    s = _scene([_obj("o1", 5.0, 4.5, 1.0, 0.4, theta)])
    e = s["o1"]
    # Independent oracle: yaw straight from the rotation matrix.
    R = geometry.quat_to_R(_yaw_quat(theta))
    expected = math.atan2(R[1, 0], R[0, 0])
    assert e.heading == pytest.approx(expected, abs=1e-9)
    assert e.heading_deg == pytest.approx(math.degrees(expected), abs=1e-9)


def test_length_ge_width_and_values():
    s = _scene([_obj("o1", 5.0, 4.5, 1.2, 0.4)])
    e = s["o1"]
    assert e.length == pytest.approx(2.4)
    assert e.width == pytest.approx(0.8)
    assert e.length >= e.width


def test_aligned_with_modulo_90():
    # 0°, 90° and 180° headings are all "aligned" for a rectangle (90°-symmetric).
    e0 = _scene([_obj("a", 1, 1, 1.0, 0.4, 0.0)])["a"]
    e90 = _scene([_obj("b", 1, 1, 1.0, 0.4, math.radians(90))])["b"]
    e45 = _scene([_obj("c", 1, 1, 1.0, 0.4, math.radians(45))])["c"]
    e10 = _scene([_obj("d", 1, 1, 1.0, 0.4, math.radians(10))])["d"]
    assert e0.aligned_with(e0)
    assert e0.aligned_with(e90)            # parallel modulo 90
    assert not e0.aligned_with(e45)        # 45° off → not aligned
    assert e0.aligned_with(e10)            # within default 15° tol
    assert not e0.aligned_with(e10, tol_deg=5.0)


def test_no_quaternion_defaults_to_zero():
    s = _scene([_obj("o1", 5.0, 4.5, 1.0, 0.4)])
    s["o1"]._q = None
    assert s["o1"].heading == 0.0
    assert s["o1"].heading_deg == 0.0


# ------------------------------------------------------------------- real scene
def test_scene01_axis_aligned_headings_cluster():
    s = Scene.load("scene01")
    objs = list(s.objects())
    assert objs, "scene01 should have objects"
    # Boxes in scene01 are axis-aligned → headings land on 0/±90/180 (mod 90 ~ 0).
    resid = []
    for e in objs:
        d = abs(e.heading_deg) % 90.0
        resid.append(min(d, 90.0 - d))
    resid = np.array(resid)
    # The vast majority sit on the axis grid (near-square boxes can flip axis).
    assert float(np.median(resid)) < 1.0
    assert (resid < 1.0).mean() > 0.9
    for e in objs:
        assert e.length >= e.width


def test_move_with_heading_rotates_pallet_and_load():
    import numpy as np
    from wsa.scene import Scene
    sc = Scene.load("scene01", walks=["009"])
    p = next(x for x in sc.goods().of_class("pallet").all()
             if x._q is not None and x.load().count() > 0)
    load0 = {g.id: np.array(g.xy) for g in p.load().all()}
    target_deg = (p.heading_deg + 37.0)
    m = sc.move(p, (p.x + 5.0, p.y + 2.0), heading=target_deg)
    mp = m[p.id]
    # pallet faces the requested heading (mod 180, since a rectangle's axis is π-symmetric)
    assert abs(((mp.heading_deg - target_deg + 90) % 180) - 90) < 1e-3
    # load moved WITH the pallet rigidly: each item's distance to the pallet centre is preserved
    for gid, xy0 in load0.items():
        d0 = float(np.linalg.norm(xy0 - p.xy))
        d1 = float(np.linalg.norm(np.array(m[gid].xy) - mp.xy))
        assert abs(d1 - d0) < 1e-6


def test_move_heading_changes_pick_approach_direction():
    from wsa.scene import Scene
    sc = Scene.load("scene01", walks=["009"])
    p = next(x for x in sc.goods().of_class("pallet").all() if x._q is not None)
    d_before = sc[p.id].pick_sides()[0]["dir"]
    d_after = sc.move(p, (p.x, p.y), heading=p.heading_deg + 90)[p.id].pick_sides()[0]["dir"]
    # a 90° turn swaps which axis the short side faces → direction changes materially
    assert abs(d_before[0] - d_after[0]) + abs(d_before[1] - d_after[1]) > 0.5


def test_move_heading_accepts_entity_and_vector():
    from wsa.scene import Scene
    sc = Scene.load("scene01", walks=["009"])
    ps = [x for x in sc.goods().of_class("pallet").all() if x._q is not None]
    p, q = ps[0], ps[1]
    aligned = sc.move(p, (p.x + 6.0, p.y), heading=q)        # copy q's heading
    assert abs(((aligned[p.id].heading_deg - q.heading_deg + 90) % 180) - 90) < 1e-3
    along_x = sc.move(p, (p.x + 6.0, p.y), heading=(1.0, 0.0))  # long axis → +x
    assert abs(((along_x[p.id].heading_deg + 90) % 180) - 90) < 1e-3


def test_move_without_heading_is_unchanged():
    from wsa.scene import Scene
    sc = Scene.load("scene01", walks=["009"])
    p = next(x for x in sc.goods().of_class("pallet").all() if x._q is not None)
    h0 = p.heading_deg
    assert abs(sc.move(p, (p.x + 3.0, p.y))[p.id].heading_deg - h0) < 1e-6


def test_orientation_survives_move_and_pick():
    from wsa.scene import Scene
    sc = Scene.load("scene01", walks=["009"])
    pals = sc.goods().of_class("pallet").all()
    p = next(x for x in pals if x._q is not None)
    h0 = p.heading_deg
    moved = sc.move(p, (p.x + 4.0, p.y))            # translate only; heading unchanged
    assert abs(moved[p.id].heading_deg - h0) < 1e-6
    assert isinstance(sc._quats, list) and len(sc._quats) == len(sc._ids)
    other = next(x for x in pals if x.id != p.id)
    picked = sc.pick(other)                          # pick must keep survivors' headings
    assert abs(picked[p.id].heading_deg - h0) < 1e-6


def test_fits_at_heading_uses_rotated_footprint():
    import numpy as np
    from wsa.scene import Scene
    sc = Scene.load("scene01", walks=["009"])
    p = next(x for x in sc.goods().of_class("pallet").all() if x._q is not None)
    pt = (p.x + 8.0, p.y + 8.0)
    fs = sc.free_space()
    # heading=None keeps today's both-orientation behavior exactly
    assert sc[p.id].fits_at(pt) == fs.clear_at(pt, p.width, p.length)
    # a heading checks the rotated footprint's AABB at THAT orientation ONLY (no transpose)
    L, W = p.length, p.width
    th = np.radians(p.heading_deg + 90)
    w_bb = abs(L * np.cos(th)) + abs(W * np.sin(th))
    h_bb = abs(L * np.sin(th)) + abs(W * np.cos(th))
    assert sc[p.id].fits_at(pt, heading=p.heading_deg + 90) == fs.clear_at(pt, w_bb, h_bb, both=False)


def test_clear_at_both_is_or_of_single_orientations():
    """The `both` flag is exactly the OR of the two 90°-rotated single-orientation checks,
    so a heading-specific (both=False) check is genuinely orientation-discriminating."""
    from wsa.scene import Scene
    sc = Scene.load("scene01", walks=["009"])
    fs = sc.free_space()
    p = next(x for x in sc.goods().of_class("pallet").all() if x._q is not None)
    pt = (p.x + 8.0, p.y + 8.0)
    a, b = 3.2, 0.7                                   # elongated: the two orientations differ in extent
    one = fs.clear_at(pt, a, b, both=False)
    transp = fs.clear_at(pt, b, a, both=False)
    assert fs.clear_at(pt, a, b, both=True) == (one or transp)
