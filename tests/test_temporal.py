"""Temporal layer of the Scene API (v2, additive): immutable, forkable scenes.

`s2 = s.move(obj, to)` / `s.pick(obj)` / `s.place(...)` return a NEW Scene; the
ENTIRE read API (free_space / column_above / route / objects / …) reflects the
new world state. Originals are never mutated.

Oracles (no re-implementation of the code under test):
  - move correctness: independently-computed expected centre + raster free/occupied
    cells from costmap.to_grid.
  - collision-aware sequential placement: the two chosen spots must not overlap as
    w×h rectangles (checked directly).
  - costmap override: a manually-translated object set (mirrors test_costmap).

Synthetic deterministic scenes carry the assertions; scene01 anchors a couple on
real data.
"""
from __future__ import annotations

import numpy as np
import pytest

from wsa import structs
from wsa.scene import costmap
from wsa.scene.world import World
import wsa.scene.scene as sp
from wsa.scene import Scene, Pallet

_CAM = structs.Camera(K=np.eye(3, dtype=float), width=640, height=480)
_BOUNDS = (-20.0, -20.0, 20.0, 20.0)


def _obj(oid, cx, cy, cz=0.5, hx=0.5, hy=0.5, hz=0.5, cls="box") -> structs.Object:
    c = np.array([cx, cy, cz], float)
    h = np.array([hx, hy, hz], float)
    obb = structs.Obb(center=c, half_sizes=h, quat=np.array([1.0, 0.0, 0.0, 0.0], float))
    return structs.Object(id=oid, cls=cls, subclass="", obb=obb,
                        aabb_min=c - h, aabb_max=c + h)


def _scene(objects, bounds=_BOUNDS) -> Scene:
    return Scene(World(objects=objects, camera=_CAM, walks={}, bounds=bounds))


def _stack2():
    """Two-high stack at (0,0): base (z 0-1), top resting on it (z 1-2)."""
    return _scene([
        _obj("base", 0, 0, cz=0.5, hz=0.5),
        _obj("top", 0, 0, cz=1.5 + 0.001, hz=0.5),
        _obj("far", 8, 8, cz=0.5, hz=0.5),       # an unrelated movable spot far away
    ])


# ───────────────────────────────────────────────────────────── immutability ────
class TestImmutability:
    def test_original_unchanged_after_move(self):
        s = _scene([_obj("a", 0, 0), _obj("b", 5, 5)])
        a0 = s["a"]
        s2 = s.move(s["a"], (3.0, 4.0))
        # original scene + entity untouched
        assert s["a"].x == 0 and s["a"].y == 0
        assert a0.x == 0 and a0.y == 0
        assert s._step == 0 and s2._step == 1
        assert s is not s2
        # new scene reflects the move
        assert s2["a"].x == pytest.approx(3.0) and s2["a"].y == pytest.approx(4.0)

    def test_repr_shows_step(self):
        s = _scene([_obj("a", 0, 0)])
        assert "@step" not in repr(s)
        assert "@step1" in repr(s.move(s["a"], (1.0, 1.0)))

    def test_shares_structure_by_reference(self):
        s = _scene([_obj("a", 0, 0), _obj("b", 5, 5)])
        s2 = s.move(s["a"], (1.0, 2.0))
        assert s2._raw is s._raw
        assert s2._root is s
        assert s2._halfs is s._halfs        # half-sizes never change → shared


# ─────────────────────────────────────────────────────────── move correctness ──
class TestMove:
    def test_floor_placement_center_and_z(self):
        s = _scene([_obj("a", 0, 0, hz=0.7)])     # half-height 0.7 → bottom sits on floor
        s2 = s.move(s["a"], (4.0, -3.0))
        e = s2["a"]
        assert (e.x, e.y) == pytest.approx((4.0, -3.0))
        assert e.bottom == pytest.approx(0.0)     # placed on the floor
        assert e.z == pytest.approx(0.7)

    def test_free_space_frees_old_occupies_new(self):
        s = _scene([_obj("a", 0, 0)])
        cm0 = s._costmap
        old_rc = cm0.to_grid(0.0, 0.0)
        s2 = s.move(s["a"], (6.0, 6.0))
        cm2 = s2._costmap
        new_rc = cm2.to_grid(6.0, 6.0)
        # old cell freed in the fork, occupied in the original
        assert cm0.raw[old_rc] > 0
        assert cm2.raw[old_rc] == 0
        # new cell now occupied in the fork, free in the original
        assert cm2.raw[new_rc] > 0
        assert cm0.raw[new_rc] == 0

    def test_stack_on_entity_lands_on_top(self):
        s = _scene([_obj("base", 0, 0, cz=0.5, hz=0.5), _obj("a", 9, 9, hz=0.5)])
        s2 = s.move(s["a"], s["base"])
        e = s2["a"]
        assert (e.x, e.y) == pytest.approx((0.0, 0.0))
        # bottom rests on the base's top (top=1.0), half-height 0.5 → center 1.5
        assert e.bottom == pytest.approx(1.0)
        assert e.z == pytest.approx(1.5)

    def test_object_below_column_above_shrinks(self):
        s = _stack2()
        assert set(s["base"].column_above().ids()) == {"top"}
        # lift the top object away onto the floor far off
        s2 = s.move(s["top"], (8.0, -8.0))
        assert s2["base"].column_above().count() == 0      # base is now clear
        assert s["base"].column_above().count() == 1       # original unchanged

    def test_place_is_move_alias(self):
        assert Scene.place is Scene.move


# ───────────────────────────────────── collision-aware sequential placement ────
class TestSequentialPlacement:
    def test_two_spots_distinct_and_non_overlapping(self):
        # 2-high stack at origin; move the top to spot1, then a fresh free_space
        # placement must avoid spot1 (the moved object now occupies it).
        s = _stack2()
        w = h = 1.0
        clr = 0.3
        spot1 = s.free_space(clearance=clr).place(w, h)
        assert spot1 is not None
        s1 = s.move(s["top"], spot1)
        spot2 = s1.free_space(clearance=clr).place(w, h)
        assert spot2 is not None
        # distinct spots
        assert spot1 != spot2
        # and the two w×h rectangles centred at the spots do NOT overlap
        def _rect(c):
            return (c[0] - w / 2, c[1] - h / 2, c[0] + w / 2, c[1] + h / 2)
        ax0, ay0, ax1, ay1 = _rect(spot1)
        bx0, by0, bx1, by1 = _rect(spot2)
        overlap = ax0 < bx1 and bx0 < ax1 and ay0 < by1 and by0 < ay1
        assert not overlap


# ─────────────────────────────────────────────────────────────────── pick ─────
class TestPick:
    def test_pick_removes_and_frees_footprint(self):
        s = _scene([_obj("a", 0, 0), _obj("b", 6, 6)])
        rc = s._costmap.to_grid(0.0, 0.0)
        s2 = s.pick(s["a"])
        # gone from objects()/goods()
        assert "a" not in s2.objects().ids()
        assert "a" not in s2.goods().ids()
        assert "b" in s2.objects().ids()
        # footprint freed on the fork, still present on the original
        assert s2._costmap.raw[rc] == 0
        assert s._costmap.raw[rc] > 0
        # original still has it
        assert "a" in s.objects().ids()

    def test_pick_by_id_lookup_after_removal_raises(self):
        s = _scene([_obj("a", 0, 0), _obj("b", 6, 6)])
        s2 = s.pick(s["a"])
        with pytest.raises(KeyError):
            _ = s2["a"]


# ────────────────────────────────────────────────────── preconditions raise ────
class TestPreconditions:
    def test_move_carries_load(self):
        # moving a buried item carries the pile resting on it (rigid group), no error
        s = _stack2()
        s2 = s.move(s["base"], (5.0, 5.0))
        assert (s2["base"].x, s2["base"].y) == pytest.approx((5.0, 5.0))
        assert (s2["top"].x, s2["top"].y) == pytest.approx((5.0, 5.0))     # load came along
        assert s2["top"].bottom >= s2["base"].top - 0.1                    # still stacked on base

    def test_pick_carries_load(self):
        # picking a buried item removes it AND its load; an unrelated item stays
        s = _stack2()
        s2 = s.pick(s["base"])
        assert s2.get("base") is None and s2.get("top") is None
        assert s2.get("far") is not None

    def test_top_of_stack_is_movable(self):
        s = _stack2()
        s2 = s.move(s["top"], (7.0, 7.0))      # nothing on top → ok
        assert s2["top"].x == pytest.approx(7.0)


# ─────────────────────────────────────────────────────────────────── diff ─────
class TestDiff:
    def test_lists_moves_with_from_to(self):
        s = _scene([_obj("a", 0, 0), _obj("b", 5, 5)])
        s2 = s.move(s["a"], (3.0, 4.0))
        d = s.diff(s2)
        assert len(d) == 1
        rec = d[0]
        assert rec["id"] == "a"
        assert rec["from"] == pytest.approx((0.0, 0.0))
        assert rec["to"] == pytest.approx((3.0, 4.0))

    def test_vertical_restack_is_a_reported_change(self):
        # A pure-z move (dropping the top of a stack to the floor at the SAME xy) is a
        # real physical change; an xy-only diff would hide it, letting a plan "teleport"
        # a unit through the stack below it without any audit noticing.
        s = _stack2()
        s2 = s.move(s["top"], (0.0, 0.0))     # floor drop, same xy: z-only change
        d = s.diff(s2)
        assert [r["id"] for r in d] == ["top"]

    def test_empty_after_exact_restore(self):
        s = _scene([_obj("a", 0, 0), _obj("b", 5, 5)])
        s2 = s.move(s["a"], (3.0, 4.0))
        s3 = s2.move(s2["a"], (0.0, 0.0))     # move it back exactly
        assert s.diff(s3) == []

    def test_removed_and_restored(self):
        s = _scene([_obj("a", 0, 0), _obj("b", 5, 5)])
        s2 = s.pick(s["a"])
        assert s.diff(s2) == [{"id": "a", "removed": True}]
        assert s2.diff(s) == [{"id": "a", "restored": True}]

    def test_diff_across_roots_raises(self):
        s1 = _scene([_obj("a", 0, 0)])
        s2 = _scene([_obj("a", 0, 0)])
        with pytest.raises(ValueError, match="same root"):
            s1.diff(s2)


# ────────────────────────────────────────────── set algebra across scenes ─────
class TestSetAlgebraGuard:
    def test_union_across_timesteps_raises(self):
        s = _scene([_obj("a", 0, 0), _obj("b", 5, 5)])
        s2 = s.move(s["a"], (1.0, 1.0))
        with pytest.raises(ValueError, match="different timesteps"):
            _ = s.objects() | s2.objects()

    def test_intersect_and_sub_across_timesteps_raise(self):
        s = _scene([_obj("a", 0, 0), _obj("b", 5, 5)])
        s2 = s.move(s["a"], (1.0, 1.0))
        with pytest.raises(ValueError, match="different timesteps"):
            _ = s.objects() & s2.objects()
        with pytest.raises(ValueError, match="different timesteps"):
            _ = s.objects() - s2.objects()

    def test_within_one_scene_set_algebra_still_works(self):
        s = _scene([_obj("a", 0, 0), _obj("b", 5, 5), _obj("c", 9, 9)])
        u = s.objects("box").of_class("box") | s.objects()
        assert u.count() == 3


# ──────────────────────────────────────────────── foreign-entity target rebind ─
class TestForeignTargetRebind:
    def test_route_to_stale_handle_uses_current_pos(self):
        # an object that starts near (0,0); a route's goal is the STALE s0 handle.
        s = _scene([_obj("a", 0, 0)])
        a0 = s["a"]                                  # stale handle (step 0)
        s2 = s.move(s["a"], (10.0, 10.0))
        # querying s2 with the stale handle resolves to s2's CURRENT position.
        assert s2._point(a0) == pytest.approx((10.0, 10.0))
        # distance from origin to the rebound target reflects the new position.
        d = s2._dists(np.array([[0.0, 0.0]]), a0)[0]
        assert d == pytest.approx(np.hypot(10.0, 10.0))

    def test_rebind_to_removed_object_raises(self):
        s = _scene([_obj("a", 0, 0), _obj("b", 6, 6)])
        a0 = s["a"]
        s2 = s.pick(s["a"])
        with pytest.raises(ValueError, match="not present in this scene"):
            _ = s2._point(a0)


# ──────────────────────────────────────────── costmap override oracle (A) ─────
class TestCostmapOverrideOracle:
    def test_override_matches_translated_set(self):
        # mirrors test_costmap: a build with overrides == build of a translated set.
        b = (-5.0, -5.0, 5.0, 5.0)
        obj = _obj("a", 0.0, 0.0)
        moved = _obj("a", 2.0, -1.0)
        new_center = np.array([2.0, -1.0, 0.5])
        got = costmap.build([obj], b, overrides={0: new_center})
        oracle = costmap.build([moved], b)
        np.testing.assert_array_equal(got.raw, oracle.raw)
        np.testing.assert_array_equal(got.grid, oracle.grid)


# ────────────────────────────────────────────────────────── real scene01 ─────
class TestScene01:
    def test_move_reflected_in_reads_and_immutable(self):
        s = Scene.load("scene01")
        # any top-of-stack movable good (nothing stacked on it) keeps the move legal
        movable = next(g for g in s.goods() if g.column_above().count() == 0)
        oid = movable.id
        before = (movable.x, movable.y)
        s2 = s.move(s[oid], (movable.x + 0.05, movable.y + 0.05))
        # original untouched; fork reflects the move; same entity count
        assert (s[oid].x, s[oid].y) == pytest.approx(before)
        assert (s2[oid].x, s2[oid].y) == pytest.approx((before[0] + 0.05, before[1] + 0.05))
        assert s2.objects().count() == s.objects().count()
        d = s.diff(s2)
        assert [r["id"] for r in d] == [oid]      # exactly the one move

    def test_pick_buried_good_carries_load_on_real_scene(self):
        s = Scene.load("scene01")
        buried = next(g for g in s.goods() if g.column_above().count() >= 1)
        load = buried.column_above().count()          # goods resting on it
        before = s.goods().count()
        cur = s.pick(s[buried.id])                   # picks the buried good + its load
        assert buried.id not in cur.goods().ids()
        # the load came with it: exactly load + 1 goods removed from inventory
        assert before - cur.goods().count() == load + 1


# ──────────────────────────────────────────── warehouse profile: Pallet class ──
def _pallet(oid, cx, cy, cz=0.5, hx=1.0, hy=0.5, hz=0.5):
    """Axis-aligned pallet: by default hx>hy so the LONG axis is world-x (length=2)."""
    return _obj(oid, cx, cy, cz=cz, hx=hx, hy=hy, hz=hz, cls="pallet")


class TestPalletClass:
    def test_pallet_is_subclass_and_survives_fork(self):
        s = _scene([_pallet("p", 0, 0), _obj("far", 9, 9)])
        assert isinstance(s["p"], Pallet)
        # forked scene re-wraps via the factory → still a Pallet
        s2 = s.move(s["far"], (-9.0, -9.0))
        assert isinstance(s2["p"], Pallet)
        # non-pallet classes remain core Entity
        assert type(s["far"]) is sp.Entity

    def test_pick_sides_are_short_faces_along_long_axis(self):
        s = _scene([_pallet("p", 0, 0, hx=1.0, hy=0.5)])     # length 2 along x
        sides = s["p"].pick_sides()
        assert len(sides) == 2
        pts = sorted(sd["point"] for sd in sides)
        # faces sit at ±length/2 along the long (x) axis, on the centre line
        assert pts[0] == pytest.approx((-1.0, 0.0))
        assert pts[1] == pytest.approx((1.0, 0.0))
        # outward dirs are opposite unit vectors along the long axis
        dirs = {sd["dir"] for sd in sides}
        assert dirs == {(1.0, 0.0), (-1.0, 0.0)}

    def test_pick_approaches_open_side(self):
        # lone pallet on a wide open floor → both short sides clear (evidence, not a verdict)
        s = _scene([_pallet("p", 0, 0)])
        appr = s["p"].pick_approaches(clearance=1.0)
        assert len(appr) == 2 and appr[0]["clearance"] >= appr[1]["clearance"]  # most-open first
        best = appr[0]
        assert best["clearance"] >= 1.0
        # the approach is offset (clearance) beyond a short face along the long axis
        assert abs(best["point"][0]) == pytest.approx(2.0)   # face at x=±1, +1 clearance
        assert best["point"][1] == pytest.approx(0.0)

    def test_pick_approaches_blocked_on_both_short_sides(self):
        # walls hugging both short faces leave no open floor in front of either
        s = _scene([
            _pallet("p", 0, 0, hx=1.0, hy=0.5),
            _obj("wL", -1.7, 0, hx=0.4, hy=2.0),       # blocks the x<0 approach
            _obj("wR", 1.7, 0, hx=0.4, hy=2.0),        # blocks the x>0 approach
        ])
        assert all(a["clearance"] < 1.0 for a in s["p"].pick_approaches(clearance=1.0))

    def test_pickability_composed_from_evidence(self):
        # the agent composes pickability (unit model): no SEPARATE pallet-load on top
        # (stack_above empty) AND a short side clears the vehicle
        clear = _scene([_pallet("p", 0, 0)])
        p = clear["p"]
        assert not p.stack_above().exists()
        assert any(a["clearance"] >= 1.0 for a in p.pick_approaches(1.0))   # → pickable
        # a pallet's OWN cargo (a box on it) moves with it; still pickable as a unit
        with_cargo = _scene([
            _pallet("base", 0, 0, cz=0.5, hz=0.5),
            _obj("box", 0, 0, cz=1.2, hz=0.2),                              # cargo on the pallet
        ])
        assert with_cargo["base"].load().exists()                          # it has cargo
        assert not with_cargo["base"].stack_above().exists()               # → still pickable as a unit
        # a SEPARATE pallet-load stacked on top DOES block it
        buried = _scene([
            _pallet("base", 0, 0, cz=0.5, hz=0.5),
            _pallet("top", 0, 0, cz=1.5 + 0.001, hz=0.5),
        ])
        assert buried["base"].stack_above().exists()                       # → not pickable until cleared


# ─────────────────────────────────────────────────────────── fork lineage ─────
class TestHistory:
    def test_root_history_empty(self):
        s = _scene([_obj("a", 0, 0)])
        assert s.history() == []

    def test_lineage_records_actions_and_scenes_in_order(self):
        s = _scene([_obj("a", 0, 0), _obj("b", 6, 6)])
        s2 = s.move(s["a"], (5.0, 5.0), note="stage a clear")
        s3 = s2.pick(s2["b"])
        hist = s3.history()                              # list[PlanStep(action, note, scene)]
        assert [ps.action[0] for ps in hist] == ["move", "pick"]
        assert [ps.scene for ps in hist] == [s2, s3]
        # the action payloads carry the object ids
        assert hist[0].action[1] == "a"
        assert hist[1].action == ("pick", "b")
        # the rationale note: agent-supplied for the move, auto-derived for the pick
        assert hist[0].note == "stage a clear"
        assert hist[1].note == "Pick b"
