"""scene.plan_routes: the picking vehicle's chained drive across a plan.

Three layers of oracle, no re-implementation of the code under test:
  - a synthetic open-floor scene checks the STRUCTURE (two legs per plan step,
    each leg's realized length >= its straight-line distance, the cursor advancing
    along the carry legs, the dock-nearest-target start default);
  - constructed legs with a tiny fake Route check the DETECTION logic in isolation
    (total_length_m is inf-aware, blocked() vs self_blocked() by detour + reachability);
  - the real scene02 retrieval (data-guarded) checks the whole pipeline end to end,
    asserting a deliberately-suboptimal plan self-blocks.
"""
from __future__ import annotations

import math
import os

import numpy as np
import pytest

from wsa import structs
from wsa.scene import Scene
from wsa.scene.planroutes import PlanRoutes, RouteLeg
from wsa.scene.world import World

_CAM = structs.Camera(K=np.eye(3, dtype=float), width=64, height=48)
_BOUNDS = (-2.0, -2.0, 22.0, 22.0)


def _obj(oid, cx, cy, cz=0.5, hx=0.4, hy=0.6, hz=0.5, cls="pallet") -> structs.Object:
    c = np.array([cx, cy, cz], float)
    h = np.array([hx, hy, hz], float)
    obb = structs.Obb(center=c, half_sizes=h, quat=np.array([1.0, 0.0, 0.0, 0.0], float))
    return structs.Object(id=oid, cls=cls, subclass="", obb=obb,
                          aabb_min=c - h, aabb_max=c + h)


def _scene(objects) -> Scene:
    # World derives docks from geometry; pin an explicit dock south of the goods so the
    # "nearest dock to target" default is deterministic.
    w = World(objects=objects, camera=_CAM, walks={}, bounds=_BOUNDS)
    w.docks = [structs.Dock(name="dock_1", position=(10.0, 0.0))]
    return Scene(w)


# ── structure: legs, lengths, cursor ──────────────────────────────────────────
def test_plan_routes_two_legs_per_step_and_lengths():
    # Two pallets in the open; move one aside, pick the other.
    s = _scene([_obj("p_a", 8.0, 10.0), _obj("p_b", 12.0, 10.0)])
    plan = s.move(s["p_a"], (6.0, 14.0), note="stage aside")
    plan = plan.pick(plan["p_b"], note="pick target")

    pr = plan.plan_routes()
    assert len(pr) == 3                                   # move -> 2 legs, pick -> 1 (no dock carry)
    kinds = [(leg.action, leg.kind) for leg in pr.legs]
    assert kinds == [("move", "approach"), ("move", "carry"), ("pick", "approach")]

    # Every leg routes here (open floor), and a path is never shorter than the straight line.
    for leg in pr.legs:
        assert leg.ok
        assert leg.length_m >= leg.straight_m - 1e-6
        assert len(leg.waypoints) >= 1

    # total_length_m is the sum of the leg lengths; drivable == total when all legs route.
    assert abs(pr.total_length_m - sum(leg.length_m for leg in pr.legs)) < 1e-6
    assert abs(pr.drivable_length_m - pr.total_length_m) < 1e-6
    assert pr.ok and pr.blocked() == []

    # Cursor advances: one recorded position per step. After the CARRY the AMR rests just BEHIND
    # the load it dropped (offset back along the carry route, never on top of the load); after the
    # pick it stands at the target's approach (the pick has no carry leg).
    assert len(pr.cursors) == 2
    move_carry, pick_approach = pr.legs[1], pr.legs[2]
    drop = tuple(float(v) for v in move_carry.waypoints[-1])          # where the load ends up
    rest = pr.cursor_at(0)
    assert not np.allclose(rest, drop)                               # AMR does NOT park on the load
    assert any(np.allclose(rest, w, atol=1e-6) for w in move_carry.waypoints)  # a point on the carry
    end1 = tuple(float(v) for v in pick_approach.waypoints[-1])
    assert np.allclose(pr.cursor_at(1), end1, atol=1e-6)


def test_plan_routes_start_defaults_to_dock_near_target():
    s = _scene([_obj("p_a", 8.0, 10.0), _obj("p_b", 12.0, 10.0)])
    plan = s.move(s["p_a"], (6.0, 14.0)).pick(s["p_b"])
    pr = plan.plan_routes()
    # Default start = the dock nearest the PICK target; the first leg starts there.
    dock = s.region("dock_1").center
    assert np.allclose(pr.start, (float(dock[0]), float(dock[1])), atol=1.0)

    # An explicit start overrides the default.
    pr2 = plan.plan_routes(start=(0.0, 20.0))
    assert np.allclose(pr2.start, (0.0, 20.0), atol=1.0)


def test_plan_routes_empty_history_is_empty():
    s = _scene([_obj("p_a", 8.0, 10.0)])
    pr = s.plan_routes()               # root scene: no steps
    assert len(pr) == 0
    assert pr.total_length_m == 0.0
    assert pr.ok and pr.self_blocked() == []


# ── detection logic in isolation (constructed legs) ───────────────────────────
class _FakeRoute:
    """Minimal stand-in for scene.Route: what RouteLeg reads off it."""
    def __init__(self, ok, length_m):
        self.ok = ok
        self.length_m = length_m if ok else float("inf")
        self.waypoints = np.zeros((0, 2), float)


def _leg(step, start, goal, ok, length, self_detour_m=0.0, self_ratio=1.0):
    return RouteLeg(step, "approach", "move", "x", start, goal, _FakeRoute(ok, length),
                    self_detour_m=self_detour_m, self_ratio=self_ratio)


def test_plan_routes_detection_logic():
    # detour (path / straight line) is still exposed as a hint, but self_blocked now keys
    # off the reference-world self-inflicted detour (self_detour_m AND self_ratio).
    clear = _leg(0, (0.0, 0.0), (0.0, 10.0), ok=True, length=10.0)     # nothing self-inflicted
    detoured = _leg(1, (0.0, 0.0), (0.0, 10.0), ok=True, length=40.0,  # driven well around
                    self_detour_m=30.0, self_ratio=4.0)                #   the plan's own drops
    dead = _leg(2, (0.0, 0.0), (0.0, 10.0), ok=False, length=0.0)      # unreachable
    pr = PlanRoutes([clear, detoured, dead], start=(0.0, 0.0),
                    cursors=[(0.0, 0.0), (0.0, 0.0), (0.0, 0.0)])

    assert clear.detour == pytest.approx(1.0)
    assert detoured.detour == pytest.approx(4.0)
    assert dead.detour == float("inf")

    assert pr.total_length_m == float("inf")              # any unreachable leg -> inf total
    assert pr.drivable_length_m == pytest.approx(50.0)    # finite sum of the ok legs
    assert not pr.ok
    assert pr.blocked() == [dead]                          # only the leg that didn't route
    assert pr.self_blocked() == [detoured, dead]           # self-inflicted OR unreachable
    assert pr.self_blocked(min_added_m=50.0) == [dead]     # raise the metres bar -> only unreachable
    assert pr.self_blocked(min_ratio=10.0) == [dead]       # raise the ratio bar -> only unreachable


# ── end-to-end on the real deliverable case ───────────────────────────────────
@pytest.mark.skipif(not os.path.isdir("data/scene02"), reason="needs scene02 data")
def test_plan_routes_scene02_suboptimal_plan_self_blocks():
    # A deliberately-clumsy 3-blocker retrieval, kept VALID (park the target with a move, restore the
    # blockers, re-pick LAST, since a pick is terminal). It drives around its own staging, so the
    # detour-based self-block signal must fire on at least one leg.
    scene = Scene.load("scene02")
    s = scene.move(scene["obj_004791"], (41.3, 58.9))
    s = s.move(s["obj_004790"], (43.2, 58.9))
    s = s.move(s["obj_004789"], (40.6, 54.6))
    s = s.move(s["obj_004793"], (38.0, 60.0))             # park the target on open floor (a move)
    s = s.move(s["obj_004789"], (40.0, 56.3))
    s = s.move(s["obj_004790"], (41.25, 56.3))
    s = s.move(s["obj_004791"], (41.25, 57.4))
    s = s.pick(s["obj_004793"])                           # re-pick the target LAST (nothing follows)

    pr = s.plan_routes(width=1.0)
    assert pr.start[1] < 5.0                                # cursor starts at a south dock (no amr set)
    assert pr.self_blocked(), "the suboptimal scene02 plan should self-block"


# ── Task 2: hardened derivation + reference-world self-block ───────────────────
@pytest.mark.skipif(not os.path.isdir("data/scene02"), reason="needs scene02 data")
def test_reference_world_detour_flags_self_block_not_dock_haul():
    s = Scene.load("scene02")
    t = s["obj_004793"]
    # Reconstruct the suboptimal 3-relocate plan (stages that box each other in).
    plan = s.move(s["obj_004791"], (41.3, 58.9))
    plan = plan.move(plan["obj_004790"], (43.2, 58.9))
    plan = plan.move(plan["obj_004789"], (40.6, 54.6))
    plan = plan.pick(plan[t.id])
    pr = plan.plan_routes(start="dock_2", width=1.0)
    blocked = pr.self_blocked()
    assert any(leg.kind == "approach" for leg in blocked), "expected a self-blocked approach leg"
    assert all(leg.self_detour_m > 0 for leg in blocked)
    dock_carry = max(pr.legs, key=lambda leg: leg.length_m)
    assert dock_carry not in blocked, "the legitimate dock haul must not be flagged"


@pytest.mark.skipif(not os.path.isdir("data/scene02"), reason="needs scene02 data")
def test_reference_excludes_the_legs_own_target_load():
    # A restore approach drives to a STAGED unit; the reference must NOT remove that unit (only the
    # OTHER staged drops), else the baseline routes to an empty spot and the leg is falsely flagged.
    from wsa.scene.planroutes import _self_inflicted, STRAIGHT_PREFILTER

    s = Scene.load("scene02")
    # End-to-end: the restore approach must not be flagged self-blocked. VALID shape (park the target
    # with a move, restore the blocker, re-pick LAST, since a pick is terminal).
    plan = s.move(s["obj_004791"], (41.3, 58.9))          # stage the only blocker
    plan = plan.move(plan["obj_004793"], (38.0, 60.0))    # park the target (a move)
    plan = plan.move(plan["obj_004791"], (41.25, 57.40))  # restore the blocker to its slot
    plan = plan.pick(plan["obj_004793"])                  # re-pick the target LAST
    pr = plan.plan_routes(start="dock_2", width=1.0)
    restore_appr = [leg for leg in pr.legs if leg.kind == "approach" and leg.load_id == "obj_004791"][-1]
    assert restore_appr.self_detour_m < 5.0, restore_appr.self_detour_m
    assert restore_appr not in pr.self_blocked()

    # Discriminating probe: build a state where obj_004791 is staged, then drive a leg straight TO
    # it, pushed PAST the straight-line prefilter so the reference-world routing actually runs. With
    # the own-load exclusion, obj_004791 stays in the baseline and the leg is not self-inflated;
    # WITHOUT it (control: a different own_load_id) the baseline is routed to the now-empty spot and
    # reports a positive detour. The two MUST differ, which fails if the exclusion line is removed.
    state = s.move(s["obj_004791"], (41.3, 58.9)).pick(s["obj_004793"])   # 791 staged, target gone
    start, goal = (42.5, 50.0), (41.3, 58.9)              # a leg that drives to the staged 791
    actual = state.route(start, goal, width=1.0).length_m
    straight = actual / (STRAIGHT_PREFILTER + 1.0)        # force actual > prefilter * straight
    excluded, _ = _self_inflicted(state, start, goal, actual, straight,
                                  {"obj_004791"}, "obj_004791", 1.0)      # own load EXCLUDED
    control, _ = _self_inflicted(state, start, goal, actual, straight,
                                 {"obj_004791"}, "some_other_id", 1.0)    # own load NOT excluded
    assert excluded == pytest.approx(0.0, abs=1e-6), excluded   # baseline keeps the leg's own target
    assert control > 1.0, control                               # removing it falsely inflates detour
    assert control - excluded > 1.0                             # the exclusion is what makes the gap


@pytest.mark.skipif(not os.path.isdir("data/scene02"), reason="needs scene02 data")
def test_unreachable_legs_degrade_gracefully():
    s = Scene.load("scene02")
    plan = s.move(s["obj_004791"], (41.3, 58.9)).pick(s["obj_004793"])
    pr = plan.plan_routes(start="dock_2", width=50.0)     # no aisle admits a 50 m-wide vehicle
    assert not pr.ok
    assert pr.blocked()                                   # some legs unreachable, no crash
    assert pr.total_length_m == float("inf")
    assert pr.self_blocked()                              # unreachable legs count as self-blocked


@pytest.mark.skipif(not os.path.isdir("data/scene01"), reason="needs scene01 data")
def test_stacked_pallet_approach_targets_the_stack_front():
    s = Scene.load("scene01")
    t = s["obj_005848"]
    top = t.stack_above().sorted(lambda e: e.z, desc=True).first()   # top pallet of the stack
    plan = s.move(top, s.free_space().place(top.width, top.length))
    pr = plan.plan_routes(width=1.0)
    appr = next(leg for leg in pr.legs if leg.kind == "approach" and leg.load_id == top.id)
    assert appr.ok
    assert math.dist(appr.goal, (top.x, top.y)) < 2.5     # approaches the floor in front of the stack


# ── AMR-anchored journey (ego start, no dock carry) ───────────────────────────
def test_amr_is_the_default_start():
    s = _scene([_obj("p_a", 8.0, 10.0), _obj("p_b", 12.0, 10.0)]).starting_at((3.0, 3.0))
    pr = s.pick(s["p_b"]).plan_routes()
    assert pr.start == (3.0, 3.0)                     # journey starts at the AMR, not a dock
    assert pr.cursor_at(-1) == (3.0, 3.0)


def test_pick_has_no_carry_leg_and_ends_at_the_pick():
    s = _scene([_obj("p_b", 12.0, 10.0)]).starting_at((3.0, 3.0))
    pr = s.pick(s["p_b"]).plan_routes()
    assert [(leg.action, leg.kind) for leg in pr.legs] == [("pick", "approach")]  # one leg, no carry
    # cursor ends near the target's pick approach, NOT at a dock (dock_1 is at y=0)
    assert pr.cursor_at(0)[1] > 3.0                   # up near the pallet, not down at the dock


def test_explicit_start_overrides_the_amr():
    s = _scene([_obj("p_b", 12.0, 10.0)]).starting_at((3.0, 3.0))
    pr = s.pick(s["p_b"]).plan_routes(start=(1.0, 1.0))
    assert pr.start == (1.0, 1.0)


def test_no_amr_falls_back_to_nearest_dock():
    s = _scene([_obj("p_b", 12.0, 10.0)])            # no starting_at -> amr is None
    pr = s.pick(s["p_b"]).plan_routes()
    assert pr.start == (10.0, 0.0)                    # dock_1, unchanged legacy behaviour


@pytest.mark.skipif(not os.path.isdir("data/scene01"), reason="needs scene01 data")
def test_approach_goal_fits_the_disk_then_falls_back_to_centre():
    # Guards the `clearance >= width/2` fit-filter in _approach_goal: aim at a short side the disk
    # can ACTUALLY use, and fall back to the load centre when NEITHER side fits (matches the
    # docstring). Isolate a pallet on open floor so only its own geometry decides the fit.
    from wsa.scene.planroutes import _approach_goal

    s = Scene.load("scene01")
    top = s["obj_005848"].stack_above().sorted(lambda e: e.z, desc=True).first()
    moved = s.move(top, s.free_space().place(top.width, top.length))[top.id]
    open_side = max(a["clearance"] for a in moved.pick_approaches(1.0))
    assert open_side > 0.0, "need a pallet with at least one usable short side for this test"

    narrow = _approach_goal(moved, open_side, 1.0)          # need = open_side/2 < clearance -> a side fits
    wide = _approach_goal(moved, 4.0 * open_side, 1.0)      # need = 2*open_side > clearance -> NO side fits
    d_narrow = math.dist(narrow, (moved.x, moved.y))
    d_wide = math.dist(wide, (moved.x, moved.y))
    # A fitting disk stands OFF to a short side (about length/2 + reach from the centre); when no
    # side fits it falls back TO the centre. Deleting the clearance>=width/2 filter would return the
    # most-open side in BOTH regimes, so d_wide would jump to the side distance and this fails.
    assert d_narrow > 1.0, d_narrow                         # a real short-side stand-off, not the centre
    assert d_wide < 0.2, d_wide                             # centre fallback when nothing fits
    assert d_narrow - d_wide > 1.0                          # the fit-filter genuinely changed the goal


# ── the self-block metric must not skip a SHORT-intended leg that balloons ─────
def test_self_inflicted_flags_short_leg_that_balloons_around_a_staged_load():
    # The WORST self-block is a leg whose STRAIGHT-LINE distance is short but whose ACTUAL route
    # loops far around a staged load (a 1.6 m approach that becomes 48 m, as seen live). The metric
    # must flag it; a pre-filter that skipped legs by straight-line distance missed exactly this.
    from wsa.scene.planroutes import _self_inflicted, MIN_GAP_M
    wall = _obj("wall", 12.0, 10.0, hx=8.0, hy=0.2)          # a long wall to detour around
    s = _scene([wall])
    start, goal, width = (12.0, 10.9), (12.0, 9.1), 0.8      # 1.8 m apart, on opposite sides
    straight = math.hypot(goal[0] - start[0], goal[1] - start[1])
    actual = s.route(start, goal, width=width).length_m      # loops around the wall (~18 m)
    assert straight < MIN_GAP_M and actual > 10.0            # the exact shape of the missed case
    detour, ratio = _self_inflicted(s, start, goal, actual, straight,
                                    {"wall"}, "some_other_target", width)
    assert detour > 5.0, detour                              # would clear self_blocked's 5 m gate
    assert ratio > 1.4, ratio                                # ... and its 1.4x ratio gate


# ── after a carry the AMR rests BEHIND the load it dropped, never on top of it ─
def test_amr_rests_off_the_load_it_drops():
    # A forklift deposits its load ahead and reverses; it never parks on top of it. So the cursor
    # after a carry is offset behind the drop, on the approach side, not co-located with the load.
    s = _scene([_obj("p_a", 8.0, 10.0), _obj("p_b", 12.0, 10.0)]).starting_at((5.0, 10.0))
    drop = (8.0, 14.0)
    pr = s.move(s["p_a"], drop).pick(s["p_b"]).plan_routes()
    rest = pr.cursor_at(0)                                   # AMR position after the move
    assert math.hypot(rest[0] - drop[0], rest[1] - drop[1]) > 0.3   # offset off the drop, not on it


@pytest.mark.skipif(not os.path.isdir("data/scene02"), reason="needs scene02 data")
def test_restore_carry_not_blocked_by_the_load_it_carries():
    # A carried load is on the AMR, so it must not obstruct its OWN carry. Restoring a staged unit
    # used to detour around the unit's own footprint (~47 m); the carry routes on a load-removed
    # state so the load cannot block its own path.
    scene = Scene.load("scene02")
    w = scene["obj_004791"]
    home = (w.x, w.y)
    staged = scene.move(w, (42.2, 58.9), heading=w.heading_deg)
    plan = staged.move(staged[w.id], home, heading=w.heading_deg)    # restore obj_004791 to its slot
    pr = plan.plan_routes(start=(40.0, 57.0))
    restore_carry = [leg for leg in pr.legs if leg.step == 1 and leg.kind == "carry"][0]
    assert restore_carry.length_m < 10.0, restore_carry.length_m    # short (was ~47 m around itself)


@pytest.mark.skipif(not os.path.isdir("data/scene02"), reason="needs scene02 data")
def test_amr_does_not_loop_around_its_own_staged_load():
    # The live bug: from the ego position the AMR staged obj_004791, then looped 48 m back to the
    # target because it parked on the pallet it set down. Resting behind it makes the approach short.
    scene = Scene.load("scene02").starting_at((36.4, 60.0))  # the AMR at its live ego position
    s = scene.move(scene["obj_004791"], (41.4, 58.9)).pick(scene["obj_004793"])
    pr = s.plan_routes()
    pick = [leg for leg in pr.legs if leg.action == "pick"][0]
    assert pick.length_m < 5.0, pick.length_m               # the short direct approach (~1 m), not ~48 m
    assert not pr.self_blocked()                            # no self-inflicted detour remains
    assert pr.total_length_m < 20.0, pr.total_length_m      # a local journey, not a ~55 m loop


# ── a pick is terminal: the AMR drives off holding it, nothing can follow ──────
def test_pick_is_terminal_no_action_can_follow():
    s = _scene([_obj("p_a", 8.0, 10.0), _obj("p_b", 12.0, 10.0)])
    picked = s.pick(s["p_b"])                                # AMR now holds p_b, driving off
    with pytest.raises(RuntimeError, match="terminal"):
        picked.move(picked["p_a"], (6.0, 14.0))             # can't move while holding the picked load
    with pytest.raises(RuntimeError, match="terminal"):
        picked.pick(picked["p_a"])                          # ... nor pick again
    picked.plan_routes(start=(5.0, 10.0))                    # but querying/deriving is fine
    s.move(s["p_a"], (6.0, 14.0)).pick(s["p_b"])            # and move-then-pick (pick LAST) is valid


def test_without_removes_a_load_but_is_not_terminal():
    s = _scene([_obj("p_a", 8.0, 10.0), _obj("p_b", 12.0, 10.0)])
    s2 = s._without(s["p_b"])                                # internal analysis removal, not a pick
    assert s2.get("p_b") is None                             # p_b's footprint is gone
    assert s2._terminal is None                              # ... but the scene stays active
    s2.move(s2["p_a"], (6.0, 14.0))                          # move still allowed


def test_carry_to_a_boxed_drop_is_blocked_not_snapped():
    # A drop the vehicle cannot actually reach: an obstacle covers the drop cell, so route()'s
    # goal-snap lands a FAR cell near it and would otherwise report the carry as fine (its drop is a
    # POINT, which has no reachability gate). The carry must instead surface as blocked: you cannot
    # set a load down where you cannot drive. (Mirrors a target parked in front of a restore slot.)
    s = _scene([_obj("L", 5.0, 10.0), _obj("wall", 10.0, 10.0, hx=1.2, hy=1.2)])
    pr = s.move(s["L"], (10.0, 10.0)).plan_routes(start=(5.0, 6.0))
    carry = next(leg for leg in pr.legs if leg.kind == "carry")
    assert not carry.ok                                     # snapped far -> unreachable, not "fine"
    assert pr.blocked() and not pr.ok and math.isinf(pr.total_length_m)


def test_carry_to_a_reachable_drop_is_not_blocked():
    # Contrast: an open drop the vehicle reaches is NOT flagged (the check adds no false positive).
    s = _scene([_obj("L", 5.0, 10.0), _obj("wall", 10.0, 10.0, hx=1.2, hy=1.2)])
    pr = s.move(s["L"], (5.0, 15.0)).plan_routes(start=(5.0, 6.0))
    carry = next(leg for leg in pr.legs if leg.kind == "carry")
    assert carry.ok and not pr.blocked()


def test_stack_carry_onto_occupied_base_is_not_blocked():
    # Re-forming a column: each unit after the first stacks onto the previous at the SAME (x, y). The
    # drop cell is occupied by the base BY DESIGN (the AMR reaches the base's approach and raises the
    # load on top, it does not drive in), so a stack carry must NOT be flagged unreachable the way a
    # boxed floor drop is. Without the exemption, re-forming a column fails on every unit but the first.
    s = _scene([_obj("B", 10.0, 10.0), _obj("L", 5.0, 10.0)])
    plan = s.move(s["L"], s["B"])                      # stack L onto B (same cell, B occupies it)
    assert plan["L"].support() == "stacked"            # sanity: it really is a stack
    pr = plan.plan_routes(start=(5.0, 6.0))
    carry = next(leg for leg in pr.legs if leg.kind == "carry")
    assert carry.ok and not pr.blocked() and pr.ok     # base B is approachable, so the stack is fine


def test_move_to_missing_or_scalar_point_raises_clearly():
    # a spot search that finds nothing yields None (or a stray scalar); move() must say so plainly,
    # not fail deep inside with "IndexError: array is 0-dimensional".
    s = _scene([_obj("a", 5.0, 5.0)])
    with pytest.raises(TypeError, match="got None"):
        s.move(s["a"], None)                           # e.g. next(..., None) after an empty filter
    with pytest.raises(TypeError, match="scalar"):
        s.move(s["a"], 5.0)                            # a single number, not an (x, y) point
