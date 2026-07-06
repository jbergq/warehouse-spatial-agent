"""Field raster primitive + companion Scene/Selection methods.

Independent oracles (no re-implementation of the code under test):
  - coverage_area: compared against analytic footprint areas (union vs sum).
  - free_space.area: monotonicity properties only.
  - fits/place: the placement window is re-verified directly on costmap.raw.
  - line_of_sight: hand-placed blockers on synthetic scenes.

Synthetic scenes (deterministic) carry most assertions; scene01 anchors one
property to real data, and scene02 confirms it generalises.
"""
from __future__ import annotations

import numpy as np

from wsa import structs
from wsa.scene.world import World
from wsa.scene import Scene

from _scenes import require_scene

_CAM = structs.Camera(K=np.eye(3, dtype=float), width=640, height=480)
_BOUNDS = (0.0, 0.0, 20.0, 20.0)


def _obj(oid, cx, cy, hx, hy, cls="box", cz=0.5, hz=0.5) -> structs.Object:
    c = np.array([cx, cy, cz], float)
    h = np.array([hx, hy, hz], float)
    obb = structs.Obb(center=c, half_sizes=h, quat=np.array([1.0, 0.0, 0.0, 0.0], float))
    return structs.Object(id=oid, cls=cls, subclass="", obb=obb,
                        aabb_min=c - h, aabb_max=c + h)


def _scene(objects, bounds=_BOUNDS) -> Scene:
    return Scene(World(objects=objects, camera=_CAM, walks={}, bounds=bounds))


def _foot_area(e) -> float:
    x0, y0, x1, y1 = e.footprint
    return (x1 - x0) * (y1 - y0)


# ─────────────────────────────────────────────────────────── coverage_area ────
class TestCoverageArea:
    def test_disjoint_union_approximates_sum(self):
        """Well-separated footprints: union ≈ Σ areas (within a raster margin)."""
        s = _scene([_obj("a", 3, 3, 1, 1), _obj("b", 15, 15, 1, 1)])
        sel = s.goods()
        cov = sel.coverage_area()
        total = sum(_foot_area(e) for e in sel)
        # raster rounds each footprint edge out by ≤1 cell → perimeter-bounded slack
        res = s._costmap.res
        peri = sum(2 * ((e.footprint[2] - e.footprint[0]) + (e.footprint[3] - e.footprint[1]))
                   for e in sel)
        assert cov >= total - 1e-9
        assert cov <= total + peri * res + 1e-6

    def test_overlapping_union_less_than_sum(self):
        """Overlapping footprints: union < Σ areas (overlap counted once)."""
        s = _scene([_obj("a", 5, 5, 2, 2), _obj("b", 6, 6, 2, 2)])
        sel = s.goods()
        assert sel.coverage_area() < sum(_foot_area(e) for e in sel)

    def test_coverage_contrasts_total_volume(self):
        """coverage_area de-dups overlap; total_volume sums (and adds the 3rd dim)."""
        s = _scene([_obj("a", 5, 5, 2, 2), _obj("b", 6, 6, 2, 2)])
        sel = s.goods()
        # two identical-footprint overlap → union strictly less than summed footprints
        sum_foot = sum(_foot_area(e) for e in sel)
        assert sel.coverage_area() < sum_foot
        assert sel.total_volume() == sum(e.volume for e in sel)


# ─────────────────────────────────────────────────────── free_space.area ──────
class TestFreeSpaceArea:
    def test_clearance_is_monotone_non_increasing(self):
        s = _scene([_obj("w", 10, 10, 0.5, 6, cls="wall")])
        a0 = s.free_space().area
        a1 = s.free_space(clearance=0.5).area
        a2 = s.free_space(clearance=1.5).area
        assert a0 >= a1 >= a2

    def test_within_region_at_most_whole_scene(self):
        s = _scene([_obj("w", 10, 10, 0.5, 6, cls="wall")])
        whole = s.free_space().area
        within = s.free_space(within=(0.0, 0.0, 10.0, 10.0)).area
        assert within <= whole + 1e-9
        assert within > 0.0

    def test_scene01_clearance_monotone(self):
        """Same monotonicity holds on real data."""
        s = Scene.load("scene01")
        assert s.free_space().area >= s.free_space(clearance=1.0).area


# ─────────────────────────────────────────────────────────── fits / place ─────
class TestFitsPlace:
    def test_small_box_fits_and_window_is_free(self):
        s = _scene([_obj("w", 10, 10, 0.5, 6, cls="wall")])
        f = s.free_space()
        assert f.fits(2.0, 3.0)
        pt = f.place(2.0, 3.0)
        assert pt is not None
        # independently verify the w×h window centred on pt is all-free in raw
        cm = s._costmap
        x, y = pt
        r0, c0 = cm.to_grid(x - 1.0, y - 1.5)
        r1, c1 = cm.to_grid(x + 1.0, y + 1.5)
        assert (cm.raw[r0:r1 + 1, c0:c1 + 1] == 0).all()

    def test_orientation_swap_fits(self):
        """A rectangle that only fits rotated still fits (both orientations tried)."""
        # corridor 3 m wide (y) but 12 m long (x): a 1×8 box only fits along x.
        s = _scene([_obj("top", 10, 17, 10, 3, cls="wall"),
                    _obj("bot", 10, 3, 10, 3, cls="wall")])
        f = s.free_space()
        assert f.fits(8.0, 1.0)   # 8 long fits along x once rotated

    def test_absurd_box_does_not_fit(self):
        s = _scene([_obj("w", 10, 10, 0.5, 6, cls="wall")])
        f = s.free_space()
        assert not f.fits(100.0, 100.0)
        assert f.place(100.0, 100.0) is None
        assert f.spots(100.0, 100.0) == []


class TestSpots:
    """spots() returns the CANDIDATE fitting centres for the agent to rank itself (the
    composable alternative to a baked-in place() policy)."""

    def test_spots_are_thinned_distinct_and_all_fit(self):
        s = _scene([_obj("w", 10, 10, 0.5, 6, cls="wall")])
        f = s.free_space()
        fine = f.spots(2.0, 2.0)
        assert len(fine) > 1                                   # a spread of candidates
        assert len(fine) == len(set(fine))                    # distinct centres
        assert all(f.clear_at(p, 2.0, 2.0) for p in fine)     # every candidate genuinely fits
        coarse = f.spots(2.0, 2.0, spacing=6.0)               # bigger spacing → fewer candidates
        assert 0 < len(coarse) <= len(fine)

    def test_agent_can_rank_spots_nearest_to_a_point(self):
        # the whole point: the AGENT picks the policy. Here: nearest to a corner.
        s = _scene([_obj("w", 10, 10, 0.5, 6, cls="wall")])
        spots = s.free_space().spots(1.0, 1.0)
        target = (-18.0, -18.0)
        best = min(spots, key=lambda p: (p[0] - target[0]) ** 2 + (p[1] - target[1]) ** 2)
        # the nearest candidate is closer to the corner than the average candidate
        import math
        avg = sum(math.dist(p, target) for p in spots) / len(spots)
        assert math.dist(best, target) < avg

    def test_spots_near_returns_nearest_first_and_finer_than_grid(self):
        # an open field with a target point; near= must rank actual fitting cells by distance
        s = _scene([_obj("anchor", 1.0, 1.0, 0.4, 0.4)])   # one small object; lots of open floor
        field = s.free_space(clearance=0.2)
        target = (10.0, 6.0)                                # open floor, far from the anchor
        near = field.spots(1.0, 1.0, near=target, k=5)
        assert near, "expected fitting cells near the target"
        # (a) sorted nearest-first
        d = [((x - target[0]) ** 2 + (y - target[1]) ** 2) for (x, y) in near]
        assert d == sorted(d)
        # (b) the nearest near-candidate is at least as close to the target as the
        # nearest THINNED-grid spot
        grid = field.spots(1.0, 1.0)                        # default coarse behavior
        def _dmin(pts):
            return min((x - target[0]) ** 2 + (y - target[1]) ** 2 for (x, y) in pts)
        assert _dmin(near) <= _dmin(grid)
        # (c) default behavior unchanged: no near → still returns the thinned grid (a list of tuples)
        assert isinstance(grid, list) and all(len(p) == 2 for p in grid)


# ─────────────────────────────────────────── largest_open / components ────────
class TestComponents:
    def test_largest_open_is_a_region(self):
        s = _scene([_obj("w", 10, 10, 0.5, 6, cls="wall")])
        r = s.free_space().largest_open()
        assert r is not None
        assert r.kind == "open"
        assert r.area > 0.0

    def test_min_area_filters_small_components(self):
        s = _scene([_obj("w", 10, 10, 0.5, 6, cls="wall")])
        f = s.free_space()
        big = f.components(min_area=1.0)
        huge = f.components(min_area=1e6)
        assert len(huge) <= len(big)
        assert huge == []


# ───────────────────────────────────────────────────────────── clearance ─────
class TestClearance:
    def test_clearance_larger_far_from_obstacle(self):
        s = _scene([_obj("w", 10, 10, 0.5, 6, cls="wall")])
        f = s.free_space()
        near = f.clearance((9.0, 10.0))   # 0.5 m from wall face at x≈9.5
        far = f.clearance((2.0, 10.0))    # ~7 m away
        assert far > near


# ───────────────────────────────────────────────────────── line_of_sight ─────
class TestLineOfSight:
    def test_open_floor_clear(self):
        s = _scene([_obj("w", 10, 10, 0.5, 6, cls="wall")])
        assert s.line_of_sight((2.0, 2.0), (18.0, 2.0)) is True

    def test_blocked_by_wall(self):
        s = _scene([_obj("w", 10, 10, 0.5, 6, cls="wall")])
        assert s.line_of_sight((2.0, 10.0), (18.0, 10.0)) is False

    def test_entities_on_obstacles_ignore_own_footprints(self):
        """Endpoints sitting on occupied cells: clear when nothing else intervenes."""
        s = _scene([_obj("a", 2, 10, 0.5, 0.5), _obj("b", 18, 10, 0.5, 0.5)])
        assert s.line_of_sight(s["a"], s["b"]) is True

    def test_entities_blocked_by_third_geometry(self):
        s = _scene([_obj("a", 2, 10, 0.5, 0.5),
                    _obj("b", 18, 10, 0.5, 0.5),
                    _obj("mid", 10, 10, 0.5, 6, cls="wall")])
        assert s.line_of_sight(s["a"], s["b"]) is False

    def test_scene02_open_points_clear_property(self):
        """On a second real scene, a Field component's own centre sees itself
        (degenerate LOS), a sanity property that the API runs on real data."""
        require_scene("scene02")
        s = Scene.load("scene02")
        r = s.free_space().largest_open()
        c = (float(r.center[0]), float(r.center[1]))
        assert s.line_of_sight(c, c) is True
