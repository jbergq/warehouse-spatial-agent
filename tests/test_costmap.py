"""TDD tests for wsa.costmap: written BEFORE implementation.

Fixtures: synthetic structs.Object instances with axis-aligned OBBs over a known
small bounds. No dataset files required.

Convention reminder (must match costmap implementation):
  row indexes y  (north-up world y → row 0 at y=origin.y)
  col indexes x  (east world x → col 0 at x=origin.x)
"""
from __future__ import annotations
import math

import numpy as np

from wsa import structs
import wsa.scene.costmap as cm


# ------------------------------------------------------------------ helpers ----

def _make_object(
    id: str,
    cls: str,
    cx: float, cy: float, cz: float,
    hx: float, hy: float, hz: float,
) -> structs.Object:
    """Create an axis-aligned structs.Object centred at (cx, cy, cz)."""
    center = np.array([cx, cy, cz], float)
    half_sizes = np.array([hx, hy, hz], float)
    quat = np.array([1.0, 0.0, 0.0, 0.0], float)  # identity: axis-aligned
    obb = structs.Obb(center=center, half_sizes=half_sizes, quat=quat)
    aabb_min = center - half_sizes
    aabb_max = center + half_sizes
    return structs.Object(
        id=id,
        cls=cls,
        subclass="",
        obb=obb,
        aabb_min=aabb_min,
        aabb_max=aabb_max,
    )


# ------------------------------------------------------------------ fixtures --

BOUNDS = (0.0, 0.0, 5.0, 5.0)   # (x0, y0, x1, y1) metres
RES = 0.5                         # 0.5 m/cell  → 10×10 grid
ROBOT_R = 0.5                     # inflate by 1 cell (ceil(0.5/0.5)=1)

# One obstacle: 1×1 m footprint centred at (2.5, 2.5), z-band 0-1 m (within obstacle band)
_OBJ = _make_object("box_1", "box", cx=2.5, cy=2.5, cz=0.5, hx=0.5, hy=0.5, hz=0.5)

# Excluded class, must be silently skipped
_OBJ_EXCL = _make_object("floor_1", "floor", cx=2.5, cy=2.5, cz=0.0, hx=10.0, hy=10.0, hz=0.01)

# Out-of-height-band, should not appear as obstacle
_OBJ_HIGH = _make_object("pipe_high", "rack", cx=2.5, cy=2.5, cz=5.0, hx=0.5, hy=0.5, hz=0.5)

HEIGHT_BAND = (0.05, 2.0)
EXCLUDE = {"floor", "ceiling", "truss"}


def _costmap(objects=None, robot_radius=ROBOT_R) -> cm.Costmap:
    if objects is None:
        objects = [_OBJ]
    return cm.build(
        objects=objects,
        bounds=BOUNDS,
        res=RES,
        robot_radius=robot_radius,
        exclude=EXCLUDE,
        height_band=HEIGHT_BAND,
    )


# ================================================================ Costmap tests


class TestCostmapShape:
    def test_grid_dimensions_match_bounds_and_res(self):
        """Grid shape should be ceil((y1-y0)/res) × ceil((x1-x0)/res)."""
        costmap = _costmap()
        H = math.ceil((BOUNDS[3] - BOUNDS[1]) / RES)
        W = math.ceil((BOUNDS[2] - BOUNDS[0]) / RES)
        assert costmap.shape == (H, W)

    def test_shape_property_matches_grid_shape(self):
        costmap = _costmap()
        assert costmap.shape == costmap.grid.shape

    def test_raw_and_grid_same_shape(self):
        costmap = _costmap()
        assert costmap.raw.shape == costmap.grid.shape


class TestToGridToWorld:
    """to_grid / to_world must be mutual inverses to within half a cell."""

    def test_origin_maps_to_row0_col0(self):
        """World point (x0, y0) → row=0, col=0."""
        costmap = _costmap()
        row, col = costmap.to_grid(BOUNDS[0], BOUNDS[1])
        assert row == 0
        assert col == 0

    def test_to_world_row0_col0_is_cell_center(self):
        """Cell (0, 0) → world centre (x0+res/2, y0+res/2)."""
        costmap = _costmap()
        wx, wy = costmap.to_world(0, 0)
        assert abs(wx - (BOUNDS[0] + RES / 2)) < 1e-9
        assert abs(wy - (BOUNDS[1] + RES / 2)) < 1e-9

    def test_round_trip_grid_to_world_to_grid(self):
        """to_grid(to_world(r, c)) == (r, c) for every cell."""
        costmap = _costmap()
        H, W = costmap.shape
        for r in range(H):
            for c in range(W):
                wx, wy = costmap.to_world(r, c)
                r2, c2 = costmap.to_grid(wx, wy)
                assert (r2, c2) == (r, c), f"round-trip failed at ({r},{c}): got ({r2},{c2})"

    def test_round_trip_world_to_grid_to_world_within_half_cell(self):
        """to_world(to_grid(x, y)) stays within half a cell of (x, y)."""
        costmap = _costmap()
        # Sample several world points strictly inside the bounds
        for x in [0.1, 1.3, 2.7, 4.5]:
            for y in [0.2, 1.0, 3.3, 4.8]:
                r, c = costmap.to_grid(x, y)
                wx, wy = costmap.to_world(r, c)
                assert abs(wx - x) <= RES / 2 + 1e-9, f"x={x} roundtrip err={abs(wx-x)}"
                assert abs(wy - y) <= RES / 2 + 1e-9, f"y={y} roundtrip err={abs(wy-y)}"

    def test_point_just_below_origin_maps_to_negative_indices_and_out_of_bounds(self):
        """Regression: a world point just below/left of origin must yield negative
        row/col so that in_bounds correctly returns False.

        Before the fix, int() truncated toward zero, mapping e.g. -0.1→0, which
        falsely placed out-of-bounds coordinates inside the grid.
        """
        costmap = _costmap()
        # Slightly outside the origin corner (half a cell below and to the left)
        x = BOUNDS[0] - RES * 0.5   # e.g. -0.25 m west of x0=0
        y = BOUNDS[1] - RES * 0.5   # e.g. -0.25 m south of y0=0
        row, col = costmap.to_grid(x, y)
        assert col < 0, f"Expected col < 0 for x={x}, got col={col}"
        assert row < 0, f"Expected row < 0 for y={y}, got row={row}"
        assert not costmap.in_bounds(row, col), (
            f"Expected in_bounds to return False for ({row}, {col})"
        )


class TestInBounds:
    def test_valid_cell_in_bounds(self):
        costmap = _costmap()
        H, W = costmap.shape
        assert costmap.in_bounds(0, 0)
        assert costmap.in_bounds(H - 1, W - 1)

    def test_negative_row_out_of_bounds(self):
        costmap = _costmap()
        assert not costmap.in_bounds(-1, 0)

    def test_negative_col_out_of_bounds(self):
        costmap = _costmap()
        assert not costmap.in_bounds(0, -1)

    def test_row_too_large_out_of_bounds(self):
        costmap = _costmap()
        H, _ = costmap.shape
        assert not costmap.in_bounds(H, 0)

    def test_col_too_large_out_of_bounds(self):
        costmap = _costmap()
        _, W = costmap.shape
        assert not costmap.in_bounds(0, W)


class TestOccupancy:
    def test_cell_inside_obstacle_footprint_occupied_in_raw(self):
        """The cell containing the object's centre should be occupied in raw."""
        costmap = _costmap()
        # Object centre at (2.5, 2.5) → map to grid
        row, col = costmap.to_grid(2.5, 2.5)
        assert costmap.raw[row, col] > 0, (
            f"Expected raw cell ({row},{col}) to be occupied by obstacle"
        )

    def test_corner_cell_far_from_obstacle_free_in_raw(self):
        """A cell far from all obstacles must be free in raw."""
        costmap = _costmap()
        # Top-left corner world (0.25, 0.25) → away from obstacle at (2.5, 2.5)
        row, col = costmap.to_grid(0.25, 0.25)
        assert costmap.raw[row, col] == 0, (
            f"Expected raw cell ({row},{col}) to be free but got {costmap.raw[row, col]}"
        )

    def test_cell_inside_obstacle_occupied_in_grid(self):
        """Inflated grid must also mark the obstacle centre as occupied."""
        costmap = _costmap()
        row, col = costmap.to_grid(2.5, 2.5)
        assert not costmap.is_free(row, col)

    def test_excluded_class_not_in_raw(self):
        """Objects with excluded classes must not contribute to raw or grid."""
        costmap = _costmap(objects=[_OBJ_EXCL])
        assert costmap.raw.sum() == 0
        assert costmap.grid.sum() == 0

    def test_out_of_height_band_not_in_raw(self):
        """Objects entirely above the height band must not appear as obstacles."""
        costmap = _costmap(objects=[_OBJ_HIGH])
        assert costmap.raw.sum() == 0


class TestInflation:
    def test_free_cell_near_obstacle_inflated_in_grid_not_raw(self):
        """A free cell within robot_radius of an obstacle must be occupied in grid
        but free in raw: this proves inflation widens obstacles by ~robot_radius."""
        # Use a 0-radius robot → grid == raw (no inflation)
        costmap_no_infl = _costmap(robot_radius=0.0)
        # Use robot_radius=0.5 m → inflate by 1 cell
        costmap_infl = _costmap(robot_radius=ROBOT_R)

        # Find a cell that is free in raw but adjacent (within 1 cell) to the obstacle
        # Object at (2.5, 2.5) half-size 0.5 m.  Its footprint in a 0.5 m/cell grid:
        # to_grid(2.0, 2.5) and to_grid(3.0, 2.5) are the edge cells.
        # One cell further out is to_grid(1.5, 2.5) → should be free in raw but
        # inflated in grid when robot_radius=0.5 m.
        row, col = costmap_infl.to_grid(1.5, 2.5)

        # raw must be free at this cell (object doesn't reach here)
        assert costmap_infl.raw[row, col] == 0, (
            f"Expected raw[{row},{col}] free but got {costmap_infl.raw[row, col]}"
        )
        # grid without inflation must also be free
        assert costmap_no_infl.grid[row, col] == 0, (
            f"Expected un-inflated grid[{row},{col}] free"
        )
        # grid WITH inflation must be occupied
        assert costmap_infl.grid[row, col] > 0, (
            f"Expected inflated grid[{row},{col}] to be occupied"
        )

    def test_zero_robot_radius_grid_equals_raw(self):
        """With zero robot radius, inflated grid must equal raw exactly."""
        costmap = _costmap(robot_radius=0.0)
        np.testing.assert_array_equal(costmap.grid, costmap.raw)

    def test_inflation_never_reduces_obstacles(self):
        """Every occupied raw cell must also be occupied in inflated grid."""
        costmap = _costmap()
        raw_occ = costmap.raw > 0
        grid_occ = costmap.grid > 0
        # grid must be a superset of raw
        assert np.all(grid_occ[raw_occ]), "Some raw-occupied cells are free in grid"


# ===================================================== override / removed (temporal)
class TestOverrideAware:
    """build(overrides=, removed=) is additive: no kwargs => byte-identical, and
    an override matches an independently-translated object set (oracle)."""

    def test_no_overrides_byte_identical(self):
        base = _costmap([_OBJ, _OBJ_HIGH, _OBJ_EXCL])
        same = cm.build([_OBJ, _OBJ_HIGH, _OBJ_EXCL], bounds=BOUNDS, res=RES,
                        robot_radius=ROBOT_R, exclude=EXCLUDE, height_band=HEIGHT_BAND,
                        overrides=None, removed=None)
        np.testing.assert_array_equal(base.raw, same.raw)
        np.testing.assert_array_equal(base.grid, same.grid)

    def test_override_matches_translated_oracle(self):
        # Move the box from (2.5,2.5) to (1.0,3.5). Oracle: rebuild a manually-
        # translated object set; override must reproduce its raw exactly.
        new_center = np.array([1.0, 3.5, 0.5])
        moved = _make_object("box_1", "box", cx=1.0, cy=3.5, cz=0.5, hx=0.5, hy=0.5, hz=0.5)
        oracle = _costmap([moved, _OBJ_HIGH])
        got = cm.build([_OBJ, _OBJ_HIGH], bounds=BOUNDS, res=RES, robot_radius=ROBOT_R,
                       exclude=EXCLUDE, height_band=HEIGHT_BAND, overrides={0: new_center})
        np.testing.assert_array_equal(got.raw, oracle.raw)
        np.testing.assert_array_equal(got.grid, oracle.grid)

    def test_override_z_lifts_out_of_height_band(self):
        # Lifting the box's center up by +5 m takes it out of the (0.05,2.0) band:
        # its footprint must vanish from raw (matches a build without it).
        lifted = np.array([2.5, 2.5, 5.5])
        got = cm.build([_OBJ], bounds=BOUNDS, res=RES, robot_radius=ROBOT_R,
                       exclude=EXCLUDE, height_band=HEIGHT_BAND, overrides={0: lifted})
        empty = cm.build([], bounds=BOUNDS, res=RES, robot_radius=ROBOT_R,
                         exclude=EXCLUDE, height_band=HEIGHT_BAND)
        np.testing.assert_array_equal(got.raw, empty.raw)

    def test_removed_skips_object(self):
        got = cm.build([_OBJ], bounds=BOUNDS, res=RES, robot_radius=ROBOT_R,
                       exclude=EXCLUDE, height_band=HEIGHT_BAND, removed={0})
        empty = cm.build([], bounds=BOUNDS, res=RES, robot_radius=ROBOT_R,
                         exclude=EXCLUDE, height_band=HEIGHT_BAND)
        np.testing.assert_array_equal(got.raw, empty.raw)
