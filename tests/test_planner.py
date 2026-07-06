"""TDD tests for wsa.planner: written BEFORE implementation.

All costmaps are synthetic (no dataset files). Tests cover:
  - Open space routing
  - Keep-out region forcing a detour
  - Approach point helper
  - No path (fully walled off)
  - Waypoints
  - No corner-cutting through occupied diagonals
"""
from __future__ import annotations

import math

import numpy as np

from wsa.scene.costmap import Costmap
import wsa.scene.planner as planner


# ------------------------------------------------------------------ helpers ----

def _blank_costmap(H: int, W: int, res: float = 1.0) -> Costmap:
    """Return a fully-free costmap with given dimensions."""
    grid = np.zeros((H, W), dtype=np.uint8)
    raw = np.zeros((H, W), dtype=np.uint8)
    return Costmap(grid=grid, raw=raw, res=res, origin=(0.0, 0.0))


def _costmap_with_wall(H: int, W: int, wall_col: int, res: float = 1.0) -> Costmap:
    """Return a costmap with a full vertical wall at wall_col."""
    grid = np.zeros((H, W), dtype=np.uint8)
    grid[:, wall_col] = 255
    raw = grid.copy()
    return Costmap(grid=grid, raw=raw, res=res, origin=(0.0, 0.0))


def _costmap_with_box(
    H: int, W: int,
    r0: int, r1: int, c0: int, c1: int,
    res: float = 1.0,
) -> Costmap:
    """Return a costmap with a filled rectangular obstacle in rows r0..r1, cols c0..c1 (exclusive)."""
    grid = np.zeros((H, W), dtype=np.uint8)
    grid[r0:r1, c0:c1] = 255
    raw = grid.copy()
    return Costmap(grid=grid, raw=raw, res=res, origin=(0.0, 0.0))


# ================================================================ astar tests ==

class TestAstarOpenSpace:
    """In a fully free grid, A* should find a path."""

    def test_finds_path_in_open_space(self):
        cm = _blank_costmap(10, 10, res=1.0)
        path = planner.astar(cm, (0, 0), (9, 9))
        assert path is not None
        assert path[0] == (0, 0)
        assert path[-1] == (9, 9)

    def test_path_length_near_octile_optimal(self):
        """Diagonal path (0,0)→(9,9): octile optimal = 9*sqrt(2)~12.73 cells."""
        cm = _blank_costmap(10, 10, res=1.0)
        path = planner.astar(cm, (0, 0), (9, 9))
        assert path is not None
        # Compute actual path length in cells
        length = 0.0
        for i in range(1, len(path)):
            dr = path[i][0] - path[i - 1][0]
            dc = path[i][1] - path[i - 1][1]
            length += math.sqrt(dr * dr + dc * dc)
        octile_opt = 9 * math.sqrt(2)
        assert length >= octile_opt - 1e-6
        assert length <= octile_opt * 1.01, f"Path too long: {length} vs optimal {octile_opt}"

    def test_start_equals_goal(self):
        cm = _blank_costmap(5, 5, res=1.0)
        path = planner.astar(cm, (2, 2), (2, 2))
        assert path == [(2, 2)]


class TestAstarBlocked:
    def test_returns_none_when_start_occupied(self):
        cm = _costmap_with_box(5, 5, 0, 1, 0, 1)
        path = planner.astar(cm, (0, 0), (4, 4))
        assert path is None

    def test_returns_none_when_goal_occupied(self):
        cm = _costmap_with_box(5, 5, 4, 5, 4, 5)
        path = planner.astar(cm, (0, 0), (4, 4))
        assert path is None

    def test_returns_none_when_no_path_exists(self):
        """A full vertical wall with a gap-free column blocks all paths."""
        cm = _costmap_with_wall(5, 5, wall_col=2)
        path = planner.astar(cm, (0, 0), (0, 4))
        assert path is None

    def test_blocked_set_masks_cells(self):
        """Cells True in blocked mask are treated as occupied."""
        cm = _blank_costmap(5, 5, res=1.0)
        # Block everything but a narrow tunnel along row 0
        blocked = np.ones((5, 5), dtype=bool)
        blocked[0, :] = False  # only row 0 is accessible
        path = planner.astar(cm, (0, 0), (0, 4), blocked=blocked)
        assert path is not None
        # All cells must be in row 0
        assert all(r == 0 for r, c in path)

    def test_blocked_and_free_grid_combined(self):
        """When blocked completely covers all free cells → None."""
        cm = _blank_costmap(5, 5, res=1.0)
        blocked = np.ones((5, 5), dtype=bool)
        path = planner.astar(cm, (0, 0), (4, 4), blocked=blocked)
        assert path is None


class TestAstarNoCornerCutting:
    """Diagonal moves must not pass through occupied corners."""

    def test_tight_corner_forces_orthogonal_detour(self):
        """
        Place obstacles so a diagonal shortcut is blocked, but a longer path exists.

        Layout (7x7 grid):
          Row 3, col 3 = occupied (diagonal blocker: shared with (3,2) and (2,3))
          Row 2, col 3 = occupied (one of the two shared orthogonal neighbours)
          Row 3, col 2 = occupied (the other shared orthogonal neighbour)

        Start at (2,2), goal at (4,4).  The diagonal (2,2)→(3,3) is blocked because
        both shared neighbours (2,3) and (3,2) are occupied.  The planner must go
        around (e.g. via (2,2)→(2,2)... actually around the block), but (3,3) itself
        is also occupied, so we target (4,4).

        Simpler formulation: block cells (1,2) and (2,1), so diagonal (1,1)→(2,2)
        is forbidden.  Start = (0,1), goal = (3,3).  A path must exist via row 0.
        """
        grid = np.zeros((6, 6), dtype=np.uint8)
        # Block the two orthogonal shared neighbours of the (1,1)→(2,2) diagonal
        grid[1, 2] = 255  # row+0,col+1 from (1,1)
        grid[2, 1] = 255  # row+1,col+0 from (1,1)
        cm = Costmap(grid=grid, raw=grid.copy(), res=1.0, origin=(0.0, 0.0))

        path = planner.astar(cm, (0, 0), (3, 3))
        assert path is not None, "Expected a path to exist around the corner block"

        # The step (1,1)→(2,2) must NOT appear in the path (corner-cut)
        path_pairs = list(zip(path, path[1:]))
        assert ((1, 1), (2, 2)) not in path_pairs, (
            "Path cut a corner through occupied cells (1,2) and (2,1)"
        )

    def test_diagonal_allowed_when_both_neighbors_free(self):
        """In open space, diagonal moves are used (no false prohibition)."""
        cm = _blank_costmap(5, 5, res=1.0)
        path = planner.astar(cm, (0, 0), (4, 4))
        assert path is not None
        # Check that at least one diagonal step was taken
        diag_steps = sum(
            1 for (r1, c1), (r2, c2) in zip(path, path[1:])
            if abs(r2 - r1) == 1 and abs(c2 - c1) == 1
        )
        assert diag_steps > 0, "Expected diagonal steps in open space"

    def test_diagonal_blocked_when_one_neighbor_occupied(self):
        """A diagonal is forbidden when EITHER shared orthogonal neighbour is occupied.

        The "block if either neighbor occupied" policy is stricter than merely
        blocking when the destination is occupied.  This test has exactly ONE of
        the two shared orthogonal neighbours blocked (the other is free), ensuring
        the planner routes around rather than cutting the half-open corner.

        Layout (6x6 grid, origin (0,0)):
          Start = (0,0), goal = (3,3).
          Block only (1,2), the row+0,col+1 neighbour of the (1,1)→(2,2) diagonal.
          (2,1) is intentionally LEFT FREE.
          The diagonal (1,1)→(2,2) must still be forbidden because (1,2) is blocked.
        """
        grid = np.zeros((6, 6), dtype=np.uint8)
        grid[1, 2] = 255   # ONE of the two shared orthogonal neighbours; the other (2,1) is free
        cm = Costmap(grid=grid, raw=grid.copy(), res=1.0, origin=(0.0, 0.0))

        path = planner.astar(cm, (0, 0), (3, 3))
        assert path is not None, "Expected a path to exist around the half-open corner"

        # The step (1,1)→(2,2) must NOT appear (policy: block if EITHER neighbour occupied)
        path_pairs = list(zip(path, path[1:]))
        assert ((1, 1), (2, 2)) not in path_pairs, (
            "Path cut a corner through (1,2) even though it is occupied "
            "(policy: block diagonal if either shared neighbour is occupied)"
        )


# ================================================================ keepout_mask ==

class TestKeeputMask:
    def test_cells_inside_bbox_are_true(self):
        cm = _blank_costmap(10, 10, res=1.0)
        # World bbox (2,2,5,5) → cols 2..4, rows 2..4
        mask = planner.keepout_mask(cm, [(2.0, 2.0, 5.0, 5.0)])
        assert mask.dtype == bool
        assert mask.shape == cm.shape
        # Cell (2,2) centre = (2.5, 2.5) → inside [2,5]x[2,5] → True
        assert mask[2, 2]
        # Cell (0,0) centre = (0.5, 0.5) → outside → False
        assert not mask[0, 0]

    def test_empty_regions_gives_all_false(self):
        cm = _blank_costmap(5, 5, res=1.0)
        mask = planner.keepout_mask(cm, [])
        assert not mask.any()

    def test_multiple_regions_union(self):
        cm = _blank_costmap(10, 10, res=1.0)
        mask = planner.keepout_mask(cm, [(0.0, 0.0, 2.0, 2.0), (7.0, 7.0, 10.0, 10.0)])
        # (0,0) centre=(0.5,0.5) → in region1
        assert mask[0, 0]
        # (9,9) centre=(9.5,9.5) → in region2
        assert mask[9, 9]
        # (5,5) centre=(5.5,5.5) → in neither
        assert not mask[5, 5]


# ================================================================ approach_point ==

class TestApproachPoint:
    def test_free_target_returns_itself_or_nearby(self):
        """When target (x,y) is already in a free cell, return it (or very close)."""
        cm = _blank_costmap(10, 10, res=1.0)
        result = planner.approach_point(cm, (1.5, 1.5))
        assert result is not None
        rx, ry = result
        # Must be free
        row, col = cm.to_grid(rx, ry)
        assert cm.is_free(row, col)
        # Must be close to target (within 1 cell)
        dist = math.sqrt((rx - 1.5) ** 2 + (ry - 1.5) ** 2)
        assert dist <= cm.res + 1e-6

    def test_occupied_target_returns_adjacent_free_cell(self):
        """Target inside an obstacle → returns a free neighbour."""
        # Obstacle block in rows 4..6, cols 4..6 (3x3)
        cm = _costmap_with_box(10, 10, r0=4, r1=7, c0=4, c1=7, res=1.0)
        # Target inside obstacle at world (4.5, 4.5) → cell (4,4) = occupied
        result = planner.approach_point(cm, (4.5, 4.5))
        assert result is not None
        rx, ry = result
        row, col = cm.to_grid(rx, ry)
        assert cm.is_free(row, col), f"approach_point returned occupied cell ({row},{col})"
        # Must be within ~2 cells of the obstacle edge
        dist = math.sqrt((rx - 4.5) ** 2 + (ry - 4.5) ** 2)
        assert dist <= 4.0 * cm.res

    def test_returns_none_when_no_free_cell(self):
        """Fully occupied costmap → None."""
        grid = np.full((5, 5), 255, dtype=np.uint8)
        cm = Costmap(grid=grid, raw=grid.copy(), res=1.0, origin=(0.0, 0.0))
        result = planner.approach_point(cm, (2.5, 2.5))
        assert result is None

    def test_object_target_uses_footprint_center(self):
        """Passing a structs.Object finds a free cell near its center."""
        from wsa import structs as wsa_structs

        center = np.array([5.0, 5.0, 0.5])
        half_sizes = np.array([0.5, 0.5, 0.5])
        quat = np.array([1.0, 0.0, 0.0, 0.0])
        obb = wsa_structs.Obb(center=center, half_sizes=half_sizes, quat=quat)
        obj = wsa_structs.Object(
            id="box_test", cls="box", subclass="",
            obb=obb,
            aabb_min=center - half_sizes,
            aabb_max=center + half_sizes,
        )

        # Costmap with the object's footprint occupied
        cm = _costmap_with_box(10, 10, r0=4, r1=6, c0=4, c1=6, res=1.0)
        result = planner.approach_point(cm, obj)
        assert result is not None
        rx, ry = result
        row, col = cm.to_grid(rx, ry)
        assert cm.is_free(row, col)

    def test_start_aware_snaps_occupied_goal_to_reachable_side(self):
        """With a start, an OCCUPIED goal whose NEAREST free cell is a disconnected
        pocket snaps instead to the farther but REACHABLE open side (the buried-pallet
        case: route to the open pick approach, not a gap wedged between stacks)."""
        grid = np.zeros((7, 7), dtype=np.uint8)
        grid[3, 3] = 255                                   # the goal (an object) is occupied
        for r, c in [(2, 1), (2, 2), (2, 3), (3, 1), (4, 1), (4, 2), (4, 3)]:
            grid[r, c] = 255                               # seal a free pocket at (3,2)
        for r, c in [(3, 4), (2, 4), (4, 4)]:
            grid[r, c] = 255                               # box the goal so its only ADJACENT
            #                                                free cell is the pocket; the open
            #                                                side (3,5) is 2 cells away
        cm = Costmap(grid=grid, raw=grid.copy(), res=1.0, origin=(0.0, 0.0))
        start = (6.5, 3.5)                                 # open right side (cell row 3, col 6)
        ap = planner.approach_point(cm, (3.5, 3.5), start=start)
        assert ap == (5.5, 3.5)                            # the reachable open side…
        assert ap != (2.5, 3.5)                            # …not the nearer enclosed pocket
        assert planner.route(cm, start, (3.5, 3.5)).ok     # and the object is now routable
        # Without a start, the old behaviour grabs the NEAREST free cell (the pocket).
        assert planner.approach_point(cm, (3.5, 3.5)) == (2.5, 3.5)

    def test_start_aware_free_sealed_goal_is_unreachable(self):
        """A FREE but sealed-off goal returns None with a start (we don't snap across
        the wall to a far reachable cell: it is genuinely unreachable)."""
        grid = np.zeros((7, 7), dtype=np.uint8)
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if (dr, dc) != (0, 0):
                    grid[3 + dr, 3 + dc] = 255             # wall around the free goal (3,3)
        cm = Costmap(grid=grid, raw=grid.copy(), res=1.0, origin=(0.0, 0.0))
        assert planner.approach_point(cm, (3.5, 3.5), start=(6.5, 3.5)) is None
        # …but with no start, it is still the nearest free cell (itself).
        assert planner.approach_point(cm, (3.5, 3.5)) == (3.5, 3.5)


# ================================================================ route tests ==

class TestRouteOpenSpace:
    def test_route_ok_in_open_space(self):
        cm = _blank_costmap(20, 20, res=1.0)
        start_xy = (0.5, 0.5)
        goal_xy = (18.5, 18.5)
        r = planner.route(cm, start_xy, goal_xy)
        assert r.ok is True
        assert r.waypoints.shape[1] == 2
        assert r.length_m > 0.0

    def test_route_length_vs_straight_line(self):
        cm = _blank_costmap(20, 20, res=1.0)
        start_xy = (0.5, 0.5)
        goal_xy = (15.5, 15.5)
        r = planner.route(cm, start_xy, goal_xy)
        assert r.ok is True
        straight = math.sqrt((15.5 - 0.5) ** 2 + (15.5 - 0.5) ** 2)
        assert r.length_m >= straight - 1e-3, "Route shorter than straight line"
        assert r.length_m <= straight * 1.5, f"Route way too long: {r.length_m} vs {straight}"

    def test_route_goal_pose_reached(self):
        cm = _blank_costmap(10, 10, res=1.0)
        goal_xy = (8.5, 8.5)
        r = planner.route(cm, (0.5, 0.5), goal_xy)
        assert r.ok is True
        # goal_pose x,y should be close to goal_xy (within 1 cell)
        gx, gy = r.goal_pose[0], r.goal_pose[1]
        dist = math.sqrt((gx - goal_xy[0]) ** 2 + (gy - goal_xy[1]) ** 2)
        assert dist <= 1.5 * cm.res


class TestRouteKeepOut:
    def test_keepout_forces_longer_route(self):
        """Without avoid, straight path goes through middle. With avoid, must detour.

        The avoid region blocks a partial vertical strip (not full height), forcing
        the path to go around the top or bottom.
        """
        # 20-wide, 20-tall, open.
        cm = _blank_costmap(20, 20, res=1.0)
        start_xy = (0.5, 10.5)
        goal_xy = (19.5, 10.5)
        # Route without avoid
        r_direct = planner.route(cm, start_xy, goal_xy)
        # Vertical avoid strip through the middle, leaving top rows (y > 15) open
        avoid = [(9.0, 0.0, 11.0, 15.0)]  # blocks x=9..11, y=0..15 (cols 9-10, rows 0-14)
        r_detour = planner.route(cm, start_xy, goal_xy, avoid=avoid)
        assert r_direct.ok is True
        assert r_detour.ok is True, f"Expected detour path to exist; got: {r_detour}"
        assert r_detour.length_m > r_direct.length_m, (
            f"Expected detour ({r_detour.length_m:.2f}m) > direct ({r_direct.length_m:.2f}m)"
        )
        # The detour must not enter any kept-out cell.
        blocked = planner.keepout_mask(cm, avoid)
        for x, y in r_detour.waypoints:
            row, col = cm.to_grid(x, y)
            assert not blocked[row, col], f"path entered keep-out at ({row},{col})"

    def test_full_keepout_gives_no_path(self):
        """If the entire grid is avoided, route returns ok=False."""
        cm = _blank_costmap(5, 5, res=1.0)
        avoid = [(0.0, 0.0, 5.0, 5.0)]
        r = planner.route(cm, (0.5, 0.5), (4.5, 4.5), avoid=avoid)
        assert r.ok is False
        assert r.waypoints.shape == (0, 2)
        assert r.length_m == 0.0


class TestRouteNoPath:
    def test_goal_walled_off(self):
        """Completely surround goal cell with occupied cells → ok=False."""
        grid = np.zeros((10, 10), dtype=np.uint8)
        # Wall around cell (8,8)
        for dr in [-1, 0, 1]:
            for dc in [-1, 0, 1]:
                if dr == 0 and dc == 0:
                    continue
                grid[8 + dr, 8 + dc] = 255
        cm = Costmap(grid=grid, raw=grid.copy(), res=1.0, origin=(0.0, 0.0))
        r = planner.route(cm, (0.5, 0.5), (8.5, 8.5))
        assert r.ok is False
        assert r.waypoints.shape == (0, 2)
        assert r.length_m == 0.0

    def test_start_walled_off(self):
        """Start cell fully surrounded → ok=False."""
        grid = np.zeros((10, 10), dtype=np.uint8)
        for dr in [-1, 0, 1]:
            for dc in [-1, 0, 1]:
                if dr == 0 and dc == 0:
                    continue
                r, c = 1 + dr, 1 + dc
                if 0 <= r < 10 and 0 <= c < 10:
                    grid[r, c] = 255
        cm = Costmap(grid=grid, raw=grid.copy(), res=1.0, origin=(0.0, 0.0))
        r = planner.route(cm, (1.5, 1.5), (8.5, 8.5))
        assert r.ok is False


class TestRouteWaypoints:
    def test_waypoint_path_passes_near_waypoint(self):
        """Route with a waypoint should have at least one path cell near the waypoint."""
        cm = _blank_costmap(20, 20, res=1.0)
        start_xy = (0.5, 0.5)
        wp = (10.5, 0.5)   # waypoint at bottom-centre
        goal_xy = (19.5, 0.5)
        r = planner.route(cm, start_xy, goal_xy, waypoints=[wp])
        assert r.ok is True
        # Check that some waypoint in the route is within 2 cells of wp
        dists = np.sqrt(
            (r.waypoints[:, 0] - wp[0]) ** 2 + (r.waypoints[:, 1] - wp[1]) ** 2
        )
        assert dists.min() <= 2.0 * cm.res, (
            f"No route point near waypoint {wp}; min dist={dists.min()}"
        )

    def test_route_length_with_waypoint_longer_than_direct(self):
        """A detour via a waypoint should be at least as long as the direct path."""
        cm = _blank_costmap(20, 20, res=1.0)
        start_xy = (0.5, 0.5)
        goal_xy = (19.5, 0.5)
        # Detour waypoint: go north then back
        wp = (10.5, 15.5)
        r_direct = planner.route(cm, start_xy, goal_xy)
        r_waypoint = planner.route(cm, start_xy, goal_xy, waypoints=[wp])
        assert r_direct.ok is True
        assert r_waypoint.ok is True
        assert r_waypoint.length_m >= r_direct.length_m - 1e-3

    def test_waypoint_segment_fails_gives_ok_false(self):
        """If a waypoint is unreachable, route returns ok=False."""
        # Full vertical wall at col 5, waypoint on the right, goal also right
        cm = _costmap_with_wall(10, 10, wall_col=5)
        start_xy = (0.5, 5.5)
        wp = (7.5, 5.5)   # on right side of wall
        goal_xy = (9.5, 5.5)
        r = planner.route(cm, start_xy, goal_xy, waypoints=[wp])
        assert r.ok is False


# ================================================================ plan_tour tests ==

class TestPlanTourBasic:
    """plan_tour: basic multi-stop routing on a blank costmap."""

    def test_visits_all_three_goals(self):
        """Tour with 3 reachable goals: ok=True, each goal near some waypoint."""
        cm = _blank_costmap(30, 30, res=1.0)
        start = (0.5, 0.5)
        goals = [(5.5, 0.5), (15.5, 5.5), (25.5, 15.5)]

        r = planner.plan_tour(cm, start, goals)

        assert r.ok is True
        # Each goal should be within 2 cells (2 m) of some waypoint
        for gx, gy in goals:
            dists = np.sqrt(
                (r.waypoints[:, 0] - gx) ** 2 + (r.waypoints[:, 1] - gy) ** 2
            )
            assert dists.min() <= 2.0, (
                f"Goal ({gx},{gy}) not visited; min dist = {dists.min():.2f}"
            )

    def test_length_greater_than_longest_single_leg(self):
        """Total tour length > the longest individual A* leg."""
        cm = _blank_costmap(30, 30, res=1.0)
        start = (0.5, 0.5)
        goals = [(5.5, 0.5), (15.5, 5.5), (25.5, 15.5)]

        r = planner.plan_tour(cm, start, goals)

        assert r.ok is True
        # Compute each individual A* leg length
        legs = [
            planner.route(cm, start, goals[0]),
            planner.route(cm, goals[0], goals[1]),
            planner.route(cm, goals[1], goals[2]),
        ]
        max_leg = max(leg.length_m for leg in legs if leg.ok)
        assert r.length_m > max_leg, (
            f"Tour length {r.length_m:.2f} should exceed longest leg {max_leg:.2f}"
        )

    def test_greedy_visits_nearest_goal_first(self):
        """Greedy order: nearest goal from start is visited first."""
        cm = _blank_costmap(30, 30, res=1.0)
        start = (1.5, 1.5)
        # goal_a is close to start; goal_b is far
        goal_a = (2.5, 1.5)   # 1 m from start
        goal_b = (25.5, 25.5) # ~34 m from start
        goal_c = (14.5, 14.5) # ~19 m from start

        r = planner.plan_tour(cm, start, [goal_b, goal_c, goal_a], order="greedy")

        assert r.ok is True
        # The waypoints near goal_a should appear before waypoints near goal_b
        # Find the index of the first waypoint within 2m of goal_a vs goal_b
        def first_visit(gx, gy):
            for i, (wx, wy) in enumerate(r.waypoints):
                if math.hypot(wx - gx, wy - gy) <= 2.0:
                    return i
            return len(r.waypoints)  # never visited

        idx_a = first_visit(goal_a[0], goal_a[1])
        idx_b = first_visit(goal_b[0], goal_b[1])
        assert idx_a < idx_b, (
            f"Greedy should visit nearest goal_a first; "
            f"idx_a={idx_a}, idx_b={idx_b}"
        )

    def test_given_order_preserves_input_sequence(self):
        """order='given' preserves input goal order."""
        cm = _blank_costmap(30, 30, res=1.0)
        start = (1.5, 1.5)
        # goals in a specific order (not nearest-first)
        goals = [(25.5, 1.5), (25.5, 25.5), (1.5, 25.5)]

        r = planner.plan_tour(cm, start, goals, order="given")

        assert r.ok is True
        # The first goal visited should be goals[0] (far right), not a closer one
        def first_visit(gx, gy):
            for i, (wx, wy) in enumerate(r.waypoints):
                if math.hypot(wx - gx, wy - gy) <= 2.0:
                    return i
            return len(r.waypoints)

        idx_0 = first_visit(goals[0][0], goals[0][1])
        idx_1 = first_visit(goals[1][0], goals[1][1])
        idx_2 = first_visit(goals[2][0], goals[2][1])

        assert idx_0 < idx_1 < idx_2, (
            f"Given order not preserved; visit indices: {idx_0}, {idx_1}, {idx_2}"
        )


class TestPlanTourReturnTo:
    """plan_tour with return_to."""

    def test_return_to_ends_near_start(self):
        """return_to=start → final waypoint near start."""
        cm = _blank_costmap(20, 20, res=1.0)
        start = (1.5, 1.5)
        goals = [(10.5, 10.5), (15.5, 5.5)]

        r = planner.plan_tour(cm, start, goals, return_to=start)

        assert r.ok is True
        # Last waypoint should be near start
        last_x, last_y = r.waypoints[-1]
        dist_to_start = math.hypot(last_x - start[0], last_y - start[1])
        assert dist_to_start <= 2.0, (
            f"Expected final waypoint near start {start}; got ({last_x:.2f},{last_y:.2f}), "
            f"dist={dist_to_start:.2f}"
        )

    def test_return_to_longer_than_without(self):
        """Adding return_to makes the tour longer."""
        cm = _blank_costmap(20, 20, res=1.0)
        start = (0.5, 0.5)
        goals = [(18.5, 18.5)]

        r_no_return = planner.plan_tour(cm, start, goals)
        r_with_return = planner.plan_tour(cm, start, goals, return_to=start)

        assert r_no_return.ok is True
        assert r_with_return.ok is True
        assert r_with_return.length_m > r_no_return.length_m, (
            f"Tour with return_to ({r_with_return.length_m:.2f}m) should be longer than "
            f"without ({r_no_return.length_m:.2f}m)"
        )


class TestPlanTourUnreachable:
    """plan_tour with unreachable goals."""

    def test_unreachable_goal_gives_ok_false(self):
        """One unreachable goal → ok=False."""
        # Full vertical wall at col 5 splits the grid into left and right halves
        cm = _costmap_with_wall(15, 15, wall_col=7)
        start = (1.5, 7.5)     # left side
        goal_ok = (4.5, 7.5)   # left side, reachable
        goal_bad = (12.5, 7.5) # right side, unreachable

        r = planner.plan_tour(cm, start, [goal_ok, goal_bad])

        assert r.ok is False, "Expected ok=False when a goal is unreachable"


class TestPlanTourAvoid:
    """plan_tour with avoid regions."""

    def test_avoid_region_detours(self):
        """Tour with an avoid region is longer than without."""
        cm = _blank_costmap(20, 20, res=1.0)
        start = (0.5, 10.5)
        goals = [(19.5, 10.5)]

        r_direct = planner.plan_tour(cm, start, goals)
        # Avoid a strip through the middle (cols 9-11, rows 0-15)
        avoid = [(9.0, 0.0, 11.0, 15.0)]
        r_detour = planner.plan_tour(cm, start, goals, avoid=avoid)

        assert r_direct.ok is True
        assert r_detour.ok is True
        assert r_detour.length_m > r_direct.length_m, (
            f"Tour with avoid ({r_detour.length_m:.2f}m) should be longer than "
            f"direct ({r_direct.length_m:.2f}m)"
        )

    def test_avoid_region_not_entered(self):
        """Waypoints of the tour with avoid never enter the keep-out region."""
        cm = _blank_costmap(20, 20, res=1.0)
        start = (0.5, 10.5)
        goals = [(19.5, 10.5)]
        avoid = [(9.0, 0.0, 11.0, 15.0)]

        r = planner.plan_tour(cm, start, goals, avoid=avoid)

        assert r.ok is True
        blocked = planner.keepout_mask(cm, avoid)
        for x, y in r.waypoints:
            row, col = cm.to_grid(x, y)
            assert not blocked[row, col], (
                f"Tour entered keep-out region at ({row},{col}) world ({x:.2f},{y:.2f})"
            )


# ================================================================ geodesic_field ==

class TestGeodesicField:
    """Bounded single-source Dijkstra: shortest FREE-FLOOR ROUTE distance (m) from a
    source cell to every cell, over the width-inflated grid. The load-bearing
    discriminator vs. plain L2: a cell straight-line close but behind a wall must
    read as much FARTHER than an equally-straight-line-close cell in the open."""

    def test_geodesic_field_routes_around_obstacle(self):
        # A wall at col 20 spans rows 0..17, leaving a gap only at rows 18..20, so a
        # cell directly across the wall from the source is reachable only by a long
        # detour down to the gap and back, while a cell on the SAME side (no wall in
        # between) stays close to its straight-line (L2) distance.
        H, W, res = 21, 41, 1.0
        grid = np.zeros((H, W), dtype=np.uint8)
        grid[0:18, 20] = 255
        cm = Costmap(grid=grid, raw=grid.copy(), res=res, origin=(0.0, 0.0))

        source_rc = (10, 10)
        behind_wall_rc = (10, 30)   # straight across the wall, same row as source
        near_open_rc = (10, 15)     # same side as source, nothing in between

        field = planner.geodesic_field(cm, source_rc, width=0.0, max_cells=5000)

        l2_behind = math.hypot(behind_wall_rc[0] - source_rc[0], behind_wall_rc[1] - source_rc[1]) * res
        l2_near = math.hypot(near_open_rc[0] - source_rc[0], near_open_rc[1] - source_rc[1]) * res

        assert math.isfinite(field[behind_wall_rc]), "behind-wall cell must be reachable (finite)"
        # forced around the gap: far more than the straight-line distance
        assert field[behind_wall_rc] > l2_behind + 5.0, (
            f"geodesic {field[behind_wall_rc]:.2f} should exceed L2 {l2_behind:.2f} by a wide margin"
        )
        # open floor: geodesic tracks L2 (no detour needed)
        assert field[near_open_rc] <= l2_near + 1e-6
        # monotonic outward: the nearer, unobstructed cell reads closer than the
        # farther, walled-off one
        assert field[near_open_rc] < field[behind_wall_rc]

    def test_unreached_cells_are_inf_and_source_is_zero(self):
        cm = _blank_costmap(5, 5, res=1.0)
        field = planner.geodesic_field(cm, (2, 2), width=0.0)
        assert field[2, 2] == 0.0
        assert np.isfinite(field).all()   # small open grid: everything reachable

    def test_occupied_source_returns_all_inf(self):
        cm = _costmap_with_box(5, 5, 0, 1, 0, 1)
        field = planner.geodesic_field(cm, (0, 0), width=0.0)
        assert not np.isfinite(field).any()

    def test_bounded_by_max_cells(self):
        """A tiny max_cells cap stops the search early: far cells stay inf even
        though the grid is fully open (the flood-prevention cap)."""
        cm = _blank_costmap(50, 50, res=1.0)
        field = planner.geodesic_field(cm, (0, 0), width=0.0, max_cells=4)
        assert field[0, 0] == 0.0
        assert not np.isfinite(field[49, 49])

    def test_coarsen_upsamples_to_full_grid_shape(self):
        cm = _blank_costmap(20, 20, res=1.0)
        field = planner.geodesic_field(cm, (0, 0), width=0.0, coarsen=4)
        assert field.shape == cm.grid.shape

    def test_memoized_same_key_returns_cached_array(self):
        """A resubmit with the same (source, width, coarsen, max_cells) must not
        recompute: the same object comes back, not just an equal one."""
        cm = _blank_costmap(10, 10, res=1.0)
        f1 = planner.geodesic_field(cm, (1, 1), width=0.0, coarsen=1, max_cells=100)
        f2 = planner.geodesic_field(cm, (1, 1), width=0.0, coarsen=1, max_cells=100)
        assert f1 is f2
        f3 = planner.geodesic_field(cm, (1, 1), width=0.0, coarsen=1, max_cells=99)
        assert f3 is not f1
