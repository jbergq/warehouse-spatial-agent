"""A* global path planner for the warehouse spatial agent.

Imports: wsa.config, wsa.structs, wsa.costmap, numpy, heapq only.
No imports from world, viewsearch, or agent.

Row/col convention follows costmap.py:
  row indexes y, col indexes x.
  Cell (row, col) world centre = (origin_x + (col+0.5)*res, origin_y + (row+0.5)*res).
"""
from __future__ import annotations

import heapq
import math
from typing import Union

import numpy as np

from wsa import structs
from wsa.scene.costmap import Costmap


# ---------------------------------------------------------------------------- #
#  A* core
# ---------------------------------------------------------------------------- #

# 8-connected neighbours: (dr, dc)
_ORTHO = [(0, 1), (0, -1), (1, 0), (-1, 0)]
_DIAG = [(1, 1), (1, -1), (-1, 1), (-1, -1)]
_NEIGHBORS = _ORTHO + _DIAG


def astar(
    costmap: Costmap,
    start_rc: tuple[int, int],
    goal_rc: tuple[int, int],
    blocked: np.ndarray | None = None,
) -> list[tuple[int, int]] | None:
    """Find shortest path on the costmap from start_rc to goal_rc.

    Args:
        costmap:   Navigation costmap (free = grid value 0).
        start_rc:  (row, col) of start cell.
        goal_rc:   (row, col) of goal cell.
        blocked:   Optional (H, W) boolean mask; True cells are treated as occupied
                   in addition to costmap obstacles.

    Returns:
        List of (row, col) from start (inclusive) to goal (inclusive), or None if
        the goal is unreachable (start/goal occupied, or no path exists).

    Notes:
        - 8-connected search.  Step cost = res (orthogonal) or res*sqrt(2) (diagonal).
        - Heuristic = octile distance × res (admissible, so paths are optimal).
        - No corner-cutting: a diagonal move from A to B is allowed only if BOTH
          orthogonally-adjacent shared cells (the two cells that would be "cut
          through") are free.
    """
    res = costmap.res

    def is_accessible(row: int, col: int) -> bool:
        if not costmap.is_free(row, col):
            return False
        if blocked is not None and blocked[row, col]:
            return False
        return True

    sr, sc = start_rc
    gr, gc = goal_rc

    # Reject immediately if start or goal is occupied
    if not is_accessible(sr, sc):
        return None
    if not is_accessible(gr, gc):
        return None

    # Trivial case
    if start_rc == goal_rc:
        return [start_rc]

    # --- octile heuristic ---
    def h(row: int, col: int) -> float:
        dr = abs(row - gr)
        dc = abs(col - gc)
        return res * (max(dr, dc) + (math.sqrt(2) - 1) * min(dr, dc))

    # --- heap: (f, g, row, col) ---
    open_heap: list[tuple[float, float, int, int]] = []
    heapq.heappush(open_heap, (h(sr, sc), 0.0, sr, sc))

    came_from: dict[tuple[int, int], tuple[int, int] | None] = {(sr, sc): None}
    g_score: dict[tuple[int, int], float] = {(sr, sc): 0.0}

    while open_heap:
        f, g, row, col = heapq.heappop(open_heap)

        if (row, col) == (gr, gc):
            # Reconstruct path
            path: list[tuple[int, int]] = []
            node: tuple[int, int] | None = (row, col)
            while node is not None:
                path.append(node)
                node = came_from[node]
            path.reverse()
            return path

        # Skip stale entries
        if g > g_score.get((row, col), math.inf):
            continue

        for dr, dc in _NEIGHBORS:
            nr, nc = row + dr, col + dc

            if not costmap.in_bounds(nr, nc):
                continue
            if not is_accessible(nr, nc):
                continue

            # No corner-cutting: diagonal moves require both shared orthogonal
            # neighbours to be free.
            if dr != 0 and dc != 0:
                if not is_accessible(row + dr, col) or not is_accessible(row, col + dc):
                    continue

            step_cost = res * (math.sqrt(2) if (dr != 0 and dc != 0) else 1.0)
            new_g = g + step_cost

            if new_g < g_score.get((nr, nc), math.inf):
                g_score[(nr, nc)] = new_g
                came_from[(nr, nc)] = (row, col)
                heapq.heappush(open_heap, (new_g + h(nr, nc), new_g, nr, nc))

    return None  # no path found


# ---------------------------------------------------------------------------- #
#  Approach-point helper
# ---------------------------------------------------------------------------- #

def _nearest_free(
    costmap: Costmap, r0: int, c0: int, want: int | None = None, comps=None,
) -> tuple[float, float] | None:
    """BFS outward from (r0, c0) for the nearest free cell; if `want` is given, the
    nearest free cell on component label `want` (using `comps`). None if none found."""
    visited: set[tuple[int, int]] = {(r0, c0)}
    queue: list[tuple[int, int]] = [(r0, c0)]
    H, W = costmap.shape
    max_search = H * W  # upper bound on cells to visit
    head = 0
    while head < len(queue) and head < max_search:
        row, col = queue[head]
        head += 1
        if costmap.is_free(row, col) and (want is None or comps[row, col] == want):
            return costmap.to_world(row, col)
        for dr, dc in _NEIGHBORS:
            nr, nc = row + dr, col + dc
            if costmap.in_bounds(nr, nc) and (nr, nc) not in visited:
                visited.add((nr, nc))
                queue.append((nr, nc))
    return None


def approach_point(
    costmap: Costmap,
    target: Union[structs.Object, tuple[float, float]],
    start: tuple[float, float] | None = None,
) -> tuple[float, float] | None:
    """World (x, y) of the nearest free cell to `target`.

    Without `start`: simply the nearest free cell (BFS outward).

    With `start` (a world (x, y)) the result must be DRIVABLE from `start`: on the
    same connected free-space component. The rule depends on the goal cell:
      * a FREE goal cell is returned only if it is already on start's component;
        otherwise None (a free spot sealed off from the start is genuinely
        unreachable; we do NOT silently snap across the wall to a far cell);
      * an OCCUPIED goal cell (an object, e.g. a pallet in a rack) snaps OUTWARD to
        the nearest free cell on start's component: the object's reachable approach
        (its open side) rather than a free-but-enclosed pocket wedged beside it.
    Returns None when nothing qualifies. NOTE: callers that care whether the OBJECT
    itself is reachable (vs a far cell on the same component) should gate on the
    scene's reachable_from connectivity first; see wsa.scene.scene.Scene.route.

    Args:
        costmap: Navigation costmap.
        target:  A structs.Object (uses its OBB centre) or a world (x, y).
        start:   Optional world (x, y) whose reachable component the result must lie on.
    """
    if isinstance(target, structs.Object):
        cx, cy = float(target.obb.center[0]), float(target.obb.center[1])
    else:
        cx, cy = float(target[0]), float(target[1])
    grow, gcol = costmap.to_grid(cx, cy)

    if start is None:
        return _nearest_free(costmap, grow, gcol)

    sc = costmap.component_at(float(start[0]), float(start[1]))
    if sc <= 0:
        return None  # start isn't on drivable floor → nothing is reachable
    comps = costmap.components()
    if costmap.is_free(grow, gcol):
        # A genuine free goal: reachable iff on start's component (don't cross walls).
        return costmap.to_world(grow, gcol) if comps[grow, gcol] == sc else None
    # Occupied goal (an object): snap to its nearest DRIVABLE approach.
    return _nearest_free(costmap, grow, gcol, want=sc, comps=comps)


# ---------------------------------------------------------------------------- #
#  Keep-out mask
# ---------------------------------------------------------------------------- #

def keepout_mask(
    costmap: Costmap,
    regions: list[tuple[float, float, float, float]],
) -> np.ndarray:
    """Build a (H, W) boolean mask; True where a cell's world centre falls inside
    any region bbox (x0, y0, x1, y1).

    Args:
        costmap: Navigation costmap (provides shape, res, origin).
        regions: List of bounding boxes (x0, y0, x1, y1) in world metres.

    Returns:
        (H, W) bool ndarray, True = keep-out cell.
    """
    H, W = costmap.shape
    mask = np.zeros((H, W), dtype=bool)

    if not regions:
        return mask

    # Build world-centre arrays for vectorised comparison
    rows = np.arange(H)
    cols = np.arange(W)
    # world_x[row, col] = origin_x + (col + 0.5) * res
    # world_y[row, col] = origin_y + (row + 0.5) * res
    world_x = costmap.origin[0] + (cols + 0.5) * costmap.res  # (W,)
    world_y = costmap.origin[1] + (rows + 0.5) * costmap.res  # (H,)

    wx2d = world_x[np.newaxis, :]   # (1, W)
    wy2d = world_y[:, np.newaxis]   # (H, 1)

    for x0, y0, x1, y1 in regions:
        in_region = (wx2d >= x0) & (wx2d <= x1) & (wy2d >= y0) & (wy2d <= y1)
        mask |= in_region

    return mask


# ---------------------------------------------------------------------------- #
#  Route planner
# ---------------------------------------------------------------------------- #

def route(
    costmap: Costmap,
    start_xy: tuple[float, float],
    goal_xy: tuple[float, float],
    avoid: list[tuple[float, float, float, float]] | None = None,
    waypoints: list[tuple[float, float]] | None = None,
) -> structs.Route:
    """Plan a navigable route on the costmap from start to goal.

    Args:
        costmap:   Navigation costmap.
        start_xy:  Start world (x, y).
        goal_xy:   Goal world (x, y).
        avoid:     Optional list of bbox tuples (x0,y0,x1,y1) defining keep-out regions.
        waypoints: Optional ordered list of intermediate world (x, y) waypoints.

    Returns:
        structs.Route with:
          waypoints  = (N, 2) world-metre path points.
          length_m   = summed Euclidean length in metres.
          goal_pose  = (gx, gy, 0.0): the goal world xy actually reached.
          ok         = True if planning succeeded; False if any segment is unreachable.
    """
    _FAIL = structs.Route(
        waypoints=np.empty((0, 2), dtype=float),
        length_m=0.0,
        goal_pose=(goal_xy[0], goal_xy[1], 0.0),
        ok=False,
    )

    # Build keep-out mask
    blocked: np.ndarray | None = None
    if avoid:
        blocked = keepout_mask(costmap, avoid)

    # Resolve start to nearest free cell
    start_world = approach_point(costmap, start_xy)
    if start_world is None:
        return _FAIL

    # Resolve goal to the nearest free cell REACHABLE from the start: snap away from
    # an occupied/enclosed region to the start's connected component, so a target in a
    # rack/stack resolves to its drivable approach rather than a disconnected pocket.
    goal_world = approach_point(costmap, goal_xy, start=start_world)
    if goal_world is None:
        return _FAIL

    # Build ordered segment endpoints: start → [waypoints...] → goal
    stops_world: list[tuple[float, float]] = [start_world] + (list(waypoints) if waypoints else []) + [goal_world]

    all_cells: list[tuple[int, int]] = []

    for seg_idx in range(len(stops_world) - 1):
        seg_start = stops_world[seg_idx]
        seg_end = stops_world[seg_idx + 1]

        # Resolve waypoint endpoints to nearest free cells
        if seg_idx > 0:
            wp_free = approach_point(costmap, seg_start)
            if wp_free is None:
                return _FAIL
            seg_start = wp_free

        seg_end_free = approach_point(costmap, seg_end)
        if seg_end_free is None:
            return _FAIL

        start_rc = costmap.to_grid(seg_start[0], seg_start[1])
        goal_rc = costmap.to_grid(seg_end_free[0], seg_end_free[1])

        path = astar(costmap, start_rc, goal_rc, blocked=blocked)
        if path is None:
            return _FAIL

        # Avoid duplicating the join cell between segments
        if all_cells and path and all_cells[-1] == path[0]:
            path = path[1:]

        all_cells.extend(path)

    if not all_cells:
        return _FAIL

    # Convert cells to world coordinates
    world_pts = np.array([costmap.to_world(r, c) for r, c in all_cells], dtype=float)

    # Compute total length
    if len(world_pts) < 2:
        length_m = 0.0
    else:
        diffs = np.diff(world_pts, axis=0)
        length_m = float(np.sum(np.sqrt(np.sum(diffs ** 2, axis=1))))

    # Goal pose = last reached world xy
    gx, gy = float(world_pts[-1, 0]), float(world_pts[-1, 1])

    return structs.Route(
        waypoints=world_pts,
        length_m=length_m,
        goal_pose=(gx, gy, 0.0),
        ok=True,
    )


# ---------------------------------------------------------------------------- #
#  Multi-stop tour planner
# ---------------------------------------------------------------------------- #

def plan_tour(
    costmap: Costmap,
    start: tuple[float, float],
    goals: list[tuple[float, float]],
    avoid: list[tuple[float, float, float, float]] | None = None,
    return_to: tuple[float, float] | None = None,
    order: str = "greedy",
) -> structs.Route:
    """Plan a multi-stop tour visiting all goal points.

    Args:
        costmap:   Navigation costmap.
        start:     Start world (x, y).
        goals:     List of goal world (x, y) points to visit (approach points
                   resolved by callers; this function takes them as-is).
        avoid:     Optional list of keep-out regions (x0, y0, x1, y1), applied
                   to every A* segment.
        return_to: Optional world (x, y) to return to after the last goal.
        order:     "greedy" = nearest-neighbour ordering from start;
                   "given" = keep goals in input order.

    Returns:
        structs.Route with:
          waypoints  = concatenated path (N, 2) world metres.
          length_m   = total distance.
          goal_pose  = last reached world xy.
          ok         = True only if ALL segments succeed.
              If any segment is unreachable: ok=False, waypoints = whatever was
              accumulated up to (but not including) the failing segment.
    """
    if not goals:
        # No goals: trivial route at start
        start_world = approach_point(costmap, start)
        if start_world is None:
            return structs.Route(
                waypoints=np.empty((0, 2), dtype=float),
                length_m=0.0,
                goal_pose=(start[0], start[1], 0.0),
                ok=False,
            )
        pt = np.array([[start_world[0], start_world[1]]], dtype=float)
        return structs.Route(
            waypoints=pt,
            length_m=0.0,
            goal_pose=(start_world[0], start_world[1], 0.0),
            ok=True,
        )

    # --- Order goals ---
    ordered_goals: list[tuple[float, float]]
    if order == "greedy":
        # Nearest-neighbour from start
        remaining = list(goals)
        ordered_goals = []
        current = start
        while remaining:
            nearest_idx = min(
                range(len(remaining)),
                key=lambda i: math.hypot(
                    remaining[i][0] - current[0],
                    remaining[i][1] - current[1],
                ),
            )
            ordered_goals.append(remaining.pop(nearest_idx))
            current = ordered_goals[-1]
    else:
        # "given": preserve input order
        ordered_goals = list(goals)

    # Append return_to if provided
    stops = list(ordered_goals)
    if return_to is not None:
        stops.append(return_to)

    # --- Chain A* segments ---
    all_waypoints: list[np.ndarray] = []
    current_xy = start

    for goal_xy in stops:
        seg = route(costmap, current_xy, goal_xy, avoid=avoid)
        if not seg.ok:
            # Failure: return what was accumulated so far with ok=False
            if all_waypoints:
                combined = np.concatenate(all_waypoints, axis=0)
                gx, gy = float(combined[-1, 0]), float(combined[-1, 1])
            else:
                combined = np.empty((0, 2), dtype=float)
                gx, gy = float(goal_xy[0]), float(goal_xy[1])
            total_len = _path_length(combined)
            return structs.Route(
                waypoints=combined,
                length_m=total_len,
                goal_pose=(gx, gy, 0.0),
                ok=False,
            )

        wpts = seg.waypoints  # (M, 2)

        if all_waypoints:
            # Avoid duplicating the join point between segments
            prev = all_waypoints[-1]
            if (
                len(prev) > 0
                and len(wpts) > 0
                and np.allclose(prev[-1], wpts[0], atol=1e-9)
            ):
                wpts = wpts[1:]

        if len(wpts) > 0:
            all_waypoints.append(wpts)

        current_xy = (float(seg.goal_pose[0]), float(seg.goal_pose[1]))

    if not all_waypoints:
        return structs.Route(
            waypoints=np.empty((0, 2), dtype=float),
            length_m=0.0,
            goal_pose=(start[0], start[1], 0.0),
            ok=False,
        )

    combined = np.concatenate(all_waypoints, axis=0)
    total_len = _path_length(combined)
    gx, gy = float(combined[-1, 0]), float(combined[-1, 1])

    return structs.Route(
        waypoints=combined,
        length_m=total_len,
        goal_pose=(gx, gy, 0.0),
        ok=True,
    )


def _path_length(waypoints: np.ndarray) -> float:
    """Sum of Euclidean segment lengths for an (N, 2) path."""
    if len(waypoints) < 2:
        return 0.0
    diffs = np.diff(waypoints, axis=0)
    return float(np.sum(np.sqrt(np.sum(diffs ** 2, axis=1))))


# ---------------------------------------------------------------------------- #
#  Bounded geodesic field (route-aware ranking)
# ---------------------------------------------------------------------------- #

GEODESIC_MAX_CELLS = 20000   # default settle-cap: prevents flooding the whole grid


def geodesic_field(
    costmap: Costmap,
    source_rc: tuple[int, int],
    *,
    width: float = 1.0,
    max_cells: int = GEODESIC_MAX_CELLS,
    coarsen: int = 1,
) -> np.ndarray:
    """Shortest free-floor ROUTE distance (m) from `source_rc` to every cell, over the
    grid inflated by `width`/2 (so a vehicle of that width can traverse), using a
    bounded single-source Dijkstra (8-connected; step cost = res, or res*sqrt(2) diagonally).

    Bounded: the search stops once `max_cells` cells have settled, a hard cap so a
    "nothing reachable near source" input can't flood the entire grid. Cells beyond
    the explored frontier (and all cells if the source itself is occupied/out of
    bounds) stay `inf`.

    `coarsen` (>1) runs the search on a `1/coarsen`-scale grid for speed, intended for
    RANKING only (not exact distances); the result is upsampled (nearest-neighbour)
    back to `costmap.grid.shape`.

    Memoised on `costmap`, keyed by (source_rc, width, coarsen, max_cells): a
    resubmit for the same target cell / vehicle width within one retrieval reuses
    the cached field instead of recomputing it.

    Returns:
        (H, W) float32 ndarray matching `costmap.grid.shape`; `inf` where unreached.
    """
    key = (int(source_rc[0]), int(source_rc[1]), float(width), int(coarsen), int(max_cells))
    cache = costmap.__dict__.setdefault("_geo_cache", {})
    cached = cache.get(key)
    if cached is not None:
        return cached

    grid = costmap.inflate(width / 2.0).grid   # 0 = free, dilated for a `width`-wide vehicle
    free = grid == 0
    if coarsen > 1:
        free = free[::coarsen, ::coarsen]
    H, W = free.shape
    dist = np.full((H, W), np.inf, dtype=np.float32)
    sr, sc = source_rc[0] // coarsen, source_rc[1] // coarsen

    if 0 <= sr < H and 0 <= sc < W and free[sr, sc]:
        step = costmap.res * coarsen
        sqrt2 = math.sqrt(2)
        neighbors = (
            (-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
            (-1, -1, sqrt2), (-1, 1, sqrt2), (1, -1, sqrt2), (1, 1, sqrt2),
        )
        dist[sr, sc] = 0.0
        heap: list[tuple[float, int, int]] = [(0.0, sr, sc)]
        settled = 0
        while heap and settled < max_cells:
            d, r, c = heapq.heappop(heap)
            if d > dist[r, c]:
                continue
            settled += 1
            for dr, dc, w in neighbors:
                nr, nc = r + dr, c + dc
                if 0 <= nr < H and 0 <= nc < W and free[nr, nc]:
                    nd = d + w * step
                    if nd < dist[nr, nc]:
                        dist[nr, nc] = nd
                        heapq.heappush(heap, (nd, nr, nc))

    if coarsen > 1:
        dist = np.repeat(np.repeat(dist, coarsen, axis=0), coarsen, axis=1)
        dist = dist[: costmap.grid.shape[0], : costmap.grid.shape[1]]

    cache[key] = dist
    return dist
