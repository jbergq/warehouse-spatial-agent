"""Navigation occupancy grid (costmap) for the warehouse spatial agent.

Costmap is behavior-bearing and lives HERE, not in structs.py.

Imports: wsa.config, wsa.structs, numpy, cv2.
No imports from wsa.geometry or higher layers (dataset, scene, viewsearch, planner).

Row/col ↔ world convention (must be consistent with to_grid / to_world):
  - col indexes x  : col 0 → x = origin[0];  col increases with increasing x.
  - row indexes y  : row 0 → y = origin[1];  row increases with increasing y.
  - Cell (row, col) has its centre at:
        x = origin[0] + (col + 0.5) * res
        y = origin[1] + (row + 0.5) * res
  - to_grid maps a world (x, y) to the cell containing it (floor division):
        col = math.floor((x - origin[0]) / res)
        row = math.floor((y - origin[1]) / res)
  These are mutual inverses to within half a cell (i.e. to_world(to_grid(x,y))
  is the centre of the cell containing (x,y), which differs from (x,y) by at
  most res/2 in each axis).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import cv2
import numpy as np

from wsa import config, structs


@dataclass(frozen=True)
class Costmap:
    """Navigation occupancy grid.

    Attributes:
        grid:   (H, W) uint8, inflated planning occupancy (value > 0 = occupied).
                Obstacles are dilated by robot_radius for point-robot planning.
        raw:    (H, W) uint8, un-inflated object footprints, for visualisation.
        res:    float, metres per cell.
        origin: (x0, y0), world coordinates of the corner of cell (row=0, col=0).

    Row/col convention: see module docstring.
    """

    grid: np.ndarray    # (H, W) uint8, inflated
    raw: np.ndarray     # (H, W) uint8, uninflated footprints
    res: float
    origin: tuple       # (x0, y0) world metres of cell (row=0, col=0)

    # ---------------------------------------------------------------- shape ---

    @property
    def shape(self) -> tuple[int, int]:
        """(H, W) grid dimensions."""
        return self.grid.shape  # type: ignore[return-value]

    # --------------------------------------------------------- coordinate ops --

    def to_grid(self, x: float, y: float) -> tuple[int, int]:
        """Convert world (x, y) to (row, col).

        row = floor((y - origin_y) / res)
        col = floor((x - origin_x) / res)

        Mutual inverse with to_world to within half a cell.
        """
        col = math.floor((x - self.origin[0]) / self.res)
        row = math.floor((y - self.origin[1]) / self.res)
        return row, col

    def to_world(self, row: int, col: int) -> tuple[float, float]:
        """Convert (row, col) to world cell centre (x, y).

        x = origin_x + (col + 0.5) * res
        y = origin_y + (row + 0.5) * res

        Mutual inverse with to_grid to within half a cell.
        """
        x = self.origin[0] + (col + 0.5) * self.res
        y = self.origin[1] + (row + 0.5) * self.res
        return x, y

    # --------------------------------------------------------------- queries ---

    def in_bounds(self, row: int, col: int) -> bool:
        """Return True iff (row, col) is a valid cell index."""
        H, W = self.shape
        return 0 <= row < H and 0 <= col < W

    def is_free(self, row: int, col: int) -> bool:
        """Return True iff (row, col) is in-bounds and the inflated grid cell is free."""
        if not self.in_bounds(row, col):
            return False
        return self.grid[row, col] == 0

    # ----------------------------------------------------------- substrate ---
    # Shared geometric fields over the UNINFLATED occupancy. Memoised on the
    # instance (the dataclass is frozen, so the cache bypasses __setattr__).

    def inflate(self, radius: float) -> "Costmap":
        """Costmap with .grid re-inflated to `radius` metres from the UNINFLATED
        `raw` occupancy (never double-inflates the default grid)."""
        return _inflated(self.raw, self.res, self.origin, radius)

    def distance_field(self) -> np.ndarray:
        """(H, W) float32: metres to the nearest obstacle over FREE cells of the
        UNINFLATED occupancy (0 inside obstacles). Memoised."""
        df = self.__dict__.get("_df")
        if df is None:
            free = (self.raw == 0).astype(np.uint8)
            df = cv2.distanceTransform(free, cv2.DIST_L2, 5) * self.res
            self.__dict__["_df"] = df
        return df

    def components(self) -> np.ndarray:
        """(H, W) int32: connected-component labels of free cells on the inflated
        grid (label 0 = obstacle; 8-connected). Memoised."""
        cc = self.__dict__.get("_cc")
        if cc is None:
            _, cc = cv2.connectedComponents((self.grid == 0).astype(np.uint8), connectivity=8)
            self.__dict__["_cc"] = cc
        return cc

    def nearest_free(self) -> np.ndarray:
        """(H, W, 2) int32: (row, col) of the nearest FREE cell to each cell on the
        inflated grid (free cells map to themselves). One vectorised distance-
        transform pass; memoised. Shared substrate for fast reachability/snapping."""
        nf = self.__dict__.get("_nf")
        if nf is None:
            free = self.grid == 0
            occ = (~free).astype(np.uint8)            # free cells are the zeros
            _, lbl = cv2.distanceTransformWithLabels(
                occ, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
            free_rc = np.argwhere(free)               # k-th free cell ↔ label k+1
            nf = (free_rc[lbl - 1] if len(free_rc)
                  else np.zeros((*self.shape, 2), int)).astype(np.int32)
            self.__dict__["_nf"] = nf
        return nf

    def component_at(self, x: float, y: float) -> int:
        """Component label of the free cell containing world point (x, y); 0 if out
        of bounds or occupied."""
        row, col = self.to_grid(x, y)
        if not self.in_bounds(row, col):
            return 0
        return int(self.components()[row, col])


def _inflated(raw: np.ndarray, res: float, origin: tuple, radius: float) -> Costmap:
    """Dilate `raw` by ceil(radius/res) cells (elliptical kernel) → a new Costmap."""
    if radius > 0.0:
        r_cells = math.ceil(radius / res)
        ksize = 2 * r_cells + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
        grid = cv2.dilate(raw, kernel)
    else:
        grid = raw.copy()
    return Costmap(grid=grid, raw=raw, res=res, origin=origin)


# ---------------------------------------------------------------- builder ----

def build(
    objects: Sequence[structs.Object],
    bounds: tuple,
    res: float = config.COSTMAP_RES_M,
    robot_radius: float = config.ROBOT_RADIUS_M,
    exclude: set = config.EXCLUDE_CLASSES,
    height_band: tuple = config.OBSTACLE_HEIGHT_BAND,
    overrides: "dict[int, np.ndarray] | None" = None,
    removed: "set[int] | None" = None,
) -> Costmap:
    """Build a Costmap from a list of structs.Object instances.

    Args:
        objects:      Scene objects (from dataset.load_objects).
        bounds:       (x0, y0, x1, y1) floor extent in world metres.
        res:          Metres per cell.
        robot_radius: AMR radius in metres; used to compute dilation kernel size.
        exclude:      Set of class names to skip (e.g. floor, ceiling).
        height_band:  (z_min, z_max); only objects whose aabb z-range intersects
                      this band are treated as ground obstacles.
        overrides:    object-INDEX -> new world center (3,). The object's footprint
                      and z-band are TRANSLATED by (new_center - obb.center) for the
                      raster; used by the forkable temporal Scene layer to re-stamp
                      moved objects without rebuilding the model. Default None.
        removed:      object indices to SKIP entirely (picked/removed). Default None.

    With no overrides/removed the output is byte-identical to the un-translated
    build (the moved-object support layer is purely additive).

    Returns:
        Costmap with:
          raw  = rasterised OBB footprints (uninflated).
          grid = raw dilated by ceil(robot_radius / res) cells (inflated).
          res, origin set from bounds.
    """
    x0, y0, x1, y1 = bounds
    W = int(math.ceil((x1 - x0) / res))
    H = int(math.ceil((y1 - y0) / res))

    raw = np.zeros((H, W), dtype=np.uint8)

    z_lo, z_hi = height_band
    overrides = overrides or {}
    removed = removed or set()

    for i, obj in enumerate(objects):
        # --- filter 0: removed (picked up / taken out of the scene)
        if i in removed:
            continue

        # --- filter 1: excluded class
        if obj.cls in exclude:
            continue

        # --- moved object: translate footprint + z-band by the center delta
        delta = (overrides[i] - obj.obb.center) if i in overrides else None

        # --- filter 2: height band (uses AABB z range, translated if moved)
        z_min = obj.aabb_min[2] + (delta[2] if delta is not None else 0.0)
        z_max = obj.aabb_max[2] + (delta[2] if delta is not None else 0.0)
        if z_min > z_hi or z_max < z_lo:
            continue

        # --- rasterise OBB footprint (xy projection of 8 corners)
        # obb.corners returns (8, 3) world-space corners via geometry.obb_corners
        corners_3d = obj.obb.corners         # (8, 3): delegate to structs.Obb.corners
        corners_xy = corners_3d[:, :2]       # (8, 2) just the xy plane
        if delta is not None:
            corners_xy = corners_xy + delta[:2]   # translate the footprint

        # Map world xy to pixel (col, row); note that cv2 uses (x=col, y=row)
        gx = (corners_xy[:, 0] - x0) / res  # col float
        gy = (corners_xy[:, 1] - y0) / res  # row float

        pts = np.stack([gx, gy], axis=1).astype(np.int32)  # (8, 2) as col, row
        hull = cv2.convexHull(pts)
        cv2.fillConvexPoly(raw, hull, 255)

    # --- inflate: dilate raw by ceil(robot_radius / res) cells
    return _inflated(raw, res, (x0, y0), robot_radius)
