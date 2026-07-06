"""Field: a world-registered raster mask over the floor (Scene API, additive).

A LEAF type: the agent never sees grid indices, resolution, or pixels. Every
method returns a float, a bool, a world (x, y) point, or a Region. Open floor is
not a Selection (it has no entities), which is why Field exists: constructed by
Scene.free_space(...).

Imports: wsa.spatial (Region), numpy, cv2. No higher layers.
"""
from __future__ import annotations

import math

import cv2
import numpy as np


class Field:
    """A boolean (H, W) mask aligned to its owning Scene's costmap."""
    __slots__ = ("_s", "_m", "_cm")

    def __init__(self, scene, mask):
        self._s = scene
        self._cm = scene._costmap
        self._m = np.asarray(mask, bool)

    # ----------------------------------------------------------------- metric --
    @property
    def area(self) -> float:
        """m² of the mask (cell count × res²)."""
        return float(self._m.sum()) * self._cm.res ** 2

    # --------------------------------------------------------------- placement --
    def _eroded(self, w: float, h: float, both: bool = True) -> np.ndarray:
        """Cells where a w×h (m) axis-aligned rectangle fits fully inside the mask.
        `both` (default) OR's the two 90°-rotated orientations (w×h and h×w); pass
        both=False to test ONLY the x=w, y=h orientation (for an already-oriented
        footprint whose axes are fixed). A surviving cell is the rectangle CENTRE."""
        res = self._cm.res
        src = self._m.astype(np.uint8)
        out = np.zeros_like(src)
        for kw, kh in ({(w, h), (h, w)} if both else {(w, h)}):
            kx, ky = max(1, math.ceil(kw / res)), max(1, math.ceil(kh / res))
            ker = np.ones((ky, kx), np.uint8)   # (rows=y, cols=x)
            out |= cv2.erode(src, ker)
        return out.astype(bool)

    def fits(self, w: float, h: float) -> bool:
        """Does an axis-aligned w×h (m) rectangle fit fully inside the mask anywhere?
        Both orientations are tried."""
        return bool(self._eroded(w, h).any())

    def place(self, w: float, h: float):
        """World CENTRE (x, y) of ONE spot where a w×h (m) rectangle fits (first-fit), else
        None. A convenience for when the location doesn't matter; when it DOES (stage a load
        nearby, in a zone, off the traffic lanes), use spots() and rank them yourself."""
        rc = np.argwhere(self._eroded(w, h))
        if not len(rc):
            return None
        r, c = rc[0]
        return self._cm.to_world(int(r), int(c))

    def spots(self, w: float, h: float, spacing: float | None = None,
              *, near=None, k: int | None = None) -> list:
        """All distinct world (x, y) centres where a w×h (m) rectangle fits: the CANDIDATE
        staging spots, for YOU to rank by whatever the task needs (nearest to a target, in a
        zone, farthest from the aisles, on the dock side, ...). The API returns the geometry;
        you choose the policy:
            spots = scene.free_space(clearance=0.6).spots(2.0, 1.2)
            best  = min(spots, key=lambda p: dist(p, target))     # e.g. nearest to the target
        Candidates are thinned to a grid of `spacing` m (default = max(w, h), so footprints
        don't overlap) to keep the list to distinct usable spots. Empty if nothing fits.
        With `near` given, returns the actual fitting cell-centres sorted nearest-first to that
        point/entity (UN-thinned, capped at `k`), for "stage as close to X as possible". Without
        `near`, returns the thinned distinct-grid candidates (default), for "give me spread options"."""
        rc = np.argwhere(self._eroded(w, h))
        if not len(rc):
            return []
        if near is not None:
            x0, y0 = self._s._point(near)
            res = self._cm.res
            ox, oy = self._cm.origin
            # vectorized to_world(): same formula, elementwise over ALL fitting cells in one
            # numpy pass (no per-cell Python loop, no self._cm.to_grid() flooring bias), so the
            # ranking key is bit-identical to calling to_world() per cell and measuring world
            # distance, just computed in a single array op instead of N python calls.
            xs = ox + (rc[:, 1] + 0.5) * res
            ys = oy + (rc[:, 0] + 0.5) * res
            d2 = (xs - float(x0)) ** 2 + (ys - float(y0)) ** 2
            if k is not None and k < len(rc):
                sel = np.argpartition(d2, k)[:k]                 # O(N) k-nearest, then order just those k
                sel = sel[np.argsort(d2[sel])]
            else:
                sel = np.argsort(d2)
            return [self._cm.to_world(int(r), int(c)) for r, c in rc[sel]]
        step = max(1, int(round((spacing or max(w, h)) / self._cm.res)))
        bins = rc // step                                   # collapse adjacent cells to one
        ncols = int(bins[:, 1].max()) + 1
        _, idx = np.unique(bins[:, 0] * ncols + bins[:, 1], return_index=True)
        return [self._cm.to_world(int(r), int(c)) for r, c in rc[idx]]

    def clear_at(self, point, w: float, h: float, both: bool = True) -> bool:
        """Would an axis-aligned w×h (m) rectangle CENTRED at `point` fit fully inside
        the free mask? The point-specific complement of fits()/place(), for use as a
        collision PRECHECK before move()/place() (which do not check). `both` (default)
        accepts either 90°-rotation of the rectangle; pass both=False to require the
        exact x=w, y=h orientation (a footprint already rotated to a fixed heading)."""
        x, y = self._s._point(point)
        row, col = self._cm.to_grid(float(x), float(y))
        if not self._cm.in_bounds(row, col):
            return False
        return bool(self._eroded(w, h, both=both)[row, col])

    # --------------------------------------------------------------- clearance --
    def clearance(self, target) -> float:
        """Metres to the nearest obstacle at a point/Entity (samples distance_field)."""
        x, y = self._s._point(target)
        row, col = self._cm.to_grid(float(x), float(y))
        if not self._cm.in_bounds(row, col):
            return 0.0
        return float(self._cm.distance_field()[row, col])

    # -------------------------------------------------------------- components --
    def _regions(self, min_area: float):
        """Connected mask components as Regions (bbox + centre), largest first."""
        from wsa.scene.scene import Region
        lab = self._cm.components() * self._m   # keep only free-component labels inside mask
        out = []
        for v in np.unique(lab):
            if v == 0:
                continue
            cells = lab == v
            area = float(cells.sum()) * self._cm.res ** 2
            if area < min_area:
                continue
            rows, cols = np.nonzero(cells)
            x0, y0 = self._cm.to_world(int(rows.min()), int(cols.min()))
            x1, y1 = self._cm.to_world(int(rows.max()), int(cols.max()))
            half = self._cm.res / 2
            bbox = (x0 - half, y0 - half, x1 + half, y1 + half)
            center = ((bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2)
            out.append((area, Region(self._s, f"open_{int(v)}", "open", bbox, center)))
        out.sort(key=lambda t: t[0], reverse=True)
        return [r for _, r in out]

    def largest_open(self):
        """Largest connected mask component as a Region (bbox + centre), else None.
        NOTE: the Region is the component's axis-aligned BOUNDING BOX, so .area may
        exceed the true free area for non-rectangular components."""
        rs = self._regions(0.0)
        return rs[0] if rs else None

    def components(self, min_area: float = 0.0) -> list:
        """Mask components as Regions, largest first (bounding-box Regions; see
        largest_open for the bbox-vs-true-area caveat)."""
        return self._regions(min_area)

    def __repr__(self):
        return f"<Field area={self.area:.1f}m² cells={int(self._m.sum())}>"
