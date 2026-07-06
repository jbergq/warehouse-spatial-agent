"""Lane: a staging-layout calculator (Scene API, additive).

A VALUE class, NOT a world entity: it computes WHERE to set down a set of units
(clustered, order-aware, non-blocking) and returns positions. It never mutates the scene,
forks, or persists; the agent applies the positions with scene.move/place. Two packings:
  row   : units short-side-to-front, side-by-side, with a front access strip; ANY-ORDER pickable.
  queue : units end-to-end, single file, one open access end; ORDER-dependent (LIFO), compact.

Built by Scene.lane(units, ...). Lane-local frame: u = along the lane axis, v = across it
(toward the access region). phi = a unit's LONG-axis angle relative to the lane axis.
Spec: docs/superpowers/specs/2026-06-30-staging-lane-primitive-design.md.

Imports: numpy + math. (Field/Region reached lazily in place().)
"""
from __future__ import annotations

import math

import cv2
import numpy as np


def _aabb_extents(long_side: float, short_side: float, phi: float) -> tuple[float, float]:
    """AABB (u_extent, v_extent) of a long×short rectangle whose LONG axis is at angle `phi`
    (rad) to the u-axis. Exact at 0/90°, conservative (over-large) otherwise."""
    c, s = abs(math.cos(phi)), abs(math.sin(phi))
    return long_side * c + short_side * s, long_side * s + short_side * c


def _zero_shift(a: np.ndarray, dr: int, dc: int) -> np.ndarray:
    """Shift a 2-D array by (dr, dc) cells, filling revealed edge cells with False. This is the
    zero-fill analogue of np.roll (which WRAPS at the edges instead, incorrectly pulling
    fit-mask values from the opposite border into a footprint-mask computation near an edge)."""
    out = np.zeros_like(a)
    H, W = a.shape
    r0, r1 = max(0, dr), min(H, H + dr)
    c0, c1 = max(0, dc), min(W, W + dc)
    sr0, sr1 = max(0, -dr), min(H, H - dr)
    sc0, sc1 = max(0, -dc), min(W, W - dc)
    if r1 > r0 and c1 > c0:
        out[r0:r1, c0:c1] = a[sr0:sr1, sc0:sc1]
    return out


def _snap_free(cm, tr: int, tc: int) -> tuple[int, int]:
    """Snap (tr, tc) to the nearest FREE cell if it's occupied. `near=` is usually an Entity
    (e.g. the buried pallet being staged for); Scene._point resolves to its CENTRE, which sits
    ON that entity's own occupied footprint. Left unsnapped, an occupied source cell zeroes out
    both rankings: _rank_l2's reachability filter keys off the source's component label (0 for
    every occupied cell, indistinguishable from "off the grid"), and _rank's geodesic_field never
    starts a search from an occupied source (its whole field stays inf); both silently no-op to
    a reachability-unfiltered / route-blind straight-line fallback instead of actually engaging.
    Out-of-bounds is left as-is; `cm.in_bounds` / geodesic_field's own bounds check already
    handle that safely downstream."""
    if not cm.in_bounds(tr, tc) or cm.is_free(tr, tc):
        return tr, tc
    nr, nc = cm.nearest_free()[tr, tc]
    return int(nr), int(nc)


def _slot_sides(slot) -> tuple[float, float]:
    """(long_side, short_side) of a slot's unit, from an Entity or a (w,l,...) spec/tuple."""
    u = slot["unit"]
    if hasattr(u, "length") and hasattr(u, "width"):
        return float(u.length), float(u.width)
    # the unit was a numeric (w, lng, ...) spec stored as a tuple
    w, lng = float(u[0]), float(u[1])
    return max(w, lng), min(w, lng)


class Lane:
    """A computed staging layout. Inspect .length/.width/.size/.slots; resolve absolute
    positions via .place(field, near=, avoid=, heading=). Pure: never mutates the scene."""
    __slots__ = ("_specs", "pack", "gap", "reach", "length", "width", "_slots")

    def __init__(self, specs, pack: str = "row", gap: float = 0.3, reach: float = 1.0):
        if pack not in ("row", "queue"):
            raise ValueError(f"pack must be 'row' or 'queue', got {pack!r}")
        self._specs = [tuple(s) for s in specs]
        self.pack = pack
        self.gap = float(gap)
        self.reach = float(reach)
        self._layout()

    @property
    def count(self) -> int:
        return len(self._specs)

    @property
    def size(self) -> tuple[float, float]:
        return (self.length, self.width)

    @property
    def slots(self) -> list:
        """[{unit, u, v, heading_deg}] in input (offload) order; heading_deg = the unit's
        LONG-axis angle relative to the lane axis."""
        return [dict(s) for s in self._slots]

    def _layout(self) -> None:
        default_phi = math.pi / 2 if self.pack == "row" else 0.0
        ext = []   # (a=along u, c=across v, phi) per unit
        for long_side, short_side, phi_deg, _unit in self._specs:
            phi = math.radians(phi_deg) if phi_deg is not None else default_phi
            a, c = _aabb_extents(long_side, short_side, phi)
            ext.append((a, c, phi))
        cmax = max((c for _, c, _ in ext), default=0.0)
        units = [u for *_, u in self._specs]
        if self.pack == "row":
            self.width = cmax + self.reach          # back line at v=0; front strip beyond cmax
            slots, u = [], 0.0
            for (a, c, phi), unit in zip(ext, units):
                slots.append({"unit": unit, "u": u + a / 2, "v": c / 2,
                              "heading_deg": math.degrees(phi)})
                u += a + self.gap
            self.length = max(0.0, u - self.gap)
        else:  # queue: lay from the open end (u=reach) in REVERSE offload order
            self.width = cmax
            pos: dict[int, float] = {}
            u = self.reach
            for i in reversed(range(len(ext))):     # last spec (bottom) nearest the open end
                a = ext[i][0]
                pos[i] = u + a / 2
                u += a + self.gap
            self.length = max(self.reach, u - self.gap)
            slots = [{"unit": units[i], "u": pos[i], "v": self.width / 2,
                      "heading_deg": math.degrees(ext[i][2])} for i in range(len(ext))]
        self._slots = slots

    def place(self, field, *, near=None, avoid=(), heading=None, rank="l2"):
        """Resolve the lane to absolute world positions inside `field` (a Field from
        scene.free_space(...)), ranked nearest to `near`, with every unit AND the access
        region on clear floor and out of every `avoid` region. Returns an ordered list
        [{unit, point, heading_deg}] in APPLY (offload) order, or None if it cannot seat.
        `rank` selects the distance used to order candidate anchors: "l2" (straight-line,
        reachability-filtered) is the default; "route" ranks by a bounded geodesic
        (shortest free-floor route) field instead, preferring a directly-accessible spot
        over one that is merely straight-line-close but around a rack (falls back to "l2"
        when nothing near `near` is routable). Pure: moves nothing."""
        scene = field._s
        avoid_regs = [scene._as_region(a) for a in avoid]
        # candidate lane headings (deg): the given one, else the world axes
        headings = [float(heading)] if heading is not None else [0.0, 90.0]
        lc = np.array([self.length / 2.0, self.width / 2.0])
        tgt = scene._point(near) if near is not None else None
        # gather every valid anchor cell across all headings; the mask is EXACT (every unit
        # + the access region fits, off avoid), so the nearest one that survives _resolve_at's
        # re-check (belt-and-suspenders for the round-vs-floor cell-shift nuance around cell
        # centres) is the true nearest satisfiable placement, not an approximation.
        # Vectorized (as Field.spots(near=) is): gather rows/cols/heading-index as numpy arrays
        # across ALL candidates at once instead of a Python list of per-cell tuples, so the
        # subsequent ranking sorts arrays (np.argsort) rather than Python-`sorted`-ing a list;
        # candidate counts are now unbounded (every valid-anchor cell, both headings).
        Rs = []
        rows_parts, cols_parts, hidx_parts = [], [], []
        for hi, th_deg in enumerate(headings):
            th = math.radians(th_deg)
            ca, sa = math.cos(th), math.sin(th)
            Rs.append(np.array([[ca, -sa], [sa, ca]]))
            rc = np.argwhere(self._valid_anchor_mask(field, avoid_regs, th_deg))
            if len(rc):
                rows_parts.append(rc[:, 0])
                cols_parts.append(rc[:, 1])
                hidx_parts.append(np.full(len(rc), hi, dtype=np.intp))
        if not rows_parts:
            return None
        rows = np.concatenate(rows_parts)
        cols = np.concatenate(cols_parts)
        hidx = np.concatenate(hidx_parts)
        order = self._rank(field, rows, cols, tgt, rank)
        cm = field._cm
        ox, oy = cm.origin
        res = cm.res
        for i in order:
            r, c, hi = int(rows[i]), int(cols[i]), int(hidx[i])
            th_deg = headings[hi]
            anchor = np.array((ox + (c + 0.5) * res, oy + (r + 0.5) * res), float)
            placed = self._resolve_at(anchor, Rs[hi], th_deg, lc, field, avoid_regs)
            if placed is not None:
                return placed
        return None

    def _rank(self, field, rows, cols, tgt, rank):
        """Dispatch to the requested ranking. Returns an index array into `rows`/`cols`
        (nearest-first). "route" orders anchors by a bounded geodesic (shortest free-floor
        route) field from `tgt`, so a spot around a rack corner ranks behind one that is
        directly accessible even if farther as the crow flies; falls back to "l2" when `tgt`
        is None or nothing near it is routable (occluded target, or the geodesic search never
        reached any candidate)."""
        if rank != "route" or tgt is None:
            return self._rank_l2(field, rows, cols, tgt)
        from wsa.scene import planner
        cm = field._cm
        tr, tc = cm.to_grid(float(tgt[0]), float(tgt[1]))
        # `near` is often an Entity, whose centre sits ON its own occupied footprint; snap to
        # the nearest free cell so the geodesic search actually has a floor cell to start from
        # (an occupied source leaves the whole field `inf`, silently falling back to L2 below).
        tr, tc = _snap_free(cm, tr, tc)
        gfield = planner.geodesic_field(cm, (tr, tc), width=1.0, coarsen=4)   # coarse grid: ranking only
        gvals = gfield[rows, cols]
        finite = np.isfinite(gvals)
        if not finite.any():
            return self._rank_l2(field, rows, cols, tgt)                     # nothing routable near → L2 fallback
        idx = np.nonzero(finite)[0]
        return idx[np.argsort(gvals[idx])]

    def _rank_l2(self, field, rows, cols, tgt):
        """Order candidate anchors (index array into `rows`/`cols`) nearest-first by
        straight-line distance to `tgt`, dropping any not in the target's free connected
        component (unreachable pockets), e.g. a walled-off cell that happens to be closer as
        the crow flies but has no path from `tgt`."""
        n = len(rows)
        if tgt is None:
            return np.arange(n)
        cm = field._cm
        cc = cm.components()
        tr, tc = cm.to_grid(float(tgt[0]), float(tgt[1]))
        # snap an occupied source (typically an Entity target) to its nearest free cell first;
        # see _snap_free. Otherwise its component label is always 0 (indistinguishable from
        # "off the grid"), and reachability filtering below silently no-ops to unfiltered L2.
        tr, tc = _snap_free(cm, tr, tc)
        tlabel = int(cc[tr, tc]) if cm.in_bounds(tr, tc) else 0
        labels = cc[rows, cols]
        reach_mask = (labels == tlabel) if tlabel else np.zeros(n, dtype=bool)
        ox, oy = cm.origin
        res = cm.res
        xs = ox + (cols + 0.5) * res
        ys = oy + (rows + 0.5) * res
        d2 = (xs - tgt[0]) ** 2 + (ys - tgt[1]) ** 2
        idx = np.nonzero(reach_mask)[0] if reach_mask.any() else np.arange(n)  # fall back to all
        return idx[np.argsort(d2[idx])]

    def _resolve_at(self, anchor, R, th_deg, local_center, field, avoid_regs):
        """Try to seat the whole lane with its bbox centre at `anchor` (world), heading th_deg.
        Returns the placement list if every unit + the access region is clear & allowed, else None."""
        out = []
        for sl in self._slots:
            local = np.array([sl["u"], sl["v"]]) - local_center
            point = anchor + R @ local
            pt = (float(point[0]), float(point[1]))
            # the unit's world long-axis heading + its footprint AABB at that heading
            wh = th_deg + sl["heading_deg"]
            long_side, short_side = _slot_sides(sl)
            phi = math.radians(wh)
            w_bb, h_bb = _aabb_extents(long_side, short_side, phi)
            if not field.clear_at(pt, w_bb, h_bb, both=False):
                return None
            if any(r.contains(pt) for r in avoid_regs):
                return None
            out.append({"unit": sl["unit"], "point": pt, "heading_deg": wh})
        # access region clear: the strip/pocket in front, sampled at the lane's access centre
        if not self._access_clear(anchor, R, local_center, field, avoid_regs):
            return None
        return out

    def _access_clear(self, anchor, R, local_center, field, avoid_regs) -> bool:
        """The access region (front strip for row, end pocket for queue) must be clear floor
        and out of avoid. Sampled at its centre, sized to the lane's reach."""
        if self.pack == "row":
            local = np.array([self.length / 2.0, self.width - self.reach / 2.0]) - local_center
            aw, ah = self.length, self.reach
        else:  # queue end pocket at the open end (u≈reach/2)
            local = np.array([self.reach / 2.0, self.width / 2.0]) - local_center
            aw, ah = self.reach, self.width
        point = anchor + R @ local
        pt = (float(point[0]), float(point[1]))
        if any(r.contains(pt) for r in avoid_regs):
            return False
        # rotate the access rect by the lane heading via its AABB (both=False, oriented)
        th = math.atan2(R[1, 0], R[0, 0])
        w_bb, h_bb = _aabb_extents(max(aw, ah), min(aw, ah),
                                   th if aw >= ah else th + math.pi / 2)
        return field.clear_at(pt, w_bb, h_bb, both=False)

    def _footprint_rects(self, th_deg):
        """[(w_bb, h_bb, (dx, dy))]: each unit's AABB + the access region, as axis-aligned
        rects with their world-frame offset from the lane's bbox centre, at lane heading th_deg."""
        th = math.radians(th_deg)
        ca, sa = math.cos(th), math.sin(th)
        R = np.array([[ca, -sa], [sa, ca]])
        lc = np.array([self.length / 2.0, self.width / 2.0])
        rects = []
        for sl in self._slots:
            long_side, short_side = _slot_sides(sl)
            w_bb, h_bb = _aabb_extents(long_side, short_side, math.radians(th_deg + sl["heading_deg"]))
            off = R @ (np.array([sl["u"], sl["v"]]) - lc)
            rects.append((w_bb, h_bb, (float(off[0]), float(off[1]))))
        # access region (same rect _access_clear uses): row = front strip, queue = end pocket
        if self.pack == "row":
            aloc = np.array([self.length / 2.0, self.width - self.reach / 2.0])
            aw, ah = self.length, self.reach
        else:
            aloc = np.array([self.reach / 2.0, self.width / 2.0])
            aw, ah = self.reach, self.width
        awb, ahb = _aabb_extents(max(aw, ah), min(aw, ah), th if aw >= ah else th + math.pi / 2)
        off = R @ (aloc - lc)
        rects.append((awb, ahb, (float(off[0]), float(off[1]))))
        return rects

    def _valid_anchor_mask(self, field, avoid_regs, th_deg):
        """H×W bool: True at anchor cells where the WHOLE lane footprint (every unit's AABB
        at its offset, plus the access region) sits on clear floor and off every avoid region,
        for lane heading th_deg. Erosion distributes over union as intersection: the footprint
        is a union of pieces, so valid-anchors = the intersection of each piece's fit-mask,
        shifted from the piece's own centre back to the lane anchor.
        Note: with `avoid` present this requires the WHOLE footprint (every piece cell) to be
        off the keepout, stricter than _resolve_at's avoid check (which only tests each piece's
        CENTRE point), which is intended: the mask is meant to be a conservative pre-filter."""
        cm = field._cm
        free = np.asarray(field._m, bool)
        # bake avoid into the free mask: any cell whose CENTRE is in an avoid region is blocked.
        # restricted to each region's grid bbox (not the whole H×W); correct (still calls
        # reg.contains per candidate cell) but cheap, since avoid regions are typically small.
        if avoid_regs:
            free = free.copy()
            H, W = free.shape
            for reg in avoid_regs:
                x0, y0, x1, y1 = reg.bbox
                r0, c0 = cm.to_grid(min(x0, x1), min(y0, y1))
                r1, c1 = cm.to_grid(max(x0, x1), max(y0, y1))
                r0, r1 = max(0, r0), min(H - 1, r1)
                c0, c1 = max(0, c0), min(W - 1, c1)
                for r in range(r0, r1 + 1):
                    for c in range(c0, c1 + 1):
                        if free[r, c] and reg.contains(cm.to_world(r, c)):
                            free[r, c] = False
        src = free.astype(np.uint8)
        mask = np.ones_like(src, bool)
        for w_bb, h_bb, (dx, dy) in self._footprint_rects(th_deg):
            kx, ky = max(1, math.ceil(w_bb / cm.res)), max(1, math.ceil(h_bb / cm.res))
            fit = cv2.erode(src, np.ones((ky, kx), np.uint8)).astype(bool)   # cells where this rect (centred) fits
            # the piece sits at world offset (dx,dy) from the anchor → shift its fit-mask by
            # -offset. Zero-fill (not np.roll): wrapping would pull fit values from the FAR
            # border into cells near an edge, disagreeing with _resolve_at there. The shift must
            # FLOOR (matching to_grid, which _resolve_at's clear_at ultimately uses), not ROUND:
            # round() (banker's rounding) disagrees with floor() at exact half-cell offsets.
            dr = -math.floor(0.5 + dy / cm.res)
            dc = -math.floor(0.5 + dx / cm.res)
            mask &= _zero_shift(fit, dr, dc)
        return mask

    def __repr__(self) -> str:
        return f"<Lane {self.pack} n={self.count} {self.length:.1f}x{self.width:.1f}m>"
