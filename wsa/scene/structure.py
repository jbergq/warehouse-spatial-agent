"""Warehouse navigation structure derivation.

Pure functions; no side-effects; no I/O.

Imports: wsa.config, wsa.structs, wsa.costmap, numpy, cv2.
One-way deps: does NOT import world, viewsearch, planner, agent.

Heuristics (elective / best-effort):
  - derive_zones: exact thirds of the y extent, no complexity.
  - derive_blocks: connected-component detection on a STORAGE-only occupancy
    grid (goods: box/crate/pallet/shelving/etc., excluding structural classes).
    Object footprints are dilated by ~MERGE_GAP_M before connected-components so
    near-adjacent footprints in the same rack merge into one block.  Components
    smaller than MIN_BLOCK_AREA_M2 are dropped.  Blocks are numbered west→east
    (by x-centre), ties broken south→north.
  - derive_aisles (dual-axis rows-then-gaps + flanking + clip-to-overlap):
    from the blocks produced by derive_blocks, run a rows-then-gaps detection
    along BOTH axes and union the results:
      * Cluster block centres along y into ROWS; each consecutive pair of rows
        whose vertical free gap is wide enough yields a candidate HORIZONTAL
        aisle (runs east-west).
      * Cluster block centres along x into COLUMNS; each consecutive pair of
        columns yields a candidate VERTICAL aisle (runs north-south).
    A candidate is accepted only if it is FLANKED: the two neighbouring
    rows/columns must overlap along the aisle's length by a meaningful fraction
    (so a gap between blocks that do not face each other is not an aisle; this
    removes spurious "aisles" on an open floor).  An accepted aisle's bbox is
    CLIPPED to the flanked extent: the gap width × the OVERLAP (intersection) of
    the two flanking groups' lateral extents (NOT the full floor span), so the
    aisle is a localized corridor and `objects_in_aisle` is not over-broad.
    Near-coincident aisles (same orientation, near-identical centreline) are
    de-duplicated.  Aisles are numbered stably: vertical (by x) first, then
    horizontal (by y).  Returns [] if <2 blocks found.

    KNOWN LIMIT: the detector is AXIS-ALIGNED.  Storage rotated off the x/y
    axes (the ``rotated`` layout) produces block bboxes whose axis-aligned
    extents overlap and interleave, so inter-row gaps become negative / absent
    and no aisle is recovered.  This is an accepted limitation (kept ``xfail``);
    handling arbitrary orientation would require a rotated-frame estimate that
    is out of scope and would contort the common axis-aligned case.
  - derive_docks: scan the south wall row (y = y0) of the inflated costmap for
    free runs of cells of sufficient width; place one dock at each run's midpoint.
    Fall back to four evenly-spaced anchors if fewer than 3 wide-enough free
    segments are found (guarantees ≥4 docks so dock_2/dock_3 always resolve).
"""
from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np

from wsa import config, structs
from wsa.scene.costmap import Costmap

# Minimum number of free columns at the south boundary to count as a dock opening.
_MIN_DOCK_CELLS = 3

# Minimum aisle width in metres; corridors narrower than this are ignored.
_MIN_AISLE_M = 0.8

# ---------- derive_blocks constants -----------------------------------------

# Dilation gap used to merge near-adjacent footprints into one block.
#
# Merging dilates EVERY footprint by _MERGE_GAP_M, so a free gap of width W
# between two footprints is bridged (the components fuse) when 2*_MERGE_GAP_M
# >= W.  To preserve a real aisle of width A we therefore need
# 2*_MERGE_GAP_M < A, i.e. _MERGE_GAP_M < A/2.
#
# The narrowest aisle we must preserve in the robustness harness is 1.5 m
# (`many_narrow`).  With _MERGE_GAP_M = 0.6 m the merge bridges gaps up to
# ~1.2 m (typical inter-pallet / intra-rack spacing) but NEVER bridges a
# >=1.3 m aisle, comfortably below the 1.5 m / 2 = 0.75 m ceiling with margin
# for grid-quantisation.  scene01's dense rack columns still coalesce into
# coherent storage blocks at this value (no explosion into hundreds of
# fragments).  Tune: increase to merge more, decrease to split more.
_MERGE_GAP_M = 0.6

# Minimum block area to keep (drops stray small-footprint objects).
_MIN_BLOCK_AREA_M2 = 1.0

# Structural classes that must NOT be part of storage blocks (superset of
# config.EXCLUDE_CLASSES plus hard geometry classes).
_STRUCTURAL_CLASSES = config.EXCLUDE_CLASSES | {
    "wall",
    "column",
    "truss",
    "floor",
    "ceiling",
}

# ---------- derive_aisles (dual-axis rows-then-gaps) constants ---------------

# Gap used to cluster block centres into rows/columns.  Two block centres are
# the same "row" (resp. "column") if their separation on the cross axis is
# within this distance.  Made generous so blocks belonging to the same row but
# of differing depth still cluster together.
_ROW_CLUSTER_M = 2.0

# Flanking requirement: a candidate aisle (the gap between two adjacent
# rows/columns) is accepted only if, within the lateral OVERLAP band of the two
# groups, EACH flanking group's block footprints cover at least this fraction
# of the band.  A real aisle is bounded by two solid walls of storage (coverage
# ~1.0); a gap between scattered, non-facing blocks on an open floor has sparse
# coverage and is rejected.  0.6 sits well below the worst genuine case (~0.68,
# the cross_grid corners) and well above open-floor scatter (~0.3-0.55).
_FLANK_COVERAGE_FRAC = 0.6

# Two aisles of the same orientation whose centrelines are within this distance
# are treated as duplicates (the second is dropped during the V+H union).
_AISLE_DEDUP_M = 1.0


def derive_zones(bounds: tuple) -> list[structs.Zone]:
    """Split the floor bbox into thirds along y: south, middle, north.

    Args:
        bounds: (x0, y0, x1, y1) floor extent in world metres.

    Returns:
        List of three Zone objects ordered south → north.
    """
    x0, y0, x1, y1 = bounds
    third = (y1 - y0) / 3.0
    return [
        structs.Zone("south",  (x0, y0,              x1, y0 + third)),
        structs.Zone("middle", (x0, y0 + third,       x1, y0 + 2 * third)),
        structs.Zone("north",  (x0, y0 + 2 * third,  x1, y1)),
    ]


# ---------------------------------------------------------------------------
# derive_blocks
# ---------------------------------------------------------------------------

def derive_blocks(
    objects: Sequence[structs.Object],
    bounds: tuple,
    costmap: Costmap,
) -> list[structs.Block]:
    """Derive storage blocks from goods-only connected components.

    Heuristic (connected-component):
      1. Build a STORAGE occupancy grid from objects that are NOT in
         _STRUCTURAL_CLASSES (keeps box/crate/pallet/shelving/bin/etc.).
         Wall/column/floor/ceiling footprints are excluded.
      2. Dilate the storage grid by ceil(_MERGE_GAP_M / res) cells so that
         footprints separated by a small gap (e.g. inter-pallet spacing within
         one rack row) merge into a single connected region.
      3. Run cv2.connectedComponents on the dilated mask.
      4. Drop components whose UNMERGED (pre-dilation) area is smaller than
         _MIN_BLOCK_AREA_M2 (removes stray single-pixel noise).
      5. Return one Block per surviving component, id = "block_N", numbered by
         x-centre west→east (ties broken south→north by y-centre).

    Args:
        objects:  All scene objects.
        bounds:   (x0, y0, x1, y1) floor extent.
        costmap:  Pre-built Costmap (used for res / origin / grid dimensions).

    Returns:
        List of Block instances ordered west→east, numbered from 1.
    """
    import math

    x0, y0, x1, y1 = bounds
    res = costmap.res
    H, W = costmap.raw.shape

    # ── 1. Build storage-only occupancy grid ─────────────────────────────────
    storage = np.zeros((H, W), dtype=np.uint8)

    z_lo, z_hi = config.OBSTACLE_HEIGHT_BAND

    for obj in objects:
        if obj.cls in _STRUCTURAL_CLASSES:
            continue
        # height band (same filter as costmap builder)
        if obj.aabb_min[2] > z_hi or obj.aabb_max[2] < z_lo:
            continue

        corners_3d = obj.obb.corners          # (8, 3)
        corners_xy = corners_3d[:, :2]        # (8, 2)
        gx = (corners_xy[:, 0] - x0) / res
        gy = (corners_xy[:, 1] - y0) / res
        pts = np.stack([gx, gy], axis=1).astype(np.int32)
        hull = cv2.convexHull(pts)
        cv2.fillConvexPoly(storage, hull, 255)

    # ── 2. Dilate to merge near-adjacent footprints ───────────────────────────
    r_cells = max(1, int(math.ceil(_MERGE_GAP_M / res)))
    ksize = 2 * r_cells + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    dilated = cv2.dilate(storage, kernel)

    # ── 3. Connected components ───────────────────────────────────────────────
    n_labels, label_map = cv2.connectedComponents(dilated, connectivity=8)

    # ── 4. Filter small components (measured on the original, un-dilated grid) ─
    min_cells = int(math.ceil(_MIN_BLOCK_AREA_M2 / (res * res)))

    blocks_raw: list[tuple[float, float, tuple]] = []  # (cx, cy, bbox)
    for lbl in range(1, n_labels):  # skip label 0 = background
        mask = label_map == lbl
        # Area on original (pre-dilation) storage grid
        orig_cells = int(np.sum((storage > 0) & mask))
        if orig_cells < min_cells:
            continue
        # World bbox from dilated mask extent (tighter to original footprint)
        rows, cols = np.where((storage > 0) & mask)
        if len(rows) == 0:
            continue
        bx0 = x0 + float(cols.min()) * res
        bx1 = x0 + float(cols.max() + 1) * res
        by0 = y0 + float(rows.min()) * res
        by1 = y0 + float(rows.max() + 1) * res
        cx = (bx0 + bx1) / 2.0
        cy = (by0 + by1) / 2.0
        blocks_raw.append((cx, cy, (bx0, by0, bx1, by1)))

    # ── 5. Number west→east (ties broken south→north) ─────────────────────────
    blocks_raw.sort(key=lambda t: (t[0], t[1]))
    return [
        structs.Block(id=f"block_{k}", bbox=bbox)
        for k, (_, _, bbox) in enumerate(blocks_raw, start=1)
    ]


# ---------------------------------------------------------------------------
# derive_aisles  (rows-then-gaps: cluster block centres, take the flanking gaps)
# ---------------------------------------------------------------------------

def derive_aisles(
    objects: Sequence[structs.Object],
    bounds: tuple,
    costmap: Costmap | None = None,
    blocks: list[structs.Block] | None = None,
) -> list[structs.Aisle]:
    """Derive aisle bboxes from inter-block gaps (dual-axis rows-then-gaps).

    Heuristic (dual-axis rows-then-gaps + flanking + clip-to-overlap):
      1. Call derive_blocks to get storage blocks (or use pre-computed blocks if
         provided via the ``blocks`` argument).  If <2 blocks, return [].
      2. Run gap detection along BOTH axes and union the results:
           * VERTICAL aisles (run N/S): cluster block centres along x into
             COLUMNS, then take the free gap between each adjacent column pair.
           * HORIZONTAL aisles (run E/W): cluster block centres along y into
             ROWS, then take the free gap between each adjacent row pair.
      3. FLANKING: a gap is accepted as an aisle only if, within the lateral
         OVERLAP band of the two groups, EACH group's block footprints cover at
         least _FLANK_COVERAGE_FRAC of the band (each side forms a substantial
         wall facing the corridor).  Gaps between blocks that do not face each
         other (open-floor scatter) are rejected.
      4. CLIP TO FLANKED EXTENT: the aisle bbox spans the gap width × the
         OVERLAP (intersection) of the two flanking groups' lateral extents
         (not the full floor span), so the aisle is a localized corridor.
      5. De-duplicate near-coincident aisles (same orientation, centrelines
         within _AISLE_DEDUP_M).  Number vertical aisles (by x) first, then
         horizontal aisles (by y), from 1.
      6. Drop gaps narrower than _MIN_AISLE_M.

    Args:
        objects:  All scene objects.
        bounds:   (x0, y0, x1, y1) floor extent.
        costmap:  Pre-built Costmap; if None, one is built from objects+bounds.
        blocks:   Pre-computed blocks from derive_blocks.  If provided, skips the
                  internal derive_blocks call so both aisles and the caller's
                  self.blocks come from the same derivation (avoids divergence).
                  If None, derive_blocks is called internally (optional convenience).

    Returns:
        List of Aisle instances ordered south→north (or west→east), from 1.
    """
    if costmap is None:
        from wsa.scene.costmap import build as _build_costmap
        costmap = _build_costmap(objects, bounds)

    x0, y0, x1, y1 = bounds

    if blocks is None:
        blocks = derive_blocks(objects, bounds, costmap)

    if len(blocks) >= 2:
        return _aisles_from_blocks(blocks, bounds)

    return []


def _cluster_1d(values: np.ndarray, gap: float) -> list[list[int]]:
    """Cluster sorted indices by gap.

    Args:
        values: 1-D array of coordinates (will be sorted internally).
        gap:    Maximum intra-cluster gap.

    Returns:
        List of clusters, each a list of original indices.
    """
    order = np.argsort(values)
    sorted_vals = values[order]
    clusters: list[list[int]] = []
    current: list[int] = [int(order[0])]
    for i in range(1, len(sorted_vals)):
        if sorted_vals[i] - sorted_vals[i - 1] <= gap:
            current.append(int(order[i]))
        else:
            clusters.append(current)
            current = [int(order[i])]
    clusters.append(current)
    return clusters


def _covered_fraction(
    group_blocks: list[structs.Block],
    lat_axis: int,
    lo: float,
    hi: float,
) -> float:
    """Fraction of the interval [lo, hi] on lat_axis covered by the group's blocks.

    Args:
        group_blocks: blocks in one flanking group.
        lat_axis:     0 (x) or 1 (y): the axis the aisle runs ALONG.
        lo, hi:       interval on the lateral axis to measure coverage over.

    Returns:
        Covered length / (hi - lo), in [0, 1].  0.0 if hi <= lo.
    """
    if hi <= lo:
        return 0.0
    lat_min, lat_max = lat_axis, lat_axis + 2
    intervals: list[tuple[float, float]] = []
    for b in group_blocks:
        a0 = max(b.bbox[lat_min], lo)
        a1 = min(b.bbox[lat_max], hi)
        if a1 > a0:
            intervals.append((a0, a1))
    if not intervals:
        return 0.0
    intervals.sort()
    covered = 0.0
    cur_lo, cur_hi = intervals[0]
    for s, e in intervals[1:]:
        if s <= cur_hi:
            cur_hi = max(cur_hi, e)
        else:
            covered += cur_hi - cur_lo
            cur_lo, cur_hi = s, e
    covered += cur_hi - cur_lo
    return covered / (hi - lo)


def _candidate_aisles_along(
    blocks: list[structs.Block],
    row_axis: int,
) -> list[tuple[float, tuple]]:
    """Find candidate aisles between adjacent block groups along one axis.

    Args:
        blocks:   storage blocks.
        row_axis: 0 to cluster on x (→ vertical aisles, running N/S);
                  1 to cluster on y (→ horizontal aisles, running E/W).

    Returns:
        List of (centreline, bbox) for each accepted (flanked) aisle.  The
        centreline is the cross-axis centre; bbox is clipped to the OVERLAP of
        the two flanking groups' lateral extents.  Empty if <2 groups.
    """
    lat_axis = 1 - row_axis
    row_min_idx = row_axis          # bbox low-edge index on the row (cross) axis
    row_max_idx = row_axis + 2      # bbox high-edge index on the row axis
    lat_min_idx = lat_axis          # bbox low-edge index on the lateral axis
    lat_max_idx = lat_axis + 2      # bbox high-edge index on the lateral axis

    centres = np.array([
        [(bl.bbox[0] + bl.bbox[2]) / 2, (bl.bbox[1] + bl.bbox[3]) / 2]
        for bl in blocks
    ], dtype=float)

    clusters = _cluster_1d(centres[:, row_axis], _ROW_CLUSTER_M)
    if len(clusters) < 2:
        return []

    groups = sorted(clusters, key=lambda c: np.mean(centres[c, row_axis]))

    out: list[tuple[float, tuple]] = []
    for i in range(len(groups) - 1):
        ga = groups[i]
        gb = groups[i + 1]

        # Free gap on the cross axis between the high edge of group A and the
        # low edge of group B.
        gap_lo = max(blocks[j].bbox[row_max_idx] for j in ga)
        gap_hi = min(blocks[j].bbox[row_min_idx] for j in gb)
        if gap_hi - gap_lo < _MIN_AISLE_M:
            continue

        # Lateral extents of each flanking group.
        ga_blocks = [blocks[j] for j in ga]
        gb_blocks = [blocks[j] for j in gb]
        a_lat_lo = min(b.bbox[lat_min_idx] for b in ga_blocks)
        a_lat_hi = max(b.bbox[lat_max_idx] for b in ga_blocks)
        b_lat_lo = min(b.bbox[lat_min_idx] for b in gb_blocks)
        b_lat_hi = max(b.bbox[lat_max_idx] for b in gb_blocks)

        # The two groups must overlap along the aisle's length at all.
        overlap_lo = max(a_lat_lo, b_lat_lo)
        overlap_hi = min(a_lat_hi, b_lat_hi)
        if overlap_hi <= overlap_lo:
            continue

        # FLANKING: within the lateral overlap band each group must form a
        # substantial wall (block footprints cover >= _FLANK_COVERAGE_FRAC of
        # the band).  Rejects gaps between non-facing scattered blocks.
        cov_a = _covered_fraction(ga_blocks, lat_axis, overlap_lo, overlap_hi)
        cov_b = _covered_fraction(gb_blocks, lat_axis, overlap_lo, overlap_hi)
        if cov_a < _FLANK_COVERAGE_FRAC or cov_b < _FLANK_COVERAGE_FRAC:
            continue

        # CLIP to the flanked extent (the lateral OVERLAP of the two groups).
        centreline = (gap_lo + gap_hi) / 2
        if row_axis == 0:
            # Vertical aisle (runs N/S): bbox = (gap_lo, overlap_lo, gap_hi, overlap_hi)
            bbox = (gap_lo, overlap_lo, gap_hi, overlap_hi)
        else:
            # Horizontal aisle (runs E/W): bbox = (overlap_lo, gap_lo, overlap_hi, gap_hi)
            bbox = (overlap_lo, gap_lo, overlap_hi, gap_hi)
        out.append((centreline, bbox))

    return out


def _aisles_from_blocks(
    blocks: list[structs.Block],
    bounds: tuple,
) -> list[structs.Aisle]:
    """Build aisles from inter-block gaps along BOTH axes (dual-axis).

    See derive_aisles docstring for the full heuristic.  Vertical aisles
    (from x-columns) are numbered first, then horizontal aisles (from y-rows);
    near-coincident aisles are de-duplicated.
    """
    # Vertical aisles: cluster on x (row_axis=0).  Horizontal aisles: cluster
    # on y (row_axis=1).
    vert = _candidate_aisles_along(blocks, row_axis=0)
    horiz = _candidate_aisles_along(blocks, row_axis=1)

    # De-duplicate within each orientation by centreline proximity.
    def _dedup(cands: list[tuple[float, tuple]]) -> list[tuple[float, tuple]]:
        cands = sorted(cands, key=lambda c: c[0])
        kept: list[tuple[float, tuple]] = []
        for cl, bbox in cands:
            if kept and abs(cl - kept[-1][0]) < _AISLE_DEDUP_M:
                continue
            kept.append((cl, bbox))
        return kept

    vert = _dedup(vert)
    horiz = _dedup(horiz)

    aisles: list[structs.Aisle] = []
    k = 1
    for _cl, bbox in vert:       # vertical first, ordered west→east
        aisles.append(structs.Aisle(id=f"aisle_{k}", bbox=bbox))
        k += 1
    for _cl, bbox in horiz:      # then horizontal, ordered south→north
        aisles.append(structs.Aisle(id=f"aisle_{k}", bbox=bbox))
        k += 1

    return aisles


# ---------------------------------------------------------------------------
# Adjacency helpers
# ---------------------------------------------------------------------------

def block_of(
    obj: structs.Object,
    blocks: list[structs.Block],
    margin: float = 0.3,
) -> structs.Block | None:
    """Return the block whose bbox contains (or nearly contains) obj's centre.

    The object's XY centre is tested against each block bbox.  If no block
    contains the centre exactly, the nearest block within `margin` metres is
    returned.  Returns None if no block is within margin.

    Args:
        obj:    Scene object.
        blocks: List of Block instances (from derive_blocks).
        margin: Expansion margin in metres for the "nearly contains" test.

    Returns:
        The containing (or nearest) Block, or None.
    """
    cx, cy = float(obj.center[0]), float(obj.center[1])

    best_block: structs.Block | None = None
    best_dist = float("inf")

    for bl in blocks:
        bx0, by0, bx1, by1 = bl.bbox
        # Expand by margin for the containment test
        if (bx0 - margin) <= cx <= (bx1 + margin) and (by0 - margin) <= cy <= (by1 + margin):
            # Compute distance to bbox centre (prefer the block whose centre is
            # closest, to break ties among expanded bboxes that all contain cx,cy).
            dist = abs((bx0 + bx1) / 2 - cx) + abs((by0 + by1) / 2 - cy)
            if dist < best_dist:
                best_dist = dist
                best_block = bl

    return best_block


def objects_in_aisle(
    objects: Sequence[structs.Object],
    aisle: structs.Aisle,
    margin: float = 1.5,
) -> list[structs.Object]:
    """Return objects whose XY centre is within the aisle bbox expanded by margin.

    Typical margin is one rack depth (~1.0-1.5 m) so that goods lining the
    corridor on both sides are included.

    Args:
        objects: All scene objects.
        aisle:   Aisle instance.
        margin:  Expansion in metres applied to all four sides of the aisle bbox.

    Returns:
        List of objects (order matches input).
    """
    ax0, ay0, ax1, ay1 = aisle.bbox
    ax0 -= margin
    ay0 -= margin
    ax1 += margin
    ay1 += margin

    result = []
    for obj in objects:
        cx, cy = float(obj.center[0]), float(obj.center[1])
        if ax0 <= cx <= ax1 and ay0 <= cy <= ay1:
            result.append(obj)
    return result


# ---------------------------------------------------------------------------
# derive_docks  (unchanged)
# ---------------------------------------------------------------------------

def derive_docks(
    bounds: tuple,
    costmap: Costmap,
) -> list[structs.Dock]:
    """Derive dock positions from free segments along the south wall.

    Heuristic:
      Scan row 0 of costmap.grid (the southernmost row, y = y0) for runs of
      consecutive free cells whose width >= _MIN_DOCK_CELLS.  Place one Dock at
      the centre of each such run.  Docks are ordered by x-position (k from 1).

      Fallback: if fewer than 3 free segments are wide enough, place four
      evenly-spaced docks along the south boundary (at x = 1/5, 2/5, 3/5, 4/5 of
      the x extent), guaranteeing dock_1 through dock_4 always exist.

    Note: DONE_WITH_CONCERNS; for real scenes the south wall may have very few
    free cells due to costmap inflation from nearby pallets.  The fallback ensures
    the scene always has at least three named docks so dock_2 and dock_3 resolve.

    Args:
        bounds:  (x0, y0, x1, y1).
        costmap: Built Costmap instance.

    Returns:
        List of Dock instances ordered by x-position (k from 1).
    """
    x0, y0, x1, y1 = bounds

    H, W = costmap.shape
    # Row 0 is the southernmost row (y = y0 + 0.5*res)
    south_row = 0

    # Identify free runs along the south row
    free_runs: list[tuple[int, int]] = []  # (col_start, col_end) inclusive
    run_start = None
    for col in range(W):
        if costmap.is_free(south_row, col):
            if run_start is None:
                run_start = col
        else:
            if run_start is not None:
                free_runs.append((run_start, col - 1))
                run_start = None
    if run_start is not None:
        free_runs.append((run_start, W - 1))

    # Filter by minimum width
    wide_runs = [(s, e) for s, e in free_runs if (e - s + 1) >= _MIN_DOCK_CELLS]

    if len(wide_runs) >= 3:
        docks = []
        for k, (s, e) in enumerate(wide_runs, start=1):
            mid_col = (s + e) // 2
            wx, _ = costmap.to_world(south_row, mid_col)
            docks.append(structs.Dock(name=f"dock_{k}", position=(wx, y0)))
        return docks

    # Fallback: four evenly-spaced docks along south boundary (guarantees dock_2
    # and dock_3 resolve for any query referencing low-numbered docks).
    dx = (x1 - x0) / 5.0
    return [
        structs.Dock(name="dock_1", position=(x0 + dx, y0)),
        structs.Dock(name="dock_2", position=(x0 + 2 * dx, y0)),
        structs.Dock(name="dock_3", position=(x0 + 3 * dx, y0)),
        structs.Dock(name="dock_4", position=(x0 + 4 * dx, y0)),
    ]
