"""Synthetic warehouse layout generator for aisle-derivation robustness testing.

Each layout is built as a list of structs.Object instances filling GT block
footprints with small box/crate/pallet OBBs, leaving GT aisle corridors free,
and surrounding the whole scene with wall objects.

Exported:
    GTAisle     -- named tuple recording ground-truth corridor geometry
    Layout      -- named tuple carrying objects + GT aisles + GT block bboxes
    make_layout -- factory for 8 layout kinds
    match_aisles   -- recall/precision against GT aisles
    match_blocks   -- recall/precision against GT block bboxes
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

from wsa import structs


# ─────────────────────────────────────────── ground-truth types ──


@dataclass(frozen=True)
class GTAisle:
    """Ground-truth corridor descriptor.

    orientation: "v" (vertical, runs N/S, blocked in x) or
                 "h" (horizontal, runs E/W, blocked in y).
    pos:  cross-axis centre: x-coordinate for "v", y-coordinate for "h".
    span: (lo, hi) extent along the aisle axis.
    width: corridor width in metres.
    """
    orientation: str   # "v" or "h"
    pos: float         # cross-axis centre (x for v, y for h)
    span: tuple        # (lo, hi) along the aisle axis
    width: float


class Layout(NamedTuple):
    objects: list           # list[structs.Object]
    bounds: tuple           # (x0, y0, x1, y1)
    gt_aisles: list         # list[GTAisle]
    gt_blocks: list         # list of (x0, y0, x1, y1) bboxes


# ─────────────────────────────────────────── OBB helpers ──

def _make_object(
    id_: str, cls: str,
    cx: float, cy: float, cz: float,
    hx: float, hy: float, hz: float,
    angle_deg: float = 0.0,
) -> structs.Object:
    """Create an axis-aligned (or slightly rotated) structs.Object.

    Args:
        id_, cls: identity fields
        cx, cy, cz: centre in world metres
        hx, hy, hz: half-sizes
        angle_deg: yaw rotation (degrees) around z-axis
    """
    center = np.array([cx, cy, cz], dtype=float)
    half_sizes = np.array([hx, hy, hz], dtype=float)
    # quaternion wxyz for rotation around z
    a = math.radians(angle_deg) / 2.0
    quat = np.array([math.cos(a), 0.0, 0.0, math.sin(a)], dtype=float)
    obb = structs.Obb(center=center, half_sizes=half_sizes, quat=quat)
    return structs.Object(
        id=id_,
        cls=cls,
        subclass="",
        obb=obb,
        aabb_min=center - half_sizes,
        aabb_max=center + half_sizes,
    )


# ─────────────────────────────────────────── block/wall builders ──

_OBJ_CLASSES = ["box", "crate", "pallet"]
_CELL_M = 1.0          # side of each storage-cell object
_CELL_H = 1.5          # height of each object
_WALL_THICK = 0.3      # wall half-thickness
_WALL_HEIGHT = 3.0     # wall half-height
_OBJ_Z = _CELL_H / 2  # object z-centre (sitting on floor)


def _fill_block(
    prefix: str,
    bx0: float, by0: float, bx1: float, by1: float,
    angle_deg: float = 0.0,
    start_id: int = 0,
) -> list[structs.Object]:
    """Fill a rectangular block footprint with a grid of small objects."""
    objs: list[structs.Object] = []
    w = bx1 - bx0
    h = by1 - by0
    nx = max(1, int(math.floor(w / _CELL_M)))
    ny = max(1, int(math.floor(h / _CELL_M)))
    cell_w = w / nx
    cell_h = h / ny
    idx = start_id
    for ix in range(nx):
        for iy in range(ny):
            cx = bx0 + (ix + 0.5) * cell_w
            cy = by0 + (iy + 0.5) * cell_h
            cls = _OBJ_CLASSES[(ix + iy) % len(_OBJ_CLASSES)]
            objs.append(_make_object(
                f"{prefix}_{idx}", cls,
                cx, cy, _OBJ_Z,
                cell_w / 2 * 0.85, cell_h / 2 * 0.85, _CELL_H / 2,
                angle_deg=angle_deg,
            ))
            idx += 1
    return objs


def _wall_perimeter(
    x0: float, y0: float, x1: float, y1: float,
    prefix: str = "wall",
) -> list[structs.Object]:
    """Build four wall objects around the scene perimeter."""
    cx = (x0 + x1) / 2
    cy = (y0 + y1) / 2
    hx = (x1 - x0) / 2
    hy = (y1 - y0) / 2
    return [
        # south wall
        _make_object(f"{prefix}_s", "wall", cx, y0, _WALL_HEIGHT, hx, _WALL_THICK, _WALL_HEIGHT),
        # north wall
        _make_object(f"{prefix}_n", "wall", cx, y1, _WALL_HEIGHT, hx, _WALL_THICK, _WALL_HEIGHT),
        # west wall
        _make_object(f"{prefix}_w", "wall", x0, cy, _WALL_HEIGHT, _WALL_THICK, hy, _WALL_HEIGHT),
        # east wall
        _make_object(f"{prefix}_e", "wall", x1, cy, _WALL_HEIGHT, _WALL_THICK, hy, _WALL_HEIGHT),
    ]


# ─────────────────────────────────────────── layout factories ──

def _layout_single_axis_grid(
    n_blocks: int = 3,
    block_w: float = 6.0,
    block_d: float = 8.0,
    aisle_w: float = 3.5,   # must be > 2*_MERGE_GAP_M+res = 3.1m to keep blocks separate
    margin: float = 2.0,
) -> Layout:
    """M block columns separated by (M-1) vertical aisles."""
    total_w = n_blocks * block_w + (n_blocks - 1) * aisle_w + 2 * margin
    total_h = block_d + 2 * margin
    x0, y0, x1, y1 = 0.0, 0.0, total_w, total_h
    by0 = y0 + margin
    by1 = by0 + block_d

    gt_aisles: list[GTAisle] = []
    gt_blocks: list[tuple] = []
    objs: list[structs.Object] = []
    idx = 0

    for i in range(n_blocks):
        bx0 = x0 + margin + i * (block_w + aisle_w)
        bx1 = bx0 + block_w
        gt_blocks.append((bx0, by0, bx1, by1))
        block_objs = _fill_block(f"b{i}", bx0, by0, bx1, by1, start_id=idx)
        idx += len(block_objs)
        objs.extend(block_objs)
        if i < n_blocks - 1:
            aisle_x0 = bx1
            aisle_x1 = bx1 + aisle_w
            pos = (aisle_x0 + aisle_x1) / 2
            gt_aisles.append(GTAisle(
                orientation="v",
                pos=pos,
                span=(by0, by1),
                width=aisle_w,
            ))

    objs.extend(_wall_perimeter(x0, y0, x1, y1))
    return Layout(objects=objs, bounds=(x0, y0, x1, y1), gt_aisles=gt_aisles, gt_blocks=gt_blocks)


def _layout_cross_grid(
    nx: int = 3,
    ny: int = 3,
    block_w: float = 5.0,
    block_h: float = 5.0,
    aisle_x: float = 3.5,   # must be > 3.1m to keep blocks separate
    aisle_y: float = 3.5,
    margin: float = 2.0,
) -> Layout:
    """Grid of blocks with BOTH vertical and horizontal aisles."""
    total_w = nx * block_w + (nx - 1) * aisle_x + 2 * margin
    total_h = ny * block_h + (ny - 1) * aisle_y + 2 * margin
    x0, y0 = 0.0, 0.0
    x1, y1 = total_w, total_h

    gt_aisles: list[GTAisle] = []
    gt_blocks: list[tuple] = []
    objs: list[structs.Object] = []
    idx = 0

    for ix in range(nx):
        for iy in range(ny):
            bx0 = x0 + margin + ix * (block_w + aisle_x)
            bx1 = bx0 + block_w
            by0 = y0 + margin + iy * (block_h + aisle_y)
            by1 = by0 + block_h
            gt_blocks.append((bx0, by0, bx1, by1))
            block_objs = _fill_block(f"b{ix}_{iy}", bx0, by0, bx1, by1, start_id=idx)
            idx += len(block_objs)
            objs.extend(block_objs)

    # Vertical aisles (between column pairs)
    full_span_y = (y0 + margin, y1 - margin)
    for ix in range(nx - 1):
        ax0 = x0 + margin + (ix + 1) * block_w + ix * aisle_x
        ax1 = ax0 + aisle_x
        pos = (ax0 + ax1) / 2
        gt_aisles.append(GTAisle("v", pos, full_span_y, aisle_x))

    # Horizontal aisles (between row pairs)
    full_span_x = (x0 + margin, x1 - margin)
    for iy in range(ny - 1):
        ay0 = y0 + margin + (iy + 1) * block_h + iy * aisle_y
        ay1 = ay0 + aisle_y
        pos = (ay0 + ay1) / 2
        gt_aisles.append(GTAisle("h", pos, full_span_x, aisle_y))

    objs.extend(_wall_perimeter(x0, y0, x1, y1))
    return Layout(objects=objs, bounds=(x0, y0, x1, y1), gt_aisles=gt_aisles, gt_blocks=gt_blocks)


def _layout_irregular_spacing() -> Layout:
    """Vertical aisles at non-uniform x positions + varying widths."""
    # Block widths and aisle widths are irregular; smallest must be > 3.1m
    # to prevent merge-dilation bridging.  We use 3.2m, 4.5m, 3.8m so they
    # differ significantly enough to stress the algorithm.
    block_widths = [4.0, 7.0, 3.0, 5.5]
    aisle_widths = [3.2, 4.5, 3.8]
    block_d = 8.0
    margin = 2.0

    total_w = sum(block_widths) + sum(aisle_widths) + 2 * margin
    total_h = block_d + 2 * margin
    x0, y0, x1, y1 = 0.0, 0.0, total_w, total_h
    by0 = y0 + margin
    by1 = by0 + block_d

    gt_aisles: list[GTAisle] = []
    gt_blocks: list[tuple] = []
    objs: list[structs.Object] = []
    idx = 0
    cur_x = x0 + margin

    for i, bw in enumerate(block_widths):
        bx0 = cur_x
        bx1 = bx0 + bw
        gt_blocks.append((bx0, by0, bx1, by1))
        block_objs = _fill_block(f"b{i}", bx0, by0, bx1, by1, start_id=idx)
        idx += len(block_objs)
        objs.extend(block_objs)
        cur_x = bx1
        if i < len(aisle_widths):
            aw = aisle_widths[i]
            pos = cur_x + aw / 2
            gt_aisles.append(GTAisle("v", pos, (by0, by1), aw))
            cur_x += aw

    objs.extend(_wall_perimeter(x0, y0, x1, y1))
    return Layout(objects=objs, bounds=(x0, y0, x1, y1), gt_aisles=gt_aisles, gt_blocks=gt_blocks)


def _layout_few_wide() -> Layout:
    """2 big block rows, 1 wide aisle."""
    block_w = 20.0
    block_h = 6.0
    aisle_h = 5.0
    margin = 2.0
    total_w = block_w + 2 * margin
    total_h = 2 * block_h + aisle_h + 2 * margin
    x0, y0, x1, y1 = 0.0, 0.0, total_w, total_h

    by1_0 = y0 + margin + block_h
    by0_1 = by1_0 + aisle_h
    by1_1 = by0_1 + block_h
    bx0 = x0 + margin
    bx1 = bx0 + block_w

    gt_blocks = [(bx0, y0 + margin, bx1, by1_0), (bx0, by0_1, bx1, by1_1)]
    aisle_pos = (by1_0 + by0_1) / 2
    gt_aisles = [GTAisle("h", aisle_pos, (bx0, bx1), aisle_h)]

    objs: list[structs.Object] = []
    objs.extend(_fill_block("b0", bx0, y0 + margin, bx1, by1_0))
    objs.extend(_fill_block("b1", bx0, by0_1, bx1, by1_1))
    objs.extend(_wall_perimeter(x0, y0, x1, y1))
    return Layout(objects=objs, bounds=(x0, y0, x1, y1), gt_aisles=gt_aisles, gt_blocks=gt_blocks)


def _layout_many_narrow() -> Layout:
    """Many thin block rows + many aisles (N-S rows, E-W aisles).

    aisle_h is intentionally narrow (1.5 m < _MERGE_GAP_M*2+res=3.1m), so the
    dilation-based block merge BRIDGES across aisles, which is the failure mode
    being measured.  block_h is large enough that individual blocks have area.
    """
    n = 6
    block_h = 3.5   # large enough for objects to register as distinct blocks
    aisle_h = 1.5   # intentionally < merge threshold (stress case, expected xfail)
    block_w = 14.0
    margin = 2.0
    total_w = block_w + 2 * margin
    total_h = n * block_h + (n - 1) * aisle_h + 2 * margin
    x0, y0, x1, y1 = 0.0, 0.0, total_w, total_h
    bx0 = x0 + margin
    bx1 = bx0 + block_w

    gt_aisles: list[GTAisle] = []
    gt_blocks: list[tuple] = []
    objs: list[structs.Object] = []
    idx = 0

    for i in range(n):
        by0 = y0 + margin + i * (block_h + aisle_h)
        by1 = by0 + block_h
        gt_blocks.append((bx0, by0, bx1, by1))
        block_objs = _fill_block(f"b{i}", bx0, by0, bx1, by1, start_id=idx)
        idx += len(block_objs)
        objs.extend(block_objs)
        if i < n - 1:
            ay0 = by1
            ay1 = by1 + aisle_h
            pos = (ay0 + ay1) / 2
            gt_aisles.append(GTAisle("h", pos, (bx0, bx1), aisle_h))

    objs.extend(_wall_perimeter(x0, y0, x1, y1))
    return Layout(objects=objs, bounds=(x0, y0, x1, y1), gt_aisles=gt_aisles, gt_blocks=gt_blocks)


def _layout_open_floor() -> Layout:
    """A few scattered blocks, NO real aisles (GT aisles = [])."""
    total_w = 30.0
    total_h = 25.0
    x0, y0, x1, y1 = 0.0, 0.0, total_w, total_h

    # Scattered blocks far apart, no coherent aisles
    scattered = [
        (3.0, 3.0, 6.0, 6.0),
        (12.0, 4.0, 15.0, 8.0),
        (22.0, 2.0, 26.0, 7.0),
        (5.0, 15.0, 10.0, 20.0),
        (18.0, 14.0, 23.0, 19.0),
    ]

    gt_blocks = list(scattered)
    gt_aisles: list[GTAisle] = []
    objs: list[structs.Object] = []
    idx = 0

    for i, (bx0, by0, bx1, by1) in enumerate(scattered):
        block_objs = _fill_block(f"b{i}", bx0, by0, bx1, by1, start_id=idx)
        idx += len(block_objs)
        objs.extend(block_objs)

    objs.extend(_wall_perimeter(x0, y0, x1, y1))
    return Layout(objects=objs, bounds=(x0, y0, x1, y1), gt_aisles=gt_aisles, gt_blocks=gt_blocks)


def _layout_asymmetric() -> Layout:
    """Aisles only in left half; right half is open storage."""
    margin = 2.0
    block_w = 4.0
    aisle_w = 3.5   # > 3.1m merge threshold so left-half blocks stay separate
    block_d = 10.0
    n_left = 3  # 3 blocks + 2 aisles on the left
    left_width = n_left * block_w + (n_left - 1) * aisle_w
    right_width = 12.0  # one big open slab on the right
    gap_between = 4.0   # gap between left cluster and right slab (> merge threshold)
    total_w = left_width + gap_between + right_width + 2 * margin
    total_h = block_d + 2 * margin
    x0, y0, x1, y1 = 0.0, 0.0, total_w, total_h
    by0 = y0 + margin
    by1 = by0 + block_d

    gt_aisles: list[GTAisle] = []
    gt_blocks: list[tuple] = []
    objs: list[structs.Object] = []
    idx = 0

    # Left half: gridded with vertical aisles
    for i in range(n_left):
        bx0 = x0 + margin + i * (block_w + aisle_w)
        bx1 = bx0 + block_w
        gt_blocks.append((bx0, by0, bx1, by1))
        block_objs = _fill_block(f"bl{i}", bx0, by0, bx1, by1, start_id=idx)
        idx += len(block_objs)
        objs.extend(block_objs)
        if i < n_left - 1:
            ax = bx1 + aisle_w / 2
            gt_aisles.append(GTAisle("v", ax, (by0, by1), aisle_w))

    # Right half: one open block (no aisles)
    rx0 = x0 + margin + left_width + gap_between
    rx1 = rx0 + right_width
    gt_blocks.append((rx0, by0, rx1, by1))
    block_objs = _fill_block("br", rx0, by0, rx1, by1, start_id=idx)
    idx += len(block_objs)
    objs.extend(block_objs)

    objs.extend(_wall_perimeter(x0, y0, x1, y1))
    return Layout(objects=objs, bounds=(x0, y0, x1, y1), gt_aisles=gt_aisles, gt_blocks=gt_blocks)


def _layout_rotated() -> Layout:
    """single_axis_grid rotated ~20°: expected to degrade (known algo limit)."""
    # Build a single_axis_grid in local coordinates, then rotate all object
    # centres by 20 degrees around scene centre. GT aisles are also rotated.
    base = _layout_single_axis_grid(n_blocks=3, block_w=5.0, aisle_w=3.5, margin=2.0)
    bx0, by0, bx1, by1 = base.bounds
    scene_cx = (bx0 + bx1) / 2
    scene_cy = (by0 + by1) / 2
    angle_deg = 20.0
    rad = math.radians(angle_deg)
    cos_a, sin_a = math.cos(rad), math.sin(rad)

    def _rot_pt(x: float, y: float) -> tuple[float, float]:
        dx, dy = x - scene_cx, y - scene_cy
        return scene_cx + dx * cos_a - dy * sin_a, scene_cy + dx * sin_a + dy * cos_a

    # Rotate all objects (just yaw the OBB centre + add rotation angle)
    new_objs: list[structs.Object] = []
    for o in base.objects:
        ncx, ncy = _rot_pt(o.obb.center[0], o.obb.center[1])
        new_objs.append(_make_object(
            o.id, o.cls,
            ncx, ncy, float(o.obb.center[2]),
            float(o.obb.half_sizes[0]),
            float(o.obb.half_sizes[1]),
            float(o.obb.half_sizes[2]),
            angle_deg=angle_deg if o.cls != "wall" else 0.0,
        ))

    # Rotate GT aisle centres (we keep the GT for documentation; matching will be poor)
    new_gt_aisles: list[GTAisle] = []
    for a in base.gt_aisles:
        if a.orientation == "v":
            # The aisle runs N/S, its cross-axis pos is an x coordinate
            ncx, ncy = _rot_pt(a.pos, scene_cy)
            # After rotation, it's no longer purely vertical; record orientation as "rotated"
            new_gt_aisles.append(GTAisle("v", ncx, a.span, a.width))
        else:
            ncx, ncy = _rot_pt(scene_cx, a.pos)
            new_gt_aisles.append(GTAisle("h", ncy, a.span, a.width))

    # Rotate gt_blocks (record as bbox of rotated corners, conservative)
    new_gt_blocks = []
    for (bbx0, bby0, bbx1, bby1) in base.gt_blocks:
        corners = [_rot_pt(bbx0, bby0), _rot_pt(bbx1, bby0),
                   _rot_pt(bbx0, bby1), _rot_pt(bbx1, bby1)]
        xs = [c[0] for c in corners]
        ys = [c[1] for c in corners]
        new_gt_blocks.append((min(xs), min(ys), max(xs), max(ys)))

    # Expand bounds to contain rotated scene
    all_xs = [o.obb.center[0] for o in new_objs]
    all_ys = [o.obb.center[1] for o in new_objs]
    pad = 3.0
    new_bounds = (
        min(all_xs) - pad, min(all_ys) - pad,
        max(all_xs) + pad, max(all_ys) + pad,
    )

    return Layout(
        objects=new_objs,
        bounds=new_bounds,
        gt_aisles=new_gt_aisles,
        gt_blocks=new_gt_blocks,
    )


# ─────────────────────────────────────────── public factory ──

_LAYOUT_KINDS = [
    "single_axis_grid",
    "cross_grid",
    "irregular_spacing",
    "few_wide",
    "many_narrow",
    "open_floor",
    "asymmetric",
    "rotated",
]


def make_layout(kind: str, **kwargs) -> Layout:
    """Build a synthetic layout by kind name.

    Args:
        kind: One of the 8 layout kinds (see _LAYOUT_KINDS).
        **kwargs: Forwarded to the specific layout factory (if supported).

    Returns:
        Layout namedtuple with objects, bounds, gt_aisles, gt_blocks.

    Raises:
        ValueError: Unknown kind.
    """
    factories = {
        "single_axis_grid": _layout_single_axis_grid,
        "cross_grid": _layout_cross_grid,
        "irregular_spacing": _layout_irregular_spacing,
        "few_wide": _layout_few_wide,
        "many_narrow": _layout_many_narrow,
        "open_floor": _layout_open_floor,
        "asymmetric": _layout_asymmetric,
        "rotated": _layout_rotated,
    }
    if kind not in factories:
        raise ValueError(f"Unknown layout kind {kind!r}. Choose from: {list(factories)}")
    return factories[kind](**kwargs)


# ─────────────────────────────────────────── matching metrics ──

def _aisle_orientation_and_pos(aisle: structs.Aisle) -> tuple[str, float]:
    """Derive orientation ('v'|'h') and cross-axis centerline from an Aisle bbox."""
    x0, y0, x1, y1 = aisle.bbox
    width = x1 - x0
    height = y1 - y0
    if height >= width:
        # Taller than wide → vertical aisle (runs N/S), cross-axis is x
        return "v", (x0 + x1) / 2
    else:
        # Wider than tall → horizontal aisle (runs E/W), cross-axis is y
        return "h", (y0 + y1) / 2


def match_aisles(
    recovered: list[structs.Aisle],
    gt: list[GTAisle],
    pos_tol: float = 2.0,
) -> tuple[float, float]:
    """Compute recall and precision for recovered vs GT aisles.

    A recovered aisle matches a GT aisle if:
      - same orientation (v/h)
      - cross-axis centerline within pos_tol metres of GT pos

    Each GT aisle is matched at most once (greedy, by distance).

    Returns:
        (recall, precision)
        recall    = matched_gt / len(gt)      [1.0 if gt empty and no spurious]
        precision = matched_rec / len(rec)    [1.0 if none recovered and gt empty]
    """
    if len(gt) == 0 and len(recovered) == 0:
        return 1.0, 1.0
    if len(gt) == 0:
        # Spurious aisles: precision = 0, recall vacuously 1
        return 1.0, 0.0
    if len(recovered) == 0:
        return 0.0, 1.0  # nothing recovered, nothing spurious

    rec_info = [_aisle_orientation_and_pos(a) for a in recovered]
    matched_gt = set()
    matched_rec = set()

    # For each GT, find closest matching recovered (greedy)
    for gi, ga in enumerate(gt):
        best_dist = float("inf")
        best_ri = None
        for ri, (orient, pos) in enumerate(rec_info):
            if ri in matched_rec:
                continue
            if orient != ga.orientation:
                continue
            dist = abs(pos - ga.pos)
            if dist < best_dist:
                best_dist = dist
                best_ri = ri
        if best_ri is not None and best_dist <= pos_tol:
            matched_gt.add(gi)
            matched_rec.add(best_ri)

    recall = len(matched_gt) / len(gt)
    precision = len(matched_rec) / len(recovered)
    return recall, precision


def _bbox_iou(a: tuple, b: tuple) -> float:
    """Compute IoU of two (x0,y0,x1,y1) axis-aligned bboxes."""
    ix0 = max(a[0], b[0])
    iy0 = max(a[1], b[1])
    ix1 = min(a[2], b[2])
    iy1 = min(a[3], b[3])
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = (ix1 - ix0) * (iy1 - iy0)
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def match_blocks(
    recovered: list,   # list[structs.Block]
    gt_bboxes: list,   # list of (x0,y0,x1,y1)
    iou_tol: float = 0.3,
) -> tuple[float, float]:
    """Compute recall and precision for recovered vs GT blocks via bbox IoU.

    Returns:
        (recall, precision)
    """
    if len(gt_bboxes) == 0 and len(recovered) == 0:
        return 1.0, 1.0
    if len(gt_bboxes) == 0:
        return 1.0, 0.0
    if len(recovered) == 0:
        return 0.0, 1.0

    matched_gt = set()
    matched_rec = set()

    for gi, gb in enumerate(gt_bboxes):
        best_iou = 0.0
        best_ri = None
        for ri, rb in enumerate(recovered):
            if ri in matched_rec:
                continue
            iou = _bbox_iou(gb, rb.bbox)
            if iou > best_iou:
                best_iou = iou
                best_ri = ri
        if best_ri is not None and best_iou >= iou_tol:
            matched_gt.add(gi)
            matched_rec.add(best_ri)

    recall = len(matched_gt) / len(gt_bboxes)
    precision = len(matched_rec) / len(recovered) if len(recovered) > 0 else 1.0
    return recall, precision
