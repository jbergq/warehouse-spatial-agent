"""Tests for derive_aisles (rows-then-gaps), derive_blocks, derive_docks,
and the adjacency helpers.

Uses SYNTHETIC costmaps built from numpy arrays: no dataset, no LLM, no video.
"""
from __future__ import annotations

import numpy as np

from wsa import structs
from wsa.scene.costmap import Costmap
import wsa.scene.structure as structure


# ─────────────────────────────────────────────── synthetic costmap helpers ──

def _costmap(raw: np.ndarray, res: float = 0.1, origin=(0.0, 0.0)) -> Costmap:
    """Wrap a raw array in a Costmap (grid = raw, no inflation needed for tests)."""
    return Costmap(grid=raw.copy(), raw=raw, res=res, origin=origin)


# ─────────────────────────────────────────────── multi-dock fallback ──


def _make_object(
    id: str, cls: str, cx: float, cy: float, cz: float,
    hx: float, hy: float, hz: float,
) -> structs.Object:
    center = np.array([cx, cy, cz], dtype=float)
    half_sizes = np.array([hx, hy, hz], dtype=float)
    quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
    obb = structs.Obb(center=center, half_sizes=half_sizes, quat=quat)
    return structs.Object(
        id=id, cls=cls, subclass="",
        obb=obb,
        aabb_min=center - half_sizes,
        aabb_max=center + half_sizes,
    )


class TestDeriveDocksMultiple:
    """derive_docks must always return ≥3 docks (including the fallback path)."""

    def test_fallback_when_south_wall_mostly_blocked(self):
        """Entirely blocked south row → fallback kicks in → ≥3 docks."""
        raw = np.zeros((20, 60), dtype=np.uint8)
        raw[0, :] = 255  # entire south wall blocked
        cm = _costmap(raw)
        bounds = (0.0, 0.0, 6.0, 2.0)
        docks = structure.derive_docks(bounds, cm)
        assert len(docks) >= 3, f"expected ≥3 fallback docks, got {len(docks)}"

    def test_fallback_dock_names_start_at_dock_1(self):
        raw = np.zeros((20, 60), dtype=np.uint8)
        raw[0, :] = 255
        cm = _costmap(raw)
        bounds = (0.0, 0.0, 6.0, 2.0)
        docks = structure.derive_docks(bounds, cm)
        names = [d.name for d in docks]
        assert "dock_1" in names
        assert "dock_2" in names
        assert "dock_3" in names

    def test_fallback_docks_ordered_by_x(self):
        raw = np.zeros((20, 60), dtype=np.uint8)
        raw[0, :] = 255
        cm = _costmap(raw)
        bounds = (0.0, 0.0, 6.0, 2.0)
        docks = structure.derive_docks(bounds, cm)
        xs = [d.position[0] for d in docks]
        assert xs == sorted(xs), "docks not ordered by x ascending"

    def test_fallback_docks_within_x_bounds(self):
        raw = np.zeros((20, 60), dtype=np.uint8)
        raw[0, :] = 255
        cm = _costmap(raw)
        bounds = (0.0, 0.0, 6.0, 2.0)
        docks = structure.derive_docks(bounds, cm)
        for d in docks:
            assert 0.0 <= d.position[0] <= 6.0

    def test_fewer_than_three_wide_runs_triggers_fallback(self):
        """Only 2 wide free runs in south row → fallback → ≥3 docks."""
        raw = np.zeros((20, 60), dtype=np.uint8)
        # South row mostly blocked, only 2 small free windows
        raw[0, :] = 255
        raw[0, 10:14] = 0   # free run 1 (4 cells → wide enough)
        raw[0, 40:45] = 0   # free run 2 (5 cells → wide enough)
        # That's only 2 wide runs → fallback
        cm = _costmap(raw)
        bounds = (0.0, 0.0, 6.0, 2.0)
        docks = structure.derive_docks(bounds, cm)
        assert len(docks) >= 3

    def test_three_or_more_wide_runs_uses_scan(self):
        """Three wide free runs in south row → no fallback needed."""
        raw = np.zeros((20, 60), dtype=np.uint8)
        raw[0, :] = 255  # block entire south row
        raw[0, 5:10] = 0    # run 1 (5 cells)
        raw[0, 20:25] = 0   # run 2 (5 cells)
        raw[0, 40:46] = 0   # run 3 (6 cells)
        cm = _costmap(raw)
        bounds = (0.0, 0.0, 6.0, 2.0)
        docks = structure.derive_docks(bounds, cm)
        assert len(docks) >= 3
        names = [d.name for d in docks]
        assert "dock_1" in names and "dock_2" in names and "dock_3" in names


# ─────────────────────────────────────────────── derive_blocks tests ──
#
# Synthetic layout (200 cols × 200 rows, 0.1 m/cell → 20 m × 20 m):
#
#   Block A:  rows 10..50, cols  5..60   (goods: 4.1 m tall × 5.6 m wide)
#   Corridor: rows 51..90 FREE           (4.0 m gap)
#   Block B:  rows 91..130, cols  5..60  (goods: 4.0 m tall × 5.6 m wide)
#   Wall:     cols 0..2, all rows        (excluded structural)
#   Noise:    1 isolated cell            (too small → dropped)
#
# The corridor is 4.0 m wide.  With _MERGE_GAP_M=0.6m and res=0.1m,
# r_cells=6, so each block's dilation extends 6 rows into the gap.
# 4.0m gap (40 cells) > 2*6=12 cells → blocks do NOT merge.

_BH, _BW = 200, 200
_BBOUNDS = (0.0, 0.0, 20.0, 20.0)


def _make_block_costmap() -> tuple[Costmap, list[structs.Object]]:
    """Build a synthetic costmap + objects for derive_blocks tests."""
    raw = np.zeros((_BH, _BW), dtype=np.uint8)
    # Block A footprint (rows 10..50, cols 5..60)
    raw[10:51, 5:61] = 255
    # Block B footprint (rows 91..130, cols 5..60), with a 4.0 m gap (rows 51..90)
    raw[91:131, 5:61] = 255
    # Noise (1 cell), below min area threshold
    raw[180, 180] = 255
    cm = _costmap(raw, res=0.1)

    # Objects mirroring the block footprints (used for derive_blocks)
    def _obj(id_, cls_, r0, r1, c0, c1):
        """Create an object matching a rectangular grid region."""
        cx = 0.1 * (c0 + c1) / 2 + 0.05
        cy = 0.1 * (r0 + r1) / 2 + 0.05
        hx = 0.1 * (c1 - c0) / 2
        hy = 0.1 * (r1 - r0) / 2
        return _make_object(id_, cls_, cx, cy, 0.5, hx, hy, 0.5)

    objs = [
        _obj("a1", "box",    10,  50, 5, 60),
        _obj("a2", "crate",  10,  50, 5, 60),   # second object in same block
        _obj("b1", "pallet", 91, 130, 5, 60),
        # Structural: must be excluded from blocks
        _make_object("w1", "wall", 0.1, 10.0, 0.5, 0.1, 10.0, 1.0),
        # Noise: a single small object far from any block
        _make_object("noise", "box", 18.05, 18.05, 0.5, 0.05, 0.05, 0.5),
    ]
    return cm, objs


class TestDeriveBlocks:
    """derive_blocks on synthetic fixtures."""

    def setup_method(self):
        self.cm, self.objs = _make_block_costmap()
        self.storage_objs = [o for o in self.objs if o.cls not in {"wall"}]

    def test_returns_two_blocks(self):
        """Two clear separated storage footprints → exactly 2 blocks."""
        blocks = structure.derive_blocks(self.objs, _BBOUNDS, self.cm)
        assert len(blocks) == 2, f"expected 2 blocks, got {len(blocks)}: {[b.id for b in blocks]}"

    def test_block_ids_numbered_from_1(self):
        blocks = structure.derive_blocks(self.objs, _BBOUNDS, self.cm)
        ids = [b.id for b in blocks]
        assert ids == ["block_1", "block_2"], f"unexpected ids: {ids}"

    def test_blocks_ordered_west_east(self):
        """Blocks should be ordered by x-centre ascending."""
        blocks = structure.derive_blocks(self.objs, _BBOUNDS, self.cm)
        cx_list = [(b.bbox[0] + b.bbox[2]) / 2 for b in blocks]
        assert cx_list == sorted(cx_list)

    def test_block_bboxes_cover_footprints(self):
        """Each block bbox must enclose the corresponding storage footprint."""
        blocks = structure.derive_blocks(self.objs, _BBOUNDS, self.cm)
        # Block A occupies rows 10..50, cols 5..60 → x=[0.5..6.1), y=[1.0..5.1)
        b1 = blocks[0]
        assert b1.bbox[0] <= 0.6, f"block_1 x0 too large: {b1.bbox[0]}"
        assert b1.bbox[2] >= 5.9, f"block_1 x1 too small: {b1.bbox[2]}"

    def test_wall_not_in_blocks(self):
        """Wall objects must be excluded; blocks should not start west of x=0.3."""
        blocks = structure.derive_blocks(self.objs, _BBOUNDS, self.cm)
        for b in blocks:
            assert b.bbox[0] >= 0.3, f"block extends into wall region: {b.bbox}"

    def test_noise_dropped(self):
        """Tiny isolated noise pixel must be dropped.

        The noise object is at (18.05, 18.05).  If the tiny component
        survived, a block would be centred near there.  Verify it was dropped.
        """
        blocks = structure.derive_blocks(self.objs, _BBOUNDS, self.cm)
        # No block should be centred near (18.05, 18.05)
        for b in blocks:
            cx = (b.bbox[0] + b.bbox[2]) / 2
            cy = (b.bbox[1] + b.bbox[3]) / 2
            assert not (17.5 < cx < 18.5 and 17.5 < cy < 18.5), f"noise block survived: {b}"

    def test_empty_objects_returns_empty(self):
        """No objects → no storage → []."""
        raw = np.zeros((_BH, _BW), dtype=np.uint8)
        cm = _costmap(raw, res=0.1)
        blocks = structure.derive_blocks([], _BBOUNDS, cm)
        assert blocks == []

    def test_model_block_exists(self):
        """structs.Block dataclass must exist and be frozen."""
        b = structs.Block(id="block_1", bbox=(0.0, 0.0, 1.0, 1.0))
        assert b.id == "block_1"
        assert b.bbox == (0.0, 0.0, 1.0, 1.0)
        import pytest
        with pytest.raises((AttributeError, TypeError)):
            b.id = "x"  # frozen dataclass should raise FrozenInstanceError (AttributeError subclass)


# ─────────────────── derive_aisles rows-then-gaps tests ──
#
# Uses a fixture with two clear horizontal BLOCK ROWS separated by a corridor.
# Layout (world coords):
#   Row 1 blocks: y = [1.0..3.0], x covering [0.5..3.0] (two blocks side by side)
#   Corridor:     y = [3.0..4.5]  (1.5 m gap > _MIN_AISLE_M)
#   Row 2 blocks: y = [4.5..6.5], x covering [0.5..3.0]
#   Floor bounds: (0, 0, 10, 10)

def _make_two_row_objects() -> list[structs.Object]:
    """Two rows of storage blocks separated by a 4.0 m corridor.

    Row 1: y-centre=2.5, y-extent=[1.5..3.5]  (half_y=1.0)
    Row 2: y-centre=9.0, y-extent=[8.0..10.0] (half_y=1.0)
    Gap:   [3.5..8.0] = 4.5 m, well above _MERGE_GAP_M (0.6 m) × 2 + buffer.

    Each row's two side-by-side objects (x=[0.5..2.0] and x=[2.5..4.0]) are only
    0.5 m apart, so the 0.6 m merge dilation fuses them into ONE block per row;
    derive_blocks then creates 2 blocks (one per row), separated by the 4.5 m gap.
    """
    objs = [
        # Row 1 (y-centre=2.5)
        _make_object("r1a", "box",    1.25, 2.5, 0.5, 0.75, 1.0, 0.5),
        _make_object("r1b", "crate",  3.25, 2.5, 0.5, 0.75, 1.0, 0.5),
        # Row 2 (y-centre=9.0)
        _make_object("r2a", "pallet", 1.25, 9.0, 0.5, 0.75, 1.0, 0.5),
        _make_object("r2b", "bin",    3.25, 9.0, 0.5, 0.75, 1.0, 0.5),
    ]
    return objs


_TWO_ROW_BOUNDS = (0.0, 0.0, 10.0, 10.0)


def _make_two_row_costmap(objs: list[structs.Object]) -> Costmap:
    H, W = 100, 100
    raw = np.zeros((H, W), dtype=np.uint8)
    for obj in objs:
        c0 = int((obj.aabb_min[0]) / 0.1)
        c1 = int((obj.aabb_max[0]) / 0.1)
        r0 = int((obj.aabb_min[1]) / 0.1)
        r1 = int((obj.aabb_max[1]) / 0.1)
        raw[r0:r1+1, c0:c1+1] = 255
    return _costmap(raw, res=0.1)


class TestDeriveAislesRowsGaps:
    """derive_aisles (rows-then-gaps) on a two-row synthetic fixture."""

    def setup_method(self):
        self.objs = _make_two_row_objects()
        self.cm = _make_two_row_costmap(self.objs)

    def test_exactly_one_aisle_between_rows(self):
        """Two block rows separated by a corridor → exactly 1 aisle."""
        aisles = structure.derive_aisles(self.objs, _TWO_ROW_BOUNDS, costmap=self.cm)
        assert len(aisles) == 1, f"expected 1 aisle, got {len(aisles)}: {[a.id for a in aisles]}"

    def test_aisle_id_is_aisle_1(self):
        aisles = structure.derive_aisles(self.objs, _TWO_ROW_BOUNDS, costmap=self.cm)
        assert aisles[0].id == "aisle_1"

    def test_aisle_bbox_is_in_the_gap(self):
        """Aisle bbox y-extent must lie within the real gap between the two block rows.

        Row 1 occupies y=[1.5..3.5]; Row 2 occupies y=[8.0..10.0].
        The aisle must be in the gap y=[3.5..8.0]; it must not bleed more
        than ~0.5 m into either block row.
        """
        aisles = structure.derive_aisles(self.objs, _TWO_ROW_BOUNDS, costmap=self.cm)
        a = aisles[0]
        # Row 1 max y = 3.5; aisle y0 must not be more than 0.5 m below that
        assert a.bbox[1] >= 3.0, f"aisle y0 bleeds too far into row 1: {a.bbox}"
        # Row 2 min y = 8.0; aisle y1 must not be more than 0.5 m above that
        assert a.bbox[3] <= 8.5, f"aisle y1 bleeds too far into row 2: {a.bbox}"
        # Gap width must be at least _MIN_AISLE_M
        gap = a.bbox[3] - a.bbox[1]
        assert gap >= 0.8, f"aisle gap too narrow: {gap}"

    def test_no_blocks_returns_empty_aisles(self):
        """No storage objects → no blocks → no aisles."""
        raw = np.zeros((100, 100), dtype=np.uint8)
        cm = _costmap(raw, res=0.1)
        aisles = structure.derive_aisles([], _TWO_ROW_BOUNDS, costmap=cm)
        assert aisles == []

    def test_one_block_returns_empty_aisles(self):
        """Only one storage block (objects present) → <2 rows → no aisles (not the corridor fallback)."""
        # Single storage object: produces exactly 1 block
        single_obj = [_make_object("s1", "box", 2.0, 2.0, 0.5, 1.0, 1.0, 0.5)]
        raw = np.zeros((100, 100), dtype=np.uint8)
        raw[10:30, 10:30] = 255  # one block region
        cm = _costmap(raw, res=0.1)
        aisles = structure.derive_aisles(single_obj, _TWO_ROW_BOUNDS, costmap=cm)
        assert aisles == [], f"expected [] for single block, got {aisles}"


# ─────────────────── adjacency helper tests ──

class TestAdjacencyHelpers:
    """block_of and objects_in_aisle on synthetic fixtures."""

    def setup_method(self):
        # Two blocks side by side along x
        self.b1 = structs.Block(id="block_1", bbox=(0.0, 0.0, 3.0, 3.0))
        self.b2 = structs.Block(id="block_2", bbox=(5.0, 0.0, 8.0, 3.0))
        self.blocks = [self.b1, self.b2]

        # Objects: one inside each block, one in the gap
        self.obj_in_b1 = _make_object("o1", "box",    1.5, 1.5, 0.5, 0.3, 0.3, 0.3)
        self.obj_in_b2 = _make_object("o2", "crate",  6.5, 1.5, 0.5, 0.3, 0.3, 0.3)
        self.obj_gap   = _make_object("o3", "pallet", 4.0, 1.5, 0.5, 0.3, 0.3, 0.3)

        self.aisle = structs.Aisle(id="aisle_1", bbox=(3.0, 0.0, 5.0, 3.0))

    def test_block_of_inside_b1(self):
        result = structure.block_of(self.obj_in_b1, self.blocks)
        assert result is not None
        assert result.id == "block_1"

    def test_block_of_inside_b2(self):
        result = structure.block_of(self.obj_in_b2, self.blocks)
        assert result is not None
        assert result.id == "block_2"

    def test_block_of_gap_no_margin(self):
        """Object in the gap → None with zero margin."""
        result = structure.block_of(self.obj_gap, self.blocks, margin=0.0)
        assert result is None

    def test_block_of_gap_with_margin(self):
        """Object at x=4.0 in gap → within margin=1.5 of block_2 (x starts at 5.0)."""
        result = structure.block_of(self.obj_gap, self.blocks, margin=1.5)
        assert result is not None  # should find nearest within margin

    def test_block_of_empty_blocks(self):
        result = structure.block_of(self.obj_in_b1, [])
        assert result is None

    def test_objects_in_aisle_with_margin(self):
        """Aisle (3,0,5,3) + margin=1.5 → covers x=[1.5..6.5], so o1, o2, o3 all included."""
        result = structure.objects_in_aisle(
            [self.obj_in_b1, self.obj_in_b2, self.obj_gap],
            self.aisle,
            margin=1.5,
        )
        ids = [o.id for o in result]
        assert "o1" in ids, f"o1 missing: {ids}"
        assert "o2" in ids, f"o2 missing: {ids}"
        assert "o3" in ids, f"o3 missing: {ids}"

    def test_objects_in_aisle_no_margin(self):
        """Aisle (3,0,5,3) no margin → only o3 (at x=4.0) is inside."""
        result = structure.objects_in_aisle(
            [self.obj_in_b1, self.obj_in_b2, self.obj_gap],
            self.aisle,
            margin=0.0,
        )
        ids = [o.id for o in result]
        assert "o3" in ids
        assert "o1" not in ids  # x=1.5 outside [3,5]
        assert "o2" not in ids  # x=6.5 outside [3,5]

    def test_objects_in_aisle_empty(self):
        result = structure.objects_in_aisle([], self.aisle, margin=1.0)
        assert result == []
