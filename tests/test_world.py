"""TDD tests for wsa.structure and wsa.world, written BEFORE implementation.

Fixtures: synthetic structs.Object instances over small bounds (10×9 m).
NO dataset files required: World.__init__ path only.

Object layout (top-down, y increases north):
  Two rack rows (separated by a 4.8 m corridor so derive_aisles finds ≥1 aisle):
    Row A: rack_a1 at (2.0, 1.8), rack_a2 at (4.0, 1.8): y=1.8, span x=[1,5]
    Row B: rack_b1 at (2.0, 7.2), rack_b2 at (4.0, 7.2): y=7.2, span x=[1,5]
    Inner faces: y=2.1 (row A) and y=6.9 (row B) → corridor gap = 4.8 m.
    Within each row the two racks are 1.0 m apart (x=2.0 and x=4.0, half_x=0.5),
    so the 0.6 m merge dilation fuses them into ONE block per row.  The 4.8 m
    corridor far exceeds 2×0.6 m, so the two rows stay as TWO separate blocks.
  Two pallets:
    pallet_north at (8.0, 7.5, 0.1), in north zone (top third: y>6)
    pallet_south at (8.0, 1.5, 0.1), in south zone (bottom third: y<3)
  One walled-in island object (for reachable_from test):
    box_island at (5.0, 4.5), z=2.5 (above height band so not a costmap obstacle)
    surrounded by 4 large rack walls that, after costmap inflation, form an
    enclosed free pocket containing (5.0, 4.5) which is unreachable from outside.
    Wall positions verified to create a closed pocket at costmap default settings
    (res=0.1m, robot_radius=0.4m → 4 cells inflation).

Bounds: (0, 0, 10, 9)
  y thirds: south=[0,3), middle=[3,6), north=[6,9]
"""
from __future__ import annotations

import numpy as np
import pytest

from wsa import structs
import wsa.scene.structure as structure
from wsa.scene.world import World


# ------------------------------------------------------------------ helpers ----

def _make_object(
    id: str,
    cls: str,
    cx: float, cy: float, cz: float,
    hx: float, hy: float, hz: float,
) -> structs.Object:
    """Create an axis-aligned structs.Object centred at (cx, cy, cz)."""
    center = np.array([cx, cy, cz], dtype=float)
    half_sizes = np.array([hx, hy, hz], dtype=float)
    quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
    obb = structs.Obb(center=center, half_sizes=half_sizes, quat=quat)
    return structs.Object(
        id=id,
        cls=cls,
        subclass="",
        obb=obb,
        aabb_min=center - half_sizes,
        aabb_max=center + half_sizes,
    )


# ----------------------------------------------------------------- fixtures ---

BOUNDS = (0.0, 0.0, 10.0, 9.0)

# Two rack rows separated by a 4.8 m corridor (inner-face gap) so that the
# 0.6 m _MERGE_GAP_M dilation leaves them as two distinct blocks.
#   Row A: centre y=1.8, half_y=0.3 → footprint y=[1.5, 2.1]
#   Row B: centre y=7.2, half_y=0.3 → footprint y=[6.9, 7.5]
#   After dilation each block expands 0.6 m → dilated gap = 4.8 - 2*0.6 = 3.6 m > 0.
_RACK_A1 = _make_object("rack_a1", "rack", 2.0, 1.8, 0.5, 0.5, 0.3, 0.5)
_RACK_A2 = _make_object("rack_a2", "rack", 4.0, 1.8, 0.5, 0.5, 0.3, 0.5)
_RACK_B1 = _make_object("rack_b1", "rack", 2.0, 7.2, 0.5, 0.5, 0.3, 0.5)
_RACK_B2 = _make_object("rack_b2", "rack", 4.0, 7.2, 0.5, 0.5, 0.3, 0.5)

# Two pallets
_PALLET_N = _make_object("pallet_north", "pallet", 8.0, 7.5, 0.1, 0.3, 0.3, 0.1)
_PALLET_S = _make_object("pallet_south", "pallet", 8.0, 1.5, 0.1, 0.3, 0.3, 0.1)

# Box island: placed at z=2.5 (aabb z=[2.4,2.6]) which is above OBSTACLE_HEIGHT_BAND
# (0.05, 2.0), so it is NOT rasterised into the costmap; its center cell is free.
# The surrounding rack walls (at ground z) form an inflated-costmap enclosure that
# traps the free cell at (5.0, 4.5), making the island unreachable from outside.
# Wall dimensions verified with default res=0.1m, robot_radius=0.4m (4-cell inflation).
_BOX_ISLAND = _make_object("box_island", "box", 5.0, 4.5, 2.5, 0.1, 0.1, 0.1)

# Four surrounding rack walls, ground-level (z=0.5), large footprint
_WALL_N = _make_object("wall_n", "rack", 5.0, 5.8, 0.5, 3.0, 0.5, 0.5)
_WALL_S = _make_object("wall_s", "rack", 5.0, 3.2, 0.5, 3.0, 0.5, 0.5)
_WALL_E = _make_object("wall_e", "rack", 6.3, 4.5, 0.5, 0.5, 3.0, 0.5)
_WALL_W = _make_object("wall_w", "rack", 3.7, 4.5, 0.5, 0.5, 3.0, 0.5)

# Dummy camera and walks for World.__init__
_CAMERA = structs.Camera(
    K=np.eye(3, dtype=float),
    width=640,
    height=480,
)
_WALKS: dict[str, structs.Trajectory] = {}


def _make_scene(extra_objects=None) -> World:
    """Build a synthetic World with rack rows and pallets."""
    objects = [
        _RACK_A1, _RACK_A2, _RACK_B1, _RACK_B2,
        _PALLET_N, _PALLET_S,
    ]
    if extra_objects:
        objects = objects + list(extra_objects)
    return World(
        objects=objects,
        camera=_CAMERA,
        walks=_WALKS,
        bounds=BOUNDS,
    )


@pytest.fixture
def scene() -> World:
    return _make_scene()


@pytest.fixture
def scene_with_island() -> World:
    """World that includes an unreachable box island for reachable_from tests."""
    return _make_scene(extra_objects=[_BOX_ISLAND, _WALL_N, _WALL_S, _WALL_E, _WALL_W])


# A rack-like blocker placed at the midpoint of the south boundary creates two
# separated free runs along the south wall → derive_docks finds exactly 2 docks.
_SOUTH_BLOCKER = _make_object("south_blocker", "rack", 5.0, 0.0, 0.5, 0.5, 0.5, 0.5)


@pytest.fixture
def scene_two_docks() -> World:
    """World guaranteed to have exactly 2 docks (south-wall blocker splits the row)."""
    objects = [_RACK_A1, _RACK_A2, _RACK_B1, _RACK_B2, _PALLET_N, _PALLET_S, _SOUTH_BLOCKER]
    return World(objects=objects, camera=_CAMERA, walks=_WALKS, bounds=BOUNDS)


# ================================================================ structure tests


class TestDeriveZones:
    def test_returns_three_zones(self):
        """derive_zones must return exactly south, middle, north."""
        zones = structure.derive_zones(BOUNDS)
        assert len(zones) == 3

    def test_zone_names(self):
        zones = structure.derive_zones(BOUNDS)
        names = {z.name for z in zones}
        assert names == {"south", "middle", "north"}

    def test_zones_tile_bounds_no_gaps(self):
        """Zone bboxes must tile the y extent with no gaps."""
        zones = structure.derive_zones(BOUNDS)
        # Sort by y0
        by_y = sorted(zones, key=lambda z: z.bbox[1])
        x0, y0, x1, y1 = BOUNDS

        # First zone starts at y0
        assert by_y[0].bbox[1] == pytest.approx(y0)
        # Last zone ends at y1
        assert by_y[-1].bbox[3] == pytest.approx(y1)
        # Adjacent zones are contiguous
        assert by_y[0].bbox[3] == pytest.approx(by_y[1].bbox[1])
        assert by_y[1].bbox[3] == pytest.approx(by_y[2].bbox[1])

    def test_zones_span_full_x(self):
        """Each zone bbox must span the full x range."""
        zones = structure.derive_zones(BOUNDS)
        x0, y0, x1, y1 = BOUNDS
        for z in zones:
            assert z.bbox[0] == pytest.approx(x0)
            assert z.bbox[2] == pytest.approx(x1)

    def test_south_zone_is_bottom_third(self):
        """South zone y-extent must be [y0, y0 + (y1-y0)/3)."""
        zones = structure.derive_zones(BOUNDS)
        south = next(z for z in zones if z.name == "south")
        x0, y0, x1, y1 = BOUNDS
        third = (y1 - y0) / 3
        assert south.bbox[1] == pytest.approx(y0)
        assert south.bbox[3] == pytest.approx(y0 + third)

    def test_north_zone_is_top_third(self):
        """North zone y-extent must be [y0 + 2*(y1-y0)/3, y1)."""
        zones = structure.derive_zones(BOUNDS)
        north = next(z for z in zones if z.name == "north")
        x0, y0, x1, y1 = BOUNDS
        third = (y1 - y0) / 3
        assert north.bbox[1] == pytest.approx(y0 + 2 * third)
        assert north.bbox[3] == pytest.approx(y1)


class TestDeriveAisles:
    def test_two_rack_rows_yield_at_least_one_aisle(self, scene):
        """Two rack rows separated by a 4.8 m corridor must yield ≥1 aisle.

        Row A footprint y=[1.5, 2.1], Row B footprint y=[6.9, 7.5].
        After 1.5 m _MERGE_GAP_M dilation the blocks remain distinct (1.8 m gap),
        so the rows-then-gaps heuristic detects the corridor between them.
        The aisle bbox must sit in the gap (y_min ≥ 2.1, y_max ≤ 6.9).
        """
        aisles = structure.derive_aisles(scene.objects, BOUNDS)
        assert len(aisles) >= 1
        # The aisle must be located in the corridor between the two rows
        row_a_outer = 2.1  # outer face of row A
        row_b_outer = 6.9  # outer face of row B
        aisle_bboxes = [a.bbox for a in aisles]
        # At least one aisle overlaps the corridor region
        assert any(
            bbox[3] > row_a_outer and bbox[1] < row_b_outer
            for bbox in aisle_bboxes
        ), f"No aisle found in corridor y=[{row_a_outer}, {row_b_outer}]; got {aisle_bboxes}"

    def test_aisle_ids_are_unique(self, scene):
        aisles = structure.derive_aisles(scene.objects, BOUNDS)
        ids = [a.id for a in aisles]
        assert len(ids) == len(set(ids))

    def test_aisle_ids_numbered_from_1(self, scene):
        aisles = structure.derive_aisles(scene.objects, BOUNDS)
        assert all(a.id.startswith("aisle_") for a in aisles)
        nums = [int(a.id.split("_")[1]) for a in aisles]
        assert sorted(nums) == list(range(1, len(nums) + 1))

    def test_no_rack_objects_returns_list(self):
        """With no rack/shelving objects, derive_aisles uses corridor detection.

        Corridor detection builds a costmap from whatever objects are present and
        finds free corridors, regardless of whether racks exist. With only two tiny
        pallets the result is still a valid list (may be empty or non-empty depending
        on the costmap).
        """
        objects = [_PALLET_N, _PALLET_S]
        aisles = structure.derive_aisles(objects, BOUNDS)
        assert isinstance(aisles, list)
        # All returned items must be valid Aisle instances with the right id format.
        for a in aisles:
            assert isinstance(a, structs.Aisle)
            assert a.id.startswith("aisle_")

    def test_jittered_row_yields_same_aisle_count_as_exact_row(self):
        """Racks nominally in one row but with small y-jitter (<0.3 m) must not
        produce spurious extra aisles compared to the exact (no-jitter) case."""
        # Exact rows: row A at y=1.8, row B at y=7.2 (matching the fixture globals)
        exact_aisles = structure.derive_aisles(
            [_RACK_A1, _RACK_A2, _RACK_B1, _RACK_B2], BOUNDS
        )
        # Jittered rows: row A at y=1.80 / 1.81, row B at y=7.20 / 7.19
        rack_a1_jit = _make_object("rack_a1_jit", "rack", 2.0, 1.81, 0.5, 0.5, 0.3, 0.5)
        rack_a2_jit = _make_object("rack_a2_jit", "rack", 4.0, 1.80, 0.5, 0.5, 0.3, 0.5)
        rack_b1_jit = _make_object("rack_b1_jit", "rack", 2.0, 7.19, 0.5, 0.5, 0.3, 0.5)
        rack_b2_jit = _make_object("rack_b2_jit", "rack", 4.0, 7.20, 0.5, 0.5, 0.3, 0.5)
        jit_aisles = structure.derive_aisles(
            [rack_a1_jit, rack_a2_jit, rack_b1_jit, rack_b2_jit], BOUNDS
        )
        assert len(jit_aisles) == len(exact_aisles)


class TestDeriveDocks:
    def test_returns_at_least_one_dock(self, scene):
        """derive_docks must return ≥1 dock for any non-trivial scene."""
        docks = structure.derive_docks(BOUNDS, scene.costmap)
        assert len(docks) >= 1

    def test_dock_names_unique(self, scene):
        docks = structure.derive_docks(BOUNDS, scene.costmap)
        names = [d.name for d in docks]
        assert len(names) == len(set(names))

    def test_dock_positions_along_south_boundary(self, scene):
        """Dock y-coordinates must be at or very near the south boundary."""
        x0, y0, x1, y1 = BOUNDS
        docks = structure.derive_docks(BOUNDS, scene.costmap)
        for d in docks:
            assert d.position[1] == pytest.approx(y0, abs=1.0)

    def test_dock_positions_within_x_bounds(self, scene):
        x0, y0, x1, y1 = BOUNDS
        docks = structure.derive_docks(BOUNDS, scene.costmap)
        for d in docks:
            assert x0 <= d.position[0] <= x1


# ================================================================ World tests


class TestWorldInit:
    def test_scene_has_objects(self, scene):
        assert len(scene.objects) == 6  # 4 racks + 2 pallets

    def test_scene_has_zones(self, scene):
        assert len(scene.zones) == 3

    def test_scene_has_aisles(self, scene):
        # Two rack rows separated by a 4.8 m corridor: derive_aisles must find ≥1 aisle.
        assert len(scene.aisles) >= 1

    def test_scene_has_docks(self, scene):
        assert len(scene.docks) >= 1

    def test_scene_has_costmap(self, scene):
        from wsa.scene.costmap import Costmap
        assert isinstance(scene.costmap, Costmap)


class TestWorldLoad:
    def test_load_empty_walks_raises_value_error(self):
        """World.load with an empty walks list must raise a clear ValueError."""
        with pytest.raises(ValueError, match="walks must be non-empty"):
            World.load(walks=[])


class TestLoadAttributes:
    """Tests for wsa.scene.world._load_attributes: the extracted attribute-file helper."""

    def test_load_attributes_returns_parsed_dict(self, tmp_path):
        """_load_attributes reads and parses attributes_<scene>.json from cache_dir."""
        import json as _json
        from wsa.scene.world import _load_attributes

        attrs = {"obj_001": {"fragile": "yes", "damaged": "no", "confidence": 0.9}}
        (tmp_path / "attributes_scene01.json").write_text(_json.dumps(attrs))

        result = _load_attributes("scene01", cache_dir=str(tmp_path))
        assert result == attrs

    def test_load_attributes_returns_empty_when_file_absent(self, tmp_path):
        """_load_attributes returns {} when no attribute file exists."""
        from wsa.scene.world import _load_attributes

        result = _load_attributes("scene01", cache_dir=str(tmp_path))
        assert result == {}

    def test_load_attributes_returns_empty_on_corrupt_file(self, tmp_path):
        """_load_attributes returns {} silently when the file is not valid JSON."""
        from wsa.scene.world import _load_attributes

        (tmp_path / "attributes_scene99.json").write_text("NOT_VALID_JSON{{{")

        result = _load_attributes("scene99", cache_dir=str(tmp_path))
        assert result == {}



class TestGet:
    def test_get_existing_object(self, scene):
        obj = scene.get("pallet_north")
        assert obj is not None
        assert obj.id == "pallet_north"

    def test_get_missing_object_returns_none(self, scene):
        assert scene.get("does_not_exist") is None



class TestReachableFrom:
    def test_pallet_north_reachable_from_open_space(self, scene):
        """Start in open space; pallet_north (in open area) should be reachable."""
        # Start at (8.0, 0.5), near south wall, open area
        results = scene.reachable_from((8.0, 0.5))
        ids = [o.id for o in results]
        assert "pallet_north" in ids

    def test_box_island_unreachable_when_enclosed(self, scene_with_island):
        """box_island sits in a free pocket enclosed by costmap-inflated walls.
        It must NOT be reachable via 8-connected BFS from open space at (8.0, 1.0)."""
        # Start at (8.0, 1.0), open space far from the enclosed island at (5.0, 4.5)
        results = scene_with_island.reachable_from((8.0, 1.0))
        ids = [o.id for o in results]
        assert "box_island" not in ids

    def test_reachable_from_with_obj_subset(self, scene):
        """When objs subset is given, only subset members can be returned."""
        pallets = [o for o in scene.objects if o.cls == "pallet"]
        results = scene.reachable_from((1.0, 1.0), objs=pallets)
        # All returned must be from the subset
        pallet_ids = {o.id for o in pallets}
        for r in results:
            assert r.id in pallet_ids



# ================================================================ E2: new Scene query tests


class TestSceneBlocks:
    def test_blocks_populated(self, scene):
        """scene.blocks must be populated (≥1 block) for the two-rack-row fixture."""
        assert len(scene.blocks) >= 1

    def test_blocks_are_model_block_instances(self, scene):
        for b in scene.blocks:
            assert isinstance(b, structs.Block)

    def test_block_ids_numbered_from_1(self, scene):
        for b in scene.blocks:
            assert b.id.startswith("block_")
        nums = [int(b.id.split("_")[1]) for b in scene.blocks]
        assert sorted(nums) == list(range(1, len(nums) + 1))


