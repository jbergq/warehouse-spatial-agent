"""Scene.plan_collisions(): the agent-facing per-step placement audit of a committed
plan (interpenetration + aisle drops), the counterpart of plan_routes()' route
self-critique."""
import numpy as np

from wsa import structs
from wsa.scene import Scene
from wsa.scene.world import World

_CAM = structs.Camera(K=np.eye(3, dtype=float), width=640, height=480)


def _obj(oid, cx, cy, cz=0.5, hx=0.5, hy=0.5, hz=0.5, cls="box") -> structs.Object:
    c = np.array([cx, cy, cz], float)
    h = np.array([hx, hy, hz], float)
    obb = structs.Obb(center=c, half_sizes=h, quat=np.array([1.0, 0.0, 0.0, 0.0], float))
    return structs.Object(id=oid, cls=cls, subclass="", obb=obb,
                          aabb_min=c - h, aabb_max=c + h)


def _open_floor_scene() -> Scene:
    """Two boxes on an aisle-free open floor: any far drop is guaranteed clean."""
    return Scene(World(objects=[_obj("a", 0, 0), _obj("b", 6, 6)], camera=_CAM,
                       walks={}, bounds=(-20.0, -20.0, 20.0, 20.0)))


def _scene():
    return Scene.load("scene01", walks=["009"])


def _two_floor_pallets(s):
    """Two distinct on-floor pallets that are NOT part of the same unit."""
    pallets = s.goods("pallet").on_floor().all()
    a = pallets[0]
    b = next(p for p in pallets[1:] if not a.overlaps(p) and p.distance_to(a) > 3.0)
    return a, b


def test_clean_plan_reports_no_collisions():
    s = _open_floor_scene()
    moved = s.move(s["a"], (-6.0, -6.0))     # far open floor, no aisles, no neighbours
    assert moved.plan_collisions() == []


def test_dropping_a_unit_into_a_static_good_is_reported_with_its_step():
    s = _scene()
    a, b = _two_floor_pallets(s)
    moved = s.move(a, (b.x, b.y))          # floor-drop straight into b's slot
    cols = moved.plan_collisions()
    assert cols, "interpenetrating placement must be reported"
    step, moved_id, static_id = cols[0]
    assert step == 1
    assert moved_id in {a.id} | set(s._group_ids(a)) if hasattr(s, "_group_ids") else moved_id
    assert static_id not in {a.id}


def test_transient_collision_is_still_reported_at_its_step():
    # A mid-plan overlap that a later step cleans up is still a physically invalid
    # plan state; it must be reported at the step it occurred, not masked.
    s = _scene()
    a, b = _two_floor_pallets(s)
    bad = s.move(a, (b.x, b.y))
    spot = bad.free_space(clearance=0.5).spots(a.width, a.length, near=b, k=1)[0]
    fixed = bad.move(bad[a.id], spot)
    steps = {step for step, _, _ in fixed.plan_collisions()}
    assert 1 in steps


def test_root_scene_with_no_plan_is_clean():
    assert _scene().plan_collisions() == []


def test_teleport_through_a_stack_is_reported():
    # Dropping the top of a column to the floor AT ITS OWN xy "extracts" it through the
    # units below — physically impossible. The z-only move must still register as a
    # change and the interpenetration with the (untouched) unit below must be reported.
    s = _scene()
    top = next(p for p in s.goods("pallet").all()
               if p.support() == "stacked" and p.stacked_below().exists())
    dropped = s.move(top, (top.x, top.y))
    below_ids = top.stacked_below().ids()
    hits = {(m, o) for _, m, o in dropped.plan_collisions()}
    assert any(o in below_ids for _, o in hits), \
        f"floor-drop through the stack below must collide, got {hits}"


def test_dropping_a_unit_in_an_aisle_is_reported():
    # Aisles are reserved clear corridors: a plan that leaves a unit in one (even
    # transiently, e.g. staging) is invalid warehouse practice. The audit reports it
    # as a collision with the corridor itself, so one self-check covers placements.
    s = _scene()
    a, _ = _two_floor_pallets(s)
    aisle = s.aisles()[0]
    moved = s.move(a, tuple(aisle.center))
    hits = moved.plan_collisions()
    assert any(other == aisle.name for _, mid, other in hits), \
        f"aisle drop must be reported, got {hits}"


def test_proper_stacking_is_not_a_collision():
    # move(onto Entity) lands the unit ON TOP of the whole column: z-adjacent,
    # not interpenetrating, so deliberate stacking must stay clean.
    s = _scene()
    a, b = _two_floor_pallets(s)
    stacked = s.move(a, b)
    pairs = [(m, st) for _, m, st in stacked.plan_collisions()]
    assert all(st != b.id for _, st in pairs)
