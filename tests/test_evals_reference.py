from wsa.scene import Scene
from evals.core import reference


def test_retrieval_plan_reports_core_fields_on_obj_005848():
    s = Scene.load("scene01", walks=["009"])
    r = reference.retrieval_plan(s, "obj_005848", width=1.0)
    assert r["target"] == "obj_005848"
    assert r["n"] >= 1                      # genuinely buried
    assert r["dock"].startswith("dock_")
    assert isinstance(r["route_ok"], bool)


def test_pickable_is_false_under_a_separate_pallet_load():
    s = Scene.load("scene01", walks=["009"])
    buried = reference.biggest_pallet_stack(s)
    assert buried.stack_above().count() >= 1
    assert reference.pickable(buried) is False


# obj_005173 is a genuine 1-unit floor stack with open floor nearby.

def test_stage_lane_seats_a_genuine_floor_stack_target():
    s = Scene.load("scene01", walks=["009"])
    t = s["obj_005173"]
    assert t.stack_above().count() >= 1
    placed = reference.stage_lane(s, t)
    assert placed is not None


def test_lane_for_reports_the_chosen_pack_unplaced():
    s = Scene.load("scene01", walks=["009"])
    t = s["obj_005173"]
    lane, field = reference.lane_for(s, t)
    assert lane.pack in ("row", "queue")
    # lane_for itself never places: the same lane can still be placed by the caller.
    assert lane.place(field, near=t, avoid=s.aisles()) is not None
