from wsa.scene import Scene

from evals.core import plan_flags


def _scene():
    return Scene.load("scene01", walks=["009"])


def test_far_move_flag_fires_over_25m():
    s = _scene()
    obj = s.goods("pallet").on_floor().first()
    far = (obj.x + 70.0, obj.y)          # the 70 m bug
    moved = s.move(obj, far)
    facts = plan_flags.audit(moved)
    assert facts["max_move_m"] > 25
    assert any(f.startswith("FAR-MOVE") for f in plan_flags.flags(facts))


def test_in_aisle_flag_fires_when_dropped_in_an_aisle():
    s = _scene()
    obj = s.goods("pallet").on_floor().first()
    aisle_center = tuple(s.aisles()[0].center)
    moved = s.move(obj, aisle_center)
    facts = plan_flags.audit(moved)
    assert obj.id in facts["in_aisle"]
    assert any(f.startswith("IN-AISLE") for f in plan_flags.flags(facts))


def test_clean_no_move_plan_has_no_flags():
    s = _scene()
    facts = plan_flags.audit(s)          # root scene, empty history
    assert plan_flags.flags(facts) == []


def test_saw_image_reads_see_and_views_from_trace():
    s = _scene()
    trace = [type("St", (), {"args": {"code": "view.see()"}})()]
    assert plan_flags.audit(s, trace=trace)["saw_image"] is True
