from wsa.scene import Scene

from evals.core.bundle import Answer, Bundle
from evals.core import plan_flags
from evals.suites import planning


def _answer(**over):
    base = dict(text="", object_id=None, object_ids=None, value=None, unit=None,
                verdict=None, confidence=None, place=None, route_m=None, route_ok=None,
                status="solved")
    base.update(over)
    return Answer(**base)


def _bundle(item, scene=None, answer=None, gt=None, trace=None):
    facts = plan_flags.audit(scene, trace=trace or []) if scene is not None else {}
    return Bundle(suite="planning", item=item.id, scene=item.scene, task=item.query,
                  run_status="ok", status=(answer.status if answer else "solved"),
                  answer=answer or _answer(), trace=trace or [],
                  plan=[], plan_facts=facts, flags=plan_flags.flags(facts) if facts else [],
                  errors=[], gt=gt, elapsed_s=0.0)


def _facts_bundle(item, facts, answer=None, gt=None, flags=None):
    return Bundle(suite="planning", item=item.id, scene=item.scene, task=item.query,
                  run_status="ok", status=(answer.status if answer else "solved"),
                  answer=answer or _answer(), trace=[], plan=[],
                  plan_facts=facts, flags=flags or [], errors=[], gt=gt, elapsed_s=0.0)


def test_items_are_focused_on_intersection_tasks():
    assert [i.id for i in planning.ITEMS] == ["P1", "P2", "P3", "P4", "P5", "P6"]
    assert {i.kind for i in planning.ITEMS} == {"plan"}


def test_p3_is_a_satisfiable_rack_access_plan_not_an_amr_impossibility():
    item = next(i for i in planning.ITEMS if i.id == "P3")
    assert item.scene == "scene08"
    assert item.target == "obj_001856"
    assert "AMR" not in item.query
    assert "rack-access" in item.query
    assert item.meta["check"] == "direct_pick"

    scene = Scene.load(item.scene)
    target = scene[item.target]
    assert target.support() == "racked"
    assert target.pickable_from(1.0) == []

    gt = planning.gt(item, scene)
    picked = scene.pick(target, note="Rack-access retrieval represented as a direct pick.")
    b = _bundle(item, scene=picked, answer=_answer(text="picked", object_id=target.id), gt=gt)
    v = planning.CHECKS[0].score(item, b)
    assert v.passed is True


def test_reverse_stack_ground_truth_tracks_pallet_units_not_loose_goods():
    item = next(i for i in planning.ITEMS if i.id == "P4")
    scene = Scene.load(item.scene, walks=["009"])
    gt = planning.gt(item, scene)
    assert gt["column"] == ["obj_003779", "obj_003780", "obj_003781", "obj_003782"]
    assert gt["reversed"] == ["obj_003782", "obj_003781", "obj_003780", "obj_003779"]


def test_missing_committed_scene_fails_plan_task():
    item = next(i for i in planning.ITEMS if i.id == "P1")
    scene = Scene.load(item.scene, walks=["009"])
    gt = planning.gt(item, scene)
    b = _bundle(item, scene=None, answer=_answer(text="I would move the blocker."), gt=gt)
    v = planning.CHECKS[0].score(item, b)
    assert v.passed is False
    assert "no committed plan" in v.detail


def test_retrieve_restore_requires_target_pick_and_restored_blockers():
    item = next(i for i in planning.ITEMS if i.id == "P1")
    scene = Scene.load(item.scene, walks=["009"])
    gt = planning.gt(item, scene)
    target = scene[item.target]
    blocker = target.stack_above().first()
    assert blocker is not None

    base_facts = {
        "moves": [{"id": blocker.id, "to": (0.0, 0.0), "dist_m": 2.0}],
        "picked": [target.id],
        "restored": [],
        "saw_image": False,
    }
    b = _facts_bundle(item, base_facts, _answer(text="picked", object_id=target.id), gt)
    v = planning.CHECKS[0].score(item, b)
    assert v.passed is False
    assert "restore" in v.detail

    restored_facts = {**base_facts, "restored": [blocker.id]}
    b = _facts_bundle(item, restored_facts,
                      _answer(text="picked and restored", object_id=target.id), gt)
    assert planning.CHECKS[0].score(item, b).passed is True


def test_intermediate_aisle_drop_is_flagged_even_if_final_state_is_clean():
    scene = Scene.load("scene01", walks=["009"])
    obj = scene.goods("pallet").on_floor().first()
    dropped = scene.move(obj, tuple(scene.aisles()[0].center))
    restored = dropped.move(dropped[obj.id], obj)
    facts = plan_flags.audit(restored)
    assert any(step.get("in_aisle") for step in facts["step_flags"])
    assert any(f.startswith("IN-AISLE") for f in plan_flags.flags(facts))


def test_single_id_check_rejects_overbroad_shortlist():
    from evals.core import checks

    item = planning.ITEMS[0]
    answer = _answer(object_ids=["obj_ok", "obj_extra"], object_id=None)
    b = Bundle(suite="s", item=item.id, scene=item.scene, task=item.query,
               run_status="ok", status="shortlist", answer=answer, trace=[],
               plan=[], plan_facts={}, flags=[], errors=[],
               gt={"ids": ["obj_ok"], "margin": 1.0}, elapsed_s=0.0)
    ok, detail = checks.score_single_id(item, b)
    assert ok is False
    assert "expected one winner" in detail
