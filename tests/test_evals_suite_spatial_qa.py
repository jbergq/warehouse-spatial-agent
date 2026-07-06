from wsa.scene import Scene

from evals.core.bundle import Answer, Bundle
from evals.suites import spatial_qa


def _answer(**over):
    base = dict(text="", object_id=None, object_ids=None, value=None, unit=None,
                verdict=None, confidence=None, place=None, route_m=None, route_ok=None,
                status="solved")
    base.update(over)
    return Answer(**base)


def _bundle(item, answer, gt):
    return Bundle(suite="spatial_qa", item=item.id, scene=item.scene, task=item.query,
                  run_status="ok", status="solved", answer=answer, trace=[],
                  plan=[], plan_facts={}, flags=[], errors=[], gt=gt, elapsed_s=0.0)


def test_items_are_the_focused_set():
    assert [i.id for i in spatial_qa.ITEMS] == [
        "Q1", "Q5", "Q7", "Q10", "Q12", "Q15",
        "Q16", "Q20", "Q22", "Q25", "Q27", "Q31",
    ]


def test_checks_for_dispatches_the_right_check_per_kind():
    assert [c.name for c in spatial_qa.checks_for(next(i for i in spatial_qa.ITEMS if i.kind == "id"))] == ["qa-id"]
    assert [c.name for c in spatial_qa.checks_for(next(i for i in spatial_qa.ITEMS if i.kind == "count"))] == ["qa-value"]
    assert [c.name for c in spatial_qa.checks_for(next(i for i in spatial_qa.ITEMS if i.kind == "value"))] == ["qa-value"]
    assert [c.name for c in spatial_qa.checks_for(next(i for i in spatial_qa.ITEMS if i.kind == "name"))] == ["qa-name"]


def test_id_item_requires_one_precise_id_not_an_overbroad_shortlist():
    item = next(i for i in spatial_qa.ITEMS if i.id == "Q7")
    scene = Scene.load(item.scene, walks=["009"])
    gt = spatial_qa.gt(item, scene)
    winner = gt["ids"][0]
    runner_up = next(f.id for f in scene.objects("forklift") if f.id != winner)
    chk = spatial_qa.checks_for(item)[0]

    assert chk.score(item, _bundle(item, _answer(object_id=winner, object_ids=[winner]), gt)).passed is True
    assert chk.score(item, _bundle(item, _answer(object_id=runner_up, object_ids=[runner_up]), gt)).passed is False
    assert chk.score(item, _bundle(item, _answer(object_ids=[winner, runner_up]), gt)).passed is False


def test_count_item_number_only_in_prose_fails_typed_scoring():
    item = next(i for i in spatial_qa.ITEMS if i.id == "Q1")
    chk = spatial_qa.checks_for(item)[0]
    prose_only = _answer(text="there are 663 pallets in the north zone", value=None)
    assert chk.score(item, _bundle(item, prose_only, 663)).passed is False
    typed = _answer(text="663", value=663, unit="count")
    assert chk.score(item, _bundle(item, typed, 663)).passed is True


def test_name_items_match_whole_region_tokens():
    item = next(i for i in spatial_qa.ITEMS if i.id == "Q27")
    scene = Scene.load(item.scene, walks=["009"])
    gt = spatial_qa.gt(item, scene)
    chk = spatial_qa.checks_for(item)[0]
    assert chk.score(item, _bundle(item, _answer(text=f"The answer is {gt}."), gt)).passed is True
    assert chk.score(item, _bundle(item, _answer(text=f"The answer is {gt}0."), gt)).passed is False
