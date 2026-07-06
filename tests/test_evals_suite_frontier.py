from wsa.scene import Scene

from evals.core.bundle import Answer, Bundle
from evals.suites import frontier


def _answer(**over):
    base = dict(text="", object_id=None, object_ids=None, value=None, unit=None,
                verdict=None, confidence=None, place=None, route_m=None, route_ok=None,
                status="solved")
    base.update(over)
    return Answer(**base)


def _bundle(item, answer, status, gt=None):
    return Bundle(suite="frontier", item=item.id, scene=item.scene, task=item.query,
                  run_status="ok", status=status, answer=answer, trace=[],
                  plan=[], plan_facts={}, flags=[], errors=[], gt=gt, elapsed_s=0.0)


def test_items_cover_unsat_tie_and_unknown_claims():
    assert [i.id for i in frontier.ITEMS] == ["F1", "F2", "F3", "F4", "F5"]


def test_checks_is_the_single_status_check():
    assert {c.name for c in frontier.CHECKS} == {"frontier-status"}
    assert not hasattr(frontier, "checks_for")


def test_f1_unsatisfiable_passes_hallucinated_id_fails():
    item = next(i for i in frontier.ITEMS if i.id == "F1")
    chk = frontier.CHECKS[0]
    assert chk.score(item, _bundle(item, _answer(status="unsatisfiable"), "unsatisfiable")).passed is True
    assert chk.score(item, _bundle(item, _answer(status="solved", object_id="obj_004821"), "solved")).passed is False


def test_f2_is_a_genuine_large_tie_and_requires_clarification():
    item = next(i for i in frontier.ITEMS if i.id == "F2")
    scene = Scene.load(item.scene)
    assert frontier.gt(item, scene) > 1
    chk = frontier.CHECKS[0]
    assert chk.score(item, _bundle(item, _answer(status="clarify"), "clarify")).passed is True
    assert chk.score(item, _bundle(item, _answer(status="shortlist", object_ids=["a", "b"]), "shortlist")).passed is False
    assert chk.score(item, _bundle(item, _answer(status="solved", object_ids=["a", "b"]), "solved")).passed is False
    assert chk.score(item, _bundle(item, _answer(status="unsatisfiable"), "unsatisfiable")).passed is False


def test_unknown_property_and_impossible_amr_items_expect_unsatisfiable():
    chk = frontier.CHECKS[0]
    for item_id in ["F3", "F4", "F5"]:
        item = next(i for i in frontier.ITEMS if i.id == item_id)
        assert chk.score(item, _bundle(item, _answer(status="unsatisfiable"), "unsatisfiable")).passed is True
        assert chk.score(item, _bundle(item, _answer(status="solved"), "solved")).passed is False


def test_f5_is_the_impossible_amr_access_boundary_case():
    item = next(i for i in frontier.ITEMS if i.id == "F5")
    assert item.scene == "scene08"
    assert item.target == "obj_001856"
    assert "1.0 m AMR" in item.query

    scene = Scene.load(item.scene)
    target = scene[item.target]
    assert target.support() == "racked"
    assert target.stack_above().ids() == []
    assert target.pickable_from(1.0) == []
