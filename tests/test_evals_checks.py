import json

from evals.core.bundle import Item, Answer, Bundle
from evals.core.evaluator import Evaluator, RUBRIC_DIMENSIONS
from evals.core import checks
from evals.core import checks as _checks


def _bundle(answer, gt=None, flags=None):
    return Bundle(suite="s", item="i", scene="scene01", task="q",
                  run_status="ok", status="solved", answer=answer,
                  trace=[], plan=[], plan_facts={}, flags=flags or [],
                  errors=[], gt=gt, elapsed_s=0.0)


def test_score_value_passes_on_typed_value_not_prose():
    item = Item(id="i", scene="scene01", query="q", kind="count")
    ans = Answer(text="the answer", object_id=None, object_ids=None, value=2,
                 unit="count", verdict=None, confidence=None, place=None,
                 route_m=None, route_ok=None, status="solved")
    ok, _ = checks.score_value(item, _bundle(ans, gt=2))
    assert ok is True


def test_score_value_rejects_incidental_number_in_prose():
    # Principle A regression: GT count 2 must NOT pass on "dock_2" / "2 metres".
    item = Item(id="i", scene="scene01", query="q", kind="count")
    ans = Answer(text="the forklift near dock_2 is 2 metres away", object_id=None,
                 object_ids=None, value=None, unit=None, verdict=None,
                 confidence=None, place=None, route_m=None, route_ok=None,
                 status="solved")
    ok, _ = checks.score_value(item, _bundle(ans, gt=2))
    assert ok is False


def test_score_id_matches_on_typed_object_ids():
    item = Item(id="i", scene="scene01", query="q", kind="id")
    ans = Answer(text="", object_id="obj_9", object_ids=["obj_9"], value=None,
                 unit=None, verdict=None, confidence=None, place=None,
                 route_m=None, route_ok=None, status="solved")
    ok, _ = checks.score_id(item, _bundle(ans, gt={"ids": ["obj_9"], "margin": 3.0}))
    assert ok is True


def _id_answer(*ids):
    return Answer(text="", object_id=ids[0] if ids else None, object_ids=list(ids) or None,
                  value=None, unit=None, verdict=None, confidence=None, place=None,
                  route_m=None, route_ok=None, status="solved")


def test_score_single_id_accepts_one_gt_winner():
    item = Item(id="i", scene="scene01", query="q", kind="id")
    gt = {"ids": ["obj_1", "obj_2"], "margin": 4}
    ok, _ = checks.score_single_id(item, _bundle(_id_answer("obj_2"), gt=gt))
    assert ok is True


def test_score_single_id_accepts_the_exact_tie_set():
    # When the ground truth ITSELF is a tie, an answer naming exactly the tied
    # winners is correct (that is what the taught tie policy asks for); it must
    # not fail for not pretending there is a single winner.
    item = Item(id="i", scene="scene01", query="q", kind="id")
    gt = {"ids": ["obj_1", "obj_2"], "margin": 4}
    ok, _ = checks.score_single_id(item, _bundle(_id_answer("obj_1", "obj_2"), gt=gt))
    assert ok is True


def test_score_single_id_rejects_hedged_supersets_and_wrong_ids():
    # Shotgunning extra candidates around the true winners must still fail: the
    # multi-id path demands the EXACT winner set, not any overlap.
    item = Item(id="i", scene="scene01", query="q", kind="id")
    gt = {"ids": ["obj_1", "obj_2"], "margin": 4}
    ok, _ = checks.score_single_id(item, _bundle(_id_answer("obj_1", "obj_2", "obj_3"), gt=gt))
    assert ok is False
    ok, _ = checks.score_single_id(item, _bundle(_id_answer("obj_7"), gt=gt))
    assert ok is False
    ok, _ = checks.score_single_id(item, _bundle(_id_answer(), gt=gt))
    assert ok is False


def test_score_id_all_requires_every_gt_id_present():
    item = Item(id="i", scene="scene01", query="q", kind="pair")
    gt = {"ids": ["obj_1", "obj_2"], "margin": None}
    one_member = Answer(text="", object_id="obj_1", object_ids=["obj_1"], value=None,
                         unit=None, verdict=None, confidence=None, place=None,
                         route_m=None, route_ok=None, status="solved")
    ok, _ = checks.score_id_all(item, _bundle(one_member, gt=gt))
    assert ok is False

    both_members = Answer(text="", object_id=None, object_ids=["obj_1", "obj_2"],
                           value=None, unit=None, verdict=None, confidence=None,
                           place=None, route_m=None, route_ok=None, status="solved")
    ok, _ = checks.score_id_all(item, _bundle(both_members, gt=gt))
    assert ok is True

    extra_ids_still_pass = Answer(text="", object_id=None,
                                   object_ids=["obj_1", "obj_2", "obj_3"], value=None,
                                   unit=None, verdict=None, confidence=None, place=None,
                                   route_m=None, route_ok=None, status="solved")
    ok, _ = checks.score_id_all(item, _bundle(extra_ids_still_pass, gt=gt))
    assert ok is True

    neither = Answer(text="", object_id="obj_nope", object_ids=["obj_nope"], value=None,
                      unit=None, verdict=None, confidence=None, place=None,
                      route_m=None, route_ok=None, status="solved")
    ok, _ = checks.score_id_all(item, _bundle(neither, gt=gt))
    assert ok is False


def test_score_lane_staged_fails_on_no_moves_passes_when_all_staged():
    item = Item(id="i", scene="scene01", query="q", kind="lane")
    ans = Answer(text="yes", object_id=None, object_ids=None, value=None, unit=None,
                 verdict=True, confidence=None, place=None, route_m=None,
                 route_ok=None, status="solved")
    gt = {"ids": ["obj_1", "obj_2"], "n_expected": 2}

    no_moves = _bundle(ans, gt=gt)
    ok, detail = checks.score_lane_staged(item, no_moves)
    assert ok is False
    assert "no moves" in detail

    all_staged = Bundle(suite="s", item="i", scene="scene01", task="q", run_status="ok",
                         status="solved", answer=ans, trace=[], plan=[],
                         plan_facts={"moves": [{"id": "obj_1"}, {"id": "obj_2"}],
                                     "in_aisle": []},
                         flags=[], errors=[], gt=gt, elapsed_s=0.0)
    ok, _ = checks.score_lane_staged(item, all_staged)
    assert ok is True

    in_aisle = Bundle(suite="s", item="i", scene="scene01", task="q", run_status="ok",
                       status="solved", answer=ans, trace=[], plan=[],
                       plan_facts={"moves": [{"id": "obj_1"}, {"id": "obj_2"}],
                                   "in_aisle": ["obj_1"]},
                       flags=[], errors=[], gt=gt, elapsed_s=0.0)
    ok, _ = checks.score_lane_staged(item, in_aisle)
    assert ok is False


def test_score_verdict_uses_typed_bool():
    item = Item(id="i", scene="scene01", query="q", kind="bool")
    ans = Answer(text="no, not pickable", object_id=None, object_ids=None,
                 value=None, unit=None, verdict=False, confidence=0.9, place=None,
                 route_m=None, route_ok=None, status="solved")
    ok, _ = checks.score_verdict(item, _bundle(ans, gt=False))
    assert ok is True


def test_num_token_guard_preserved_verbatim():
    assert checks._num_token_match(2, "the count is 2 here") is True
    assert checks._num_token_match(2, "dock_2 and 2.5 metres") is False


def test_programmatic_check_returns_verdict():
    item = Item(id="i", scene="scene01", query="q", kind="count")
    ans = Answer(text="", object_id=None, object_ids=None, value=5, unit="count",
                 verdict=None, confidence=None, place=None, route_m=None,
                 route_ok=None, status="solved")
    chk = checks.ProgrammaticCheck("count-correct", checks.score_value)
    v = chk.score(item, _bundle(ans, gt=5))
    assert v.kind == "programmatic" and v.passed is True


def test_judge_check_scores_bundle_via_evaluator():
    canned = json.dumps({d: {"verdict": "concern", "rationale": "r", "concerns": ["c"]}
                         for d in RUBRIC_DIMENSIONS})
    ev = Evaluator(complete=lambda system, user: canned)
    chk = _checks.JudgeCheck("plan-quality", evaluator=ev)
    item = Item(id="T1", scene="scene01", query="q", kind="plan")
    ans = Answer(text="", object_id=None, object_ids=None, value=None, unit=None,
                 verdict=None, confidence=None, place=None, route_m=None,
                 route_ok=None, status="solved")
    rv = chk.score(item, _bundle(ans))
    assert rv.kind == "judge"
    assert rv.dimensions["reasoning_soundness"].verdict == "concern"
