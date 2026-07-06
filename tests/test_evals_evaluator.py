import json
import pytest
from evals.core.bundle import Item, Answer, Bundle  # noqa: F401 (Item: interface-completeness import)
from evals.core.evaluator import Evaluator, RUBRIC_DIMENSIONS


def _bundle():
    ans = Answer(text="done", object_id=None, object_ids=None, value=None, unit=None,
                 verdict=None, confidence=None, place=None, route_m=8.0, route_ok=True,
                 status="solved")
    return Bundle(suite="judge_audit", item="T1", scene="scene01", task="Retrieve it.",
                  run_status="ok", status="solved", answer=ans, trace=[], plan=[],
                  plan_facts={"max_move_m": 3.2, "saw_image": True}, flags=[], errors=[],
                  gt=None, elapsed_s=1.0)


def _canned():
    return json.dumps({d: {"verdict": "good", "rationale": "grounded in facts",
                           "concerns": []} for d in RUBRIC_DIMENSIONS})


def test_judge_returns_all_five_categorical_dimensions():
    ev = Evaluator(complete=lambda system, user: _canned())
    rv = ev.judge(_bundle())
    assert rv.kind == "judge"
    assert set(rv.dimensions) == set(RUBRIC_DIMENSIONS)
    assert rv.dimensions["plan_efficiency"].verdict == "good"
    assert rv.dimensions["plan_efficiency"].rationale


def test_parser_rejects_numeric_scores():
    bad = json.dumps({d: {"verdict": 4, "rationale": "x", "concerns": []}
                      for d in RUBRIC_DIMENSIONS})
    with pytest.raises(ValueError):
        Evaluator(complete=lambda system, user: bad).judge(_bundle())


def test_system_prompt_states_the_rubric_and_forbids_numbers():
    sp = Evaluator().system_prompt()
    for d in RUBRIC_DIMENSIONS:
        assert d in sp
    assert "good" in sp and "concern" in sp and "poor" in sp


def test_bundle_serialized_for_judge_has_no_live_objects():
    ev = Evaluator(complete=lambda system, user: _canned())
    seen = {}
    ev._complete = lambda system, user: (seen.update(user=user), _canned())[1]
    ev.judge(_bundle())
    payload = json.loads(seen["user"])          # must be plain JSON, no live Scene
    assert payload["plan_facts"]["max_move_m"] == 3.2


def test_parser_rejects_missing_dimension():
    incomplete = json.dumps({d: {"verdict": "good", "rationale": "r", "concerns": []}
                             for d in RUBRIC_DIMENSIONS[:-1]})   # one dimension dropped
    with pytest.raises(ValueError):
        Evaluator(complete=lambda system, user: incomplete).judge(_bundle())


def test_parser_rejects_empty_rationale():
    bad = json.dumps({d: {"verdict": "good", "rationale": "", "concerns": []}
                      for d in RUBRIC_DIMENSIONS})
    with pytest.raises(ValueError):
        Evaluator(complete=lambda system, user: bad).judge(_bundle())


def test_parser_rejects_missing_verdict_key():
    bad = json.dumps({d: {"rationale": "r", "concerns": []}    # no "verdict" key at all
                      for d in RUBRIC_DIMENSIONS})
    with pytest.raises(ValueError):
        Evaluator(complete=lambda system, user: bad).judge(_bundle())
