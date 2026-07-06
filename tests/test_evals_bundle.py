from evals.core.bundle import Item, Answer, Bundle  # noqa: F401 (Item: interface-completeness import)


def test_bundle_round_trips_through_dict():
    ans = Answer(text="16 boxes", object_id="obj_1", object_ids=["obj_1"],
                 value=16, unit="count", verdict=None, confidence=None,
                 place=None, route_m=None, route_ok=None, status="solved")
    b = Bundle(suite="grounding", item="G1", scene="scene01", task="Q?",
               run_status="ok", status="solved", answer=ans, trace=[],
               plan=[], plan_facts={}, flags=[], errors=[], gt={"ids": ["obj_1"]},
               elapsed_s=1.5)
    d = b.to_dict()
    assert d["answer"]["value"] == 16
    assert d["item"] == "G1"
    b2 = Bundle.from_dict(d)
    assert b2.answer.value == 16
    assert b2.gt == {"ids": ["obj_1"]}


def test_answer_from_outcome_extracts_typed_fields():
    class FakeRoute:
        length_m = 12.3
        ok = True
    class FakeOutcome:
        answer = "done"; object_id = "obj_9"; object_ids = None  # noqa: E702
        value = 3; unit = "count"; verdict = None; confidence = None  # noqa: E702
        place = None; route = FakeRoute(); status = "solved"  # noqa: E702
    a = Answer.from_outcome(FakeOutcome())
    assert a.value == 3 and a.route_m == 12.3 and a.route_ok is True
    assert a.object_id == "obj_9"
