import json

from wsa.scene import Scene
from evals.core import child
from evals.core.bundle import Item
from evals.suites import point_ask_resolve


def test_assemble_bundle_carries_typed_answer_plan_and_flags():
    s = Scene.load("scene01", walks=["009"])
    obj = s.goods("pallet").on_floor().first()
    forked = s.move(obj, (obj.x + 70.0, obj.y), note="staged far")   # triggers FAR-MOVE

    class FakeRoute:
        length_m = 8.0
        ok = True

    class FakeStep:
        args = {"code": "view.see()"}; thought = None; rendered = "ok"; reasoning = None  # noqa: E702

    class FakeOutcome:
        answer = "done"; object_id = obj.id; object_ids = None  # noqa: E702
        value = None; unit = None; verdict = None; confidence = None  # noqa: E702
        place = None; route = FakeRoute(); status = "solved"  # noqa: E702
        trace = [FakeStep()]; scene = forked  # noqa: E702

    item = Item(id="T1", scene="scene01", query="Handle it.", kind="plan")
    b = child.assemble_bundle("planning", item, s, FakeOutcome())
    assert b.answer.object_id == obj.id
    assert any(f.startswith("FAR-MOVE") for f in b.flags)
    assert b.plan_facts["saw_image"] is True
    assert b.plan and b.plan[0]["act"] == "move"


def test_build_query_appends_pointer_for_targeted_item():
    s = Scene.load("scene01", walks=["009"])
    tgt = s.goods("pallet").first().id
    item = Item(id="T1", scene="scene01", query="Retrieve pallet {t}.", kind="plan", target=tgt)
    q = child.build_query(item, s)
    assert tgt in q and "pointed at" in q.lower()


# ── kind=="resolve": the child computes resolve() directly, no agent involved ──

def test_assemble_resolve_bundle_uses_the_suite_resolve_fn_not_the_agent():
    s = Scene.load("scene01", walks=point_ask_resolve.WALKS)
    item = next(i for i in point_ask_resolve.ITEMS if i.id == "R1")   # cleanly visible
    b = child.assemble_resolve_bundle("point_ask_resolve", item, s)
    assert b.resolution is not None
    assert b.resolution["exact"] is True
    assert b.answer.object_id == item.target
    assert b.trace == [] and b.plan == []
    assert b.status == "solved"


def test_run_skips_the_agent_entirely_for_kind_resolve(monkeypatch, tmp_path):
    def _boom(self, *a, **k):
        raise AssertionError("ClaudeSDKAgent.solve must not be called for kind=='resolve' items")

    monkeypatch.setattr(child.ClaudeSDKAgent, "solve", _boom)
    out_path = str(tmp_path / "R1.json")
    child.run("point_ask_resolve", "R1", out_path)

    with open(out_path) as fh:
        d = json.load(fh)
    assert d["run_status"] == "ok"
    assert d["resolution"]["exact"] is True
