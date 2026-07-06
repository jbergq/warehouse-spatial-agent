from wsa.scene import Scene
from evals.suites import grounding
from evals.core.bundle import Answer, Bundle


def _bundle_for(item, got_id):
    ans = Answer(text="", object_id=got_id, object_ids=[got_id], value=None, unit=None,
                 verdict=None, confidence=None, place=None, route_m=None, route_ok=None,
                 status="solved")
    scene = Scene.load(item.scene, walks=["009"])
    gt = grounding.gt(item, scene)               # geometry GT (no model)
    return Bundle(suite="grounding", item=item.id, scene=item.scene, task=item.query,
                  run_status="ok", status="solved", answer=ans, trace=[], plan=[],
                  plan_facts={}, flags=[], errors=[], gt=gt, elapsed_s=0.0)


def test_grounding_gt_ids_are_all_resolvable():
    for item in grounding.ITEMS:
        scene = Scene.load(item.scene, walks=item.view_walks)
        assert grounding.gt(item, scene)["ids"][0] is not None


def test_grounding_item_discriminates_right_vs_wrong_id():
    item = next(i for i in grounding.ITEMS if i.id == "G2")
    scene = Scene.load(item.scene, walks=item.view_walks)
    right = grounding.gt(item, scene)["ids"][0]
    chk = grounding.CHECKS[0]
    assert chk.score(item, _bundle_for(item, right)).passed is True
    assert chk.score(item, _bundle_for(item, "obj_does_not_exist")).passed is False


def test_cli_scores_a_canned_child_bundle(monkeypatch, capsys, tmp_path):
    """Parent-side plumbing (no real agent): a canned child bundle with the correct
    id must flow child-result -> Bundle.from_dict -> CHECKS -> report table + log."""
    import json

    from evals.core import cli, runner

    item = next(i for i in grounding.ITEMS if i.id == "G1")
    right = grounding.gt(item, Scene.load(item.scene, walks=item.view_walks))["ids"][0]
    canned = _bundle_for(item, right).to_dict()   # a serialized, correct child bundle
    monkeypatch.setattr(runner, "run_item", lambda cmd, out, timeout: (canned, 0.0))

    rc = cli.main(["grounding", "--items", "G1", "--log-dir", str(tmp_path)])
    out = capsys.readouterr().out
    assert rc == 0
    assert "programmatic: 1/1 passed" in out            # the check passed, table reflects it

    log = json.load(open(next(iter(tmp_path.glob("grounding-*.json")))))
    assert log["items"]["G1"]["verdicts"][0]["passed"] is True


def test_cli_survives_a_check_that_raises_and_still_writes_the_log(monkeypatch, tmp_path):
    """I1 end-to-end: a check raising mid-loop (e.g. a JudgeCheck's stochastic parse
    failure) must not lose the whole run's audit log. The item loop continues past
    the raise, and render_table/write_log (which run AFTER the loop) still execute."""
    import json

    from evals.core import cli, runner

    g1 = next(i for i in grounding.ITEMS if i.id == "G1")
    g2 = next(i for i in grounding.ITEMS if i.id == "G2")
    right_g1 = grounding.gt(g1, Scene.load(g1.scene, walks=g1.view_walks))["ids"][0]
    right_g2 = grounding.gt(g2, Scene.load(g2.scene, walks=g2.view_walks))["ids"][0]
    canned = {"G1": _bundle_for(g1, right_g1).to_dict(), "G2": _bundle_for(g2, right_g2).to_dict()}

    def _run_item(cmd, out, timeout):
        item_id = cmd[4]   # [sys.executable, "-m", "evals.core.child", suite, item.id, out]
        return canned[item_id], 0.0
    monkeypatch.setattr(runner, "run_item", _run_item)

    real_score = grounding.CHECKS[0].score

    def _score_raise_on_g1(item, bundle):
        if item.id == "G1":
            raise ValueError("simulated stochastic scorer failure")
        return real_score(item, bundle)
    monkeypatch.setattr(grounding.CHECKS[0], "score", _score_raise_on_g1)

    rc = cli.main(["grounding", "--items", "G1,G2", "--log-dir", str(tmp_path)])
    assert rc == 0   # the run completes even though one item's check raised

    log = json.load(open(next(iter(tmp_path.glob("grounding-*.json")))))
    g1_verdict = log["items"]["G1"]["verdicts"][0]
    g2_verdict = log["items"]["G2"]["verdicts"][0]
    assert g1_verdict["passed"] is False
    assert "score error" in g1_verdict["detail"]
    assert g2_verdict["passed"] is True   # the loop continued past G1's raise to G2
