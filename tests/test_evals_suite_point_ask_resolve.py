"""point_ask_resolve item accounting and scoring contract."""
from __future__ import annotations

from wsa.scene import Scene

from evals.suites import point_ask_resolve as par
from evals.core.bundle import Answer, Bundle


def _answer(**over):
    base = dict(text="", object_id=None, object_ids=None, value=None, unit=None,
                verdict=None, confidence=None, place=None, route_m=None, route_ok=None,
                status="solved")
    base.update(over)
    return Answer(**base)


def _bundle(item, resolution):
    return Bundle(suite="point_ask_resolve", item=item.id, scene=item.scene, task=item.query,
                  run_status="ok", status="solved", answer=_answer(), trace=[], plan=[],
                  plan_facts={}, flags=[], errors=[], gt=None, elapsed_s=0.0,
                  resolution=resolution)


def _item(item_id):
    return next(i for i in par.ITEMS if i.id == item_id)


def test_items_are_all_kind_resolve():
    assert par.ITEMS   # non-empty
    assert {i.kind for i in par.ITEMS} == {"resolve"}


def test_every_item_target_is_a_real_id_in_its_scene():
    scenes = {i.scene for i in par.ITEMS}
    for scene_name in scenes:
        scene = Scene.load(scene_name)
        for item in par.ITEMS:
            if item.scene == scene_name:
                assert item.target in scene._by_id, f"{item.id}: {item.target} not real"


def test_the_adversarial_corpus_is_carried_not_dropped():
    assert {"ADV1", "ADV2"} <= {i.id for i in par.ITEMS}


def test_checks_dispatch_exact_for_clean_and_reported_for_adversarial():
    assert par.checks_for(_item("R1"))[0].name == "resolve-exact"
    assert par.checks_for(_item("ADV1"))[0].name == "resolve-reported"
    assert par.checks_for(_item("ADV2"))[0].name == "resolve-reported"
    assert {c.name for c in par.CHECKS} == {"resolve-exact", "resolve-reported"}


def test_clean_item_passes_on_exact_resolution():
    item = _item("R1")
    resolution = {"clicked": item.target, "resolved": item.target, "cls": "forklift",
                  "walk": "009", "frame": 1, "u": 100.0, "v": 100.0,
                  "exact": True, "fallback": False, "occluded": False}
    verdict = par.checks_for(item)[0].score(item, _bundle(item, resolution))
    assert verdict.passed is True


def test_clean_item_fails_not_silently_on_a_different_id():
    item = _item("R1")
    resolution = {"clicked": item.target, "resolved": "obj_099999", "cls": "crate",
                  "walk": "009", "frame": 1, "u": 77.0, "v": 615.0,
                  "exact": False, "fallback": False, "occluded": True}
    verdict = par.checks_for(item)[0].score(item, _bundle(item, resolution))
    assert verdict.passed is False
    assert "obj_099999" in verdict.detail   # the wrong id is reported, not swallowed


def test_clean_item_fails_when_wholly_unresolvable():
    item = _item("R1")
    verdict = par.checks_for(item)[0].score(item, _bundle(item, None))
    assert verdict.passed is False


def test_adversarial_item_passes_when_the_occluder_is_reported():
    item = _item("ADV2")
    resolution = {"clicked": item.target, "resolved": "obj_011386", "cls": "crate",
                  "walk": "006", "frame": 4490, "u": 77.0, "v": 615.0,
                  "exact": False, "fallback": False, "occluded": True}
    verdict = par.checks_for(item)[0].score(item, _bundle(item, resolution))
    assert verdict.passed is True


def test_adversarial_item_fails_on_a_dangerous_exact_on_a_buried_object():
    item = _item("ADV2")
    resolution = {"clicked": item.target, "resolved": item.target, "cls": "pallet",
                  "walk": "006", "frame": 4490, "u": 77.0, "v": 615.0,
                  "exact": True, "fallback": False, "occluded": False}
    verdict = par.checks_for(item)[0].score(item, _bundle(item, resolution))
    assert verdict.passed is False


def test_end_to_end_clean_object_passes_the_check():
    item = _item("R1")
    scene = Scene.load(item.scene, walks=par.WALKS)
    resolution = par.resolve(scene, item.target)
    verdict = par.checks_for(item)[0].score(item, _bundle(item, resolution))
    assert verdict.passed is True


def test_end_to_end_occluded_buried_pallet_passes_via_reported():
    item = _item("ADV2")
    scene = Scene.load(item.scene, walks=par.WALKS)
    resolution = par.resolve(scene, item.target)
    assert resolution is not None                 # at least resolves (not unresolvable)
    assert resolution.get("exact") is not True    # honestly not the buried target
    verdict = par.checks_for(item)[0].score(item, _bundle(item, resolution))
    assert verdict.passed is True                 # the occluder is reported: correct
