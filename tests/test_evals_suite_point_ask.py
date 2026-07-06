from wsa.scene import Scene
from evals.suites import point_ask
from evals.core.bundle import Answer, Bundle


def _answer(**over):
    base = dict(text="", object_id=None, object_ids=None, value=None, unit=None,
                verdict=None, confidence=None, place=None, route_m=None, route_ok=None,
                status="solved")
    base.update(over)
    return Answer(**base)


def _bundle(item, answer, gt):
    return Bundle(suite="point_ask", item=item.id, scene=item.scene, task=item.query,
                  run_status="ok", status="solved", answer=answer, trace=[], plan=[],
                  plan_facts={}, flags=[], errors=[], gt=gt, elapsed_s=0.0)


def test_items_are_exactly_the_kept_set():
    assert sorted(i.id for i in point_ask.ITEMS) == \
        ["I11", "I12", "I13", "I14", "I7", "I8", "I9"]


def test_every_item_kind_is_id_count_or_value():
    assert {i.kind for i in point_ask.ITEMS} <= {"id", "count", "value"}


def test_checks_for_dispatches_the_right_check_per_kind():
    id_item = next(i for i in point_ask.ITEMS if i.kind == "id")
    count_item = next(i for i in point_ask.ITEMS if i.kind == "count")
    value_item = next(i for i in point_ask.ITEMS if i.kind == "value")

    assert [c.name for c in point_ask.checks_for(id_item)] == ["point-ask-id"]
    assert [c.name for c in point_ask.checks_for(count_item)] == ["point-ask-value"]
    assert [c.name for c in point_ask.checks_for(value_item)] == ["point-ask-value"]


def test_checks_is_the_union_of_the_two_named_checks():
    names = {c.name for c in point_ask.CHECKS}
    assert names == {"point-ask-id", "point-ask-value"}


def test_i8_directional_east_gt_id_passes_and_wrong_id_fails():
    item = next(i for i in point_ask.ITEMS if i.id == "I8")
    scene = Scene.load(item.scene)
    # the pointed-at object itself must be a real id in its scene
    assert item.target in scene._by_id
    gt = point_ask.gt(item, scene)
    winner = gt["ids"][0]

    chk = point_ask.checks_for(item)[0]
    assert chk.name == "point-ask-id"

    right_bundle = _bundle(item, _answer(object_id=winner, object_ids=[winner]), gt)
    assert chk.score(item, right_bundle).passed is True

    wrong_id = next(e.id for e in scene.objects().all() if e.id != winner)
    wrong_bundle = _bundle(item, _answer(object_id=wrong_id, object_ids=[wrong_id]), gt)
    assert chk.score(item, wrong_bundle).passed is False


def test_every_item_target_is_a_real_id_in_its_own_scene():
    by_scene = {}
    for item in point_ask.ITEMS:
        by_scene.setdefault(item.scene, []).append(item)
    for scene_name, items in by_scene.items():
        scene = Scene.load(scene_name)
        for item in items:
            assert item.target is not None
            assert item.target in scene._by_id, \
                f"{item.id}: target {item.target} not in {scene_name}"


def test_value_items_declare_an_explicit_tol_not_a_ratio_band():
    value_items = [i for i in point_ask.ITEMS if i.kind == "value"]
    assert value_items
    for item in value_items:
        assert isinstance(item.meta.get("tol"), (int, float))


def test_items_span_multiple_distinct_scenes_beyond_scene02():
    scenes = {i.scene for i in point_ask.ITEMS}
    assert len(scenes) >= 4
    assert any(s not in ("scene01", "scene02") for s in scenes)


def test_highest_numbered_scene_used_by_an_item_loads():
    highest = max(point_ask.ITEMS, key=lambda i: int(i.scene.removeprefix("scene"))).scene
    assert highest == "scene14"
    scene = Scene.load(highest)
    assert scene is not None
