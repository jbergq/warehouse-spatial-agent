import numpy as np
import pytest
from wsa.scene import Scene
from wsa.scene.view import View


@pytest.fixture(scope="module")
def sc():
    return Scene.load("scene01", walks=["009"])


def _a_visible(sc):
    """An (object_id, walk, idx) where the object is comfortably in front + on-screen."""
    from wsa.scene import viewsearch as _v
    oid = "obj_004240"
    walk, idx, _ = _v.ranked_frames(sc._raw, oid, k=1)[0]
    return oid, walk, idx


def test_project_matches_geometry(sc):
    from wsa import geometry
    oid, walk, idx = _a_visible(sc)
    v = View(sc, walk, idx)
    p = v.project(oid)
    # compare against the raw projection
    K = sc._raw.camera.K
    T_cw = sc._raw.walks[walk].T_cw(idx)
    corners = sc._raw.get(oid).obb.corners
    uv, depth = geometry.project(K, T_cw, corners, optical="gl")
    assert p["depth"] > 0
    assert abs(p["box"][0] - float(uv[:, 0].min())) < 1.0
    assert abs(p["box"][2] - float(uv[:, 0].max())) < 1.0


def test_distance_and_pos(sc):
    oid, walk, idx = _a_visible(sc)
    v = View(sc, walk, idx)
    assert v.pos.shape == (3,)
    expected = float(np.linalg.norm(sc[oid].center - v.pos))
    assert abs(v.distance(oid) - expected) < 1e-6


def test_bearing_sign_left_right(sc):
    """An object to the right of heading has positive bearing; left is negative."""
    oid, walk, idx = _a_visible(sc)
    v = View(sc, walk, idx)
    b = v.bearing(oid)
    # bearing magnitude should be within the camera FoV-ish for a centered visible object
    assert -90.0 < b < 90.0
    # synthetic check: a point straight ahead has ~0 bearing
    ahead = v.pos + v.heading * 5.0
    assert abs(v._bearing_xy(ahead)) < 1.0          # helper used internally
    # sign check: clockwise-perp of heading is to the RIGHT → positive bearing
    hx, hy = v.heading[:2]
    right = v.pos + np.array([hy, -hx, 0.0]) * 5.0
    left = v.pos + np.array([-hy, hx, 0.0]) * 5.0
    assert v._bearing_xy(right) > 0
    assert v._bearing_xy(left) < 0


def test_objects_includes_visible_excludes_structure_and_behind(sc):
    oid, walk, idx = _a_visible(sc)
    v = View(sc, walk, idx)
    sel = v.objects()
    ids = set(sel.ids())
    assert oid in ids                                   # the known-visible object is in view
    assert all(sc[i].cls not in {"wall", "column", "ceiling", "floor"} for i in ids)  # shell excluded
    # an object far behind the camera must not appear
    behind = min(sc.objects().all(), key=lambda e: float(np.dot(e.center - v.pos, v.heading)))
    assert behind.id not in ids


def test_objects_skips_tombstoned_entities(sc):
    """objects() must not crash when a forked scene tombstones a visible entity."""
    oid, walk, idx = _a_visible(sc)
    v = View(sc, walk, idx)
    assert oid in set(v.objects().ids())     # sanity: entity is visible in original scene
    # Fork the scene by picking the entity: _ents[i] is set to None (tombstoned).
    forked = sc.pick(sc[oid])
    vf = View(forked, walk, idx)
    visible_ids = set(vf.objects().ids())    # must not raise AttributeError on None
    assert oid not in visible_ids            # removed entity must be excluded


def test_objects_is_filterable_selection(sc):
    oid, walk, idx = _a_visible(sc)
    v = View(sc, walk, idx)
    pallets = v.objects().of_class("pallet")
    assert pallets.count() <= v.objects().count()
    assert all(e.cls == "pallet" for e in pallets.all())


# ── Phase B1: rendering ────────────────────────────────────────────────────────


def test_image_renders_frame(monkeypatch, sc):
    import wsa.scene.view as vmod
    H, W = sc._raw.camera.height, sc._raw.camera.width
    monkeypatch.setattr(vmod.render.dataset, "read_frame",
                        lambda *a, **k: np.zeros((H, W, 3), np.uint8))
    oid, walk, idx = _a_visible(sc)
    img = View(sc, walk, idx).image(show=oid)
    assert img.ndim == 3 and img.shape[2] == 3


def test_crop_is_tight_and_upscaled(monkeypatch, sc):
    import wsa.scene.view as vmod
    H, W = sc._raw.camera.height, sc._raw.camera.width
    monkeypatch.setattr(vmod.render.dataset, "read_frame",
                        lambda *a, **k: np.zeros((H, W, 3), np.uint8))
    oid, walk, idx = _a_visible(sc)
    v = View(sc, walk, idx)
    crop = v.crop(oid)
    assert crop.ndim == 3
    # crop must be non-empty AND differ from the full frame (it was cropped/resized)
    assert crop.size > 0 and crop.shape != (H, W, 3)


def _loaded_pallet(sc):
    """A loaded pallet + a frame that sees it (so its cargo projects above the base)."""
    from wsa.scene import viewsearch as _v
    for p in sc.goods().of_class("pallet").all():
        if p.load().count() >= 3:
            fr = _v.ranked_frames(sc._raw, p.id, k=1)
            if fr and fr[0][0] == "009":
                return p, fr[0][1]
    raise AssertionError("no loaded pallet visible in walk 009")


def test_crop_box_frames_pallet_unit_not_just_base(sc):
    """A pallet's crop box spans the whole UNIT (pallet + cargo), taller than the bare
    base box, reaching up to the top of the loaded boxes (the bug: crop missed the cargo)."""
    p, idx = _loaded_pallet(sc)
    v = View(sc, "009", idx)
    base = v.project(p)["box"]
    unit = v._crop_box(p)
    assert (unit[3] - unit[1]) > (base[3] - base[1]) + 5          # unit box is materially taller
    load_top_v = min(v.project(g)["box"][1] for g in p.load().all())
    assert unit[1] <= load_top_v + 1                              # reaches the top of the cargo


def test_crop_box_selection_is_union_no_autoexpand(sc):
    """A Selection/list frames exactly its members' union (no per-item unit expansion)."""
    p, idx = _loaded_pallet(sc)
    v = View(sc, "009", idx)
    load = p.load()
    box = v._crop_box(load)
    boxes = [v.project(g)["box"] for g in load.all()]
    assert box == (min(b[0] for b in boxes), min(b[1] for b in boxes),
                   max(b[2] for b in boxes), max(b[3] for b in boxes))


def test_crop_box_non_pallet_is_itself(sc):
    """A non-pallet entity (no load()) frames just its own box."""
    fk = sc.objects().of_class("forklift").first()
    assert not hasattr(fk, "load")
    v = View(sc, "009", 100)
    assert v._crop_box(fk) == v.project(fk)["box"]


def test_mark_labels_match_show_order(monkeypatch, sc):
    """mark=True numbers the shown entities 1..n in order; the agent maps mark k -> show[k-1]."""
    import wsa.scene.view as vmod
    labels = []
    real = vmod.egoview.draw_box
    monkeypatch.setattr(vmod.egoview, "draw_box",
                        lambda *a, label=None, **k: (labels.append(label), real(*a, label=label, **k))[1])
    monkeypatch.setattr(vmod.render.dataset, "read_frame",
                        lambda *a, **k: np.zeros((sc._raw.camera.height, sc._raw.camera.width, 3), np.uint8))
    oid, walk, idx = _a_visible(sc)
    v = View(sc, walk, idx)
    sel = v.objects().of_class("pallet")
    v.image(show=sel, mark=True)
    shown = [lab for lab in labels if lab is not None]
    assert shown[:3] == ["1", "2", "3"][:len(shown)]
