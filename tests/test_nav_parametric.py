"""Parametric navigation (vehicle width) + Route analytics.

Covers Costmap.distance_field / inflate / component_at, Scene.route(width=...),
Selection.reachable_from(width=...) and the spatial Route wrapper
(min_clearance / regions_traversed): additive surface, default behaviour
unchanged.
"""
from __future__ import annotations

import numpy as np
import pytest

from wsa.scene import Scene

from _scenes import require_scene


@pytest.fixture(scope="module")
def scene() -> Scene:
    return Scene.load("scene01")


@pytest.fixture(scope="module")
def dock(scene) -> str:
    docks = scene.docks()
    assert docks, "scene01 should have docks"
    return docks[0].name


@pytest.fixture(scope="module")
def scene05() -> Scene:
    require_scene("scene05")
    return Scene.load("scene05", walks=["001"])


def test_route_gates_unreachable_entity(scene05):
    """An Entity goal genuinely unreachable at the queried width returns ok=False. The
    route is gated on reachable_from connectivity, so it does NOT snap to a far cell on
    the component and report a misleading short route."""
    s = scene05
    fk = s["obj_015642"]                       # a forklift sealed off at 1.5 m width
    assert fk.id not in {e.id for e in s.objects("forklift").reachable_from("dock_2", width=1.5)}
    assert s.route("dock_2", fk, width=1.5).ok is False
    # a reachable object at the default width still routes fine
    g = s.goods().reachable_from("dock_2").nearest_to("dock_2")
    assert g is not None and s.route("dock_2", g).ok is True


# ------------------------------------------------------------- distance field
def test_distance_field_nonneg_and_memoised(scene):
    cm = scene._costmap
    df = cm.distance_field()
    assert df.shape == cm.shape
    assert df.dtype == np.float32
    assert (df >= 0.0).all()
    assert cm.distance_field() is df            # memoised, same array object


def test_inflate_does_not_mutate_and_is_wider(scene):
    cm = scene._costmap
    base_occ = int((cm.grid != 0).sum())
    wide = cm.inflate(1.0)                       # 0.5 m radius
    assert wide is not cm
    assert wide.raw is cm.raw                    # shares the uninflated occupancy
    assert int((wide.grid != 0).sum()) >= base_occ   # wider vehicle → more blocked
    assert int((cm.grid != 0).sum()) == base_occ      # original untouched


def test_components_and_nearest_free(scene):
    cm = scene._costmap
    comp = cm.components()
    nf = cm.nearest_free()
    assert comp.shape == cm.shape
    assert nf.shape == (*cm.shape, 2)
    assert cm.components() is comp and cm.nearest_free() is nf   # memoised
    # Free cells map to themselves; occupied cells map to a free, in-bounds cell.
    free = cm.grid == 0
    fr = np.argwhere(free)[0]
    assert tuple(nf[fr[0], fr[1]]) == (fr[0], fr[1])
    occ = np.argwhere(~free)[0]
    tr, tc = nf[occ[0], occ[1]]
    assert free[tr, tc]


# ---------------------------------------------------- reachable_from(width=...)
def test_reachable_width_subset_of_candidates(scene, dock):
    cand = scene.goods()
    wide = cand.reachable_from(dock, width=2.0)
    # The filtered set is always a subset of the candidates it filtered.
    assert set(wide.ids()) <= set(cand.ids())
    assert wide.count() <= cand.count()


def test_reachable_width_none_unchanged(scene, dock):
    a = set(scene.goods().reachable_from(dock).ids())
    b = set(scene.goods().reachable_from(dock, width=None).ids())
    assert a == b


def test_dock_reachable_area_shrinks_with_width(scene, dock):
    """A wider vehicle reaches a strict subset of the floor: the dock's connected
    free-space area is monotone non-increasing in vehicle width. (Object counts are
    NOT monotone for densely-packed goods, per the module note in the report,
    because reachability snaps an object's centre to its nearest aisle cell.)"""
    from wsa.scene import planner

    start = tuple(float(v) for v in scene._point(dock))

    def dock_free_cells(width):
        cm = scene._costmap if width is None else scene._costmap.inflate(width / 2)
        sp_ = planner.approach_point(cm, start)
        lbl = cm.component_at(*sp_) if sp_ else 0
        return int((cm.components() == lbl).sum()) if lbl else 0

    areas = [dock_free_cells(w) for w in (None, 1.0, 2.0, 4.0)]
    assert all(areas[i] >= areas[i + 1] for i in range(len(areas) - 1)), areas


# --------------------------------------------------------------- route + Route
def test_route_width_none_matches_today(scene, dock):
    g = scene.goods().reachable_from(dock).nearest_to(dock)
    assert g is not None
    r = scene.route(dock, g)                     # default
    # Proxies structs.Route exactly.
    assert isinstance(r.ok, (bool, np.bool_))
    assert r.ok
    assert r.length_m > 0.0
    assert r.waypoints.shape[1] == 2

    # Same plan via the underlying planner on the default costmap.
    from wsa.scene import planner
    sp_xy = tuple(float(v) for v in scene._point(dock))
    gp = planner.approach_point(scene._costmap, tuple(float(v) for v in scene._point(g)))
    raw = planner.route(scene._costmap, sp_xy, gp or scene._point(g))
    assert raw.ok == r.ok
    assert raw.length_m == pytest.approx(r.length_m)
    assert np.array_equal(raw.waypoints, r.waypoints)


def test_min_clearance_nonneg(scene, dock):
    g = scene.goods().reachable_from(dock).nearest_to(dock)
    r = scene.route(dock, g)
    c = r.min_clearance()
    assert c >= 0.0
    # Clearance must not exceed the global max free-space distance.
    assert c <= float(scene._costmap.distance_field().max()) + 1e-6


def test_regions_traversed_contains_waypoints(scene, dock):
    g = scene.goods().reachable_from(dock).nearest_to(dock)
    r = scene.route(dock, g)
    regions = r.regions_traversed()
    # No duplicates, preserved order, and each region really contains a waypoint.
    names = [reg.name for reg in regions]
    assert len(names) == len(set(names))
    wps = r.waypoints
    for reg in regions:
        x0, y0, x1, y1 = reg.bbox
        inside = ((wps[:, 0] >= x0) & (wps[:, 0] <= x1)
                  & (wps[:, 1] >= y0) & (wps[:, 1] <= y1))
        assert inside.any(), f"{reg.name} contains no waypoint"


def test_regions_traversed_kind_filter(scene, dock):
    g = scene.goods().reachable_from(dock).nearest_to(dock)
    r = scene.route(dock, g)
    aisles = r.regions_traversed("aisle")
    assert all(reg.kind == "aisle" for reg in aisles)
