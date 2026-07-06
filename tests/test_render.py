"""Tests for wsa.render: state-aware ego + top-down renderers.

Synthetic, fast, no heavy video decode (dataset.read_frame is monkeypatched for the
ego tests). Both renderers MUST reflect a FORKED scene's CURRENT positions, asserted
via pixels at the projected old/new locations.
"""
from __future__ import annotations

import numpy as np
import pytest

from wsa import dataset, geometry, structs
from wsa.scene import egoview, render
from wsa.scene.world import World
from wsa.scene import Scene

from _scenes import require_scene

# Trivial pinhole + a camera looking straight down -Z (gl) so the floor plane
# projects predictably for the ego test.
_K = np.array([[200.0, 0.0, 100.0], [0.0, 200.0, 100.0], [0.0, 0.0, 1.0]])
_W = _H = 200
_BOUNDS = (-20.0, -20.0, 20.0, 20.0)


def _obj(oid, cx, cy, cz=0.5, hx=0.5, hy=0.5, hz=0.5, cls="box") -> structs.Object:
    c = np.array([cx, cy, cz], float)
    h = np.array([hx, hy, hz], float)
    obb = structs.Obb(center=c, half_sizes=h, quat=np.array([1.0, 0.0, 0.0, 0.0], float))
    return structs.Object(id=oid, cls=cls, subclass="", obb=obb,
                        aabb_min=c - h, aabb_max=c + h)


def _scene(objects, walks=None, cam=None) -> Scene:
    cam = cam or structs.Camera(K=_K, width=_W, height=_H)
    return Scene(World(objects=objects, camera=cam,
                          walks=walks or {}, bounds=_BOUNDS))


def _grid_xy(scene, x, y):
    """Image (row, col) for a world (x, y) on render_map's full-bounds output
    (row flip so +y is up). Mirrors render_map's window-origin math."""
    cm = scene._costmap
    ox, oy = cm.origin
    res = cm.res
    GH, _ = cm.shape
    col = int((x - ox) / res)
    row = (GH - 1) - int((y - oy) / res)
    return row, col


# ───────────────────────────────────────────── _resolve_window ────────────────
def test_resolve_window_modes():
    from wsa.scene import render
    s = _scene([_obj("a", 0, 0), _obj("b", 20, 0)])
    assert render._resolve_window(s, None) is None                      # full floor
    assert render._resolve_window(s, (-1.0, -2.0, 3.0, 4.0)) == (-1.0, -2.0, 3.0, 4.0)
    # an entity → square window centred on it, padded (margin default), min-extent enforced
    w = render._resolve_window(s, s["a"])
    cx, cy = (w[0] + w[2]) / 2, (w[1] + w[3]) / 2
    assert abs(cx - 0) < 1e-6 and abs(cy - 0) < 1e-6
    assert (w[2] - w[0]) >= 12.0 and abs((w[2] - w[0]) - (w[3] - w[1])) < 1e-6   # square, min size
    # a selection of both → window spans both, larger
    w2 = render._resolve_window(s, s.objects())
    assert w2[0] < 0 and w2[2] > 20
    # margin widens the window
    wide = render._resolve_window(s, s["a"], margin=20.0)
    assert (wide[2] - wide[0]) > (w[2] - w[0])
    # a numpy bbox is honored (not silently dropped to full-floor)
    assert render._resolve_window(s, np.array([-1.0, -2.0, 3.0, 4.0])) == (-1.0, -2.0, 3.0, 4.0)
    assert render._resolve_window(s, (np.float32(0), np.float32(0),
                                      np.float32(2), np.float32(2))) == (0.0, 0.0, 2.0, 2.0)


# ───────────────────────────────────────────────────────── render_map ─────────
class TestRenderMap:
    def test_within_bbox_zooms(self):
        s = _scene([_obj("a", 0, 0)])
        full = render.render_map(s)
        zoom = render.render_map(s, within=(-2.0, -2.0, 2.0, 2.0))
        # the zoomed window is a strict subset of the floor → fewer pixels.
        assert zoom.shape[0] * zoom.shape[1] < full.shape[0] * full.shape[1]
        assert zoom.any()

    def test_min_px_supersamples_vector_layers(self):
        # min_px renders the same window at an INTEGER supersample so a small window stays crisp; the
        # default (no min_px) is unchanged, so it's opt-in and pixel-position tests are unaffected.
        s = _scene([_obj("a", 0, 0)])
        win = (-8.0, -8.0, 8.0, 8.0)
        base = render.render_map(s, within=win)
        hi = render.render_map(s, within=win, min_px=480)
        factor = hi.shape[0] / base.shape[0]
        assert factor == int(factor) and 2 <= factor <= 4        # integer supersample, capped at 4x
        assert max(hi.shape[:2]) > max(base.shape[:2]) and hi.any()

    def test_legend_strip_is_a_compact_labelled_band(self):
        entries = [(render._OCC_BGR, "Rack"), (render._AISLE_BGR, "Aisle"),
                   (render._ROUTE_CARRY_BGR, "Carry", "line"), (render._AMR_BGR, "AMR", "disk")]
        strip = render._legend_strip(540, entries)
        assert strip.shape[1] == 540 and 20 <= strip.shape[0] <= 200    # map's width, compact height
        assert (strip != np.array(render._LEGEND_BG, np.uint8)).any()   # swatches/labels are drawn

    def test_square_bbox_pads_the_shorter_axis(self):
        x0, y0, x1, y1 = render._square_bbox(0.0, 0.0, 10.0, 4.0)       # wide bbox -> squared on y
        assert round((x1 - x0) - (y1 - y0), 6) == 0                     # equal side lengths
        assert (x0 + x1) / 2 == 5.0 and (y0 + y1) / 2 == 2.0            # centre preserved
        assert (x1 - x0) == 10.0                                        # sized to the longer axis

    def test_forked_move_draws_new_cell_clears_old(self):
        """State-aware: after a move the object's footprint is OCCUPIED at the NEW
        location and freed (no longer occupied) at the OLD one, as read off the
        occupancy raster, which the fork rebuilds."""
        s = _scene([_obj("a", 0, 0)])
        old = render.render_map(s)
        r_old, c_old = _grid_xy(s, 0.0, 0.0)
        assert tuple(old[r_old, c_old]) == render._OCC_BGR        # occupied at origin

        s2 = s.move(s["a"], (8.0, 8.0))
        new = render.render_map(s2)
        r_new, c_new = _grid_xy(s2, 8.0, 8.0)
        assert tuple(new[r_new, c_new]) == render._OCC_BGR        # NEW cell now occupied
        assert tuple(new[r_old, c_old]) != render._OCC_BGR        # OLD cell freed by the fork

    def test_show_highlights_entity(self):
        s = _scene([_obj("a", 0, 0), _obj("b", 6, 6)])
        img = render.render_map(s, show=s["a"])
        r, c = _grid_xy(s, 0.0, 0.0)
        assert tuple(img[r, c]) == render._SHOW_BGR               # highlighted actor
        # an un-highlighted object is just the occupancy raster (no per-entity footprint)
        rb, cb = _grid_xy(s, 6.0, 6.0)
        assert tuple(img[rb, cb]) == render._OCC_BGR

    def test_show_footprint_reflects_orientation(self):
        """The highlighted footprint is ORIENTED: rotating a long box 90° swaps which
        cells it covers, so a forked/rotated pallet does NOT draw as its original
        axis-aligned box."""
        s = _scene([_obj("a", 0.0, 0.0, hx=3.0, hy=0.5)])
        r_long, c_long = _grid_xy(s, 2.5, 0.0)      # under the LONG axis (x) at heading 0
        r_short, c_short = _grid_xy(s, 0.0, 2.5)    # off the SHORT axis (y) at heading 0
        base = render.render_map(s, show=s["a"])
        assert tuple(base[r_long, c_long]) == render._SHOW_BGR
        assert tuple(base[r_short, c_short]) != render._SHOW_BGR
        rot = render.render_map(s.move(s["a"], (0.0, 0.0), heading=90.0), show=s["a"])
        assert tuple(rot[r_long, c_long]) != render._SHOW_BGR     # long axis no longer along x
        assert tuple(rot[r_short, c_short]) == render._SHOW_BGR   # now along y

    def test_picked_object_not_drawn(self):
        s = _scene([_obj("a", 0, 0), _obj("b", 6, 6)])
        s2 = s.pick(s["a"])
        img = render.render_map(s2)
        r, c = _grid_xy(s2, 0.0, 0.0)
        assert tuple(img[r, c]) != render._OCC_BGR                # freed by the pick
        assert tuple(img[r, c]) != render._SHOW_BGR

    def test_map_occupancy_is_oriented_vector_at_current_pose(self):
        s = _scene([_obj("a", 0.0, 0.0, hx=3.0, hy=0.5)])
        r_long, c_long = _grid_xy(s, 2.5, 0.0)      # under the long axis at heading 0
        r_short, c_short = _grid_xy(s, 0.0, 2.5)    # off the short axis at heading 0
        base = render.render_map(s)                  # NO show → obstacle layer must already be oriented
        assert tuple(base[r_long, c_long]) == render._OCC_BGR
        assert tuple(base[r_short, c_short]) != render._OCC_BGR
        rot = render.render_map(s.move(s["a"], (0.0, 0.0), heading=90.0))
        assert tuple(rot[r_long, c_long]) != render._OCC_BGR     # turned: long axis no longer along x
        assert tuple(rot[r_short, c_short]) == render._OCC_BGR

    def test_map_occupancy_excludes_shell_and_reflects_move(self):
        s = _scene([_obj("a", 0, 0), _obj("c", 0, 0, cls="ceiling")])  # ceiling is EXCLUDE'd
        img = render.render_map(s)
        r, c = _grid_xy(s, 0.0, 0.0)
        assert tuple(img[r, c]) == render._OCC_BGR     # the box, not filtered out
        moved = render.render_map(s.move(s["a"], (8.0, 8.0)))
        rn, cn = _grid_xy(s, 8.0, 8.0)
        assert tuple(moved[rn, cn]) == render._OCC_BGR  # obstacle layer follows the fork
        assert tuple(moved[r, c]) != render._OCC_BGR


# ───────────────────────────────────────────────────────── render_ego ─────────
class TestRenderEgo:
    def _ego_scene(self):
        """A camera at z=+10 looking down -Z (identity quat) sees the floor; an
        object near the optical axis projects into the image centre."""
        cam = structs.Camera(K=_K, width=_W, height=_H)
        traj = structs.Trajectory(
            ts=np.array([0], np.int64),
            pos=np.array([[0.0, 0.0, 10.0]], float),
            quat=np.array([[1.0, 0.0, 0.0, 0.0]], float),
        )
        return _scene([_obj("a", 0, 0), _obj("b", 3, 0)],
                      walks={"w1": traj}, cam=cam)

    @pytest.fixture()
    def fake_frame(self, monkeypatch):
        rgb = np.full((_H, _W, 3), 30, np.uint8)
        monkeypatch.setattr(dataset, "read_frame",
                            lambda video_path, idx: rgb.copy())
        return rgb

    def test_returns_frame_shape_with_overlay(self, fake_frame):
        s = self._ego_scene()
        img = render.render_ego(s, "a", frame=("w1", 0))
        assert img.shape == (_H, _W, 3)
        assert img.dtype == np.uint8
        # the overlay drew over the flat background (value 30 everywhere)
        assert (img != 30).any()

    def test_overlay_follows_moved_object(self, fake_frame):
        """State-aware: overlaying a moved object draws it at the NEW projected
        location (and not at the original)."""
        s = self._ego_scene()
        cam = s._raw.camera
        T_cw = s._raw.walks["w1"].T_cw(0)

        # projected centre of "a" at its ORIGINAL position
        c0, _, q = render._obb(s, "a")
        uv0, _ = geometry.project(cam.K, T_cw, c0[None, :], optical="gl")
        u0, v0 = int(uv0[0, 0]), int(uv0[0, 1])

        # move "a" sideways (stays in-image); render the fork with "a" overlaid
        s2 = s.move(s["a"], (3.0, 0.0))
        img2 = render.render_ego(s2, "a", frame=("w1", 0))

        c1, _, _ = render._obb(s2, "a")
        uv1, _ = geometry.project(cam.K, T_cw, c1[None, :], optical="gl")
        u1, v1 = int(uv1[0, 0]), int(uv1[0, 1])
        assert (u0, v0) != (u1, v1), "fixture should move the projected centre"

        def _painted_near(img, u, v, rad=10):
            r0, r1 = max(0, v - rad), min(_H, v + rad)
            c0_, c1_ = max(0, u - rad), min(_W, u + rad)
            patch = img[r0:r1, c0_:c1_]
            return patch.size > 0 and (patch != 30).any()

        # overlay is at the NEW projected location, not the old one.
        assert _painted_near(img2, u1, v1)
        assert not _painted_near(img2, u0, v0)

    def test_no_frame_sees_target_raises(self, fake_frame):
        # object behind the camera at the only pose → best_views finds nothing.
        cam = structs.Camera(K=_K, width=_W, height=_H)
        traj = structs.Trajectory(
            ts=np.array([0], np.int64),
            pos=np.array([[0.0, 0.0, 0.0]], float),     # looks -Z; object at +z is behind
            quat=np.array([[1.0, 0.0, 0.0, 0.0]], float),
        )
        s = _scene([_obj("a", 0, 0, cz=5.0)], walks={"w1": traj}, cam=cam)
        with pytest.raises(ValueError):
            render.render_ego(s, "a")


# ──────────────────────────────────────────────── dual_view / storyboard ───────
def _fork_scene():
    """A small forked scene with a real history (one move) for the dual-view tests.
    `render_ego` is stubbed in the tests, so no walkthrough frame is needed."""
    s = _scene([_obj("a", 0, 0), _obj("b", 6, 6)])
    return s.move(s["a"], (3.0, 3.0))


def _stub_ego(monkeypatch, h=60, w=120):
    """Replace render_ego with a flat stub image so dual_view/storyboard do no
    video decode. Returns the stub's (h, w)."""
    monkeypatch.setattr(render, "render_ego",
                        lambda scene, target, show=None, frame=None:
                        np.full((h, w, 3), 50, np.uint8))
    return h, w


class TestDualView:
    def test_wider_than_either_pane(self, monkeypatch):
        eh, ew = _stub_ego(monkeypatch)
        s2 = _fork_scene()
        ego = render.render_ego(s2, "a")             # the stub
        mp = render.render_map(s2)
        out = render.dual_view(s2, "a", show=s2["a"])
        assert out.ndim == 3 and out.shape[2] == 3 and out.dtype == np.uint8
        # side-by-side → wider than the ego pane (the map is appended, resized to the
        # ego's height; a tall full-res map shrinks, so compare panes AS composed).
        assert out.shape[1] > ego.shape[1]
        assert out.shape[1] - ego.shape[1] > 0          # a map pane is present
        assert mp.shape[1] > 0                           # render_map produced a pane to append
        # ego height is preserved (map is resized to it).
        assert out.shape[0] == eh
        assert out.any()

    def test_route_drawn_on_map_pane(self, monkeypatch):
        """A route polyline is drawn on the map half of the composite."""
        _stub_ego(monkeypatch)
        s2 = _fork_scene()
        wp = [(0.0, 0.0), (3.0, 3.0), (6.0, 6.0)]
        plain = render.dual_view(s2, "a")
        routed = render.dual_view(s2, "a", route=wp)
        assert routed.shape == plain.shape
        # the route colour appears in the routed composite but not the plain one.
        def _has(img, bgr):
            return bool(np.all(img == np.array(bgr, np.uint8), axis=2).any())
        assert _has(routed, render._ROUTE_BGR)
        assert not _has(plain, render._ROUTE_BGR)


class TestStoryboard:
    def test_one_group_per_state(self, monkeypatch, tmp_path):
        """storyboard builds exactly (#states)*hold frames: one captioned group per
        history state. render_ego is stubbed and egoview.animate is captured so no
        video is written; render._pick_frame is stubbed (no walkthroughs)."""
        _stub_ego(monkeypatch)
        monkeypatch.setattr(render, "_pick_frame",
                            lambda scene, target: ("w1", 0, np.eye(4)))
        captured = {}

        def _fake_animate(frames, out_path, fps=2):
            captured["frames"] = list(frames)
            captured["fps"] = fps
            return out_path

        monkeypatch.setattr(egoview, "animate", _fake_animate)

        # root + 2 moves + 1 pick = 4 states.
        s = _scene([_obj("a", 0, 0), _obj("b", 6, 6), _obj("c", -6, -6)])
        s = s.move(s["a"], (3.0, 3.0))
        s = s.move(s["b"], (2.0, -2.0))
        s = s.pick(s["c"])
        n_states = len(s.history()) + 1
        assert n_states == 4

        hold = 5
        out = render.storyboard(s, "a", str(tmp_path / "sb.mp4"),
                                show=s["a"], hold=hold, fps=3)
        assert out == str(tmp_path / "sb.mp4")
        assert len(captured["frames"]) == n_states * hold
        assert captured["fps"] == 3
        # every captured frame is a wide BGR composite.
        f0 = captured["frames"][0]
        assert f0.ndim == 3 and f0.shape[2] == 3 and f0.dtype == np.uint8


# ───────────────────────────────────────────────────────── plan_views ──────────
class TestPlanViews:
    def test_slides_one_per_state_with_notes(self, monkeypatch):
        """plan_views returns one ego+map slide per plan state, captioned by the
        step's note; read-only (no actions) yields a single slide."""
        monkeypatch.setattr(render.dataset, "read_frame",
                            lambda vp, idx: np.full((_H, _W, 3), 30, np.uint8))
        monkeypatch.setattr(render, "_pick_frame",
                            lambda scene, target: ("w1", 0, np.eye(4)))
        cam = structs.Camera(K=_K, width=_W, height=_H)
        traj = structs.Trajectory(ts=np.array([0], np.int64),
                                pos=np.array([[0.0, 0.0, 10.0]], float),
                                quat=np.array([[1.0, 0.0, 0.0, 0.0]], float))
        s = _scene([_obj("a", 0, 0), _obj("b", 3, 0)], walks={"w1": traj}, cam=cam)
        s2 = s.move(s["a"], (3.0, 0.0), note="shift a east")
        slides = render.plan_views(s2, "a")
        assert [sl["note"] for sl in slides] == ["Initial state", "shift a east"]
        assert all(sl["map"] is not None for sl in slides)
        assert all(sl["ego"] is not None for sl in slides)   # frame stub decodes
        # read-only result → single slide of the pointed-at object
        ro = render.plan_views(s, "a")
        assert len(ro) == 1 and "a" in ro[0]["note"]

    def test_ego_frame_overrides_pick_frame(self, monkeypatch):
        """With ego_frame given (the user's own frame), plan_views decodes THAT frame; without it,
        it falls back to _pick_frame's best-view pick."""
        seen: list[int] = []
        monkeypatch.setattr(render.dataset, "read_frame",
                            lambda vp, idx: (seen.append(idx), np.full((_H, _W, 3), 30, np.uint8))[1])
        monkeypatch.setattr(render, "_pick_frame",
                            lambda scene, target: ("w1", 0, np.eye(4)))
        cam = structs.Camera(K=_K, width=_W, height=_H)
        traj = structs.Trajectory(ts=np.arange(8, dtype=np.int64),
                                  pos=np.tile(np.array([0.0, 0.0, 10.0]), (8, 1)),
                                  quat=np.tile(np.array([1.0, 0.0, 0.0, 0.0]), (8, 1)))
        s = _scene([_obj("a", 0, 0), _obj("b", 3, 0)], walks={"w1": traj}, cam=cam)
        render.plan_views(s, "a", ego_frame=("w1", 5))
        assert seen == [5]                       # decoded the user's frame, not _pick_frame's 0
        seen.clear()
        render.plan_views(s, "a")                # no ego_frame -> fall back to _pick_frame
        assert seen == [0]

    def test_relocated_object_stays_in_window(self, monkeypatch):
        """The map window must cover where a moved object GOES, not just where it started;
        otherwise a relocated load lands off-window and looks invisible (the reported bug)."""
        monkeypatch.setattr(render.dataset, "read_frame",
                            lambda vp, idx: np.full((_H, _W, 3), 30, np.uint8))
        monkeypatch.setattr(render, "_pick_frame",
                            lambda scene, target: ("w1", 0, np.eye(4)))
        cam = structs.Camera(K=_K, width=_W, height=_H)
        traj = structs.Trajectory(ts=np.array([0], np.int64),
                                pos=np.array([[0.0, 0.0, 10.0]], float),
                                quat=np.array([[1.0, 0.0, 0.0, 0.0]], float))
        s = _scene([_obj("a", 0, 0), _obj("b", 3, 0)], walks={"w1": traj}, cam=cam)
        # relocate 'a' FAR from its start; a start-only window would exclude the destination
        s2 = s.move(s["a"], (18.0, 18.0), note="relocate a far")
        final_map = render.plan_views(s2, "a")[-1]["map"]
        shown = np.all(final_map == np.array(render._SHOW_BGR, np.uint8), axis=2).any()
        assert shown, "the relocated object must be visible (in-window) in the final map"

    def test_highlight_adds_every_named_object(self, monkeypatch):
        """highlight= folds each named object into the outlined + captioned set (ADDITIVE): a
        multi-object answer shows every object's box, while omitting highlight is unchanged."""
        monkeypatch.setattr(render.dataset, "read_frame",
                            lambda vp, idx: np.full((_H, _W, 3), 30, np.uint8))
        monkeypatch.setattr(render, "_pick_frame",
                            lambda scene, target: ("w1", 0, np.eye(4)))
        cam = structs.Camera(K=_K, width=_W, height=_H)
        traj = structs.Trajectory(ts=np.array([0], np.int64),
                                pos=np.array([[0.0, 0.0, 10.0]], float),
                                quat=np.array([[1.0, 0.0, 0.0, 0.0]], float))
        s = _scene([_obj("a", 0, 0), _obj("b", 6, 0)], walks={"w1": traj}, cam=cam)

        def show_px(mp):
            return int(np.all(mp == np.array(render._SHOW_BGR, np.uint8), axis=2).sum())

        # backward compat: no highlight -> the single pointed-at object, captioned + outlined.
        single = render.plan_views(s, "a", within=s.goods())[0]
        assert single["note"].startswith("Pointed-at object:") and single["note"].count("(") == 1
        # additive: highlight both -> caption names both, and the map outlines the extra object too.
        both = render.plan_views(s, "a", highlight=["a", "b"], within=s.goods())[0]
        assert both["note"].startswith("Objects:") and both["note"].count("(") == 2
        assert show_px(both["map"]) > show_px(single["map"])   # 'b' is additionally outlined

    def test_render_map_marks_camera(self):
        """render_map(camera=(walk,idx)) draws the magenta viewer marker + FOV rays; omitting it
        draws none. plan_views passes the ego frame so the map shows where the camera is."""
        cam = structs.Camera(K=_K, width=_W, height=_H)
        traj = structs.Trajectory(ts=np.array([0], np.int64),
                                pos=np.array([[0.0, 0.0, 2.0]], float),
                                quat=np.array([[1.0, 0.0, 0.0, 0.0]], float))
        s = _scene([_obj("a", 0, 3)], walks={"w1": traj}, cam=cam)

        def cam_px(mp):
            return int(np.all(mp == np.array(render._CAMERA_BGR, np.uint8), axis=2).sum())

        assert cam_px(render.render_map(s)) == 0                    # no marker without camera=
        assert cam_px(render.render_map(s, camera=("w1", 0))) > 0   # magenta marker/rays drawn


# ────────────────────────── plan-route overlay (chained drive) ─────────────────
def test_plan_route_views_draws_smoothed_legs_and_amr():
    require_scene("scene02")
    s = Scene.load("scene02")
    t = s["obj_004793"]
    plan = s.move(s["obj_004791"], (41.3, 58.9)).pick(s["obj_004793"])
    pr = plan.plan_routes(start="dock_2", width=1.0)
    views = render.plan_route_views(plan, pr, t.id, width_m=1.0)
    assert len(views) >= 1
    # ONE static window across steps -> every slide's map is the same shape (no per-step reframing)
    assert len({v["map"].shape for v in views}) == 1
    last = views[-1]
    # full drop-in shape: the plan_views keys PLUS step/action (not just ego/map)
    for key in ("note", "ego", "map", "step", "action"):
        assert key in last, f"missing {key!r} in a plan_route_views slide"

    def present(image, bgr, tol=40):
        d = np.abs(image.astype(int) - np.array(bgr)).sum(2)
        return bool((d < tol).any())

    img = last["map"]
    assert img.ndim == 3 and img.shape[2] == 3
    assert present(img, render._AMR_BGR), "AMR disk not drawn"

    # a MOVE slide must show a smoothed route leg (the colour split / faded trail), not just the
    # AMR: at least one approach/carry/faded route colour is present on its map.
    move_slide = next(v for v in views if v["action"] and v["action"][0] == "move")
    mmap = move_slide["map"]
    assert (present(mmap, render._ROUTE_APPROACH_BGR)
            or present(mmap, render._ROUTE_CARRY_BGR)
            or present(mmap, render._ROUTE_FADED_BGR)), "no route leg colour drawn on a move slide"


def test_plan_route_views_projects_route_onto_ego_floor():
    require_scene("scene02")
    s = Scene.load("scene02", walks=["002"])                  # walk needed for the ego + camera
    cam = s._raw.walks["002"].pos[188]
    plan = s.move(s["obj_004791"], (41.4, 58.9)).pick(s["obj_004793"])
    pr = plan.plan_routes(start=(float(cam[0]), float(cam[1])), width=1.0)   # start in-frame
    views = render.plan_route_views(plan, pr, "obj_004793", ego_frame=("002", 188), width_m=1.0)

    def count(img, bgr, tol=40):
        return int((np.abs(img.astype(int) - np.array(bgr)).sum(2) < tol).sum())

    root = next(v for v in views if v["step"] == -1)         # nothing driven yet
    move = next(v for v in views if v["action"] and v["action"][0] == "move")
    assert root["ego"] is not None and move["ego"] is not None
    # the drive is projected onto the ego FLOOR: the move slide gains many approach+carry route pixels
    # the pre-drive slide lacks. (Also proves each slide gets its OWN ego copy, not the shared array.)
    def route_px(e):
        return count(e, render._ROUTE_APPROACH_BGR) + count(e, render._ROUTE_CARRY_BGR)
    assert route_px(move["ego"]) > route_px(root["ego"]) + 500


def test_plan_views_overlays_a_returned_route():
    # answer(route=...) from a routing query with NO moves must be drawn on both panes (it IS the
    # answer). Accepts a raw waypoint list, like the agent may hand back.
    require_scene("scene02")
    s = Scene.load("scene02", walks=["002"])
    cam = s._raw.walks["002"].pos[188]
    scene = s.starting_at((float(cam[0]), float(cam[1])))
    wps, start = [], (float(cam[0]), float(cam[1]))
    for oid in ("obj_004791", "obj_004793"):
        leg = scene.route(start, scene[oid])
        if leg.ok:
            wps.extend([[float(x), float(y)] for x, y in leg.waypoints])
            start = (float(scene[oid].x), float(scene[oid].y))

    def count(img, bgr, tol=40):
        return int((np.abs(img.astype(int) - np.array(bgr)).sum(2) < tol).sum())

    with_r = render.plan_views(scene, "obj_004793", ego_frame=("002", 188), route=wps)
    no_r = render.plan_views(scene, "obj_004793", ego_frame=("002", 188))
    # drawn on the map (the synthetic backdrop has no crimson) ...
    assert count(with_r[0]["map"], render._ROUTE_CARRY_BGR) > 500
    assert count(no_r[0]["map"], render._ROUTE_CARRY_BGR) < 50
    # ... and projected onto the ego floor (more crimson than the route-less ego)
    assert with_r[0]["ego"] is not None
    assert count(with_r[0]["ego"], render._ROUTE_CARRY_BGR) > count(no_r[0]["ego"], render._ROUTE_CARRY_BGR) + 200


def test_plan_route_views_amr_anchored_draws_amr_disk():
    """A plan with no explicit start=/width= to plan_routes still overlays the AMR disk:
    plan_routes() defaults its start+width from scene.amr (set by .starting_at), and
    plan_route_views renders that AMR-anchored route (Task 2's no-dock-carry pick model)."""
    s = _scene([_obj("p_b", 12.0, 10.0)]).starting_at((3.0, 3.0))
    plan = s.pick(s["p_b"])
    pr = plan.plan_routes()                       # no args: start+width read from scene.amr
    assert pr.start == (3.0, 3.0)
    views = render.plan_route_views(plan, pr, "p_b")
    assert len(views) >= 1
    assert all(set(v) >= {"note", "ego", "map", "step", "action"} for v in views)

    def present(image, bgr, tol=40):
        d = np.abs(image.astype(int) - np.array(bgr)).sum(2)
        return bool((d < tol).any())

    root_slide = next(v for v in views if v["step"] == -1)
    assert present(root_slide["map"], render._AMR_BGR), "AMR disk not drawn on the root slide"


def test_smooth_path_reduces_staircase_vertices():
    pts = np.array([[0, 0], [1, 0], [1, 1], [2, 1], [2, 2], [3, 2]], float)   # octile staircase
    out = render._smooth_path(pts)
    assert len(out) >= 2
    # smoothing should not just echo the raw staircase vertices
    assert not np.array_equal(out, pts)
