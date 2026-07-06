"""Tests for wsa.egoview: synthetic only (no dataset / no video decode).

Builds a trivial pinhole K and an identity T_cw looking down -Z (gl), asserts
projection lands in-image with positive depths, and that the drawing helpers
mutate a blank frame. Kept under a couple of seconds.
"""
from __future__ import annotations

import numpy as np

from wsa.scene import egoview

# Trivial pinhole: 200x200, centred principal point, fx=fy=200.
_K = np.array([[200.0, 0.0, 100.0], [0.0, 200.0, 100.0], [0.0, 0.0, 1.0]])
_W = _H = 200
_T_CW = np.eye(4)  # camera at origin; gl convention looks along -Z.
_IDENT_QUAT = np.array([1.0, 0.0, 0.0, 0.0])


def _blank():
    return np.zeros((_H, _W, 3), dtype=np.uint8)


def test_project_box_inside_with_positive_depth():
    """A unit box 5 m in front (gl: -Z) projects inside the image, depths > 0."""
    uv, depth = egoview.project_box(
        center=[0.0, 0.0, -5.0],
        half_sizes=[0.5, 0.5, 0.5],
        quat=_IDENT_QUAT,
        K=_K,
        T_cw=_T_CW,
    )
    assert uv.shape == (8, 2)
    assert depth.shape == (8,)
    assert (depth > 0).all()
    assert (uv[:, 0] >= 0).all() and (uv[:, 0] < _W).all()
    assert (uv[:, 1] >= 0).all() and (uv[:, 1] < _H).all()


def test_draw_box_draws_pixels():
    img = _blank()
    uv, depth = egoview.project_box([0.0, 0.0, -5.0], [0.5, 0.5, 0.5],
                                    _IDENT_QUAT, _K, _T_CW)
    out = egoview.draw_box(img, uv, depth, color=(0, 255, 0), label="t")
    assert out.shape == (_H, _W, 3)
    assert out.any()


def test_draw_box_styles_all_render():
    for style in ("solid", "dashed", "dotted"):
        img = _blank()
        uv, depth = egoview.project_box([0.0, 0.0, -5.0], [0.5, 0.5, 0.5],
                                        _IDENT_QUAT, _K, _T_CW)
        egoview.draw_box(img, uv, depth, style=style)
        assert img.any(), f"style {style} drew nothing"


def test_draw_box_skips_behind_camera():
    """A box behind the camera (gl: +Z) has all depths <= 0 → nothing drawn."""
    img = _blank()
    uv, depth = egoview.project_box([0.0, 0.0, 5.0], [0.5, 0.5, 0.5],
                                    _IDENT_QUAT, _K, _T_CW)
    assert (depth <= 0).all()
    egoview.draw_box(img, uv, depth)
    assert not img.any()


def test_floor_box_rests_on_floor():
    center, half, quat = egoview.floor_box((2.0, 3.0), (0.8, 1.2, 1.5), z0=0.0)
    bottom = center[2] - half[2]
    assert np.isclose(bottom, 0.0)
    assert np.allclose(center[:2], [2.0, 3.0])
    np.testing.assert_allclose(quat, _IDENT_QUAT)


def test_draw_route_draws_pixels():
    img = _blank()
    # Floor waypoints whose plane (world y≈0) sits in front of the camera
    # (gl looks along -Z, so the route height z is negative = in front).
    out = egoview.draw_route(img, [(-1.0, 0.0), (1.0, 0.0)], _K, _T_CW, z=-5.0)
    assert out.shape == (_H, _W, 3)
    assert out.any()


def test_caption_draws_bar():
    img = _blank()
    out = egoview.caption(img, "step 1: locate target")
    assert out.shape == (_H, _W, 3)
    assert out.any()


def test_legend_draws():
    img = _blank()
    out = egoview.legend(img, [("target", (0, 0, 255)), ("route", (255, 200, 0))])
    assert out.any()


def test_animate_writes_nonempty_mp4(tmp_path):
    frames = [np.full((32, 32, 3), v, np.uint8) for v in (40, 120, 200)]
    out = egoview.animate(frames, tmp_path / "clip.mp4", fps=2)
    assert out.exists()
    assert out.stat().st_size > 0
