"""Tests for scripts/ood_check.py: OOD / perception-reliability cross-check.

All tests are synthetic: no dataset, no LLM/VQA, no detector.
Pure metric functions (iou, reliability_metrics) and the overlay drawing helper
are tested with hand-crafted inputs.
"""
from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

# Make scripts importable without an installed package.
_REPO_ROOT = Path(__file__).parent.parent
_SCRIPTS = _REPO_ROOT / "scripts"
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from ood_check import (  # noqa: E402
    PerceptionRecord,
    draw_obb_overlay,
    iou,
    reliability_metrics,
)


# ──────────────────────────────────────── iou tests ──────────────────────────


class TestIou:
    def test_identical_boxes_iou_is_one(self):
        box = (10, 20, 50, 60)
        assert iou(box, box) == pytest.approx(1.0)

    def test_disjoint_boxes_iou_is_zero(self):
        a = (0, 0, 10, 10)
        b = (20, 20, 30, 30)
        assert iou(a, b) == pytest.approx(0.0)

    def test_partial_overlap(self):
        # a = [0,10] x [0,10], b = [5,15] x [5,15]
        # intersection = [5,10] x [5,10] = 25
        # union = 100 + 100 - 25 = 175
        a = (0, 0, 10, 10)
        b = (5, 5, 15, 15)
        expected = 25.0 / 175.0
        assert iou(a, b) == pytest.approx(expected, rel=1e-6)

    def test_one_inside_other(self):
        outer = (0, 0, 20, 20)  # area 400
        inner = (5, 5, 15, 15)  # area 100
        # intersection = 100, union = 400
        assert iou(outer, inner) == pytest.approx(100.0 / 400.0)

    def test_touching_edge_is_zero(self):
        # Boxes share only an edge (zero-width intersection)
        a = (0, 0, 10, 10)
        b = (10, 0, 20, 10)
        assert iou(a, b) == pytest.approx(0.0)

    def test_symmetry(self):
        a = (0, 0, 30, 20)
        b = (10, 5, 40, 25)
        assert iou(a, b) == pytest.approx(iou(b, a))

    def test_degenerate_zero_area_box(self):
        a = (5, 5, 5, 5)   # zero area
        b = (0, 0, 10, 10)
        assert iou(a, b) == pytest.approx(0.0)


# ──────────────────────────── reliability_metrics tests ──────────────────────


class TestReliabilityMetrics:
    def _make_records(self, specs: list[tuple]) -> list[PerceptionRecord]:
        """Build records from (has_view, abstained, confidence) tuples."""
        return [
            PerceptionRecord(
                object_id=f"obj_{i:03d}",
                has_view=has_view,
                abstained=abstained,
                confidence=confidence,
            )
            for i, (has_view, abstained, confidence) in enumerate(specs)
        ]

    def test_empty_records_returns_zeros(self):
        m = reliability_metrics([])
        assert m["n_objects"] == 0
        assert m["usable_view_rate"] == pytest.approx(0.0)
        assert m["vqa_abstention_rate"] == pytest.approx(0.0)
        assert m["mean_confidence"] == pytest.approx(0.0)
        assert m["median_confidence"] == pytest.approx(0.0)

    def test_all_have_view(self):
        records = self._make_records([
            (True, False, 0.9),
            (True, False, 0.8),
            (True, False, 0.7),
        ])
        m = reliability_metrics(records)
        assert m["usable_view_rate"] == pytest.approx(1.0)

    def test_partial_view_rate(self):
        # 2 have view, 2 don't → 0.5
        records = self._make_records([
            (True, False, 0.8),
            (True, False, 0.9),
            (False, True, 0.0),
            (False, True, 0.0),
        ])
        m = reliability_metrics(records)
        assert m["usable_view_rate"] == pytest.approx(0.5)

    def test_abstention_rate(self):
        records = self._make_records([
            (True, True, 0.0),
            (True, False, 0.9),
            (False, True, 0.0),
            (True, False, 0.7),
        ])
        m = reliability_metrics(records)
        # 2 out of 4 abstained
        assert m["vqa_abstention_rate"] == pytest.approx(0.5)

    def test_mean_confidence(self):
        records = self._make_records([
            (True, False, 0.4),
            (True, False, 0.6),
            (False, True, 0.0),
            (True, False, 0.8),
        ])
        m = reliability_metrics(records)
        expected_mean = (0.4 + 0.6 + 0.0 + 0.8) / 4
        assert m["mean_confidence"] == pytest.approx(expected_mean)

    def test_median_confidence(self):
        records = self._make_records([
            (True, False, 0.1),
            (True, False, 0.5),
            (True, False, 0.9),
        ])
        m = reliability_metrics(records)
        assert m["median_confidence"] == pytest.approx(0.5)

    def test_all_abstained(self):
        records = self._make_records([
            (False, True, 0.0),
            (False, True, 0.0),
            (False, True, 0.0),
        ])
        m = reliability_metrics(records)
        assert m["vqa_abstention_rate"] == pytest.approx(1.0)
        assert m["usable_view_rate"] == pytest.approx(0.0)


# ─────────────────────────── draw_obb_overlay tests ──────────────────────────


class TestDrawObbOverlay:
    def _make_rgb(self, h: int = 100, w: int = 120) -> np.ndarray:
        return np.zeros((h, w, 3), dtype=np.uint8)

    def test_returns_array_of_same_shape(self):
        rgb = self._make_rgb(200, 300)
        pts = np.array([[50.0, 60.0], [100.0, 60.0], [100.0, 120.0], [50.0, 120.0]])
        result = draw_obb_overlay(rgb, pts)
        assert result.shape == rgb.shape

    def test_returns_uint8_dtype(self):
        rgb = self._make_rgb()
        pts = np.array([[10.0, 10.0], [50.0, 10.0], [50.0, 40.0], [10.0, 40.0]])
        result = draw_obb_overlay(rgb, pts)
        assert result.dtype == np.uint8

    def test_does_not_mutate_input(self):
        rgb = self._make_rgb()
        original = rgb.copy()
        pts = np.array([[10.0, 10.0], [50.0, 50.0]])
        draw_obb_overlay(rgb, pts)
        np.testing.assert_array_equal(rgb, original)

    def test_single_point_does_not_crash(self):
        rgb = self._make_rgb()
        pts = np.array([[30.0, 40.0]])
        result = draw_obb_overlay(rgb, pts)
        assert result.shape == rgb.shape

    def test_empty_points_returns_unchanged_image(self):
        rgb = np.full((50, 60, 3), 128, dtype=np.uint8)
        pts = np.empty((0, 2), dtype=float)
        result = draw_obb_overlay(rgb, pts)
        np.testing.assert_array_equal(result, rgb)

    def test_drawing_actually_changes_pixels(self):
        """Overlay must modify at least some pixels (the rectangle is drawn)."""
        rgb = self._make_rgb(200, 200)
        pts = np.array([[50.0, 50.0], [150.0, 50.0], [150.0, 150.0], [50.0, 150.0]])
        result = draw_obb_overlay(rgb, pts, color=(0, 255, 0))
        assert not np.array_equal(result, rgb), "Overlay should change at least some pixels"

    def test_8_corner_obb_input(self):
        """Typical 8-corner OBB input (as from geometry.obb_corners) works without error."""
        from wsa.geometry import obb_corners

        center = np.array([0.0, 0.0, -5.0])
        half_sizes = np.array([1.0, 1.0, 0.5])
        quat = np.array([1.0, 0.0, 0.0, 0.0])
        corners = obb_corners(center, half_sizes, quat)  # (8, 3)

        # Project into a synthetic camera
        K = np.array([[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]])
        T_cw = np.eye(4)
        from wsa.geometry import project
        uv, _ = project(K, T_cw, corners, optical="gl")

        rgb = self._make_rgb(480, 640)
        result = draw_obb_overlay(rgb, uv)
        assert result.shape == (480, 640, 3)


# ─────────────────── optional detector path is safely skipped ─────────────────


class TestOptionalDetectorSkip:
    """When ultralytics is NOT importable, run_detector_comparison must not crash."""

    def test_skips_gracefully_when_ultralytics_missing(self, capsys):
        """If ultralytics is not importable, the function should print a note and return."""
        import ood_check

        # Simulate ultralytics being absent by making the import raise ImportError.
        with patch.dict(sys.modules, {"ultralytics": None}):
            # Remove cached import if present
            with patch("builtins.__import__", side_effect=_fake_import_that_blocks_ultralytics):
                try:
                    ood_check.run_detector_comparison(
                        scene=None,  # type: ignore
                        walk="007",
                        n_frames=4,
                        overlay_paths=[],
                    )
                except Exception as exc:
                    pytest.fail(f"run_detector_comparison raised unexpectedly: {exc}")

        captured = capsys.readouterr()
        # Should print a note about ultralytics not being available
        assert "ultralytics" in captured.out.lower() or "next step" in captured.out.lower()


def _fake_import_that_blocks_ultralytics(name, *args, **kwargs):
    """Custom __import__ that raises ImportError for ultralytics only."""
    if name == "ultralytics" or (args and "ultralytics" in str(args)):
        raise ImportError("ultralytics not installed (test stub)")
    return _real_import(name, *args, **kwargs)


_real_import = __builtins__.__import__ if hasattr(__builtins__, "__import__") else __import__  # type: ignore
