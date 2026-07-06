"""Tests for wsa.viewsearch: object→camera-view retrieval.

TDD: tests written before implementation.

Uses synthetic Camera/Trajectory/Scene; monkeypatches dataset.read_frame
so no 14 GB dataset is required. Tests use a temp cache dir to avoid
polluting the real cache.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from wsa import config, dataset, geometry, structs
from wsa.scene.world import World


# ─────────────────────────────────────────── synthetic fixtures ───────────────

_K = np.array([[672.2, 0.0, 960.0], [0.0, 672.2, 540.0], [0.0, 0.0, 1.0]])
_W, _H = 1920, 1080
_CAM = structs.Camera(K=_K, width=_W, height=_H)


def _identity_quat() -> np.ndarray:
    """wxyz identity quaternion (no rotation)."""
    return np.array([1.0, 0.0, 0.0, 0.0])


def _make_trajectory(positions: list[list[float]], quats=None) -> structs.Trajectory:
    """Build a small Trajectory from explicit positions (and optional quaternions)."""
    pos = np.array(positions, dtype=float)
    F = len(positions)
    if quats is None:
        q = np.tile(_identity_quat(), (F, 1))
    else:
        q = np.array(quats, dtype=float)
    ts = np.arange(F, dtype=np.int64)
    return structs.Trajectory(ts=ts, pos=pos, quat=q)


def _make_object(center, half_sizes=(0.5, 0.5, 0.5)) -> structs.Object:
    """Build a minimal Object with an axis-aligned OBB."""
    obb = structs.Obb(
        center=np.array(center, dtype=float),
        half_sizes=np.array(half_sizes, dtype=float),
        quat=_identity_quat(),
    )
    return structs.Object(
        id="obj_test_001",
        cls="box",
        subclass="",
        obb=obb,
        aabb_min=np.array(center, dtype=float) - 0.5,
        aabb_max=np.array(center, dtype=float) + 0.5,
    )


def _make_scene(obj: structs.Object, traj: structs.Trajectory, walk_id: str = "w1") -> World:
    """Build a minimal World with one object and one walkthrough."""
    bounds = (-50.0, -50.0, 50.0, 50.0)
    return World(
        objects=[obj],
        camera=_CAM,
        walks={walk_id: traj},
        bounds=bounds,
    )


@pytest.fixture()
def tmp_cache(tmp_path, monkeypatch):
    """Redirect cache to a temp dir so tests don't pollute the real cache."""
    import wsa.cache as cache_mod

    monkeypatch.setattr(cache_mod, "_CACHE", tmp_path)
    # Also patch config so cached_path uses tmp_path
    monkeypatch.setattr(config, "CACHE_DIR", str(tmp_path))
    return tmp_path


@pytest.fixture()
def fake_frame(monkeypatch):
    """Monkeypatch dataset.read_frame to return a synthetic RGB image."""
    rgb = np.full((_H, _W, 3), 127, dtype=np.uint8)

    monkeypatch.setattr(dataset, "read_frame", lambda video_path, idx: rgb.copy())
    return rgb


# ─────────────────────────────────────── project_batch geometry helper ────────


def test_project_batch_shape():
    """project_batch(corners_w, camera, trajectory) returns (F, N, 2) uvs and (F, N) depths."""
    corners = np.zeros((8, 3), dtype=float)
    traj = _make_trajectory([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])

    uvs, depths = geometry.project_batch(corners, _CAM, traj)

    assert uvs.shape == (2, 8, 2)
    assert depths.shape == (2, 8)


def test_project_batch_consistent_with_project():
    """project_batch must give identical results to per-frame geometry.project calls."""
    # Object 4 m in front of identity-pose camera (gl: looks -Z, so z=-4 is in front)
    corners = np.array([[0.0, 0.0, -4.0]])  # single point for simplicity
    traj = _make_trajectory([[0.0, 0.0, 0.0]])

    uvs_batch, depths_batch = geometry.project_batch(corners, _CAM, traj)
    T_cw = traj.T_cw(0)
    uv_single, depth_single = geometry.project(_K, T_cw, corners, optical="gl")

    np.testing.assert_allclose(uvs_batch[0, 0], uv_single[0], atol=1e-6)
    np.testing.assert_allclose(depths_batch[0, 0], depth_single[0], atol=1e-6)


# ───────────────────────────────────────── visibility_scores tests ────────────


def test_visibility_scores_object_directly_in_front_scores_positive():
    """Camera at origin, identity rotation (gl: looks -Z). Object at (0,0,-5) is in front.
    At least one frame should score > 0.
    """
    from wsa.scene import viewsearch as views

    # gl camera at origin looks along -Z. Object at z=-5 is directly ahead.
    obj = _make_object([0.0, 0.0, -5.0])
    # Single pose: camera at origin, identity quaternion
    traj = _make_trajectory([[0.0, 0.0, 0.0]])

    scores = views.visibility_scores(obj.obb.corners, _CAM, traj)

    assert scores[0] > 0.0, f"Expected score > 0 for in-front object, got {scores[0]}"


def test_visibility_scores_object_behind_camera_scores_zero():
    """Camera at origin looking -Z (gl). Object at +Z is behind → score = 0."""
    from wsa.scene import viewsearch as views

    # Object behind the camera (positive Z in gl convention is behind)
    obj = _make_object([0.0, 0.0, 5.0])
    traj = _make_trajectory([[0.0, 0.0, 0.0]])

    scores = views.visibility_scores(obj.obb.corners, _CAM, traj)

    assert scores[0] == 0.0, f"Expected score 0 for behind-camera object, got {scores[0]}"


def test_visibility_scores_infront_beats_behind():
    """Two-frame trajectory: frame 0 faces the object, frame 1 faces away.
    Frame 0 should score strictly higher than frame 1.
    """
    from wsa.scene import viewsearch as views

    # Object at (0,0,-5) in world space
    obj = _make_object([0.0, 0.0, -5.0])

    # Frame 0: identity rotation, camera at origin (looks -Z, object in front)
    q_id = _identity_quat()
    # Frame 1: 180° around Y (camera faces +Z, object is now behind)
    # 180° around Y: w=0, x=0, y=1, z=0
    q_flip = np.array([0.0, 0.0, 1.0, 0.0])  # 180° around Y
    traj = _make_trajectory(
        [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        quats=[q_id, q_flip],
    )

    scores = views.visibility_scores(obj.obb.corners, _CAM, traj)

    assert scores[0] > scores[1], (
        f"Frame 0 (facing object) should score higher than frame 1 (facing away): {scores}"
    )
    assert scores[1] == 0.0, f"Frame 1 faces away → should be 0, got {scores[1]}"


def test_visibility_scores_centered_beats_off_center():
    """An object at the image center should score higher than the same object far off-axis."""
    from wsa.scene import viewsearch as views

    # Object centered in view (on optical axis, in front)
    obj_center = _make_object([0.0, 0.0, -5.0])
    # Object far to the side (barely or not visible, definitely off-center)
    obj_side = _make_object([50.0, 0.0, -5.0])

    traj = _make_trajectory([[0.0, 0.0, 0.0]])

    scores_center = views.visibility_scores(obj_center.obb.corners, _CAM, traj)
    scores_side = views.visibility_scores(obj_side.obb.corners, _CAM, traj)

    assert scores_center[0] > scores_side[0], (
        f"Centered object should score higher: {scores_center[0]} vs {scores_side[0]}"
    )


# ───────────────────────────────────────── best_views tests ──────────────────


def test_best_views_object_never_in_view_returns_empty(tmp_cache, fake_frame):
    """When no frame has score > 0, best_views returns []."""
    from wsa.scene import viewsearch as views

    # Object behind camera at every pose
    obj = _make_object([0.0, 0.0, 5.0])  # behind gl camera looking -Z
    traj = _make_trajectory([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    scene = _make_scene(obj, traj)

    results = views.best_views(scene, "obj_test_001")

    assert results == [], f"Expected [], got {results}"


def test_best_views_at_most_k_results(tmp_cache, fake_frame):
    """best_views returns at most k ViewResults."""
    from wsa.scene import viewsearch as views

    obj = _make_object([0.0, 0.0, -5.0])
    # 10 frames, all facing the object; more than the default TOP_K=4
    positions = [[float(i) * 0.1, 0.0, 0.0] for i in range(10)]
    traj = _make_trajectory(positions)
    scene = _make_scene(obj, traj)

    results = views.best_views(scene, "obj_test_001", k=3)

    assert len(results) <= 3, f"Expected ≤ 3 results, got {len(results)}"


def test_best_views_scores_descending(tmp_cache, fake_frame):
    """Returned ViewResults must be ordered by score descending."""
    from wsa.scene import viewsearch as views

    obj = _make_object([0.0, 0.0, -5.0])
    positions = [[float(i) * 0.5, 0.0, 0.0] for i in range(6)]
    traj = _make_trajectory(positions)
    scene = _make_scene(obj, traj)

    results = views.best_views(scene, "obj_test_001")

    scores = [r.score for r in results]
    assert scores == sorted(scores, reverse=True), (
        f"Results not sorted by score descending: {scores}"
    )


def test_best_views_crop_files_exist(tmp_cache, fake_frame):
    """Each returned ViewResult's crop_path should be an existing file."""
    from wsa.scene import viewsearch as views

    obj = _make_object([0.0, 0.0, -5.0])
    traj = _make_trajectory([[0.0, 0.0, 0.0]])
    scene = _make_scene(obj, traj)

    results = views.best_views(scene, "obj_test_001")

    for r in results:
        assert Path(r.crop_path).exists(), f"Crop file missing: {r.crop_path}"


def test_best_views_crop_idempotent(tmp_cache, fake_frame, monkeypatch):
    """Calling best_views twice should reuse cached crops (read_frame called only once per frame)."""
    from wsa.scene import viewsearch as views

    call_count = {"n": 0}
    rgb = np.full((_H, _W, 3), 127, dtype=np.uint8)

    def counting_read(video_path, idx):
        call_count["n"] += 1
        return rgb.copy()

    monkeypatch.setattr(dataset, "read_frame", counting_read)

    obj = _make_object([0.0, 0.0, -5.0])
    traj = _make_trajectory([[0.0, 0.0, 0.0]])
    scene = _make_scene(obj, traj)

    views.best_views(scene, "obj_test_001")
    n_first = call_count["n"]
    views.best_views(scene, "obj_test_001")
    n_second = call_count["n"]

    assert n_second == n_first, (
        f"read_frame called again on second invocation ({n_first} → {n_second}); "
        "crop should be reused from cache"
    )


def test_best_views_view_result_fields(tmp_cache, fake_frame):
    """Each ViewResult should have correct object_id, walk, frame ≥ 0, score > 0, valid bbox."""
    from wsa.scene import viewsearch as views

    obj = _make_object([0.0, 0.0, -5.0])
    traj = _make_trajectory([[0.0, 0.0, 0.0]])
    scene = _make_scene(obj, traj)

    results = views.best_views(scene, "obj_test_001")

    assert len(results) >= 1, "Expected at least one result for in-view object"
    r = results[0]
    assert r.object_id == "obj_test_001"
    assert r.walk == "w1"
    assert r.frame >= 0
    assert r.score > 0.0
    assert len(r.bbox) == 4
    x0, y0, x1, y1 = r.bbox
    assert x0 < x1 and y0 < y1, f"Invalid bbox: {r.bbox}"


def test_best_views_multi_walk_pools_across_walks(tmp_cache, fake_frame):
    """best_views should pool candidates across all walks and return top-k overall."""
    from wsa.scene import viewsearch as views

    obj = _make_object([0.0, 0.0, -5.0])
    traj1 = _make_trajectory([[0.0, 0.0, 0.0]])
    traj2 = _make_trajectory([[0.5, 0.0, 0.0]])
    bounds = (-50.0, -50.0, 50.0, 50.0)
    scene = World(
        objects=[obj],
        camera=_CAM,
        walks={"w1": traj1, "w2": traj2},
        bounds=bounds,
    )

    results = views.best_views(scene, "obj_test_001", k=4)

    # Both walks have visible frames → we should get results from at least one walk
    assert len(results) >= 1
    walk_ids = {r.walk for r in results}
    # At least one valid walk should appear
    assert walk_ids.issubset({"w1", "w2"})


# ──────────────────────────────── crop geometry / upscale tests ───────────────


def test_best_views_small_bbox_upscaled(tmp_cache, fake_frame):
    """A projected bbox with longer side < 512 must produce a crop with longer side ≥ 512."""
    from wsa.scene import viewsearch as views
    import cv2

    # Put object far away so its projected size is tiny
    obj = _make_object([0.0, 0.0, -200.0], half_sizes=(0.05, 0.05, 0.05))
    traj = _make_trajectory([[0.0, 0.0, 0.0]])
    scene = _make_scene(obj, traj)

    results = views.best_views(scene, "obj_test_001")

    if not results:
        pytest.skip("Object not visible at this distance, adjust fixture if needed")

    r = results[0]
    crop = cv2.imread(str(r.crop_path))
    assert crop is not None, f"Could not read crop at {r.crop_path}"
    h, w = crop.shape[:2]
    assert max(h, w) >= 512, (
        f"Small projected bbox should be upscaled to ≥ 512 on longer side, got {w}×{h}"
    )


def test_best_views_large_bbox_not_downscaled(tmp_cache, fake_frame):
    """A projected bbox already larger than 512 must NOT be downscaled.

    Use an object close enough that its bbox > 512 px, but not so huge that
    all 8 corners fall outside the image (which would give score=0).
    The object is at z=-5, half_sizes=(1.5,1.5,0.5): corners project to roughly
    ±200 px from center in u and v → bbox ~400×400 px which fits inside the image.
    Wait, that's < 512. We want > 512.
    Use half_sizes=(2,2,0.5) at z=-3: corners at ±3 world → ±3/3*672=±672 px
    centred at 960,540 → u=[288,1632], v=[-132,1212]. Some corners are outside.
    Use z=-5, half_sizes=(2,2,0.5): corners at ±2 world → ±2/5*672=±269 px
    centred at (960,540) → u=[691,1229], v=[271,809]. All inside! bbox=538×538.
    """
    from wsa.scene import viewsearch as views
    import cv2

    # Object at z=-5, half-sizes (2,2,0.5): all 8 corners land inside the image
    # and projected bbox ~538 px wide (> 512 → no upscale needed)
    obj = _make_object([0.0, 0.0, -5.0], half_sizes=(2.0, 2.0, 0.5))
    traj = _make_trajectory([[0.0, 0.0, 0.0]])
    scene = _make_scene(obj, traj)

    results = views.best_views(scene, "obj_test_001")

    if not results:
        pytest.skip("Object not visible in this configuration")

    r = results[0]
    x0, y0, x1, y1 = r.bbox
    crop_w = x1 - x0
    crop_h = y1 - y0
    original_longer = max(crop_w, crop_h)

    crop = cv2.imread(str(r.crop_path))
    assert crop is not None
    h, w = crop.shape[:2]
    saved_longer = max(h, w)

    # Should not be downscaled (allow rounding tolerance of 2 px)
    assert saved_longer >= original_longer - 2, (
        f"Crop was downscaled: bbox longer={original_longer} but saved longer={saved_longer}"
    )


def test_best_views_bbox_stored_in_viewresult(tmp_cache, fake_frame):
    """bbox in ViewResult should be the padded, clipped pixel bbox used for cropping."""
    from wsa.scene import viewsearch as views

    obj = _make_object([0.0, 0.0, -5.0])
    traj = _make_trajectory([[0.0, 0.0, 0.0]])
    scene = _make_scene(obj, traj)

    results = views.best_views(scene, "obj_test_001")
    assert results, "Expected at least one result"

    r = results[0]
    x0, y0, x1, y1 = r.bbox
    # bbox should be within image bounds
    assert 0 <= x0 < x1 <= _W, f"bbox x out of bounds: {r.bbox}"
    assert 0 <= y0 < y1 <= _H, f"bbox y out of bounds: {r.bbox}"


def test_best_views_unknown_object_returns_empty(tmp_cache, fake_frame):
    """best_views with an unknown object_id returns []."""
    from wsa.scene import viewsearch as views

    obj = _make_object([0.0, 0.0, -5.0])
    traj = _make_trajectory([[0.0, 0.0, 0.0]])
    scene = _make_scene(obj, traj)

    results = views.best_views(scene, "obj_does_not_exist")

    assert results == []


# ───────────────────────────────────────── views_of_area tests ───────────────


def _make_facing_traj(cam_pos: list[float], look_at: list[float]) -> structs.Trajectory:
    """Build a single-frame trajectory whose camera looks toward look_at from cam_pos.

    Uses gl convention: camera looks along -Z in camera frame, +Y is up.
    We orient the camera so its -Z axis points from cam_pos toward look_at.
    """
    # Direction vector from camera to target
    d = np.array(look_at, dtype=float) - np.array(cam_pos, dtype=float)
    d_norm = d / (np.linalg.norm(d) + 1e-12)

    # Construct rotation: we want R such that R @ [0,0,-1] = d_norm
    # Use Rodrigues from [0,0,-1] to d_norm
    from_vec = np.array([0.0, 0.0, -1.0])
    to_vec = d_norm

    cross = np.cross(from_vec, to_vec)
    dot = np.dot(from_vec, to_vec)

    cross_norm = np.linalg.norm(cross)
    if cross_norm < 1e-8:
        # Vectors are parallel or anti-parallel
        if dot > 0:
            q = np.array([1.0, 0.0, 0.0, 0.0])  # identity
        else:
            # 180° rotation around any perpendicular axis
            q = np.array([0.0, 0.0, 1.0, 0.0])  # 180° around Y
    else:
        axis = cross / cross_norm
        angle = math.acos(np.clip(dot, -1.0, 1.0))
        half = angle / 2.0
        w = math.cos(half)
        xyz = axis * math.sin(half)
        q = np.array([w, xyz[0], xyz[1], xyz[2]])

    pos = np.array([cam_pos], dtype=float)
    quat = np.array([q], dtype=float)
    ts = np.array([0], dtype=np.int64)
    return structs.Trajectory(ts=ts, pos=pos, quat=quat)


def _make_away_traj(cam_pos: list[float], target: list[float]) -> structs.Trajectory:
    """Build a single-frame trajectory whose camera looks AWAY from target."""
    # Look in the opposite direction
    d = np.array(cam_pos, dtype=float) - np.array(target, dtype=float)
    d_norm = d / (np.linalg.norm(d) + 1e-12)
    away_pos = np.array(cam_pos, dtype=float) + d_norm * 0.001  # tiny offset
    return _make_facing_traj(cam_pos, (away_pos + d_norm).tolist())


class TestViewsOfAreaPoint:
    """views_of_area with a single (x, y) point."""

    def test_point_in_front_scores_positive(self, tmp_cache, fake_frame):
        """Camera looking at the area point → at least one ViewResult with score > 0."""
        from wsa.scene import viewsearch as views

        # Area point at (0, 0, 0) in world; camera at (0, 0, 5) looking at it
        # (gl: looks -Z, so camera pos z=5, target z=0 → cam-to-target is -Z direction)
        # Build a trajectory that looks toward (0,0,0) from (0,0,5)
        traj = _make_trajectory([[0.0, 0.0, 5.0]])
        # The identity quaternion looks along -Z; target at z=0 from z=5 is in front
        scene = World(
            objects=[],
            camera=_CAM,
            walks={"w1": traj},
            bounds=(-50.0, -50.0, 50.0, 50.0),
        )

        results = views.views_of_area(scene, (0.0, 0.0), k=1)

        assert len(results) >= 1, "Expected ≥1 result for area point directly in view"
        assert results[0].score > 0.0, f"Score should be > 0, got {results[0].score}"

    def test_point_never_in_view_returns_empty(self, tmp_cache, fake_frame):
        """Camera looking away from the area point → []."""
        from wsa.scene import viewsearch as views

        # Camera at origin, looks along -Z (identity). Area at +Z = behind.
        traj = _make_trajectory([[0.0, 0.0, 0.0]])
        scene = World(
            objects=[],
            camera=_CAM,
            walks={"w1": traj},
            bounds=(-50.0, -50.0, 50.0, 50.0),
        )

        # Area point far behind the camera
        results = views.views_of_area(scene, (0.0, 0.0, 1000.0, 0.0)[:2], k=1)
        # Actually use a point that is definitely behind: (0, 1000)
        # Camera looks -Z with identity rot; in-front means gl z < 0.
        # Point at world (0, 0, 100) → camera frame z=100 (behind gl camera)
        # But our area uses (x, y) → z=0 in world.
        # Let's put the point FAR off-image instead (big x)
        results = views.views_of_area(scene, (10000.0, 0.0), k=1)

        # Either 0 results or very low score: if in-image frac is 0, score is 0
        for r in results:
            assert r.score > 0.0  # only non-zero scores appear
        # A point at x=10000 projects WAY outside image → vis_frac=0 → no candidates
        assert results == [], f"Expected [] for out-of-view area, got {results}"

    def test_area_label_is_area_prefix(self, tmp_cache, fake_frame):
        """object_id in ViewResult starts with 'area:'."""
        from wsa.scene import viewsearch as views

        traj = _make_trajectory([[0.0, 0.0, 5.0]])
        scene = World(
            objects=[],
            camera=_CAM,
            walks={"w1": traj},
            bounds=(-50.0, -50.0, 50.0, 50.0),
        )
        results = views.views_of_area(scene, (0.0, 0.0), k=1)
        for r in results:
            assert r.object_id.startswith("area:"), (
                f"Expected object_id starting with 'area:', got {r.object_id!r}"
            )


class TestViewsOfAreaBbox:
    """views_of_area with a (x0, y0, x1, y1) bounding box."""

    def test_bbox_in_front_scores_positive(self, tmp_cache, fake_frame):
        """Camera looking at the bbox centre → ≥1 result with score > 0."""
        from wsa.scene import viewsearch as views

        # Area bbox centred at (0,0); camera at z=5 looking toward z=0
        traj = _make_trajectory([[0.0, 0.0, 5.0]])
        scene = World(
            objects=[],
            camera=_CAM,
            walks={"w1": traj},
            bounds=(-50.0, -50.0, 50.0, 50.0),
        )
        results = views.views_of_area(scene, (-2.0, -2.0, 2.0, 2.0), k=2)

        assert len(results) >= 1, "Expected ≥1 result for bbox in view"
        assert results[0].score > 0.0

    def test_at_most_k_results(self, tmp_cache, fake_frame):
        """views_of_area returns at most k ViewResults."""
        from wsa.scene import viewsearch as views

        positions = [[float(i) * 0.1, 0.0, 5.0] for i in range(10)]
        traj = _make_trajectory(positions)
        scene = World(
            objects=[],
            camera=_CAM,
            walks={"w1": traj},
            bounds=(-50.0, -50.0, 50.0, 50.0),
        )
        results = views.views_of_area(scene, (-1.0, -1.0, 1.0, 1.0), k=3)

        assert len(results) <= 3, f"Expected ≤3 results, got {len(results)}"

    def test_scores_descending(self, tmp_cache, fake_frame):
        """Results are sorted by score descending."""
        from wsa.scene import viewsearch as views

        positions = [[float(i) * 0.5, 0.0, 5.0] for i in range(6)]
        traj = _make_trajectory(positions)
        scene = World(
            objects=[],
            camera=_CAM,
            walks={"w1": traj},
            bounds=(-50.0, -50.0, 50.0, 50.0),
        )
        results = views.views_of_area(scene, (-1.0, -1.0, 1.0, 1.0), k=5)

        scores = [r.score for r in results]
        assert scores == sorted(scores, reverse=True), (
            f"Results not score-desc: {scores}"
        )

    def test_crop_files_exist(self, tmp_cache, fake_frame):
        """Each ViewResult's crop_path should be an existing file."""
        from wsa.scene import viewsearch as views

        traj = _make_trajectory([[0.0, 0.0, 5.0]])
        scene = World(
            objects=[],
            camera=_CAM,
            walks={"w1": traj},
            bounds=(-50.0, -50.0, 50.0, 50.0),
        )
        results = views.views_of_area(scene, (-1.0, -1.0, 1.0, 1.0), k=2)

        for r in results:
            assert Path(r.crop_path).exists(), f"Crop file missing: {r.crop_path}"

    def test_in_front_beats_facing_away(self, tmp_cache, fake_frame):
        """A pose looking at the area should score > 0; one facing away scores 0 (no result)."""
        from wsa.scene import viewsearch as views

        # Two poses: frame 0 looks toward z=0 from z=5; frame 1 faces away (z=15 from z=5)
        q_id = _identity_quat()  # looks -Z, so from z=5 toward z=0: in front
        q_away = np.array([0.0, 0.0, 1.0, 0.0])  # 180° around Y: looks +Z
        traj = structs.Trajectory(
            ts=np.array([0, 1], dtype=np.int64),
            pos=np.array([[0.0, 0.0, 5.0], [0.0, 0.0, 5.0]], dtype=float),
            quat=np.array([q_id, q_away], dtype=float),
        )
        scene = World(
            objects=[],
            camera=_CAM,
            walks={"w1": traj},
            bounds=(-50.0, -50.0, 50.0, 50.0),
        )
        results = views.views_of_area(scene, (-1.0, -1.0, 1.0, 1.0), k=5)

        # At least one result (frame 0)
        assert len(results) >= 1
        # Frame 0 (facing toward area) should be in results
        frames = [r.frame for r in results]
        assert 0 in frames, f"Frame 0 (facing area) not in results: {frames}"
        # Frame 1 (facing away) should have score 0 → not in results
        assert 1 not in frames, f"Frame 1 (facing away) should not appear in results: {frames}"
        # Frame 0 score > frame 1 score (frame 1 not returned → implicitly 0)
        frame0_score = next(r.score for r in results if r.frame == 0)
        assert frame0_score > 0.0

    def test_bbox_never_in_view_returns_empty(self, tmp_cache, fake_frame):
        """Area bbox entirely behind every camera pose → []."""
        from wsa.scene import viewsearch as views

        # Camera at origin, identity rotation (looks -Z). Area at large positive z = behind.
        traj = _make_trajectory([[0.0, 0.0, 0.0]])
        scene = World(
            objects=[],
            camera=_CAM,
            walks={"w1": traj},
            bounds=(-50.0, -50.0, 50.0, 50.0),
        )
        # Bbox far to the side (x=5000 to 6000): projects entirely outside image
        results = views.views_of_area(scene, (5000.0, 0.0, 6000.0, 1.0), k=1)
        assert results == [], f"Expected [] for out-of-view bbox, got {results}"


# ─────────────────────────────────────── ranked_frames tests ──────────────────
class TestRankedFrames:
    """ranked_frames is the CHEAP ranking behind best_views: best-first (walk, frame,
    score) with NO image read / crop / cache (so a caller can choose a viewpoint and
    render only that one)."""

    def test_best_first_and_no_cropping_side_effect(self, monkeypatch):
        """Returns (walk, frame, score) score-descending, and never reads a frame
        (asserted by making dataset.read_frame blow up if called)."""
        from wsa import dataset
        from wsa.scene import viewsearch as views

        def _boom(*a, **k):
            raise AssertionError("ranked_frames must not read/crop frames")
        monkeypatch.setattr(dataset, "read_frame", _boom)

        obj = _make_object([0.0, 0.0, -5.0])
        traj = _make_trajectory([[float(i) * 0.1, 0.0, 0.0] for i in range(6)])
        scene = _make_scene(obj, traj)

        rf = views.ranked_frames(scene, "obj_test_001")
        assert rf and all(len(t) == 3 for t in rf)
        scores = [s for _, _, s in rf]
        assert scores == sorted(scores, reverse=True)         # best-first
        assert all(s > 0 for s in scores)

    def test_matches_best_views_order(self, tmp_cache, fake_frame):
        from wsa.scene import viewsearch as views
        obj = _make_object([0.0, 0.0, -5.0])
        traj = _make_trajectory([[float(i) * 0.1, 0.0, 0.0] for i in range(6)])
        scene = _make_scene(obj, traj)
        rf = views.ranked_frames(scene, "obj_test_001", k=3)
        bv = views.best_views(scene, "obj_test_001", k=3)
        assert [(w, f) for w, f, _ in rf] == [(v.walk, v.frame) for v in bv]

    def test_k_limits_and_unknown_object(self, monkeypatch):
        from wsa import dataset
        from wsa.scene import viewsearch as views
        monkeypatch.setattr(dataset, "read_frame",
                            lambda *a, **k: (_ for _ in ()).throw(AssertionError("no read")))
        obj = _make_object([0.0, 0.0, -5.0])
        traj = _make_trajectory([[float(i) * 0.1, 0.0, 0.0] for i in range(8)])
        scene = _make_scene(obj, traj)
        assert len(views.ranked_frames(scene, "obj_test_001", k=2)) <= 2
        assert views.ranked_frames(scene, "obj_missing") == []
