"""Object→camera-view retrieval.

For a target object, project its 3D OBB into walkthrough frames, score
visibility, pick the best frames, produce padded+upscaled crops (cached).

One-way deps: viewsearch → config, model, geometry, dataset, cache
              (+ numpy, cv2). Does NOT import planner, agent.

Occlusion handling: deferred elective.
    # OCCLUSION HOOK (not implemented): painter's-algorithm depth ordering
    # would go here: sort objects by distance and mask occluded corners
    # before scoring. Default off; no-op as of this version.
"""
from __future__ import annotations

import cv2
import numpy as np

from wsa import cache, config, dataset, geometry, structs


def visibility_scores(
    corners_w: np.ndarray,
    camera: structs.Camera,
    trajectory: structs.Trajectory,
) -> np.ndarray:
    """Per-frame visibility score (F,) for an object with the given world corners.

    Projects all 8 OBB corners (corners_w, shape (8,3)) into every frame of
    the trajectory using the gl optical convention. Score is high when:
      - all corners are in front of the camera (positive cv-frame depth),
      - the projected bbox covers a large fraction of the image,
      - many corners fall within the image bounds, and
      - the projected centre is near the image centre.

    Formula (ported from explore_views.visibility_scores):
        score = vis_frac * inside / (1 + centre_dist)   if all corners in front
                0                                         otherwise

    Args:
        corners_w:  (8, 3) world-space OBB corners (see structs.Obb.corners).
        camera:     Camera intrinsics (K, width, height).
        trajectory: Camera trajectory (F poses).

    Returns:
        scores: (F,) float array; ≥ 0, higher is better.
    """
    W, H = camera.width, camera.height

    # Project all corners into all frames: uvs (F,8,2), depths (F,8)
    uvs, depths = geometry.project_batch(corners_w, camera, trajectory, optical="gl")

    u = uvs[..., 0]  # (F, 8)
    v = uvs[..., 1]  # (F, 8)
    z = depths        # (F, 8)

    # All corners must be in front (positive cv depth)
    infront = (z > 0).all(axis=1)  # (F,)

    # Projected bbox extent
    umin, umax = u.min(axis=1), u.max(axis=1)  # (F,)
    vmin, vmax = v.min(axis=1), v.max(axis=1)  # (F,)

    # Visible fraction: overlap of projected bbox with image rect
    vis_w = np.clip(np.clip(umax, 0, W) - np.clip(umin, 0, W), 0, None)
    vis_h = np.clip(np.clip(vmax, 0, H) - np.clip(vmin, 0, H), 0, None)
    vis_frac = (vis_w * vis_h) / (W * H)

    # Fraction of corners that fall inside the image
    inside = ((u >= 0) & (u < W) & (v >= 0) & (v < H)).mean(axis=1)  # (F,)

    # Normalised distance of projected centre from image centre
    cx_proj = (umin + umax) / 2
    cy_proj = (vmin + vmax) / 2
    cdist = (
        np.hypot(cx_proj - W / 2, cy_proj - H / 2)
        / np.hypot(W / 2, H / 2)
    )

    raw = vis_frac * inside / (1.0 + cdist)
    return np.where(infront, raw, 0.0)


def ranked_frames(scene, object_id: str, k: int | None = None) -> list[tuple]:
    """The walkthrough frames that SEE the object, best-first, as ``(walk, frame, score)``.

    This is the cheap ranking behind best_views: visibility scoring pooled across all
    walks, sorted by score descending, WITHOUT reading/cropping/caching any images. Use
    it to let a caller CHOOSE a viewpoint (e.g. the clearest = [0], or a different angle)
    and then render just that one. ``k=None`` returns every frame with score > 0.

    Returns [] if the object is unknown or never in view.
    """
    obj = scene.get(object_id)
    if obj is None:
        return []
    corners_w = obj.obb.corners
    camera = scene.camera
    candidates: list[tuple[float, str, int]] = []
    for walk_id, traj in scene.walks.items():
        scores = visibility_scores(corners_w, camera, traj)
        for fi, s in enumerate(scores):
            if s > 0:
                candidates.append((float(s), walk_id, int(fi)))
    candidates.sort(key=lambda t: t[0], reverse=True)
    if k is not None:
        candidates = candidates[:k]
    return [(walk_id, fi, score) for score, walk_id, fi in candidates]


def best_views(
    scene,
    object_id: str,
    k: int = config.TOP_K,
) -> list[structs.ViewResult]:
    """Retrieve the k best camera views of the named object across all walkthroughs.

    For the object identified by object_id, scores every frame in every walk of
    scene.walks, then takes the top-k frames overall (score > 0). For each
    chosen (walk, frame) pair: reads the frame image, computes the projected OBB
    bbox, applies CROP_PAD_FRAC padding clipped to image bounds, upscales so
    the longer side is ≥ 512 px (never downscales a larger crop), and saves to
    a cached path. Returns ViewResult objects sorted by score descending.

    Returns [] if no frame has score > 0, or if object_id is not found.

    Args:
        scene:     Scene with .objects, .camera, .walks, and video_path per walk.
        object_id: ID of the target object.
        k:         Maximum number of views to return.

    Returns:
        List of at most k ViewResult, score-descending.
    """
    camera = scene.camera
    obj = scene.get(object_id)
    if obj is None:
        return []
    corners_w = obj.obb.corners  # (8, 3)

    top = ranked_frames(scene, object_id, k=k)   # (walk, frame, score), best-first, no cropping
    if not top:
        return []

    results: list[structs.ViewResult] = []
    for walk_id, fi, score in top:
        # Stable cache key: object + walk + frame index
        ck = cache.key(object_id, walk_id, fi)
        crop_path = cache.cached_path(ck, ".jpg")

        if not crop_path.exists():
            # Need the trajectory to get the pose and the video path for the frame
            traj = scene.walks[walk_id]

            # Resolve the walk's video via the Scene (uses its name/data_dir).
            # In tests, dataset.read_frame is monkeypatched so the path is unused.
            video_path = scene.video_path(walk_id)

            rgb = dataset.read_frame(video_path, fi)
            if rgb is None:
                continue  # skip unreadable frame

            # Project OBB corners into this frame
            T_cw = traj.T_cw(fi)
            uv, depths = geometry.project(camera.K, T_cw, corners_w, optical="gl")

            # Tight bbox from projected corners
            x0f, y0f = uv[:, 0].min(), uv[:, 1].min()
            x1f, y1f = uv[:, 0].max(), uv[:, 1].max()

            # Pad by CROP_PAD_FRAC of the raw bbox extent
            pw = (x1f - x0f) * config.CROP_PAD_FRAC
            ph = (y1f - y0f) * config.CROP_PAD_FRAC
            W, H = camera.width, camera.height
            x0 = int(max(0, x0f - pw))
            y0 = int(max(0, y0f - ph))
            x1 = int(min(W, x1f + pw))
            y1 = int(min(H, y1f + ph))

            if x1 <= x0 or y1 <= y0:
                continue  # degenerate bbox, skip

            bbox = (x0, y0, x1, y1)

            # Crop the RGB image (H, W, 3)
            crop = rgb[y0:y1, x0:x1]

            # Upscale if longer side < 512 (never downscale)
            ch, cw = crop.shape[:2]
            longer = max(cw, ch)
            if longer < 512:
                scale = 512.0 / longer
                new_w = int(round(cw * scale))
                new_h = int(round(ch * scale))
                crop = cv2.resize(crop, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

            # Save as JPEG (BGR convention for cv2.imwrite)
            bgr = cv2.cvtColor(crop, cv2.COLOR_RGB2BGR)
            cv2.imwrite(str(crop_path), bgr)
        else:
            # Reuse cached crop: recompute bbox for the ViewResult metadata
            traj = scene.walks[walk_id]
            T_cw = traj.T_cw(fi)
            uv, _ = geometry.project(camera.K, T_cw, corners_w, optical="gl")

            x0f, y0f = uv[:, 0].min(), uv[:, 1].min()
            x1f, y1f = uv[:, 0].max(), uv[:, 1].max()
            pw = (x1f - x0f) * config.CROP_PAD_FRAC
            ph = (y1f - y0f) * config.CROP_PAD_FRAC
            W, H = camera.width, camera.height
            x0 = int(max(0, x0f - pw))
            y0 = int(max(0, y0f - ph))
            x1 = int(min(W, x1f + pw))
            y1 = int(min(H, y1f + ph))
            bbox = (x0, y0, x1, y1)

        results.append(
            structs.ViewResult(
                object_id=object_id,
                walk=walk_id,
                frame=fi,
                score=score,
                crop_path=str(crop_path),
                bbox=bbox,
            )
        )

    # Already sorted by score desc (candidates were sorted); return as-is
    return results


# ---------------------------------------------------------------------------- #
#  Area view retrieval (for look_at)
# ---------------------------------------------------------------------------- #

def views_of_area(
    scene,
    area: tuple,
    k: int = config.TOP_K,
) -> list[structs.ViewResult]:
    """Retrieve the k best camera views covering a world area across all walkthroughs.

    Area is either an (x, y) point or a bbox (x0, y0, x1, y1).

    Samples the area (centre + corners for a bbox), projects the samples into
    every frame of every walkthrough, and scores each frame by:
        score = (fraction of samples in-front AND in-image) × centeredness

    where centeredness = 1 / (1 + normalised centre distance).  Frames with
    score > 0 are ranked; the top-k are returned as ViewResult objects.

    For each kept frame: reads the frame, crops to the projected sample bbox
    (padded + clipped to image), upscales small crops to ≥ 512 px on the
    longer side (never downscales), and saves to cache.

    Args:
        scene:  Scene with .camera, .walks, and video_path per walk.
        area:   (x, y) point OR (x0, y0, x1, y1) bbox in world metres.
        k:      Maximum number of views to return.

    Returns:
        List of at most k ViewResult (score-descending), or [] if never in view.
    """
    # Build the label and sample points from the area argument
    if len(area) == 2:
        x, y = float(area[0]), float(area[1])
        area_label = f"area:{x},{y}"
        samples = np.array([[x, y, 0.0]])
    else:
        x0, y0, x1, y1 = float(area[0]), float(area[1]), float(area[2]), float(area[3])
        area_label = f"area:{x0},{y0},{x1},{y1}"
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        samples = np.array([
            [cx, cy, 0.0],       # centre
            [x0, y0, 0.0],       # SW corner
            [x1, y0, 0.0],       # SE corner
            [x0, y1, 0.0],       # NW corner
            [x1, y1, 0.0],       # NE corner
        ])

    camera = scene.camera
    W, H = camera.width, camera.height

    # Pool (score, walk_id, frame_idx) across all walks
    candidates: list[tuple[float, str, int]] = []
    for walk_id, traj in scene.walks.items():
        # Project all samples into all frames: uvs (F,N,2), depths (F,N)
        uvs, depths = geometry.project_batch(samples, camera, traj, optical="gl")

        u = uvs[..., 0]  # (F, N)
        v = uvs[..., 1]  # (F, N)
        z = depths        # (F, N)

        # Fraction of samples in front AND inside the image
        in_front = z > 0                                              # (F, N)
        in_image = (u >= 0) & (u < W) & (v >= 0) & (v < H)          # (F, N)
        visible = in_front & in_image                                 # (F, N)
        vis_frac = visible.mean(axis=1)                               # (F,)

        # Centeredness: closer projected mean to image centre = higher
        # Compute per-frame mean of visible pixel coords (0 fallback for all-invisible frames)
        u_sum = np.where(visible, u, 0.0).sum(axis=1)
        v_sum = np.where(visible, v, 0.0).sum(axis=1)
        n_vis = visible.sum(axis=1).clip(min=1)    # avoid div-by-zero; 0-vis frames get 0 score
        u_mean = u_sum / n_vis   # (F,)
        v_mean = v_sum / n_vis   # (F,)
        # Where no sample is visible, any_visible=False → score=0 via np.where below
        cdist = np.hypot(u_mean - W / 2, v_mean - H / 2) / np.hypot(W / 2, H / 2)

        raw = vis_frac / (1.0 + cdist)
        scores = np.where(vis_frac > 0, raw, 0.0)  # zero out frames with nothing visible

        for fi, s in enumerate(scores):
            if s > 0 and np.isfinite(s):
                candidates.append((float(s), walk_id, fi))

    if not candidates:
        return []

    # Sort descending; take top-k
    candidates.sort(key=lambda t: t[0], reverse=True)
    top = candidates[:k]

    results: list[structs.ViewResult] = []
    for score, walk_id, fi in top:
        ck = cache.key(area_label, walk_id, fi)
        crop_path = cache.cached_path(ck, ".jpg")

        traj = scene.walks[walk_id]

        if not crop_path.exists():
            video_path = scene.video_path(walk_id)
            rgb = dataset.read_frame(video_path, fi)
            if rgb is None:
                continue

            # Project samples into this frame to get the crop bbox
            T_cw = traj.T_cw(fi)
            uv, depths_f = geometry.project(camera.K, T_cw, samples, optical="gl")

            # Only use in-front samples for bbox
            in_front_mask = depths_f > 0
            if not in_front_mask.any():
                continue
            uv_front = uv[in_front_mask]

            x0f, y0f = uv_front[:, 0].min(), uv_front[:, 1].min()
            x1f, y1f = uv_front[:, 0].max(), uv_front[:, 1].max()

            # Pad by CROP_PAD_FRAC
            pw = max((x1f - x0f) * config.CROP_PAD_FRAC, 20.0)
            ph = max((y1f - y0f) * config.CROP_PAD_FRAC, 20.0)
            bx0 = int(max(0, x0f - pw))
            by0 = int(max(0, y0f - ph))
            bx1 = int(min(W, x1f + pw))
            by1 = int(min(H, y1f + ph))

            if bx1 <= bx0 or by1 <= by0:
                continue

            bbox = (bx0, by0, bx1, by1)
            crop = rgb[by0:by1, bx0:bx1]

            # Upscale if longer side < 512
            ch, cw = crop.shape[:2]
            longer = max(cw, ch)
            if longer < 512:
                scale = 512.0 / longer
                new_w = int(round(cw * scale))
                new_h = int(round(ch * scale))
                crop = cv2.resize(crop, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

            bgr = cv2.cvtColor(crop, cv2.COLOR_RGB2BGR)
            cv2.imwrite(str(crop_path), bgr)
        else:
            # Recompute bbox from cache (no re-read)
            T_cw = traj.T_cw(fi)
            uv, depths_f = geometry.project(camera.K, T_cw, samples, optical="gl")
            in_front_mask = depths_f > 0
            if not in_front_mask.any():
                uv_front = uv
            else:
                uv_front = uv[in_front_mask]

            x0f, y0f = uv_front[:, 0].min(), uv_front[:, 1].min()
            x1f, y1f = uv_front[:, 0].max(), uv_front[:, 1].max()
            pw = max((x1f - x0f) * config.CROP_PAD_FRAC, 20.0)
            ph = max((y1f - y0f) * config.CROP_PAD_FRAC, 20.0)
            bx0 = int(max(0, x0f - pw))
            by0 = int(max(0, y0f - ph))
            bx1 = int(min(W, x1f + pw))
            by1 = int(min(H, y1f + ph))
            bbox = (bx0, by0, bx1, by1)

        results.append(
            structs.ViewResult(
                object_id=area_label,
                walk=walk_id,
                frame=fi,
                score=score,
                crop_path=str(crop_path),
                bbox=bbox,
            )
        )

    return results
