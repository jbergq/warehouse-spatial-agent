"""Resolve a click on a walkthrough frame to a scene object: the INVERSE of the
egocentric projection used by ``render_ego``.

Given a pixel ``(u, v)`` on frame ``frame`` of walkthrough ``walk``, project every
object's oriented bounding box into that frame using the frame's REAL camera pose,
and return the objects whose projection contains the click, nearest first, so
occlusion resolves the way the eye does (the front object wins).

Pure numpy; reuses ``wsa.geometry`` for the (gl→cv) projection. No IO.
"""
from __future__ import annotations

import numpy as np

from wsa import config, geometry

# OBB local-corner signs, matching geometry.obb_corners' ordering.
_SIGNS = np.array(
    [[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], float
)  # (8, 3)

# The building SHELL + structure + fixtures: huge thin slabs (floor/ceiling/wall) and
# floor-to-ceiling COLUMNS whose projected hull spuriously covers the frame (a thin pillar
# in front occludes the goods behind it), plus overhead/wall fixtures no one points at.
# Excluded from click resolution by default so a click lands on a real, pickable object
# (goods / forklifts / barrels / …), NOT structure. Note: these stay full nav obstacles;
# this exclusion is picking-only (config.EXCLUDE_CLASSES, used by the costmap, is untouched).
_SHELL = set(config.EXCLUDE_CLASSES) | {
    "wall", "column", "fan", "electrical_panel", "fire_equipment",
}


def _quats_to_R(quats: np.ndarray) -> np.ndarray:
    """Batched Hamilton wxyz → (N, 3, 3) rotation matrices (mirrors geometry.quat_to_R)."""
    q = np.asarray(quats, float)
    n = np.linalg.norm(q, axis=1, keepdims=True)
    w, x, y, z = (q / np.where(n == 0, 1.0, n)).T
    R = np.empty((len(q), 3, 3), float)
    R[:, 0, 0] = 1 - 2 * (y * y + z * z); R[:, 0, 1] = 2 * (x * y - w * z); R[:, 0, 2] = 2 * (x * z + w * y)  # noqa: E702
    R[:, 1, 0] = 2 * (x * y + w * z); R[:, 1, 1] = 1 - 2 * (x * x + z * z); R[:, 1, 2] = 2 * (y * z - w * x)  # noqa: E702
    R[:, 2, 0] = 2 * (x * z - w * y); R[:, 2, 1] = 2 * (y * z + w * x); R[:, 2, 2] = 1 - 2 * (x * x + y * y)  # noqa: E702
    return R


def _obb_corners_batch(centers, halfs, quats) -> np.ndarray:
    """(N, 8, 3) world corners for N OBBs: a vectorised geometry.obb_corners."""
    R = _quats_to_R(quats)                                  # (N, 3, 3)
    local = _SIGNS[None] * np.asarray(halfs, float)[:, None]   # (N, 8, 3)
    return np.asarray(centers, float)[:, None] + np.einsum("nij,nkj->nki", R, local)


def _convex_hull(pts: np.ndarray) -> np.ndarray:
    """Counter-clockwise convex hull (Andrew's monotone chain) of (N, 2) points."""
    pts = sorted({(float(p[0]), float(p[1])) for p in pts})
    if len(pts) < 3:
        return np.asarray(pts, float)

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower: list = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    upper: list = []
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return np.asarray(lower[:-1] + upper[:-1], float)


def _in_hull(pt, hull: np.ndarray, tol: float = 1e-6) -> bool:
    """True if `pt` lies inside the CCW convex polygon `hull`."""
    n = len(hull)
    if n < 3:
        return False
    x, y = pt
    for i in range(n):
        ax, ay = hull[i]
        bx, by = hull[(i + 1) % n]
        if (bx - ax) * (y - ay) - (by - ay) * (x - ax) < -tol:
            return False
    return True


def resolve_click(scene, walk, frame, u, v, *, classes=None, exclude=None,
                  max_candidates=5, fallback_radius=80.0) -> list[dict]:
    """Resolve a frame-pixel click to scene objects, nearest (front) first.

    Projects every candidate OBB into the clicked frame and returns the objects whose
    projected box CONTAINS ``(u, v)``, ranked by mean depth (the front object first,
    occlusion-correct). If none contains the click, falls back to the single nearest
    in-front object whose projected centre is within ``fallback_radius`` pixels.

    Args:
        scene:   spatial.Scene (root or forked).
        walk:    walkthrough id (key into scene._raw.walks).
        frame:   integer frame index within the walkthrough.
        u, v:    click pixel coordinates in the frame's native resolution.
        classes: optional positive class filter (forwarded to scene.objects(*classes)).
        exclude: classes to drop from candidates (default: the building shell +
            overhead; see _SHELL, or pass an empty set to resolve against everything).
        max_candidates: cap on returned containing-candidates.
        fallback_radius: pixel radius for the nearest-centre fallback.

    Returns:
        A list of dicts ``{"id", "cls", "depth", "hull": [[x,y],...] | None}``,
        nearest first. The fallback candidate (if used) also carries
        ``"fallback": True`` and ``"hull": None``. Empty list iff nothing is in front
        near the click.
    """
    raw = scene._raw
    T_cw = raw.walks[walk].T_cw(int(frame))
    K = raw.camera.K
    exclude = _SHELL if exclude is None else set(exclude)
    sel = scene.objects() if classes is None else scene.objects(*classes)
    ents = [e for e in sel if e.cls not in exclude]
    if not ents:
        return []

    centers = np.array([e.center for e in ents], float)              # (N, 3)
    halfs = np.array([e._h for e in ents], float)                   # (N, 3)
    quats = np.array([e._q if e._q is not None else (1.0, 0, 0, 0) for e in ents], float)

    corners_w = _obb_corners_batch(centers, halfs, quats).reshape(-1, 3)   # (N*8, 3)
    uv, depth = geometry.project(K, T_cw, corners_w, optical="gl")
    uv = uv.reshape(len(ents), 8, 2)
    depth = depth.reshape(len(ents), 8)

    # Per-object bbox over IN-FRONT corners → cheap cull to boxes covering the click.
    front = depth > 0                                               # (N, 8)
    n_front = front.sum(axis=1)
    big = 1e9
    us = np.where(front, uv[..., 0], np.nan)
    vs = np.where(front, uv[..., 1], np.nan)
    with np.errstate(invalid="ignore"):
        umin = np.nanmin(np.where(front, us, big), axis=1)
        umax = np.nanmax(np.where(front, us, -big), axis=1)
        vmin = np.nanmin(np.where(front, vs, big), axis=1)
        vmax = np.nanmax(np.where(front, vs, -big), axis=1)
    cover = (n_front >= 3) & (umin <= u) & (u <= umax) & (vmin <= v) & (v <= vmax)

    hits = []
    for i in np.where(cover)[0]:
        hull = _convex_hull(uv[i][front[i]])
        if _in_hull((u, v), hull):
            hits.append((float(depth[i][front[i]].mean()), ents[i], hull))
    hits.sort(key=lambda h: h[0])

    out = [{"id": e.id, "cls": e.cls, "depth": round(d, 2),
            "hull": [[float(x), float(y)] for x, y in hull]}
           for d, e, hull in hits[:max_candidates]]
    if out:
        return out

    # Fallback: nearest in-front object centre within the radius.
    cuv, cdepth = geometry.project(K, T_cw, centers, optical="gl")
    d2 = (cuv[:, 0] - u) ** 2 + (cuv[:, 1] - v) ** 2
    mask = (cdepth > 0) & (d2 <= fallback_radius ** 2)
    if mask.any():
        i = int(np.where(mask)[0][np.argmin(d2[mask])])
        e = ents[i]
        return [{"id": e.id, "cls": e.cls, "depth": round(float(cdepth[i]), 2),
                 "hull": None, "fallback": True}]
    return []
