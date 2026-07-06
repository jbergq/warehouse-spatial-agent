"""Egocentric rendering: project 3D reasoning onto walkthrough camera frames.

A pure rendering toolkit: it takes an RGB frame, intrinsics K, a world→camera
matrix T_cw, and explicit geometry. It does not depend on Scene/Selection (V9
orchestrates and passes these in) and it does not compute visibility; the
caller chooses edge style semantically (e.g. buried target dashed = "hidden",
blockers solid, ghost offload boxes dotted).

Reuses wsa.geometry for all projection (the gl→cv optical flip lives there).

Conventions:
  - World up axis = Z; floor at z=0 (ground_z_m).
  - Colours are BGR tuples (cv2 convention).

OBB edge connectivity (from geometry.obb_corners' sign ordering, where the
corner index is the binary number sx sy sz with -1→0, +1→1):
    0:(-,-,-) 1:(-,-,+) 2:(-,+,-) 3:(-,+,+) 4:(+,-,-) 5:(+,-,+) 6:(+,+,-) 7:(+,+,+)
Two corners share an edge iff they differ in exactly one axis (one bit), giving
the 12 edges in _BOX_EDGES below.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from wsa import geometry

# 12 OBB edges as (i, j) corner-index pairs; see module docstring for derivation.
_BOX_EDGES = (
    (0, 1), (2, 3), (4, 5), (6, 7),   # differ in z
    (0, 2), (1, 3), (4, 6), (5, 7),   # differ in y
    (0, 4), (1, 5), (2, 6), (3, 7),   # differ in x
)


# ─────────────────────────────────────────── projection ───────────────────────


def project_box(center, half_sizes, quat, K, T_cw):
    """Project an OBB's 8 corners into the image.

    Returns:
        uv:    (8, 2) pixel coordinates (corner ordering = geometry.obb_corners).
        depth: (8,)   cv-frame depth (positive = in front of the camera).
    """
    corners_w = geometry.obb_corners(center, half_sizes, quat)  # (8, 3)
    return geometry.project(K, T_cw, corners_w, optical="gl")


# ────────────────────────────────────────── line helpers ──────────────────────


def _seg(img, p0, p1, color, thickness, style):
    """Draw one segment in the requested style (solid / dashed / dotted)."""
    p0 = (int(round(p0[0])), int(round(p0[1])))
    p1 = (int(round(p1[0])), int(round(p1[1])))
    if style == "solid":
        cv2.line(img, p0, p1, color, thickness, cv2.LINE_AA)
        return
    # Segmented line: sample points along p0→p1 and stamp dashes/dots.
    length = float(np.hypot(p1[0] - p0[0], p1[1] - p0[1]))
    step = 12.0 if style == "dashed" else 7.0  # px between dash starts / dots
    n = max(int(length / step), 1)
    pts = np.linspace(p0, p1, n + 1)
    if style == "dashed":
        for i in range(0, n, 2):  # draw every other span → dashes
            a, b = pts[i], pts[i + 1]
            cv2.line(img, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])),
                     color, thickness, cv2.LINE_AA)
    else:  # dotted
        r = max(thickness, 1)
        for a in pts:
            cv2.circle(img, (int(a[0]), int(a[1])), r, color, -1, cv2.LINE_AA)


# ───────────────────────────────────────────── boxes ──────────────────────────


def draw_box(img, uv, depth, color=(0, 255, 0), style="solid", thickness=2,
             label=None):
    """Draw the 12 OBB edges as an oriented wireframe.

    Edges with either endpoint behind the camera (depth <= 0) are skipped.
    style in {solid, dashed, dotted}. An optional text label is placed near the
    highest (smallest-v) in-front corner.

    Returns the same image (drawn in place).
    """
    uv = np.asarray(uv, float)
    depth = np.asarray(depth, float)
    for i, j in _BOX_EDGES:
        if depth[i] <= 0 or depth[j] <= 0:
            continue  # endpoint behind camera, skip (no clipping by design)
        _seg(img, uv[i], uv[j], color, thickness, style)

    if label:
        infront = depth > 0
        if infront.any():
            cand = uv[infront]
            top = cand[np.argmin(cand[:, 1])]  # highest = smallest v
            org = (int(round(top[0])), int(round(top[1])) - 6)
            cv2.putText(img, str(label), org, cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        color, 2, cv2.LINE_AA)
    return img


def floor_box(center_xy, size_whd, z0=0.0):
    """An axis-aligned box resting on the floor (z0) at center_xy.

    For GHOST / offload markers. size_whd = (width_x, depth_y, height_z) full
    extents; the box sits ON the floor (its bottom face at z0).

    Returns (center (3,), half_sizes (3,), quat (4,) identity wxyz).
    """
    w, d, h = (float(s) for s in size_whd)
    cx, cy = float(center_xy[0]), float(center_xy[1])
    center = np.array([cx, cy, z0 + h / 2.0])
    half_sizes = np.array([w / 2.0, d / 2.0, h / 2.0])
    quat = np.array([1.0, 0.0, 0.0, 0.0])
    return center, half_sizes, quat


# ───────────────────────────────────────────── route ──────────────────────────


def draw_route(img, waypoints_xy, K, T_cw, z=0.0, color=(255, 200, 0),
               thickness=3):
    """Project a floor polyline (waypoints at height z) and draw it.

    Segments with either endpoint behind the camera are skipped.

    Returns the same image (drawn in place).
    """
    wp = np.asarray(waypoints_xy, float).reshape(-1, 2)
    if len(wp) < 2:
        return img
    pts_w = np.column_stack([wp[:, 0], wp[:, 1], np.full(len(wp), float(z))])
    uv, depth = geometry.project(K, T_cw, pts_w, optical="gl")
    for i in range(len(uv) - 1):
        if depth[i] <= 0 or depth[i + 1] <= 0:
            continue
        _seg(img, uv[i], uv[i + 1], color, thickness, "solid")
    return img


# ──────────────────────────────────────── text overlays ───────────────────────


def caption(img, text, color=(255, 255, 255), bg=(0, 0, 0), height=40,
            scale=0.7):
    """Draw a readable caption bar across the bottom of the image.

    Returns the same image (drawn in place).
    """
    h, w = img.shape[:2]
    y0 = h - height
    bar = img[y0:h].astype(np.float32)
    img[y0:h] = (0.45 * bar + 0.55 * np.array(bg, np.float32)).astype(img.dtype)
    org = (10, h - int(height * 0.32))
    cv2.putText(img, str(text), org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2,
                cv2.LINE_AA)
    return img


def legend(img, items, x=10, y=24, scale=0.55):
    """Draw a colour-keyed legend: items = [(label, bgr_color), ...].

    Returns the same image (drawn in place).
    """
    row = int(26 * (scale / 0.55))
    for k, (label, col) in enumerate(items):
        cy = y + k * row
        cv2.line(img, (x, cy), (x + 22, cy), col, 3, cv2.LINE_AA)
        cv2.putText(img, str(label), (x + 30, cy + 5), cv2.FONT_HERSHEY_SIMPLEX,
                    scale, (255, 255, 255), 1, cv2.LINE_AA)
    return img


# ───────────────────────────────────────────── animate ────────────────────────


def animate(frames, out_path, fps=2):
    """Write a list of BGR/RGB uint8 frames to an mp4 (and a .gif if Pillow is up).

    Frames are encoded as-is (caller decides colour convention). The mp4 uses
    the mp4v fourcc (ships with opencv-python, no extra dep). A sibling .gif is
    written via Pillow only if it imports; failures there are non-fatal.

    Returns the mp4 Path.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    frames = [np.asarray(f) for f in frames]
    if not frames:
        raise ValueError("animate: no frames given")
    h, w = frames[0].shape[:2]

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, float(fps), (w, h))
    for f in frames:
        if f.ndim == 2:
            f = cv2.cvtColor(f, cv2.COLOR_GRAY2BGR)
        writer.write(f)
    writer.release()

    try:  # optional GIF, never fatal
        from PIL import Image

        gif_path = out_path.with_suffix(".gif")
        pil = [Image.fromarray(f[..., ::-1] if f.ndim == 3 else f) for f in frames]
        pil[0].save(gif_path, save_all=True, append_images=pil[1:],
                    duration=int(1000 / max(fps, 1)), loop=0)
    except Exception:
        pass

    return out_path
