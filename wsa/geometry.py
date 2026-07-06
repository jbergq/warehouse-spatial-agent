"""Pure geometry helpers: numpy in/out, no IO, no wsa imports.

Ported and cleaned from dataio.py. Functions here are stable contracts that many
other wsa modules depend on. The gl→cv optical flip lives ONLY here.

Conventions (from the Staer Warehouses dataset README):
  - World is right-handed, +Z up, metres.
  - Poses give T_WC (camera-in-world), Hamilton quaternion wxyz.
  - The camera uses the OpenGL optical convention: looks along -Z, y up.
"""
from __future__ import annotations

import numpy as np


def quat_to_R(quat) -> np.ndarray:
    """Hamilton wxyz quaternion → 3×3 rotation matrix (normalised internally)."""
    w, x, y, z = (float(v) for v in quat)
    n = (w * w + x * x + y * y + z * z) ** 0.5
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ],
        dtype=float,
    )


def yaw_to_quat(yaw: float) -> np.ndarray:
    """Hamilton wxyz quaternion for a rotation of `yaw` radians about +Z (up)."""
    h = 0.5 * float(yaw)
    return np.array([np.cos(h), 0.0, 0.0, np.sin(h)], float)


def quat_mul(a, b) -> np.ndarray:
    """Hamilton product a⊗b (wxyz): the composed rotation R(a) @ R(b)."""
    aw, ax, ay, az = (float(v) for v in a)
    bw, bx, by, bz = (float(v) for v in b)
    return np.array([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ], float)


def T_WC(pos, quat) -> np.ndarray:
    """4×4 camera-in-world transform from position and Hamilton wxyz quaternion."""
    T = np.eye(4)
    T[:3, :3] = quat_to_R(quat)
    T[:3, 3] = np.asarray(pos, float)
    return T


def T_CW(pos, quat) -> np.ndarray:
    """4×4 world-to-camera transform (inverse of T_WC)."""
    Twc = T_WC(pos, quat)
    R = Twc[:3, :3]
    t = Twc[:3, 3]
    Tcw = np.eye(4)
    Tcw[:3, :3] = R.T
    Tcw[:3, 3] = -(R.T @ t)
    return Tcw


def obb_corners(center, half_sizes, quat) -> np.ndarray:
    """8×3 world-space corners of an oriented bounding box.

    Args:
        center:     (3,) world position of the OBB centre.
        half_sizes: (3,) half-extents along each local axis.
        quat:       (4,) Hamilton wxyz orientation quaternion.

    Returns:
        (8, 3) array of world-space corner positions.
    """
    c = np.asarray(center, float)
    h = np.asarray(half_sizes, float)
    R = quat_to_R(quat)
    signs = np.array(
        [[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)],
        dtype=float,
    )
    return c + (signs * h) @ R.T


def project_batch(
    pts_w: np.ndarray,
    camera,
    trajectory,
    optical: str = "gl",
) -> tuple[np.ndarray, np.ndarray]:
    """Project N world points into every frame of a trajectory.

    Args:
        pts_w:      (N, 3) world-space points (e.g. OBB corners).
        camera:     structs.Camera with K, width, height.
        trajectory: structs.Trajectory with pos (F,3) and quat (F,4).
        optical:    'gl' (default) or 'cv', passed through to the same flip as project().

    Returns:
        uvs:    (F, N, 2) pixel coordinates for each frame × point.
        depths: (F, N)   cv-frame depth (positive = in front) for each frame × point.

    The gl→cv flip lives HERE (same as project()), not in callers.
    """
    pts_w = np.asarray(pts_w, dtype=float)  # (N, 3)
    K = np.asarray(camera.K, dtype=float)
    pos = np.asarray(trajectory.pos, dtype=float)   # (F, 3)
    quat = np.asarray(trajectory.quat, dtype=float)  # (F, 4)
    F = len(pos)

    # Build rotation matrices for all frames: (F, 3, 3)
    Rwc = np.stack([quat_to_R(quat[i]) for i in range(F)])  # (F, 3, 3)
    Rcw = Rwc.transpose(0, 2, 1)                              # (F, 3, 3)
    tcw = -np.einsum("fij,fj->fi", Rcw, pos)                 # (F, 3)

    # Transform all points into each camera frame: (F, N, 3)
    Pc = np.einsum("fij,nj->fni", Rcw, pts_w) + tcw[:, None, :]

    if optical == "gl":
        # OpenGL looks -Z; flip y and z to get OpenCV convention
        Pc = Pc * np.array([1.0, -1.0, -1.0])

    z = Pc[..., 2].copy()           # (F, N)
    safe_z = np.where(np.abs(z) < 1e-6, 1e-6, z)

    # Pinhole projection: u = fx*x/z + cx, v = fy*y/z + cy
    u = K[0, 0] * Pc[..., 0] / safe_z + K[0, 2]   # (F, N)
    v = K[1, 1] * Pc[..., 1] / safe_z + K[1, 2]   # (F, N)
    uvs = np.stack([u, v], axis=-1)                  # (F, N, 2)

    return uvs, z


def project(K, T_cw, pts_w, optical: str = "gl") -> tuple[np.ndarray, np.ndarray]:
    """Project Nx3 world points to pixel coordinates.

    Args:
        K:       (3, 3) camera intrinsic matrix.
        T_cw:    (4, 4) world-to-camera extrinsic transform.
        pts_w:   (N, 3) world-space 3-D points.
        optical: 'gl'  → camera looks -Z, y up (OpenGL/USD); converted to cv before projection.
                 'cv'  → camera looks +Z, x right, y down (OpenCV/EuRoC).

    Returns:
        uv:    (N, 2) pixel coordinates [u, v].
        depth: (N,)   depth values in the cv camera frame (positive = in front).

    The gl→cv flip ([1, -1, -1] on the camera-frame point) lives HERE and nowhere else.
    """
    K = np.asarray(K, float)
    T_cw = np.asarray(T_cw, float)
    pts_w = np.asarray(pts_w, float)

    # Transform points into camera frame
    Pc = (T_cw[:3, :3] @ pts_w.T + T_cw[:3, 3:4]).T  # (N, 3)

    if optical == "gl":
        # OpenGL camera looks -Z; flip y and z to get OpenCV convention
        Pc = Pc * np.array([1.0, -1.0, -1.0])

    z = Pc[:, 2].copy()
    safe_z = np.where(np.abs(z) < 1e-6, 1e-6, z)
    uv = (K @ (Pc / safe_z[:, None]).T).T[:, :2]  # (N, 2)
    return uv, z
