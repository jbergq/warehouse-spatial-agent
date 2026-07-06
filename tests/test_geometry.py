"""Tests for wsa.geometry (TDD): written before implementation.

The gl projection test encodes the hard-won finding that the dataset uses the OpenGL
camera convention (camera looks -Z, y up), which requires an [1,-1,-1] flip before
applying the pinhole model.
"""
from __future__ import annotations

import numpy as np

from wsa import geometry


# ---------------------------------------------------------------- quat_to_R ----

def test_quat_to_R_identity():
    """Identity quaternion (1,0,0,0) must produce the 3x3 identity matrix."""
    R = geometry.quat_to_R([1.0, 0.0, 0.0, 0.0])
    np.testing.assert_allclose(R, np.eye(3), atol=1e-12)


def test_quat_to_R_orthonormal():
    """Output of quat_to_R must satisfy R @ R.T ≈ I for an arbitrary quaternion."""
    # 90° rotation around Z axis: w=cos(π/4), x=0, y=0, z=sin(π/4)
    angle = np.pi / 2
    q = [np.cos(angle / 2), 0.0, 0.0, np.sin(angle / 2)]
    R = geometry.quat_to_R(q)
    np.testing.assert_allclose(R @ R.T, np.eye(3), atol=1e-12)
    np.testing.assert_allclose(np.linalg.det(R), 1.0, atol=1e-12)


def test_quat_to_R_unnormalized_input():
    """quat_to_R should normalize the input quaternion before computing R."""
    # Scale identity quat by 5; result must still be identity.
    R = geometry.quat_to_R([5.0, 0.0, 0.0, 0.0])
    np.testing.assert_allclose(R, np.eye(3), atol=1e-12)


# ---------------------------------------------------------------- obb_corners --

def test_obb_corners_shape():
    """obb_corners must return an (8, 3) array."""
    corners = geometry.obb_corners([0, 0, 0], [1, 2, 3], [1, 0, 0, 0])
    assert corners.shape == (8, 3)


def test_obb_corners_axis_aligned():
    """A unit box (half_sizes=[1,1,1]) at origin with identity rotation
    must have all corners at ±1 in each axis."""
    corners = geometry.obb_corners([0, 0, 0], [1, 1, 1], [1, 0, 0, 0])
    expected = np.array(
        [[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)],
        dtype=float,
    )
    # Sort both arrays for comparison (order may differ)
    c_sorted = corners[np.lexsort(corners.T[::-1])]
    e_sorted = expected[np.lexsort(expected.T[::-1])]
    np.testing.assert_allclose(c_sorted, e_sorted, atol=1e-12)


def test_obb_corners_translated():
    """Translating the center shifts all corners by the same offset."""
    center = np.array([10.0, 5.0, -3.0])
    corners_at_origin = geometry.obb_corners([0, 0, 0], [1, 2, 3], [1, 0, 0, 0])
    corners_translated = geometry.obb_corners(center, [1, 2, 3], [1, 0, 0, 0])
    diff = corners_translated - corners_at_origin  # shape (8, 3)
    # Every row should equal the translation vector
    np.testing.assert_allclose(diff, np.broadcast_to(center, diff.shape), atol=1e-12)


# ---------------------------------------------------------------- project ------

# Camera intrinsics from the brief (standard 1920×1080 warehouse camera)
_K = np.array([[672.2, 0.0, 960.0], [0.0, 672.2, 540.0], [0.0, 0.0, 1.0]])


def _identity_T_cw():
    """T_CW where camera is at world origin looking +X (identity pose T_WC → T_CW = I)."""
    return np.eye(4)


def test_project_principal_point_gl():
    """A world point directly in front of the camera under the gl convention must
    project to the principal point (cx, cy).

    Setup: camera at world origin, identity rotation (T_WC = I so T_CW = I).
    In gl convention the camera looks along -Z (world -Z direction).
    A point at world (0, 0, -d) for d>0 is directly in front → should project to (cx, cy).

    After the gl flip [1,-1,-1]:
        camera-frame point:  (0, 0, -d)  →  (0, 0, d)   [z flipped to positive cv depth]
    Pinhole:  u = fx*(0/d)+cx = cx,  v = fy*(0/d)+cy = cy.
    """
    T_cw = _identity_T_cw()
    depth_world = 5.0
    pts_w = np.array([[0.0, 0.0, -depth_world]])  # directly in front (gl: camera looks -Z)

    uv, depth = geometry.project(_K, T_cw, pts_w, optical="gl")

    assert uv.shape == (1, 2)
    assert depth.shape == (1,)
    np.testing.assert_allclose(uv[0], [960.0, 540.0], atol=1.0)
    assert depth[0] > 0.0


def test_project_offset_point_gl():
    """A world point offset from the optical axis must land at a known pixel.

    Setup: camera at world origin, identity rotation.
    World point:  (1, 0, -5), 1 m to the right of the optical axis, 5 m away.
    gl flip: camera-frame = (1, 0, 5).
    Expected pixel:  u = cx + fx*(1/5) = 960 + 672.2*0.2 = 960 + 134.44 = 1094.44
                     v = cy + fy*(0/5) = 540.0
    """
    T_cw = _identity_T_cw()
    pts_w = np.array([[1.0, 0.0, -5.0]])

    uv, depth = geometry.project(_K, T_cw, pts_w, optical="gl")

    expected_u = 960.0 + 672.2 * (1.0 / 5.0)  # 1094.44
    expected_v = 540.0
    np.testing.assert_allclose(uv[0, 0], expected_u, atol=0.5)
    np.testing.assert_allclose(uv[0, 1], expected_v, atol=0.5)
    assert depth[0] > 0.0


def test_project_gl_depth_is_cv_z():
    """Returned depth under gl convention should be the positive cv-frame z (metres)."""
    T_cw = _identity_T_cw()
    pts_w = np.array([[0.0, 0.0, -7.3]])  # 7.3 m in front

    _, depth = geometry.project(_K, T_cw, pts_w, optical="gl")

    np.testing.assert_allclose(depth[0], 7.3, atol=1e-9)


def test_project_cv_convention_smoke():
    """Sanity: cv convention still works (a point at (0,0,d) d>0 → principal point)."""
    T_cw = _identity_T_cw()
    pts_w = np.array([[0.0, 0.0, 5.0]])

    uv, depth = geometry.project(_K, T_cw, pts_w, optical="cv")

    np.testing.assert_allclose(uv[0], [960.0, 540.0], atol=1.0)
    assert depth[0] > 0.0


# --------------------------------------------------------- yaw_to_quat / quat_mul


def test_yaw_to_quat_roundtrips_through_heading():
    for deg in (0.0, 30.0, 90.0, -45.0, 179.0):
        yaw = np.radians(deg)
        R = geometry.quat_to_R(geometry.yaw_to_quat(yaw))
        assert abs(np.arctan2(R[1, 0], R[0, 0]) - yaw) < 1e-9

def test_quat_mul_composes_rotations():
    a = geometry.yaw_to_quat(np.radians(20))
    b = geometry.yaw_to_quat(np.radians(35))
    R_ab = geometry.quat_to_R(geometry.quat_mul(a, b))
    assert np.allclose(R_ab, geometry.quat_to_R(a) @ geometry.quat_to_R(b), atol=1e-9)
    # composing two yaws adds the angles
    assert abs(np.arctan2(R_ab[1, 0], R_ab[0, 0]) - np.radians(55)) < 1e-9
