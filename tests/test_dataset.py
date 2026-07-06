"""Tests for wsa.dataset: no dependency on the 14 GB dataset.

All fixtures are synthetic: tiny temp files (JSON, CSV, YAML) created in-test.
"""
from __future__ import annotations

import json
import textwrap

import numpy as np
import yaml

import wsa.dataset as ds


# ------------------------------------------------------------------ fixtures --

SCENE_GRAPH = {
    "scene": {
        "floor_bbox_world_m": {
            "min": [0.0, 0.0, 0.0],
            "max": [10.0, 8.0, 0.0],
        }
    },
    "objects": [
        {
            "id": "obj_001",
            "class": "box",
            "subclass": "cardboard",
            "obb_world_m": {
                "center": [1.0, 2.0, 0.5],
                "half_sizes": [0.3, 0.4, 0.5],
                "quat_wxyz": [1.0, 0.0, 0.0, 0.0],
            },
            "aabb_world_m": {
                "min": [0.7, 1.6, 0.0],
                "max": [1.3, 2.4, 1.0],
            },
        },
        {
            "id": "obj_002",
            "class": "rack",
            "subclass": "metal",
            "obb_world_m": {
                "center": [5.0, 4.0, 1.0],
                "half_sizes": [1.0, 0.5, 1.0],
                "quat_wxyz": [1.0, 0.0, 0.0, 0.0],
            },
            "aabb_world_m": {
                "min": [4.0, 3.5, 0.0],
                "max": [6.0, 4.5, 2.0],
            },
        },
    ],
}

POSES_CSV = textwrap.dedent("""\
    # timestamp [ns], p_WC_x [m], p_WC_y [m], p_WC_z [m], q_WC_w, q_WC_x, q_WC_y, q_WC_z
    1000000000,1.0,2.0,3.0,1.0,0.0,0.0,0.0
    2000000000,4.0,5.0,6.0,0.707,0.0,0.0,0.707
    3000000000,7.0,8.0,9.0,0.0,0.0,0.0,1.0
""")

SENSOR_YAML = {
    "intrinsics": [672.2, 672.2, 960.0, 540.0],
    "resolution": [1920, 1080],
}


# ========================================== test_load_scene_graph

def test_load_scene_graph_returns_dict(tmp_path):
    p = tmp_path / "scene_graph.json"
    p.write_text(json.dumps(SCENE_GRAPH))
    sg = ds.load_scene_graph(p)
    assert isinstance(sg, dict)
    assert "objects" in sg
    assert "scene" in sg


# ========================================== test_load_objects

def test_load_objects_count(tmp_path):
    """load_objects must return exactly 2 structs.Object instances."""
    objects = ds.load_objects(SCENE_GRAPH)
    assert len(objects) == 2


def test_load_objects_ids():
    objects = ds.load_objects(SCENE_GRAPH)
    ids = {o.id for o in objects}
    assert ids == {"obj_001", "obj_002"}


def test_load_objects_classes():
    objects = ds.load_objects(SCENE_GRAPH)
    cls_map = {o.id: o.cls for o in objects}
    assert cls_map["obj_001"] == "box"
    assert cls_map["obj_002"] == "rack"


def test_load_objects_subclasses():
    objects = ds.load_objects(SCENE_GRAPH)
    sub_map = {o.id: o.subclass for o in objects}
    assert sub_map["obj_001"] == "cardboard"
    assert sub_map["obj_002"] == "metal"


def test_load_objects_obb_and_aabb_fields():
    objects = ds.load_objects(SCENE_GRAPH)
    obj1 = next(o for o in objects if o.id == "obj_001")
    np.testing.assert_allclose(obj1.obb.center, [1.0, 2.0, 0.5], atol=1e-9)
    np.testing.assert_allclose(obj1.obb.half_sizes, [0.3, 0.4, 0.5], atol=1e-9)
    np.testing.assert_allclose(obj1.obb.quat, [1.0, 0.0, 0.0, 0.0], atol=1e-9)
    np.testing.assert_allclose(obj1.aabb_min, [0.7, 1.6, 0.0], atol=1e-9)
    np.testing.assert_allclose(obj1.aabb_max, [1.3, 2.4, 1.0], atol=1e-9)


def test_load_objects_returns_numpy_arrays():
    objects = ds.load_objects(SCENE_GRAPH)
    for obj in objects:
        assert isinstance(obj.obb.center, np.ndarray)
        assert isinstance(obj.obb.half_sizes, np.ndarray)
        assert isinstance(obj.obb.quat, np.ndarray)
        assert isinstance(obj.aabb_min, np.ndarray)
        assert isinstance(obj.aabb_max, np.ndarray)


# ========================================== test_floor_bounds

def test_floor_bounds_values():
    x0, y0, x1, y1 = ds.floor_bounds(SCENE_GRAPH)
    assert x0 == 0.0
    assert y0 == 0.0
    assert x1 == 10.0
    assert y1 == 8.0


def test_floor_bounds_is_tuple():
    result = ds.floor_bounds(SCENE_GRAPH)
    assert isinstance(result, tuple)
    assert len(result) == 4


# ========================================== test_load_trajectory

def test_load_trajectory_count(tmp_path):
    p = tmp_path / "poses.csv"
    p.write_text(POSES_CSV)
    traj = ds.load_trajectory(p)
    assert traj.ts.shape == (3,)
    assert traj.pos.shape == (3, 3)
    assert traj.quat.shape == (3, 4)


def test_load_trajectory_timestamps(tmp_path):
    p = tmp_path / "poses.csv"
    p.write_text(POSES_CSV)
    traj = ds.load_trajectory(p)
    np.testing.assert_array_equal(traj.ts, [1000000000, 2000000000, 3000000000])


def test_load_trajectory_first_position(tmp_path):
    p = tmp_path / "poses.csv"
    p.write_text(POSES_CSV)
    traj = ds.load_trajectory(p)
    np.testing.assert_allclose(traj.pos[0], [1.0, 2.0, 3.0], atol=1e-9)


def test_load_trajectory_first_quat(tmp_path):
    p = tmp_path / "poses.csv"
    p.write_text(POSES_CSV)
    traj = ds.load_trajectory(p)
    np.testing.assert_allclose(traj.quat[0], [1.0, 0.0, 0.0, 0.0], atol=1e-9)


def test_load_trajectory_dtypes(tmp_path):
    p = tmp_path / "poses.csv"
    p.write_text(POSES_CSV)
    traj = ds.load_trajectory(p)
    assert np.issubdtype(traj.ts.dtype, np.integer)
    assert np.issubdtype(traj.pos.dtype, np.floating)
    assert np.issubdtype(traj.quat.dtype, np.floating)


# ========================================== test_load_camera

def test_load_camera_intrinsic_matrix_shape(tmp_path):
    p = tmp_path / "sensor.yaml"
    p.write_text(yaml.dump(SENSOR_YAML))
    cam = ds.load_camera(p)
    assert cam.K.shape == (3, 3)


def test_load_camera_focal_lengths(tmp_path):
    p = tmp_path / "sensor.yaml"
    p.write_text(yaml.dump(SENSOR_YAML))
    cam = ds.load_camera(p)
    assert abs(cam.K[0, 0] - 672.2) < 1e-6  # fx
    assert abs(cam.K[1, 1] - 672.2) < 1e-6  # fy


def test_load_camera_principal_point(tmp_path):
    p = tmp_path / "sensor.yaml"
    p.write_text(yaml.dump(SENSOR_YAML))
    cam = ds.load_camera(p)
    assert abs(cam.K[0, 2] - 960.0) < 1e-6  # cx
    assert abs(cam.K[1, 2] - 540.0) < 1e-6  # cy


def test_load_camera_resolution(tmp_path):
    p = tmp_path / "sensor.yaml"
    p.write_text(yaml.dump(SENSOR_YAML))
    cam = ds.load_camera(p)
    assert cam.width == 1920
    assert cam.height == 1080


# ========================================== test_slice_paths

def test_slice_paths_keys():
    paths = ds.slice_paths("scene01", "001", "data")
    assert set(paths.keys()) == {"scene_graph", "poses", "sensor", "video", "preview"}


def test_slice_paths_scene_graph_location():
    paths = ds.slice_paths("scene01", "001", "data")
    # scene_graph must be under scene dir
    assert "scene01" in str(paths["scene_graph"])
    assert str(paths["scene_graph"]).endswith("scene_graph.json")


def test_slice_paths_video_under_walkthrough():
    paths = ds.slice_paths("scene01", "002", "data")
    assert "scene01" in str(paths["video"])
    assert "002" in str(paths["video"])
