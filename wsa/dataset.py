"""Dataset IO adapter: turns raw Staer Warehouses files into typed model objects.

This is the ONLY module that knows file formats (EuRoC layout, scene_graph schema 1.2).
Imports: wsa.config, wsa.structs, numpy, cv2, yaml, json.
No imports from wsa.geometry or higher layers (scene, views, planner).

Dataset conventions (from the Staer README):
  - World is right-handed, +Z up, metres.
  - poses.csv: columns = ts_ns, p_WC_x, p_WC_y, p_WC_z, q_WC_w, q_WC_x, q_WC_y, q_WC_z.
  - sensor.yaml: intrinsics=[fx, fy, cx, cy], resolution=[w, h], pinhole, no distortion.
  - scene_graph.json: objects[] with class, subclass, obb_world_m, aabb_world_m.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import yaml

from wsa import config, structs


# ------------------------------------------------------------------ paths ----

def slice_paths(scene: str, walk: str, data_dir: str = config.DATA_DIR) -> dict:
    """Return a dict of absolute Path objects for one scene + walkthrough slice.

    Keys: scene_graph, poses, sensor, video, preview.
    Mirrors dataio.slice_paths.
    """
    base = Path(data_dir)
    wt = base / scene / "walkthroughs" / walk
    return {
        "scene_graph": base / scene / "scene_graph.json",
        "poses": wt / "cam0" / "poses.csv",
        "sensor": wt / "cam0" / "sensor.yaml",
        "video": wt / "cam0" / "video.mp4",
        "preview": wt / "preview.mp4",
    }


# --------------------------------------------------------- scene graph IO ----

def load_scene_graph(path) -> dict:
    """Load and return the raw scene_graph.json as a dict.

    Callers can read floor_bbox, objects, zones, aisles directly.
    """
    with open(path) as f:
        return json.load(f)


def load_objects(scene_graph: dict) -> list[structs.Object]:
    """Map scene_graph['objects'] entries to structs.Object instances.

    Each entry's obb_world_m{center, half_sizes, quat_wxyz} maps to structs.Obb.
    aabb_world_m.min / .max map to aabb_min / aabb_max.
    All vector fields are numpy arrays.
    """
    objects = []
    for entry in scene_graph["objects"]:
        obb_raw = entry["obb_world_m"]
        obb = structs.Obb(
            center=np.asarray(obb_raw["center"], dtype=float),
            half_sizes=np.asarray(obb_raw["half_sizes"], dtype=float),
            quat=np.asarray(obb_raw["quat_wxyz"], dtype=float),
        )
        aabb = entry["aabb_world_m"]
        objects.append(
            structs.Object(
                id=entry["id"],
                cls=entry["class"],
                subclass=entry.get("subclass", ""),
                obb=obb,
                aabb_min=np.asarray(aabb["min"], dtype=float),
                aabb_max=np.asarray(aabb["max"], dtype=float),
            )
        )
    return objects


def floor_bounds(scene_graph: dict) -> tuple:
    """Return (x0, y0, x1, y1) in metres from scene.floor_bbox_world_m."""
    fb = scene_graph["scene"]["floor_bbox_world_m"]
    return (
        float(fb["min"][0]),
        float(fb["min"][1]),
        float(fb["max"][0]),
        float(fb["max"][1]),
    )


# --------------------------------------------------------------- sensor IO ----

def load_camera(sensor_yaml) -> structs.Camera:
    """Parse sensor.yaml and return a structs.Camera with 3×3 intrinsic matrix K.

    sensor.yaml format: intrinsics=[fx, fy, cx, cy], resolution=[w, h].
    """
    with open(sensor_yaml) as f:
        data = yaml.safe_load(f)
    fx, fy, cx, cy = data["intrinsics"]
    K = np.array(
        [[fx, 0.0, cx],
         [0.0, fy, cy],
         [0.0, 0.0, 1.0]],
        dtype=float,
    )
    w, h = data["resolution"]
    return structs.Camera(K=K, width=int(w), height=int(h))


# --------------------------------------------------------------- poses IO ----

def load_trajectory(poses_csv) -> structs.Trajectory:
    """Parse poses.csv and return a structs.Trajectory.

    CSV columns: ts_ns, p_WC_x, p_WC_y, p_WC_z, q_WC_w, q_WC_x, q_WC_y, q_WC_z.
    Lines starting with '#' or blank lines are skipped.

    Returns:
        structs.Trajectory with ts (int64), pos (float64 Fx3), quat (float64 Fx4).
    """
    ts_list: list[int] = []
    pos_list: list[list[float]] = []
    quat_list: list[list[float]] = []

    with open(poses_csv) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split(",")
            ts_list.append(int(parts[0]))
            pos_list.append([float(parts[1]), float(parts[2]), float(parts[3])])
            quat_list.append([float(parts[4]), float(parts[5]), float(parts[6]), float(parts[7])])

    return structs.Trajectory(
        ts=np.array(ts_list, dtype=np.int64),
        pos=np.array(pos_list, dtype=float),
        quat=np.array(quat_list, dtype=float),
    )


# -------------------------------------------------------------- video IO ----

def frame_count(video_path) -> int:
    """Return the number of frames in the video (via VideoCapture property)."""
    cap = cv2.VideoCapture(str(video_path))
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return count


def read_frame(video_path, idx: int) -> Optional[np.ndarray]:
    """Seek to frame idx and return it as an RGB numpy array, or None on failure.

    Uses VideoCapture seek (CAP_PROP_POS_FRAMES); does NOT load the whole video.
    Returns BGR→RGB conversion so callers receive standard RGB.
    """
    cap = cv2.VideoCapture(str(video_path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
    ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        return None
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
