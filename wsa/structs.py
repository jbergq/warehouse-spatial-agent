"""Frozen dataclass value/result records.

All dataclasses use frozen=True (immutable value objects). Derived properties
delegate to geometry; no math is duplicated here.

numpy array shape conventions are documented in per-field comments.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from wsa import geometry


@dataclass(frozen=True)
class Obb:
    """Oriented bounding box in world space."""

    center: np.ndarray  # (3,) world position of OBB centre
    half_sizes: np.ndarray  # (3,) half-extents along each local axis
    quat: np.ndarray  # (4,) Hamilton wxyz orientation quaternion

    @property
    def corners(self) -> np.ndarray:
        """(8, 3) world-space corners."""
        return geometry.obb_corners(self.center, self.half_sizes, self.quat)


@dataclass(frozen=True)
class Object:
    """A scene-graph object with identity, class, and spatial extent."""

    id: str
    cls: str
    subclass: str
    obb: Obb
    aabb_min: np.ndarray  # (3,) axis-aligned bounding-box minimum
    aabb_max: np.ndarray  # (3,) axis-aligned bounding-box maximum

    @property
    def center(self) -> np.ndarray:
        """(3,) world position (delegates to obb.center)."""
        return self.obb.center


@dataclass(frozen=True)
class Camera:
    """Pinhole camera intrinsics."""

    K: np.ndarray  # (3, 3) intrinsic matrix
    width: int
    height: int


@dataclass(frozen=True)
class Trajectory:
    """Camera trajectory for one walkthrough.

    Shapes:
        ts:   (F,)    timestamps (integer nanoseconds or frame indices)
        pos:  (F, 3)  world positions
        quat: (F, 4)  Hamilton wxyz orientations
    """

    ts: np.ndarray  # (F,)
    pos: np.ndarray  # (F, 3)
    quat: np.ndarray  # (F, 4)

    def T_cw(self, i: int) -> np.ndarray:
        """4×4 world-to-camera transform for frame i."""
        return geometry.T_CW(self.pos[i], self.quat[i])


@dataclass(frozen=True)
class Block:
    """A contiguous storage block (a connected group of goods footprints)."""

    id: str
    bbox: tuple  # (x0, y0, x1, y1) in world metres


@dataclass(frozen=True)
class Zone:
    """Named zone on the warehouse floor plan."""

    name: str
    bbox: tuple  # (x0, y0, x1, y1) in world metres


@dataclass(frozen=True)
class Aisle:
    """Warehouse aisle corridor."""

    id: str
    bbox: tuple  # (x0, y0, x1, y1) in world metres


@dataclass(frozen=True)
class Dock:
    """Loading dock or docking station."""

    name: str
    position: tuple  # (x, y) in world metres


@dataclass(frozen=True)
class ViewResult:
    """Best-view candidate for one object from one walkthrough frame."""

    object_id: str
    walk: str
    frame: int
    score: float
    crop_path: str
    bbox: tuple  # (u0, v0, u1, v1) pixel bounding box of the cropped region


@dataclass(frozen=True)
class Route:
    """Planned navigation route."""

    waypoints: np.ndarray  # (N, 2) world metres
    length_m: float
    goal_pose: tuple  # (x, y, heading_rad)
    ok: bool  # False if planning failed


@dataclass(frozen=True)
class Action:
    """A single agent tool invocation."""

    tool: str
    args: dict
    thought: str | None = None


@dataclass(frozen=True)
class Step:
    """One completed step in the agent reasoning loop."""

    thought: str | None
    tool: str
    args: dict
    result: Any
    rendered: str
    ms: int  # wall-clock time for this step in milliseconds
    # Optional extended reasoning that preceded this step (e.g. the Claude SDK's thinking
    # blocks). Surfaced behind a collapsed disclosure in the UI; None when unavailable.
    reasoning: str | None = None


@dataclass(frozen=True)
class Outcome:
    """Final outcome returned by the agent loop."""

    answer: str
    object_id: str | None
    route: Route | None
    trace: list  # list[Step]
    stopped: str  # reason the loop stopped (e.g. 'done', 'max_steps', 'error')
    # Semantic outcome type.  One of: "solved" / "unsatisfiable" / "clarify" /
    # "incomplete".  Defaults to "solved" (the most common outcome).
    status: str = "solved"
    # Set when status=="clarify": the clarifying question the agent asked.
    clarification: str | None = None
    # The (possibly ranked) object ids the answer names, when it names several.
    object_ids: list | None = None
    # The agent's final forked Scene, if returned via answer(scene=). Its history() is
    # the PLAN (annotated state lineage) the UI renders as the ego+map slideshow.
    scene: object | None = None
    # Typed structured answers (P3). Populated by answer.value / answer.verdict / answer.place;
    # None for the generic answer(). value=a number(+unit); verdict=a bool(+confidence); place=a point/region.
    value: object | None = None
    unit: str | None = None
    verdict: bool | None = None
    confidence: float | None = None
    place: object | None = None
