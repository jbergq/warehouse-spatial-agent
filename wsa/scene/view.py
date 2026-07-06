"""View: a single camera frame the agent can query, locate against, and render.

Pure projection + rendering over the Scene; it holds no perception model of its own. The agent
gets a View from the `view` binding (the frame the user is looking at) or from
`views(scene, target)` (frames that see a target), then composes: filter visible objects,
mark/crop them, and `see()` the image itself to ground what it perceives to real entity ids.
"""
from __future__ import annotations

import cv2
import numpy as np

from wsa import config, geometry
from wsa.scene import egoview, render
from wsa.scene.picking import _SHELL
from wsa.scene.scene import Selection


def _box_corners_uv(box: tuple) -> np.ndarray:
    """Map a 2D bounding box to 8 virtual OBB corners for egoview.draw_box.

    Each of the four box corners is duplicated as a front/back pair (differ only
    in the z dimension of the original OBB corner ordering) so the 12 edges in
    egoview._BOX_EDGES trace a proper 2D rectangle: y-edges draw left/right sides
    and x-edges draw top/bottom, each drawn twice (harmless). Depth is set to 1.0
    for all 8 corners so no edges are culled.
    """
    x0, y0, x1, y1 = box
    return np.array([
        [x0, y0], [x0, y0],   # 0, 1  (−x, −y) → top-left
        [x0, y1], [x0, y1],   # 2, 3  (−x, +y) → bottom-left
        [x1, y0], [x1, y0],   # 4, 5  (+x, −y) → top-right
        [x1, y1], [x1, y1],   # 6, 7  (+x, +y) → bottom-right
    ], float)


class View:
    def __init__(self, world, walk: str, idx: int, score: float | None = None):
        self.world = world            # spatial.Scene
        self.walk = str(walk)
        self.idx = int(idx)
        self.score = score
        traj = world._raw.walks[self.walk]
        self._K = world._raw.camera.K
        self._T_cw = traj.T_cw(self.idx)
        self._pos = np.asarray(traj.pos[self.idx], float)
        # camera looks -Z in its own frame (gl); world forward = R_wc @ [0,0,-1]
        R_wc = geometry.quat_to_R(traj.quat[self.idx])
        self._fwd = R_wc @ np.array([0.0, 0.0, -1.0])

    @property
    def frame(self):
        """(walk, idx) tuple identifying this frame."""
        return (self.walk, self.idx)

    @property
    def pos(self) -> np.ndarray:
        """Camera world position, shape (3,)."""
        return self._pos

    @property
    def heading(self) -> np.ndarray:
        """Unit forward vector of the camera in world space (camera -Z projected to world)."""
        return self._fwd

    # ── entity resolution ────────────────────────────────────────────────
    def _entity(self, e):
        return self.world[e] if isinstance(e, str) else e

    # ── geometry ─────────────────────────────────────────────────────────
    def project(self, e) -> dict:
        """Project entity `e`'s OBB corners into this frame.

        Returns a dict with:
          "box":    (x0, y0, x1, y1) pixel bounding box of the projected corners.
          "center": (u, v) mean projected pixel position.
          "depth":  mean cv-frame depth of the corners in metres (positive = in front).

        `e` may be an Entity or an id string.
        """
        ent = self._entity(e)
        corners = self.world._raw.get(ent.id).obb.corners
        uv, depth = geometry.project(self._K, self._T_cw, corners, optical="gl")
        # Use only front corners (depth > 0) for box/center to avoid mirrored/huge
        # pixels from corners behind the camera; matches picking.resolve_click.
        # Fall back to all corners if none are in front. depth is mean of all corners.
        front = depth > 0
        uv_box = uv[front] if front.any() else uv
        return {"box": (float(uv_box[:, 0].min()), float(uv_box[:, 1].min()),
                        float(uv_box[:, 0].max()), float(uv_box[:, 1].max())),
                "center": (float(uv_box[:, 0].mean()), float(uv_box[:, 1].mean())),
                "depth": float(depth.mean())}

    def distance(self, e) -> float:
        """3D Euclidean distance in metres from the camera to `e`'s center.

        `e` may be an Entity or an id string.
        """
        return float(np.linalg.norm(self._entity(e).center - self._pos))

    def _bearing_xy(self, point_w) -> float:
        """Signed degrees off heading in the horizontal plane (− left / + right).

        A point straight ahead returns ~0; objects to the right return positive values;
        objects to the left return negative values.
        """
        d = np.asarray(point_w, float)[:2] - self._pos[:2]
        f = self._fwd[:2]
        if np.linalg.norm(d) < 1e-9 or np.linalg.norm(f) < 1e-9:
            return 0.0
        # atan2(d) - atan2(f) gives CCW angle from heading to target direction.
        # CCW = left in right-handed XY, so negate to get (− left / + right).
        ang = np.degrees(np.arctan2(d[1], d[0]) - np.arctan2(f[1], f[0]))
        ang = float((ang + 180.0) % 360.0 - 180.0)
        return -ang

    def bearing(self, e) -> float:
        """Signed degrees off heading to entity `e` in the horizontal plane.

        Negative = left, positive = right, 0 = straight ahead.
        `e` may be an Entity or an id string.
        """
        return self._bearing_xy(self._entity(e).center)

    def objects(self) -> Selection:
        """Non-structural entities whose center is in front of the camera and on-screen.

        Fast, vectorized center test (candidate generation); refine per-entity with project().
        Shell classes (walls, columns, ceiling, etc.) are always excluded so the result
        answers "what's ahead" in terms of real, pickable goods and equipment.
        """
        C = self.world._centers                                    # (N, 3) world centers
        Pc = (self._T_cw[:3, :3] @ C.T + self._T_cw[:3, 3:4]).T  # camera frame (N, 3)
        Pc = Pc * np.array([1.0, -1.0, -1.0])                     # gl -> cv flip
        z = Pc[:, 2]
        safe = np.where(np.abs(z) < 1e-6, 1e-6, z)
        uv = (self._K @ (Pc / safe[:, None]).T).T[:, :2]          # (N, 2) pixel coords
        W, H = self.world._raw.camera.width, self.world._raw.camera.height
        m = 0.05 * max(W, H)                                       # small margin in pixels
        ok = (
            (z > 0)
            & (uv[:, 0] > -m) & (uv[:, 0] < W + m)
            & (uv[:, 1] > -m) & (uv[:, 1] < H + m)
        )
        idx = np.nonzero(ok)[0]
        # drop building shell (walls/columns/ceiling/etc.): never the answer to "what's ahead"
        idx = np.array(
            [i for i in idx
             if (e := self.world._ents[int(i)]) is not None and e.cls not in _SHELL],
            dtype=int,
        )
        return Selection(self.world, idx)

    # ── rendering ────────────────────────────────────────────────────────

    def image(self, show=None, mark=False, crop=None) -> np.ndarray:
        """Render this frame (BGR uint8).

        Args:
            show:  entities to overlay (Selection | Entity | id | list). None renders
                   the raw frame with no overlay.
            mark:  when True and show is non-empty, draw numbered boxes 1..n in show
                   order instead of render_ego's default overlay.  Mark k maps to the
                   k-th entity in show, giving the agent a clean id ↔ mark correspondence
                   without render_ego's own labels interfering.
            crop:  entity whose padded, upscaled projected box the result is cropped to
                   (applied after the overlay is drawn).
        """
        ids = render._show_ids(self.world, show)   # ordered ids; [] when show=None
        if mark and ids:
            # A clean, overlay-free frame via render_ego(target=None, show=None) reuses its
            # decode + unreadable-frame handling; then draw ONLY our numbered boxes so the
            # mark ↔ id correspondence is unambiguous (mark k → ids[k-1]).
            img = render.render_ego(self.world, None, show=None, frame=self.frame)
            for k, oid in enumerate(ids, start=1):
                p = self.project(oid)
                uv = _box_corners_uv(p["box"])
                egoview.draw_box(img, uv, np.ones(8), color=(0, 200, 255),
                                 style="solid", thickness=2, label=str(k))
        else:
            # target=None is safe: scene.get(None) returns None → no fallback overlay.
            target = ids[0] if ids else None
            img = render.render_ego(self.world, target, show=show, frame=self.frame)
        if crop is not None:
            img = self._crop_to(img, crop)
        return img

    def crop(self, e, pad: float = config.CROP_PAD_FRAC) -> np.ndarray:
        """Render and return a padded, upscaled crop framing `e` (BGR).

        A PALLET frames its whole UNIT: the pallet AND its cargo (load()), because the
        pallet's own box is just the base slab, so cropping it to inspect contents would
        otherwise miss the stacked goods. `e` may be an Entity/id (a pallet → its unit) or
        a Selection/list (framed to their combined box). Renders the frame with the primary
        target outlined, crops to the (padded) box, upscales to ≥ 512 px on the long side.
        """
        primary = None if isinstance(e, (Selection, list, tuple, set)) else self._entity(e).id
        img = render.render_ego(self.world, primary, show=None, frame=self.frame)
        return self._crop_to(img, e, pad=pad)

    def _crop_targets(self, target) -> list:
        """Entities whose COMBINED box a crop frames: a lone pallet → its UNIT
        (pallet + load); a Selection/list → its members; anything else → itself."""
        if isinstance(target, Selection):
            return [e for e in target.all() if e is not None]
        if isinstance(target, (list, tuple, set)):
            return [self._entity(t) for t in target]
        e = self._entity(target)
        return [e] + (e.load().all() if hasattr(e, "load") else [])   # a pallet = pallet + cargo

    def _crop_box(self, target):
        """Union of the projected boxes of `target`'s crop entities (pixels); None if empty."""
        boxes = [self.project(e)["box"] for e in self._crop_targets(target)]
        if not boxes:
            return None
        return (min(b[0] for b in boxes), min(b[1] for b in boxes),
                max(b[2] for b in boxes), max(b[3] for b in boxes))

    def _crop_to(self, img: np.ndarray, target, pad: float = config.CROP_PAD_FRAC) -> np.ndarray:
        """Crop `img` to `target`'s (unit / union) box, padded and upscaled.

        Pads by `pad` fraction of the box extent, clamps to the image boundary, then
        upscales so the longer dimension is ≥ 512 px (never downscaled). Returns the
        image unchanged if the box is empty or the padded box is degenerate.
        """
        box = self._crop_box(target)
        if box is None:
            return img
        x0f, y0f, x1f, y1f = box
        pw = (x1f - x0f) * pad
        ph = (y1f - y0f) * pad
        H, W = img.shape[:2]
        x0 = int(max(0, x0f - pw))
        y0 = int(max(0, y0f - ph))
        x1 = int(min(W, x1f + pw))
        y1 = int(min(H, y1f + ph))
        if x1 <= x0 or y1 <= y0:
            return img
        cropped = img[y0:y1, x0:x1]
        longer = max(cropped.shape[:2])
        if 0 < longer < 512:
            s = 512.0 / longer
            cropped = cv2.resize(
                cropped,
                (int(round(cropped.shape[1] * s)), int(round(cropped.shape[0] * s))),
                interpolation=cv2.INTER_LINEAR,
            )
        return cropped
