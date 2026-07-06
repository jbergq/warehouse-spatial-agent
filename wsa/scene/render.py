"""State-aware RENDERERS: turn a Scene STATE into images (BGR uint8).

Two surfaces, both reading the scene's CURRENT geometry (``_centers`` / ``_halfs``
/ ``_costmap``), so a FORKED / future scene renders its MOVED world:

  render_ego(scene, target, show=, frame=) -> egocentric camera frame with OBB
      wireframes drawn at the scene's current positions (state-aware overlay).
  render_map(scene, within=, show=) -> top-down map of object footprints, free
      space and regions at the scene's current positions.

Shared by the agent's ``see()`` tool and the dual-view visualizer; the CALLER
adds captions (egoview.caption) or hands the image to the agent's own ``see()``.

Reuses wsa.egoview for projection/box drawing, wsa.viewsearch for view selection,
wsa.dataset for frame IO, and the wsa.viz colour styling for the map.
"""
from __future__ import annotations

import cv2
import numpy as np

from wsa import dataset, geometry
from wsa.scene import egoview

# ── map styling (BGR; mirrors wsa.viz's hex palette, converted to cv2) ─────────
_FLOOR_BGR = (244, 241, 238)      # #eef1f4 light floor fill
_OCC_BGR = (90, 90, 90)           # occupied costmap cells (dark grey)
_FREE_BGR = (228, 240, 214)       # free-space clearance tint (faint green)
_ZONE_EDGE = (180, 180, 180)      # zone outline
_AISLE_BGR = (0, 179, 255)        # #ffb300 amber lane (BGR)
_DOCK_BGR = (200, 90, 30)         # dock marker
_SHOW_BGR = (40, 120, 235)        # highlighted (show) object footprint (warm)
_TARGET_BGR = (0, 210, 0)         # ego: target outline when no show given
_CAMERA_BGR = (200, 30, 210)      # viewer camera marker + FOV rays on the map (magenta)


# ────────────────────────────── helpers ───────────────────────────────────────


def _obb(scene, oid):
    """(center, half_sizes, quat) for object id at the scene's CURRENT position.

    Reads the entity's current centre (forked scenes move it) and the raw obb's
    half-sizes/orientation (these never change under a fork). Returns None if the
    id is absent (e.g. picked) in this scene.
    """
    e = scene.get(oid)
    if e is None:
        return None
    half = np.asarray(e._h, float)
    quat = e._q if e._q is not None else np.array([1.0, 0.0, 0.0, 0.0])
    return np.asarray(e.center, float), half, np.asarray(quat, float)


def _show_ids(scene, show, exclude=None):
    """Normalise `show` (Scene | Selection | list | Entity | id | None) to a list of
    ids present in `scene`. A Scene means "its goods"; None means []."""
    from wsa.scene.scene import Scene
    exclude = set(exclude or ())
    if show is None:
        ids: list = []
    elif isinstance(show, Scene):                     # another Scene → its goods
        ids = show.goods().ids()
    elif hasattr(show, "ids"):                        # Selection
        ids = list(show.ids())
    elif isinstance(show, str):
        ids = [show]
    elif hasattr(show, "id"):                         # single Entity
        ids = [show.id]
    else:                                            # iterable of entities / ids
        ids = [s.id if hasattr(s, "id") else s for s in show]
    return [i for i in ids if i not in exclude and scene.get(i) is not None]


# ─────────────────────────────── ego render ───────────────────────────────────


def _pick_frame(scene, target):
    """Best real (walk, frame, T_cw) that sees `target`: reuses viewsearch.best_views
    over the ROOT walkthroughs (poses don't fork). Returns None if never in view.

    `target` may be an id or an Entity; visibility is scored at the target's
    ORIGINAL obb (cameras are fixed real footage), then overlays use current pos.
    """
    from wsa.scene import viewsearch
    oid = target.id if hasattr(target, "id") else target
    results = viewsearch.best_views(scene._raw, oid, k=1)
    if not results:
        return None
    r = results[0]
    return r.walk, r.frame, scene._raw.walks[r.walk].T_cw(r.frame)


def render_ego(scene, target, show=None, frame=None, base=None) -> np.ndarray:
    """Egocentric camera frame with state-aware OBB overlays (BGR uint8).

    Picks the best real walkthrough frame that sees `target` (or uses an explicit
    `frame=(walk, idx)`), reads it, and draws OBB wireframes (projected at the
    SCENE'S CURRENT positions, so a forked scene shows MOVED objects) for `show`
    (Scene → its goods | Selection | list | Entity | id). With no `show`, only
    `target` is outlined.

    Args:
        scene:  spatial.Scene (root or forked).
        target: Entity or object id to centre the view on.
        show:   what to overlay (see above); None → outline target only.
        frame:  optional (walk, idx) to force the view.
        base:   optional pre-decoded BGR frame for that (walk, idx): skips the (slow,
                HEVC) decode, so a storyboard/slideshow can decode the fixed frame ONCE
                and overlay each state onto a copy.

    Returns:
        BGR uint8 image (the walkthrough frame with overlays). Raises ValueError
        if no frame sees the target (and none was forced).
    """
    raw = scene._raw
    K = raw.camera.K
    oid = target.id if hasattr(target, "id") else target

    if frame is not None:
        walk, idx = frame
        T_cw = raw.walks[walk].T_cw(idx)
    else:
        picked = _pick_frame(scene, target)
        if picked is None:
            raise ValueError(f"no walkthrough frame sees {oid!r}")
        walk, idx, T_cw = picked

    if base is not None:
        img = base.copy()
    else:
        rgb = dataset.read_frame(raw.video_path(walk), idx)
        if rgb is None:
            raise ValueError(f"could not read frame {walk}#{idx}")
        img = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    # Overlays: `show` set, else just the target.
    ids = _show_ids(scene, show)
    if not ids and scene.get(oid) is not None:
        ids = [oid]

    for i in ids:
        obb = _obb(scene, i)
        if obb is None:
            continue
        c, h, q = obb
        uv, depth = egoview.project_box(c, h, q, K, T_cw)
        is_target = (i == oid)
        color = _TARGET_BGR if is_target else _SHOW_BGR
        egoview.draw_box(img, uv, depth, color=color, style="solid",
                         thickness=3 if is_target else 2, label=i)
    return img


# ─────────────────────────────── map render ───────────────────────────────────


def _entities_of(scene, x) -> list:
    """Flatten x (Entity | Selection | id | iterable of those) to a list of live Entities."""
    import wsa.scene.scene as _sp
    if isinstance(x, _sp.Entity):
        return [x]
    if isinstance(x, _sp.Selection):
        return [e for e in x.all() if e is not None]
    if isinstance(x, (list, tuple, set)):
        out = []
        for it in x:
            out.extend(_entities_of(scene, it) if not isinstance(it, str) else [scene.get(it)])
        return [e for e in out if e is not None]
    return []


def _resolve_window(scene, within, margin=None, _min_half: float = 6.0):
    """Resolve `within` to a world bbox (x0,y0,x1,y1), or None for the full floor.
    None → None. (x0,y0,x1,y1) → that bbox. str → region by name. Region → its bbox.
    Entity / Selection / iterable of entities-or-ids → a SQUARE window centred on their
    combined centres, padded `margin` m (default 6.0) with a minimum half-extent so a single
    small object isn't over-zoomed."""
    if within is None:
        return None
    if isinstance(within, np.ndarray) and within.shape == (4,):      # a numpy bbox
        return tuple(float(v) for v in within)
    if isinstance(within, (tuple, list)) and len(within) == 4 and all(
            isinstance(v, (int, float, np.floating, np.integer)) for v in within):
        return tuple(float(v) for v in within)
    import wsa.scene.scene as _sp
    if isinstance(within, str):
        return tuple(float(v) for v in scene.region(within).bbox)
    if isinstance(within, _sp.Region):                           # explicit: don't duck-type
        return tuple(float(v) for v in within.bbox)
    ents = _entities_of(scene, within)   # Entity | Selection | iterable
    if not ents:
        return None
    pts = np.array([e.center[:2] for e in ents], float)
    lo, hi = pts.min(0), pts.max(0)
    c = (lo + hi) / 2.0
    m = 6.0 if margin is None else float(margin)
    half = max(float((hi - lo).max()) / 2.0 + m, _min_half)
    return (float(c[0] - half), float(c[1] - half), float(c[0] + half), float(c[1] + half))


def _fill_obb_footprint(img, e, color, wx0, wy0, res):
    """Fill an entity's ORIENTED ground footprint (its OBB projected to the floor) as a
    filled quad, image rows flipped so +y points UP (north). Reads the entity's current
    heading, so a rotated (forked) pallet draws TURNED, not as an axis-aligned box.
    Coords are relative to the cropped window origin (wx0, wy0); cv2.fillPoly clips."""
    H = img.shape[0]
    cx, cy = e.x, e.y
    hx, hy = float(e._h[0]), float(e._h[1])
    ca, sa = np.cos(e.heading), np.sin(e.heading)
    pts = []
    for sx, sy in ((1, 1), (1, -1), (-1, -1), (-1, 1)):
        lx, ly = sx * hx, sy * hy
        wx = cx + ca * lx - sa * ly
        wy = cy + sa * lx + ca * ly
        pts.append((int((wx - wx0) / res), (H - 1) - int((wy - wy0) / res)))
    cv2.fillPoly(img, [np.array(pts, np.int32)], color)


def _floor_idx(scene) -> np.ndarray:
    """Indices of obstacle-layer objects: class not excluded, within the height band, not removed
    (the same set the costmap rasterises), at the scene's CURRENT positions."""
    from wsa import config
    zlo, zhi = config.OBSTACLE_HEIGHT_BAND
    z = scene._centers[:, 2]
    hz = scene._halfs[:, 2]
    excl = np.array([c in config.EXCLUDE_CLASSES for c in scene._cls], bool)
    band = (z + hz >= zlo) & (z - hz <= zhi)
    keep = band & ~excl
    for i in scene._removed:
        keep[i] = False
    return np.nonzero(keep)[0]


def _obb_quads(scene, idx, wx0, wy0, res, H) -> np.ndarray:
    """(M,4,2) int32 window-pixel quads of the oriented ground footprints for `idx`
    (vectorized). Reads current centre + half-sizes + quat, so forked moves/rotations show."""
    C = scene._centers[idx][:, :2]
    Hh = scene._halfs[idx][:, :2]
    Q = np.array([scene._quats[i] if scene._quats[i] is not None else (1.0, 0.0, 0.0, 0.0)
                  for i in idx], float)
    w, x, y, z = Q[:, 0], Q[:, 1], Q[:, 2], Q[:, 3]
    head = np.arctan2(2 * (x * y + w * z), 1 - 2 * (y * y + z * z))
    ca, sa = np.cos(head), np.sin(head)
    hx, hy = Hh[:, 0], Hh[:, 1]
    quads = np.empty((len(idx), 4, 2))
    for k, (sx, sy) in enumerate(((1, 1), (1, -1), (-1, -1), (-1, 1))):
        lx, ly = sx * hx, sy * hy
        quads[:, k, 0] = ((C[:, 0] + ca * lx - sa * ly) - wx0) / res
        quads[:, k, 1] = (H - 1) - ((C[:, 1] + sa * lx + ca * ly) - wy0) / res
    return quads.astype(np.int32)


def render_map(scene, within=None, show=None, margin=None, camera=None, return_mapping=False,
               min_px=None):
    """Top-down map of the scene STATE (BGR uint8).

    Renders object footprints from ``scene._centers``/``_halfs`` (CURRENT
    positions; a forked scene shows MOVED objects) as crisp oriented vector
    footprints, free space (the costmap free mask), and regions. Image rows are
    flipped so world +y points up (north). The obstacle footprints reflect each
    object's CURRENT pose incl. rotation; the free-space backdrop comes from the
    costmap (translation-tracked only), so under a rotated fork the free halo may
    lag while the obstacles themselves stay accurate.

    Args:
        scene:  spatial.Scene (root or forked).
        within: Region | name | bbox | Entity | Selection to zoom to (None → full floor).
        show:   Scene | Selection | list | Entity | id to highlight.
        margin: padding in metres when `within` is an object/selection (forwarded to
            _resolve_window; default 6.0 m when within is an object target).
        camera: (walk, frame_idx) handle of a viewpoint to mark on the map: a magenta dot at the
            camera's ground position with dashed rays showing its field of view. None = no marker.
        return_mapping: if True also return the world→pixel mapping tuple
            ``(wx0, wy0, res, H)`` (window origin, resolution, image height), so a
            caller can overlay on the SAME image with identical math.
        min_px: if set, supersample the vector layers so the image's larger side reaches ~this many
            pixels (crisp small windows); the returned ``res``/``H`` reflect it. None = costmap res.

    Returns:
        BGR uint8 image, or ``(img, mapping)`` if ``return_mapping``. Cell size
        matches the scene costmap resolution; pixel (row, col) ↔ world via the
        flip noted above.
    """
    cm = scene._costmap
    ox, oy = cm.origin
    res = cm.res
    GH, GW = cm.shape

    # view window in world coords
    bb = _resolve_window(scene, within, margin)
    if bb is None:
        x0, y0 = ox, oy
        x1, y1 = ox + GW * res, oy + GH * res
    else:
        x0, y0, x1, y1 = bb

    gr0, gc0 = cm.to_grid(x0, y0)
    gr1, gc1 = cm.to_grid(x1, y1)
    clamp = lambda v, n: max(0, min(v, n - 1))  # noqa: E731
    r_lo, r_hi = sorted((clamp(gr0, GH), clamp(gr1, GH)))
    c_lo, c_hi = sorted((clamp(gc0, GW), clamp(gc1, GW)))

    # crop the raster window, flip rows so +y is up.
    free = scene.free_space(clearance=0.3)._m[r_lo:r_hi + 1, c_lo:c_hi + 1]
    free = np.flipud(free)

    # world window aligned to the cropped grid (cell-snapped), fixed at the COSTMAP resolution.
    wx0 = ox + c_lo * res
    wy0 = oy + r_lo * res
    wx1 = ox + (c_hi + 1) * res
    wy1 = oy + (r_hi + 1) * res

    # Supersample the VECTOR layers (obstacle footprints, region outlines, and any drive a caller
    # overlays through the returned mapping) so a small local window stays crisp instead of pixelating
    # when the UI upscales it. `min_px` asks that the larger side reach ~that many pixels; the faint
    # free-space tint is nearest-upsampled (blockiness there is invisible) and `res` shrinks so
    # world->pixel math stays exact. Default (min_px=None) -> scale 1, byte-identical to before.
    scale = 1
    if min_px:
        scale = max(1, min(4, int(np.ceil(float(min_px) / max(free.shape)))))
    if scale > 1:
        free = np.repeat(np.repeat(free, scale, axis=0), scale, axis=1)
        res = res / scale
    H, W = free.shape

    img = np.empty((H, W, 3), np.uint8)
    img[:] = _FLOOR_BGR
    img[free] = _FREE_BGR

    # obstacle layer: crisp ORIENTED footprints at current pose (window-filtered for speed)
    idx = _floor_idx(scene)
    if len(idx):
        cx = scene._centers[idx][:, 0]
        cy = scene._centers[idx][:, 1]
        span = float(np.hypot(scene._halfs[idx][:, 0], scene._halfs[idx][:, 1]).max()) + res
        inwin = (cx >= wx0 - span) & (cx <= wx1 + span) & (cy >= wy0 - span) & (cy <= wy1 + span)
        idx = idx[inwin]
    if len(idx):
        quads = _obb_quads(scene, idx, wx0, wy0, res, H)
        cv2.fillPoly(img, list(quads), _OCC_BGR, lineType=cv2.LINE_AA)

    # region outlines (zones, aisles, docks) within the window.
    for reg in scene.regions():
        rx0, ry0, rx1, ry1 = reg.bbox
        if rx1 < wx0 or rx0 > wx1 or ry1 < wy0 or ry0 > wy1:
            continue
        if reg.kind == "dock":
            cx = int((reg.center[0] - wx0) / res)
            cy = (H - 1) - int((reg.center[1] - wy0) / res)
            cv2.drawMarker(img, (cx, cy), _DOCK_BGR, cv2.MARKER_SQUARE, 8 * scale, 2 * scale)
            continue
        color = _AISLE_BGR if reg.kind == "aisle" else _ZONE_EDGE
        a = (int((rx0 - wx0) / res), (H - 1) - int((ry0 - wy0) / res))
        b = (int((rx1 - wx0) / res), (H - 1) - int((ry1 - wy0) / res))
        cv2.rectangle(img, (a[0], min(a[1], b[1])), (b[0], max(a[1], b[1])),
                      color, scale)

    # The vector obstacle layer above already shows every floor obstacle (racks + goods,
    # EXCLUDE/height-band filtered, at their CURRENT pose). The `show` actors get an
    # additional oriented footprint in the warm highlight colour, drawn on top.
    for oid in _show_ids(scene, show):
        _fill_obb_footprint(img, scene[oid], _SHOW_BGR, wx0, wy0, res)

    if camera is not None:
        _draw_camera(img, scene, camera, (wx0, wy0, res, H))

    if return_mapping:
        return img, (wx0, wy0, res, H)
    return img


def _map_xy_to_px(mapping, x, y):
    """World (x, y) → (col, row) for a render_map image.

    `mapping` is the (wx0, wy0, res, H) tuple returned by render_map(...,
    return_mapping=True): origin wx0/wy0, resolution res, image height H.
    Rows are flipped so +y is up in the image."""
    wx0, wy0, res, H = mapping
    return int((x - wx0) / res), (H - 1) - int((y - wy0) / res)


def _dashed_line(img, p0, p1, color, dash=7, gap=6, thick=1):
    """Dashed line between two pixel points (a subtle FOV boundary)."""
    p0 = np.asarray(p0, float)
    seg = np.asarray(p1, float) - p0
    length = float(np.hypot(seg[0], seg[1]))
    if length < 1.0:
        return
    u = seg / length
    d = 0.0
    while d < length:
        a = p0 + u * d
        b = p0 + u * min(d + dash, length)
        cv2.line(img, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), color, thick, cv2.LINE_AA)
        d += dash + gap


def _draw_camera(img, scene, camera, mapping, reach=4.0):
    """Mark the viewer camera on the top-down map: a small filled circle at its ground position
    plus two dashed rays bounding its horizontal field of view, extending `reach` metres in the
    look direction. `camera` is a (walk, frame_idx) handle."""
    walk, fidx = camera
    fidx = int(fidx)
    traj = scene._raw.walks[walk]
    cx, cy = float(traj.pos[fidx][0]), float(traj.pos[fidx][1])
    fwd = geometry.quat_to_R(traj.quat[fidx]) @ np.array([0.0, 0.0, -1.0])  # camera -Z in world (gl)
    heading = float(np.arctan2(fwd[1], fwd[0]))
    cam = scene._raw.camera
    half_fov = float(np.arctan((cam.width / 2.0) / cam.K[0, 0]))
    c0 = _map_xy_to_px(mapping, cx, cy)
    rad = max(4, int(round(0.35 / mapping[2])))          # ~0.35 m dot, proportional to resolution
    thick = max(1, int(round(0.03 / mapping[2])))        # thin FOV rays, kept subtle vs the drive
    for s in (-1.0, 1.0):                                 # the two FOV boundary rays
        a = heading + s * half_fov
        end = _map_xy_to_px(mapping, cx + reach * np.cos(a), cy + reach * np.sin(a))
        _dashed_line(img, c0, end, _CAMERA_BGR, thick=thick)
    cv2.circle(img, c0, rad, _CAMERA_BGR, -1, lineType=cv2.LINE_AA)
    cv2.circle(img, c0, rad, (255, 255, 255), 1, lineType=cv2.LINE_AA)  # white ring for contrast


# ─────────────────────────────── dual view ────────────────────────────────────


_ROUTE_BGR = (255, 90, 30)        # AMR route polyline (matches demo AMR colour)


def _route_waypoints(route):
    """Waypoints (N,2) array from a Route, its .waypoints, or a raw list; or None."""
    if route is None:
        return None
    wp = getattr(route, "waypoints", route)
    wp = np.asarray(wp, float).reshape(-1, 2)
    return wp if len(wp) else None


def _hstack_pad(left, right):
    """Place two BGR images side by side, resizing `right` to `left`'s height and
    padding the shorter to equal height (top-aligned). Returns the composite."""
    lh = left.shape[0]
    scale = lh / right.shape[0]
    right = cv2.resize(right, (max(1, int(round(right.shape[1] * scale))), lh),
                       interpolation=cv2.INTER_NEAREST)
    h = max(left.shape[0], right.shape[0])
    out = np.zeros((h, left.shape[1] + right.shape[1], 3), np.uint8)
    out[:left.shape[0], :left.shape[1]] = left
    out[:right.shape[0], left.shape[1]:] = right
    return out


def dual_view(scene, target, show=None, within=None, frame=None,
              route=None) -> np.ndarray:
    """Side-by-side ego (left) + top-down map (right) of a scene STATE (BGR uint8).

    Renders render_ego (with `frame` forced for a STABLE security-camera view) and
    render_map (zoomed to `within`), resizes the map to the ego's height, and pads
    to equal height. If `route` (a Route or its waypoints) is given it is drawn on
    BOTH panes: egoview.draw_route on the ego, and a polyline on the map via the
    same world→pixel mapping render_map used.

    Args:
        scene:  spatial.Scene (root or forked).
        target: Entity or id the ego view centres on.
        show:   what to overlay/highlight (Scene | Selection | list | Entity | id).
        within: Region | name | bbox to zoom the map to.
        frame:  (walk, idx) forcing a stable ego view (shared across a storyboard).
        route:  Route | waypoints to draw on both panes (None → no route).

    Returns:
        BGR uint8 composite, WIDER than either pane (ego left, map right).
    """
    ego = render_ego(scene, target, show=show, frame=frame)
    mp, mapping = render_map(scene, within=within, show=show, return_mapping=True)
    wp = _route_waypoints(route)
    if wp is not None:
        raw = scene._raw
        f = frame if frame is not None else (_pick_frame(scene, target) or (None,))[:2]
        if f and f[0] is not None:
            T_cw = raw.walks[f[0]].T_cw(f[1])
            egoview.draw_route(ego, wp, raw.camera.K, T_cw, color=_ROUTE_BGR,
                               thickness=3)
        pts = np.array([_map_xy_to_px(mapping, x, y) for x, y in wp], np.int32)
        cv2.polylines(mp, [pts], False, _ROUTE_BGR, 2, cv2.LINE_AA)
    return _hstack_pad(ego, mp)


# ─────────────────────────────── storyboard ───────────────────────────────────


def storyboard(final_scene, target, out_path, show=None, within=None,
               captions=None, route=None, route_at=None, fps=4, hold=6) -> str:
    """Render a Scene's fork lineage as a dual-view storyboard video (+ stills).

    States are ``[root] + [s for _, s in final_scene.history()]`` (root→self). ONE
    fixed ego frame is picked from the ROOT for `target` (render._pick_frame) and
    reused for EVERY state, so the camera stays put (security-camera view) while
    the world evolves. Each state is rendered with dual_view, captioned (from
    `captions[i]` if given, else derived from that step's action), and held `hold`
    frames. `route` is drawn only on the state at index `route_at`.

    Args:
        final_scene: the leaf Scene whose lineage to storyboard.
        target:      Entity or id the ego view centres on.
        out_path:    mp4 path (a .gif sibling + key step PNGs are also written).
        show, within: forwarded to dual_view.
        captions:    optional per-state caption strings (len == #states).
        route:       Route | waypoints, drawn on the `route_at` state only.
        route_at:    index of the state to draw the route on (None → no route).
        fps, hold:   playback rate and frames-held per state.

    Returns:
        The mp4 path (str).
    """
    from pathlib import Path

    steps = final_scene.history()                       # list[PlanStep]
    states = [final_scene._root] + [ps.scene for ps in steps]
    notes = [None] + [ps.note for ps in steps]          # rationale per state (root → None)
    fixed = _pick_frame(final_scene._root, target)
    fixed = (fixed[0], fixed[1]) if fixed else None

    frames: list = []
    keys: list = []   # (index, first-frame-of-state) for the still PNGs
    for k, st in enumerate(states):
        img = dual_view(st, target, show=show, within=within, frame=fixed,
                        route=(route if k == route_at else None))
        cap = (captions[k] if captions and k < len(captions)
               else notes[k] or "Initial state")
        egoview.caption(img, f"{k}/{len(states) - 1}  {cap}")
        keys.append((k, img))
        frames += [img] * hold

    out = egoview.animate(frames, out_path, fps=fps)

    # A few key stills next to the video: first, last, and the exposed/route state.
    out_path = Path(out)
    picks = {0, len(states) - 1}
    if route_at is not None:
        picks.add(route_at)
    for k, img in keys:
        if k in picks:
            cv2.imwrite(str(out_path.with_name(f"{out_path.stem}_step{k}.png")), img)
    return str(out)


def plan_views(final_scene, target, show=None, within=None, highlight=None,
               ego_frame=None, route=None) -> list[dict]:
    """Render the agent's PLAN (the Scene fork lineage) as one ego+map dual per state:
    the data behind the UI slideshow.

    Returns ``[{"note", "ego": BGR|None, "map": BGR}, …]`` ordered root→leaf, one entry
    per state (root + each move/pick step, captioned by that step's note). A read-only
    result (no actions committed) yields a single slide of the pointed-at object. The
    chosen ego frame is decoded ONCE and reused across states (HEVC seeks are slow); ego
    is None for a state where no frame sees the target.

    Args:
        final_scene: the agent's returned leaf Scene (its history() is the plan).
        target:      the pointed-at object (Entity or id) to centre the ego view on.
        highlight:   extra objects (Entities/ids) to outline alongside the target, e.g. every
                     object the answer names. ADDITIVE and optional: the target is always included,
                     so omitting it preserves the exact single-object behaviour.
        show/within: overlay/zoom forwarded to the renderers (auto-derived if None).
        ego_frame:   (walk, idx) to render the ego from, e.g. the frame the USER was viewing when
                     they asked. When None, falls back to the best real view of the target.
        route:       a Route (or its waypoints, or a raw list of points) RETURNED by the agent via
                     ``answer(route=...)``, e.g. for a "plan a route between X" query with no moves.
                     When given it is overlaid on every slide, projected onto the ego floor and drawn
                     on the map, since the route IS the answer. None = no route overlay.
    """
    target_id = target.id if hasattr(target, "id") else target
    root = final_scene._root
    steps = final_scene.history()

    # Objects to highlight: the target, any explicit `highlight` ids (e.g. every object the answer
    # names), and every object an action touched. `target` stays first (it centres the ego view).
    actor_ids = [target_id]
    for h in (highlight or []):
        hid = h.id if hasattr(h, "id") else h
        if hid not in actor_ids:
            actor_ids.append(hid)
    for ps in steps:
        if len(ps.action) >= 2 and isinstance(ps.action[1], str) and ps.action[1] not in actor_ids:
            actor_ids.append(ps.action[1])
    actors = [a for a in actor_ids if root.get(a) is not None]

    if steps:
        states = [("Initial state", root)] + [(ps.note, ps.scene) for ps in steps]
    else:
        # Read-only result (no actions committed): a single slide captioned by the object(s) shown.
        labels = [f"{a} ({root.get(a).cls})" for a in actors]
        if len(labels) > 1:
            caption = "Objects: " + ", ".join(labels)
        elif labels:
            caption = f"Pointed-at object: {labels[0]}"
        else:
            caption = str(target_id)
        states = [(caption, root)]

    shown = show if show is not None else (actors or [target_id])

    # Zoom the map to a readable square window around the work area, unless told otherwise.
    # Cover every actor across EVERY plan state (a relocated load's DESTINATION too, else a
    # moved object lands off-window and looks invisible). Min half-extent keeps it legible
    # when the actors start as one tight stack.
    if within is None and actors:
        states_objs = [st.get(a) for _, st in states for a in actors]
        within = _resolve_window(final_scene, [e for e in states_objs if e is not None],
                                 margin=6.0, _min_half=14.0)

    # Ego viewpoint: the user's OWN frame when given (grounds the plan on the frame they were looking
    # at when they asked), else the best real view of the target. Decode it once and overlay each
    # state onto a copy (HEVC seeks are slow); the map still carries any actor the ego does not frame.
    if ego_frame is not None:
        pick = (ego_frame[0], int(ego_frame[1]))
    else:
        fixed = _pick_frame(root, target_id)
        pick = (fixed[0], fixed[1]) if fixed else None
    frame = base = None
    if pick is not None:
        walk, idx = pick
        frame = (walk, idx)
        rgb = dataset.read_frame(root._raw.video_path(walk), idx)
        if rgb is not None:
            base = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    # A route RETURNED by the agent (answer(route=...)) is the ANSWER for a routing query, so overlay
    # it on every slide: crimson over a dark casing, projected onto the ego floor and drawn on the map.
    wp = _route_waypoints(route)
    T_cw = (root._raw.walks[frame[0]].T_cw(frame[1])
            if wp is not None and frame is not None else None)

    out: list[dict] = []
    for si, (note, st) in enumerate(states):
        # The INITIAL state highlights only the queried target (what the user pointed at); later states
        # highlight every actor the plan touches. Only when there IS a plan: a read-only single slide
        # keeps its object highlights.
        show_i = [target_id] if (si == 0 and steps) else shown
        ego = None
        if base is not None:
            try:
                ego = render_ego(st, target_id, show=show_i, frame=frame, base=base)
            except Exception:
                ego = None
        if ego is not None and wp is not None and T_cw is not None:
            egoview.draw_route(ego, wp, root._raw.camera.K, T_cw, color=_ROUTE_CASING_BGR, thickness=11)
            egoview.draw_route(ego, wp, root._raw.camera.K, T_cw, color=_ROUTE_CARRY_BGR, thickness=7)
        mp, mapping = render_map(st, within=within, show=show_i, camera=frame, return_mapping=True,
                                 min_px=(_PLAN_MAP_MIN_PX if wp is not None else None))
        if wp is not None:
            draw_map_route(mp, mapping, wp, color=_ROUTE_CARRY_BGR,
                           thickness=max(3, int(round(0.30 / mapping[2]))))
        out.append({"note": note, "ego": ego, "map": mp})
    return out


# ─────────────────────── chained-drive route overlay ──────────────────────────
#
# Draw a plan's chained vehicle DRIVE (Scene.plan_routes -> PlanRoutes) on the top-down
# map. The A* path is 8-connected (octile), so it STAIRCASES; we RDP-simplify then Chaikin-
# round each leg so it reads as a smooth drive instead of a grid walk. Legs get an approach
# (empty, to a load) vs carry (loaded) colour split; the vehicle is the AMR disk (a disk of
# radius width/2, no length or heading); start/drop markers annotate the journey.
# plan_route_views is a DROP-IN for plan_views (same {"note","ego","map"} slides) that reuses
# plan_views for the expensive ego decode + base maps and only overlays the drive.

_ROUTE_FADED_BGR = (150, 150, 150)    # legs from earlier steps (a dim grey trail)
_ROUTE_APPROACH_BGR = (219, 152, 52)  # empty approach leg (steel blue: driving TO a load)
_ROUTE_CARRY_BGR = (60, 76, 231)      # loaded carry leg (crimson: the load-bearing travel)
_ROUTE_CASING_BGR = (48, 48, 48)      # dark under-stroke below a route, for crisp contrast on any bg
_AMR_BGR = (0, 120, 255)              # the AMR vehicle disk (a solid orange disk; radius
                                       # width/2 IS the whole vehicle model)
_PLAN_MAP_MIN_PX = 480                 # supersample plan maps so a local work-area window stays crisp
_LEGEND_BG = (249, 249, 249)          # quiet light band under the map for the legend
_LEGEND_TEXT = (70, 70, 70)           # legend label ink (dark grey, readable but not loud)
_LEGEND_EDGE = (214, 214, 214)        # legend swatch outline + top divider


def _rdp(pts, eps):
    """Ramer-Douglas-Peucker simplify: drop waypoints within `eps` metres of the chord, so a
    long collinear/staircase run collapses to its endpoints. Recursive; returns an (M,2) array."""
    pts = np.asarray(pts, float)
    if len(pts) < 3:
        return pts
    start, end = pts[0], pts[-1]
    line = end - start
    L = float(np.hypot(line[0], line[1]))
    if L < 1e-9:
        d = np.hypot(*(pts - start).T)
    else:
        rel = pts - start                                # perpendicular distance to the chord via
        d = np.abs(line[0] * rel[:, 1] - line[1] * rel[:, 0]) / L   # the 2-D cross magnitude
    idx = int(np.argmax(d))
    if d[idx] > eps:
        left = _rdp(pts[:idx + 1], eps)
        right = _rdp(pts[idx + 1:], eps)
        return np.vstack([left[:-1], right])
    return np.vstack([start, end])


def _chaikin(pts, iters=3):
    """Chaikin corner-cutting: round each interior corner by replacing it with two points at
    1/4 and 3/4 of its neighbouring edges (endpoints kept). Turns an RDP polyline into a smooth
    curve. `iters` corner-cutting passes."""
    pts = np.asarray(pts, float)
    for _ in range(iters):
        if len(pts) < 3:
            break
        out = [pts[0]]
        for a, b in zip(pts[:-1], pts[1:]):
            out.append(0.75 * a + 0.25 * b)
            out.append(0.25 * a + 0.75 * b)
        out.append(pts[-1])
        pts = np.asarray(out)
    return pts


def _smooth_path(waypoints, res=None):
    """Smooth an octile A* path for DRAWING: RDP-collapse the staircase (within ~2 cells), then
    Chaikin-round the remaining corners, so an 8-connected path draws as a clean curve instead of
    stairsteps. `res` (map metres/pixel) sizes the RDP tolerance; without it a small default is
    used. Returns the waypoints unchanged if too short to smooth."""
    wp = np.asarray(waypoints, float).reshape(-1, 2)
    if len(wp) < 3:
        return wp
    eps = max(2.0 * res, 0.1) if res is not None else 0.1
    return _chaikin(_rdp(wp, eps), iters=3)


def _draw_start_marker(img, mapping, xy, width_m=None):
    """A HOLLOW ring marking the journey START (the AMR's ORIGINAL position), the same size as the AMR
    disk: on the first slide the filled AMR disk sits exactly inside it, so the origin reads as
    FILLED; once the AMR drives off, the ring stays behind, hollow, marking where it began. (Drop
    points get no glyph: the carry leg ends there and the moved load's footprint marks the spot.)"""
    from wsa import config
    res = mapping[2]
    r_m = (float(width_m) / 2.0) if width_m else config.ROBOT_RADIUS_M
    r_px = max(4, int(round(r_m / res)))
    thick = max(2, int(round(0.09 / res)))
    c = _map_xy_to_px(mapping, float(xy[0]), float(xy[1]))
    cv2.circle(img, c, r_px, (255, 255, 255), thick + 2, cv2.LINE_AA)     # white halo for contrast
    cv2.circle(img, c, r_px, _AMR_BGR, thick, cv2.LINE_AA)                # hollow AMR-coloured ring


def draw_map_route(img, mapping, waypoints, color=_ROUTE_CARRY_BGR, thickness=2, alpha=1.0,
                   casing=True):
    """Draw one leg's SMOOTHED polyline on a render_map image (in place). `mapping` is
    render_map(..., return_mapping=True)'s (wx0, wy0, res, H); `alpha` < 1 blends the line so an
    earlier step's leg reads as a faded trail. `casing` lays a dark under-stroke first so the coloured
    line stays crisp and readable over both the light floor and dark obstacles."""
    wp = _smooth_path(waypoints, mapping[2])
    if len(wp) < 2:
        return
    pts = np.array([_map_xy_to_px(mapping, x, y) for x, y in wp], np.int32)
    dst = img if alpha >= 1.0 else img.copy()
    if casing:
        cv2.polylines(dst, [pts], False, _ROUTE_CASING_BGR, thickness + max(2, thickness // 2),
                      cv2.LINE_AA)
    cv2.polylines(dst, [pts], False, color, thickness, cv2.LINE_AA)
    if alpha < 1.0:
        cv2.addWeighted(dst, alpha, img, 1.0 - alpha, 0, dst=img)


def _draw_amr(img, mapping, xy, width_m=None):
    """The AMR disk: a SOLID filled disk of radius width/2 (default config.ROBOT_RADIUS_M)
    plus a white contrast ring, at world `xy`. The disk IS the whole vehicle model, no
    length or heading."""
    from wsa import config
    res = mapping[2]
    r_m = (float(width_m) / 2.0) if width_m else config.ROBOT_RADIUS_M
    r_px = max(4, int(round(r_m / res)))
    c = _map_xy_to_px(mapping, float(xy[0]), float(xy[1]))
    cv2.circle(img, c, r_px, _AMR_BGR, -1, lineType=cv2.LINE_AA)
    cv2.circle(img, c, r_px, (255, 255, 255), 1, lineType=cv2.LINE_AA)


def _draw_ego_routes(ego, plan_routes, upto, K, T_cw):
    """Project the plan's drive up to step `upto` onto the ego FLOOR (via egoview.draw_route, which
    culls segments behind the camera): earlier steps as a faded grey trail, the current step bright
    with the approach-blue / carry-crimson split, each over a dark casing for contrast on the busy
    photo. One fixed camera frame, so only the portion of the drive within its view appears."""
    for leg in plan_routes.legs:
        if leg.step > upto or not len(leg.waypoints):
            continue
        if leg.step == upto:                              # the current step: bright, casing + colour
            color = _ROUTE_CARRY_BGR if leg.kind == "carry" else _ROUTE_APPROACH_BGR
            th = 7 if leg.kind == "carry" else 5
            egoview.draw_route(ego, leg.waypoints, K, T_cw, color=_ROUTE_CASING_BGR, thickness=th + 4)
            egoview.draw_route(ego, leg.waypoints, K, T_cw, color=color, thickness=th)
        else:                                             # an earlier step: faded grey trail
            egoview.draw_route(ego, leg.waypoints, K, T_cw, color=_ROUTE_FADED_BGR, thickness=5)
    return ego


def _square_bbox(x0, y0, x1, y1):
    """Pad a world bbox to a SQUARE (equal side lengths, same centre) so the rendered still keeps a
    constant aspect and never changes shape from one step to the next."""
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    h = max(x1 - x0, y1 - y0) / 2.0
    return (float(cx - h), float(cy - h), float(cx + h), float(cy + h))


def _plan_window(plan_routes, target_pt, margin=5.0, min_half=9.0):
    """ONE SQUARE world bbox framing the WHOLE plan at once: every leg's waypoints (the entire
    drive, so each moved load's start and drop are covered by the legs that reach them), the start,
    and the target, padded `margin` m (minimum half-extent `min_half`) and squared. Used for EVERY
    slide so the map stays STATIC across steps: the sequence reads as one held view of the work area
    rather than the camera jumping to reframe each step. None only if there is nothing at all to
    frame."""
    pts = [np.asarray(leg.waypoints, float).reshape(-1, 2)
           for leg in plan_routes.legs if len(leg.waypoints)]
    pts.append(np.asarray(plan_routes.start, float).reshape(1, 2))
    if target_pt is not None:
        pts.append(np.asarray(target_pt, float).reshape(1, 2))
    P = np.vstack(pts)
    lo, hi = P.min(0), P.max(0)
    c = (lo + hi) / 2.0
    half = np.maximum((hi - lo) / 2.0 + margin, min_half)
    return _square_bbox(float(c[0] - half[0]), float(c[1] - half[1]),
                        float(c[0] + half[0]), float(c[1] + half[1]))


def draw_plan_routes(img, mapping, plan_routes, upto=None, width_m=None):
    """Overlay a PlanRoutes drive onto a render_map image (in place), up to plan step `upto`.

    Legs of steps BEFORE `upto` are a dim grey trail; the leg(s) OF step `upto` are bright with
    an approach (blue) / carry (crimson) split by `leg.kind`; later steps are omitted. The AMR start
    gets a hollow ring (the AMR disk fills it on the first slide, then it stays as a hollow origin),
    and the AMR disk of radius width/2 marks where the vehicle stands after step `upto`. `upto` < 0 draws NO legs (the AMR parked
    at the start); `upto=None` draws every leg with the AMR at the final stop.

    `mapping` is render_map(..., return_mapping=True)'s (wx0, wy0, res, H). Returns it, for chaining.
    """
    last = len(plan_routes.cursors) - 1
    up = last if upto is None else upto
    res = mapping[2]                             # route widths in METRES, so they scale with supersampling
    carry_px = max(3, int(round(0.30 / res)))    # ~0.30 m lane for the loaded carry
    appr_px = max(2, int(round(0.20 / res)))     # ~0.20 m, slightly finer, for the empty approach
    for leg in plan_routes.legs:
        if leg.step > up or not len(leg.waypoints):
            continue
        if leg.step == up:                       # the current step: bright, approach/carry split
            color = _ROUTE_CARRY_BGR if leg.kind == "carry" else _ROUTE_APPROACH_BGR
            draw_map_route(img, mapping, leg.waypoints, color,
                           carry_px if leg.kind == "carry" else appr_px)
        else:                                    # an earlier step: faded grey trail (no casing)
            draw_map_route(img, mapping, leg.waypoints, _ROUTE_FADED_BGR, appr_px, alpha=0.5,
                           casing=False)

    _draw_start_marker(img, mapping, plan_routes.start, width_m=width_m)
    _draw_amr(img, mapping, plan_routes.cursor_at(up), width_m=width_m)
    return mapping


def _legend_strip(width, entries):
    """A compact legend band (BGR, `width` px wide) to vstack UNDER a map: one small swatch + short
    label per layer, in a quiet light strip so the MAP stays the focus. A `("line")` third element
    draws a cased route stroke; otherwise a filled square. Entries wrap into as many rows as needed.
    Sizes scale with `width` so it matches a supersampled map."""
    f = max(1.0, width / 540.0)
    fs = 0.42 * f
    sw = int(12 * f)                                       # swatch size
    pad = int(9 * f)
    cols = 4 if width >= 380 else 2
    rows = (len(entries) + cols - 1) // cols
    cell_w = (width - 2 * pad) // cols
    row_h = sw + int(12 * f)
    strip = np.full((pad + rows * row_h + pad, width, 3), _LEGEND_BG, np.uint8)
    cv2.line(strip, (0, 0), (width, 0), _LEGEND_EDGE, max(1, int(f)))   # divider from the map
    for i, entry in enumerate(entries):
        color, label = entry[0], entry[1]
        kind = entry[2] if len(entry) > 2 else "fill"     # "fill" square | "line" route | "disk" AMR
        r, c = divmod(i, cols)
        x = pad + c * cell_w
        cy = pad + r * row_h + row_h // 2
        if kind == "line":
            cv2.line(strip, (x, cy), (x + sw, cy), _ROUTE_CASING_BGR, max(3, int(4 * f)), cv2.LINE_AA)
            cv2.line(strip, (x, cy), (x + sw, cy), color, max(2, int(2 * f)), cv2.LINE_AA)
        elif kind == "disk":
            cv2.circle(strip, (x + sw // 2, cy), sw // 2, color, -1, cv2.LINE_AA)
            cv2.circle(strip, (x + sw // 2, cy), sw // 2, (255, 255, 255), 1, cv2.LINE_AA)
        elif kind == "ring":                              # hollow: the AMR's origin
            cv2.circle(strip, (x + sw // 2, cy), sw // 2, color, max(2, int(2 * f)), cv2.LINE_AA)
        else:
            cv2.rectangle(strip, (x, cy - sw // 2), (x + sw, cy + sw // 2), color, -1)
            cv2.rectangle(strip, (x, cy - sw // 2), (x + sw, cy + sw // 2), _LEGEND_EDGE, 1)
        cv2.putText(strip, label, (x + sw + int(6 * f), cy + int(4 * f)),
                    cv2.FONT_HERSHEY_SIMPLEX, fs, _LEGEND_TEXT, max(1, int(f)), cv2.LINE_AA)
    return strip


def _plan_legend_entries(scene):
    """The legend rows for a plan map: the object/floor layers plus the drive overlays actually
    drawn. Dock is listed only when the scene has one."""
    entries = [
        (_OCC_BGR, "Rack / pallet"),
        (_FREE_BGR, "Free space"),
        (_AISLE_BGR, "Aisle"),
        (_SHOW_BGR, "Target / moved"),
        (_AMR_BGR, "AMR", "disk"),
        (_AMR_BGR, "Start", "ring"),
        (_ROUTE_APPROACH_BGR, "Approach", "line"),
        (_ROUTE_CARRY_BGR, "Carry", "line"),
    ]
    if scene.regions("dock"):
        entries.append((_DOCK_BGR, "Dock"))
    return entries


def plan_route_views(final_scene, plan_routes, target, within=None, show=None,
                     width_m=None, highlight=None, ego_frame=None) -> list[dict]:
    """Per-state slides of a plan with its chained vehicle DRIVE overlaid: a DROP-IN for
    plan_views (same ``{"note", "ego": BGR|None, "map": BGR}`` slides, one per plan state,
    root->leaf) with two extra keys, ``"step"`` (the plan step, -1 for the root slide) and
    ``"action"``. ALL maps share ONE static square window covering the whole plan (via
    ``_plan_window``), so the view holds still across steps instead of the camera jumping to reframe
    each one. Each still shows the drive up to that state: earlier legs as a faded trail, the current
    step bright (approach blue / carry crimson), the start marker, and the AMR disk where the step
    ends. The same drive is projected onto the ego FLOOR too (approach/carry split, earlier faded),
    so the route reads in the camera view, not only the map (only its in-frame portion shows).

    The expensive ego decode (one fixed HEVC frame reused across states) and the per-state notes
    come from ``plan_views``; the maps are re-rendered here per step (the SCENE state and the drawn
    drive differ each step) into that one shared window, mirroring plan_views' highlighted-actor set
    + camera marker so the maps stay consistent.

    Args:
        final_scene: the agent's leaf Scene (its ``history()`` is the plan).
        plan_routes: the ``PlanRoutes`` from ``final_scene.plan_routes(...)``.
        target:      the pointed-at object (Entity or id) the ego view centres on.
        within:      an explicit map window applied to EVERY slide (default: one static window over
                     the whole plan).
        show/highlight: forwarded to ``plan_views`` and mirrored on the re-rendered maps.
        width_m:     vehicle width in metres; sizes the AMR disk (radius width/2).
        ego_frame:   (walk, idx) to ground the ego on, e.g. the frame the user was viewing; falls
                     back to the best target view. Forwarded to plan_views and used as the map camera
                     marker so the ego and the map viewpoint agree.
    """
    root = final_scene._root
    target_id = target.id if hasattr(target, "id") else target
    tgt = root.get(target_id)
    target_pt = (tgt.x, tgt.y) if tgt is not None else None
    steps = final_scene.history()

    # Reuse plan_views for the expensive ego decode (one fixed frame across states) + the notes.
    # ego_frame (the user's own frame, when given) flows through to plan_views for the ego decode;
    # each state's map is re-rendered below with its own per-step window.
    slides = plan_views(final_scene, target, show=show, within=within, highlight=highlight,
                        ego_frame=ego_frame)
    states = [root] + [ps.scene for ps in steps]

    # Mirror plan_views' map overlays so the re-rendered maps stay consistent: the same highlighted
    # actor set (target + highlight + every moved/picked id) and the same camera marker.
    actor_ids = [target_id]
    for h in (highlight or []):
        hid = h.id if hasattr(h, "id") else h
        if hid not in actor_ids:
            actor_ids.append(hid)
    for ps in steps:
        if len(ps.action) >= 2 and isinstance(ps.action[1], str) and ps.action[1] not in actor_ids:
            actor_ids.append(ps.action[1])
    actors = [a for a in actor_ids if root.get(a) is not None]
    shown = show if show is not None else (actors or [target_id])
    # Camera marker on the map: the user's own frame when given (matches the ego plan_views decoded),
    # else the best real view of the target.
    if ego_frame is not None:
        frame = (ego_frame[0], int(ego_frame[1]))
    else:
        fixed = _pick_frame(root, target_id)
        frame = (fixed[0], fixed[1]) if fixed else None

    legend_entries = _plan_legend_entries(root)
    win = within if within is not None else _plan_window(plan_routes, target_pt)   # ONE static frame
    # Camera transform for projecting the drive onto the ego floor (the frame the ego was decoded on).
    T_cw = (root._raw.walks[frame[0]].T_cw(int(frame[1]))
            if frame is not None and frame[0] is not None else None)
    cam_K = root._raw.camera.K
    out: list[dict] = []
    for i, slide in enumerate(slides):
        step = i - 1                             # slide 0 is the root world: nothing driven yet
        st = states[i] if i < len(states) else final_scene
        show_slide = [target_id] if step < 0 else shown   # initial state: highlight only the target
        mp, mapping = render_map(st, within=win, show=show_slide, camera=frame, return_mapping=True,
                                 min_px=_PLAN_MAP_MIN_PX)
        draw_plan_routes(mp, mapping, plan_routes, upto=step, width_m=width_m)
        mp = np.vstack([mp, _legend_strip(mp.shape[1], legend_entries)])   # compact key beneath
        ego = slide["ego"]                       # plan_views reuses ONE ego array: copy before drawing
        if ego is not None and T_cw is not None:
            ego = _draw_ego_routes(ego.copy(), plan_routes, step, cam_K, T_cw)
        out.append({"note": slide["note"], "ego": ego, "map": mp, "step": step,
                    "action": steps[step].action if 0 <= step < len(steps) else None})
    return out
