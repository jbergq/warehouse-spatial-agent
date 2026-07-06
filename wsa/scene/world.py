"""Central World model and spatial query API.

Imports: wsa.config, wsa.structs, wsa.dataset, wsa.costmap, wsa.structure, numpy.
One-way deps: does NOT import viewsearch, planner, agent.

World.__init__ path is fully usable with synthetic objects; no dataset required.
World.load is the real-data classmethod.
"""
from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Optional

from wsa import config, structs, dataset
import wsa.scene.attributes as attributes_mod
import wsa.scene.costmap as _costmap_mod
import wsa.scene.structure as structure
from wsa.scene.costmap import Costmap


def _load_attributes(scene_name: str, cache_dir: str = config.CACHE_DIR) -> dict:
    """Load the attribute index for *scene_name* from *cache_dir*.

    Returns the parsed dict on success, ``{}`` if the file is absent, and
    ``{}`` (silently) if the file is present but corrupt / unreadable.
    """
    attr_file = Path(cache_dir) / f"attributes_{scene_name}.json"
    if not attr_file.exists():
        return {}
    try:
        return json.loads(attr_file.read_text())
    except Exception:
        return {}  # corrupt file → proceed with empty index


class World:
    """Central world model.

    Attributes:
        objects  - list of all structs.Object in the scene.
        camera   - structs.Camera intrinsics.
        walks    - dict[walk_id, structs.Trajectory].
        bounds   - (x0, y0, x1, y1) floor extent in world metres.
        costmap  - Costmap built from objects.
        zones    - list[structs.Zone] (south / middle / north).
        aisles   - list[structs.Aisle].
        docks    - list[structs.Dock].
    """

    def __init__(
        self,
        objects: Sequence[structs.Object],
        camera: structs.Camera,
        walks: dict[str, structs.Trajectory],
        bounds: tuple,
        name: str = "synthetic",
        data_dir: str = config.DATA_DIR,
        attributes: Optional[dict] = None,
    ) -> None:
        self.objects: list[structs.Object] = list(objects)
        self.camera: structs.Camera = camera
        self.walks: dict[str, structs.Trajectory] = dict(walks)
        self.bounds: tuple = bounds
        self.name: str = name
        self.data_dir: str = data_dir
        self.attributes: dict[str, dict] = dict(attributes) if attributes is not None else {}
        # Read model over the raw attribute dict: parses both the nested
        # (per-attribute Observation) shape and the legacy flat shape.  The raw
        # self.attributes dict is also available for callers that read it directly.
        self.attr_index = attributes_mod.AttributeIndex(self.attributes)

        # Build derived spatial structure
        self.costmap: Costmap = _costmap_mod.build(self.objects, self.bounds)
        self.zones: list[structs.Zone] = structure.derive_zones(self.bounds)
        self.blocks: list[structs.Block] = structure.derive_blocks(
            self.objects, self.bounds, self.costmap
        )
        self.aisles: list[structs.Aisle] = structure.derive_aisles(
            self.objects, self.bounds, self.costmap, blocks=self.blocks
        )
        self.docks: list[structs.Dock] = structure.derive_docks(self.bounds, self.costmap)

    # -------------------------------------------------------------- class method

    @classmethod
    def load(
        cls,
        scene: str = config.DEFAULT_SCENE,
        walks: list[str] = config.DEFAULT_WALKS,
        data_dir: str = config.DATA_DIR,
    ) -> "World":
        """Load a World from dataset files.

        Args:
            scene:    Scene identifier (e.g. 'scene01').
            walks:    List of walkthrough ids to load trajectories for.
            data_dir: Root dataset directory.

        Returns:
            Fully constructed World.
        """
        if not walks:
            raise ValueError("walks must be non-empty")

        # Load scene graph from the first walk's paths (scene_graph is scene-level)
        paths = dataset.slice_paths(scene, walks[0], data_dir)
        sg = dataset.load_scene_graph(paths["scene_graph"])
        objects = dataset.load_objects(sg)
        bounds = dataset.floor_bounds(sg)

        # Load camera from the first walk
        camera = dataset.load_camera(paths["sensor"])

        # Load trajectory for each walk
        walk_trajs: dict[str, structs.Trajectory] = {}
        for walk_id in walks:
            p = dataset.slice_paths(scene, walk_id, data_dir)
            walk_trajs[walk_id] = dataset.load_trajectory(p["poses"])

        # Load attribute index if present
        attributes: dict[str, dict] = _load_attributes(scene)

        return cls(
            objects=objects,
            camera=camera,
            walks=walk_trajs,
            bounds=bounds,
            name=scene,
            data_dir=data_dir,
            attributes=attributes,
        )

    # ------------------------------------------------------------ video paths

    def video_path(self, walk: str) -> Path:
        """Return the video file path for the given walkthrough.

        Resolves via dataset.slice_paths using this scene's name and data_dir,
        so views can read frames from real data.  For synthetic scenes the
        returned path may not exist on disk; that is fine because callers (and
        tests) monkeypatch dataset.read_frame.
        """
        return dataset.slice_paths(self.name, walk, self.data_dir)["video"]

    def reachable_from(
        self,
        start_xy: tuple,
        objs: Optional[Sequence[structs.Object]] = None,
        costmap: Optional[Costmap] = None,
    ) -> list[structs.Object]:
        """Return objects reachable from start_xy via flood-fill over free cells.

        Flood fill: 8-connected BFS over free cells of costmap.grid starting from
        the cell nearest to start_xy.  An object is reachable iff the nearest free
        cell to its center is in the reachable set.

        Args:
            start_xy: (x, y) world start position.
            objs:     Candidate objects; defaults to all scene objects.
            costmap:  Connectivity costmap; defaults to this scene's costmap (a
                      wider-inflated costmap models a wider vehicle).

        Returns:
            Subset of objs that are reachable.
        """
        if objs is None:
            objs = self.objects

        cm = costmap if costmap is not None else self.costmap
        H, W = cm.shape

        # Reachability = membership in one 8-connected free component (== flood
        # fill).  components()/nearest_free() are single vectorised cv2 passes, so
        # this is O(H*W + objects): no per-object BFS even with a wide costmap.
        comp = cm.components()                       # (H, W) int32, 0 = obstacle
        nf = cm.nearest_free()                       # (H, W, 2) nearest free (r, c)

        def comp_at(x: float, y: float) -> int:
            r0, c0 = cm.to_grid(x, y)
            r0 = max(0, min(r0, H - 1))
            c0 = max(0, min(c0, W - 1))
            r, c = nf[r0, c0]                        # snap to nearest free cell
            return int(comp[r, c])

        start_lbl = comp_at(start_xy[0], start_xy[1])
        if start_lbl == 0:                           # grid fully occupied
            return []
        return [o for o in objs
                if comp_at(float(o.center[0]), float(o.center[1])) == start_lbl]

    def get(self, object_id: str) -> Optional[structs.Object]:
        """Return the object with the given id, or None if not found."""
        for o in self.objects:
            if o.id == object_id:
                return o
        return None

