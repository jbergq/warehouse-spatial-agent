"""Scene: a composable spatial-reasoning API over a 3D semantic warehouse map.

Grounded in real warehouse data. Designed to be driven from short scripts: the
agent writes plain Python against it. Covers 2D map reasoning, 3D metric
reasoning, and symbolic/relational reasoning, all by COMPOSITION, not a method per
question.

    from wsa.scene import Scene
    scene = Scene.load("scene01")              # any of scene01 .. scene15

The CORE (Scene / Selection / Entity / Region / Stack / Field / Graph, plus
objects() / regions(kind=) / with_attr / columns / near / route / free_space /
graph) is DOMAIN-NEUTRAL. The warehouse vocabulary (goods / docks / zones /
aisles / blocks / fragile / damaged / stacks / DEFAULT_GOODS) is a thin,
swappable PROFILE layered over that core.

CORE TYPES
    Scene      entry point + factory for queries + region/navigation access
    Selection  lazy, chainable, immutable query over entities (iterable; supports len())
    Entity     one object: 2D footprint + 3D box + class + attributes + relations
    Region     a named area (zone | aisle | block | dock): .center .contains() .distance_to() .objects()
    Stack      a vertical column of entities: .height .levels .members .base .top .zone
    Field      open floor as a raster mask (NOT a Selection): .area .fits(w,h) .place(w,h)
               .spots(w,h)  candidate fitting centres: RANK them yourself (nearest to X, in a
               zone, off the aisles); .clear_at(pt,w,h) .largest_open() .clearance(t)
               .components(min_area), from scene.free_space()
    Lane       a staging-LAYOUT calculator (value, not world state): cluster N units to relocate.
               scene.lane(units, pack="row"|"queue", gap=, reach=) -> Lane(.length .width .size .slots .pack)
               .place(field, near=, avoid=, heading=) -> [{unit, point, heading_deg}] (offload order) | None
               pack="row": spread, any-order pickable, wider · pack="queue": single-file, ordered, compact
    Graph      relation view over a Selection (nodes=entities, edges=a relation):
               .components() .neighbors(e) .edges() .isolated() .closest_pair()
               (directed "supports": .upstream(e) .downstream(e) .order(e)), from sel.graph(link=)

SCENE
    scene.objects(*classes)         Selection of ALL entities (incl. structural/overhead!)
    scene.goods(*classes)           inventory: no args = box/crate/pallet; goods("pallet")=pallets
    scene["obj_005183"]             Entity by id (raises KeyError if not found)
    scene.get("obj_005183")         Entity by id, or None if not found
    scene.region(name) / .zone(n) / .aisle(n) / .block(n) / .dock(n)
    scene.zones() / .aisles() / .blocks() / .docks()      list[Region]
    scene.stacks(*classes)          list[Stack]  GOODS piles (default box/crate/pallet): use for any
                                    question about "stacks" of goods (their height, count, members)
    scene.columns(*classes)         list[Stack]  vertical footprint-columns of ALL entities -- a
                                    structural x-ray that also bins WALLS/FLOOR/racks into "columns",
                                    so its heights are NOT goods-stack heights; prefer stacks()
    scene.route(start, goal, avoid=(), width=None)
        -> Route(.ok .length_m .waypoints .min_clearance() .regions_traversed(kind=None))
        # width=None uses the default AMR radius; set width (m) to plan for a wider vehicle.
    scene.free_space(within=None, clearance=0.0) -> Field
        # open floor as a raster Field; clearance (m) keeps cells that far from obstacles;
        # within (Region|name|bbox) restricts to that area. Use Field to place/measure floor.
    scene.line_of_sight(a, b) -> bool
        # True if the straight segment a→b crosses no occupied geometry (a/b's own
        # footprints are ignored, so it answers "blocked by OTHER geometry?").

SELECTION FILTERS (return a new Selection):
    .of_class(*c)  .in_(region|list)  .not_in_(region|list)  .near(target, dist)
    .reachable_from(dock, width=None)  .on_floor(tol=0.3)  .above(z)  .below(z)
    .between(a, b)  .with_attr(k, v)  .where(lambda e: ...)
        # derive the rest: tallest = max(sel, key=lambda e: e.height); taller-than =
        #   .where(lambda e: e.height > h)
        # between(a,b) = the gap-slab separating a & b (full corridor width; endpoints excluded;
        #   empty if they touch/overlap). Works block<->block and object<->aisle. NOTE: for
        #   non-adjacent a,b the slab may contain OTHER blocks; for loose goods in the open
        #   corridor compose  .between(a,b).not_in_(scene.blocks()).
SELECTION: pick one (return an Entity or None):
    .nearest_to(target)  .first()  .one()   # superlatives: max(sel, key=lambda e: e.volume)
SELECTION: order (return an ordered Selection):
    .sorted(key, desc=False)  .top(n, key=None, desc=True)
SELECTION TERMINALS:
    .all()  .ids()  .count()/len()  .exists()  .centroid()  .total_volume()  .bounds()
    .coverage_area() -> float   # m² of the UNION of footprints (total_volume SUMS; this de-dups overlap)
    .distances_to(target) -> np.ndarray         # 2D distance from each entity to target
    .group_by(key) -> {value: Selection}        # key = callable or attr name, e.g. "cls"
    .mode(key) -> value                         # most common key value (e.g. dominant class)
SELECTION: relation view:
    .graph(link="touching") -> Graph   # nodes = these entities; edges = a relation.
        # link: number d (undirected edge if 2D footprint gap <= d m), "touching"
        # (footprints overlap/abut), "supports" (DIRECTED u->v iff v rests on u), or
        # a callable (a,b)->bool. Pass a SMALL selection (e.g. one column / a zone).
SELECTION SET ALGEBRA:   a | b   a & b   a - b
    Selections are iterable, so native  max(...) / min(...) / sorted(...) / [e for e in ...]
    and comprehensions work directly.

ENTITY
    .id .cls .attrs               identity + raw attributes (dict or None)
    .center .xy .x .y .z          position (center is 3D np array; xy is 2D)
    .height .top .bottom .volume  3D metrics
    .footprint                    (x0, y0, x1, y1) axis-aligned 2D box
    .heading .heading_deg         yaw of principal horizontal axis (up = Z)
    .length .width                longer / shorter footprint side (metres)
    .aligned_with(other, tol_deg=15)   parallel headings, modulo 90°
    .zone .aisle .block           Region the entity sits in (or None)
    .distance_to(t) .near(t, d) .direction_to(t)
    .above(o) .below(o) .on_top_of(o) .overlaps(o)        relations to another Entity
    .fits_at(point, clearance=0)  collision precheck for move()/place() (no overlap there?)
    .column_above() / .stacked_below() -> Selection    the footprint column above / beneath it (positional)
    .neighbors(d, *classes) -> Selection                  other entities within d
    .nearest(kind) -> Region                              nearest 'aisle'|'zone'|'block'|'dock'
    .stack() -> Stack
  PALLET (unit load = pallet + its cargo; the two move together):
    .load() -> Selection            the goods packed on it (its cargo; move/pick carry these)
    .stack_above() -> Selection    the pallet-units RESTING on top (RELOCATE top-down to retrieve it; EMPTY if racked)
    .support() -> 'floor'|'stacked'|'racked'|'uncertain'   how it's held up; branch before retrieving
    .pick_sides() -> [{point,dir}]       the 2 short face centres + outward normals (geometry only)
    .pick_approaches(clearance=1) -> [{point,dir,clearance}]   short-side approaches, most-open first
    # pickable as a unit iff stack_above() is empty AND a short side clears your vehicle

REGION
    .name .kind .bbox .center .area .volume .width .depth     # volume = area x ceiling height
    .contains(target) -> bool    .distance_to(target) -> float  (to nearest edge; 0 if inside)
    .objects(*classes) -> Selection (entities inside)

TARGETS: wherever a "target"/"region" arg appears you may pass:
    an Entity, a Region, a Selection (its centroid), a Stack, an (x, y) point,
    or a string NAME of a region/dock (e.g. "north", "aisle_3", "dock_2").

DISTANCES: all distances are 2D (floor-plane, metres). Distance to a REGION is measured to
    its nearest edge (0 if inside), so `goods.near("aisle_2", 2)` correctly means "within 2 m
    of the aisle" even for long aisles. nearest_to / near / distances_to all
    honour this. (Use .z / .height / .top / .bottom / .volume for the 3rd dimension.)

NAV: `scene.route(start, goal, avoid=(), width=None) -> Route`. The Route proxies
    `.ok .length_m .waypoints` and adds `.min_clearance()` (m to nearest obstacle along the
    path) and `.regions_traversed(kind=None)` (ordered regions the path crosses). Pass
    `width` (vehicle width, m) on route()/reachable_from() to plan for a wider vehicle.
    `.reachable_from(dock)` keeps entities on the dock's connected free-space component
    (floor connectivity). It is usually identical across docks unless an area is walled off;
    to compare/rank docks, use route length, not reachability.

TEMPORAL: Scenes are IMMUTABLE and FORKABLE; an action returns a NEW Scene one
    timestep forward, and the entire read API above reflects the new world state:
        s2 = scene.move(obj, to, note="why")  # obj + its LOAD relocated; `to` = Entity
                                    #   (stack on top) or a point/region/… (floor). `note`
                                    #   = a one-line rationale stored in the Plan (history).
        s2 = scene.place(obj, to, note=)  # alias of move (reads better for spot targets)
        s2 = scene.pick(obj, note=) # obj + its load removed: gone from goods(), frees floor
        scene.diff(s2)              # -> [{"id","from","to"} | {"id","removed"} |
                                    #     {"id","restored"}], the cross-step comparison
    move/pick carry the object AND everything resting on it (its load) as a rigid group,
    since you can't slide a buried item out from under its pile; to free a target, move
    the loads ABOVE it elsewhere first (top-down), then pick it.
    RULES: each Scene is ONE timestep; operate WITHIN one scene; to compare
    ACROSS steps use scene.diff(); mixing selections from two scenes (a | b) raises.
    A target Entity from an earlier step REBINDS BY ID to the queried scene, so
    s2.route(dock, e_from_s0) uses e's CURRENT position (or raises if it was picked).
    scene.history() -> [PlanStep(action, note, scene), ...] root→self: the PLAN that
    produced this scene (one entry per move/pick step + its rationale note; the leaf
    scene IS the plan). Return your plan to the caller with answer(text, scene=s).
    scene.plan_routes(start=None, width=None) -> PlanRoutes: the picking vehicle's
    CHAINED drive across the whole plan (one circular cursor, via route()); pure read.
        .total_length_m (inf if any leg unreachable)  .drivable_length_m  .ok
        .blocked() (legs that don't route)  .self_blocked() (unreachable OR big-detour
        legs: a unit staged on the path to a later load, or a restore looping an aisle)
    scene.plan_collisions() -> [(step, moved_id, other_id_or_aisle_id), ...]: per-step
    audit of the plan's PLACEMENTS; reports every object your plan moved that physically
    interpenetrates something it didn't touch (footprint + height overlap) AND every
    object it left inside an aisle, even transiently while staging (reported against the
    corridor's id). Deliberate stacking is clean; a unit's overhanging CARGO clipping a
    neighbour, or dipping into a corridor, is not. Pure read.
    Use both in your draft→simulate→evaluate loop: prefer the plan with the SHORTER
    total_length_m, an EMPTY self_blocked(), and an EMPTY plan_collisions(); nudge an
    offending drop to clear floor (fits_at/spots) or reorder staging/restores to fix a
    self-block instead of committing the first draft.
"""
from __future__ import annotations

import copy
from collections import namedtuple
from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable, Iterator

import numpy as np

from wsa import config

if TYPE_CHECKING:
    from wsa.scene.field import Field
    from wsa.scene.planroutes import PlanRoutes

#: One committed step of a Plan (the Scene fork lineage): the structured ``action``
#: (e.g. ``("move", id, (x, y))`` | ``("pick", id)``), a human-readable ``note`` (the
#: rationale, agent-supplied or auto-derived), and the resulting ``scene`` state.
#: ``scene.history()`` returns ``list[PlanStep]`` (root→self); the leaf scene IS the Plan.
PlanStep = namedtuple("PlanStep", ["action", "note", "scene"])


class _Probe:
    """Minimal {id, center} object for World.reachable_from (which reads only
    those two fields). Lets a fork probe reachability at CURRENT centres without
    materialising a full structs.Object."""
    __slots__ = ("id", "center")

    def __init__(self, oid, xy):
        self.id = oid
        self.center = xy


# ───────────────────────────────────────────────────────────────── Entity ────
class Entity:
    __slots__ = ("_s", "i", "id", "cls", "_c", "_h", "_q", "attrs")

    def __init__(self, scene, i, oid, cls, center, half, attrs, quat=None):
        self._s = scene
        self.i = i
        self.id = oid
        self.cls = cls
        self._c = center          # np.array (3,)
        self._h = half            # np.array (3,) half-sizes
        self._q = quat            # np.array (4,) Hamilton wxyz | None
        self.attrs = attrs        # dict | None

    # geometry ---------------------------------------------------------------
    @property
    def center(self): return self._c
    @property
    def xy(self): return self._c[:2]
    @property
    def x(self): return float(self._c[0])
    @property
    def y(self): return float(self._c[1])
    @property
    def z(self): return float(self._c[2])
    @property
    def height(self): return float(2 * self._h[2])
    @property
    def top(self): return float(self._c[2] + self._h[2])
    @property
    def bottom(self): return float(self._c[2] - self._h[2])
    @property
    def volume(self): return float(8 * self._h[0] * self._h[1] * self._h[2])
    @property
    def footprint(self):
        return (self.x - float(self._h[0]), self.y - float(self._h[1]),
                self.x + float(self._h[0]), self.y + float(self._h[1]))

    # pose (up axis = Z) -----------------------------------------------------
    @property
    def heading(self):
        """Yaw (rad) of the box's principal horizontal axis; 0 if no quaternion."""
        if self._q is None:
            return 0.0
        from wsa import geometry
        R = geometry.quat_to_R(self._q)
        return float(np.arctan2(R[1, 0], R[0, 0]))
    @property
    def heading_deg(self): return float(np.degrees(self.heading))
    @property
    def length(self): return float(2 * max(self._h[0], self._h[1]))   # longer side
    @property
    def width(self): return float(2 * min(self._h[0], self._h[1]))    # shorter side
    def aligned_with(self, other, tol_deg=15.0):
        """True if headings are parallel within tol, modulo 90° (rectangles are
        90°-symmetric)."""
        d = (self.heading_deg - other.heading_deg) % 90.0
        return min(d, 90.0 - d) <= tol_deg

    # attributes -------------------------------------------------------------
    # NOTE: condition/labels (fragile, damaged, hazard, contents) are VISUAL and are NOT
    # pre-populated; read them on demand from the image (see()). `with_attr` + the
    # coverage-aware attr_index remain for any REAL metadata a scene actually carries.
    def _attr(self, k):
        if not self.attrs:
            return None
        v = self.attrs.get(k)
        return v.get("value") if isinstance(v, dict) else v   # nested Observation or legacy scalar

    # relations --------------------------------------------------------------
    def distance_to(self, t): return float(self._s._dists(self.xy, t)[0])  # 2D floor-plane
    def near(self, t, d): return self.distance_to(t) <= d
    def direction_to(self, t):
        v = self._s._point(t) - self.xy
        n = float(np.linalg.norm(v))
        return v / n if n else v
    def overlaps(self, o, tol=0.0):
        ax0, ay0, ax1, ay1 = self.footprint
        bx0, by0, bx1, by1 = o.footprint
        return ax0 - tol < bx1 and bx0 - tol < ax1 and ay0 - tol < by1 and by0 - tol < ay1
    def above(self, o, tol=0.1): return self.overlaps(o) and self.bottom >= o.top - tol
    def below(self, o, tol=0.1): return o.above(self, tol)
    def on_top_of(self, o, tol=0.3):
        return self.overlaps(o) and abs(self.bottom - o.top) <= tol

    def fits_at(self, point, clearance: float = 0.0, heading=None) -> bool:
        """Would this entity's footprint, CENTRED at `point`, sit on clear floor (no
        collision, `clearance` m to spare)? The precondition move()/place() do NOT
        check; use it before dropping a load so you don't overlap goods or block an
        aisle. Uses this scene's CURRENT free space, so the object's own present
        footprint counts as occupied (check a spot AWAY from where it stands).

        `heading` (degrees | Entity | 2-vector): check the footprint ROTATED to that
        heading, via the axis-aligned bounding box of the turned rectangle at THAT
        orientation only (no 90° transpose): EXACT at 0/90° and CONSERVATIVE (the bbox
        is over-large, so it may reject a tight fit but never falsely accept) for other
        angles. Pair it with move(point, heading=…) and confirm re-pickability via
        pick_approaches (which is itself orientation-aware)."""
        field = self._s.free_space(clearance=clearance)
        if heading is None:
            return field.clear_at(point, self.width, self.length)
        th = _heading_to_rad(heading)
        L, W = self.length, self.width
        w_bb = abs(L * np.cos(th)) + abs(W * np.sin(th))
        h_bb = abs(L * np.sin(th)) + abs(W * np.cos(th))
        return field.clear_at(point, w_bb, h_bb, both=False)

    # context ----------------------------------------------------------------
    @property
    def zone(self): return self._s._region_of(self, "zone")
    @property
    def aisle(self): return self._s._region_of(self, "aisle")
    @property
    def block(self): return self._s._region_of(self, "block")
    def neighbors(self, d, *classes) -> "Selection":
        sel = self._s.objects(*classes) if classes else self._s.objects()
        return sel.near(self, d).where(lambda e: e.id != self.id)
    def stack(self) -> "Stack": return self._s._stack_of(self)
    def _column_slice(self, above: bool, tol: float) -> "Selection":
        """Vectorized footprint-column query: the goods whose footprint overlaps this
        entity's and whose height slab sits above its top (above=True) or below its
        bottom. One numpy pass instead of a per-entity filter, so bulk sweeps
        (a column query per candidate over thousands) stay cheap."""
        sel = self._s.goods()
        c = self._s._centers[sel.idx]
        h = self._s._halfs[sel.idx]
        fx0, fy0, fx1, fy1 = self.footprint
        m = ((c[:, 0] - h[:, 0] < fx1) & (fx0 < c[:, 0] + h[:, 0])
             & (c[:, 1] - h[:, 1] < fy1) & (fy0 < c[:, 1] + h[:, 1]))
        if above:
            m &= (c[:, 2] - h[:, 2]) >= self.top - tol
        else:
            m &= (c[:, 2] + h[:, 2]) <= self.bottom + tol
        m &= sel.idx != self.i
        return Selection(self._s, sel.idx[m])

    def column_above(self, tol=0.1) -> "Selection":
        """EVERYTHING in the footprint column above this one: every good whose footprint overlaps it
        and sits above its top face (class-agnostic), regardless of what supports it (rack shelves
        included). This is what move()/pick() carry. POSITIONAL, not the retrieval stack: for a PALLET
        use stack_above() (the pallet-units actually RESTING on it) and load() (its own cargo)."""
        return self._column_slice(above=True, tol=tol)

    def stacked_below(self, tol=0.1) -> "Selection":
        """Items beneath this one in the same footprint column."""
        return self._column_slice(above=False, tol=tol)
    def nearest(self, kind):
        """Nearest Region of a kind ('aisle'|'zone'|'block'|'dock') by edge distance."""
        return min(self._s.regions(kind),
                   key=lambda r: r.distance_to(self), default=None)

    def __repr__(self): return f"<{self.cls} {self.id} @({self.x:.1f},{self.y:.1f},{self.z:.1f})>"


# ─────────────────────────────────────── warehouse-profile registry (empty in core) ─
#: Populated by a domain profile module (e.g. wsa.scene.warehouse, at import time) with
#: {class_name: EntitySubclass}. The core stays unaware of any profile; it only reads
#: this registry via the factory below, so a fork still yields the profile's subclasses
#: once the profile module has been imported anywhere in the process.
_WAREHOUSE_TYPES: dict = {}


def _entity(scene, i, oid, cls, c, h, attrs, q):
    """Factory: warehouse-profile subclass for known classes, else core Entity.
    Used wherever an Entity is constructed (Scene.__init__ and Scene._fork) so
    forked scenes also yield Pallets."""
    return _WAREHOUSE_TYPES.get(cls, Entity)(scene, i, oid, cls, c, h, attrs, q)


# ──────────────────────────────────────────────────────────────── Region ─────
class Region:
    __slots__ = ("_s", "name", "kind", "bbox", "center")

    def __init__(self, scene, name, kind, bbox, center):
        self._s = scene
        self.name = name
        self.kind = kind
        self.bbox = bbox          # (x0,y0,x1,y1)
        self.center = np.asarray(center, float)   # (2,)

    @property
    def width(self): return self.bbox[2] - self.bbox[0]
    @property
    def depth(self): return self.bbox[3] - self.bbox[1]
    @property
    def area(self): return max(0.0, self.width) * max(0.0, self.depth)
    @property
    def volume(self): return self.area * self._s.height

    def contains(self, t) -> bool:
        x, y = self._s._point(t)
        x0, y0, x1, y1 = self.bbox
        return x0 <= x <= x1 and y0 <= y <= y1

    def distance_to(self, t) -> float:
        """2D distance from target t to this region's nearest edge (0 if inside)."""
        return float(self._s._dists(self._s._point(t), self)[0])

    def objects(self, *classes) -> "Selection":
        return self._s.objects(*classes).in_(self)

    def __repr__(self): return f"<{self.kind} {self.name}>"


# ───────────────────────────────────────────────────────────────── Stack ─────
class Stack:
    __slots__ = ("_s", "_idx", "_cell")

    def __init__(self, scene, idx, cell):
        self._s = scene
        self._idx = sorted(idx, key=lambda i: scene._centers[i, 2])  # bottom→top
        self._cell = cell

    @property
    def members(self) -> "Selection": return Selection(self._s, self._idx)
    @property
    def levels(self) -> int: return len(self._idx)
    @property
    def base(self) -> Entity: return self._s._ents[self._idx[0]]
    @property
    def top(self) -> Entity: return self._s._ents[self._idx[-1]]
    @property
    def height(self) -> float: return self.top.top - self.base.bottom
    @property
    def center(self): return self._s._centers[self._idx, :2].mean(0)
    @property
    def zone(self): return self.base.zone

    def __len__(self): return len(self._idx)
    def __repr__(self): return f"<Stack n={self.levels} h={self.height:.1f}m base={self.base.id}>"


# ───────────────────────────────────────────────────────────── Selection ─────
class Selection:
    __slots__ = ("_s", "idx")

    def __init__(self, scene, idx):
        self._s = scene
        self.idx = np.asarray(list(idx), dtype=int)

    def _new(self, idx): return Selection(self._s, idx)
    def _ent(self, i): return self._s._ents[int(i)]

    # iteration / terminals --------------------------------------------------
    def __iter__(self) -> Iterator[Entity]:
        return (self._s._ents[int(i)] for i in self.idx)
    def __len__(self): return int(self.idx.size)
    def __getitem__(self, k):
        """Sequence-style access: ``sel[0]`` / ``sel[-1]`` -> the Entity; a slice ``sel[:6]`` ->
        a Selection (a sub-selection, so it stays chainable + iterable). Mirrors list/numpy
        slicing, so the natural ``for e in sel[:6]`` works."""
        if isinstance(k, slice):
            return self._new(self.idx[k])
        return self._ent(self.idx[k])
    def count(self): return int(self.idx.size)
    def exists(self): return self.idx.size > 0
    def all(self): return [self._ent(i) for i in self.idx]
    def ids(self): return [self._ent(i).id for i in self.idx]
    def first(self): return self._ent(self.idx[0]) if self.idx.size else None
    def one(self):
        if self.idx.size != 1:
            raise ValueError(f"expected exactly 1 entity, got {self.idx.size}")
        return self._ent(self.idx[0])

    # filters ----------------------------------------------------------------
    def of_class(self, *classes):
        cs = set(classes)
        return self._new([i for i in self.idx if self._s._cls[i] in cs])
    def where(self, pred: Callable[[Entity], bool]):
        return self._new([i for i in self.idx if pred(self._ent(i))])
    def in_(self, region):
        """Keep entities inside `region`: a Region/name, or a LIST of them (inside ANY)."""
        rs = region if isinstance(region, (list, tuple, set)) else [region]
        rs = [self._s._as_region(r) for r in rs]
        return self._new([i for i in self.idx
                          if any(r.contains(self._ent(i)) for r in rs)])
    def not_in_(self, region):
        """Keep entities NOT inside `region` (or not inside ANY in a list)."""
        return self - self.in_(region)
    def near(self, target, dist):
        if not self.idx.size:
            return self
        d = self._s._dists(self._s._centers[self.idx, :2], target)
        return self._new(self.idx[d <= dist])
    def on_floor(self, tol=0.3): return self.where(lambda e: e.bottom <= tol)
    def above(self, z): return self.where(lambda e: e.bottom >= z)
    def below(self, z): return self.where(lambda e: e.top <= z)
    def with_attr(self, k, v): return self.where(lambda e: e._attr(k) == v)
    def between(self, a, b, margin=0.0):
        """Entities in the rectangular GAP that separates targets a and b: the
        slab between their bounding boxes, spanning the full width of their overlap
        on the cross axis. Endpoints are excluded by construction (it is the gap,
        not the things). Returns empty if a and b are not separated (touching/
        overlapping). `margin` expands the slab on all sides."""
        A, B = self._s._bbox_of(a), self._s._bbox_of(b)
        gx = max(B[0] - A[2], A[0] - B[2])   # x-gap  (>0 only if separated on x)
        gy = max(B[1] - A[3], A[1] - B[3])   # y-gap
        if gx <= 0 and gy <= 0:
            return self._new([])
        if gx >= gy:                          # separated on x → corridor spans y-overlap
            sx0, sx1 = (A[2], B[0]) if (B[0] - A[2] >= A[0] - B[2]) else (B[2], A[0])
            sy0, sy1 = max(A[1], B[1]), min(A[3], B[3])
            if sy0 > sy1:
                sy0, sy1 = min(A[1], B[1]), max(A[3], B[3])
        else:                                 # separated on y
            sy0, sy1 = (A[3], B[1]) if (B[1] - A[3] >= A[1] - B[3]) else (B[3], A[1])
            sx0, sx1 = max(A[0], B[0]), min(A[2], B[2])
            if sx0 > sx1:
                sx0, sx1 = min(A[0], B[0]), max(A[2], B[2])
        sx0, sx1 = sx0 - margin, sx1 + margin
        sy0, sy1 = sy0 - margin, sy1 + margin
        return self.where(lambda e: sx0 <= e.x <= sx1 and sy0 <= e.y <= sy1)
    def group_by(self, key):
        """Partition into {key(entity): Selection}. `key` is a callable or an
        Entity attribute name (e.g. "cls"). Pairs with native max/sorted over items."""
        f = key if callable(key) else (lambda e: getattr(e, key))
        groups: dict = {}
        for i in self.idx:
            groups.setdefault(f(self._ent(i)), []).append(int(i))
        return {k: self._new(v) for k, v in groups.items()}
    def mode(self, key):
        """Most common value of `key` (callable or attr name) among entities; None if empty."""
        g = self.group_by(key)
        return max(g, key=lambda k: g[k].count()) if g else None
    def reachable_from(self, dock, width=None):
        """Keep entities on the dock's connected free-space component. width=None
        uses the default robot radius; width sets a vehicle width (component on the
        costmap inflated at width/2)."""
        if not self.idx.size:
            return self
        keep = self._s._reachable_ids(dock, [int(i) for i in self.idx], width)
        return self._new([i for i in self.idx if self._s._ents[int(i)].id in keep])

    # pick one ---------------------------------------------------------------
    def nearest_to(self, target):
        if not self.idx.size:
            return None
        d = self._s._dists(self._s._centers[self.idx, :2], target)
        return self._ent(self.idx[int(np.argmin(d))])
    def distances_to(self, target):
        """np.ndarray of 2D distances from each entity to target (region-edge aware)."""
        return self._s._dists(self._s._centers[self.idx, :2], target)

    # order ------------------------------------------------------------------
    def sorted(self, key, desc=False):
        order = sorted(self.idx, key=lambda i: key(self._ent(i)), reverse=desc)
        return self._new(order)
    def top(self, n, key=None, desc=True):
        s = self.sorted(key, desc=desc) if key else self
        return s._new(s.idx[:n])

    # aggregates -------------------------------------------------------------
    def centroid(self):
        return (self._s._centers[self.idx, :2].mean(0) if self.idx.size
                else np.array([0.0, 0.0]))
    def total_volume(self): return float(sum(e.volume for e in self))
    def coverage_area(self) -> float:
        """m² of the UNION of the selection's axis-aligned footprints (overlaps
        counted once). Contrast total_volume(), which SUMS, so coverage_area()
        is the right floor-area metric when footprints overlap or stack."""
        cm = self._s._costmap
        H, W = cm.shape
        mask = np.zeros((H, W), bool)
        for i in self.idx:
            x0, y0, x1, y1 = self._ent(i).footprint
            r0, c0 = cm.to_grid(x0, y0)
            r1, c1 = cm.to_grid(x1, y1)
            mask[max(0, r0):r1 + 1, max(0, c0):c1 + 1] = True
        return float(mask.sum()) * cm.res ** 2
    def bounds(self):
        if not self.idx.size:
            return None
        C = self._s._centers[self.idx]
        H = self._s._halfs[self.idx]
        lo = (C - H).min(0)
        hi = (C + H).max(0)
        return (float(lo[0]), float(lo[1]), float(hi[0]), float(hi[1]))

    # relation view ----------------------------------------------------------
    def graph(self, link="touching"):
        """Graph view over these entities (nodes) under a relation (edges).
        link: a number d (undirected edge if 2D footprint gap <= d m), "touching"
        (footprints overlap/abut), "supports" (DIRECTED u->v iff v.on_top_of(u)),
        or a callable (a,b)->bool. See wsa.scene.graph.Graph."""
        from wsa.scene.graph import Graph
        return Graph(self, link)

    # set algebra ------------------------------------------------------------
    def _same_scene(self, o):
        if self._s is not o._s:
            raise ValueError(
                f"selections are from different timesteps (step {self._s._step} "
                f"vs {o._s._step}); operate within one scene or use scene.diff()")
    def __or__(self, o):
        self._same_scene(o)
        return self._new(np.union1d(self.idx, o.idx))
    def __and__(self, o):
        self._same_scene(o)
        return self._new(np.intersect1d(self.idx, o.idx))
    def __sub__(self, o):
        self._same_scene(o)
        return self._new(np.setdiff1d(self.idx, o.idx))

    def __repr__(self):
        n = int(self.idx.size)
        if n == 0:
            return "<Selection n=0>"
        head = ", ".join(self.ids()[:3]) + (", …" if n > 3 else "")
        return f"<Selection n={n}: {head}>"


# ────────────────────────────────────────────────────────────────── Route ────
class Route:
    """Thin spatial wrapper over the planner's Route. Proxies .ok/.length_m/
    .waypoints (so existing callers are unaffected) and adds path analytics."""
    __slots__ = ("_s", "_r", "_cm")

    def __init__(self, scene, raw, costmap):
        self._s = scene
        self._r = raw            # structs.Route
        self._cm = costmap

    @property
    def ok(self): return self._r.ok
    @property
    def length_m(self):
        # An unreachable/failed route has INFINITE length, not 0.0, so ranking targets
        # by route length (min/sort) rejects the unreachable one instead of treating it
        # as the nearest (0 m). Always check .ok for a yes/no; length is for comparison.
        return self._r.length_m if self._r.ok else float("inf")
    @property
    def waypoints(self): return self._r.waypoints
    @property
    def goal_pose(self): return self._r.goal_pose

    def min_clearance(self) -> float:
        """Min over waypoints of metres-to-nearest-obstacle (uninflated). 0.0 if empty."""
        if not len(self._r.waypoints):
            return 0.0
        df = self._cm.distance_field()
        H, W = self._cm.shape
        vals = []
        for x, y in self._r.waypoints:
            row, col = self._cm.to_grid(float(x), float(y))
            if 0 <= row < H and 0 <= col < W:
                vals.append(float(df[row, col]))
        return min(vals) if vals else 0.0

    def regions_traversed(self, kind=None) -> list:
        """Ordered, de-duplicated Regions whose .contains() a waypoint along the
        path. `kind` filters zone|aisle|block|dock."""
        out, seen = [], set()
        for x, y in self._r.waypoints:
            for r in self._s.regions(kind):
                if r.name not in seen and r.contains((float(x), float(y))):
                    seen.add(r.name)
                    out.append(r)
        return out

    def __repr__(self):
        return f"<Route ok={self.ok} {self.length_m:.1f}m n={len(self.waypoints)}>"


def _heading_to_rad(heading) -> float:
    """Resolve a heading spec to a world yaw in RADIANS.
    Accepts: a number (DEGREES), an Entity (copy its .heading), or a 2-vector direction."""
    if isinstance(heading, Entity):
        return float(heading.heading)
    arr = np.asarray(heading, float)
    if arr.ndim == 1 and arr.size == 2:          # a (dx, dy) direction
        return float(np.arctan2(arr[1], arr[0]))
    return float(np.radians(float(heading)))     # a scalar (or 0-d array) in degrees


@dataclass(frozen=True)
class Amr:
    """The querying vehicle a plan is about: where it is, how wide it is, what it sees.

    A lightweight value the Scene carries. It is NOT a geometry entity (never in _ents/_centers,
    never an obstacle, never in objects()/goods()/free_space). Its position is FIXED; its drive
    across a plan is DERIVED by plan_routes (the cursor sequence), never stored per fork.
    """
    pos: tuple                       # 2D floor position (x, y): the routing origin
    width: float                     # vehicle width; the routing disk has radius width/2
    view: object = None              # onboard camera as a View ("what it sees now"), or None

    @property
    def radius(self) -> float:
        return self.width / 2.0

    @property
    def xy(self) -> tuple:
        """Alias for ``pos``, mirroring ``Entity.xy`` so ``scene.amr.xy`` reads a position the
        same way an entity does."""
        return self.pos


# ───────────────────────────────────────────────────────────────── Scene ─────
class Scene:
    def __init__(self, raw, name=None):
        self._raw = raw
        self.name = name
        # Temporal layer: this is the root (step 0); forks share _raw/_root by ref.
        self._root = self
        self._step = 0
        self._parent = None                      # fork lineage: root has no parent
        self._action = None                      # the action that produced this scene
        self._note = None                        # human-readable rationale for that action
        self._amr = None                         # the querying AMR (set by starting_at), fork-carried
        self._terminal = None                    # the picked id once pick() runs; a pick is terminal
        self._removed: frozenset = frozenset()   # object indices removed (picked)
        self.__dict__["_cm"] = raw.costmap        # root costmap is pre-built (eager)
        ents, centers, halfs, clss, quats = [], [], [], [], []
        attrs = getattr(raw, "attributes", {}) or {}
        for i, o in enumerate(raw.objects):
            c = np.asarray(o.center, float)
            h = np.asarray(o.obb.half_sizes, float)
            q = np.asarray(o.obb.quat, float)
            e = _entity(self, i, o.id, o.cls, c, h, attrs.get(o.id), q)
            ents.append(e)
            centers.append(c)
            halfs.append(h)
            clss.append(o.cls)
            quats.append(q)
        self._ents = ents
        self._centers = np.array(centers) if centers else np.zeros((0, 3))
        self._halfs = np.array(halfs) if halfs else np.zeros((0, 3))
        self._cls = np.array(clss, dtype=object)
        self._quats = quats                          # per-object orientation (wxyz | None), forkable
        self._ids = [o.id for o in raw.objects]
        self._by_id = {e.id: e for e in ents}
        self.height = float((self._centers[:, 2] + self._halfs[:, 2]).max()) if ents else 0.0
        # regions: zones by name, aisles/blocks by id, docks as point regions.
        self._regions: dict[str, Region] = {}

        def _center(bb):
            return ((bb[0] + bb[2]) / 2, (bb[1] + bb[3]) / 2)
        for z in raw.zones:
            self._regions[z.name] = Region(self, z.name, "zone", z.bbox, _center(z.bbox))
        for a in raw.aisles:
            self._regions[a.id] = Region(self, a.id, "aisle", a.bbox, _center(a.bbox))
        for b in raw.blocks:
            self._regions[b.id] = Region(self, b.id, "block", b.bbox, _center(b.bbox))
        for d in raw.docks:
            p = d.position
            self._regions[d.name] = Region(self, d.name, "dock",
                                           (p[0], p[1], p[0], p[1]), (p[0], p[1]))
        self._stack_cache = None

    # ── temporal layer: lazy costmap + immutable fork ────────────────────────
    @property
    def _costmap(self):
        """The navigation/raster grid. Root: pre-built (eager). Forks: built
        LAZILY (and memoised) on first nav/raster query, by re-stamping moved
        objects (override-by-center-diff) onto the root's bounds."""
        return self.__dict__.get("_cm") or self.__dict__.setdefault("_cm", self._build_costmap())

    def _build_costmap(self):
        from wsa.scene import costmap
        root = self._root
        changed = np.where((self._centers != root._centers).any(1))[0]
        overrides = {int(i): self._centers[i] for i in changed}
        cm = root._raw.costmap
        ox, oy = cm.origin
        H, W = cm.shape
        bounds = (ox, oy, ox + W * cm.res, oy + H * cm.res)
        return costmap.build(root._raw.objects, bounds,
                             overrides=overrides, removed=set(self._removed))

    def _fork(self, new_centers, new_quats, removed, step, action=None, note=None) -> "Scene":
        """A NEW Scene sharing immutable structure (raw/root/regions metadata) by
        reference; only per-object geometry + the removed set differ. The costmap
        is LAZY (not built until a nav/raster query touches the fork). `action`
        records what produced this fork (+ a human-readable `note` rationale), for the
        lineage walked by history()."""
        f = object.__new__(type(self))
        f._raw = self._raw
        f._root = self._root
        f.name = self.name
        f.height = self.height
        f._halfs = self._halfs           # shared (half-sizes never change)
        f._cls = self._cls
        f._ids = self._ids
        f._stack_cache = None
        f._centers = new_centers
        f._quats = new_quats
        f._removed = frozenset(removed)
        f._step = step
        f._parent = self                 # fork lineage
        f._action = action
        f._note = note
        f._amr = self._amr                       # the AMR rides along every move/pick fork
        f._terminal = self._terminal             # terminality (a pick happened) rides along too
        # rebuild entities re-pointed at the fork (new geometry; identity from root)
        root_ents = self._root._ents
        ents: list = []
        for i in range(len(self._ids)):
            if i in f._removed:
                ents.append(None)        # tombstone
                continue
            src = root_ents[i]
            ents.append(_entity(f, i, src.id, src.cls,
                                new_centers[i], self._halfs[i], src.attrs, new_quats[i]))
        f._ents = ents
        f._by_id = {e.id: e for e in ents if e is not None}
        # regions are pure metadata (bbox/centre); rebind cheaply to the fork.
        f._regions = {name: Region(f, r.name, r.kind, r.bbox, r.center)
                      for name, r in self._regions.items()}
        return f

    @classmethod
    def load(cls, scene="scene01", walks=None, data_dir="data", **kw):
        """Load any Staer scene (scene01..scene15). Walks are auto-discovered;
        the spatial API only needs the scene graph + costmap, so one walk suffices."""
        import os
        from wsa.scene.world import World
        if walks is None:
            wd = os.path.join(data_dir, scene, "walkthroughs")
            walks = sorted(os.listdir(wd))[:1] if os.path.isdir(wd) else None
        return cls(World.load(scene, walks=walks, data_dir=data_dir, **kw), name=scene)

    # entity / region access -------------------------------------------------
    def __getitem__(self, oid) -> Entity: return self._by_id[oid]
    def get(self, oid): return self._by_id.get(oid)
    def objects(self, *classes) -> Selection:
        if not classes and not self._removed:
            return Selection(self, np.arange(len(self._ents)))
        cs = set(classes)
        rm = self._removed
        return Selection(self, [i for i, c in enumerate(self._cls)
                                if (not cs or c in cs) and i not in rm])
    # ── region access (domain-neutral; a profile may layer named aliases on top) ──
    def region(self, name) -> Region:
        try:
            return self._regions[name]
        except KeyError:
            raise ValueError(
                f"no region named {name!r}; examples: {list(self._regions)[:6]}") from None
    def regions(self, kind=None):
        return [r for r in self._regions.values() if kind is None or r.kind == kind]

    # target resolution ------------------------------------------------------
    def _rebind(self, t):
        """A target Entity from ANOTHER scene/timestep is rebound to THIS scene by
        id, so reads use this scene's current geometry (e.g. s2.route(dock, stale)).
        Raises a clear error if that object was removed in this scene."""
        if isinstance(t, Entity) and t._s is not self:
            e = self._by_id.get(t.id)
            if e is None:
                raise ValueError(
                    f"object {t.id} is not present in this scene (removed at "
                    f"step {self._step})")
            return e
        return t

    def _point(self, t) -> np.ndarray:
        t = self._rebind(t)
        if isinstance(t, str):
            return self._regions[t].center
        if isinstance(t, Entity):
            return t.xy
        if isinstance(t, Region):
            return t.center
        if isinstance(t, Stack):
            return t.center
        if isinstance(t, Selection):
            return t.centroid()
        if t is None:
            raise TypeError(
                "expected a destination point (x, y), an Entity, or a region, but got None: a spot "
                "search that found nothing (spots()[0] on an empty list, next(..., None), or a filter "
                "that rejected every candidate) yields None. Check the result before passing it on, "
                "and widen the search or loosen the filter if it came back empty.")
        arr = np.asarray(t, float)
        if arr.ndim == 0 or arr.shape[-1] < 2:
            raise TypeError(
                f"expected a point (x, y), an Entity, or a region, but got {t!r} (a scalar, shape "
                f"{arr.shape}); pass a 2D coordinate like (x, y), not a single number.")
        return arr[:2]
    def _as_region(self, r) -> Region:
        return self.region(r) if isinstance(r, str) else r

    def _dists(self, P, target) -> np.ndarray:
        """2D distances from points P (N,2) to a target. For a Region target,
        distance is to the nearest point on its bbox (0 if inside); otherwise it
        is straight-line distance to the target's representative point."""
        P = np.asarray(P, float).reshape(-1, 2)
        r = self._as_region(target) if isinstance(target, (str, Region)) else None
        if isinstance(r, Region):
            x0, y0, x1, y1 = r.bbox
            z = np.zeros(len(P))
            dx = np.maximum.reduce([x0 - P[:, 0], z, P[:, 0] - x1])
            dy = np.maximum.reduce([y0 - P[:, 1], z, P[:, 1] - y1])
            return np.sqrt(dx * dx + dy * dy)
        return np.linalg.norm(P - self._point(target), axis=1)

    def _bbox_of(self, t) -> tuple:
        t = self._rebind(t)
        if isinstance(t, Entity):
            return t.footprint
        if isinstance(t, (str, Region)):
            return self._as_region(t).bbox
        if isinstance(t, Selection):
            return t.bounds() or (0.0, 0.0, 0.0, 0.0)
        p = self._point(t)
        return (float(p[0]), float(p[1]), float(p[0]), float(p[1]))

    def _region_of(self, e: Entity, kind):
        for r in self._regions.values():
            if r.kind == kind and r.contains(e):
                return r
        return None

    # vertical footprint-columns (domain-neutral) ----------------------------
    def columns(self, *classes, cell=config.STACK_CELL) -> list[Stack]:
        """Group entities into vertical footprint-columns: bin by
        (round(x/cell), round(y/cell)) and return a Stack per occupied cell.
        No classes -> ALL entities; else only the given classes. This is the
        domain-neutral generalisation that scene.stacks() specialises.

        COARSE: a fixed-cell grouping for column height/levels; it can split or merge
        physical piles at cell edges, so it can under-count a wide base's load. For the
        authoritative load on a specific item (what move/pick carry, the removal order)
        use entity.column_above(), not this."""
        cs = set(classes)
        groups: dict[tuple, list[int]] = {}
        for i, e in enumerate(self._ents):
            if e is not None and (not cs or e.cls in cs):   # skip tombstoned (picked)
                key = (round(e.x / cell), round(e.y / cell))
                groups.setdefault(key, []).append(i)
        return [Stack(self, idx, cell) for idx in groups.values()]

    def _stack_of(self, e: Entity) -> Stack:
        """Vertical footprint-column containing e (domain-neutral: ALL entities in its
        cell). A profile (e.g. WarehouseScene) may override this to restrict to its own
        inventory classes; entity.stack() just calls whichever is bound."""
        key = (round(e.x / config.STACK_CELL), round(e.y / config.STACK_CELL))
        idx = [i for i, o in enumerate(self._ents)
               if o is not None and (round(o.x / config.STACK_CELL), round(o.y / config.STACK_CELL)) == key]
        return Stack(self, idx, config.STACK_CELL)

    # navigation (delegates to the existing, tested planner) -----------------
    def _costmap_for(self, width):
        """Costmap at the requested vehicle width (None → default robot-radius grid)."""
        return self._costmap if width is None else self._costmap.inflate(width / 2)

    def _reachable_ids(self, dock, idxs, width=None) -> set:
        # Scope reachability to the candidate objects only. Same tested flood-fill;
        # pass THIS scene's costmap so a fork's moved/removed obstacles shape
        # connectivity (root: byte-identical grid as before). reachable_from only
        # reads o.id and o.center, so candidates are probed at this scene's CURRENT
        # centres (forks move them) via a tiny shim.
        start = tuple(float(v) for v in self._point(dock))
        cm = self._costmap_for(width)
        probes = [_Probe(self._ids[i], self._centers[i, :2]) for i in idxs]
        return {o.id for o in self._raw.reachable_from(start, probes, costmap=cm)}

    def route(self, start, goal, avoid=(), width=None) -> "Route":
        from wsa.scene import planner
        cm = self._costmap_for(width)
        sp = tuple(float(v) for v in self._point(start))
        gp = tuple(float(v) for v in self._point(goal))
        # Reachability gate: an Entity goal must lie on start's connected free-space
        # component (authoritative flood-fill, same as reachable_from). Otherwise it is
        # genuinely unreachable at this width; return a failed Route rather than let the
        # goal-snap find a FAR cell on the component and report a misleading short route.
        # (planner.route then snaps a reachable goal to its drivable approach: a target
        # in a rack/stack resolves to its open side, not an enclosed pocket beside it.)
        if isinstance(goal, Entity) and goal.id not in self._reachable_ids(start, [goal.i], width):
            return self._failed_route(goal, width)
        boxes = [self._as_region(a).bbox if isinstance(a, (str, Region)) else a for a in avoid]
        return Route(self, planner.route(cm, sp, gp, avoid=boxes or None), cm)

    def _failed_route(self, goal, width=None) -> "Route":
        """A failed Route to ``goal`` (ok=False, inf length, no waypoints). Used when a goal is not
        genuinely reachable, so callers never mistake the planner's goal-snap (which would route to a
        FAR cell near the goal and report a misleading short, valid-looking route) for a real path."""
        from wsa import structs
        gp = tuple(float(v) for v in self._point(goal))
        return Route(self, structs.Route(waypoints=np.empty((0, 2), float), length_m=0.0,
                                         goal_pose=(gp[0], gp[1], 0.0), ok=False),
                     self._costmap_for(width))

    # raster floor (open space) ----------------------------------------------
    def free_space(self, within=None, clearance: float = 0.0) -> "Field":
        """Open floor as a raster Field. Mask = free (un-obstacle) cells; if
        clearance>0, keep only cells that far (m) from the nearest obstacle; if
        `within` (a Region | name | bbox) is given, restrict to that footprint."""
        from wsa.scene.field import Field
        cm = self._costmap
        mask = cm.raw == 0
        if clearance > 0.0:
            mask &= cm.distance_field() >= clearance
        if within is not None:
            bb = self._as_region(within).bbox if isinstance(within, (str, Region)) else within
            x0, y0, x1, y1 = bb
            r0, c0 = cm.to_grid(x0, y0)
            r1, c1 = cm.to_grid(x1, y1)
            box = np.zeros_like(mask)
            box[max(0, r0):r1 + 1, max(0, c0):c1 + 1] = True
            mask &= box
        return Field(self, mask)

    # staging lane (layout calculator) ----------------------------------------
    def lane(self, units, *, pack: str = "row", gap: float = 0.3, reach: float = 1.0):
        """Build a staging Lane, a layout calculator (see wsa.scene.lane.Lane), for relocating
        `units` clustered, order-aware and non-blocking. `units`: a Selection/iterable of
        Entities (offload order, top-down), or specs (w, l) / (w, l, heading_deg). Inspect
        lane.size, then lane.place(scene.free_space(...), near=, avoid=) -> positions | None."""
        from wsa.scene.lane import Lane
        return Lane(self._resolve_lane_units(units), pack=pack, gap=gap, reach=reach)

    @staticmethod
    def _resolve_lane_units(units) -> list:
        """Resolve each unit to a (long_side, short_side, phi_deg, unit_obj) spec."""
        specs = []
        for u in units:
            if isinstance(u, Entity):
                specs.append((u.length, u.width, None, u))
            else:  # a (w, l) or (w, l, heading_deg) numeric spec
                w, ln = float(u[0]), float(u[1])
                phi = float(u[2]) if len(u) > 2 else None
                specs.append((max(w, ln), min(w, ln), phi, tuple(u)))
        return specs

    def line_of_sight(self, a, b) -> bool:
        """True if the straight segment a→b crosses no occupied (raw) cell.

        Convention: cells inside the endpoints' own footprints are ignored, so
        for Entities sitting ON occupied cells this answers "is the view between
        them blocked by OTHER geometry?". Non-Entity endpoints (points/regions)
        get a one-cell margin."""
        cm = self._costmap
        pa, pb = self._point(a), self._point(b)
        r0, c0 = cm.to_grid(float(pa[0]), float(pa[1]))
        r1, c1 = cm.to_grid(float(pb[0]), float(pb[1]))
        occ = cm.raw > 0

        # cells to exempt: each endpoint's own footprint (Entity) or a 1-cell margin
        exempt = np.zeros_like(occ)
        for t, (rr, cc) in ((a, (r0, c0)), (b, (r1, c1))):
            if isinstance(t, Entity):
                fx0, fy0, fx1, fy1 = t.footprint
                er0, ec0 = cm.to_grid(fx0, fy0)
                er1, ec1 = cm.to_grid(fx1, fy1)
            else:
                er0, ec0, er1, ec1 = rr - 1, cc - 1, rr + 1, cc + 1
            exempt[max(0, er0):er1 + 1, max(0, ec0):ec1 + 1] = True

        # Bresenham-ish sampling along the segment at sub-cell resolution.
        n = max(abs(r1 - r0), abs(c1 - c0)) + 1
        rows = np.round(np.linspace(r0, r1, 2 * n + 1)).astype(int)
        cols = np.round(np.linspace(c0, c1, 2 * n + 1)).astype(int)
        H, W = cm.shape
        for r, c in zip(rows, cols):
            if 0 <= r < H and 0 <= c < W and occ[r, c] and not exempt[r, c]:
                return False
        return True

    # ── actions: each returns a NEW Scene (one timestep forward) ─────────────
    def _as_entity(self, obj) -> Entity:
        """Rebind a target Entity to THIS scene (by id) and type-check it."""
        obj = self._rebind(obj)
        if not isinstance(obj, Entity):
            raise ValueError(f"move/pick needs an Entity, got {type(obj).__name__}")
        return obj

    def _group(self, obj: Entity) -> list:
        """Indices of obj + everything resting on it (its load): the rigid group a
        move/pick carries. You cannot relocate a buried item without the pile on it:
        a clear item carries only itself, a loaded pallet carries its goods, a buried
        item carries the whole stack above it."""
        return [obj.i] + [e.i for e in obj.column_above()]

    def _guard_active(self):
        """Raise if a pick already happened: the AMR is driving off holding that load, so a pick is
        terminal and no further move()/pick() is possible on this scene."""
        if self._terminal is not None:
            raise RuntimeError(
                f"the AMR is holding {self._terminal!r} and driving off, a pick is terminal, so no "
                f"move() or pick() can follow it. To set a load down and keep working (e.g. park the "
                f"target so you can restore blockers), use move() instead of pick(), and make pick() "
                f"your LAST action.")

    def move(self, obj: Entity, to, note: str | None = None, heading=None) -> "Scene":
        """Return a NEW Scene with `obj`, and everything resting on it (its load),
        relocated rigidly to `to`. `to` may be an Entity (stack `obj` centred on top
        of it) or a point/region/etc. (set it on the floor at that xy). The whole
        read API on the returned Scene reflects the new positions. No precondition:
        to free a buried target, move the loads ABOVE it elsewhere first (top-down),
        then it is exposed.

        Pass `note` = a one-line rationale ("lift the top load clear of the target");
        it is stored in the Plan lineage (history()) and captions the step in the UI.

        Pass `heading` (degrees | Entity | 2-vector) to also rotate the unit about the
        pallet's vertical axis: the pallet and its load swing rigidly to face that
        heading. `heading=None` (default) preserves the current orientation unchanged."""
        self._guard_active()
        obj = self._as_entity(obj)
        to = self._rebind(to)
        if isinstance(to, Entity):
            # Stack on top of the WHOLE unit at `to`: `to` plus anything already resting on
            # it (its cargo / sub-stack), not on `to`'s own top face (which sits UNDER its
            # load), so a pallet stacked onto a loaded pallet lands above its cargo, not in it.
            top = to.top
            for e in to.column_above():
                top = max(top, e.top)
            new_center = np.array([to.x, to.y, top + obj._h[2]], float)
        else:
            p = self._point(to)
            new_center = np.array([p[0], p[1], obj._h[2]], float)
        delta = new_center - obj.center
        new_centers = self._centers.copy()
        for i in self._group(obj):
            new_centers[i] = self._centers[i] + delta
        x, y = round(float(new_center[0]), 1), round(float(new_center[1]), 1)
        if heading is None:
            new_quats = self._quats
            note = note or f"Move {obj.id} to ({x:g}, {y:g})"
        else:
            from wsa import geometry
            theta = _heading_to_rad(heading)          # target world yaw of the long axis
            dyaw = theta - obj.heading
            ca, sa = float(np.cos(dyaw)), float(np.sin(dyaw))
            Rz = np.array([[ca, -sa], [sa, ca]])
            qd = geometry.yaw_to_quat(dyaw)
            pivot = new_center[:2]
            new_quats = list(self._quats)
            for i in self._group(obj):
                c = new_centers[i]
                c[:2] = pivot + Rz @ (c[:2] - pivot)   # rotate the unit about the pallet axis
                qi = self._quats[i]
                new_quats[i] = geometry.quat_mul(qd, qi) if qi is not None else qd
            deg = round(float(np.degrees(theta)), 1)
            note = note or f"Move {obj.id} to ({x:g}, {y:g}), heading {deg:g}°"
        action = ("move", obj.id, (x, y))
        return self._fork(new_centers, new_quats, self._removed, self._step + 1, action, note)

    place = move   # alias: "place X at Y" reads better for floor/spot targets.

    def pick(self, obj: Entity, note: str | None = None) -> "Scene":
        """Return a NEW Scene with `obj`, and its load, removed (picked up): they
        disappear from objects()/goods() and free their footprints. Like move(), a
        buried object is lifted together with the pile resting on it (so expose a
        target by moving the loads above it away first, then pick it).

        A pick is TERMINAL: the AMR drives off holding the load, so it must be your LAST action, a
        move()/pick() after a pick raises. To set a load DOWN and keep working (e.g. park the target
        so you can restore blockers first), use move(), which leaves the AMR free.

        Pass `note` = a one-line rationale; stored in the Plan lineage (history())."""
        self._guard_active()
        obj = self._as_entity(obj)
        picked = self._fork(self._centers.copy(), self._quats,
                            self._removed | set(self._group(obj)), self._step + 1,
                            ("pick", obj.id), note or f"Pick {obj.id}")
        picked._terminal = obj.id                 # a pick is terminal: the AMR drives off with it
        return picked

    def _without(self, obj) -> "Scene":
        """A NEW Scene with `obj` (and its load) removed, for internal routing analysis, NOT a plan
        step. A load being CARRIED is on the AMR, so it must not obstruct its own carry; the
        self-block reference world clears the plan's other staged drops the same way. Unlike pick()
        this records no action (it is analysis, not a retrieval)."""
        obj = self._as_entity(obj)
        return self._fork(self._centers.copy(), self._quats,
                          self._removed | set(self._group(obj)), self._step, None, None)

    def diff(self, other: "Scene") -> list:
        """Per-object changes between two timesteps of the SAME root world: the
        SANCTIONED cross-step comparison. Returns a stable list of dicts:
            {"id", "from": (x,y), "to": (x,y), "from_z", "to_z"}   for a moved object,
            {"id", "removed": True}              gone in `other` but here,
            {"id", "restored": True}             here but gone in `other`.
        Position is compared in 3D: a vertical restack (same xy, new height) is a real
        move and IS reported ("from" == "to", the z fields differ).
        Raises if the two scenes are not forks of one root."""
        if self._root is not other._root:
            raise ValueError("diff() requires two scenes from the same root world")
        out: list = []
        for i, oid in enumerate(self._ids):
            a_alive = i not in self._removed
            b_alive = i not in other._removed
            if a_alive and b_alive:
                ca, cb = self._centers[i], other._centers[i]
                if not np.allclose(ca, cb):
                    out.append({"id": oid,
                                "from": (float(ca[0]), float(ca[1])),
                                "to": (float(cb[0]), float(cb[1])),
                                "from_z": float(ca[2]), "to_z": float(cb[2])})
            elif a_alive and not b_alive:
                out.append({"id": oid, "removed": True})
            elif b_alive and not a_alive:
                out.append({"id": oid, "restored": True})
        return out

    def history(self) -> "list[PlanStep]":
        """The Plan that produced this scene: the fork LINEAGE ordered root→self, as a
        list of PlanStep(action, note, scene): the action + its rationale note + the
        resulting state. One entry per non-root step; root.history() == []. The leaf
        scene IS the plan; render.plan_views / storyboard turn it into the ego+map views."""
        chain: list = []
        s = self
        while s._parent is not None:
            chain.append(PlanStep(s._action, s._note, s))
            s = s._parent
        chain.reverse()
        return chain

    @property
    def amr(self):
        """The querying vehicle (an Amr) this plan is about, or None if unset (a fresh load).
        Set by the harness from the ego view; fork-propagated. plan_routes routes from amr.pos."""
        return self._amr

    def starting_at(self, pos, *, width=None, view=None) -> "Scene":
        """Return a copy of this scene tagged with an Amr AT `pos` (a point, Entity, or (x, y)).

        Metadata only: no geometry changes and no lineage step is added. `width`/`view` inherit from
        the current amr when omitted, else default to config.ROBOT_RADIUS_M*2 / None. The amr is
        fork-propagated, so a later move/pick keeps it. Typically the harness sets it on the root;
        the agent may reposition it (e.g. scene.starting_at(scene.region('dock_1'))) when a request
        names a start.
        """
        from wsa import config
        p = self._point(pos)
        w = float(width) if width is not None else (
            self._amr.width if self._amr else config.ROBOT_RADIUS_M * 2.0)
        v = view if view is not None else (self._amr.view if self._amr else None)
        f = copy.copy(self)
        f._amr = Amr((float(p[0]), float(p[1])), w, v)
        return f

    def plan_routes(self, start=None, width=None, reach: float = 1.0) -> "PlanRoutes":
        """The picking vehicle's CHAINED drive across this plan (history()), derived with
        one CIRCULAR CURSOR and route(): the cost-and-feasibility view of the plan. Pure
        read (no world change). For each move/place step the cursor drives to the load's
        pick approach on the state BEFORE the step (an approach leg), then carries it to
        its drop on the state AFTER (a carry leg). A pick step drives only the approach
        leg, no dock carry: the AMR lifts the target where it stands and the journey ends
        there. A unit staged onto the path to a later load, or a restore that loops around
        an aisle, then shows up as an unreachable or heavily-detoured leg.

            pr = s.plan_routes()            # cursor starts at the AMR (else the dock nearest the target)
            pr.total_length_m               # total drive (inf if any leg is unreachable)
            pr.self_blocked()               # legs that self-block (unreachable | big detour)
            pr.blocked()                    # legs that don't route at all

        Args:
            start: cursor origin (dock name / point / Region / Entity); default = the
                   querying AMR's position, else the dock nearest the plan's target (the
                   object it picks, else the first it moves).
            width: vehicle width (m) to plan for; None uses the AMR's width, else the
                   default AMR radius.
            reach: metres in front of a load's short side to stand when servicing it.

        Returns:
            PlanRoutes(.legs .total_length_m .drivable_length_m .ok .blocked()
            .self_blocked() .waypoints .cursors). See wsa.scene.planroutes.
        """
        from wsa.scene import planroutes
        return planroutes.build(self, start=start, width=width, reach=reach)

    def plan_collisions(self) -> list:
        """Per-step placement audit of THIS plan (its history()): the placement
        counterpart of plan_routes()' route self-critique. Pure read.

        Walks every intermediate state and reports each pair where an object your plan
        moved physically interpenetrates an object it did NOT touch (footprints overlap
        AND their height slabs cut into each other), and each object your plan left
        inside an AISLE (a reserved clear corridor -- blocking one, even transiently
        while staging, is a violation, reported as a collision with the corridor's id).
        Deliberate stacking is clean (the stacked unit sits ON TOP, z-adjacent, not
        inside), and pre-existing scan overlaps within a rigidly-moved unit are not
        re-reported. A mid-plan overlap that a later step cleans up is still reported
        at its step: every intermediate state must be physically valid, not just the
        final one.

        Returns [(step, moved_id, other_id_or_aisle_id), ...]; empty list = clean.
        Remember a unit's CARGO can overhang its pallet: a placement whose pallet
        footprint fits can still clip a neighbour with its load, which this reports.
        """
        states = [self._root] + [ps.scene for ps in self.history()]
        touched: set = set()
        out: list = []
        for k in range(1, len(states)):
            for change in states[k - 1].diff(states[k]):
                touched.add(change["id"])
            for oid in sorted(touched):
                e = states[k].get(oid)
                if e is None:
                    continue
                aisle = e.aisle
                if aisle is not None:
                    out.append((k, oid, aisle.name))
                for g in states[k].goods().near(e, 2.0).all():
                    if g.id == oid or g.id in touched:
                        continue
                    if e.overlaps(g) and e.bottom < g.top - 0.05 and g.bottom < e.top - 0.05:
                        out.append((k, oid, g.id))
                        break
        return out

    def __repr__(self):
        step = f" @step{self._step}" if self._step > 0 else ""
        return (f"<Scene {self.name or '?'}{step}: {len(self._by_id)} entities, "
                f"{len(self._regions)} regions>")
