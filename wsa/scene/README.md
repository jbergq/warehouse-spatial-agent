# Scene API: `wsa/scene/`

A fluent, immutable, forkable spatial-reasoning DSL over a 3-D warehouse world model.
Grounded in real scene data (scene01-scene15). Designed to be driven from short Python
scripts: the agent writes plain Python against it and never touches grid indices, costmap
bytes, or sensor formats directly.

---

## Public surface

```
from wsa.scene import (
    Scene,      # entry point + factory
    Selection,  # lazy, chainable, immutable query set (iterable)
    Entity,     # one object: 2D footprint + 3D box + class + attrs
    Pallet,     # Entity subclass: unit-load view (load / stack_above / pick_approaches)
    Region,     # named area (zone | aisle | block | dock)
    Stack,      # vertical footprint-column (.height .levels .base .top)
    Route,      # planned path (.ok .length_m .min_clearance() .regions_traversed())
    Field,      # open floor as a raster mask (.area .fits() .place() .spots() .clearance())
    Graph,      # relation view over a Selection (.components() .neighbors() .order())
    Lane,       # staging-layout calculator: cluster N units, two packings (row / queue)
    View,       # rendered ego/map image (grounding layer, reached via wsa.scene.render)
    World,      # raw parsed world model (wsa.scene.world); Scene.load() wraps it
)
```

---

## Core idioms

### Load a scene

```python
scene = Scene.load("scene01")   # any of scene01..scene15
```

### Selection → filter → terminal

Selections are lazy and chainable; terminals materialise results:

```python
pallets = scene.goods("pallet")           # Selection of all pallets
zone_a  = scene.zone("north")
blocked = pallets.in_(zone_a).where(lambda e: e.stack_above().exists())

print(blocked.count())                    # terminal: int
print(blocked.ids())                      # terminal: list[str]
nearest = blocked.nearest_to("dock_1")   # terminal: Entity | None
```

Selections support set algebra (`|`, `&`, `-`) and native Python iteration
(`max(sel, key=…)`, comprehensions).

### Immutable actions: `move / place / pick` return a new Scene

Each action is one timestep forward; the entire read API reflects the new world state:

```python
s2 = scene.move(pallet, to=(12.5, 8.0), note="clear the target lane")
s3 = s2.pick(target_pallet,             note="retrieve target")
plan = s3.history()   # [PlanStep(action, note, scene), ...] root→leaf
```

`move` and `place` are aliases (`place` reads better for floor/spot targets).
`move(obj, to=entity)` stacks `obj` on top of the entity's whole column.
Both carry `obj` **and everything resting on it** as a rigid group.

### Free-space placement

```python
field = scene.free_space(within="north", clearance=0.5)  # Field
spot  = field.place(pallet.width, pallet.length)          # (x, y) | None
candidates = field.spots(pallet.width, pallet.length)     # list[(x,y)]; rank yourself
```

### Navigation

```python
r = scene.route("dock_1", target, width=1.2)  # Route (width = vehicle width m)
if r.ok:
    print(r.length_m, r.min_clearance(), r.regions_traversed("aisle"))
```

### Staging lane

```python
lane = scene.lane(units_to_relocate, pack="row", gap=0.3, reach=1.0)
# lane.size = (length, width); lane.slots = [{unit, u, v, heading_deg}]
positions = lane.place(scene.free_space(), near="dock_2", avoid="aisle_3")
# returns [{unit, point, heading_deg}] in offload order, or None if no space
```

`pack="row"`: units side-by-side, any-order pickable, wider.
`pack="queue"`: end-to-end, LIFO-ordered, compact.

### Pallet as a unit load

```python
pallet = scene["obj_005183"]
pallet.load()          # goods packed on it (they move with the pallet)
pallet.stack_above()   # separate pallet-loads stacked on top; relocate these first
approaches = pallet.pick_approaches(clearance=1.0)  # [{point, dir, clearance}] most-open first
```

### Cross-step comparison

```python
changes = scene.diff(s3)  # [{"id","from","to"} | {"id","removed"} | ...]
```

---

## Architecture and layering

```
wsa/agent/   wsa/web/          ← consumers of the Scene API
      │            │
      └────────────┘
           │
      wsa/scene/               ← this library
        scene.py   warehouse.py   field.py   lane.py   graph.py   view.py   world.py
        costmap.py  planner.py  render.py  viewsearch.py  egoview.py
           │
      wsa/{config, structs, geometry, cache, dataset}   ← shared base (no scene deps)
```

`wsa/scene/` has no upward imports. The shared base (`config/structs/geometry/cache/dataset`)
is dependency-free with respect to the scene layer and is used directly by both the scene
library and the agent/web layers.

**Vision is the agent itself, entirely outside this library.** The agent (Claude) is
multimodal: it renders images via `wsa.scene.render` / `wsa.scene.egoview` and calls
`see()` to pull them into its own context and look directly; the Scene API itself is
pure Python + NumPy (plus OpenCV in `Field`) with no model calls of its own.

---

## Domain neutrality

The **core** (`scene.py`: `Scene / Selection / Entity / Region / Stack / Field / Graph`,
plus `objects() / columns() / route() / free_space() / graph()`) is
**domain-neutral**: nothing in it is warehouse-specific. The warehouse vocabulary
(`goods / docks / zones / aisles / blocks / stacks / Pallet`) lives in `warehouse.py`
as a thin profile layered on top (`WarehouseScene(Scene)`, exported as `Scene` from
`wsa.scene`) and can be swapped for a different domain without touching the core.
