"""Scene API cookbook: worked examples across 2D / 3D / relational / navigation / aggregation.

A runnable showcase of the Scene API surface (wsa/scene/scene.py's module docstring documents the
full API). It loads a scene and exercises a representative call from each area, printing each
result and its elapsed time, so it is clear which ops are cheap vectorised lookups and which walk
the scene (e.g. stack_above() over ~2.7k pallets). No agent, no ground truth: this demonstrates the
library, it is not an eval.

The "hard case" it introspects is the base of the biggest pallet stack, resolved with the
support-classification API (`.support()` / `.stack_above()`). There is no fragile/damaged selector:
those are VLM-observed attributes, not baked into the static scene graph.

Run:
    uv run python -u demos/scene_api_demo.py

It runs against whatever scenes are downloaded: scene01 (from the default download) plus a few
more for the cross-scene examples, skipping any that are not on disk.
"""
from __future__ import annotations

import os
import time

from wsa.scene import Scene


def show(label, fn):
    """Run one example: print its label, elapsed time, and result. The timing makes it obvious
    which ops are cheap vectorised lookups (near-0s) and which walk the scene (e.g. stack_above(),
    ~1s over ~2.7k pallets)."""
    t0 = time.perf_counter()
    try:
        out = fn()
    except Exception as e:  # defensive only; every call here is expected to succeed
        out = f"ERROR {type(e).__name__}: {e}"
    print(f"[{time.perf_counter() - t0:5.2f}s] {label}\n    -> {out}\n")


def load_or_skip(name, data_dir="data"):
    """Load a scene for the multi-scene examples, or return None (with a note) if it is not
    downloaded, so the cookbook still runs right after the default scene01 download. Scene.load
    needs a walkthroughs/ dir to discover a walk from; without it the load raises ValueError."""
    if os.path.isdir(os.path.join(data_dir, name, "walkthroughs")):
        try:
            return Scene.load(name, data_dir=data_dir)
        except (FileNotFoundError, OSError, ValueError):
            pass
    print(f"(skipping {name}: not downloaded -> "
          f"uv run python scripts/download.py --scene {name})\n")
    return None


t0 = time.perf_counter()
s = load_or_skip("scene01")
if s is None:
    raise SystemExit("scene01 is required. Run:\n"
                     "    uv run python scripts/download.py --scene scene01")
print(f"loaded {s!r} in {time.perf_counter() - t0:.1f}s\n")

# ── 2D map reasoning ─────────────────────────────────────────────────────────
show("nearest pallet to dock_2",
     lambda: s.goods("pallet").nearest_to("dock_2").id)
show("the good nearest the centre of aisle_2 (its 'middle')",
     lambda: s.goods().nearest_to(s.aisle("aisle_2").center).id)
show("goods within 2 m of aisle_2 (edge distance, correct for long aisles)",
     lambda: s.goods().near("aisle_2", 2).count())

# ── 3D metric reasoning ──────────────────────────────────────────────────────
show("tallest stack: height / levels / zone",
     lambda: (lambda st: f"{st.height:.1f} m, {st.levels} levels, zone={st.zone.name}")(
         max(s.stacks(), key=lambda st: st.height)))
show("count goods on the floor in the north zone",
     lambda: s.goods().in_("north").on_floor().count())
show("volume utilisation of the north zone (%)",
     lambda: f"{100 * s.goods().in_('north').total_volume() / s.zone('north').volume:.1f}%")

# ── relational / symbolic ────────────────────────────────────────────────────
show("which zone has the most pallets",
     lambda: max(s.zones(), key=lambda z: s.goods("pallet").in_(z).count()).name)
show("dominant goods class per zone",
     lambda: {z.name: s.goods().in_(z).mode("cls") for z in s.zones()})
show("most boxed-in forklift (most goods within 4 m)",
     lambda: max(s.objects("forklift"),
                 key=lambda f: f.neighbors(4, "box", "crate", "pallet").count()).id)
show("loose goods: on the floor and not inside any block",
     lambda: s.goods().on_floor().not_in_(s.blocks()).count())

# ── set algebra + corridor ───────────────────────────────────────────────────
show("loose goods in the open corridor between block_1 and block_2",
     lambda: s.goods().between("block_1", "block_2").not_in_(s.blocks()).count())
# The same "exclude a set" idea spelled with the raw `-` operator (Selections are set-algebra
# types) instead of not_in_()'s region sugar; useful when the excluded set isn't a region, like here.
show("pallets in the north zone NOT reachable from dock_1 (raw set-algebra `-`)",
     lambda: (s.goods("pallet").in_("north")
              - s.goods("pallet").in_("north").reachable_from("dock_1")).count())

# ── unit-load pickability / support introspection ────────────────────────────
# The "hard case" target: the base of the biggest pallet stack.
biggest = max(s.stacks("pallet"), key=len).base
show("biggest pallet stack: base id / zone / height / neighbours within 2m",
     lambda: f"{biggest.id} zone={biggest.zone.name} h={biggest.height:.2f}m "
             f"nbrs2m={biggest.neighbors(2).count()}")
show(f"is {biggest.id} pickable? (support + stack_above + nearest aisle)",
     lambda: f"support={biggest.support()}, on top={biggest.stack_above().count()}, "
             f"nearest aisle={biggest.nearest('aisle').name} "
             f"@{biggest.distance_to(biggest.nearest('aisle')):.1f}m, "
             f"lane-blockers={s.goods().between(biggest, biggest.nearest('aisle')).count()} "
             f"-> {'BURIED (vertical)' if biggest.stack_above().exists() else 'pickable'}")

# ── navigation ───────────────────────────────────────────────────────────────
show("nearest reachable pallet to dock_2, restricted to the north zone",
     lambda: s.goods("pallet").in_("north").reachable_from("dock_2").nearest_to("dock_2").id)
show(f"route dock_2 -> {biggest.id} (the buried pallet above): ok, length, regions crossed",
     lambda: (lambda r: f"ok={r.ok}, {r.length_m:.1f} m, {len(r.waypoints)} waypoints, "
                        f"via {[reg.name for reg in r.regions_traversed()]}, "
                        f"min clearance {r.min_clearance():.2f}m")(s.route("dock_2", biggest)))

# ── aggregation over a different scene (5 aisles) ────────────────────────────
s4 = load_or_skip("scene04")
if s4 is not None:
    show("scene04: goods grouped by nearest aisle (busiest first)",
         lambda: dict(sorted({a: sel.count() for a, sel in
                      s4.goods().group_by(lambda e: e.nearest("aisle").name).items()}.items(),
                     key=lambda kv: -kv[1])))


# ── cross-scene comparison ───────────────────────────────────────────────────
def floor_fraction(sc):
    g = sc.goods()
    return round(g.on_floor().count() / max(g.count(), 1), 2)


flat = {n: sc for n in ("scene11", "scene12", "scene13") if (sc := load_or_skip(n)) is not None}
if flat:
    show("floor fraction across scenes 11-13 (flattest warehouse?)",
         lambda: {n: floor_fraction(sc) for n, sc in flat.items()})

print("all examples ran.")
