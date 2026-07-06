"""Warehouse profile: layered over the domain-neutral Scene core (wsa/scene/scene.py).

Adds the warehouse VOCABULARY (goods / zones / aisles / blocks / docks / stacks) and the
PALLET unit-load model (load / stack_above / support / pick_sides / pick_approaches) on
top of Scene / Entity. This is what `from wsa.scene import Scene, Pallet` yields; the
core stays unaware of this module (it only reads the `_WAREHOUSE_TYPES` registry that
this module populates at import time), so a different domain could supply its own
profile module the same way.

    from wsa.scene import Scene       # WarehouseScene, registered under the Scene name
    scene = Scene.load("scene01")
    scene.goods("pallet")             # inventory sugar over objects()
    scene.zones() / scene.docks()     # named-region sugar over regions()
"""
from __future__ import annotations

import numpy as np

from wsa import config
from wsa.scene.scene import Entity, Scene, Selection, Stack, _WAREHOUSE_TYPES

DEFAULT_GOODS = ("box", "crate", "pallet")


# ─────────────────────────────────────────────────────────────────── Pallet ──
class Pallet(Entity):
    """Warehouse extension of Entity. A pallet is a UNIT LOAD: the pallet PLUS the
    goods packed on it (its load()) move together as one forkliftable thing. A pallet
    is approached/forked from a SHORT face (the tines run along its LENGTH). Adds
    short-side pick geometry + the unit-load view on top of the core Entity."""

    def load(self) -> "Selection":
        """The goods packed on THIS pallet (its cargo): the goods stacked above it but
        BELOW the next pallet up in the column. They move WITH the pallet (move()/pick()
        carry them), so they are part of this unit, NOT obstacles to clear. Contrast
        stack_above() (separate pallet-loads stacked on top, which DO block)."""
        above = self.column_above()
        ups = above.of_class("pallet").sorted(lambda e: e.bottom)
        nxt = ups.first()
        return above.where(lambda e: e.bottom < nxt.bottom) if nxt else above.where(
            lambda e: e.cls != "pallet")

    def _unit_top(self) -> float:
        """Top of this UNIT = the pallet plus its load() (cargo)."""
        tops = [g.top for g in self.load()]
        return max(tops) if tops else self.top

    def _beam_under(self, tol: float = config.BEAM_TOL):
        """The rack beam directly SUPPORTING this pallet: the NEAREST overlapping rack whose top is
        within `tol` of this pallet's bottom, or None. A pallet on a beam is on a SHELF (racked),
        not stacked."""
        beams = [r for r in self._s.objects("rack")
                 if r.overlaps(self) and abs(r.top - self.bottom) <= tol]
        return min(beams, key=lambda r: abs(r.top - self.bottom), default=None)

    def resting_on(self, tol: float = config.CONTACT_TOL):
        """The pallet-UNIT directly beneath that this one rests on (its unit-top ~= this pallet's
        bottom, footprint overlaps, sits lower), or None."""
        below = self._s.goods().of_class("pallet").where(
            lambda p: p.id != self.id and p.bottom < self.bottom and p.overlaps(self))
        for p in below.sorted(lambda e: e.bottom, desc=True):   # nearest below first
            if abs(p._unit_top() - self.bottom) <= tol:
                return p
        return None

    def support(self) -> str:
        """How this pallet is held up: 'floor' | 'stacked' | 'racked' | 'uncertain'. Branch on it
        before a retrieval: racked -> pull it from the shelf (its neighbours above are on shelves,
        not on it); stacked -> relocate stack_above() top-down; uncertain -> verify with see()."""
        beam = self._beam_under() is not None
        unit = self.resting_on() is not None
        if beam and unit:
            return "uncertain"       # a beam AND a pallet both in contact; can't decide statically
        if beam:
            return "racked"
        if unit:
            return "stacked"
        if self.bottom <= config.FLOOR_TOL:
            return "floor"
        return "uncertain"           # elevated with nothing supporting it: anomaly, verify

    def stack_above(self) -> "Selection":
        """The pallet-UNITS actually stacked (resting) on top of this one: the contact chain you
        must RELOCATE top-down to retrieve it (each carries its own load()). EMPTY for a racked
        pallet: its neighbours above sit on shelf beams, not on it. (Contrast column_above() =
        everything above positionally; load() = own cargo.)"""
        chain, seen, cur = [], {self.id}, self
        while True:
            ups = sorted((p for p in cur.column_above().of_class("pallet") if p.id not in seen),
                         key=lambda e: e.bottom)
            if not ups:
                break
            nxt = ups[0]
            # nxt is in the stack iff it RESTS on cur's unit-top and is NOT itself shelf-supported
            if abs(nxt.bottom - cur._unit_top()) <= config.CONTACT_TOL and nxt._beam_under() is None:
                chain.append(nxt.i)
                seen.add(nxt.id)
                cur = nxt
            else:
                break
        return Selection(self._s, chain)

    def _long_dir(self) -> np.ndarray:
        """Outward unit vector along the pallet's LONG horizontal axis (from pose)."""
        from wsa import geometry
        if self._q is None:
            v = np.array([1.0, 0.0]) if self._h[0] >= self._h[1] else np.array([0.0, 1.0])
        else:
            R = geometry.quat_to_R(self._q)
            v = (np.array([R[0, 0], R[1, 0]]) if self._h[0] >= self._h[1]
                 else np.array([R[0, 1], R[1, 1]]))
        n = float(np.linalg.norm(v))
        return v / n if n else np.array([1.0, 0.0])

    def pick_sides(self) -> list[dict]:
        """The 2 SHORT faces, each a {"point": (x, y), "dir": (dx, dy)} with point
        on the face centre and dir the outward unit normal (±long axis)."""
        d = self._long_dir()
        c = self.xy
        half = self.length / 2.0
        return [{"point": (float(c[0] + s * half * d[0]),
                           float(c[1] + s * half * d[1])),
                 "dir": (float(s * d[0]), float(s * d[1]))}
                for s in (+1.0, -1.0)]

    def pick_approaches(self, clearance: float = 1.0) -> list[dict]:
        """EVIDENCE for picking from a short face (no verdict). For each of the 2 short
        sides: the approach point outset `clearance` m in front of the face, and the
        OPEN-FLOOR clearance actually measured there, sorted most-open first:
            [{"point": (x, y), "dir": (dx, dy), "clearance": metres}, ...]
        YOU decide: a side is usable if its clearance >= your vehicle's need, and the
        pallet is pickable as a UNIT only if no SEPARATE pallet-load rests on it
        (stack_above() is empty; its OWN cargo load() moves with it and does NOT block).
        This is geometry only; appearance/damage is settled by looking yourself (see())."""
        field = self._s.free_space()
        out = []
        for side in self.pick_sides():
            px, py = side["point"]
            dx, dy = side["dir"]
            approach = (px + clearance * dx, py + clearance * dy)
            out.append({"point": approach, "dir": (dx, dy),
                        "clearance": round(float(field.clearance(approach)), 2)})
        return sorted(out, key=lambda a: -a["clearance"])

    def pickable_from(self, vehicle_width: float) -> list[dict]:
        """Short-side approaches a disk vehicle of `vehicle_width` can occupy, most-open first.
        A width-W disk needs its RADIUS (W/2) of clearance at the approach, not the full width:
        this matches the circular vehicle used for routing and reachability, so pick feasibility
        and drive feasibility agree. (pick_approaches reports the measured clearance.)"""
        r = vehicle_width / 2.0
        return [a for a in self.pick_approaches() if a["clearance"] >= r]


_WAREHOUSE_TYPES["pallet"] = Pallet


# ────────────────────────────────────────────────────────── WarehouseScene ───
class WarehouseScene(Scene):
    """Scene + the warehouse vocabulary: goods (inventory) and zone/aisle/block/dock
    (named-region sugar over region()/regions()), plus stacks() (the goods alias of
    columns()). Thin sugar only; all the real logic lives in the neutral core."""

    def goods(self, *classes) -> Selection:
        """Inventory selection. No args -> movable goods (box/crate/pallet). With
        class args -> exactly those classes, e.g. goods("pallet") == pallets only.
        (objects() includes ALL entities incl. structural/overhead; prefer goods()
        for inventory.)"""
        return self.objects(*classes) if classes else self.objects(*DEFAULT_GOODS)
    def zone(self, name): return self.region(name)
    def aisle(self, name): return self.region(name)
    def block(self, name): return self.region(name)
    def dock(self, name): return self.region(name)
    def zones(self): return self.regions("zone")
    def aisles(self): return self.regions("aisle")
    def blocks(self): return self.regions("block")
    def docks(self): return self.regions("dock")
    def stacks(self, *classes, cell=config.STACK_CELL) -> list[Stack]:
        """Warehouse alias for columns(): vertical footprint-columns of goods.
        No classes -> the default goods classes (box/crate/pallet)."""
        return self.columns(*(classes or DEFAULT_GOODS), cell=cell)

    def _stack_of(self, e: Entity) -> Stack:
        """Vertical footprint-column of GOODS containing e (+ e itself, even if e is
        not itself a goods class), overriding the neutral core's ALL-entities default
        so entity.stack() matches the warehouse inventory."""
        cs = set(DEFAULT_GOODS)
        key = (round(e.x / config.STACK_CELL), round(e.y / config.STACK_CELL))
        idx = [i for i, o in enumerate(self._ents)
               if o is not None and (o.cls in cs or i == e.i)
               and (round(o.x / config.STACK_CELL), round(o.y / config.STACK_CELL)) == key]
        return Stack(self, idx, config.STACK_CELL)
