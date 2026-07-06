"""Contract tests pinning Scene-API invariants (fast, no-LLM guardrail).

Each test pins a behaviour the API must preserve. Grouped by change-area.
"""
from __future__ import annotations

import math

import pytest

from wsa.scene import Scene

from _scenes import require_scene


@pytest.fixture(scope="module")
def s1() -> Scene:
    return Scene.load("scene01", walks=["009"])


@pytest.fixture(scope="module")
def s5() -> Scene:
    require_scene("scene05")
    return Scene.load("scene05", walks=["001"])


# ───────────────────────────── unit-load pickability ───────────────────────────
class TestUnitLoadPickability:
    """A pallet is a UNIT LOAD: pallet + its packed cargo (load()) move together. Its own
    cargo does NOT block picking; only a SEPARATE pallet-load stacked on top
    (stack_above()) does. Pickability is composed from that + a clear short side."""

    UNDER_OWN_CARGO = "obj_004530"   # scene01: a pallet under 8 boxes = its OWN cargo, no pallet
    UNDER_A_UNIT = "obj_005173"      # scene01: under crates (its cargo) AND a separate pallet-unit

    @staticmethod
    def _pickable(e, w=1.0):
        return (not e.stack_above().exists()
                and any(a["clearance"] >= w for a in e.pick_approaches(w)))

    def test_own_cargo_is_load_not_stack_above(self, s1):
        p = s1[self.UNDER_OWN_CARGO]
        assert p.load().count() > 0                            # boxes packed on it = its cargo
        assert p.stack_above().count() == 0                   # no SEPARATE pallet-load on top
        assert all(e.cls != "pallet" for e in p.load().all())

    def test_pallet_under_only_its_cargo_is_pickable(self, s1):
        # its own boxes move with it → pickable as a unit (regression: Tier-1a wrongly blocked)
        assert self._pickable(s1[self.UNDER_OWN_CARGO]) is True

    def test_pallet_under_a_unit_is_not_pickable_until_cleared(self, s1):
        t = s1[self.UNDER_A_UNIT]
        assert t.stack_above().count() == 1                   # one separate pallet-load on top
        assert t.load().count() > 0 and t.stack_above().count() < t.column_above().count()
        assert self._pickable(t) is False                     # blocked by the unit above
        # relocating that ONE unit (carries its own cargo) exposes the target as a clean unit
        u = t.stack_above().first()
        s2 = s1.move(u, s1.free_space(clearance=0.6).place(u.width, u.length))
        assert s2[t.id].stack_above().count() == 0            # now pickable (its crates are its cargo)

    def test_move_a_unit_carries_its_cargo(self, s1):
        u = s1[self.UNDER_A_UNIT].stack_above().first()       # the top pallet-unit
        cargo = {e.id for e in u.load().all()}
        assert cargo                                          # it has packed goods
        s2 = s1.move(u, (u.x + 30.0, u.y))
        dx = s2[u.id].x - u.x
        for cid in cargo:                                     # cargo travelled with the pallet
            assert s2[cid].x == pytest.approx(s1[cid].x + dx, abs=0.5)

    def test_pick_approaches_is_evidence_not_verdict(self, s1):
        appr = s1[self.UNDER_OWN_CARGO].pick_approaches(1.0)
        assert appr and all("clearance" in a and "point" in a for a in appr)
        assert appr == sorted(appr, key=lambda a: -a["clearance"])


# ───────────────────────────── route: unreachable honesty (Tier 1) ─────────────
class TestRouteUnreachable:
    """An unreachable Entity goal is gated to ok=False (good). But length_m==0.0 makes
    `min(...key=length)` rank an unreachable target as the NEAREST (0 m). It should be
    +inf so sorting/min naturally reject it (footgun #3)."""

    FORKLIFT_SEALED = "obj_015642"   # scene05: unreachable from dock_2 at 1.5 m width

    def test_unreachable_is_gated(self, s5):
        r = s5.route("dock_2", s5[self.FORKLIFT_SEALED], width=1.5)
        assert r.ok is False

    def test_unreachable_length_is_infinite(self, s5):
        # Tier 1: an unreachable route reports +inf length (was 0.0 → read as nearest).
        r = s5.route("dock_2", s5[self.FORKLIFT_SEALED], width=1.5)
        assert math.isinf(r.length_m)

    def test_reachable_route_is_finite(self, s5):
        # Reachable ⇒ a finite length (contrast with the +inf of an unreachable goal),
        # even if the nearest good happens to sit at the dock (0 m).
        g = s5.goods().reachable_from("dock_2").nearest_to("dock_2")
        r = s5.route("dock_2", g)
        assert r.ok is True and math.isfinite(r.length_m)


# ───────────────────────────── stacking consistency ────────────────────────────
class TestStackingConsistency:
    """move()/pick() carry `column_above` (the whole column above). For a pallet whose
    only load is its OWN cargo, that carry IS its unit: pick removes the pallet + its
    cargo exactly. The coarse cell-bin `stack()` is for column height only."""

    def test_pick_carries_the_whole_unit(self, s1):
        base = s1[TestUnitLoadPickability.UNDER_OWN_CARGO]   # pallet + its own cargo, no unit above
        assert base.stack_above().count() == 0
        carried = {e.id for e in base.column_above()}        # == its load() here (no unit above)
        assert carried == {e.id for e in base.load()}
        s2 = s1.pick(base)                                   # pick removes the pallet + its cargo
        gone = {d["id"] for d in s1.diff(s2) if d.get("removed")}
        assert gone == carried | {base.id}


# ───────────────────────────── move / place semantics (invariant) ──────────────
class TestMovePlaceSemantics:
    """Invariants the refactor must preserve regardless of any rename/split: moving
    onto an Entity stacks on top of it; moving to a point sets it on the floor; the
    whole resting load is carried rigidly (Scene.move)."""

    def _two_floor_pallets(self, s):
        ps = s.goods("pallet").on_floor().all()
        return ps[0], ps[1]

    def test_move_onto_entity_stacks_on_top(self, s1):
        a, b = self._two_floor_pallets(s1)
        s2 = s1.move(a, b)
        assert s2[a.id].bottom >= s1[b.id].top - 0.2      # a now rests on b

    def test_move_to_point_sets_on_floor(self, s1):
        a, _ = self._two_floor_pallets(s1)
        spot = s1.free_space(clearance=0.5).place(a.width, a.length)
        assert spot is not None
        s2 = s1.move(a, spot)
        assert s2[a.id].bottom <= 0.5                       # back on the floor at the spot

    def test_move_carries_the_load_rigidly(self, s1):
        # a buried base: moving it relocates everything resting on it together.
        base = s1[TestUnitLoadPickability.UNDER_OWN_CARGO]
        load_ids = [e.id for e in base.column_above()]
        s2 = s1.move(base, (base.x + 30.0, base.y))
        dx = s2[base.id].x - base.x
        for lid in load_ids:                                # every load shifted by the same dx
            assert s2[lid].x == pytest.approx(s1[lid].x + dx, abs=0.5)


# ───────────────────────────── region access (invariant) ───────────────────────
class TestRegionAccess:
    """`region()`/`regions()` are canonical; zone/aisle/block/dock are aliases onto
    them and must keep resolving through region()/regions()."""

    def test_region_by_name_round_trips(self, s1):
        z = s1.zones()[0]
        assert s1.region(z.name).name == z.name

    def test_regions_by_kind(self, s1):
        assert s1.regions("zone"), "scene01 should have zones"
        assert all(r.name for r in s1.regions("dock"))


# ───────────────────────────── placement precheck (Tier 3 gap) ──────────────────
class TestPlacementPrecheck:
    """move()/place() do not collision-check; fits_at()/Field.clear_at() are the
    precondition primitive the review flagged as missing."""

    def test_fits_at_occupied_vs_open(self, s1):
        p = s1.goods("pallet").on_floor().first()
        # the object's own current footprint is occupied → not clear there
        assert p.fits_at((p.x, p.y)) is False
        # a spot found by free_space IS clear for it
        spot = s1.free_space(clearance=0.5).place(p.width, p.length)
        assert spot is not None
        assert p.fits_at(spot) is True

    def test_field_clear_at_consistent_with_place(self, s1):
        f = s1.free_space(clearance=0.3)
        spot = f.place(2.0, 2.0)
        assert spot is not None and f.clear_at(spot, 2.0, 2.0) is True


# ───────────────────────────── Selection subscripting (regression) ──────────────
class TestSelectionSubscript:
    """Selection is sequence-like: an int index yields the Entity, a slice yields a (chainable)
    sub-Selection. The agent naturally writes `sel[:6]` / `sel[0]`; both must work (regression:
    `for e in left[:6]` raised "'Selection' object is not subscriptable")."""

    def test_int_index_returns_entity(self, s1):
        pals = s1.goods("pallet")
        assert pals[0].id == pals.first().id
        assert pals[-1].id == pals.all()[-1].id

    def test_slice_returns_chainable_selection(self, s1):
        pals = s1.goods("pallet")
        head = pals[:6]
        assert isinstance(head, type(pals))                 # a sub-Selection, not a bare list
        assert head.ids() == pals.ids()[:6]                 # same content/order as list slicing
        assert [e.id for e in pals[:6]] == pals.ids()[:6]   # the exact failing idiom now iterates
