"""Read-only spatial QA evals.

These items test whether the agent can turn warehouse questions into composed
Scene API queries. The set is intentionally small: direct counts, regional
ranking, reachability, stack reasoning, aisle edge distance, and a few multi-hop
questions where the Scene API supplies metric truth.
"""
from __future__ import annotations

from evals.core.bundle import Item
from evals.core.checks import ProgrammaticCheck, argset, score_name, score_single_id, score_value


ITEMS = [
    Item(id="Q1", scene="scene01", kind="count",
         query="How many pallets are in the north zone?",
         meta={"tier": 1, "gt": "north_pallet_count"}),
    Item(id="Q5", scene="scene01", kind="value",
         query="How tall is the tallest stack, in metres to one decimal?",
         meta={"tier": 1, "tol": 0.05, "gt": "tallest_stack_height"}),
    Item(id="Q7", scene="scene01", kind="id",
         query="Which forklift is closest to dock 3? Give its id.",
         meta={"tier": 2, "gt": "forklift_closest_to_dock3"}),
    Item(id="Q10", scene="scene01", kind="count",
         query="How many pallets can an AMR reach from dock 2?",
         meta={"tier": 2, "gt": "reachable_pallets_dock2"}),
    Item(id="Q12", scene="scene01", kind="count",
         query="How many vertical stacks are taller than 3 metres?",
         meta={"tier": 3, "gt": "stacks_taller_than_3m"}),
    Item(id="Q15", scene="scene01", kind="name",
         query="Which storage block holds the most inventory by total volume? Give the block id.",
         meta={"tier": 3, "gt": "block_most_volume"}),
    Item(id="Q16", scene="scene01", kind="count",
         query="How many goods are within 2 metres of aisle 2?",
         meta={"tier": 3, "gt": "goods_near_aisle2"}),
    Item(id="Q20", scene="scene01", kind="id",
         query="Of the pallets an AMR can reach from dock 1, which one is buried under the most items?",
         meta={"tier": 4, "gt": "most_buried_reachable"}),
    Item(id="Q22", scene="scene01", kind="count",
         query="In the zone that contains the most pallets, how many crates are sitting on the floor?",
         meta={"tier": 5, "gt": "crates_on_floor_in_pallet_zone"}),
    Item(id="Q25", scene="scene01", kind="value",
         query="What is the average height of the five tallest stacks, in metres to one decimal?",
         meta={"tier": 5, "tol": 0.05, "gt": "avg_top5_stack_height"}),
    Item(id="Q27", scene="scene01", kind="name",
         query="Which storage block contains the base of the tallest stack? Give the block id.",
         meta={"tier": 5, "gt": "block_with_tallest_stack"}),
    Item(id="Q31", scene="scene01", kind="id",
         query="What is the object in the middle of aisle 2? Give its id and class.",
         meta={"tier": 2, "gt": "aisle2_middle_object"}),
]


def _column_above_count(s, p, radius: float = 5.0) -> int:
    return s.goods().near(p, radius).where(
        lambda o: o.id != p.id and o.overlaps(p) and o.bottom >= p.top - 0.1).count()


def _north_pallet_count(s):
    return s.goods("pallet").in_("north").count()


def _tallest_stack_height(s):
    return round(max(s.stacks(), key=lambda st: st.height).height, 1)


def _forklift_closest_to_dock3(s):
    return argset(s.objects("forklift").all(), lambda f: f.distance_to("dock_3"), want="min")


def _reachable_pallets_dock2(s):
    return s.goods("pallet").reachable_from("dock_2").count()


def _stacks_taller_than_3m(s):
    return sum(1 for st in s.stacks() if st.height > 3)


def _block_most_volume(s):
    return max(s.blocks(), key=lambda b: s.goods().in_(b).total_volume()).name


def _goods_near_aisle2(s):
    return s.goods().near("aisle_2", 2).count()


def _most_buried_reachable(s):
    pals = s.goods("pallet").reachable_from("dock_1").all()
    return argset(pals, lambda p: _column_above_count(s, p), want="max")


def _crates_on_floor_in_pallet_zone(s):
    zone = max(s.zones(), key=lambda z: s.goods("pallet").in_(z).count())
    return s.goods("crate").in_(zone).on_floor().count()


def _avg_top5_stack_height(s):
    return round(sum(sorted((st.height for st in s.stacks()), reverse=True)[:5]) / 5, 1)


def _block_with_tallest_stack(s):
    st = max(s.stacks(), key=lambda x: x.height)
    return next((b.name for b in s.blocks() if b.contains(st.base)), "none")


def _aisle2_middle_object(s):
    a = s.aisle("aisle_2")
    return argset(s.goods().all(), lambda e: e.distance_to(a.center), want="min")


GT = {
    "north_pallet_count": _north_pallet_count,
    "tallest_stack_height": _tallest_stack_height,
    "forklift_closest_to_dock3": _forklift_closest_to_dock3,
    "reachable_pallets_dock2": _reachable_pallets_dock2,
    "stacks_taller_than_3m": _stacks_taller_than_3m,
    "block_most_volume": _block_most_volume,
    "goods_near_aisle2": _goods_near_aisle2,
    "most_buried_reachable": _most_buried_reachable,
    "crates_on_floor_in_pallet_zone": _crates_on_floor_in_pallet_zone,
    "avg_top5_stack_height": _avg_top5_stack_height,
    "block_with_tallest_stack": _block_with_tallest_stack,
    "aisle2_middle_object": _aisle2_middle_object,
}


def gt(item, scene) -> object:
    raw = GT[item.meta["gt"]](scene)
    if item.kind == "id":
        ids, margin = raw
        return {"ids": sorted(ids), "margin": margin}
    return raw


_CHECK_ID = ProgrammaticCheck("qa-id", score_single_id)
_CHECK_VALUE = ProgrammaticCheck("qa-value", score_value)
_CHECK_NAME = ProgrammaticCheck("qa-name", score_name)

_BY_KIND = {"id": _CHECK_ID, "count": _CHECK_VALUE, "value": _CHECK_VALUE, "name": _CHECK_NAME}

CHECKS = [_CHECK_ID, _CHECK_VALUE, _CHECK_NAME]


def checks_for(item) -> list:
    return [_BY_KIND[item.kind]]
