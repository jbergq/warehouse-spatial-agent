"""Point & Ask evals.

These items test questions about a specific object the user pointed at. The
agent must bind that pointer to a scene entity, interpret the requested spatial
relation, and compute the answer with Scene API primitives.
"""
from __future__ import annotations

from evals.core import reference
from evals.core.bundle import Item
from evals.core.checks import ProgrammaticCheck, score_single_id, score_value


ITEMS = [
    Item(id="I7", scene="scene11", kind="id", target="obj_000331",
         query="Of all goods within 6 metres of this object, which single object has the largest volume? Give its id.",
         meta={"gt": "local_superlative"}),
    Item(id="I8", scene="scene11", kind="id", target="obj_000413",
         query="What is the nearest object to the east of this one, within 12 metres? Give its id.",
         meta={"gt": "directional_east"}),
    Item(id="I9", scene="scene11", kind="value", target="obj_000322",
         query="How far away, in metres to one decimal, is this object from the nearest aisle?",
         meta={"tol": 0.05, "gt": "aisle_proximity"}),
    Item(id="I11", scene="scene08", kind="value", target="obj_002130",
         query="What percentage of the floor in this object's zone is covered by goods, to one decimal?",
         meta={"tol": 0.05, "gt": "packing"}),
    Item(id="I12", scene="scene14", kind="count", target="obj_000515",
         query="How many objects of this object's class are in the scene?",
         meta={"gt": "class_count"}),
    Item(id="I13", scene="scene14", kind="id", target="obj_000315",
         query="What is the nearest forklift to this object? Give its id.",
         meta={"gt": "nearest_forklift"}),
    Item(id="I14", scene="scene01", kind="value", target="obj_003779",
         query="What is the shortest 1.0 m-wide AMR route length from any dock to this object, in metres to one decimal?",
         meta={"tol": 0.05, "gt": "multi_dock"}),
]


def _gt_local_superlative(s):
    t = s["obj_000331"]
    near = sorted(s.goods().near(t, 6).all(), key=lambda e: (-e.volume, e.id))
    return near[0].id


def _gt_directional(s):
    t = s["obj_000413"]
    east = sorted((e for e in s.objects().all()
                   if e.id != t.id and e.x > t.x and t.distance_to(e) <= 12),
                  key=lambda e: (t.distance_to(e), e.id))
    return east[0].id


def _gt_aisle_proximity(s):
    t = s["obj_000322"]
    a = min(s.aisles(), key=lambda r: (r.distance_to(t), r.name))
    return round(t.distance_to(a), 1)


def _gt_packing(s):
    t = s["obj_002130"]
    z = t.zone
    return round(100 * s.goods().in_(z).coverage_area() / z.area, 1)


def _gt_class_count(s):
    t = s["obj_000515"]
    return s.objects(t.cls).count()


def _gt_nearest_forklift(s):
    t = s["obj_000315"]
    return reference.nearest_to(s.objects("forklift"), t).id


def _gt_multi_dock(s):
    t = s["obj_003779"]
    lengths = [round(r.length_m, 1) for r in
               (s.route(d.name, t, width=1.0) for d in s.docks())
               if r.ok and r.length_m > 1.0]
    return min(lengths)


GT = {
    "local_superlative": _gt_local_superlative,
    "directional_east": _gt_directional,
    "aisle_proximity": _gt_aisle_proximity,
    "packing": _gt_packing,
    "class_count": _gt_class_count,
    "nearest_forklift": _gt_nearest_forklift,
    "multi_dock": _gt_multi_dock,
}


def gt(item, scene) -> object:
    raw = GT[item.meta["gt"]](scene)
    if item.kind == "id":
        return {"ids": [raw], "margin": None}
    return raw


_CHECK_ID = ProgrammaticCheck("point-ask-id", score_single_id)
_CHECK_VALUE = ProgrammaticCheck("point-ask-value", score_value)

_BY_KIND = {"id": _CHECK_ID, "count": _CHECK_VALUE, "value": _CHECK_VALUE}

CHECKS = [_CHECK_ID, _CHECK_VALUE]


def checks_for(item) -> list:
    return [_BY_KIND[item.kind]]
