"""View grounding evals.

These items test whether the agent can map camera-frame language to the correct
3D scene entity. Ground truth is computed from ``View`` geometry, and scoring
requires one precise typed object id.
"""
from __future__ import annotations

from wsa.scene.view import View

from evals.core.bundle import Item
from evals.core.checks import ProgrammaticCheck, score_single_id


_WALK = "009"
_VIEW_WALKS = [_WALK]

ITEMS = [
    Item(id="G1", scene="scene01", kind="id", view=(_WALK, 1490), view_walks=_VIEW_WALKS,
         query="What is the single object directly in front of you?",
         meta={"gt": "front"}),
    Item(id="G2", scene="scene01", kind="id", view=(_WALK, 1870), view_walks=_VIEW_WALKS,
         query="What is the nearest pallet you can see?",
         meta={"gt": "nearest_pallet"}),
    Item(id="G3", scene="scene01", kind="id", view=(_WALK, 2260), view_walks=_VIEW_WALKS,
         query="What is the nearest forklift you can see?",
         meta={"gt": "nearest_forklift"}),
    Item(id="G4", scene="scene02", kind="id", view=(_WALK, 875), view_walks=_VIEW_WALKS,
         query="What is the nearest forklift you can see?",
         meta={"gt": "nearest_forklift"}),
    Item(id="G5", scene="scene02", kind="id", view=(_WALK, 2380), view_walks=_VIEW_WALKS,
         query="What is the nearest pallet you can see?",
         meta={"gt": "nearest_pallet"}),
    Item(id="G6", scene="scene02", kind="id", view=(_WALK, 200), view_walks=_VIEW_WALKS,
         query="What is the single object directly in front of you?",
         meta={"gt": "front"}),
]


def _front(v):
    return (v.objects().where(lambda e: abs(v.bearing(e)) < 20)
            .sorted(lambda e: v.distance(e)).first())


def _nearest(cls):
    return lambda v: v.objects().of_class(cls).sorted(lambda e: v.distance(e)).first()


GT = {
    "front": _front,
    "nearest_pallet": _nearest("pallet"),
    "nearest_forklift": _nearest("forklift"),
}


CHECKS = [ProgrammaticCheck("grounding-id", score_single_id)]


def gt(item, scene) -> dict:
    v = View(scene, *item.view)
    e = GT[item.meta["gt"]](v)
    return {"ids": [e.id if e is not None else None], "margin": None}


def walks(item) -> list:
    return item.view_walks
