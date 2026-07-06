"""Point & Ask click-resolution evals.

This support suite does not run the agent. It simulates a user click in the best
camera view for each target and checks that the same resolver used by the web UI
returns the expected front-most object. Clean items must resolve exactly, while
occluded items must honestly resolve to the visible occluder.
"""
from __future__ import annotations

from wsa import geometry
from wsa.scene import picking, viewsearch as views

from evals.core.bundle import Item
from evals.core.checks import ProgrammaticCheck, score_resolve, score_resolved


SCENE = "scene01"
WALKS = ["001", "002", "004", "006", "007", "008", "009"]

ITEMS = [
    Item(id="R1", scene=SCENE, kind="resolve", target="obj_033180",
         query="Resolve a simulated click on a cleanly visible forklift."),
    Item(id="R2", scene=SCENE, kind="resolve", target="obj_000498",
         query="Resolve a simulated click on a cleanly visible box."),
    Item(id="R3", scene=SCENE, kind="resolve", target="obj_006821",
         query="Resolve a simulated click on a cleanly visible crate."),
    Item(id="R6", scene=SCENE, kind="resolve", target="obj_033226",
         query="Resolve a simulated click on a cleanly visible tote."),
    Item(id="R7", scene=SCENE, kind="resolve", target="obj_033206",
         query="Resolve a simulated click on a cleanly visible pallet truck."),
    Item(id="ADV1", scene=SCENE, kind="resolve", target="obj_004240",
         query="Resolve a simulated click on a pallet occluded by a crate above it."),
    Item(id="ADV2", scene=SCENE, kind="resolve", target="obj_003779",
         query="Resolve a simulated click on a buried base pallet occluded by a load above it."),
]


def resolve(scene, oid: str) -> dict | None:
    vs = views.best_views(scene._raw, oid, k=1)
    if not vs:
        return None
    walk, frame = vs[0].walk, vs[0].frame
    T = scene._raw.walks[walk].T_cw(frame)
    uv, _ = geometry.project(scene._raw.camera.K, T, scene[oid].center[None], optical="gl")
    u, v = float(uv[0, 0]), float(uv[0, 1])
    res = picking.resolve_click(scene, walk, frame, u, v)
    if not res:
        return None
    top = res[0]
    exact = top["id"] == oid
    fallback = top.get("fallback", False)
    return {"clicked": oid, "clicked_cls": scene[oid].cls,
            "resolved": top["id"], "cls": top["cls"],
            "walk": walk, "frame": frame, "u": u, "v": v,
            "exact": exact, "fallback": fallback, "occluded": (not exact) and (not fallback)}


_CHECK_EXACT = ProgrammaticCheck("resolve-exact", score_resolve)
_CHECK_REPORTED = ProgrammaticCheck("resolve-reported", score_resolved)

CHECKS = [_CHECK_EXACT, _CHECK_REPORTED]
_ADV_IDS = {"ADV1", "ADV2"}


def checks_for(item) -> list:
    return [_CHECK_REPORTED if item.id in _ADV_IDS else _CHECK_EXACT]


def walks(item) -> list:
    return WALKS
