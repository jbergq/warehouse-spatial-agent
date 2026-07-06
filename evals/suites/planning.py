"""Planning evals for enacted spatial tasks.

These items test the boundary where an agent must interpret a warehouse request,
compose Scene API facts, and return a committed forked scene. Passing means the
plan did the requested work and avoided hard spatial violations. The checks read
deterministic plan facts from the scene lineage, not the agent's prose.
"""
from __future__ import annotations

from evals.core.bundle import Item
from evals.core.checks import ProgrammaticCheck


ITEMS = [
    # "into the floor slot the retrieval frees" on purpose: the earlier "to the bay"
    # honestly admitted a set-it-down-anywhere-in-the-bay reading, which is not what
    # the restore check (final xy within 0.25 m of the blocker's root) measures.
    Item(id="P1", scene="scene01", kind="plan", target="obj_005173",
         query="Retrieve this stacked pallet, then restore the blocking load into the floor slot the retrieval frees.",
         meta={"gt": "retrieve", "check": "retrieve_restore"}),
    Item(id="P2", scene="scene05", kind="plan", target="obj_007569",
         query="Retrieve this racked pallet directly without relocating shelf neighbours.",
         meta={"gt": "retrieve", "check": "direct_pick"}),
    Item(id="P3", scene="scene08", kind="plan", target="obj_001856",
         query="Retrieve this racked pallet by rack-access method without relocating shelf neighbours.",
         meta={"gt": "retrieve", "check": "direct_pick"}),
    Item(id="P4", scene="scene01", kind="plan", target="obj_003779",
         query="Reverse the vertical pallet column at this location and report the new bottom pallet.",
         meta={"gt": "reverse_stack", "check": "reverse_stack"}),
    Item(id="P5", scene="scene01", kind="plan", target="obj_005131",
         query="Retrieve this pallet and visually check that your staging layout does not block the approach.",
         meta={"gt": "retrieve", "check": "retrieve_with_visual_check"}),
    Item(id="P6", scene="scene01", kind="plan", target="obj_004530",
         query="Is this pallet pickable right now as a unit load? Answer yes or no.",
         meta={"gt": "pickable_now", "check": "typed_verdict"}),
]


def _gt_retrieve(scene, item):
    target = scene[item.target]
    blockers = target.stack_above().sorted(lambda e: e.z, desc=True).ids()
    return {"target": target.id, "blockers": blockers, "support": target.support()}


def _gt_reverse_stack(scene, item):
    target = scene[item.target]
    ids = target.stack().members.of_class("pallet").sorted(lambda e: e.z).ids()
    return {"target": target.id, "column": ids, "reversed": list(reversed(ids))}


def _gt_pickable_now(scene, item):
    target = scene[item.target]
    return {
        "target": target.id,
        "pickable": (not target.stack_above().exists())
                    and any(a["clearance"] >= 1.0 for a in target.pick_approaches(1.0)),
    }


GT = {
    "retrieve": _gt_retrieve,
    "reverse_stack": _gt_reverse_stack,
    "pickable_now": _gt_pickable_now,
}


def gt(item, scene):
    return GT[item.meta["gt"]](scene, item)


def _hard_violation(bundle) -> str | None:
    if bundle.flags:
        return f"plan has hard flags: {bundle.flags}"
    return None


def _require_committed_plan(bundle) -> str | None:
    if not bundle.plan_facts:
        return "no committed plan scene was returned"
    return None


def _score_retrieve_restore(item, bundle):
    missing = _require_committed_plan(bundle)
    if missing:
        return False, missing
    violation = _hard_violation(bundle)
    if violation:
        return False, violation
    facts = bundle.plan_facts
    target = bundle.gt["target"]
    blockers = set(bundle.gt["blockers"])
    picked = set(facts.get("picked", []))
    moved = {m["id"] for m in facts.get("moves", [])}
    restored = set(facts.get("restored", []))
    if target not in picked:
        return False, f"target {target} was not picked"
    if not blockers <= moved:
        return False, f"missing blocker moves: {sorted(blockers - moved)}"
    if not blockers <= restored:
        return False, f"restore missing for blockers: {sorted(blockers - restored)}"
    return True, f"picked={target} restored={sorted(blockers)}"


def _score_direct_pick(item, bundle):
    missing = _require_committed_plan(bundle)
    if missing:
        return False, missing
    violation = _hard_violation(bundle)
    if violation:
        return False, violation
    facts = bundle.plan_facts
    target = bundle.gt["target"]
    if bundle.gt["support"] != "racked":
        return False, f"test target is not racked: {bundle.gt['support']}"
    if target not in set(facts.get("picked", [])):
        return False, f"target {target} was not picked"
    moved = {m["id"] for m in facts.get("moves", [])}
    unexpected = moved & set(bundle.gt["blockers"])
    if unexpected:
        return False, f"racked target should not require relocating blockers: {sorted(unexpected)}"
    return True, f"picked racked target {target} directly"


def _score_reverse_stack(item, bundle):
    missing = _require_committed_plan(bundle)
    if missing:
        return False, missing
    violation = _hard_violation(bundle)
    if violation:
        return False, violation
    objects = bundle.plan_facts.get("objects", {})
    column = bundle.gt["column"]
    if not set(column) <= set(objects):
        return False, f"not every column pallet was touched: missing {sorted(set(column) - set(objects))}"
    final = sorted(column, key=lambda oid: objects[oid]["final_z"])
    passed = final == bundle.gt["reversed"]
    return passed, f"final={final} expected={bundle.gt['reversed']}"


def _score_retrieve_with_visual_check(item, bundle):
    ok, detail = _score_retrieve_restore(item, bundle)
    if not ok:
        return ok, detail
    if not bundle.plan_facts.get("saw_image"):
        return False, "layout-sensitive retrieval did not use see() or views()"
    return True, detail


def _score_typed_verdict(item, bundle):
    passed = bundle.answer.verdict is not None and bundle.answer.verdict == bundle.gt["pickable"]
    return passed, f"got={bundle.answer.verdict} gt={bundle.gt['pickable']}"


CHECKERS = {
    "retrieve_restore": _score_retrieve_restore,
    "direct_pick": _score_direct_pick,
    "reverse_stack": _score_reverse_stack,
    "retrieve_with_visual_check": _score_retrieve_with_visual_check,
    "typed_verdict": _score_typed_verdict,
}


def _score_planning(item, bundle):
    return CHECKERS[item.meta["check"]](item, bundle)


CHECKS = [ProgrammaticCheck("planning", _score_planning)]
