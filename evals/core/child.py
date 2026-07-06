"""The child entrypoint: run the agent on ONE eval item and write the SERIALIZED
bundle (the auditable record parent-side checks and the judge consume) to a
temp-file (`out_path`), so `runner.run_item` can spawn one child per item and
read its result back over a plain JSON channel.

Runs isolated (one Python process per item, via `python -m evals.core.child`) so
a hung agent subprocess never blocks the parent's sweep across a suite: the
parent (`runner.run_item`) SIGKILLs the whole process group on timeout.
"""
from __future__ import annotations

import json
import os
import sys
import time

from wsa import config
from wsa.scene import Entity, Scene, Selection, Stack
from wsa.agent.agent import ClaudeSDKAgent

from evals.core import plan_flags
from evals.core.bundle import Answer, Bundle


def _walks(scene_name: str) -> list | None:
    """The scene's first 3 walkthroughs, enough view coverage for see()/views()."""
    wd = os.path.join(config.DATA_DIR, scene_name, "walkthroughs")
    return sorted(os.listdir(wd))[:3] if os.path.isdir(wd) else None


def _serialize_gt(v):
    """Recursively turn a suite's raw ground truth into a plain JSON-able shape:
    Entity/Stack/Selection collapse to id(s); dicts/lists/tuples recurse; anything
    else (str/int/float/bool/None) passes through unchanged."""
    if isinstance(v, dict):
        return {k: _serialize_gt(x) for k, x in v.items()}
    if isinstance(v, (list, tuple, set)):
        return [_serialize_gt(x) for x in v]
    if isinstance(v, Entity):
        return v.id
    if isinstance(v, Stack):
        return v.members.ids()
    if isinstance(v, Selection):
        return v.ids()
    return v


def build_query(item, scene) -> str:
    """The query text sent to the agent: the item's query (`{t}`-formatted with
    the target id, if any) plus pointer/view context notes the agent needs to
    ground its answer."""
    q = item.query.format(t=item.target) if item.target else item.query
    if item.target:
        q += (f"\n\n[The user pointed at object {item.target} "
              f"(a {scene[item.target].cls}) in the warehouse.]")
    if item.view:
        walk, idx = item.view
        q += f"\n\n[You are viewing camera frame {walk}#{idx} (available as view).]"
    return q


def assemble_bundle(suite_name, item, scene, outcome, elapsed_s: float = 0.0,
                    gt_fn=None) -> Bundle:
    """Build the auditable Bundle for one run: the typed Answer, the truncated
    trace, the committed Plan (the outcome scene's fork lineage), the plan-audit
    facts + flags, any scraped ERROR lines, and the (serialized) ground truth.

    `gt_fn` is the suite's `gt(item, scene)` function (None for suites that need
    no ground truth, e.g. flag-only plan-validity); it is computed HERE, in the
    child, where the live scene exists, and only its serialized result enters
    the bundle."""
    answer = Answer.from_outcome(outcome)
    trace = [
        {
            "thought": (st.thought or "")[:240],
            "code": st.args.get("code", "")[:650],
            "obs": (st.rendered or "")[:300],
            "reasoning": st.reasoning,
        }
        for st in outcome.trace
    ]
    plan = [
        {"act": ps.action[0], "id": ps.action[1] if len(ps.action) > 1 else None, "note": ps.note}
        for ps in outcome.scene.history()
    ] if outcome.scene is not None else []
    plan_facts = plan_flags.audit(outcome.scene, outcome.trace, outcome.route) \
        if outcome.scene is not None else {}
    flags = plan_flags.flags(plan_facts) if plan_facts else []
    errors = [ln for st in trace for ln in st["obs"].splitlines() if ln.startswith("ERROR:")]
    gt = _serialize_gt(gt_fn(item, scene)) if gt_fn else None
    return Bundle(
        suite=suite_name,
        item=item.id,
        scene=item.scene,
        task=item.query,
        run_status="ok",
        status=outcome.status,
        answer=answer,
        trace=trace,
        plan=plan,
        plan_facts=plan_facts,
        flags=flags,
        errors=errors,
        gt=gt,
        elapsed_s=elapsed_s,
    )


def assemble_resolve_bundle(suite_name, item, scene) -> Bundle:
    """Build the Bundle for one `kind=="resolve"` item: NO agent runs. The suite's own
    `resolve(scene, item.target)` (the deterministic click->id simulation, e.g.
    `evals/suites/point_ask_resolve.py`) is computed HERE, in the child, where the
    live scene exists, and its plain-dict result is written into `bundle.resolution`
    for `checks.score_resolve` to read. `status` reflects whether the click resolved
    to anything at all ("solved") or nothing ("no_view"); it is a run-completion
    signal, never a stand-in for `score_resolve`'s own exact-match verdict."""
    from evals.suites import SUITES

    suite = SUITES[suite_name]
    result = suite.resolve(scene, item.target)
    status = "solved" if result is not None else "no_view"
    answer = Answer(text="", object_id=result["resolved"] if result else None,
                    object_ids=None, value=None, unit=None, verdict=None,
                    confidence=None, place=None, route_m=None, route_ok=None,
                    status=status)
    return Bundle(
        suite=suite_name, item=item.id, scene=item.scene, task=item.query,
        run_status="ok", status=status, answer=answer, trace=[], plan=[],
        plan_facts={}, flags=[], errors=[], gt=None, elapsed_s=0.0,
        resolution=result,
    )


def run(suite_name: str, item_id: str, out_path: str) -> None:
    """Solve one item and write its serialized Bundle to `out_path`."""
    from evals.suites import SUITES

    suite = SUITES[suite_name]
    item = next(i for i in suite.ITEMS if i.id == item_id)
    # A suite may pin the exact walks its item needs (e.g. grounding, whose View is
    # built from item.view); otherwise use the generic first-3-walks coverage.
    walks_fn = getattr(suite, "walks", None)
    walks = walks_fn(item) if walks_fn else _walks(item.scene)
    scene = Scene.load(item.scene, walks=walks)

    if item.kind == "resolve":
        # DETERMINISTIC click->id resolution accuracy: no agent involved at all.
        bundle = assemble_resolve_bundle(suite_name, item, scene)
    else:
        query = build_query(item, scene)
        t0 = time.perf_counter()
        outcome = ClaudeSDKAgent(scene, view=item.view).solve(query)
        elapsed_s = time.perf_counter() - t0
        bundle = assemble_bundle(suite_name, item, scene, outcome, elapsed_s=elapsed_s,
                                 gt_fn=getattr(suite, "gt", None))
    with open(out_path, "w") as fh:
        json.dump(bundle.to_dict(), fh)


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2], sys.argv[3])
