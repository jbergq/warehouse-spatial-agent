"""Deterministic predicates over a committed forked plan.

``audit(scene, trace, route)`` walks the scene lineage and records the facts
planning checks need: moves, picks, restored objects, per-step aisle or collision
violations, final violations, route finiteness, and whether the trace used visual
inspection. ``flags(facts)`` turns hard violations into short report strings.
"""
from __future__ import annotations

import math


def audit(scene, trace=(), route=None) -> dict:
    """Deterministic facts about the plan that produced `scene` (its fork
    lineage, `scene.history()`), plus the agent `trace` and (optional)
    `route`. `scene` is the committed leaf state; the root and every
    intermediate fork are recovered from `scene.history()`."""
    facts = {
        "n_steps": len(trace),
        "saw_image": False,
        "moves": [],
        "picked": [],
        "touched": [],
        "restored": [],
        "max_move_m": 0.0,
        "in_aisle": [],
        "collisions": [],
        "step_flags": [],
        "objects": {},
        "route_m": None,
    }
    for st in trace:
        code = (st.args or {}).get("code", "") if hasattr(st, "args") else ""
        if any(t in code for t in ("see(", "views(")):
            facts["saw_image"] = True
    states = [scene._root] + [ps.scene for ps in scene.history()]
    touched: set[str] = set()
    for k, ps in enumerate(scene.history(), start=1):
        if ps.action[0] in ("move", "place") and len(ps.action) > 1:
            oid = ps.action[1]
            a, b = states[k - 1].get(oid), states[k].get(oid)
            if a is not None and b is not None:
                dist = math.dist((a.x, a.y), (b.x, b.y))
                facts["moves"].append({"id": oid, "to": (round(b.x, 1), round(b.y, 1)),
                                        "dist_m": round(dist, 1)})
                facts["max_move_m"] = max(facts["max_move_m"], round(dist, 1))
        step_changed: set[str] = set()
        for change in states[k - 1].diff(states[k]):
            oid = change["id"]
            touched.add(oid)
            step_changed.add(oid)
            if change.get("removed"):
                facts["picked"].append(oid)
        step = {"step": k, "in_aisle": [], "collisions": []}
        for oid in sorted(touched):
            e = states[k].get(oid)
            if e is None:
                continue
            if e.aisle is not None:
                step["in_aisle"].append(oid)
            for g in states[k].goods().near(e, 2.0).all():
                if g.id in touched:
                    continue
                if g.id != oid and e.overlaps(g) and e.bottom < g.top - 0.05 and g.bottom < e.top - 0.05:
                    step["collisions"].append((oid, g.id))
                    break
        if step["in_aisle"] or step["collisions"]:
            facts["step_flags"].append(step)
    facts["picked"] = sorted(set(facts["picked"]))
    facts["touched"] = sorted(touched)
    moved = {m["id"] for m in facts["moves"]}
    for mid in moved:
        e = scene.get(mid)
        if e is None:
            continue
        if e.aisle is not None:
            facts["in_aisle"].append(mid)
        for g in scene.goods().near(e, 2.0).all():         # footprint + z overlap = collision
            if g.id != mid and e.overlaps(g) and e.bottom < g.top - 0.05 and g.bottom < e.top - 0.05:
                facts["collisions"].append((mid, g.id))
                break
    for oid in sorted(touched):
        root_e = scene._root.get(oid)
        final_e = scene.get(oid)
        entry = {
            "present": final_e is not None,
            "root_xy": (round(root_e.x, 2), round(root_e.y, 2)) if root_e else None,
            "final_xy": (round(final_e.x, 2), round(final_e.y, 2)) if final_e else None,
            "root_z": round(root_e.z, 2) if root_e else None,
            "final_z": round(final_e.z, 2) if final_e else None,
        }
        facts["objects"][oid] = entry
        if root_e is not None and final_e is not None:
            if math.dist((root_e.x, root_e.y), (final_e.x, final_e.y)) <= 0.25:
                facts["restored"].append(oid)
    if route is not None:
        facts["route_m"] = route.length_m
    return facts


def flags(facts: dict) -> list[str]:
    """Heuristic warnings from `audit()`'s facts: hints to look closely, not
    a verdict."""
    out = []
    if facts["max_move_m"] > 25:
        out.append(f"FAR-MOVE {facts['max_move_m']}m")
    if facts["in_aisle"]:
        out.append(f"IN-AISLE {facts['in_aisle']}")
    if facts["collisions"]:
        out.append(f"COLLISION {facts['collisions']}")
    for step in facts.get("step_flags", []):
        if step.get("in_aisle"):
            out.append(f"IN-AISLE-STEP{step['step']} {step['in_aisle']}")
        if step.get("collisions"):
            out.append(f"COLLISION-STEP{step['step']} {step['collisions']}")
    if facts["route_m"] is not None and not math.isfinite(facts["route_m"]):
        out.append("ROUTE=inf")
    return out
