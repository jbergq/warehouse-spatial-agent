"""Shared reference helpers used by eval suites.

These functions compute deterministic spatial facts for retrieval, routing,
pickability, and staging-lane placement. They keep repeated ground-truth logic
in one place while the suite files keep their item lists easy to inspect.
"""
from __future__ import annotations


def biggest_pallet_stack(s):
    """Base of the pallet with the largest GENUINE stack on top (support-aware; a rack
    column is not a stack). Tie-break smallest base.id. Sorts bases by cheap positional
    column height and only pays the stack_above() walk on bases that could still win
    (stack_above() <= column height - 1), so it doesn't score every stack in the scene."""
    winners, best = [], -1
    for st in sorted(s.stacks("pallet"), key=lambda st: len(st), reverse=True):
        if len(st) - 1 < best:          # sorted desc -> nothing left can reach `best`
            break
        n = st.base.stack_above().count()
        if n > best:
            winners, best = [st.base], n
        elif n == best:
            winners.append(st.base)
    return sorted(winners, key=lambda b: b.id)[0]


def nearest_to(sel, target):
    return min(sel.all(), key=lambda e: (e.distance_to(target), e.id), default=None)


def offload(s, t):
    """Lift every pallet-load on `t` onto collision-aware open floor; return the
    post-offload scene (mirrors the agent's retrieve cycle)."""
    cur = s
    above = t.stack_above().sorted(lambda e: e.z, desc=True).all()
    for p in above:
        spot = cur.free_space(clearance=0.6).place(cur[p.id].width, cur[p.id].length)
        cur = cur.move(cur[p.id], spot)
    return cur


def clear_approaches(e, w=1.0):
    """Short-side approaches with enough open floor (evidence -> the agent's own check)."""
    return [a for a in e.pick_approaches(w) if a["clearance"] >= w]


def pickable(e, w=1.0):
    """Composed unit-load pickability: no SEPARATE pallet-load on top (own cargo moves
    with it) AND a short side clears the vehicle."""
    return (not e.stack_above().exists()) and bool(clear_approaches(e, w))


def nearest_dock(s, e):
    return min(s.docks(), key=lambda d: (d.distance_to(e), d.name))


def retrieval_plan(scene, target_id, width=1.0) -> dict:
    """Ground-truth retrieval facts for `target_id`.

    The result includes blocker count, nearest dock, pickability once blockers are
    offloaded, and the route length from that dock to the pick approach.
    """
    t = scene[target_id]
    n = t.stack_above().count()
    cur = offload(scene, t)
    dock = nearest_dock(scene, t)
    appr = clear_approaches(cur[t.id], width)
    pp = appr[0]["point"] if appr else None
    pick = pickable(cur[t.id], width)
    r = cur.route(dock.name, pp or t, width=width)
    return {"target": t.id, "cls": t.cls, "n": n, "dock": dock.name, "pickable": pick,
            "route_ok": r.ok, "route_m": round(r.length_m, 1),
            "ok": n >= 1 and (r.ok or not pick)}


def lane_for(scene, target, within=None):
    """Return the staging Lane and search Field for a target's buried loads.

    The lane is a row if it fits the search field, otherwise a compact queue.
    `within` scopes the search to one region; None searches the whole scene.
    """
    units = target.stack_above().sorted(lambda e: e.z, desc=True)
    field = scene.free_space(within=within, clearance=0.6)
    row = scene.lane(units, pack="row")
    lane = row if field.fits(*row.size) else scene.lane(units, pack="queue")
    return lane, field


def stage_lane(scene, target, within=None):
    """Stage every pallet-load stacked on `target` into a tidy open-floor lane."""
    lane, field = lane_for(scene, target, within=within)
    return lane.place(field, near=target, avoid=scene.aisles())
