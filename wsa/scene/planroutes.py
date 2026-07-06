"""Plan route-chaining: the picking vehicle's drive ACROSS a whole plan.

A Scene's ``history()`` is a plan (a lineage of move/pick steps). Each step relocates
a UNIT LOAD, but the Scene actions are TELEPORTS: they fork the world, they do NOT
route the vehicle that would actually carry the load. This module reconstructs that
missing drive with a single CIRCULAR CURSOR (a disk of the vehicle's radius, the same
model ``route()`` inflates the costmap for). It is the cost-and-feasibility view of a
plan, derived purely from ``history()`` + ``route()``, so it never changes world state.

For every step the cursor drives up to TWO legs, each routed on the world as it actually
is at that moment (a move drives both, a pick drives only the approach):

  * ``approach`` : from where the cursor is, to the load's pick approach (its clearest
    short side), routed on the PARENT state (the load is still at its origin, an
    obstacle to drive around).
  * ``carry``    : from that approach to where the load ends up, routed on the PARENT
    state (the drop point is still open floor there). Only a move (or place) has a carry
    leg: it carries the load to its drop point. A pick has NO carry leg, the AMR lifts the
    target in place and the journey ends at the approach, ready to drive off with it.

Because the approach leg is routed on the state left behind by the EARLIER steps, a
unit staged onto the path to a later load, or a restore that forces a drive around a
whole aisle, shows up as a long detour or an unreachable leg: this is the SELF-BLOCK
signal (see ``PlanRoutes.self_blocked``).

    scene.plan_routes(start=None, width=None) -> PlanRoutes

    pr = final_scene.plan_routes()          # cursor starts at the AMR (else the dock nearest the target)
    pr.total_length_m                       # total drive (inf if any leg is unreachable)
    pr.self_blocked()                       # legs that are unreachable or heavily detoured
    render.plan_route_views(final_scene, pr, target)   # per-step top-down frames + cursor
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

import numpy as np

from wsa import config


@dataclass(frozen=True)
class RouteLeg:
    """One drive leg of a plan: the cursor going from ``start`` to ``goal``.

    ``kind`` is ``"approach"`` (empty drive to the load's pick side) or ``"carry"``
    (moving a moved/placed load to its drop; a pick has no carry leg). ``route`` is the
    underlying ``Route`` (proxying ``.ok`` / ``.length_m`` / ``.waypoints``). Points
    are the REQUESTED world (x, y); the realized path is ``route.waypoints``.
    """
    step: int                       # 0-based index into history()
    kind: str                       # "approach" | "carry"
    action: str                     # "move" | "pick" (the step that owns this leg)
    load_id: str                    # the unit load this leg services
    start: tuple[float, float]
    goal: tuple[float, float]
    route: "object"                 # wsa.scene.scene.Route
    #: Metres this leg is lengthened by the plan's OTHER staged drops (never the leg's
    #: own target load): actual length minus the same leg re-routed with those other
    #: drops cleared. 0.0 when nothing self-inflicted; ``inf`` when the staging made an
    #: otherwise-drivable leg unreachable. This is the self-block signal (see
    #: ``PlanRoutes.self_blocked``); ``detour`` (path / straight line) is only a hint.
    self_detour_m: float = 0.0
    #: Actual length / reference-world length (>= 1.0). 1.0 == the plan's other drops cost
    #: this leg nothing; large == the leg drives well around them.
    self_ratio: float = 1.0

    @property
    def ok(self) -> bool:
        return bool(self.route.ok)

    @property
    def length_m(self) -> float:
        """Drive length in metres (``inf`` if the leg is unreachable)."""
        return float(self.route.length_m)

    @property
    def waypoints(self) -> np.ndarray:
        return self.route.waypoints

    @property
    def straight_m(self) -> float:
        """Straight-line start->goal distance (the shortest this leg could ever be)."""
        return float(np.hypot(self.goal[0] - self.start[0], self.goal[1] - self.start[1]))

    @property
    def detour(self) -> float:
        """Path length / straight-line distance: 1.0 is a clear shot, large means the
        cursor had to drive around something (a self-block hint). ``inf`` if unreachable;
        1.0 if start and goal coincide."""
        if not self.ok:
            return float("inf")
        s = self.straight_m
        return self.length_m / s if s > 1e-6 else 1.0

    def __repr__(self) -> str:
        return (f"<RouteLeg step{self.step} {self.action}:{self.kind} {self.load_id} "
                f"ok={self.ok} {self.length_m:.1f}m +{self.self_detour_m:.1f}m self "
                f"x{self.self_ratio:.1f}>")


class PlanRoutes:
    """The chained drive a plan implies: one ``RouteLeg`` list, its total length, and
    the self-blocked/unreachable legs. Value object; iterating yields the legs in drive
    order. Build it with ``scene.plan_routes(...)``, not directly.

    Attributes:
        legs:    the ordered ``RouteLeg`` s (2 per move/place step, 1 per pick step).
        start:   the cursor's origin (the AMR's position, else a dock), as (x, y).
        cursors: the cursor position after EACH plan step, as [(x, y), ...] (len == #steps);
                 ``cursors[k]`` is where the vehicle stands once step k is done.
    """

    def __init__(self, legs: list[RouteLeg], start: tuple[float, float],
                 cursors: list[tuple[float, float]]):
        self.legs = legs
        self.start = start
        self.cursors = cursors

    # ── aggregates ──────────────────────────────────────────────────────────
    @property
    def total_length_m(self) -> float:
        """Total drive over every leg. ``inf`` if ANY leg is unreachable, so ranking
        plans by ``total_length_m`` rejects an infeasible one instead of scoring it
        short (mirrors ``Route.length_m``). Use ``drivable_length_m`` for the finite
        sum of the legs that DO route."""
        return float(sum(leg.length_m for leg in self.legs))

    @property
    def drivable_length_m(self) -> float:
        """Sum of only the legs that route (finite); ignores unreachable legs."""
        return float(sum(leg.length_m for leg in self.legs if leg.ok))

    @property
    def ok(self) -> bool:
        """True iff every leg routes (the whole plan is drivable as sequenced)."""
        return all(leg.ok for leg in self.legs)

    def blocked(self) -> list[RouteLeg]:
        """Legs that did not route at all (goal unreachable at this vehicle width)."""
        return [leg for leg in self.legs if not leg.ok]

    def self_blocked(self, min_added_m: float = 5.0,
                     min_ratio: float = 1.4) -> list[RouteLeg]:
        """Legs that reveal the plan getting in its OWN way: unreachable legs, plus legs
        the plan's OTHER staged drops lengthen by more than ``min_added_m`` metres AND at
        least ``min_ratio`` x (both measured against a reference world with those other
        drops cleared, see ``RouteLeg.self_detour_m``). Requiring both an absolute metres
        gain and a ratio keeps a short leg's noisy ratio, and a long leg's small relative
        gain, from firing. Empty == no self-block."""
        return [leg for leg in self.legs
                if (not leg.ok)
                or (leg.self_detour_m > min_added_m and leg.self_ratio > min_ratio)]

    @property
    def waypoints(self) -> np.ndarray:
        """All legs' waypoints concatenated into one (N, 2) polyline (drive order)."""
        chunks = [leg.waypoints for leg in self.legs if len(leg.waypoints)]
        return np.vstack(chunks) if chunks else np.empty((0, 2), float)

    def cursor_at(self, step: int) -> tuple[float, float]:
        """Cursor position after plan step ``step`` (0-based); ``start`` for step < 0."""
        return self.start if step < 0 else self.cursors[step]

    # ── container protocol ──────────────────────────────────────────────────
    def __iter__(self) -> Iterator[RouteLeg]:
        return iter(self.legs)

    def __len__(self) -> int:
        return len(self.legs)

    def __getitem__(self, k) -> RouteLeg:
        return self.legs[k]

    def __repr__(self) -> str:
        n_bad = len(self.blocked())
        tail = f", {n_bad} unreachable" if n_bad else ""
        length = "inf" if not self.ok else f"{self.total_length_m:.1f}m"
        return f"<PlanRoutes {len(self.legs)} legs, {length}{tail}>"


# ── build (called by Scene.plan_routes) ───────────────────────────────────────

#: Ignore self-block on legs shorter than this: a short leg's ratio is dominated by
#: goal-snap noise, so its detour is not a reliable signal.
MIN_GAP_M = 2.0
#: Only pay for the extra reference-world route when a leg's actual path exceeds this
#: multiple of its straight line. A near-straight leg is not driving around anything, so
#: it cannot be self-blocked and the costly re-route is skipped.
STRAIGHT_PREFILTER = 2.0
_EPS = 1e-6
#: A move landing within this many metres of a load's ORIGIN counts as a RESTORE (the
#: load is back in place, no longer clutter), not a fresh staging.
_RESTORE_TOL_M = 0.5


def _approach_goal(load, width, reach: float) -> tuple[float, float]:
    """The short-side approach point a width-W disk can actually use (measured clearance
    >= W/2), most-open first. Falls back to the load centre for a non-pallet, or when no
    side fits (the leg then reports the obstruction as a detour or unreachable, which is
    the point). ``reach`` is how far in front of the short face the cursor stands; ``width``
    None means the default AMR, whose radius is ``config.ROBOT_RADIUS_M``."""
    if not hasattr(load, "pick_approaches"):
        return (float(load.x), float(load.y))
    need = (width / 2.0) if width is not None else config.ROBOT_RADIUS_M
    sides = load.pick_approaches(reach)                  # measured clearance per short side
    fit = [a for a in sides if a["clearance"] >= need]   # sides the disk can actually use
    # Most-open FITTING side, else the load centre (an occupied point, so the leg routes to
    # the obstruction and reports it as a detour or unreachable). Falling back to sides[0]
    # instead would make this filter a no-op, since sides is sorted most-open first.
    chosen = fit[0] if fit else {"point": (load.x, load.y)}
    px, py = chosen["point"]
    return (float(px), float(py))


def _is_restore(root, load_id, drop) -> bool:
    """True if moving ``load_id`` to ``drop`` puts it back at (about) its ORIGIN (the root
    position): the load stops being clutter and drops out of the staged set."""
    o = root.get(load_id)
    if o is None:
        return False
    return float(np.hypot(drop[0] - o.x, drop[1] - o.y)) <= _RESTORE_TOL_M


def _self_inflicted(state, start, goal, actual_len, straight_len,
                    staged_ids, own_load_id, width):
    """Metres and ratio of detour this leg suffers from the plan's OTHER staged drops
    (NEVER the leg's own target ``own_load_id``: a restore drives straight TO its own
    staged unit, so removing it would route the baseline to an empty spot and falsely
    flag the leg). A cheap pre-filter skips the reference re-route for any leg whose
    REALIZED route is trivially short or barely longer than the straight line."""
    # Gate on the REALIZED route, NOT the straight-line intent: a short-INTENDED leg that balloons
    # around a staged load (a 1.6 m approach that loops 48 m) is exactly the self-block to catch.
    # Only a leg whose ACTUAL route is under MIN_GAP_M is safe to skip (it cannot clear the 5 m gate).
    if actual_len < MIN_GAP_M:
        return 0.0, 1.0
    if actual_len < STRAIGHT_PREFILTER * straight_len:
        return 0.0, actual_len / max(straight_len, _EPS)   # not a candidate; skip the re-route
    clear = state
    for sid in staged_ids:
        if sid == own_load_id:                             # never remove the unit THIS leg targets
            continue
        if clear.get(sid) is not None:
            clear = clear._without(clear[sid])             # free the plan's OTHER drops (analysis)
    ref = clear.route(start, goal, width=width)
    ref_len = ref.length_m if ref.ok else actual_len       # unreachable-in-clear -> no self-inflation
    return max(0.0, actual_len - ref_len), actual_len / max(ref_len, _EPS)


def _make_leg(state, step, kind, action, load_id, start, goal, route,
              staged_ids, width) -> RouteLeg:
    """One ``RouteLeg`` with its reference-world self-block metric filled in. Built even
    when the route failed (``ok`` False, length ``inf``), so the chain never breaks."""
    actual = float(route.length_m)                         # inf when the route failed
    straight = float(np.hypot(goal[0] - start[0], goal[1] - start[1]))
    detour_m, ratio = _self_inflicted(state, start, goal, actual, straight,
                                      staged_ids, load_id, width)
    return RouteLeg(step, kind, action, load_id, start, goal, route,
                    self_detour_m=detour_m, self_ratio=ratio)


def _end(route, fallback: tuple[float, float]) -> tuple[float, float]:
    """The realized end of a route (its last waypoint), or ``fallback`` if it failed."""
    wp = route.waypoints
    if route.ok and len(wp):
        return (float(wp[-1][0]), float(wp[-1][1]))
    return fallback


def _reached(route, goal, tol: float) -> bool:
    """Did the carry actually get the load to its drop, or only near it? A carry's drop is a POINT,
    and ``route()`` has a reachability gate only for ENTITY goals; for a point it lets the planner
    snap an unreachable drop to the nearest drivable cell and report ``ok``. If that cell is farther
    than ``tol`` (the deposit reach) from the intended drop, the AMR cannot set the load down there,
    so the move is not really achievable even though the snapped route looks fine."""
    wp = route.waypoints
    if not route.ok or not len(wp):
        return False
    return float(np.hypot(wp[-1][0] - goal[0], wp[-1][1] - goal[1])) <= tol


def _rest_after_carry(child, route, drop, width) -> tuple[float, float]:
    """Where the AMR actually rests after depositing a load at ``drop``. A forklift places its load
    ahead and reverses; it cannot stand ON the load it just set down, so it stops just short. Walk
    the carry route's waypoints from the end backward and return the last one still clear once the
    load occupies the drop (the disk fits in ``child``'s costmap at this width), i.e. one disk back
    along the true approach direction. Falls back to the route end if it failed or nothing is clear.
    Without this the cursor sits on the dropped load and the next leg has to route AROUND it."""
    wp = route.waypoints
    if not route.ok or not len(wp):
        return _end(route, drop)
    cm = child._costmap_for(width)
    for i in range(len(wp) - 1, -1, -1):
        x, y = float(wp[i][0]), float(wp[i][1])
        if cm.is_free(*cm.to_grid(x, y)):
            return (x, y)
    return _end(route, drop)


def _nearest_dock(scene, target) -> tuple[float, float]:
    """Centre of the dock nearest ``target`` (an Entity/point), or (0, 0) if none."""
    docks = scene.regions("dock")
    if not docks:
        return (0.0, 0.0)
    d = min(docks, key=lambda r: r.distance_to(target))
    return (float(d.center[0]), float(d.center[1]))


def build(final_scene, start=None, width=None, reach: float = 1.0) -> PlanRoutes:
    """Derive the picking vehicle's chained route across ``final_scene``'s plan
    (its ``history()``). See ``Scene.plan_routes`` for the contract."""
    steps = final_scene.history()
    root = final_scene._root

    if width is None and final_scene.amr is not None:
        width = final_scene.amr.width

    # Cursor origin: an explicit start, else the querying AMR's position, else the dock
    # nearest the plan's target (the object it picks, or failing that the first unit it
    # moves).
    if start is not None:
        sp = root._point(start)
        cursor = (float(sp[0]), float(sp[1]))
    elif final_scene.amr is not None:
        cursor = final_scene.amr.pos                  # default: the querying AMR's position
    else:
        picks = [ps for ps in steps if ps.action and ps.action[0] == "pick"]
        anchor_id = (picks[0].action[1] if picks
                     else (steps[0].action[1] if steps else None))
        anchor = root.get(anchor_id) if anchor_id else None
        cursor = _nearest_dock(root, anchor) if anchor is not None else (0.0, 0.0)
    origin = cursor                       # PlanRoutes.start: the resolved (x, y), reused below

    legs: list[RouteLeg] = []
    cursors: list[tuple[float, float]] = []
    # Loads relocated to a NON-origin spot by earlier steps and not yet restored: the
    # clutter the reference world clears (minus each leg's own target) to size self-block.
    staged: set[str] = set()

    for k, ps in enumerate(steps):
        act = ps.action or ()
        child = ps.scene
        parent = child._parent or root
        action, load_id = act[0], act[1]     # action = "move"/"pick" (NOT RouteLeg.kind)
        load = parent.get(load_id)
        if load is None:                      # defensive: skip a malformed step
            cursors.append(cursor)
            continue

        # Approach leg: cursor -> the load's disk-fitting short side, on the PARENT state.
        approach = _approach_goal(load, width, reach)
        r_appr = parent.route(cursor, approach, width=width)
        legs.append(_make_leg(parent, k, "approach", action, load_id,
                              cursor, approach, r_appr, staged, width))
        at = _end(r_appr, approach)          # realized end (snapped goal if the leg failed)

        if action == "pick":
            # No dock delivery: the AMR lifts the target and holds it in place. A pick
            # contributes only its approach leg; the cursor stops at the pick point (where
            # the AMR now stands, holding the target). If this is the last step the journey
            # ends here, ready to drive off.
            cursor = at
            cursors.append(cursor)
            staged.discard(load_id)                   # a pick removes the load from the staged set
            continue

        # "move" / "place": carry to the drop point, routed on the parent with the CARRIED load
        # REMOVED. The load is on the AMR, not in the scene, so it must not block its own path:
        # `parent` leaves its origin occupied and the child snaps the drop, `_without` frees both.
        drop = act[2] if len(act) > 2 else (load.x, load.y)
        goal = (float(drop[0]), float(drop[1]))
        carry_state = parent._without(load)
        r_carry = carry_state.route(at, goal, width=width)
        # A FLOOR drop must be genuinely reachable: the AMR drives the load into that cell, so reject a
        # planner goal-snap to a FAR cell (a boxed slot, e.g. a load parked in front). A STACK drop is
        # EXEMPT: its cell is occupied by the base pallet BY DESIGN, the AMR reaches the base's approach
        # and raises the load on top rather than driving in, so route()'s own snap/ok (does the base's
        # approach exist?) is the right gate. Without this exemption, re-forming a column fails on every
        # unit after the first, since each stacks onto the previous one at the same occupied (x, y).
        child_load = child.get(load_id)
        stacking = child_load is not None and child_load.support() == "stacked"
        if not stacking and not _reached(r_carry, goal, reach):
            r_carry = carry_state._failed_route(goal, width)
        legs.append(_make_leg(carry_state, k, "carry", action, load_id,
                              at, goal, r_carry, staged, width))
        cursor = _rest_after_carry(child, r_carry, goal, width)   # rest BEHIND the load, not on it
        cursors.append(cursor)
        if _is_restore(root, load_id, goal):
            staged.discard(load_id)
        else:
            staged.add(load_id)

    return PlanRoutes(legs, origin, cursors)
