"""The auditable eval record: Item (a suite question), Answer (a typed
agent response), Bundle (one run: item + answer + trace/plan + verdict).

Bundle is the unit every eval suite produces and every scorer consumes.
It serializes to a plain, JSON-able dict via to_dict()/from_dict() so runs
can be written to disk and reloaded for scoring or review.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict


@dataclass(frozen=True)
class Item:
    """One eval question drawn from a suite (the input to a run)."""

    id: str
    scene: str
    query: str
    kind: str
    target: str | None = None
    gt: object = None
    view: tuple | None = None
    view_walks: list | None = None   # walks a suite's walks() hook loads to build this item's View
    meta: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Answer:
    """The agent's response, normalized to typed fields for scoring."""

    text: str
    object_id: str | None
    object_ids: list | None
    value: object | None
    unit: str | None
    verdict: bool | None
    confidence: float | None
    place: list | None
    route_m: float | None
    route_ok: bool | None
    status: str

    @classmethod
    def from_outcome(cls, oc) -> Answer:
        """Build an Answer from an agent Outcome (or any duck-typed equivalent)."""
        place = list(oc.place) if oc.place is not None else None
        if oc.route is not None:
            route_m, route_ok = oc.route.length_m, oc.route.ok
        else:
            route_m, route_ok = None, None
        return cls(
            text=oc.answer,
            object_id=oc.object_id,
            object_ids=oc.object_ids,
            value=oc.value,
            unit=oc.unit,
            verdict=oc.verdict,
            confidence=oc.confidence,
            place=place,
            route_m=route_m,
            route_ok=route_ok,
            status=oc.status,
        )


@dataclass(frozen=True)
class Bundle:
    """One complete, auditable eval run: item + answer + supporting evidence."""

    suite: str
    item: str
    scene: str
    task: str
    run_status: str
    status: str
    answer: Answer
    trace: list
    plan: list
    plan_facts: dict
    flags: list
    errors: list
    gt: object
    elapsed_s: float
    resolution: dict | None = None   # kind=="resolve" items only: point_ask_resolve.resolve()'s
                                      # plain-dict result (see evals/suites/point_ask_resolve.py)

    def to_dict(self) -> dict:
        """Plain, JSON-able dict (answer is nested as a dict, not an Answer)."""
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> Bundle:
        """Reconstruct a Bundle from the dict produced by to_dict()."""
        d = dict(d)
        d["answer"] = Answer(**d["answer"])
        return cls(**d)
