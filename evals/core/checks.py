"""Check types and typed-field scorers for eval bundles.

Programmatic checks score structured ``Answer`` fields whenever possible, not
incidental numbers or ids in prose. Region names are the one intentional prose
token check because the answer schema has no dedicated region-name field.
"""
from __future__ import annotations

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass

from evals.core.evaluator import Evaluator, RubricVerdict


@dataclass(frozen=True)
class Verdict:
    """The result of scoring one Bundle: a kind tag, pass/fail, and a detail
    string explaining why (for audit/review, not for scoring)."""

    kind: str
    passed: bool
    detail: str


class Check(ABC):
    """One scoring rule, applied to an (Item, Bundle) pair."""

    def __init__(self, name: str, kind: str):
        self.name = name
        self.kind = kind

    @abstractmethod
    def score(self, item, bundle) -> Verdict:
        ...


class ProgrammaticCheck(Check):
    """A Check backed by a plain ``scorer(item, bundle) -> (bool, str)`` function.

    ``kind`` defaults to ``"programmatic"``. Pass ``kind="signal"`` for a
    non-gating check that report rendering should tally separately."""

    def __init__(self, name: str, scorer, kind: str = "programmatic"):
        super().__init__(name, kind=kind)
        self._scorer = scorer

    def score(self, item, bundle) -> Verdict:
        passed, detail = self._scorer(item, bundle)
        return Verdict(self.kind, passed, detail)


class JudgeCheck(Check):
    """A Check backed by the ONE evaluator agent: scores plan/reasoning quality
    over the serialized bundle against the fixed rubric (see evaluator.py)."""

    def __init__(self, name: str, evaluator: Evaluator | None = None):
        super().__init__(name, kind="judge")
        self._evaluator = evaluator or Evaluator()

    def score(self, item, bundle) -> RubricVerdict:
        return self._evaluator.judge(bundle)


# ── typed-field scorer library (Principle A) ─────────────────────────────────

def score_id(item, bundle) -> tuple[bool, str]:
    """Pass if the answer's typed id(s) intersect the ground-truth winner set."""
    gt_ids = set(bundle.gt["ids"])
    got = set(bundle.answer.object_ids or
              ([bundle.answer.object_id] if bundle.answer.object_id else []))
    passed = bool(gt_ids & got)
    return passed, f"got={sorted(got)} gt={sorted(gt_ids)}"


def score_single_id(item, bundle) -> tuple[bool, str]:
    """Pass iff a single typed id in the ground-truth winner set is returned -- OR,
    when the ground truth is itself a tie, the answer names EXACTLY the tied winner
    set. Naming either co-winner answers "which one"; reporting the precise tie is
    equally correct (it is what the tie policy asks of the agent). Hedging stays a
    fail: a multi-id answer that is not exactly the winner set never passes."""
    gt_ids = set(bundle.gt["ids"])
    got = list(bundle.answer.object_ids or
               ([bundle.answer.object_id] if bundle.answer.object_id else []))
    if len(got) == 1:
        return got[0] in gt_ids, f"got={got[0]} gt={sorted(gt_ids)}"
    if got and set(got) == gt_ids:
        return True, f"got the exact tied winner set {sorted(gt_ids)}"
    return False, f"expected one winner or the exact tie set, got={sorted(got)} gt={sorted(gt_ids)}"


def score_id_all(item, bundle) -> tuple[bool, str]:
    """Pass only if the answer's typed id(s) cover EVERY ground-truth id (a subset
    check, not an intersection): the closest-PAIR variant of `score_id`. Naming just
    one of the two closest objects is not "give both ids", so a single correct member
    must FAIL here even though it would pass `score_id`'s any-overlap rule."""
    gt_ids = set(bundle.gt["ids"])
    got = set(bundle.answer.object_ids or
              ([bundle.answer.object_id] if bundle.answer.object_id else []))
    passed = bool(gt_ids) and gt_ids <= got
    return passed, f"got={sorted(got)} gt={sorted(gt_ids)}"


def score_value(item, bundle) -> tuple[bool, str]:
    """Pass if the answer's typed numeric value matches ground truth. Prose is
    NEVER scored here (Principle A): a missing typed value is an automatic fail."""
    if bundle.answer.value is None:
        return False, "no typed value (prose not scored: Principle A)"
    a, b = bundle.answer.value, bundle.gt
    if item.kind == "count":
        passed = a == b
    else:
        tol = item.meta.get("tol", 0.0)
        passed = abs(a - b) <= tol
    return passed, f"got={a} gt={b}"


def score_verdict(item, bundle) -> tuple[bool, str]:
    """Pass if the answer's typed bool verdict matches ground truth."""
    passed = bundle.answer.verdict is not None and bundle.answer.verdict == bundle.gt
    return passed, f"got={bundle.answer.verdict} gt={bundle.gt}"


def score_status(item, bundle) -> tuple[bool, str]:
    """Pass if the run reached the status expected by the item (e.g. a refusal).

    ``expect_status`` is usually a single string, but an item may instead carry a
    set/list/tuple of acceptable statuses when more than one response is honestly
    defensible for it."""
    expect = item.meta["expect_status"]
    accepted = {expect} if isinstance(expect, str) else set(expect)
    passed = bundle.status in accepted
    return passed, f"got={bundle.status} expect={sorted(accepted)}"


def score_flags_empty(item, bundle) -> tuple[bool, str]:
    """Pass if the plan-validity audit raised no flags (far-move, in-aisle,
    collision, non-finite route)."""
    passed = bundle.flags == []
    detail = "no flags" if passed else f"flags={bundle.flags}"
    return passed, detail


def score_place(item, bundle) -> tuple[bool, str]:
    """Pass if the answer carries a typed place point and it lies within the
    expected region (a bbox carried in ``item.meta['bbox']``, if present)."""
    place = bundle.answer.place
    if place is None:
        return False, "no typed place (prose not scored: Principle A)"
    bbox = item.meta.get("bbox")
    if bbox is None:
        return True, f"place={place} (no bbox to check)"
    (x0, y0), (x1, y1) = bbox
    x, y = place[0], place[1]
    passed = (x0 <= x <= x1) and (y0 <= y <= y1)
    return passed, f"place={place} bbox={bbox}"


def score_name(item, bundle) -> tuple[bool, str]:
    """Pass if the ground-truth entity-name token (a zone/aisle/block name, e.g.
    ``"north"`` or ``"aisle_2"``) appears as a whole token in the answer text.

    Names have no dedicated typed ``Answer`` field (unlike ids/values/verdicts),
    so this is the one deliberate prose-token exception the module docstring
    flags. It uses a plain ``\\w``-boundary match, so the name is a whole token
    (``"aisle_2"`` is not matched inside ``"aisle_20"``) while a trailing
    sentence period or comma (``"...in block_37."``) still matches. It does NOT
    use the numeric ``_num_token_match`` guard, whose extra ``.`` boundary would
    wrongly reject a name ending a sentence (block/zone names routinely end in a
    digit)."""
    text = bundle.answer.text or ""
    passed = bool(re.search(rf"(?<!\w){re.escape(str(bundle.gt))}(?!\w)", text))
    return passed, f"gt={bundle.gt!r} text={text!r}"


def score_lane_staged(item, bundle) -> tuple[bool, str]:
    """Pass iff the COMMITTED PLAN (``bundle.plan_facts``, computed by
    ``plan_flags.audit`` over the outcome scene's fork lineage) actually staged
    every load buried on the item's target, NEVER the agent's prose verdict.

    Three geometry facts, all read off the plan:
      1. at least one move happened (``plan_facts["moves"]`` is non-empty);
      2. none of the moved loads landed in an aisle (``plan_facts["in_aisle"]``
         is empty);
      3. the moved ids cover every id in the ground-truth buried-load set
         (``bundle.gt["ids"]``, sized to ``bundle.gt["n_expected"]``).

    This guards against plans that claim success in prose while moving nothing."""
    gt = bundle.gt or {}
    expected = set(gt.get("ids", []))
    n_expected = gt.get("n_expected", len(expected))
    facts = bundle.plan_facts or {}
    moves = facts.get("moves", [])
    if not moves:
        return False, "committed plan has no moves (prose not scored: Principle A)"
    if facts.get("in_aisle"):
        return False, f"a moved load landed in an aisle: {facts['in_aisle']}"
    staged = expected & {m["id"] for m in moves}
    passed = n_expected > 0 and len(staged) == n_expected
    return passed, f"staged={sorted(staged)} expected={sorted(expected)} (n_expected={n_expected})"


def score_resolve(item, bundle) -> tuple[bool, str]:
    """Pass iff the DETERMINISTIC click->id resolution (``bundle.resolution``, written
    by the child's kind=="resolve" branch, never an agent) resolved EXACTLY to the
    pointed-at object. A missing resolution (an unresolvable click) and an occluded
    resolution (the click landed on a different, occluding object) both FAIL here,
    each with its own detail string, so neither is a silent pass (see
    evals/suites/point_ask_resolve.py's adversarial/occluded corpus)."""
    r = bundle.resolution
    if r is None:
        return False, "no resolution: object not visible/resolvable in any view"
    passed = r.get("exact") is True
    detail = (f"clicked={r.get('clicked')} resolved={r.get('resolved')} "
              f"exact={r.get('exact')} fallback={r.get('fallback')} "
              f"occluded={r.get('occluded')}")
    return passed, detail


def score_resolved(item, bundle) -> tuple[bool, str]:
    """Pass iff the click resolved to SOMETHING but NOT exactly to the pointed-at
    object: the correct outcome for a genuinely occluded/buried target, where the
    resolver should surface the occluding load, never silently claim exact on a
    hidden object. So a total resolution failure (None) FAILS, and a dangerous
    exact-on-a-buried-object also FAILS; only an honest occluded/fallback passes."""
    r = bundle.resolution
    if r is None:
        return False, "no resolution: occluded click should still surface the occluder"
    passed = r.get("exact") is not True
    detail = (f"clicked={r.get('clicked')} resolved={r.get('resolved')} "
              f"exact={r.get('exact')} occluded={r.get('occluded')}")
    return passed, detail


def argset(items, key, want="max"):
    """Return (set of ids achieving the extreme value, margin to runner-up)."""
    scored = sorted(((key(x), x.id) for x in items), reverse=(want == "max"))
    best = scored[0][0]
    winners = {i for v, i in scored if v == best}
    runner = next((v for v, _ in scored if v != best), None)
    margin = None if runner is None else abs(best - runner)
    return winners, margin


def _num_token_match(n, text) -> bool:
    """Numeric-token guard: matches ``n`` as a standalone token in ``text``,
    not as a substring of a decimal (``2.5``) or an id (``dock_2``). It guards
    on both a ``\\w`` boundary (so ``n`` is not part of a word or id) and a
    ``\\d.`` boundary (so ``n`` is not part of a longer number), since a single
    numeric token can be hazarded by both. Used ONLY by name-scoring and the
    opt-in prose fallback, never by score_value."""
    return bool(re.search(rf"(?<![\w.]){re.escape(str(n))}(?![\w.])", text))
