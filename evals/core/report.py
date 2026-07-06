"""Score table + per-item auditable JSON logs.

``render_table`` gives a one-glance suite summary: programmatic checks tally
as a plain ``k/n`` pass count, judge checks tally as a `concern`/`poor` count
per rubric dimension across the suite (spec section 5's aggregation: "a real
trend, no false precision", never an average of categorical verdicts).

``write_log`` is the auditable record: one JSON file per run holding, for
every item, the input bundle and every check's verdict (with rationale for
judge results), giving per-item auditable JSON.

``error_report``/``render_error_report`` give the cross-suite ERROR-RATE
signal: every suite's bundle already carries an ``errors`` list (the ``ERROR:
<type>: <msg>`` lines scraped in ``evals.core.child.assemble_bundle``), so
there is no need to re-run the agent over a private corpus, only to
aggregate what every run already produced.
"""
from __future__ import annotations

import json
import os
import time
from collections import Counter
from dataclasses import dataclass, is_dataclass, asdict


@dataclass
class Row:
    """One item's results: the item id and every Check's Verdict/RubricVerdict."""

    item: str
    results: list


def _as_dict(result) -> dict:
    """Faithfully serialize a Verdict or RubricVerdict to a plain dict."""
    return asdict(result) if is_dataclass(result) else dict(result)


def progress_suite_header(suite_name: str, n_items: int) -> str:
    """The banner printed as a suite starts running (before any item), so a long
    silent sweep announces which suite is underway and how many items it will run."""
    unit = "item" if n_items == 1 else "items"
    return f"\n=== {suite_name}: {n_items} {unit} ==="


def progress_start(index: int, total: int, item_id: str) -> str:
    """The left half of one item's live progress line, printed BEFORE the (possibly
    minutes-long) child runs, so the reader can see which item is in flight."""
    return f"  [{index}/{total}] {item_id}"


def progress_result(row: Row, result_dict: dict, elapsed_s: float) -> str:
    """The right half of one item's progress line, printed once the child returns:
    a PASS/FAIL/TIMEOUT/ERROR label + wall time + the item's programmatic k/n and a
    ``judged`` note. The label mirrors render_table's headline gate -- only
    ``programmatic`` checks decide PASS/FAIL; ``signal`` is non-gating and ``judge``
    is annotated, never a pass/fail (see render_table)."""
    status = (result_dict or {}).get("run_status", "ok")
    prog_passed = prog_total = 0
    judged = False
    for result in row.results:
        if result.kind == "programmatic":
            prog_total += 1
            if result.passed:
                prog_passed += 1
        elif result.kind == "judge":
            judged = True

    if status == "timeout":
        label = "TIMEOUT"
    elif status == "error":
        label = "ERROR"
    elif prog_total == 0:
        label = "judged" if judged else "ran"
    else:
        label = "PASS" if prog_passed == prog_total else "FAIL"

    parts = [f"{label:<7} {elapsed_s:6.1f}s"]
    if prog_total:
        parts.append(f"{prog_passed}/{prog_total}")
    if judged and prog_total:
        parts.append("judged")
    return "  ".join(parts)


def render_table(suite_name: str, rows: list, bundles: dict | None = None) -> str:
    """One-glance suite summary: programmatic pass counts (k/n) plus, for
    judge results, a concern/poor tally per rubric dimension across rows.

    A judge-kind result can be a plain ``Verdict`` (no ``.dimensions``) when
    the run failed or timed out before the judge ever produced a rubric.
    That is tallied as a failed run, not crashed on.

    A ``kind == "signal"`` result is a non-gating check: it is tallied on its own
    line, never folded into the `programmatic: k/n` count, so a suite's headline
    correctness tally cannot be inflated by a check that always passes.

    A judge-only suite where every verdict is "good" would otherwise tally
    nothing at all (the concern/poor tallies below are empty by construction),
    rendering a table indistinguishable from "nothing ran". "items judged: N"
    counts the rows that carried a judge-kind result at all (good runs and
    failed runs alike) so the reader can see the run happened."""
    prog_passed = 0
    prog_total = 0
    signal_passed = 0
    signal_total = 0
    judge_failed = 0
    judged_items = 0
    dim_tallies: dict = {}

    for row in rows:
        row_judged = False
        for result in row.results:
            if result.kind == "programmatic":
                prog_total += 1
                if result.passed:
                    prog_passed += 1
            elif result.kind == "signal":
                signal_total += 1
                if result.passed:
                    signal_passed += 1
            elif result.kind == "judge":
                row_judged = True
                dimensions = getattr(result, "dimensions", None)
                if dimensions is None:
                    judge_failed += 1
                    continue
                for dim, dv in dimensions.items():
                    if dv.verdict in ("concern", "poor"):
                        tally = dim_tallies.setdefault(dim, {"concern": 0, "poor": 0})
                        tally[dv.verdict] += 1
        if row_judged:
            judged_items += 1

    # Raw see()-usage across committed-plan items (complements the JUDGED verification_discipline
    # dimension below): plan_facts["saw_image"] is set when the trace called see()/views(). Only
    # plan items carry plan_facts, so this line is absent for non-plan suites (saw_total stays 0).
    bundles = bundles or {}
    saw_used = saw_total = 0
    for row in rows:
        pf = (bundles.get(row.item) or {}).get("plan_facts") or {}
        if pf:
            saw_total += 1
            saw_used += 1 if pf.get("saw_image") else 0

    lines = [f"suite: {suite_name}"]
    if prog_total:
        lines.append(f"programmatic: {prog_passed}/{prog_total} passed")
    if signal_total:
        lines.append(f"tool-axis: {signal_passed}/{signal_total} used the expected primitive")
    if judged_items:
        lines.append(f"items judged: {judged_items}")
    if saw_total:
        lines.append(f"used see()/views(): {saw_used}/{saw_total} plan(s)")
    for dim in sorted(dim_tallies):
        tally = dim_tallies[dim]
        lines.append(f"{dim}: concern={tally['concern']} poor={tally['poor']}")
    if judge_failed:
        lines.append(f"judge: {judge_failed} failed run(s) (no rubric)")
    return "\n".join(lines)


def write_log(suite_name: str, rows: list, log_dir: str, bundles: dict | None = None) -> str:
    """Write one auditable JSON log for this run: every item's input bundle
    and every check's verdict (with rationale). Returns the written path."""
    bundles = bundles or {}
    items = {
        row.item: {
            "bundle": bundles.get(row.item),
            "verdicts": [_as_dict(result) for result in row.results],
        }
        for row in rows
    }
    log = {"suite": suite_name, "items": items}

    os.makedirs(log_dir, exist_ok=True)
    path = os.path.join(log_dir, f"{suite_name}-{time.time_ns()}.json")
    with open(path, "w") as fh:
        json.dump(log, fh, indent=2)
    return path


def _error_type(line: str) -> str:
    """Pull the exception TYPE out of one scraped ``ERROR: <type>: <msg>`` line
    (see ``evals.core.child.assemble_bundle``). Tolerates a malformed line (no
    second colon) by falling back to the whole thing, stripped."""
    parts = line.split(":")
    return parts[1].strip() if len(parts) > 1 else line.strip()


def error_report(bundles: list[dict]) -> dict:
    """Cross-suite ERROR-RATE report: aggregate the ``errors`` list every
    bundle already carries (no re-running the agent, see module docstring)
    into an errored/total step ratio, a Counter of exception types, and the
    offending code -> error snippets.

    Robust to a bundle missing keys entirely: a failed/timed-out child never
    produced a real Bundle (``cli._row_for``'s non-"ok" branch), so it may be
    little more than ``{"run_status": "timeout"}``. ``total_steps`` prefers
    ``plan_facts["n_steps"]``, falling back to the trace length, then 0."""
    total_steps = 0
    errored_steps = 0
    by_type: Counter = Counter()
    snippets: list[dict] = []

    for bundle in bundles:
        bundle = bundle or {}
        errors = bundle.get("errors") or []
        trace = bundle.get("trace") or []

        errored_steps += len(errors)
        for line in errors:
            by_type[_error_type(line)] += 1

        plan_facts = bundle.get("plan_facts") or {}
        n_steps = plan_facts.get("n_steps")
        total_steps += n_steps if n_steps is not None else len(trace)

        for step in trace:
            obs = step.get("obs", "") or ""
            for line in obs.splitlines():
                if line.startswith("ERROR:"):
                    snippets.append({"code": step.get("code", ""), "error": line})

    return {
        "total_steps": total_steps,
        "errored_steps": errored_steps,
        "error_rate": (errored_steps / total_steps) if total_steps else 0.0,
        "by_type": by_type,
        "snippets": snippets,
    }


def render_error_report(agg: dict) -> str:
    """Readable summary block for `error_report`'s aggregate: the errored/total
    ratio as a percentage, the exception-type histogram (most common first),
    and the offending code -> error snippets for a closer look."""
    errored, total = agg["errored_steps"], agg["total_steps"]
    pct = 100 * agg["error_rate"]
    lines = [f"ERROR RATE: {errored}/{total} steps errored ({pct:.0f}%)"]
    for etype, n in agg["by_type"].most_common():
        lines.append(f"  {n:3}  {etype}")
    if agg["snippets"]:
        lines.append("--- offending snippets (code -> error) ---")
        for snip in agg["snippets"]:
            lines.append(f"CODE: {snip['code']}")
            lines.append(f"ERR:  {snip['error']}")
    return "\n".join(lines)
