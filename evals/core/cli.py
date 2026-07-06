"""The `evals` command: run a suite end-to-end and print a score table + audit log.

    uv run evals --list                     # list registered suites
    uv run evals grounding                  # run every item in the suite
    uv run evals grounding --items G1,G2     # run a subset
    uv run evals grounding --hard            # only tier-5 (hardest) items
    uv run evals --all                       # run every suite + a cross-suite
                                              # ERROR-RATE report (report.error_report)

For each selected item the parent spawns one isolated child
(`python -m evals.core.child <suite> <item> <out>`) via runner.run_item, which
SIGKILLs a hung child on timeout and hands back the child's serialized Bundle (or a
run_status=error/timeout dict). The parent rebuilds the Bundle, runs the suite's
CHECKS, and collects a report.Row per item; a run that never produced a Bundle
counts as a failed check (honest denominator), it is not silently dropped.
"""
from __future__ import annotations

import argparse
import os
import sys
import tempfile

from evals.core import report, runner
from evals.core.bundle import Bundle
from evals.core.checks import Verdict
from evals.suites import SUITES

PER_ITEM_TIMEOUT = 480.0   # seconds hard timeout per child (matches the bench convention)


def _select(items, only, hard):
    """Filter suite items by an optional --items id set and, when --hard, to tier 5."""
    if only:
        want = {s for s in only.split(",") if s}
        items = [it for it in items if it.id in want]
    if hard:
        items = [it for it in items if it.meta.get("tier") == 5]
    return items


def _checks_for(suite, item) -> list:
    """The checks to run against one item. A mixed-kind suite, such as spatial_qa, whose
    items span id/count/value/name) exposes checks_for(item) so each item is scored by
    only its kind-appropriate Check. A single-kind suite has no such hook and its
    flat CHECKS list applies uniformly."""
    checks_for = getattr(suite, "checks_for", None)
    return checks_for(item) if checks_for else suite.CHECKS


def _score_one(chk, item, bundle):
    """Run one check, guarded: a check raising (e.g. JudgeCheck.score ->
    Evaluator.parse's ValueError on malformed, stochastic judge JSON) must degrade
    to a failed Verdict, not blow up the item loop in _run_suite -- render_table and
    write_log run AFTER that loop, so an unguarded raise would lose the whole run's
    audit log, not just the one item's score."""
    try:
        return chk.score(item, bundle)
    except Exception as exc:
        return Verdict(chk.kind, False, f"score error: {exc!r}")


def _row_for(suite, item, result_dict) -> tuple:
    """Score one child result. On a completed run rebuild the Bundle and run the
    item's checks (see _checks_for); on a failed/timed-out run emit a failed verdict
    per check so the item still counts. Returns (report.Row, bundle_dict_for_the_log)."""
    checks = _checks_for(suite, item)
    if result_dict.get("run_status") == "ok":
        bundle = Bundle.from_dict(result_dict)
        results = [_score_one(chk, item, bundle) for chk in checks]
        return report.Row(item.id, results), bundle.to_dict()
    status = result_dict.get("run_status", "error")
    results = [Verdict(chk.kind, False, f"run {status}") for chk in checks]
    return report.Row(item.id, results), result_dict


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="evals", description="Run a warehouse-agent eval suite.")
    p.add_argument("suite", nargs="?", help="suite name (see --list)")
    p.add_argument("--all", action="store_true", dest="all_suites",
                   help="run every registered suite and print a cross-suite "
                        "ERROR-RATE report on top of each suite's own table")
    p.add_argument("--items", default=None, help="comma-separated item ids, e.g. G1,G2")
    p.add_argument("--hard", action="store_true", help="only tier-5 (hardest) items")
    p.add_argument("--list", action="store_true", dest="list_suites", help="list suites and exit")
    p.add_argument("--timeout", type=float, default=PER_ITEM_TIMEOUT,
                   help="per-item hard timeout in seconds")
    p.add_argument("--log-dir", default="eval-logs", help="directory for the audit JSON log")
    return p


def _scene_downloaded(scene: str) -> bool:
    """True if `scene` is on disk (a non-empty walkthroughs/ dir), matching the child's own walk
    discovery. Cases for a not-downloaded scene are skipped rather than run-then-errored."""
    from wsa import config
    wd = os.path.join(config.DATA_DIR, scene, "walkthroughs")
    return os.path.isdir(wd) and bool(os.listdir(wd))


def _progress(msg: str, *, end: str = "\n") -> None:
    """Emit a live progress line to stderr (flushed), so a long silent sweep shows
    which suite/item is in flight. stdout is left for the score table + `log:` path
    that downstream tooling may capture; `2>/dev/null` still yields a clean report."""
    print(msg, end=end, file=sys.stderr, flush=True)


def _run_suite(suite_name: str, args) -> list:
    """Run every selected item of one suite, print its score table + audit log
    (unchanged single-suite behavior), and return the bundle dicts produced
    (for `--all`'s cross-suite error_report; empty entries are still included
    so a failed/timed-out run is counted, not silently dropped)."""
    suite = SUITES[suite_name]
    items = _select(suite.ITEMS, args.items, args.hard)

    # A partial download would make every case for a not-downloaded scene ERROR in its child; skip
    # those up front so the rest still run, and report what was left out so the run reads as incomplete.
    runnable, skipped_scenes = [], set()
    for item in items:
        if _scene_downloaded(item.scene):
            runnable.append(item)
        else:
            skipped_scenes.add(item.scene)

    _progress(report.progress_suite_header(suite_name, len(runnable)))
    rows, bundles = [], {}
    with tempfile.TemporaryDirectory(prefix="evals-") as tmp:
        for i, item in enumerate(runnable, 1):
            _progress(report.progress_start(i, len(runnable), item.id) + " ... ", end="")
            out_path = os.path.join(tmp, f"{item.id}.json")
            child_cmd = [sys.executable, "-m", "evals.core.child", suite_name, item.id, out_path]
            result_dict, elapsed = runner.run_item(child_cmd, out_path, args.timeout)
            row, bundle_dict = _row_for(suite, item, result_dict)
            rows.append(row)
            bundles[item.id] = bundle_dict
            _progress(report.progress_result(row, result_dict, elapsed))

    print(report.render_table(suite_name, rows, bundles=bundles))
    if skipped_scenes:
        print(f"! skipped {len(items) - len(runnable)} case(s) needing {len(skipped_scenes)} "
              f"not-downloaded scene(s): {', '.join(sorted(skipped_scenes))}\n"
              f"  download for full coverage: uv run python scripts/download.py --scene <name>")
    log_path = report.write_log(suite_name, rows, args.log_dir, bundles=bundles)
    print(f"log: {log_path}")
    return list(bundles.values())


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)

    if args.list_suites:
        for name in SUITES:
            print(name)
        return 0

    if args.all_suites:
        suite_names = sorted(SUITES)
    else:
        if args.suite is None or args.suite not in SUITES:
            print(f"unknown suite {args.suite!r}; choose from {sorted(SUITES)}", file=sys.stderr)
            return 2
        suite_names = [args.suite]

    all_bundles = []
    for suite_name in suite_names:
        all_bundles.extend(_run_suite(suite_name, args))

    if args.all_suites:
        print(report.render_error_report(report.error_report(all_bundles)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
