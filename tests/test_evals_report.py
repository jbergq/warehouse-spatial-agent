import json
from collections import Counter

from evals.core import report
from evals.core.checks import Verdict
from evals.core.evaluator import RubricVerdict, DimensionVerdict, RUBRIC_DIMENSIONS


def test_progress_suite_header_names_suite_and_item_count():
    header = report.progress_suite_header("frontier", 7)
    assert "frontier" in header
    assert "7 items" in header


def test_progress_suite_header_singular_item():
    # one item must read "1 item", not "1 items".
    assert "1 item" in report.progress_suite_header("frontier", 1)
    assert "1 items" not in report.progress_suite_header("frontier", 1)


def test_progress_start_shows_position_and_item_id():
    line = report.progress_start(1, 7, "F1")
    assert "[1/7]" in line
    assert "F1" in line


def test_progress_result_passing_programmatic_run():
    row = report.Row("F1", [Verdict("programmatic", True, "")])
    line = report.progress_result(row, {"run_status": "ok"}, 12.4)
    assert "PASS" in line
    assert "1/1" in line
    assert "12.4s" in line


def test_progress_result_failing_programmatic_run():
    row = report.Row("F2", [Verdict("programmatic", False, "wrong id")])
    line = report.progress_result(row, {"run_status": "ok"}, 3.0)
    assert "FAIL" in line
    assert "0/1" in line


def test_progress_result_timeout_run_is_marked_timeout():
    # A timed-out child yields run_status=timeout and _row_for emits a failed
    # verdict per check; the progress line must surface TIMEOUT, not a bare FAIL.
    row = report.Row("F4", [Verdict("programmatic", False, "run timeout")])
    line = report.progress_result(row, {"run_status": "timeout"}, 480.0)
    assert "TIMEOUT" in line


def test_progress_result_judge_run_notes_it_was_judged():
    dv = {d: DimensionVerdict("good", "grounded", []) for d in RUBRIC_DIMENSIONS}
    row = report.Row("P1", [RubricVerdict("judge", dv)])
    line = report.progress_result(row, {"run_status": "ok"}, 30.0)
    assert "judged" in line


def test_render_table_tallies_programmatic_and_judge():
    prog = [report.Row("G1", [Verdict("programmatic", True, "")]),
            report.Row("G2", [Verdict("programmatic", False, "wrong id")])]
    table = report.render_table("grounding", prog)
    assert "1/2" in table            # 1 of 2 passed


def test_render_table_tallies_signal_separately_from_programmatic():
    # A mix of one gating "programmatic" pass and one non-gating "signal" pass must
    # report "programmatic: 1/1" (NOT 2/2: the signal must not inflate the k/n
    # correctness tally) plus its own separate tool-axis line.
    rows = [report.Row("C1", [Verdict("programmatic", True, ""),
                               Verdict("signal", True, "diagnostic=True")])]
    table = report.render_table("planning", rows)
    assert "programmatic: 1/1" in table
    assert "programmatic: 2/2" not in table
    assert "tool-axis: 1/1" in table


def test_render_table_handles_failed_judge_run_without_dimensions():
    # A judge suite whose run failed/timed out logs a plain Verdict (no
    # .dimensions), not a RubricVerdict. render_table must not crash on it.
    rows = [report.Row("T1", [Verdict("judge", False, "timeout")])]
    table = report.render_table("judge_audit", rows)
    assert "judge_audit" in table
    # the failed run still counts as an attempted judgement, so it is visible even
    # though it produced no rubric (see the "items judged" tests below).
    assert "items judged: 1" in table


def test_render_table_shows_items_judged_count_even_when_every_verdict_is_good():
    # A judge-only suite where every verdict is "good" must not render an
    # almost-empty table (just "suite: X") indistinguishable from "nothing ran":
    # "items judged: N" makes the run visible even with zero concern/poor tallies.
    dv = {d: DimensionVerdict("good", "grounded", []) for d in RUBRIC_DIMENSIONS}
    rows = [report.Row("T1", [RubricVerdict("judge", dv)]),
            report.Row("T2", [RubricVerdict("judge", dv)])]
    table = report.render_table("judge_audit", rows)
    assert "items judged: 2" in table


def test_render_table_omits_items_judged_line_for_a_programmatic_only_suite():
    rows = [report.Row("G1", [Verdict("programmatic", True, "")])]
    table = report.render_table("grounding", rows)
    assert "items judged" not in table


def test_write_log_persists_bundle_verdict_and_rationale(tmp_path):
    dv = {d: DimensionVerdict("concern", "r", ["c"]) for d in RUBRIC_DIMENSIONS}
    rows = [report.Row("T1", [RubricVerdict("judge", dv)])]
    bundles = {"T1": {"task": "Retrieve it.", "flags": []}}
    path = report.write_log("judge_audit", rows, str(tmp_path), bundles=bundles)
    data = json.load(open(path))
    assert data["items"]["T1"]["bundle"]["task"] == "Retrieve it."
    assert data["items"]["T1"]["verdicts"][0]["dimensions"]["reasoning_soundness"]["rationale"] == "r"


def test_error_report_aggregates_errored_and_total_steps():
    # bundle.errors is scraped by child.assemble_bundle as full "ERROR: <type>: <msg>"
    # lines; error_report must aggregate the ratio and a type histogram across ALL
    # bundles from a run (no re-running the agent, just reading what's already there).
    b1 = {"errors": ["ERROR: KeyError: missing", "ERROR: ValueError: bad"],
          "plan_facts": {"n_steps": 4}, "trace": []}
    b2 = {"errors": [], "plan_facts": {"n_steps": 3}, "trace": []}

    agg = report.error_report([b1, b2])

    assert agg["errored_steps"] == 2
    assert agg["total_steps"] == 7
    assert agg["error_rate"] == 2 / 7
    assert agg["by_type"] == Counter({"KeyError": 1, "ValueError": 1})


def test_error_report_is_robust_to_missing_keys():
    # A failed/timed-out child never produced a Bundle at all (cli._row_for's
    # run_status!="ok" branch): no "errors", no "plan_facts", no "trace". Must not
    # crash, and must not silently claim a 0% error rate on zero denominator either.
    ok = {"errors": ["ERROR: RuntimeError: boom"], "trace": [
        {"code": "x = 1/0", "obs": "ERROR: RuntimeError: boom", "reasoning": ""},
    ]}
    failed = {"run_status": "timeout"}

    agg = report.error_report([ok, failed])

    assert agg["errored_steps"] == 1
    assert agg["total_steps"] == 1          # falls back to len(trace) when no plan_facts
    assert agg["by_type"] == Counter({"RuntimeError": 1})
    assert agg["snippets"] == [{"code": "x = 1/0", "error": "ERROR: RuntimeError: boom"}]

    empty = report.error_report([])
    assert empty["total_steps"] == 0
    assert empty["error_rate"] == 0.0


def test_render_error_report_is_readable():
    agg = report.error_report(
        [{"errors": ["ERROR: KeyError: missing"], "plan_facts": {"n_steps": 2}, "trace": []}]
    )
    text = report.render_error_report(agg)
    assert "1/2" in text
    assert "KeyError" in text


def test_row_for_survives_a_check_that_raises_mid_loop(tmp_path):
    # I1: a stochastic judge error (JudgeCheck.score -> Evaluator.parse raising
    # ValueError on malformed judge JSON) must degrade to a failed row, not blow up
    # the whole item loop: cli._row_for wraps each chk.score() call so render_table/
    # write_log (which run AFTER the loop, see cli._run_suite) still execute and the
    # run's audit log is not lost.
    from evals.core import cli
    from evals.core.bundle import Answer, Bundle, Item

    class _BoomCheck:
        kind = "judge"

        def score(self, item, bundle):
            raise ValueError("malformed judge json")

    class _FakeSuite:
        CHECKS = [_BoomCheck()]

    item = Item(id="T1", scene="scene01", query="q", kind="judge")
    ans = Answer(text="", object_id=None, object_ids=None, value=None, unit=None,
                 verdict=None, confidence=None, place=None, route_m=None, route_ok=None,
                 status="solved")
    result_dict = Bundle(suite="fake", item="T1", scene="scene01", task="q",
                          run_status="ok", status="solved", answer=ans, trace=[], plan=[],
                          plan_facts={}, flags=[], errors=[], gt=None, elapsed_s=0.0).to_dict()

    row, bundle_dict = cli._row_for(_FakeSuite(), item, result_dict)

    assert len(row.results) == 1
    v = row.results[0]
    assert v.kind == "judge"
    assert v.passed is False
    assert "score error" in v.detail

    # the log still writes: the failure degrades to a row, it never propagates.
    log_path = report.write_log("fake", [row], str(tmp_path), bundles={"T1": bundle_dict})
    logged = json.load(open(log_path))
    assert logged["items"]["T1"]["verdicts"][0]["passed"] is False
