import sys
import textwrap

from evals.core import runner


def test_run_item_reads_child_output_file(tmp_path):
    out = tmp_path / "b.json"
    script = tmp_path / "ok_child.py"
    script.write_text(textwrap.dedent(f"""
        import json
        json.dump({{"run_status": "ok", "item": "X"}}, open({str(out)!r}, "w"))
    """))
    d, elapsed = runner.run_item([sys.executable, str(script)], str(out), timeout=30)
    assert d["run_status"] == "ok" and d["item"] == "X"
    assert elapsed >= 0


def test_run_item_sigkills_on_timeout_and_child_never_finishes(tmp_path):
    out = tmp_path / "b.json"
    marker = tmp_path / "reached_end.txt"
    script = tmp_path / "hang_child.py"
    script.write_text(textwrap.dedent(f"""
        import time
        time.sleep(30)
        open({str(marker)!r}, "w").write("done")   # must never run: we SIGKILL first
    """))
    d, _ = runner.run_item([sys.executable, str(script)], str(out), timeout=1)
    assert d["run_status"] == "timeout"
    assert not marker.exists()          # proves the whole group was killed
