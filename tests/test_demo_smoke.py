"""Smoke test for demos/scene_api_demo.py: an import/exec check, NOT an eval.

The demo is a Scene API cookbook (no agent, no ground truth); the only thing worth
pinning here is that it still runs end to end against the CURRENT Scene API. A
future API change that breaks one of its calls should fail this test loudly
instead of only being noticed when someone runs the script by hand.
"""
from __future__ import annotations

import runpy

DEMO_PATH = "demos/scene_api_demo.py"


def test_demo_runs_without_raising():
    try:
        runpy.run_path(DEMO_PATH, run_name="__main__")
    except Exception as e:  # pragma: no cover - failure path, message is the point
        raise AssertionError(f"{DEMO_PATH} raised {type(e).__name__}: {e}") from e
