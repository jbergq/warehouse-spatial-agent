"""Subprocess-isolated per-item runner.

Spawns one child process per eval item and waits for it to either finish
(reading its result JSON from a temp-file, ``out_path``) or time out. A
timed-out child's whole process group is SIGKILL-ed, so a hung LLM
subprocess (e.g. an agent subprocess started by the child) cannot outlive
the parent.

The IPC channel is a temp-file JSON handoff (``out_path``), not a stdout
``RESULT <json>`` scrape, so the child's stdout/stderr stay free for logging
without corrupting the result.
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import time


def run_item(child_cmd: list[str], out_path: str, timeout: float) -> tuple[dict, float]:
    """Spawn ``child_cmd`` to solve one item; return (result_dict, elapsed_s).

    On success, the child is expected to have written a JSON object to
    ``out_path``; that JSON is parsed and returned. If ``out_path`` was not
    written, a ``{"run_status": "error", ...}`` dict is returned instead. On
    timeout, the child's whole process group is SIGKILL-ed and a
    ``{"run_status": "timeout", ...}`` dict is returned, so the caller can
    always treat the return value uniformly.
    """
    if os.path.exists(out_path):
        os.unlink(out_path)
    t0 = time.perf_counter()
    proc = subprocess.Popen(child_cmd, text=True, stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE, start_new_session=True)
    try:
        out, err = proc.communicate(timeout=timeout)
        if os.path.exists(out_path):
            with open(out_path) as fh:
                d = json.load(fh)
        else:
            d = {"run_status": "error", "answer": (err or "")[-300:]}
    except subprocess.TimeoutExpired:
        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)   # VERBATIM: kill the whole tree
        proc.communicate()
        d = {"run_status": "timeout", "answer": ""}
    return d, time.perf_counter() - t0
