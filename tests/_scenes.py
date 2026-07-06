"""Skip a test when the Staer scene it needs is not downloaded.

The dataset is gated and downloaded per scene, so a contributor following the quickstart has only
scene01 (or a few). Tests that need another scene should call ``require_scene(name)`` so they SKIP
(with a download hint) instead of erroring, and the missed scenes are reported once at the end of the
run via ``conftest.pytest_terminal_summary`` so a partial download reads as "not the full run".
"""
from __future__ import annotations

import os

import pytest

from wsa import config

# Scenes a test asked for that are not on disk; conftest reports these in the run summary.
missing_requested: set[str] = set()


def has_scene(name: str, data_dir: str | None = None) -> bool:
    """True if `name` is downloaded: a non-empty ``walkthroughs/`` dir under the data root."""
    wd = os.path.join(data_dir or config.DATA_DIR, name, "walkthroughs")
    return os.path.isdir(wd) and bool(os.listdir(wd))


def require_scene(name: str) -> None:
    """Skip the calling test (or a fixture's dependents) if `name` is not downloaded, and record it
    so the end-of-run summary can tell the user their run was incomplete."""
    if not has_scene(name):
        missing_requested.add(name)
        pytest.skip(f"{name} not downloaded (uv run python scripts/download.py --scene {name})")
