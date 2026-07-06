"""After the run, tell the user which scenes were missing so a partial download reads as an
incomplete run (tests skipped, download for more) rather than silently-reduced coverage."""
from __future__ import annotations

from _scenes import missing_requested


def pytest_terminal_summary(terminalreporter, exitstatus, config):
    if missing_requested:
        scenes = ", ".join(sorted(missing_requested))
        terminalreporter.write_sep("!", "incomplete run: some scenes are not downloaded")
        terminalreporter.write_line(
            f"  skipped tests needing {len(missing_requested)} not-downloaded scene(s): {scenes}")
        terminalreporter.write_line(
            "  download for full coverage: uv run python scripts/download.py --scene <name>")
