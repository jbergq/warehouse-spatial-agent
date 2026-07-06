"""Public eval suite discovery guards."""
from __future__ import annotations

import importlib
import subprocess

import pytest

from evals.suites import SUITES

_STALE_TOKENS = ("CodeAct", "codeact", "Track-3")


def test_no_stale_naming_remains_under_pyproject():
    grep = subprocess.run(
        ["grep", "-n", "-E", "|".join(_STALE_TOKENS), "pyproject.toml"],
        capture_output=True, text=True,
    )
    assert grep.returncode == 1, f"stale naming found:\n{grep.stdout}"


def test_public_suites_import_cleanly():
    assert set(SUITES) == {
        "frontier",
        "grounding",
        "planning",
        "point_ask",
        "point_ask_resolve",
        "spatial_qa",
    }
    for name in SUITES:
        importlib.import_module(f"evals.suites.{name}")


def test_evals_list_prints_public_suite_names():
    result = subprocess.run(
        ["/home/jonathanb/git/warehouse-spatial-agent/.venv/bin/python", "-m", "evals.core.cli", "--list"],
        capture_output=True, text=True, check=True,
    )
    printed = set(result.stdout.split())
    assert printed == set(SUITES)


@pytest.mark.parametrize("name,mod", sorted(SUITES.items()))
def test_every_suite_has_unique_item_ids(name, mod):
    ids = [it.id for it in mod.ITEMS]
    assert len(ids) == len(set(ids)), f"{name} has duplicate item ids: {ids}"
