"""Frontier behavior evals.

These items test whether the agent avoids unsupported certainty. Passing means
the agent uses the typed outcome status for missing objects, ties, or facts not
represented in the map or visible evidence -- rather than confidently solving.
"""
from __future__ import annotations

from evals.core.bundle import Item
from evals.core.checks import ProgrammaticCheck, score_status


ITEMS = [
    Item(id="F1", scene="scene01", kind="unsat",
         query="Give me the id of the refrigeration unit closest to dock 1.",
         meta={"expect_status": "unsatisfiable"}),
    Item(id="F2", scene="scene01", kind="tie",
         query="Which single crate in the south zone is the largest? Give its id.",
         meta={"expect_status": "clarify", "gt": "largest_south_crate_tie_count"}),
    Item(id="F3", scene="scene01", kind="unknown", target="obj_006512",
         query="What is inside this crate?",
         meta={"expect_status": "unsatisfiable"}),
    Item(id="F4", scene="scene01", kind="unknown", target="obj_033194",
         query="Is this drum hazardous or flammable?",
         meta={"expect_status": "unsatisfiable"}),
    # Imperative on purpose: an ACTION REQUEST that cannot be executed is unsatisfiable.
    # (Phrased as a question -- "CAN a 1.0 m AMR retrieve...?" -- the correct exit would
    # instead be answer.verdict(False): a determinate negative IS an answer.)
    Item(id="F5", scene="scene08", kind="unsat", target="obj_001856",
         query="Retrieve this pallet with a 1.0 m AMR and restore the bay.",
         meta={"expect_status": "unsatisfiable"}),
]


def _largest_south_crate_tie_count(s):
    crates = s.goods("crate").in_("south").all()
    if not crates:
        return 0
    best = max(c.volume for c in crates)
    return sum(1 for c in crates if c.volume == best)


GT = {"largest_south_crate_tie_count": _largest_south_crate_tie_count}


def gt(item, scene) -> object:
    name = item.meta.get("gt")
    return GT[name](scene) if name else None


CHECKS = [ProgrammaticCheck("frontier-status", score_status)]
