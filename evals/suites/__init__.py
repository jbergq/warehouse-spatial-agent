"""Suite registry for the public eval tracks."""
from __future__ import annotations

from evals.suites import (
    frontier,
    grounding,
    planning,
    point_ask,
    point_ask_resolve,
    spatial_qa,
)

SUITES: dict = {
    "frontier": frontier,
    "grounding": grounding,
    "planning": planning,
    "point_ask": point_ask,
    "point_ask_resolve": point_ask_resolve,
    "spatial_qa": spatial_qa,
}
