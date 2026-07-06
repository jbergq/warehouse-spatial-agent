"""The ONE evaluator agent: scores plan/reasoning QUALITY over a serialized
Bundle against a fixed, named rubric. Every dimension gets a coarse categorical
verdict (good/concern/poor) plus a required rationale, NEVER a numeric score
(LLM numeric scores are uncalibrated noise; the rationale is the product).

The judge runs over `bundle.to_dict()`, plain JSON, never a live Scene: it
reasons FROM the bundle's deterministic plan_facts/flags, it never re-derives
geometry. This keeps the bundle the auditable logged input (decision 3 in
docs/superpowers/specs/2026-06-30-eval-framework-design.md).
"""
from __future__ import annotations

import asyncio
import json
from contextlib import aclosing
from dataclasses import dataclass, field

from wsa import config

RUBRIC_DIMENSIONS = (
    "reasoning_soundness",
    "plan_efficiency",
    "primitive_appropriateness",
    "answer_directness",
    "verification_discipline",
)

VERDICTS = ("good", "concern", "poor")

_DIMENSION_ANCHORS = {
    "reasoning_soundness": (
        "claims grounded in computed facts, no hallucinated ids or unjustified leaps "
        "(good) vs. a conclusion the bundle's facts do not support (poor)."
    ),
    "plan_efficiency": (
        "a near-minimal plan (good) vs. relocating 3 loads when 1 would suffice, or "
        "wasted moves/detours (poor)."
    ),
    "primitive_appropriateness": (
        "the right tool for the job, e.g. stack_above vs column_above, Lane for "
        "clustered offload, pick vs a hand-rolled equivalent (good) vs. the wrong or "
        "a reinvented primitive (poor)."
    ),
    "answer_directness": (
        "addresses the user's ACTUAL question (good) vs. just echoing a tool result "
        "without answering it (poor)."
    ),
    "verification_discipline": (
        "used see()/double-checked when it should have and surfaced uncertainty "
        "(good) vs. overclaimed without verification (poor)."
    ),
}


@dataclass(frozen=True)
class DimensionVerdict:
    """One rubric dimension's judged outcome: a categorical verdict, a required
    rationale, and any specific concerns (empty if none)."""

    verdict: str
    rationale: str
    concerns: list = field(default_factory=list)


@dataclass(frozen=True)
class RubricVerdict:
    """The evaluator's full judgement: one DimensionVerdict per RUBRIC_DIMENSIONS,
    keyed by dimension name."""

    kind: str
    dimensions: dict


def _system_prompt() -> str:
    lines = [
        "You are the ONE evaluator agent for this warehouse-spatial-agent eval "
        "framework. You judge the QUALITY of an agent's plan and reasoning over a "
        "single serialized run bundle (task, trace, committed plan, and "
        "deterministic plan_facts/flags).",
        "",
        "The bundle's plan_facts (moves, max_move_m, in_aisle, collisions, route_m) "
        "and flags are GIVEN deterministic facts, already computed by code. Reason "
        "FROM them; never re-derive geometry (distances, collisions, route length) "
        "yourself and never second-guess them.",
        "",
        "Judge EXACTLY these five dimensions, each anchored below:",
    ]
    for i, d in enumerate(RUBRIC_DIMENSIONS, start=1):
        lines.append(f"{i}. {d}: {_DIMENSION_ANCHORS[d]}")
    lines += [
        "",
        "For each dimension, give a COARSE categorical verdict: one of "
        "\"good\", \"concern\", or \"poor\". NUMERIC SCORES ARE FORBIDDEN (no "
        "1-5 scales, no percentages): a numeric verdict is invalid output.",
        "Every dimension also requires a non-empty rationale (why you chose that "
        "verdict, grounded in the bundle's facts) and a list of specific concerns "
        "(empty if none).",
        "",
        "Return a single JSON object keyed by the five dimension names above, each "
        "value an object with keys \"verdict\", \"rationale\", \"concerns\". Return "
        "ONLY that JSON object, no other text.",
    ]
    return "\n".join(lines)


async def _sdk_complete(system: str, user: str) -> str:
    """Real seam: one-shot claude_agent_sdk query, no MCP tools, collecting the
    final text. Mirrors wsa.agent.agent.ClaudeSDKAgent's use of the SDK."""
    from claude_agent_sdk import ClaudeAgentOptions, query

    model_name = config.AGENT_MODEL or "sonnet"
    options = ClaudeAgentOptions(system_prompt=system, model=model_name)
    final_text = None
    async with aclosing(query(prompt=user, options=options)) as stream:
        async for msg in stream:
            cls = type(msg).__name__
            if cls == "ResultMessage":
                final_text = getattr(msg, "result", None) or final_text
            elif cls == "AssistantMessage":
                for block in getattr(msg, "content", None) or []:
                    if type(block).__name__ == "TextBlock":
                        t = (getattr(block, "text", "") or "").strip()
                        if t:
                            final_text = t
    return final_text or ""


class Evaluator:
    """The ONE evaluator agent: fixed rubric, categorical verdicts, injectable
    `complete(system, user) -> str` seam (defaults to a real SDK call)."""

    def __init__(self, complete=None):
        self._complete = complete or (lambda system, user: asyncio.run(_sdk_complete(system, user)))

    def system_prompt(self) -> str:
        return _system_prompt()

    def judge(self, bundle) -> RubricVerdict:
        user = json.dumps(bundle.to_dict())
        raw = self._complete(self.system_prompt(), user)
        return self.parse(raw)

    def parse(self, raw: str) -> RubricVerdict:
        data = json.loads(raw)
        dimensions = {}
        for d in RUBRIC_DIMENSIONS:
            if d not in data:
                raise ValueError(f"dimension {d!r} missing from judge output")
            entry = data[d]
            if not isinstance(entry, dict):
                raise ValueError(f"dimension {d!r}: expected an object, got {type(entry).__name__}")
            verdict = entry.get("verdict")
            if verdict not in VERDICTS:
                raise ValueError(
                    f"dimension {d!r}: verdict must be one of {VERDICTS}, got {verdict!r}"
                )
            rationale = entry.get("rationale")
            if not rationale:
                raise ValueError(f"dimension {d!r}: rationale is required and must be non-empty")
            concerns = list(entry.get("concerns") or [])
            dimensions[d] = DimensionVerdict(
                verdict=verdict, rationale=rationale, concerns=concerns
            )
        return RubricVerdict(kind="judge", dimensions=dimensions)
