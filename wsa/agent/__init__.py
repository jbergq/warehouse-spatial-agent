"""The agent layer.

`get_agent` builds the spatial-reasoning agent: `ClaudeSDKAgent`, which writes Python
against the Scene API and is driven by the Claude Agent SDK over one `run_python` tool.
The driver-agnostic action space lives in `Executor`.
"""
from __future__ import annotations

from wsa.agent.executor import Executor, terminal_to_outcome  # noqa: F401 (re-export)
from wsa.agent.agent import ClaudeSDKAgent


def get_agent(world, *, view=None):
    """Build the agent for `world`, optionally bound to the camera `view` the user sees."""
    return ClaudeSDKAgent(world, view=view)


__all__ = ["get_agent", "ClaudeSDKAgent", "Executor", "terminal_to_outcome"]
