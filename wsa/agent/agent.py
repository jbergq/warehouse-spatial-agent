"""ClaudeSDKAgent: the Claude Agent SDK drives the loop; one in-process run_python tool over
the shared Executor."""
from __future__ import annotations

import asyncio
import base64
import os
from contextlib import aclosing

import cv2
import numpy as np

from wsa import config, structs
from wsa.scene import scene as spatial
from wsa.agent import domain_prompt
from wsa.agent.executor import Executor, terminal_to_outcome


def _encode_image_block(path: str) -> dict:
    """Read a rendered image, downscale to <= config.SEE_MAX_DIM, JPEG-encode → an MCP image block."""
    img = cv2.imread(path)
    if img is None:
        return {"type": "text", "text": "(could not read rendered image)"}
    h, w = img.shape[:2]
    scale = config.SEE_MAX_DIM / max(h, w)
    if scale < 1.0:
        img = cv2.resize(img, (int(round(w * scale)), int(round(h * scale))),
                         interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    data = base64.b64encode(np.asarray(buf).tobytes()).decode()
    return {"type": "image", "data": data, "mimeType": "image/jpeg"}


class ClaudeSDKAgent:
    """Spatial-reasoning agent driven by the Claude Agent SDK.

    Exposes one in-process MCP tool (`run_python`) backed by the shared `Executor`.
    The SDK handles the agentic loop; this class owns the tool handler, the terminal
    capture, and the Outcome mapping.
    """

    def __init__(self, world, *, view=None, max_steps: int = config.MAX_STEPS):
        self.world = world
        self.max_steps = max_steps
        self._executor = Executor(world, view=view, can_see=True)
        self._terminal = None
        self._steps: list[structs.Step] = []
        self._on_step = None
        self._final_text = None       # last assistant prose, used if the agent never calls answer()
        self._pending_reasoning = []  # thinking blocks seen since the last step → next step's reasoning

    # ───────────────────────────────────────────────────────── prompt ─────
    def _system(self) -> str:
        return (
            domain_prompt.WH_DOMAIN.format(budget=config.RETRIEVAL_EFFORT_BUDGET, see_doc=domain_prompt.SEE_DOC)
            + "\nSCENE API\n"
            + (spatial.__doc__ or "")
            + "\n"
            + domain_prompt.EXAMPLES
            + f"\n=== WAREHOUSE ===\n{self.world!r}\n"
            + "\nAct ONLY by calling run_python with Python over the Scene API. "
            "Finish by calling answer(...), clarify(...), or unsatisfiable(...) inside run_python."
        )

    # ───────────────────────────────────────────────────────── tool ───────
    def _handle_tool(self, code: str) -> dict:
        """Sync tool handler: run code in the Executor, capture terminal/steps, return content."""
        # Once the agent has finished (answer/clarify), ignore any further tool calls so we never
        # re-run the Executor or overwrite the terminal while the SDK loop winds down.
        if self._terminal is not None:
            return {"content": [{"type": "text", "text": "(session already finished)"}]}
        res = self._executor.run(code)
        reasoning = "\n\n".join(self._pending_reasoning).strip() or None
        self._pending_reasoning = []   # consumed by this step
        step = structs.Step(
            thought=None,
            tool="run_python",
            args={"code": code},
            result=None,
            rendered=res.observation,
            ms=0,
            reasoning=reasoning,
        )
        self._steps.append(step)
        if self._on_step:
            self._on_step(step)
        if res.terminal is not None:
            self._terminal = res.terminal
        content = [{"type": "text", "text": res.observation}]
        for p in res.images:
            content.append(_encode_image_block(p))
            try:
                os.unlink(p)
            except OSError:
                pass
        return {"content": content}

    # ───────────────────────────────────────────────────── session seam ───
    async def _run_session(self, system: str, query_text: str, on_tool) -> None:
        """Production: configure the SDK and run the agentic loop.

        Tests override this seam to drive the executor deterministically without
        calling the real model.
        """
        from claude_agent_sdk import ClaudeAgentOptions, create_sdk_mcp_server, query, tool

        @tool(
            "run_python",
            "Run Python over the Scene API; call answer()/clarify()/unsatisfiable() to finish.",
            {"code": str},
        )
        async def run_python(args):  # noqa: RUF029 (SDK requires async signature)
            return on_tool(args["code"])

        srv = create_sdk_mcp_server("wsa", tools=[run_python])
        model_name = config.AGENT_MODEL or "sonnet"
        options = ClaudeAgentOptions(
            mcp_servers={"wsa": srv},
            allowed_tools=["mcp__wsa__run_python"],
            max_turns=self.max_steps,
            system_prompt=system,
            model=model_name,
            effort=config.AGENT_EFFORT,
            thinking=config.AGENT_THINKING,
        )
        # `aclosing` guarantees the async generator is closed cleanly when we break out early
        # (on terminal); breaking a bare SDK generator mid-flight raises "aclose(): already
        # running" at loop teardown. We break at a yield point (a fully-received message), where
        # the generator is suspended, so aclose() succeeds.
        async with aclosing(query(prompt=query_text, options=options)) as stream:
            async for msg in stream:
                # Capture the agent's natural-language text as a fallback: a native agent often
                # ends its turn with prose (e.g. after see()) instead of calling answer(); without
                # this we'd lose that answer. ResultMessage.result is the final text; AssistantMessage
                # TextBlocks are the running prose. Duck-typed (SDK types vary by version).
                cls = type(msg).__name__
                if cls == "ResultMessage":
                    self._final_text = getattr(msg, "result", None) or self._final_text
                elif cls == "AssistantMessage":
                    for block in getattr(msg, "content", None) or []:
                        bcls = type(block).__name__
                        if bcls == "ThinkingBlock":
                            # Extended thinking that precedes the upcoming tool call: buffer it
                            # so _handle_tool attaches it to that step's `reasoning`.
                            think = (getattr(block, "thinking", "") or "").strip()
                            if think:
                                self._pending_reasoning.append(think)
                        elif bcls == "TextBlock":
                            t = (getattr(block, "text", "") or "").strip()
                            if t:
                                self._final_text = t
                if self._terminal is not None:
                    break

    # ───────────────────────────────────────────────────────── public ─────
    def solve(self, query: str, *, on_step=None) -> structs.Outcome:
        """Run a fresh SDK session for `query`; return the mapped Outcome."""
        self._terminal = None
        self._steps = []
        self._on_step = on_step
        self._final_text = None
        self._pending_reasoning = []

        def on_tool(code: str) -> dict:
            return self._handle_tool(code)

        asyncio.run(self._run_session(self._system(), query, on_tool))

        if self._terminal is not None:
            return terminal_to_outcome(self._terminal, self._steps)
        # The agent answered in prose (no answer() call); common after see(). Use that text.
        if self._final_text:
            return structs.Outcome(
                answer=self._final_text, object_id=None, route=None,
                trace=self._steps, stopped="sdk_text", status="solved")
        return structs.Outcome(
            answer="The SDK agent ended without a final answer.",
            object_id=None,
            route=None,
            trace=self._steps,
            stopped="no_terminal",
            status="incomplete",
        )
