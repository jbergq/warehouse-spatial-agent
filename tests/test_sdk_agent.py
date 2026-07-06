"""Tests for ClaudeSDKAgent: all mocked, no real SDK / model calls."""
import base64

import cv2
import numpy as np

from wsa.agent import agent as sdk


def test_sdk_agent_maps_terminal_to_outcome(monkeypatch):
    # Drive the executor directly via a fake "session" that calls the registered tool handler.
    async def fake_run_session(self, system, query_text, on_tool):
        on_tool("print('hi')")
        on_tool("answer('the answer', object_ids=['obj_9'])")

    monkeypatch.setattr(sdk.ClaudeSDKAgent, "_run_session", fake_run_session, raising=True)
    steps = []
    oc = sdk.ClaudeSDKAgent(world=object()).solve("q", on_step=steps.append)
    assert oc.status == "solved" and oc.answer == "the answer" and oc.object_id == "obj_9"
    assert len(steps) == 2 and steps[0].rendered.strip() == "hi"


def test_sdk_agent_attaches_pending_reasoning_to_the_step(monkeypatch):
    # Thinking buffered before a tool call (as the message loop would) is attached to that
    # step's `reasoning` and then cleared, so it isn't re-used by the next step.
    async def fake_run_session(self, system, query_text, on_tool):
        self._pending_reasoning = ["I should count forklifts."]
        on_tool("print(scene)")                       # step 1 consumes the buffered thinking
        on_tool("answer('done')")                     # step 2 has no pending reasoning
    monkeypatch.setattr(sdk.ClaudeSDKAgent, "_run_session", fake_run_session, raising=True)
    steps = []
    sdk.ClaudeSDKAgent(world=object()).solve("q", on_step=steps.append)
    assert steps[0].reasoning == "I should count forklifts."
    assert steps[1].reasoning is None


def test_sdk_agent_falls_back_to_prose_when_no_answer_call(monkeypatch):
    # A native agent often ends its turn with prose (e.g. after see()) instead of calling
    # answer(); the driver captures that text (self._final_text) so the answer isn't lost.
    async def fake_run_session(self, system, query_text, on_tool):
        self._final_text = "I see pallets and a forklift."   # the agent's prose answer

    monkeypatch.setattr(sdk.ClaudeSDKAgent, "_run_session", fake_run_session, raising=True)
    oc = sdk.ClaudeSDKAgent(world=object()).solve("describe the view")
    assert oc.status == "solved" and "pallets" in oc.answer


def test_encode_image_block_downscales_and_encodes(tmp_path):
    # Write a real 1600x900 BGR image to a temp PNG.
    img = np.zeros((900, 1600, 3), dtype=np.uint8)
    img[:, :, 0] = 128  # non-trivial content
    path = str(tmp_path / "test.png")
    cv2.imwrite(path, img)

    result = sdk._encode_image_block(path)

    assert result["type"] == "image"
    assert result["mimeType"] == "image/jpeg"
    decoded = base64.b64decode(result["data"])
    # Decode the JPEG and check max dimension <= 1024.
    arr = np.frombuffer(decoded, dtype=np.uint8)
    decoded_img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    assert decoded_img is not None
    h, w = decoded_img.shape[:2]
    assert max(h, w) <= 1024


def test_encode_image_block_handles_unreadable():
    result = sdk._encode_image_block("/nonexistent/path/that/does/not/exist.png")
    assert result["type"] == "text"
    # Should not raise; returns a text fallback block.


def test_handle_tool_noop_after_terminal():
    agent = sdk.ClaudeSDKAgent(world=object())

    # First call: should set terminal via answer().
    agent._handle_tool("answer('done')")
    assert agent._terminal is not None
    step_count_after_first = len(agent._steps)

    # Second call: terminal already set, should short-circuit.
    result2 = agent._handle_tool("scene.bogus()")
    content2 = result2["content"]
    assert any(
        b.get("type") == "text" and "(session already finished)" in b.get("text", "")
        for b in content2
    )
    # No additional step added and terminal unchanged.
    assert len(agent._steps) == step_count_after_first
