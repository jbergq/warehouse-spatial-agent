"""Tests for wsa.web.server: the FastAPI backend for the UI.

Fast and hermetic: TestClient drives the ASGI app in-process. No agent
subprocess, no browser. The real scene01 graph IS loaded (the picking/resolve
anchor needs real geometry), but the agent is monkeypatched, so /api/ask never shells out.
"""
from __future__ import annotations

import json

import numpy as np

import pytest
from fastapi.testclient import TestClient

from wsa import geometry, structs
from wsa.agent.agent import ClaudeSDKAgent
from wsa.web import server


@pytest.fixture(scope="module")
def client():
    return TestClient(server.app)


@pytest.fixture(autouse=True)
def _isolate_run_logs(monkeypatch, tmp_path):
    """Redirect per-run transcript logging to a tmp dir so tests never write to outputs/."""
    monkeypatch.setattr(server.config, "RUN_LOG_DIR", str(tmp_path / "_runlogs"))
    return tmp_path / "_runlogs"


# ────────────────────────────────────────────── static + discovery ────────────
def test_index_serves_html(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "text/html" in r.headers["content-type"]
    assert "<html" in r.text.lower()


def test_health_reports_claude_presence(client, monkeypatch):
    """/api/health reports whether the `claude` CLI is on PATH; drives the UI connection banner."""
    monkeypatch.setattr(server.shutil, "which", lambda _: "/usr/bin/claude")
    assert client.get("/api/health").json() == {"claude": True}
    monkeypatch.setattr(server.shutil, "which", lambda _: None)
    assert client.get("/api/health").json() == {"claude": False}


def test_scenes_lists_scene01(client):
    r = client.get("/api/scenes")
    assert r.status_code == 200
    assert "scene01" in r.json()["scenes"]


def test_walks_have_frames_and_fps(client):
    r = client.get("/api/walks", params={"scene": "scene01"})
    assert r.status_code == 200
    walks = r.json()["walks"]
    assert walks
    ids = {w["id"] for w in walks}
    assert "009" in ids
    for w in walks:
        assert w["frames"] > 0
        assert w["fps"] > 0


def test_walks_excludes_undownloaded_video(client, monkeypatch):
    """A walk directory can exist (manifest/poses) without its camera video downloaded; such a walk
    is not playable in the UI, so /api/walks must not offer it (else the UI spins on 'Preparing')."""
    import wsa.web.server as srv
    real = srv._walk_video
    monkeypatch.setattr(srv, "_walk_video",
                        lambda scene, walk: (real(scene, walk).with_name("__missing__.mp4")
                                             if walk == "009" else real(scene, walk)))
    ids = {w["id"] for w in client.get("/api/walks", params={"scene": "scene01"}).json()["walks"]}
    assert "009" not in ids and ids     # 009 dropped (no video); walks that have one still listed


# ──────────────────────────────────────────────── video (range) ───────────────
def test_video_range_returns_206_partial(client, monkeypatch):
    # Force the no-ffmpeg fallback so the endpoint serves the original file with Range
    # support and does NOT kick off a real (~2 min) HEVC->H.264 transcode in the test.
    import wsa.web.server as srv
    monkeypatch.setattr(srv.shutil, "which", lambda name: None)
    r = client.get("/api/video/scene01/009", headers={"Range": "bytes=0-1023"})
    assert r.status_code == 206
    assert 0 < len(r.content) <= 1024
    assert r.headers["content-type"] == "video/mp4"
    assert "bytes" in r.headers.get("content-range", "")


def test_video_ready_reports_state(client, monkeypatch, tmp_path):
    import wsa.web.server as srv
    # Isolate from the real cache/web_video/ (a prior real transcode there would mask the states).
    monkeypatch.setattr(srv.config, "CACHE_DIR", str(tmp_path))
    # No ffmpeg → not ready, state surfaced (frontend shows a clear message).
    monkeypatch.setattr(srv.shutil, "which", lambda name: None)
    d = client.get("/api/video_ready", params={"scene": "scene01", "walk": "009"}).json()
    assert d["ready"] is False and d["state"] == "no-ffmpeg"
    # A pre-existing cached H.264 copy → ready (no transcode triggered).
    p = srv._h264_path("scene01", "009")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"\x00\x00\x00\x18ftypmp42")  # tiny stub
    try:
        d2 = client.get("/api/video_ready", params={"scene": "scene01", "walk": "009"}).json()
        assert d2["ready"] is True and d2["state"] == "done"
    finally:
        p.unlink(missing_ok=True)


def test_ensure_h264_does_not_retry_failed_transcode(monkeypatch, tmp_path):
    """A transcode that already FAILED (e.g. source never downloaded) stays 'error' and is not
    restarted on the next poll, so the UI surfaces the failure instead of spinning forever."""
    import wsa.web.server as srv
    monkeypatch.setattr(srv.config, "CACHE_DIR", str(tmp_path))          # isolate: cache missing
    monkeypatch.setattr(srv.shutil, "which", lambda _: "/usr/bin/ffmpeg")  # ffmpeg "present"
    srv._transcodes[("sceneZ", "002")] = "error"                        # a prior attempt failed
    called: list = []
    monkeypatch.setattr(srv.webvideo, "transcode_web_video",
                        lambda *a, **k: called.append(1) or "done")
    try:
        assert srv._ensure_h264("sceneZ", "002") == "error"   # returns the stored error, no restart
        assert not called                                     # the transcode was NOT re-invoked
    finally:
        srv._transcodes.pop(("sceneZ", "002"), None)


# ───────────────────────────────────────────────── resolve ────────────────────
def test_resolve_click_returns_object(client):
    """Click at obj_004240's projected centre in walk 009 → it is a candidate.

    Mirrors tests/test_picking::TestResolveReal: it projects the object's real
    centre with the frame's pose, posts that pixel, asserts the id comes back.
    """
    from wsa.scene import viewsearch as views

    sc = server._get_scene("scene01", "009")
    oid = "obj_004240"
    vs = views.best_views(sc._raw, oid, k=1)
    assert vs, "obj_004240 should be visible in walk 009"
    walk, frame = vs[0].walk, vs[0].frame
    T_cw = sc._raw.walks[walk].T_cw(frame)
    uv, _ = geometry.project(sc._raw.camera.K, T_cw, sc[oid].center[None], optical="gl")

    r = client.post("/api/resolve", json={
        "scene": "scene01", "walk": walk, "frame": int(frame),
        "x": float(uv[0, 0]), "y": float(uv[0, 1]),
    })
    assert r.status_code == 200
    body = r.json()
    assert body["frame"] == int(frame)
    assert oid in [c["id"] for c in body["candidates"]]
    # each candidate carries its 3-D OBB so the frontend can re-project it per frame
    cand = next(c for c in body["candidates"] if c["id"] == oid)
    assert set(cand["obb"]) == {"center", "half", "quat"}
    assert len(cand["obb"]["center"]) == 3 and len(cand["obb"]["quat"]) == 4


def test_object_lookup_returns_candidate(client):
    """/api/object returns {id, cls, fallback, obb} for a known id (example-preset selects an
    object without a pixel click); 404 for an unknown id."""
    r = client.get("/api/object", params={"scene": "scene01", "walk": "009", "id": "obj_004240"})
    assert r.status_code == 200
    d = r.json()
    assert d["id"] == "obj_004240" and d["cls"] and d["fallback"] is False
    assert set(d["obb"]) == {"center", "half", "quat"}
    assert len(d["obb"]["center"]) == 3 and len(d["obb"]["quat"]) == 4
    miss = client.get("/api/object", params={"scene": "scene01", "walk": "009", "id": "obj_nope"})
    assert miss.status_code == 404


def test_build_ask_query_threads_object_and_view_handles():
    """The pointed object + viewing frame are passed as handles: an id note in the prompt and
    a (walk, idx) `view` tuple. No frame → view is None and no frame note is added."""
    import types
    sc = types.SimpleNamespace(get=lambda oid: types.SimpleNamespace(cls="crate"))
    # object + frame
    q, view = server._build_ask_query(sc, "009", "obj_7", 129, "What is this?")
    assert view == ("009", 129)
    assert "obj_7 (a crate)" in q and "frame 009#129" in q and "`view`" in q
    # general question (no object) + frame
    q2, view2 = server._build_ask_query(sc, "009", None, 42, "What's here?")
    assert view2 == ("009", 42) and "frame 009#42" in q2 and "pointed at object" not in q2
    # no frame → no view, no frame note
    q3, view3 = server._build_ask_query(sc, "009", None, None, "How many pallets?")
    assert view3 is None and q3 == "How many pallets?"


def test_trajectory_returns_poses_and_K(client):
    """/api/trajectory ships K + per-frame poses (pos Fx3, quat Fx4) for box re-projection."""
    r = client.get("/api/trajectory", params={"scene": "scene01", "walk": "009"})
    assert r.status_code == 200
    d = r.json()
    assert len(d["K"]) == 3 and len(d["K"][0]) == 3
    assert d["fps"] > 0
    F = len(d["pos"])
    assert F > 0 and len(d["pos"]) == len(d["quat"])
    assert all(len(p) == 3 for p in d["pos"][:5]) and all(len(q) == 4 for q in d["quat"][:5])


def test_resolve_time_to_frame(client):
    """frame=null + time → frame computed from fps and clamped into range."""
    r = client.post("/api/resolve", json={
        "scene": "scene01", "walk": "009", "frame": None, "time": 0.0,
        "x": 1.0, "y": 1.0,
    })
    assert r.status_code == 200
    assert r.json()["frame"] == 0


# ──────────────────────────────────────────────── render map ──────────────────
def test_render_map_png(client):
    r = client.get("/api/render/map", params={"scene": "scene01", "walk": "009"})
    assert r.status_code == 200
    assert r.headers["content-type"] == "image/png"
    assert r.content[:8] == b"\x89PNG\r\n\x1a\n"


# ─────────────────────────────────────────────── ask (SSE) ────────────────────
def _parse_sse(text: str) -> list[tuple[str, dict]]:
    """Parse an SSE body into a list of (event, data-dict)."""
    out: list[tuple[str, dict]] = []
    for block in text.strip().split("\n\n"):
        if not block.strip():
            continue
        event, data = None, None
        for line in block.splitlines():
            if line.startswith("event:"):
                event = line[len("event:"):].strip()
            elif line.startswith("data:"):
                data = json.loads(line[len("data:"):].strip())
        if event is not None:
            out.append((event, data))
    return out


def test_ask_streams_step_then_done(client, monkeypatch):
    """A stubbed agent that fires one step then returns an Outcome → the SSE body
    carries a `step` event followed by a `done` event with the stub answer."""
    monkeypatch.setattr(server.shutil, "which", lambda _: "/usr/bin/claude")

    def fake_solve(self, query, *, on_step=None):
        if on_step:
            on_step(structs.Step(thought="thinking", tool="python",
                               args={"code": "answer('hi')"},
                               result=None, rendered="(done)", ms=1))
        return structs.Outcome(answer="STUB ANSWER", object_id="obj_004240",
                             route=None, trace=[], stopped="done", status="solved")

    monkeypatch.setattr(ClaudeSDKAgent, "solve", fake_solve)

    r = client.post("/api/ask", json={
        "scene": "scene01", "walk": "009", "obj_id": "obj_004240",
        "prompt": "Is this pallet pickable?",
    })
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/event-stream")
    events = _parse_sse(r.text)
    kinds = [e for e, _ in events]
    assert "step" in kinds
    assert "done" in kinds
    assert kinds.index("step") < kinds.index("done")

    step = next(d for e, d in events if e == "step")
    assert step["thought"] == "thinking"
    assert step["code"] == "answer('hi')"

    done = next(d for e, d in events if e == "done")
    assert done["answer"] == "STUB ANSWER"
    assert done["ids"] == ["obj_004240"]
    assert done["status"] == "solved"


def test_write_run_log_writes_json_and_respects_flag(monkeypatch, tmp_path):
    """_write_run_log writes one JSON named by ts+run_id when LOG_RUNS, and nothing when off."""
    monkeypatch.setattr(server.config, "RUN_LOG_DIR", str(tmp_path / "runs"))
    rec = {"run_id": "abcd1234ef", "ts": "2026-06-28T14:30:00",
           "scene": "scene01", "steps": [{"code": "x=1"}], "outcome": {"answer": "hi"}}
    monkeypatch.setattr(server.config, "LOG_RUNS", True)
    server._write_run_log(rec)
    files = list((tmp_path / "runs").glob("*.json"))
    assert len(files) == 1 and "abcd1234" in files[0].name
    saved = json.loads(files[0].read_text())
    assert saved["scene"] == "scene01" and saved["outcome"]["answer"] == "hi"
    # flag OFF → no new file written
    monkeypatch.setattr(server.config, "LOG_RUNS", False)
    server._write_run_log({**rec, "run_id": "zzzz9999"})
    assert not list((tmp_path / "runs").glob("*zzzz*"))


def test_ask_writes_a_run_transcript(client, monkeypatch, _isolate_run_logs):
    """A full /api/ask leaves a JSON transcript with the query, the step (incl. reasoning/ms),
    and the outcome, so a session can be analysed post-hoc."""
    monkeypatch.setattr(server.shutil, "which", lambda _: "/usr/bin/claude")
    monkeypatch.setattr(server.config, "LOG_RUNS", True)

    def fake_solve(self, query, *, on_step=None):
        if on_step:
            on_step(structs.Step(thought="thinking", tool="python",
                               args={"code": "answer('hi')"}, result=None,
                               rendered="(done)", ms=7, reasoning="because X"))
        return structs.Outcome(answer="STUB", object_id="obj_004240", route=None,
                             trace=[], stopped="done", status="solved")

    monkeypatch.setattr(ClaudeSDKAgent, "solve", fake_solve)
    r = client.post("/api/ask", json={
        "scene": "scene01", "walk": "009", "obj_id": "obj_004240",
        "prompt": "Is it pickable?"})
    assert r.status_code == 200
    _ = r.text  # drain the stream so the worker's finally (which writes the log) completes

    files = list(_isolate_run_logs.glob("*.json"))
    assert len(files) == 1
    log = json.loads(files[0].read_text())
    assert log["scene"] == "scene01" and log["obj_id"] == "obj_004240"
    assert log["query"].startswith("Is it pickable?")
    assert log["outcome"]["answer"] == "STUB" and log["outcome"]["status"] == "solved"
    assert log["steps"] and log["steps"][0]["code"] == "answer('hi')"
    assert log["steps"][0]["reasoning"] == "because X" and log["steps"][0]["ms"] == 7
    assert "elapsed_s" in log


def test_ask_emits_plan_with_servable_slides(client, monkeypatch, tmp_path):
    """A stubbed agent returning a forked Scene (one move) → the SSE stream carries a
    `plan` event (after `done`) with ≥1 step, and the first slide's map URL serves a PNG."""
    monkeypatch.setattr(server.shutil, "which", lambda _: "/usr/bin/claude")
    # Write the rendered slides under a tmp cache so the test leaves no artifacts.
    monkeypatch.setattr(server, "_PLAN_CACHE", tmp_path / "web_plan")

    # A real forked scene: move the pointed-at object somewhere on the floor. Its
    # history() is a one-step plan, so plan_views yields root + the moved state.
    sc = server._get_scene("scene01", "009")
    oid = "obj_004240"
    forked = sc.move(sc[oid], (sc[oid].x + 3.0, sc[oid].y), note="shift it 3m over")

    def fake_solve(self, query, *, on_step=None):
        return structs.Outcome(answer="MOVED", object_id=oid, route=None, trace=[],
                             stopped="done", status="solved", scene=forked)

    monkeypatch.setattr(ClaudeSDKAgent, "solve", fake_solve)

    r = client.post("/api/ask", json={
        "scene": "scene01", "walk": "009", "obj_id": oid,
        "prompt": "Move this pallet 3m to the side.",
    })
    assert r.status_code == 200
    events = _parse_sse(r.text)
    kinds = [e for e, _ in events]
    assert "done" in kinds and "plan" in kinds
    assert kinds.index("done") < kinds.index("plan")  # plan comes after done

    done = next(d for e, d in events if e == "done")
    assert done["has_plan"] is True   # a plan is coming → the UI shows a placeholder immediately

    plan = next(d for e, d in events if e == "plan")
    steps = plan["steps"]
    assert len(steps) >= 1
    assert all("map" in s and "note" in s for s in steps)

    img = client.get(steps[0]["map"])
    assert img.status_code == 200
    assert img.headers["content-type"] == "image/png"
    assert img.content[:8] == b"\x89PNG\r\n\x1a\n"

    # Path-traversal guard: an escaping run_id 404s rather than serving outside the cache.
    assert client.get("/api/plan_img/..%2f..%2fetc/0/map").status_code == 404


def test_ask_agent_crash_emits_error(client, monkeypatch):
    """An agent exception is surfaced as an `error` event, not a 500/hang."""
    monkeypatch.setattr(server.shutil, "which", lambda _: "/usr/bin/claude")

    def boom(self, query, *, on_step=None):
        raise RuntimeError("kaboom")

    monkeypatch.setattr(ClaudeSDKAgent, "solve", boom)
    r = client.post("/api/ask", json={
        "scene": "scene01", "walk": "009", "obj_id": "obj_004240",
        "prompt": "x",
    })
    assert r.status_code == 200
    kinds = [e for e, _ in _parse_sse(r.text)]
    assert "error" in kinds


def test_ask_without_claude_emits_error(client, monkeypatch):
    """No claude on PATH → a single `error` event, no step/done (graceful)."""
    monkeypatch.setattr(server.shutil, "which", lambda _: None)

    r = client.post("/api/ask", json={
        "scene": "scene01", "walk": "009", "obj_id": "obj_004240",
        "prompt": "Is this pallet pickable?",
    })
    assert r.status_code == 200
    events = _parse_sse(r.text)
    kinds = [e for e, _ in events]
    assert kinds == ["error"]
    assert "message" in events[0][1]


def test_ask_stream_includes_typed_value(client, monkeypatch):
    """Stub returns Outcome with value=528/unit='pallets' → done event and outcome record carry both."""
    monkeypatch.setattr(server.shutil, "which", lambda _: "/usr/bin/claude")

    def fake_solve(self, query, *, on_step=None):
        return structs.Outcome(answer="528 pallets", object_id=None,
                             route=None, trace=[], stopped="done", status="solved",
                             value=528, unit="pallets")

    monkeypatch.setattr(ClaudeSDKAgent, "solve", fake_solve)

    r = client.post("/api/ask", json={
        "scene": "scene01", "walk": "009", "obj_id": None,
        "prompt": "How many pallets are there?",
    })
    assert r.status_code == 200
    events = _parse_sse(r.text)
    done = next(d for e, d in events if e == "done")
    assert done["value"] == 528
    assert done["unit"] == "pallets"
    # No pointed object and no answer ids → no plan promised, so no placeholder + no plan event.
    assert done["has_plan"] is False
    assert "plan" not in [e for e, _ in events]


def test_ask_stream_serializes_numpy_place(client, monkeypatch):
    """Stub returns Outcome with place=np.array([...]) → SSE does not break; done event carries list."""
    monkeypatch.setattr(server.shutil, "which", lambda _: "/usr/bin/claude")

    def fake_solve(self, query, *, on_step=None):
        return structs.Outcome(answer="fits in the middle zone", object_id=None,
                             route=None, trace=[], stopped="done", status="solved",
                             place=np.array([54.8, 31.0]))

    monkeypatch.setattr(ClaudeSDKAgent, "solve", fake_solve)

    r = client.post("/api/ask", json={
        "scene": "scene01", "walk": "009", "obj_id": None,
        "prompt": "Where does an 8x8 pad fit?",
    })
    assert r.status_code == 200
    done = next(d for e, d in _parse_sse(r.text) if e == "done")
    assert done["place"] == [54.8, 31.0]


def test_examples_endpoints(client, tmp_path, monkeypatch):
    """/api/examples flags which presets have a recorded trace; /api/example[_img] serve the
    frozen trace + slides, with 404s for unrecorded/unknown ids and a bad `which`."""
    import cv2

    exdir = tmp_path / "examples"
    (exdir / "demo").mkdir(parents=True)
    (exdir / "manifest.json").write_text(json.dumps([
        {"id": "demo", "label": "Demo", "scene": "scene01", "walk": "001",
         "frame": 5, "obj_id": "obj_x", "prompt": "hi"},
        {"id": "unrec", "label": "Unrec", "scene": "scene01", "walk": "001",
         "frame": 5, "obj_id": None, "prompt": "hi"},
    ]))
    (exdir / "demo" / "trace.json").write_text(json.dumps({
        "steps": [{"thought": "t", "code": "c", "obs": "o", "reasoning": None}],
        "done": {"answer": "A", "status": "ok", "ids": ["obj_x"]},
        "plan": {"steps": [{"note": "n", "ego": "/api/example_img/demo/0/ego",
                            "map": "/api/example_img/demo/0/map"}]},
    }))
    cv2.imwrite(str(exdir / "demo" / "s0_map.png"), np.zeros((4, 4, 3), np.uint8))
    cv2.imwrite(str(exdir / "demo" / "s0_ego.jpg"), np.zeros((4, 4, 3), np.uint8))
    monkeypatch.setattr(server, "_EXAMPLES_DIR", exdir)

    exs = client.get("/api/examples").json()["examples"]
    assert {e["id"]: e["recorded"] for e in exs} == {"demo": True, "unrec": False}

    tr = client.get("/api/example/demo").json()
    assert tr["done"]["answer"] == "A" and len(tr["steps"]) == 1

    assert client.get("/api/example_img/demo/0/map").headers["content-type"] == "image/png"
    assert client.get("/api/example_img/demo/0/ego").headers["content-type"] == "image/jpeg"

    assert client.get("/api/example/unrec").status_code == 404          # exists, not recorded
    assert client.get("/api/example/nope").status_code == 404           # unknown id
    assert client.get("/api/example_img/demo/0/bogus").status_code == 404  # bad `which`


def test_promote_from_run(tmp_path, monkeypatch):
    """record_examples.promote_from_run freezes a logged run (transcript + cached slides) into
    an example, with no agent call: steps + answer from outputs/runs, slides from cache/web_plan."""
    import importlib.util
    import cv2

    spec = importlib.util.spec_from_file_location("record_examples", "scripts/record_examples.py")
    rec = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rec)

    runs = tmp_path / "runs"
    runs.mkdir()
    cache = tmp_path / "web_plan"
    exdir = tmp_path / "examples"
    exdir.mkdir()
    (exdir / "manifest.json").write_text(json.dumps([
        {"id": "demo", "scene": "scene01", "walk": "001", "frame": 5,
         "obj_id": "obj_x", "prompt": "hi"}]))
    full = "abc123ff0011"
    (runs / f"20260101T000000-{full[:8]}.json").write_text(json.dumps({
        "run_id": full, "scene": "scene01", "walk": "001", "obj_id": "obj_x", "prompt": "hi",
        "steps": [{"thought": "t", "code": "c", "obs": "o", "reasoning": None}],
        "outcome": {"answer": "A", "status": "ok", "object_ids": ["obj_x"], "value": None,
                    "unit": None, "verdict": None, "confidence": None, "place": None},
    }))
    cdir = cache / full
    cdir.mkdir(parents=True)
    cv2.imwrite(str(cdir / "s0_map.png"), np.zeros((4, 4, 3), np.uint8))
    cv2.imwrite(str(cdir / "s0_ego.png"), np.zeros((4, 4, 3), np.uint8))
    (cdir / "plan.json").write_text(json.dumps({"steps": [
        {"note": "n", "ego": f"/api/plan_img/{full}/0/ego", "map": f"/api/plan_img/{full}/0/map"}]}))

    monkeypatch.setattr(rec, "_EXAMPLES_DIR", exdir)
    monkeypatch.setattr(rec, "_PLAN_CACHE", cache)
    monkeypatch.setattr(rec.config, "RUN_LOG_DIR", str(runs))

    ex = json.loads((exdir / "manifest.json").read_text())[0]
    rec.promote_from_run(ex, full, force=False)

    tr = json.loads((exdir / "demo" / "trace.json").read_text())
    assert tr["done"]["answer"] == "A" and len(tr["steps"]) == 1
    assert tr["plan"]["steps"][0]["map"] == "/api/example_img/demo/0/map"
    assert tr["plan"]["steps"][0]["ego"] == "/api/example_img/demo/0/ego"
    assert (exdir / "demo" / "s0_map.png").is_file()
    assert (exdir / "demo" / "s0_ego.jpg").is_file()      # cached PNG re-encoded to JPEG
