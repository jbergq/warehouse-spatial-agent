import os

import numpy as np
import pytest

from wsa.agent import executor as ex
from wsa.agent.executor import Executor, terminal_to_outcome

_HAS_SCENE02 = os.path.isdir("data/scene02")


def _x(view=None, can_see=True):
    return Executor(world=object(), view=view, can_see=can_see)


def test_print_becomes_observation():
    r = _x().run("print(2 + 3)")
    assert r.terminal is None and r.observation.strip() == "5"


def test_answer_sets_terminal_and_ids():
    r = _x().run("answer('done', object_ids=['obj_1'])")
    assert r.terminal.kind == "answer" and r.terminal.text == "done"
    assert r.terminal.object_ids == ["obj_1"] and r.terminal.found is True


def test_clarify_sets_terminal():
    r = _x().run("clarify('which dock?')")
    assert r.terminal.kind == "clarify" and r.terminal.text == "which dock?"


def test_unsatisfiable_sets_terminal_and_maps_status():
    r = _x().run("unsatisfiable('no manifest; contents are not in the map')")
    assert r.terminal.kind == "unsatisfiable"
    assert r.terminal.text == "no manifest; contents are not in the map"
    assert terminal_to_outcome(r.terminal, []).status == "unsatisfiable"


def test_unsatisfiable_preserves_referenced_object_id():
    # the object the unanswerable question was about should still highlight on the map.
    r = _x().run("unsatisfiable('cannot read the label', object_ids=['obj_006512'])")
    oc = terminal_to_outcome(r.terminal, [])
    assert oc.status == "unsatisfiable" and oc.object_id == "obj_006512"


def test_answer_found_false_stays_unsatisfiable_and_preserves_referenced_object_id():
    r = _x().run("answer('cannot read the label', found=False, object_ids=['obj_006512'])")
    oc = terminal_to_outcome(r.terminal, [])
    assert oc.status == "unsatisfiable"
    assert oc.object_id == "obj_006512"
    assert oc.object_ids is None


def test_error_becomes_observation_not_raise():
    r = _x().run("nope()")
    assert r.terminal is None and "ERROR" in r.observation


def test_error_observation_names_the_failing_line_and_source():
    """A multi-line failure reports WHICH line + its source so the model can correct it."""
    r = _x().run("a = [1, 2]\nb = sum(a)\nc = a[5]\nprint(c)")
    assert r.terminal is None
    assert "line 3" in r.observation and "a[5]" in r.observation
    assert "IndexError" in r.observation


def test_try_except_works_in_sandbox():
    """The model can write defensive try/except: exception classes are in the namespace."""
    r = _x().run("try:\n    x = [][0]\nexcept IndexError:\n    print('caught')")
    assert r.terminal is None and "caught" in r.observation and "ERROR" not in r.observation


def _stub_view(monkeypatch):
    """Monkeypatch executor.View to a lightweight stub that doesn't need a real Scene.

    Tests that use world=object() call this so View construction doesn't attempt to
    access _raw.walks.  The stub exposes the same interface the sandbox and ego/look
    shims rely on: .walk, .idx, .frame, and .score.
    """
    class _SV:
        def __init__(self, world, walk, idx, score=None):
            self.world = world
            self.walk = str(walk)
            self.idx = int(idx)
            self.score = score

        @property
        def frame(self):
            return (self.walk, self.idx)

        def __repr__(self):
            return f"View(walk={self.walk!r}, idx={self.idx})"

    monkeypatch.setattr(ex, "View", _SV)
    return _SV


def test_view_handle_bound(monkeypatch):
    # view is now a View object, not a bare tuple; verify .walk / .idx round-trip
    _stub_view(monkeypatch)
    r = _x(view=("009", 5)).run("print(view.walk, view.idx)")
    assert "009 5" in r.observation
    assert _x().run("print(view)").observation.strip() == "None"


def test_see_collects_image_when_can_see(monkeypatch):
    _stub_view(monkeypatch)
    monkeypatch.setattr(ex.render, "render_ego",
                        lambda *a, **k: np.zeros((4, 4, 3), np.uint8))
    # ego accepts a View: it extracts frame.frame = ("009", 5) and passes to render_ego
    r = _x(view=("009", 5)).run("see(ego(scene, None, frame=view)); print('ok')")
    assert len(r.images) == 1 and r.images[0].endswith(".png")
    assert "ok" in r.observation


def test_see_absent_when_cannot_see():
    r = _x(can_see=False).run("see")
    assert r.terminal is None and "ERROR" in r.observation  # NameError: see not bound


def test_terminal_to_outcome_maps_status():
    t = ex.Terminal(kind="answer", text="x", object_ids=None, found=False, route=None, scene=None)
    assert terminal_to_outcome(t, []).status == "unsatisfiable"


# ───────────────────────────── id-resolution helpers ────────────────────────

def test_to_ids_resolves_strings_and_nested_lists():
    assert ex._to_ids("a") == ["a"]
    assert ex._to_ids(["a", ["b", "c"]]) == ["a", "b", "c"]
    assert ex._to_ids(None) == []


# ───────────────────────────────────────────────────────────── sandbox ───────

def test_runtime_error_becomes_observation_not_crash():
    r = _x().run("scene.does_not_exist()")
    assert r.terminal is None
    assert "ERROR" in r.observation


def test_dangerous_imports_are_blocked():
    # filesystem / network / system modules stay blocked; the message names the module + the allowlist
    for mod in ("os", "sys", "subprocess", "socket", "pathlib"):
        r = _x().run(f"import {mod}").observation
        assert "ERROR" in r and mod in r and "math" in r, mod


def test_safe_imports_are_allowed():
    # pure-computation stdlib (math, itertools, ...) is on the allowlist and actually runs
    r = _x().run("import math\nfrom itertools import count\n"
                 "print(round(math.sqrt(16)), next(count(5)))")
    assert "ERROR" not in r.observation and r.observation.strip() == "4 5"


def test_dangerous_builtins_blocked():
    # the denylist keeps filesystem / execute-string / namespace-escape builtins out of scope
    for call in ("open('/etc/passwd')", "eval('1+1')", "exec('x=1')",
                 "compile('1', '<s>', 'eval')", "globals()", "locals()"):
        assert "ERROR" in _x().run(call).observation, call


def test_safe_builtins_available():
    # a denylist (not an allowlist), so benign builtins the model reaches for just work
    r = _x().run("print(sum([1, 2, 3]), max([4, 5]), next(iter([7, 8])), divmod(9, 2))")
    assert "6 5 7 (4, 1)" in r.observation


# ───────────────────────────────────────────────────────── perception ─────────

def test_view_handle_exposes_user_frame(monkeypatch):
    """`view` is a View for the frame the user is looking at; the agent can see() that exact
    frame with see(ego(scene, None, frame=view)) (target=None → no object outline).
    ego() accepts a View and extracts frame.frame = (walk, idx) before calling render_ego."""
    _stub_view(monkeypatch)
    # view is now a View; check its .walk/.idx attributes
    assert "009 129" in _x(view=("009", 129)).run("print(view.walk, view.idx)").observation
    assert _x().run("print(view)").observation.strip() == "None"

    seen = {}
    monkeypatch.setattr(
        ex.render, "render_ego",
        lambda scene, target, show=None, frame=None, base=None: (
            seen.update(target=target, frame=frame), np.zeros((3, 3, 3), np.uint8))[1])
    r = _x(view=("009", 129)).run("see(ego(scene, None, frame=view))")
    assert len(r.images) == 1 and r.images[0].endswith(".png")
    # ego extracts frame.frame from the View stub → render_ego receives the tuple
    assert seen["target"] is None and seen["frame"] == ("009", 129)


def test_views_binding_lists_candidate_frames(monkeypatch):
    """views() returns View objects (best-first) for the agent to choose."""
    import types
    import wsa.scene.viewsearch as _views
    _stub_view(monkeypatch)  # stub so View works with bare namespace world
    monkeypatch.setattr(_views, "ranked_frames",
                        lambda raw, oid, k=6: [("009", 1598, 0.02), ("009", 1597, 0.019)])
    world = types.SimpleNamespace(_raw=object())    # views() reads scene._raw
    r = Executor(world=world).run(
        "v = views(scene, 'obj_1'); answer(f\"{v[0].frame} {v[0].walk} {v[0].idx}\")")
    assert r.terminal is not None
    assert r.terminal.kind == "answer"
    assert r.terminal.text == "('009', 1598) 009 1598"


def test_topdown_bound_in_sandbox(monkeypatch):
    monkeypatch.setattr(
        ex.render, "render_map",
        lambda scene, within=None, show=None, margin=None, camera=None: np.zeros((2, 2, 3), np.uint8))
    r = _x().run("img = topdown(scene)\nprint('shape', img.shape)")
    assert r.terminal is None
    assert "shape (2, 2, 3)" in r.observation


def test_topdown_accepts_within_and_margin(monkeypatch):
    seen = {}
    monkeypatch.setattr(ex.render, "render_map",
                        lambda scene, within=None, show=None, margin=None, camera=None: (
                            seen.update(within=within, margin=margin, camera=camera),
                            np.zeros((2, 2, 3), np.uint8))[1])
    _x().run("topdown(scene, within='zone_a', show=None, margin=12, camera=('001', 7))")
    assert seen["within"] == "zone_a" and seen["margin"] == 12 and seen["camera"] == ("001", 7)


# ──────────────────────────────────────────── Task C1: View binding ──────────


def test_view_binding_is_a_View_object():
    """The sandbox `view` binding is a real View (not a tuple) when a frame is set."""
    from wsa.scene import Scene
    sc = Scene.load("scene01", walks=["009"])
    ex_obj = Executor(sc, view=("009", 5))
    out = ex_obj.run("print(type(view).__name__, view.walk, view.idx)")
    assert "View 009 5" in out.observation


def test_views_returns_View_objects():
    """views(scene, target) returns a list of View objects (each with .walk/.idx/.frame)."""
    from wsa.scene import Scene
    sc = Scene.load("scene01", walks=["009"])
    ex_obj = Executor(sc)
    out = ex_obj.run("vs = views(scene, 'obj_004240'); print(type(vs[0]).__name__, vs[0].walk)")
    assert "View" in out.observation


def test_run_times_out_on_a_runaway_snippet():
    from wsa.agent.executor import Executor
    # a CPU-bound loop with no imports needed; a 0.2s cap fires long before it finishes
    # Using 10**8 instead of 10**9 to reduce leaked spinner time (~2-3s vs ~20-30s after test).
    res = Executor(world=object(), timeout=0.2).run("for _ in range(10**8):\n    pass")
    assert "exceeded" in res.observation and res.terminal is None


def test_run_still_captures_print_and_errors():
    from wsa.agent.executor import Executor
    ok = Executor(world=object()).run("print('hello', 41 + 1)")
    assert "hello 42" in ok.observation
    err = Executor(world=object()).run("x = 1 / 0")
    assert "ERROR at line 1" in err.observation and "ZeroDivisionError" in err.observation


def _terminal(code):
    from wsa.agent.executor import Executor
    res = Executor(world=object()).run(code)
    assert res.terminal is not None, f"expected a terminal; got obs={res.observation!r}"
    return res.terminal

def test_answer_value_verdict_place_build_typed_terminals():
    from wsa.agent.executor import terminal_to_outcome
    tv = _terminal('answer.value(528, "528 pallets in the south zone", unit="pallets")')
    assert tv.kind == "value" and tv.value == 528 and tv.unit == "pallets"
    ov = terminal_to_outcome(tv, [])
    assert ov.status == "solved" and ov.value == 528 and ov.unit == "pallets" and ov.answer.startswith("528")

    tb = _terminal('answer.verdict(True, "Yes, reachable", confidence=0.9)')
    assert tb.kind == "verdict" and tb.verdict is True and tb.confidence == 0.9
    assert terminal_to_outcome(tb, []).verdict is True

    tp = _terminal('answer.place((54.8, 31.0), "fits in the middle zone")')
    assert tp.kind == "place" and tp.place == (54.8, 31.0)
    assert terminal_to_outcome(tp, []).place == (54.8, 31.0)

def test_typed_answers_carry_object_ids_and_route():
    from wsa.agent.executor import terminal_to_outcome
    tv = _terminal('answer.verdict(True, "reachable", object_ids=["obj_x"], route=None)')
    assert tv.object_ids == ["obj_x"]
    ov = terminal_to_outcome(tv, [])
    assert ov.object_id == "obj_x" and ov.verdict is True
    tval = _terminal('answer.value(5, "five", unit="m", object_ids=["a", "b"])')
    assert terminal_to_outcome(tval, []).object_ids == ["a", "b"]

def test_generic_answer_with_multiple_ids_is_still_solved():
    from wsa.agent.executor import terminal_to_outcome
    t = _terminal('answer("target and blockers", object_ids=["target", "blocker_a", "blocker_b"])')
    oc = terminal_to_outcome(t, [])
    assert t.kind == "answer"
    assert oc.status == "solved"
    assert oc.object_id == "target"
    assert oc.object_ids == ["target", "blocker_a", "blocker_b"]
    assert oc.answer == "target and blockers"


def test_generic_answer_found_false_compatibility():
    from wsa.agent.executor import terminal_to_outcome
    t2 = _terminal('answer("cannot be done", found=False)')
    assert terminal_to_outcome(t2, []).status == "unsatisfiable"


def test_clip_keeps_head_and_tail_not_just_tail():
    """A long observation is middle-clipped: the HEAD (e.g. nearest-first rows) survives, unlike the
    old tail slice that dropped it, and the tail (final values / errors) survives too."""
    from wsa.agent.executor import _clip, _OBS_LIMIT

    text = "\n".join(f"row {i:04d}" for i in range(3000))   # far over the limit
    out = _clip(text)
    assert out.startswith("row 0000")                        # head kept (old tail-slice dropped it)
    assert out.rstrip().endswith("row 2999")                 # tail kept
    assert "omitted" in out                                  # omission is marked
    assert len(out) <= _OBS_LIMIT + 200                      # about the limit plus the marker
    assert _clip("short output") == "short output"           # under limit: unchanged


def test_ndarray_prints_in_sandbox():
    """numpy arrays from the Scene API (a region's bbox/center) print in the sandbox without the
    'Unable to configure default ndarray.__str__' error. numpy configures array str/repr lazily via
    __import__; the sandbox exposes the real __import__ so that library-internal import works, while
    the agent's own imports stay blocked (see test_imports_are_blocked)."""
    from wsa.scene import Scene
    sc = Scene.load("scene01", walks=["009"])
    r = Executor(sc).run(
        "a = scene.aisles()[0]\nprint('bbox', a.bbox)\nprint('center', repr(a.center))")
    assert r.terminal is None
    assert "ERROR" not in r.observation
    assert "bbox" in r.observation and "center" in r.observation


def test_direct_dunder_import_is_blocked():
    """The agent cannot dodge the import block by calling __import__ directly: the AST guard rejects
    a bare __import__ reference even though the real __import__ is exposed for library internals."""
    r = _x().run("__import__('os').system('echo hi')")
    assert r.terminal is None and "ERROR" in r.observation
    assert "not available" in r.observation


def test_from_import_is_blocked():
    """`from X import Y` is blocked too (not just plain `import X`)."""
    r = _x().run("from os import path\nprint(path)")
    assert r.terminal is None and "ERROR" in r.observation


def test_dunder_builtins_reference_is_blocked():
    """The agent cannot fish __import__ out of __builtins__: a bare __builtins__ reference is
    rejected, keeping the getattr(__builtins__, '__import__') escape closed."""
    r = _x().run("getattr(__builtins__, '__import__')('os')")
    assert r.terminal is None and "ERROR" in r.observation


# ────────────────────────────────────── Task 3: pre-set AMR from the ego view ────


def test_no_view_leaves_amr_unset():
    from wsa import structs
    from wsa.scene import Scene
    from wsa.scene.world import World
    import numpy as np
    w = World(objects=[], camera=structs.Camera(K=np.eye(3), width=8, height=8),
              walks={}, bounds=(-1.0, -1.0, 1.0, 1.0))
    r = Executor(world=Scene(w), view=None).run("print(scene.amr)")
    assert r.observation.strip() == "None"


@pytest.mark.skipif(not _HAS_SCENE02, reason="scene02 not downloaded")
def test_view_sets_amr_and_view_is_the_amr_view():
    from wsa.scene import Scene
    world = Scene.load("scene02")
    walk = list(world._raw.walks)[0]
    r = Executor(world=world, view=(walk, 0)).run(
        "print(scene.amr is not None, scene.amr.view is view, "
        "round(scene.amr.pos[0], 2) == round(float(view.pos[0]), 2))")
    assert "True True True" in r.observation
