"""The agent's ACTION SPACE.

`Executor.run(code)` execs one Python snippet against a curated Scene-API namespace and
returns a `StepResult` (observation text + optional Terminal + any images the model surfaced
via `see()`). It owns the terminal protocol (`answer`/`clarify`) and the forked-Scene capture
that becomes the Plan. The `ClaudeSDKAgent` driver calls `run` to execute each step.

Namespace is FRESH per call (the driver re-sends the transcript); persistence is a future knob.
"""
from __future__ import annotations

import ast
import contextlib
import io
import os
import sys
import tempfile
import threading
from dataclasses import dataclass, field

import cv2
import numpy as np

from wsa import config, structs  # config for EXEC_TIMEOUT_S
from wsa.scene import render
from wsa.scene import scene as spatial
from wsa.scene.view import View

# ---------------------------------------------------------------------------
# Private helpers for Executor.run: internal utilities (not public API).
# ---------------------------------------------------------------------------

# The model's snippet runs with the FULL builtins EXCEPT the few that touch the filesystem, execute
# strings, or reach the interpreter namespace. A DENYLIST, not an allowlist: benign builtins the model
# reaches for (next, iter, divmod, frozenset, ...) just work instead of NameError-ing one at a time.
# This is a light speed-bump, not a jail (a determined gadget escape via object.__subclasses__ is
# still possible), paired with the source-level import / __import__ / __builtins__ block below.
# __import__ itself STAYS (copied from the full builtins) so LIBRARIES (numpy, cv2, ...) can lazily
# import their own internals; the agent is blocked from naming it by _agent_import_error.
_BLOCKED_BUILTINS = frozenset({
    "open", "eval", "exec", "compile", "input", "breakpoint",   # filesystem / execute-string / stdin
    "globals", "locals", "vars",                                # reach __builtins__ -> __import__
    "exit", "quit",                                             # SystemExit would kill the executor
})
_ALL_BUILTINS = __builtins__ if isinstance(__builtins__, dict) else vars(__builtins__)
_SAFE_BUILTINS = {k: v for k, v in _ALL_BUILTINS.items() if k not in _BLOCKED_BUILTINS}


# Cap on the observation text handed back to the model per step. Middle-clip (keep head + tail) so a
# long listing keeps both its first rows (often the most relevant, e.g. nearest-first) and its final
# printed values or error, rather than dropping the head like a plain tail slice would.
_OBS_LIMIT = 4000


def _clip(text: str, limit: int = _OBS_LIMIT) -> str:
    """Clip `text` to about `limit` chars by dropping the MIDDLE, marking the omission."""
    if len(text) <= limit:
        return text
    head = limit * 2 // 3
    tail = limit - head
    omitted = len(text) - head - tail
    return (f"{text[:head]}\n"
            f"... [{omitted} chars omitted; print fewer rows or aggregate to see all] ...\n"
            f"{text[-tail:]}")


# Pure-computation stdlib the agent MAY import: math and friends, precise numbers, data-structure and
# functional helpers, string/JSON/regex tools. All operate on values already in memory, no filesystem,
# network, subprocess, or code execution, so allowing them widens nothing dangerous while unblocking
# natural numeric code (the model reaches for `import math`).
_ALLOWED_IMPORTS = frozenset({
    "math", "cmath", "statistics", "decimal", "fractions", "random",
    "itertools", "functools", "operator", "collections", "heapq", "bisect",
    "re", "json", "string", "numpy",
})

# Names the agent may not reference: __import__ would re-enable importing ANYTHING (side-stepping the
# allowlist), __builtins__ is the door to it via getattr/subscript. Both live in the namespace for
# libraries + the interpreter, not the agent, so the source-level check keeps them out of the snippet.
_BLOCKED_NAMES = frozenset({"__import__", "__builtins__"})


def _import_blocked(mod: str) -> str:
    """ERROR message for a rejected import: name the module and the modules that ARE allowed."""
    allowed = ", ".join(sorted(_ALLOWED_IMPORTS))
    return (f"ERROR: import of `{mod}` is not available in the sandbox (it could touch the filesystem, "
            f"network, or system). You MAY import these pure-computation modules: {allowed}. numpy is "
            f"also already bound as `np`, and the Scene API + bound helpers (scene, view, see, ego, "
            f"topdown, answer, ...) need no import.")


def _agent_import_error(code: str) -> str | None:
    """Constrain imports in the AGENT's snippet at the source level: allow a curated allowlist of safe,
    pure-computation modules (_ALLOWED_IMPORTS), reject any other import, and reject a direct reference
    to __import__ / __builtins__ (which would side-step the allowlist). Libraries still import their own
    internals at runtime via the real __import__ (exposed in _SAFE_BUILTINS)."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None                                   # let compile()/exec surface it with a line no.
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] not in _ALLOWED_IMPORTS:
                    return _import_blocked(alias.name)
        elif isinstance(node, ast.ImportFrom):
            # relative import (level>0) names no allowlistable module; absolute: check the top package.
            if node.level or (node.module or "").split(".")[0] not in _ALLOWED_IMPORTS:
                return _import_blocked(node.module or ".")
        elif isinstance(node, ast.Name) and node.id in _BLOCKED_NAMES:
            return _import_blocked(node.id)
    return None


def _to_ids(items) -> list[str]:
    """Resolve Entity / Selection / Stack / id / nested lists to a flat list of ids."""
    if items is None:
        return []
    if not isinstance(items, (list, tuple, set)):
        items = [items]
    out: list[str] = []
    for it in items:
        if isinstance(it, str):
            out.append(it)
        elif isinstance(it, spatial.Entity):
            out.append(it.id)
        elif isinstance(it, spatial.Selection):
            out.extend(it.ids())
        elif isinstance(it, spatial.Stack):
            out.extend(it.members.ids())
        elif isinstance(it, (list, tuple, set)):
            out.extend(_to_ids(it))
    return out


# ---------------------------------------------------------------------------
# Core types
# ---------------------------------------------------------------------------


@dataclass
class Terminal:
    kind: str                     # "answer" | "clarify" | "unsatisfiable" | "value" | "verdict" | "place"
    text: str
    object_ids: list | None
    found: bool
    route: object | None
    scene: object | None
    value: object | None = None
    unit: str | None = None
    verdict: bool | None = None
    confidence: float | None = None
    place: object | None = None


@dataclass
class StepResult:
    observation: str
    terminal: Terminal | None = None
    images: list = field(default_factory=list)


class _Done(Exception):
    def __init__(self, terminal: Terminal):
        self.terminal = terminal


# ---------------------------------------------------------------------------
# Executor
# ---------------------------------------------------------------------------


class Executor:
    def __init__(self, world, *, view=None, can_see: bool = True, timeout: float | None = None):
        self.world = world
        self.view = view
        self.can_see = can_see
        self.timeout = config.EXEC_TIMEOUT_S if timeout is None else float(timeout)

    def run(self, code: str) -> StepResult:
        blocked = _agent_import_error(code)
        if blocked is not None:
            return StepResult(observation=blocked, images=[])
        shown: list[str] = []
        images: list[str] = []

        class _Answer:
            """answer(text, …) is the generic answer (unchanged); .value/.verdict/.place are typed."""
            def __call__(self, text, object_ids=None, found=True, route=None, scene=None):
                raise _Done(Terminal("answer", str(text), _to_ids(object_ids) or shown or None,
                                     bool(found), route, scene))

            # typed answers name only their own object_ids (no show() fallback: they're
            # about the payload, not the explored set)
            def value(self, x, text, *, unit=None, object_ids=None):
                raise _Done(Terminal("value", str(text), _to_ids(object_ids) or None, True, None, None,
                                     value=x, unit=unit))

            def verdict(self, b, text, *, confidence=None, object_ids=None, route=None):
                raise _Done(Terminal("verdict", str(text), _to_ids(object_ids) or None, True, route, None,
                                     verdict=bool(b), confidence=confidence))

            def place(self, where, text, *, object_ids=None):
                raise _Done(Terminal("place", str(text), _to_ids(object_ids) or None, True, None, None,
                                     place=where))

        answer = _Answer()

        def clarify(question):
            raise _Done(Terminal("clarify", str(question), None, True, None, None))

        def unsatisfiable(text, object_ids=None):
            # A distinct terminal (not answer(found=False)): a first-class "I can't produce
            # what was asked" so the agent has a verb to reach for, not a flag to remember.
            raise _Done(Terminal("unsatisfiable", str(text), _to_ids(object_ids) or None,
                                 False, None, None))

        def show(*items):
            shown.extend(_to_ids(list(items)))

        def ego(scene, target, show=None, frame=None):
            if hasattr(frame, "frame"):    # accept a View (or any object with .frame)
                frame = frame.frame
            if isinstance(frame, dict):
                frame = frame.get("frame")
            return render.render_ego(scene, target, show, frame=frame)

        def topdown(scene, within=None, show=None, margin=None, camera=None):
            if hasattr(camera, "frame"):   # accept a View (or any object with .frame)
                camera = camera.frame
            return render.render_map(scene, within, show, margin=margin, camera=camera)

        def views(scene, target, k=6):
            from wsa.scene import viewsearch as _views
            oid = target.id if hasattr(target, "id") else target
            return [View(scene, w, f, score=s)
                    for w, f, s in _views.ranked_frames(scene._raw, oid, k=k)]

        def see(image):
            """Route an image (a BGR array from ego/topdown) into MY OWN next-turn context."""
            fd, path = tempfile.mkstemp(suffix=".png", prefix="wsa_see_")
            os.close(fd)
            cv2.imwrite(path, np.asarray(image))
            images.append(path)
            print(f"[image {len(images)} attached, you will see it next turn]")

        _v = View(self.world, *self.view) if self.view else None
        _scene = self.world
        if _v is not None and hasattr(self.world, "starting_at"):
            _scene = self.world.starting_at((float(_v.pos[0]), float(_v.pos[1])),
                                            width=config.ROBOT_RADIUS_M * 2.0, view=_v)
        ns = {"scene": _scene, "answer": answer, "clarify": clarify,
              "unsatisfiable": unsatisfiable, "show": show,
              "ego": ego, "topdown": topdown, "views": views,
              "view": _v,
              "View": View,
              "np": np, "__builtins__": _SAFE_BUILTINS}
        if self.can_see:
            ns["see"] = see

        buf = io.StringIO()
        box: dict = {}

        def _work():
            try:
                exec(compile(code, "<agent>", "exec"), ns)  # noqa: S102 (trusted local demo)
                box["status"] = "ok"
            except _Done as d:
                box["status"], box["terminal"] = "done", d.terminal
            except BaseException:                       # noqa: BLE001 (captured for _format_error)
                box["status"], box["exc_info"] = "error", sys.exc_info()

        worker = threading.Thread(target=_work, daemon=True)
        with contextlib.redirect_stdout(buf):           # main owns the redirect → restored on exit
            worker.start()
            worker.join(self.timeout)
        out = buf.getvalue().strip()
        if worker.is_alive():                           # overran, abandon it (daemon; dies with the process)
            msg = (f"ERROR: the snippet exceeded the {self.timeout:g}s limit and was abandoned: "
                   "likely an unbounded loop or a very heavy all-pairs aggregate; bound or simplify it.")
            # The abandoned worker may still call see() (mutating the shared images list + writing PNGs)
            # after we return, and the caller unlinks res.images, so don't hand it the live list.
            return StepResult(observation=_clip(((out + "\n") if out else "") + msg), images=[])
        if box.get("status") == "done":
            return StepResult(observation=_clip(out or "(done)"), terminal=box["terminal"],
                              images=images)
        if box.get("status") == "error":
            obs = (out + "\n" if out else "") + _format_error(code, box["exc_info"])
            return StepResult(observation=_clip(obs), images=images)
        return StepResult(
            observation=_clip(out or "(no output: call answer(...) or print() something)"),
            images=images)


def _format_error(code: str, exc_info=None) -> str:
    """A model-actionable error line: the failing line number + its source + the exception.

    The bare exception type/message ("IndexError: list index out of range") doesn't tell the
    model WHICH statement failed in a multi-line block, so it can't correct. We walk the
    traceback to the deepest frame in the model's own code ("<agent>") and quote that line.

    `exc_info` is supplied when the code ran in a worker thread, where the caller's
    `sys.exc_info()` is empty.
    """
    etype, evalue, tb = exc_info or sys.exc_info()
    name = etype.__name__ if etype else "Error"
    lineno = None
    while tb is not None:
        if tb.tb_frame.f_code.co_filename == "<agent>":
            lineno = tb.tb_lineno
        tb = tb.tb_next
    if lineno is not None:
        lines = code.splitlines()
        src = lines[lineno - 1].strip() if 1 <= lineno <= len(lines) else ""
        return f"ERROR at line {lineno} (`{src}`): {name}: {evalue}"
    return f"ERROR: {name}: {evalue}"


# ---------------------------------------------------------------------------
# Outcome mapping
# ---------------------------------------------------------------------------


def terminal_to_outcome(terminal: Terminal, steps: list, *, stopped: str = "done") -> structs.Outcome:
    if terminal.kind == "clarify":
        return structs.Outcome(answer=terminal.text, object_id=None, route=None, trace=steps,
                               stopped=stopped, status="clarify", clarification=terminal.text)
    if terminal.kind == "unsatisfiable":
        ids = terminal.object_ids or None
        return structs.Outcome(answer=terminal.text, object_id=(ids[0] if ids else None),
                               route=None, trace=steps, stopped=stopped, status="unsatisfiable")
    if terminal.kind in ("value", "verdict", "place"):
        ids = terminal.object_ids or None
        return structs.Outcome(
            answer=terminal.text, object_id=(ids[0] if ids else None), route=terminal.route,
            trace=steps, stopped=stopped, status="solved",
            object_ids=(ids if ids and len(ids) > 1 else None),
            value=terminal.value, unit=terminal.unit,
            verdict=terminal.verdict, confidence=terminal.confidence, place=terminal.place)
    ids = terminal.object_ids or None
    if not terminal.found:
        return structs.Outcome(
            answer=terminal.text, object_id=(ids[0] if ids else None),
            route=terminal.route, trace=steps, stopped=stopped,
            status="unsatisfiable", object_ids=None,
            scene=terminal.scene)
    return structs.Outcome(
        answer=terminal.text, object_id=(ids[0] if ids else None),
        route=terminal.route, trace=steps, stopped=stopped,
        status="solved", object_ids=ids,
        scene=terminal.scene)
