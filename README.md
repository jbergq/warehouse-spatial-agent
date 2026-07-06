# Warehouse Spatial Agent

A spatial-reasoning agent whose action space is **Python over a composable, temporal Scene API**.

The API sits on top of a semantic 3D warehouse map, letting a multimodal LLM agent query, simulate, and verify spatial facts instead of guessing them. Ask a question, point at something in a walkthrough video, or request a plan: the agent grounds its answer in scene entities, uses visual evidence when needed, and plans multi-step maneuvers and routes by forking the world forward, verifying as it goes.

Built with the Claude Agent SDK and a pure NumPy/OpenCV spatial stack, running over the open [Staer "Warehouses" dataset](https://huggingface.co/datasets/staerrobotics/warehouses)
(see [Dataset attribution](#dataset-attribution)).

![Point & Ask: three worked examples on the ego camera + top-down plan](assets/demo.webp)

> _Point & Ask: click something in a walkthrough video, or just ask in words. The agent grounds it to
> the real entity, then plans by forking the world forward, shown on the ego camera and the top-down
> map together. Three examples: retrieve a **buried** pallet (relocate → pick → restore), retrieve a
> **flanked** pallet, and **plan a route** by landmarks. Want to try it yourself?
> [Run the interactive web demo](#how-to-run)._

## Where this sits

This repo assumes an upstream perception stack maintains a live semantic 3D map of the facility,
and asks the question above it: given a good map, what does effective spatial reasoning over it
look like? The dataset's ground-truth scene graph stands in for that mapping layer, which keeps
the reasoning problem isolated and evaluable. That map is assumed perfect here, which no real
facility's ever is. [Limitations and non-goals](#limitations-and-non-goals) covers what changes
when it is noisy, stale, or incomplete.

```
┌────────────────────────────────────────────────────────────┐
│  AGENT  (multimodal LLM)                                   │ ─┐
│  writes Python, looks at frames; owns goals, trade-offs,   │  │
│  and when to verify visually                               │  │
├────────────────────────────────────────────────────────────┤  │  this repo
│  SCENE API  (typed world model, pure NumPy/OpenCV)         │  │
│  query · geometry · temporal forks (move/pick/place) ·     │  │
│  grounding views                                           │ ─┘
├────────────────────────────────────────────────────────────┤
│  LIVE SEMANTIC 3D MAP  (assumed given)                     │
│  the upstream perception/mapping stack; here, the          │
│  dataset's ground-truth scene graph stands in for it       │
└────────────────────────────────────────────────────────────┘
```

## Core idea: code is the action space

Most tool-using agents pick from a fixed menu of tools. This repo proposes making the action space
**Python over a `scene` object** instead.

An LLM is strongest where a spatial task is underspecified: interpreting loose intent, resolving which entities matter, handling surprises like blocked paths or failed picks, and composing scene context with policy, inventory data, and recovery strategies. It is weakest where a warehouse depends on precision: metric geometry. Distances, clearances, occlusions, support relations, and routes should not be inferred from pixels or carried inside the language model; they are far more reliable if instead computed by a Scene API, where spatial facts are measured, queried, simulated, and verified.

The hard part is drawing the boundary. Put too little in the API and the model is forced to do the geometry it is worst at. Put too much in the API and it becomes a brittle rules system for anticipated cases only. The right interface is a small set of composable primitives, with Python as the seam: the model interprets intent, reads visual context, proposes programs, and handles exceptions; the deterministic world model executes queries, tests alternatives, and verifies spatial truth. Most warehouse questions are compositions, not lookups: filter objects, rank candidates, check constraints, simulate moves, and choose the safest valid action.

### What this implies for the Scene API

The Scene API is not a second brain or a warehouse rules engine. Its job is to expose reliable spatial truth in a form the model can compose.

- **Compute spatial facts; let the model compose them.** Geometric and relational facts come from deterministic code over the world model, not from model intuition.
- **Keep the core primitive and composable.** The lowest layer should expose general spatial operations that can be combined flexibly in Python.
- **Promote patterns, not guesses.** Higher-level conveniences should be added only once they emerge as repeated compositions, not baked in prematurely as one-off rules.
- **Make verification explicit.** The API should make it cheap to test alternatives, simulate consequences, and check constraints before committing to an action.

## The agent loop

The agent is deliberately thin ([`wsa/agent/`](wsa/agent/)): the Claude Agent SDK drives a loop
around a single tool, `run_python`.

- Each snippet runs in a sandboxed Scene-API namespace. Printed output and any `see()` image
  return as the next observation.
- Errors come back quoting the failing line. A multi-step plan is a draft to simulate and
  revise, never returned unchecked.
- The semantic exits are `answer(...)`, `clarify(...)`, and `unsatisfiable(...)`.
  `answer(...)` is for grounded responses, including determinate negatives and qualified
  answers. `clarify(...)` asks for one missing user choice. `unsatisfiable(...)` is for
  clear requests whose requested fact, action, or output cannot be produced from the scene,
  stored attributes, supported API, or visible evidence. Every run persists as a JSON transcript.

A real trace ("What is in front of you?"):

```
run_python:
  fl = view.objects().of_class("forklift")
  near = min(view.objects(), key=lambda e: (abs(view.bearing(e)), view.distance(e)))
  print(near.id, near.cls, round(view.distance(near),1), "m", round(view.bearing(near)), "deg")
OBS: obj_033200 barrel 4.8 m -1 deg
run_python:
  answer("Directly in front is obj_033200, a barrel ~4.8 m ahead.", object_ids=["obj_033200"])
```

## The Scene API

`wsa.scene.Scene` is a queryable, **temporal** world model. You compose `Selection`s the way you
would write a query and measure with geometry primitives. The key idea is that **acting forks the
world**: `move`/`pick`/`place` return a *new* `Scene`, so a multi-step plan is an immutable
lineage you can render, diff, and inspect. Full API reference:
[`wsa/scene/README.md`](wsa/scene/README.md).

```python
from wsa.scene import Scene

scene = Scene.load("scene01")

# An order needs this specific pallet, but it is buried: retrieving it costs
# relocating the separate loads stacked on top.
p = scene["obj_005848"]
blockers = p.stack_above().sorted(lambda e: e.bottom, desc=True)   # loads resting on it, top-down
print(p.id, p.support(), blockers.count(), "loads to relocate")   # obj_005848 floor 2 loads to relocate

# Fork the world to build the plan: offload each load onto clear floor, route an
# AMR to the now-exposed pallet, then pick it. Each move/pick returns a NEW scene.
s = scene
for u in blockers:
    s = s.move(u, to=s.free_space().place(u.width, u.length))  # re-checks the freed floor each step
route = s.route("dock_2", p)                                   # A* over the costmap, on the UPDATED world
s = s.pick(p)                                                  # picks the unit + the cargo it carries
plan = s.history()                                             # [move, move, pick] = an auditable plan
```

This sketch offloads and picks. The agent's real retrieval also weighs whether the cost is worth
paying, keeps its staging clear and re-pickable, and restores the bay. Broader query, geometry,
and navigation examples live in the [Scene API cookbook](demos/scene_api_demo.py).

The API is deliberately layered: precise primitives underneath (`free_space`, `route`,
`stack_above`), composed conveniences like `Lane` on top, and the agent works at either
altitude. It is also pure (no LLM inside), so it is safe to expose as an action space and cheap
to verify: deterministic contract tests gate the API, and typed eval suites
([`evals/`](evals/)) score the agent on structured outcomes and committed plans, never on prose,
with an LLM judge that advises but never gates.

## Limitations and non-goals

- **A static dataset, not a simulation.** We are limited to fixed scenes and pre-generated
  walkthroughs. The agent reasons and plans against a world that never moves or reacts: no
  physics, no other agents, nothing to execute against. In a simulator the same spatial reasoning
  becomes interactive: act, watch the world change, reason again. The dataset is Isaac Sim, so
  these scenes could be driven there, and eventually trained on with RL over the same code action
  space.
- **The map is assumed perfect.** A real semantic map misses objects, mislabels them, and goes
  stale. A production agent would treat the map as *evidence*: cross-check it, verify visually
  when a decision is load-bearing, abstain rather than overcommit. The `see()` path and the typed
  abstentions prototype that posture, but here the scene graph is ground truth.
- **A pre-trained model, no post-training.** The agent is a general multimodal model, used as-is.
  Nothing about it is fine-tuned or post-trained toward warehouses, spatial reasoning, or this
  Scene API: the domain competence lives entirely in the prompt and the primitives, not in the
  weights. Adapting the model to the task, for instance post-training on spatial-reasoning traces,
  is a lever this demo deliberately does not pull.
- **The Scene API is illustrative, not exhaustive.** It is a worked example of a spatial-reasoning
  action space, not a complete or production-hardened one. Its primitives cover the questions and
  plans in this demo. A real system would need broader coverage and more detailed benchmarks to
  know where it breaks.
- **Cloud-side only.** A real deployment would split the work across edge and cloud: perception
  and some light reasoning on the robot, the heavier models and the shared persistent map in the
  cloud. This codebase is only the cloud half.

## How to run

The agent runs on Claude through the Claude Agent SDK, which drives the Claude Code CLI under
the hood. You need the Claude Code CLI installed and logged in with an active Claude
subscription, which the SDK reuses. Everything else is CPU-only, with no API keys or GPU.

```bash
# 1. Install (CPU-only)
uv sync

# 2. Download a scene slice (the dataset is gated: request access + `hf auth login` first)
uv run python scripts/download.py --scene scene01

# 3. Test run the Scene API directly (no agent/Claude needed)
uv run python -u demos/scene_api_demo.py

# 4. Launch the Point & Ask web UI (open http://127.0.0.1:8000)
uv run wsa-web

# 5. Run the deterministic test suite / an agent-behavior eval suite
uv run pytest
uv run evals grounding    # or --list, or --all
```

The agent is `ClaudeSDKAgent`. Model and reasoning effort are set in `wsa/config.py`.

## Dataset attribution

Built on the **Staer "Warehouses" dataset**
([`staerrobotics/warehouses`](https://huggingface.co/datasets/staerrobotics/warehouses)):
synthetic Isaac-Sim scenes with scene-graph OBBs, camera poses, and stereo RGB walkthroughs,
released under **CC-NC-SA**. Not re-hosted here, non-commercial use only, please attribute Staer.
