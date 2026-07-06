"""Frozen project-wide constants.

No imports from other wsa modules. All project assumptions live here so that
every other module can import from one authoritative place.
"""
from __future__ import annotations

DATA_DIR = "data"
DEFAULT_SCENE = "scene01"
DEFAULT_WALKS = ["001", "002", "004", "006", "007", "008", "009"]  # scene01's walkthroughs
OPTICAL = "gl"  # camera optical convention (verified)
COSTMAP_RES_M = 0.1  # metres per cell
ROBOT_RADIUS_M = 0.4  # virtual AMR radius (for costmap inflation)
OBSTACLE_HEIGHT_BAND = (0.05, 2.0)  # only objects intersecting this z-band are ground obstacles
EXCLUDE_CLASSES = {
    "floor",
    "ceiling",
    "ceiling_light",
    "truss",
    "pipe",
    "wiring",
    "ventilation",
    "wall_light",
    "alarm",
    "camera",
    "phone",
}
TARGET_CLASSES = {
    "box",
    "crate",
    "pallet",
    "fire_equipment",
    "drum",
    "jerrican",
    "conveyor",
    "rack",
    "shelving",
    "bin",
    "tote",
}
TOP_K = 4  # default best-views to keep per object
CROP_PAD_FRAC = 0.2  # padding around a projected OBB when cropping
CACHE_DIR = "cache"
# Per-run transcript logging: each /api/ask is persisted as one JSON under RUN_LOG_DIR
# (scene/walk/frame/query + every step's thought/code/observation/reasoning +
# the outcome + the plan), so a failed interactive session can be analysed post-hoc.
LOG_RUNS = True
RUN_LOG_DIR = "outputs/runs"
# Agent (Claude SDK) model + reasoning effort. Opus at medium effort is the default:
# the multi-step spatial-planning loop benefits from the extra reasoning room per step
# (with no explicit effort, the agent tends to grind numerically and abandon near-miss plans).
# AGENT_MODEL: None = SDK default ("sonnet"). AGENT_EFFORT: low | medium | high | xhigh | max (None = SDK default).
AGENT_MODEL = "opus"
AGENT_EFFORT = "medium"
# Extended-thinking config for the SDK. `display: "summarized"` is REQUIRED for the thinking TEXT
# to be returned: the SDK default omits it, so ThinkingBlocks arrive empty and the UI shows no
# reasoning. "adaptive" lets the model size its own thinking within the effort envelope. None =
# SDK default (thinking on but text omitted).
AGENT_THINKING = {"type": "adaptive", "display": "summarized"}
MAX_STEPS = 40  # was 32; route-aware self-critique (plan_routes + see + one reorder/restart) adds a
                # few turns to the deepest multi-blocker retrievals. Still a backstop, not a target.
EXEC_TIMEOUT_S = 360.0  # per-snippet wall-clock cap (s): generous enough that a slow/heavy snippet
                        # (a big aggregate, an unbatched loop) completes rather than being abandoned;
                        # only genuine runaways are cut.
# The SDK ferries tool results as JSON-RPC with a ~1 MB message buffer; a full 1080p PNG
# (~4 MB base64) overflows it. Downscale + JPEG-encode so the block fits comfortably (vision
# models cap resolution anyway).
SEE_MAX_DIM = 1024
# Tunable DESIGN CHOICE: the effort BUDGET for retrieving one pallet: how many OTHER loads
# the agent may relocate-and-restore to reach a buried/blocked target before it's judged not
# worth it. ~1-2 = move an easy blocker aside; large = deep multi-row piles. Injected into the
# system prompt as {budget}; tune (and later formalise) over time.
RETRIEVAL_EFFORT_BUDGET = 4
BEAM_TOL = 0.25       # m: a rack beam supports a pallet if its top is within this of the pallet's bottom
CONTACT_TOL = 0.10    # m: a pallet-unit supports another if its unit-top is within this of the bottom
                      #    (genuine stacks touch: real-data gaps max ~0.005 m; 0.1 excludes ~18 cm shelf gaps)
FLOOR_TOL = 0.30      # m: a pallet is on the floor if its bottom is within this of ground (z=0)
STACK_CELL = 0.6  # m: footprint cell size for grouping vertical stacks
