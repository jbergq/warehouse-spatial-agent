#!/usr/bin/env python
"""Record example runs into wsa/web/examples/<id>/ so the demo can show reasoning
traces on a host with no claude CLI.

Two ways to produce a recording:

  * LIVE capture (needs claude): run the example's agent fresh, capture steps + answer,
    render the plan slides.
        uv run python scripts/record_examples.py                 # every example, live
        uv run python scripts/record_examples.py retrieve-flank  # one (or several), live

  * PROMOTE a specific logged run (no agent call): freeze a run you already did and
    reviewed. Steps + answer come from its transcript (outputs/runs), plan slides from
    the render cache (cache/web_plan). This is the deliberate "review a run, then curate
    it into the demo" route.
        uv run python scripts/record_examples.py retrieve-flank --from-run <run_id>

Pass --force to overwrite an existing recording. The frozen trace.json + slide PNGs are
served read-only by the web UI (/api/example/<id>) and shown instantly when the example
loads (with a "Rerun live" option when claude is present). Re-record after a prompt
change to refresh.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import cv2

from wsa import config
from wsa.agent import get_agent
from wsa.scene import render
from wsa.web.server import (
    _build_ask_query, _EXAMPLES_DIR, _get_scene, _json_default, _PLAN_CACHE)


def _save_ego_jpeg(ego, path: Path) -> None:
    """Downscale a plan ego to <=1280 wide and write it as JPEG (small + fast for the demo)."""
    h, w = ego.shape[:2]
    if w > 1280:
        ego = cv2.resize(ego, (1280, round(1280 * h / w)), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(path), ego, [cv2.IMWRITE_JPEG_QUALITY, 85])


def _clear_slides(out: Path) -> None:
    for stale in [*out.glob("s*_*.png"), *out.glob("s*_*.jpg")]:
        stale.unlink()


def _write_trace(out: Path, steps, done, plan_steps) -> None:
    trace = {"steps": steps, "done": done, "plan": {"steps": plan_steps}}
    (out / "trace.json").write_text(json.dumps(trace, indent=2, default=_json_default))


def record_live(ex: dict, *, force: bool) -> str:
    """Run one example live and freeze its trace.json + plan slides. Returns a status line."""
    eid = ex["id"]
    out = _EXAMPLES_DIR / eid
    if (out / "trace.json").is_file() and not force:
        return f"skip {eid} (already recorded; pass --force to redo)"

    sc = _get_scene(ex["scene"], ex["walk"])
    query, view = _build_ask_query(
        sc, ex["walk"], ex.get("obj_id"), ex.get("frame"), ex["prompt"])

    steps: list[dict] = []

    def on_step(step) -> None:
        steps.append({
            "thought": step.thought,
            "code": step.args.get("code", ""),
            "obs": step.rendered,
            "reasoning": getattr(step, "reasoning", None),
        })

    outcome = get_agent(sc, view=view).solve(query, on_step=on_step)
    ids = outcome.object_ids or ([outcome.object_id] if outcome.object_id else [])
    target = ex.get("obj_id") or (ids[0] if ids else None)
    done = {
        "answer": outcome.answer, "status": outcome.status, "ids": ids,
        "value": outcome.value, "unit": outcome.unit, "verdict": outcome.verdict,
        "confidence": outcome.confidence, "place": outcome.place,
        "has_plan": target is not None,
    }

    out.mkdir(parents=True, exist_ok=True)
    _clear_slides(out)

    plan_steps = []
    if target is not None:
        try:
            ego = (ex["walk"], int(ex["frame"])) if ex.get("frame") is not None else None
            slides = render.plan_views(outcome.scene or sc, target, highlight=ids, ego_frame=ego,
                                       route=outcome.route)
        except Exception:
            slides = None
        for i, s in enumerate(slides or []):
            cv2.imwrite(str(out / f"s{i}_map.png"), s["map"])
            ego_url = None
            if s["ego"] is not None:
                _save_ego_jpeg(s["ego"], out / f"s{i}_ego.jpg")
                ego_url = f"/api/example_img/{eid}/{i}/ego"
            plan_steps.append({"note": s["note"], "ego": ego_url,
                               "map": f"/api/example_img/{eid}/{i}/map"})

    _write_trace(out, steps, done, plan_steps)
    return f"recorded {eid} (live): {len(steps)} steps, {len(plan_steps)} plan slides -> {out}"


def _find_run_log(run_id: str) -> Path | None:
    """Locate a run transcript by full or 8-char run id under config.RUN_LOG_DIR."""
    d = Path(config.RUN_LOG_DIR)
    if not d.is_dir():
        return None
    short = run_id[:8]
    hits = sorted(d.glob(f"*{short}*.json"))
    for p in hits:                       # the glob matches the filename; confirm the run_id field
        try:
            if str(json.loads(p.read_text()).get("run_id", "")).startswith(short):
                return p
        except Exception:
            continue
    return hits[0] if hits else None


def promote_from_run(ex: dict, run_id: str, *, force: bool) -> str:
    """Freeze a specific LOGGED run into an example: steps + answer from the transcript
    (outputs/runs), plan slides from the render cache (cache/web_plan). No agent call."""
    eid = ex["id"]
    out = _EXAMPLES_DIR / eid
    if (out / "trace.json").is_file() and not force:
        return f"skip {eid} (already recorded; pass --force to redo)"

    log = _find_run_log(run_id)
    if log is None:
        raise FileNotFoundError(f"no run transcript matching {run_id!r} under {config.RUN_LOG_DIR}")
    rec = json.loads(log.read_text())
    full_id = str(rec.get("run_id", run_id))

    for key in ("scene", "walk", "obj_id", "prompt"):   # warn on a mismatched promotion
        if rec.get(key) != ex.get(key):
            print(f"    warning: run {key}={rec.get(key)!r} != example {key}={ex.get(key)!r}")

    o = rec.get("outcome") or {}
    ids = o.get("object_ids") or ([o["object_id"]] if o.get("object_id") else [])
    target = ex.get("obj_id") or (ids[0] if ids else None)
    done = {
        "answer": o.get("answer"), "status": o.get("status"), "ids": ids,
        "value": o.get("value"), "unit": o.get("unit"), "verdict": o.get("verdict"),
        "confidence": o.get("confidence"), "place": o.get("place"),
        "has_plan": target is not None,
    }
    steps = rec.get("steps") or []

    out.mkdir(parents=True, exist_ok=True)
    _clear_slides(out)

    plan_steps = []
    cache_dir = _PLAN_CACHE / full_id
    plan_json = cache_dir / "plan.json"
    if plan_json.is_file():
        for i, cs in enumerate(json.loads(plan_json.read_text()).get("steps", [])):
            src_map = cache_dir / f"s{i}_map.png"
            if src_map.is_file():
                shutil.copyfile(src_map, out / f"s{i}_map.png")
            ego_url = None
            src_ego = cache_dir / f"s{i}_ego.png"
            if cs.get("ego") and src_ego.is_file():
                _save_ego_jpeg(cv2.imread(str(src_ego)), out / f"s{i}_ego.jpg")
                ego_url = f"/api/example_img/{eid}/{i}/ego"
            plan_steps.append({"note": cs.get("note"), "ego": ego_url,
                               "map": f"/api/example_img/{eid}/{i}/map"})
    elif done["has_plan"]:
        raise FileNotFoundError(
            f"plan slides for run {full_id} are not in the render cache ({cache_dir}); it was "
            f"cleared. Re-run the example in the UI, then promote, or record it live.")

    _write_trace(out, steps, done, plan_steps)
    return f"promoted {eid} from run {full_id[:8]}: {len(steps)} steps, {len(plan_steps)} plan slides"


def main() -> int:
    ap = argparse.ArgumentParser(description="Record example runs for the web demo.")
    ap.add_argument("ids", nargs="*", help="example ids to record (default: all, live)")
    ap.add_argument("--force", action="store_true", help="overwrite existing recordings")
    ap.add_argument("--from-run", metavar="RUN_ID", dest="from_run",
                    help="promote a specific logged run (by run id) into the single named "
                         "example, using its cached slides; no agent call")
    args = ap.parse_args()

    manifest = json.loads((_EXAMPLES_DIR / "manifest.json").read_text())
    by_id = {e["id"]: e for e in manifest}
    for i in args.ids:
        if i not in by_id:
            print(f"error: unknown example id {i!r} (have {sorted(by_id)})", file=sys.stderr)
            return 2

    if args.from_run:
        if len(args.ids) != 1:
            print("error: --from-run needs exactly one example id to promote into.", file=sys.stderr)
            return 2
        try:
            print(promote_from_run(by_id[args.ids[0]], args.from_run, force=args.force))
            return 0
        except Exception as e:
            print(f"error: {type(e).__name__}: {e}", file=sys.stderr)
            return 1

    if shutil.which("claude") is None:
        print("error: claude CLI not found on PATH; the agent must run live to record "
              "(or promote a logged run with --from-run).", file=sys.stderr)
        return 2

    todo = [by_id[i] for i in args.ids] if args.ids else manifest
    print(f"recording {len(todo)} example(s) live...")
    rc = 0
    for ex in todo:
        print(f"  {ex['id']}: agent live on {ex['scene']}/{ex['walk']} \"{ex['prompt']}\" ...")
        try:
            print("   ", record_live(ex, force=args.force))
        except Exception as e:  # keep going; one bad example should not abort the batch
            print(f"    FAILED {ex['id']}: {type(e).__name__}: {e}", file=sys.stderr)
            rc = 1
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
