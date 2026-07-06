"""Generate the README demo animation (ego | map retrieval reel) from a REAL recorded run.

Reads a frozen recording under wsa/web/examples/<id>/ (produced by scripts/record_examples.py:
steps + answer + plan slides from an ACTUAL agent run) and animates its plan slides into the
reel. Deterministic at generation time (no live LLM: the agent ran once, at record time, and the
slides are committed), so the asset is reproducible while still being a genuine agent run.

Run: uv run python scripts/make_demo.py                            ->  assets/demo.{webp,gif,mp4}
     uv run python scripts/make_demo.py --example retrieve-buried      (default hero)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont

# The hero example (a real recorded run under wsa/web/examples/<id>/); override with --example.
_HERO_ID = "retrieve-buried"
_EXAMPLES = Path(__file__).resolve().parents[1] / "wsa" / "web" / "examples"


def load_recording(example_id: str) -> dict:
    """Load a frozen recording as a reel plan: the query, the agent's answer, and the plan
    slides (ego | map duals + notes) exactly as the UI shows them. No agent call, no re-render."""
    root = _EXAMPLES / example_id
    trace_p = root / "trace.json"
    if not trace_p.is_file():
        raise SystemExit(
            f"no recording for {example_id!r} at {root}. Record it first:\n"
            f"  uv run python scripts/record_examples.py {example_id}")
    trace = json.loads(trace_p.read_text())
    manifest = {e["id"]: e for e in json.loads((_EXAMPLES / "manifest.json").read_text())}
    duals = []
    for i, s in enumerate(trace["plan"]["steps"]):
        map_img = cv2.imread(str(root / f"s{i}_map.png"))
        ego_img = cv2.imread(str(root / f"s{i}_ego.jpg")) if s.get("ego") else None
        duals.append({"ego": ego_img, "map": map_img, "note": s.get("note", "")})
    if not duals:
        raise SystemExit(f"recording {example_id!r} has no plan slides to animate.")
    return {
        "query": manifest.get(example_id, {}).get("prompt", ""),
        "answer": (trace.get("done") or {}).get("answer", ""),
        "duals": duals,
    }


# ---------------------------------------------------------------------------
# Frame-composition helpers (Task 2)
# ---------------------------------------------------------------------------

_CAP_BG = (18, 18, 18)   # caption strip background (RGB)
_TITLE_BG = (26, 26, 32)  # title bar background (RGB), a touch bluer than the caption
_GUT_FILL = 28            # neutral gray value for the hconcat gutter

_FONT_CACHE: dict = {}


def _font(size: int):
    """Scalable default font (Pillow 10+), cached so rendering stays deterministic."""
    if size not in _FONT_CACHE:
        _FONT_CACHE[size] = ImageFont.load_default(size=size)
    return _FONT_CACHE[size]


def _ascii(s: str) -> str:
    """Map glyphs the default font lacks to ASCII so nothing renders as a tofu box."""
    for a, b in (("—", "-"), ("–", "-"), ("°", " deg"), ("·", "-"), ("…", "..."), ("→", "->")):
        s = s.replace(a, b)
    return s


def compose_dual(
    ego: np.ndarray,
    map_img: np.ndarray,
    out_h: int = 360,
    gut: int = 16,
) -> np.ndarray:
    """Resize *ego* and *map_img* (both BGR) to height *out_h*, then hconcat
    with a *gut*-pixel neutral gutter between them.  Returns BGR uint8."""

    def _to_h(img: np.ndarray, h: int) -> np.ndarray:
        oh, ow = img.shape[:2]
        w = max(1, int(round(ow * h / oh)))
        return cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)

    ego_r = _to_h(ego, out_h)
    map_r = _to_h(map_img, out_h)
    gutter = np.full((out_h, gut, 3), _GUT_FILL, dtype=np.uint8)
    return np.hstack([ego_r, gutter, map_r])


def add_caption(
    frame: np.ndarray,
    query: str,
    note: str,
    out_w: int | None = None,
) -> np.ndarray:
    """Append a Pillow-rendered caption strip below *frame* (BGR uint8): the *query* in a muted tone
    (prefixed "Query:"), the step *note* more prominently. The strip is a FIXED height so every reel
    frame is the same size (no jump). *out_w* pads the output to a target width (for normalising reel
    frames). Returns a BGR uint8 array taller than the input."""
    fh, fw = frame.shape[:2]
    w = out_w if out_w is not None else fw

    # Widen frame if out_w asks for it (pad right with black)
    if w > fw:
        pad = np.zeros((fh, w - fw, 3), dtype=np.uint8)
        frame = np.hstack([frame, pad])
    elif w < fw:
        frame = frame[:, :w]

    q_font, note_font = _font(16), _font(23)

    # --- caption strip (query muted, step note prominent) ---
    strip_h = 74
    strip_pil = Image.new("RGB", (w, strip_h), color=_CAP_BG)
    draw = ImageDraw.Draw(strip_pil)
    draw.text((16, 10), _ascii(f"Query:  {query}"), fill=(125, 125, 125), font=q_font)  # muted
    draw.text((16, 36), _ascii(note), fill=(228, 228, 228), font=note_font)             # prominent
    return np.vstack([frame, np.array(strip_pil)[:, :, ::-1]])  # RGB -> BGR


def add_title(frame: np.ndarray, title: str) -> np.ndarray:
    """Prepend a centered title bar ABOVE *frame* (BGR): the example's "Example N - <label>" header,
    so a multi-example reel labels each segment. Fixed height, so all frames stay the same size."""
    w = frame.shape[1]
    bar_h = 48
    pil = Image.new("RGB", (w, bar_h), color=_TITLE_BG)
    draw = ImageDraw.Draw(pil)
    font = _font(27)
    tw = int(draw.textlength(_ascii(title), font=font))
    draw.text((max(16, (w - tw) // 2), 10), _ascii(title), fill=(238, 238, 238), font=font)
    return np.vstack([np.array(pil)[:, :, ::-1], frame])  # RGB -> BGR, on top


# ---------------------------------------------------------------------------
# Reel builder (Task 3)
# ---------------------------------------------------------------------------

# Timing constants (seconds); adjust here for Task 5 tuning
_INTRO_SECS: float = 3.0        # hold the Initial-state (prompt) dual (a second longer than a step)
_STEP_SECS: float = 1.3         # hold each per-step dual
_OUTRO_SECS: float = 3.0        # hold the final dual (the re-pick) a beat longer
_CROSSFADE_SECS: float = 0.25   # blend duration between consecutive frames
_TRAIL_SECS: float = 0.5        # trailing hold for a clean loop

_DUAL_OUT_H: int = 360          # compose_dual target height for the reel


def build_reel(plan: dict, fps: int = 15, title: str | None = None) -> list[np.ndarray]:
    """Full constant-fps, constant-size BGR frame list for the demo reel.

    Sequence:
        intro hold  (Initial-state dual + query caption, ~_INTRO_SECS s)
        → crossfade → step dual holds (~_STEP_SECS s each, one per plan step)
        → crossfade → outro hold  (final dual, held ~_OUTRO_SECS s)
        → trailing hold (loop cushion, ~_TRAIL_SECS s)

    All frames are padded to a common (H, W) so an MP4 encoder sees uniform
    frames.  Crossfades are linear cv2.addWeighted blends.
    """

    # ── plan slides (ego | map dual per state), straight from the recorded run ──────
    duals = plan["duals"]

    # ── resolve a reference ego shape for the None-ego fallback ─────────────
    ref_ego_shape: tuple | None = None
    for d in duals:
        if d["ego"] is not None:
            ref_ego_shape = d["ego"].shape
            break

    def _neutral_ego() -> np.ndarray:
        """Gray placeholder at the expected ego size scaled to _DUAL_OUT_H."""
        if ref_ego_shape is not None:
            oh, ow = ref_ego_shape[:2]
            w = max(1, int(round(ow * _DUAL_OUT_H / oh)))
        else:
            w = max(1, int(round(_DUAL_OUT_H * 16 / 9)))   # 16:9 fallback
        return np.full((_DUAL_OUT_H, w, 3), _GUT_FILL, dtype=np.uint8)

    # ── compose each dual into a captioned BGR frame ─────────────────────────
    query = plan["query"]
    composed: list[np.ndarray] = []

    for i, d in enumerate(duals):
        ego = d["ego"] if d["ego"] is not None else _neutral_ego()
        base = compose_dual(ego, d["map"], out_h=_DUAL_OUT_H)
        note = d["note"] if i == 0 else f"Step {i}:  {d['note']}"   # "Step 1:", "Step 2:", ...
        frame = add_caption(base, query, note)
        if title:
            frame = add_title(frame, title)
        composed.append(frame)

    # ── pad all composed frames to a common (H, W) for constant-size output ─
    max_h = max(f.shape[0] for f in composed)
    max_w = max(f.shape[1] for f in composed)
    fill = (_GUT_FILL, _GUT_FILL, _GUT_FILL)

    def _pad(f: np.ndarray) -> np.ndarray:
        h, w = f.shape[:2]
        dh, dw = max_h - h, max_w - w
        if dh == 0 and dw == 0:
            return f
        t, b = dh // 2, dh - dh // 2
        lft, rgt = dw // 2, dw - dw // 2
        return cv2.copyMakeBorder(f, t, b, lft, rgt,
                                  cv2.BORDER_CONSTANT, value=fill)

    padded = [_pad(f) for f in composed]

    # ── convert timing constants → frame counts ───────────────────────────────
    def _n(secs: float) -> int:
        return max(1, round(secs * fps))

    n_intro = _n(_INTRO_SECS)
    n_step = _n(_STEP_SECS)
    n_outro = _n(_OUTRO_SECS)
    n_xfade = _n(_CROSSFADE_SECS)
    n_trail = _n(_TRAIL_SECS)

    # ── assemble the frame list ───────────────────────────────────────────────
    frames: list[np.ndarray] = []
    n = len(padded)

    if n == 1:
        # Single-state plan: intro + outro hold + trail
        frames.extend([padded[0]] * (n_intro + n_outro + n_trail))
        return frames

    # First frame: intro hold
    frames.extend([padded[0]] * n_intro)

    # Each subsequent frame: crossfade from previous, then hold
    for i in range(1, n):
        prev = padded[i - 1]
        curr = padded[i]
        # Linear crossfade
        for k in range(n_xfade):
            alpha = (k + 1) / (n_xfade + 1)
            frames.append(cv2.addWeighted(prev, 1.0 - alpha, curr, alpha, 0))
        # Hold: outro duration for the last frame, step duration otherwise
        hold = n_outro if i == n - 1 else n_step
        frames.extend([curr] * hold)

    # Trailing hold for a clean loop (last padded frame reused)
    frames.extend([padded[-1]] * n_trail)

    return frames


# ---------------------------------------------------------------------------
# Encoders (Task 4)
# ---------------------------------------------------------------------------


def _bgr_to_pil(frames: list[np.ndarray]) -> list[Image.Image]:
    """Convert a list of BGR uint8 frames to RGB PIL Images."""
    return [Image.fromarray(f[:, :, ::-1]) for f in frames]


def write_webp(frames: list[np.ndarray], path, fps: int | float) -> None:
    """Write *frames* (BGR uint8) as an animated WebP to *path*.

    Raises RuntimeError if Pillow cannot produce a multi-frame WebP on this
    build (so gif + mp4 can still be used as a fallback).
    """
    duration_ms = round(1000 / fps)
    pil_frames = _bgr_to_pil(frames)
    path = Path(path)
    pil_frames[0].save(
        path,
        format="WEBP",
        save_all=True,
        append_images=pil_frames[1:],
        loop=0,
        duration=duration_ms,
        quality=80,
        method=6,
    )
    # Verify that the saved file is actually animated
    with Image.open(path) as im:
        n = getattr(im, "n_frames", 1)
    if n <= 1:
        raise RuntimeError(
            f"Pillow wrote a single-frame WebP (n_frames={n}); animated WebP "
            "is not supported on this build.  Use write_gif / write_mp4 instead."
        )


def write_gif(frames: list[np.ndarray], path, fps: int | float) -> None:
    """Write *frames* (BGR uint8) as an animated GIF to *path*.

    GIF is 256-colour (palette-quantised per frame); that is expected.
    """
    duration_ms = round(1000 / fps)
    pil_frames = _bgr_to_pil(frames)
    pil_frames[0].save(
        Path(path),
        format="GIF",
        save_all=True,
        append_images=pil_frames[1:],
        loop=0,
        duration=duration_ms,
        disposal=2,
    )


def write_mp4(frames: list[np.ndarray], path, fps: int | float) -> None:
    """Write *frames* (BGR uint8) as an MP4 to *path* using cv2.VideoWriter."""
    h, w = frames[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(Path(path)), fourcc, float(fps), (w, h))
    try:
        for f in frames:
            writer.write(f)
    finally:
        writer.release()


# ---------------------------------------------------------------------------
# Entry point (Task 5)
# ---------------------------------------------------------------------------

_FPS = 15


def _pad_to(f: np.ndarray, max_h: int, max_w: int, fill: int = _GUT_FILL) -> np.ndarray:
    """Center-pad a BGR frame to (max_h, max_w) with the neutral gutter fill."""
    h, w = f.shape[:2]
    dh, dw = max(0, max_h - h), max(0, max_w - w)
    if dh == 0 and dw == 0:
        return f
    return cv2.copyMakeBorder(f, dh // 2, dh - dh // 2, dw // 2, dw - dw // 2,
                              cv2.BORDER_CONSTANT, value=(fill, fill, fill))


def main() -> None:
    """Build the hero reel and write assets/demo.{webp,gif,mp4}; print sizes. By default it animates
    EVERY manifest example, each titled "Example N - <label>"; pass --example for just one. Set
    DEMO_SAMPLE_DIR to also dump a few representative PNG frames for review."""
    import os

    ap = argparse.ArgumentParser(description="Build the README demo reel from recorded runs.")
    ap.add_argument("--example", default=None,
                    help="a single recorded example id (default: every example, titled)")
    args = ap.parse_args()

    manifest = json.loads((_EXAMPLES / "manifest.json").read_text())
    entries = [e for e in manifest if e["id"] == args.example] if args.example else manifest
    if not entries:
        raise SystemExit(f"no example {args.example!r} in the manifest")

    all_frames: list[np.ndarray] = []
    for i, ex in enumerate(entries):
        title = f"Example {i + 1} - {ex.get('label', ex['id'])}"
        all_frames.extend(build_reel(load_recording(ex["id"]), fps=_FPS, title=title))

    # examples differ in size; center-pad every frame to one common (H, W) for a constant-size reel
    max_h = max(f.shape[0] for f in all_frames)
    max_w = max(f.shape[1] for f in all_frames)
    frames = [_pad_to(f, max_h, max_w) for f in all_frames]

    assets = Path(__file__).resolve().parents[1] / "assets"
    assets.mkdir(exist_ok=True)

    h, w = frames[0].shape[:2]
    print(f"reel: {len(frames)} frames  {w}x{h}  {len(frames)/_FPS:.1f}s @ {_FPS}fps  "
          f"({len(entries)} example(s))")
    for name, fn in (("demo.webp", write_webp), ("demo.gif", write_gif), ("demo.mp4", write_mp4)):
        p = assets / name
        try:
            fn(frames, p, _FPS)
            print(f"  {name}: {p.stat().st_size/1e6:.2f} MB")
        except Exception as e:  # noqa: BLE001 (report + continue so the other formats still write)
            print(f"  {name}: FAILED: {e}")

    sdir = os.environ.get("DEMO_SAMPLE_DIR")
    if sdir:
        sd = Path(sdir)
        sd.mkdir(parents=True, exist_ok=True)
        for frac in (0.06, 0.35, 0.62, 0.97):
            idx = min(len(frames) - 1, int(frac * len(frames)))
            cv2.imwrite(str(sd / f"sample_{int(frac*100):02d}.png"), frames[idx])
        print(f"  samples -> {sd}")


if __name__ == "__main__":
    main()
