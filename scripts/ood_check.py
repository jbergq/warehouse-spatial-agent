"""Perception-reliability / domain-gap cross-check for the warehouse spatial agent.

Framing: Isaac-Sim SYNTHETIC frames are used throughout. This is NOT a literal
sim-to-real OOD detector; it is a perception-reliability cross-check that asks:
"Given the ground-truth geometry, where does the perception layer (VQA / views)
diverge, and how often does that break the agent's grounding step?"

Three parts:
  1. GT-OBB projection overlays (qualitative): always runs.
  2. Perception-reliability metrics (quantitative): always runs.
  3. Detector-vs-GT comparison (optional): guarded by try-import of YOLOWorld.

CLI: --scene (default scene01) --walk (default 007) --n-frames (default 8)
     --limit (default 20, caps the object sample) --out-dir (default outputs/ood)

Usage:
    uv run python scripts/ood_check.py
    uv run python scripts/ood_check.py --scene scene01 --walk 007 --n-frames 8
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np

# Allow running as a plain script without the package being installed.
_REPO_ROOT = Path(__file__).parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from wsa import config, dataset, geometry  # noqa: E402
from wsa.scene.world import World  # noqa: E402
from wsa.scene.viewsearch import best_views  # noqa: E402


# ──────────────────────────────────────────── pure metric functions ────────────


def iou(box_a: tuple, box_b: tuple) -> float:
    """Compute 2-D intersection-over-union for axis-aligned pixel bounding boxes.

    Args:
        box_a: (x0, y0, x1, y1) in pixel coordinates.
        box_b: (x0, y0, x1, y1) in pixel coordinates.

    Returns:
        IoU in [0, 1]; 0 for disjoint or degenerate boxes.
    """
    ax0, ay0, ax1, ay1 = float(box_a[0]), float(box_a[1]), float(box_a[2]), float(box_a[3])
    bx0, by0, bx1, by1 = float(box_b[0]), float(box_b[1]), float(box_b[2]), float(box_b[3])

    # Intersection
    ix0 = max(ax0, bx0)
    iy0 = max(ay0, by0)
    ix1 = min(ax1, bx1)
    iy1 = min(ay1, by1)

    inter_w = max(0.0, ix1 - ix0)
    inter_h = max(0.0, iy1 - iy0)
    inter = inter_w * inter_h

    if inter == 0.0:
        return 0.0

    area_a = max(0.0, ax1 - ax0) * max(0.0, ay1 - ay0)
    area_b = max(0.0, bx1 - bx0) * max(0.0, by1 - by0)
    union = area_a + area_b - inter

    if union <= 0.0:
        return 0.0
    return inter / union


class PerceptionRecord(NamedTuple):
    """One object's perception-layer outcome."""

    object_id: str
    has_view: bool       # best_views returned ≥ 1 result
    abstained: bool      # VQA abstained (or no attribute data)
    confidence: float    # VQA confidence (0.0 if abstained or missing)


def reliability_metrics(records: list[PerceptionRecord]) -> dict:
    """Aggregate perception-reliability statistics from a list of records.

    Args:
        records: list of PerceptionRecord (object_id, has_view, abstained, confidence).

    Returns:
        dict with keys:
            n_objects          - total count
            usable_view_rate   - fraction with has_view == True
            vqa_abstention_rate - fraction where abstained == True
            mean_confidence    - mean confidence across all records
            median_confidence  - median confidence across all records
            confidences        - flat list of float confidence values
    """
    n = len(records)
    if n == 0:
        return {
            "n_objects": 0,
            "usable_view_rate": 0.0,
            "vqa_abstention_rate": 0.0,
            "mean_confidence": 0.0,
            "median_confidence": 0.0,
            "confidences": [],
        }

    n_has_view = sum(1 for r in records if r.has_view)
    n_abstained = sum(1 for r in records if r.abstained)
    confidences = [r.confidence for r in records]

    return {
        "n_objects": n,
        "usable_view_rate": n_has_view / n,
        "vqa_abstention_rate": n_abstained / n,
        "mean_confidence": float(np.mean(confidences)),
        "median_confidence": float(np.median(confidences)),
        "confidences": confidences,
    }


# ──────────────────────────────── overlay drawing (importable) ─────────────────


def draw_obb_overlay(
    rgb: np.ndarray,
    projected_pts: np.ndarray,
    color: tuple = (0, 255, 0),
    thickness: int = 2,
) -> np.ndarray:
    """Draw an OBB wireframe overlay on an RGB image.

    Projects the convex hull of the given pixel coordinates and draws edges
    connecting consecutive silhouette corners. For an 8-corner OBB the routine
    draws the tight bounding rect instead (simpler, dependency-free).

    Args:
        rgb:            (H, W, 3) uint8 RGB image (modified in-place copy).
        projected_pts:  (N, 2) projected pixel coordinates (u, v).
        color:          BGR colour tuple for cv2 drawing.
        thickness:      Line thickness in pixels.

    Returns:
        (H, W, 3) uint8 RGB image with the overlay drawn.
    """
    img = rgb.copy()
    pts = np.asarray(projected_pts, dtype=float)

    if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) == 0:
        return img

    # Draw the tight bounding box of all projected points as the "OBB silhouette".
    x0 = int(np.floor(pts[:, 0].min()))
    y0 = int(np.floor(pts[:, 1].min()))
    x1 = int(np.ceil(pts[:, 0].max()))
    y1 = int(np.ceil(pts[:, 1].max()))

    # cv2 works in BGR; convert the RGB image temporarily
    bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    cv2.rectangle(bgr, (x0, y0), (x1, y1), color, thickness)

    # Also draw individual projected corners as small dots
    for u, v in pts:
        cv2.circle(bgr, (int(round(u)), int(round(v))), 3, color, -1)

    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


# ────────────────────────────────────────── Part 1: GT-OBB overlays ───────────


def run_gt_overlays(
    scene: World,
    walk: str,
    n_frames: int,
    out_dir: Path,
) -> list[Path]:
    """Project GT OBBs onto sampled walkthrough frames; save overlay images.

    For *n_frames* evenly-spaced frames in *walk*, project all nearby objects
    (within 10 m of the camera position) and draw their GT OBB outlines.

    Returns list of saved image paths.
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    if walk not in scene.walks:
        print(f"[ood] Walk '{walk}' not in scene.walks; skipping GT overlays.")
        return []

    traj = scene.walks[walk]
    paths = dataset.slice_paths(scene.name, walk, scene.data_dir)
    video_path = paths["video"]

    n_total = len(traj.pos)
    indices = np.linspace(0, n_total - 1, n_frames, dtype=int).tolist()

    saved: list[Path] = []
    for fi in indices:
        rgb = dataset.read_frame(video_path, fi)
        if rgb is None:
            print(f"[ood]   frame {fi}: could not read, skipping.")
            continue

        # Camera position at this frame
        cam_pos = traj.pos[fi]  # (3,)
        T_cw = traj.T_cw(fi)

        # Find nearby objects (within 10 m in XY)
        nearby = [
            obj for obj in scene.objects
            if np.hypot(obj.center[0] - cam_pos[0], obj.center[1] - cam_pos[1]) < 10.0
        ]

        overlay = rgb.copy()
        n_drawn = 0
        for obj in nearby:
            corners_w = obj.obb.corners  # (8, 3)
            uv, depth = geometry.project(scene.camera.K, T_cw, corners_w, optical="gl")

            # Only draw if all corners are in front of camera
            if not (depth > 0).all():
                continue

            overlay = draw_obb_overlay(overlay, uv, color=(0, 255, 0), thickness=2)
            n_drawn += 1

        # Save as BGR via cv2
        out_path = out_dir / f"frame_{fi:05d}_overlay.jpg"
        bgr = cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(out_path), bgr)
        saved.append(out_path)
        print(f"[ood]   frame {fi:5d}: {n_drawn} OBBs drawn → {out_path.name}")

    return saved


# ──────────────────────────────── Part 2: Perception-reliability ───────────────


def _load_attr_index(scene_name: str, cache_dir: Path) -> dict:
    """Load attributes_<scene>.json if present, else return {}."""
    attr_path = cache_dir / f"attributes_{scene_name}.json"
    if not attr_path.exists():
        return {}
    try:
        return json.loads(attr_path.read_text())
    except Exception:
        return {}


def run_reliability_metrics(
    scene: World,
    walk: str,
    limit: int,
    out_dir: Path,
    cache_dir: Path,
) -> dict:
    """Compute and report perception-reliability metrics for a candidate object set.

    Candidates: objects in the north zone (pallets preferred) capped at *limit*.
    Reads from the attribute index cache when available (skips VQA invocation).
    For objects not in the index, checks usable-view availability via best_views.

    Returns the metrics dict from reliability_metrics().
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── candidate selection ──────────────────────────────────────────────────
    # Prefer north-zone pallets; fall back to all pallets; then all objects.
    _north_bbox = next(
        (z.bbox for z in scene.zones if z.name == "north"), None
    )
    north_pallets = [
        o for o in scene.objects
        if o.cls == "pallet"
        and _north_bbox is not None
        and _north_bbox[0] <= o.center[0] <= _north_bbox[2]
        and _north_bbox[1] <= o.center[1] <= _north_bbox[3]
    ]
    if not north_pallets:
        north_pallets = [o for o in scene.objects if o.cls == "pallet"]
    if not north_pallets:
        north_pallets = scene.objects

    candidates = north_pallets[:limit]
    print(f"[ood] Reliability metrics: {len(candidates)} candidate objects (limit={limit}).")

    # ── attribute index ──────────────────────────────────────────────────────
    attr_index = _load_attr_index(scene.name, cache_dir)
    if attr_index:
        print(f"[ood]   Attribute index loaded: {len(attr_index)} entries.")
    else:
        print("[ood]   No attribute index found; using view availability only.")

    # ── build records ────────────────────────────────────────────────────────
    records: list[PerceptionRecord] = []
    for obj in candidates:
        # Usable-view check: has best_views returned ≥ 1 result?
        views = best_views(scene, obj.id, k=1)
        has_view = len(views) > 0

        # VQA outcome from the attribute index (if present)
        if obj.id in attr_index:
            entry = attr_index[obj.id]
            confidence = float(entry.get("confidence", 0.0))
            # Abstained if confidence < 0.5 (heuristic: index doesn't store abstained flag)
            abstained = confidence < 0.5
        else:
            # Not in index → treat as abstained (no VQA data available)
            confidence = 0.0
            abstained = True

        records.append(
            PerceptionRecord(
                object_id=obj.id,
                has_view=has_view,
                abstained=abstained,
                confidence=confidence,
            )
        )

    metrics = reliability_metrics(records)

    # ── print summary ────────────────────────────────────────────────────────
    print(f"[ood]   n_objects          : {metrics['n_objects']}")
    print(f"[ood]   usable_view_rate   : {metrics['usable_view_rate']:.1%}")
    print(f"[ood]   vqa_abstention_rate: {metrics['vqa_abstention_rate']:.1%}")
    print(f"[ood]   mean_confidence    : {metrics['mean_confidence']:.3f}")
    print(f"[ood]   median_confidence  : {metrics['median_confidence']:.3f}")

    # ── confidence histogram ─────────────────────────────────────────────────
    confs = metrics["confidences"]
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 3))
    if confs:
        ax.hist(confs, bins=10, range=(0.0, 1.0), color="steelblue", edgecolor="white")
    ax.set_xlabel("VQA confidence")
    ax.set_ylabel("Count")
    ax.set_title("VQA confidence distribution\n(synthetic Isaac-Sim frames)")
    ax.axvline(0.5, color="red", linestyle="--", linewidth=1, label="abstain threshold")
    ax.legend(fontsize=8)
    fig.tight_layout()
    hist_path = out_dir / "confidence_histogram.png"
    fig.savefig(str(hist_path), dpi=120)
    plt.close(fig)
    print(f"[ood]   Histogram saved → {hist_path.name}")

    return metrics


# ─────────────────────────────── Part 3: Optional detector comparison ──────────


def run_detector_comparison(
    scene: World,
    walk: str,
    n_frames: int,
    overlay_paths: list[Path],
) -> None:
    """Run optional YOLOWorld detector-vs-GT comparison.

    Imports ultralytics at runtime. If unavailable, prints a note and returns.
    """
    try:
        from ultralytics import YOLOWorld  # type: ignore
    except ImportError:
        print(
            "\n[ood] OPTIONAL detector-vs-GT comparison: ultralytics / YOLOWorld not available.\n"
            "      Next step: pip install ultralytics, then re-run with --detector to get\n"
            "      per-frame IoU / recall@IoU stratified by apparent object size.\n"
            "      See outputs/ood/README_ood.md for details.\n"
        )
        return

    # If we reach here, ultralytics is present; run a simple eval.
    print("[ood] YOLOWorld available, running optional detector-vs-GT comparison...")
    model = YOLOWorld("yolov8s-world.pt")
    model.set_classes(["box", "crate", "pallet", "drum", "bin"])

    if walk not in scene.walks:
        print(f"[ood]   Walk '{walk}' not in scene; skipping detector comparison.")
        return

    traj = scene.walks[walk]
    paths = dataset.slice_paths(scene.name, walk, scene.data_dir)
    video_path = paths["video"]

    n_total = len(traj.pos)
    indices = np.linspace(0, n_total - 1, n_frames, dtype=int).tolist()

    size_buckets: dict[str, list[float]] = {"small": [], "medium": [], "large": []}

    for fi in indices:
        rgb = dataset.read_frame(video_path, fi)
        if rgb is None:
            continue

        T_cw = traj.T_cw(fi)
        cam_pos = traj.pos[fi]
        nearby = [
            o for o in scene.objects
            if np.hypot(o.center[0] - cam_pos[0], o.center[1] - cam_pos[1]) < 10.0
        ]

        # GT boxes from projected OBBs
        gt_boxes: list[tuple] = []
        for obj in nearby:
            uv, depth = geometry.project(scene.camera.K, T_cw, obj.obb.corners, optical="gl")
            if not (depth > 0).all():
                continue
            x0 = int(np.clip(uv[:, 0].min(), 0, scene.camera.width))
            y0 = int(np.clip(uv[:, 1].min(), 0, scene.camera.height))
            x1 = int(np.clip(uv[:, 0].max(), 0, scene.camera.width))
            y1 = int(np.clip(uv[:, 1].max(), 0, scene.camera.height))
            if x1 > x0 and y1 > y0:
                gt_boxes.append((x0, y0, x1, y1))

        if not gt_boxes:
            continue

        # Detector predictions
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        results = model(bgr, verbose=False)
        pred_boxes: list[tuple] = []
        for r in results:
            for b in r.boxes.xyxy.cpu().numpy():
                pred_boxes.append(tuple(int(v) for v in b[:4]))

        # Match each GT box to best-IoU pred box; bucket by apparent area
        for gt in gt_boxes:
            area = (gt[2] - gt[0]) * (gt[3] - gt[1])
            if area < 32 * 32:
                bucket = "small"
            elif area < 96 * 96:
                bucket = "medium"
            else:
                bucket = "large"

            best_iou = max((iou(gt, p) for p in pred_boxes), default=0.0)
            size_buckets[bucket].append(best_iou)

    print("[ood]   Detector-vs-GT IoU by apparent size:")
    for bucket, ious in size_buckets.items():
        if ious:
            recall50 = sum(1 for v in ious if v >= 0.5) / len(ious)
            print(f"    {bucket:8s}: n={len(ious):3d}  mean_IoU={np.mean(ious):.3f}  recall@50={recall50:.1%}")
        else:
            print(f"    {bucket:8s}: n=0 (no GT boxes in this size class)")


# ─────────────────────────────────────── README writer ────────────────────────


def write_readme(out_dir: Path, metrics: dict, n_frames: int, scene_name: str) -> Path:
    """Write a short README_ood.md summarising the cross-check results."""
    lines = [
        "# Perception-Reliability / Domain-Gap Cross-Check",
        "",
        f"**Scene:** {scene_name}  |  **frames sampled:** {n_frames}",
        "",
        "## Honest framing",
        "",
        "These images come from an **Isaac-Sim synthetic** warehouse simulation.",
        "This is NOT a literal out-of-distribution (OOD) detector. It is a",
        "**perception-reliability cross-check**: given the ground-truth geometry,",
        "how often does the perception layer (view retrieval + VQA) fail to ground",
        "an object, and how does that break the agent's reasoning?",
        "",
        "## GT-OBB projection overlays",
        "",
        "See `frame_*_overlay.jpg` for ground-truth OBB projections onto sampled",
        "frames. These show what a perfect detector would have to recover from pixels.",
        "",
        "## Perception-reliability metrics",
        "",
        "| Metric | Value |",
        "|--------|-------|",
        f"| Objects sampled | {metrics['n_objects']} |",
        f"| Usable-view rate | {metrics['usable_view_rate']:.1%} |",
        f"| VQA abstention rate | {metrics['vqa_abstention_rate']:.1%} |",
        f"| Mean VQA confidence | {metrics['mean_confidence']:.3f} |",
        f"| Median VQA confidence | {metrics['median_confidence']:.3f} |",
        "",
        "**Interpretation:** When usable-view rate < 100 %, the agent cannot ground",
        "that object via VQA; it falls back to geometry-only reasoning. When the",
        "abstention rate is high, the agent's attribute extraction is unreliable.",
        "",
        "See `confidence_histogram.png` for the full distribution.",
        "",
        "## Optional: detector-vs-GT comparison",
        "",
        "Requires `ultralytics` (not installed by default). Re-run after",
        "`pip install ultralytics` to get per-frame IoU / recall@IoU stratified",
        "by apparent object size.",
    ]

    readme_path = out_dir / "README_ood.md"
    readme_path.write_text("\n".join(lines) + "\n")
    print(f"[ood] README written → {readme_path}")
    return readme_path


# ──────────────────────────────────────────────────────── main ────────────────


def main() -> None:
    parser = argparse.ArgumentParser(
        description="OOD / perception-reliability cross-check (dep-light).",
    )
    parser.add_argument("--scene", default=config.DEFAULT_SCENE, help="Scene id (default: scene01)")
    parser.add_argument("--walk", default="007", help="Walkthrough id (default: 007)")
    parser.add_argument("--n-frames", type=int, default=8, help="Number of sample frames (default: 8)")
    parser.add_argument("--limit", type=int, default=20, help="Max objects for reliability metrics (default: 20)")
    parser.add_argument("--out-dir", default="outputs/ood", help="Output directory (default: outputs/ood)")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    cache_dir = Path(config.CACHE_DIR)

    print(f"[ood] Loading scene '{args.scene}' (walk '{args.walk}' among others)…")
    scene = World.load(
        scene=args.scene,
        walks=config.DEFAULT_WALKS,
    )
    print(f"[ood] Scene loaded: {len(scene.objects)} objects.")

    # ── Part 1: GT-OBB projection overlays ──────────────────────────────────
    print(f"\n[ood] === Part 1: GT-OBB projection overlays ({args.n_frames} frames) ===")
    overlay_paths = run_gt_overlays(scene, args.walk, args.n_frames, out_dir)
    print(f"[ood] {len(overlay_paths)} overlay images saved.")

    # ── Part 2: Perception-reliability metrics ───────────────────────────────
    print(f"\n[ood] === Part 2: Perception-reliability metrics (limit={args.limit}) ===")
    metrics = run_reliability_metrics(scene, args.walk, args.limit, out_dir, cache_dir)

    # ── Part 3: Optional detector comparison ────────────────────────────────
    print("\n[ood] === Part 3: Optional detector-vs-GT comparison ===")
    run_detector_comparison(scene, args.walk, args.n_frames, overlay_paths)

    # ── README ───────────────────────────────────────────────────────────────
    write_readme(out_dir, metrics, args.n_frames, args.scene)

    print(f"\n[ood] Done. Outputs in {out_dir}/")


if __name__ == "__main__":
    main()
