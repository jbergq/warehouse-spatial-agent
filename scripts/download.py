"""Download a slice or the full Staer Warehouses dataset, then warm the browser-video cache.

After downloading, each walkthrough's HEVC camera video is transcoded ONCE to browser-playable
H.264 (cached under cache/web_video/) so the web UI never blocks on a first-load transcode. Pass
--no-transcode to skip that step (e.g. if ffmpeg is unavailable).

Usage:
    uv run python scripts/download.py                           # scene01 / walkthrough 001
    uv run python scripts/download.py --scene scene04 --walk 002
    uv run python scripts/download.py --all                     # full dataset (~15 GB)
    uv run python scripts/download.py --all --local-dir /data
    uv run python scripts/download.py --scene scene09 --no-transcode
    uv run python scripts/download.py --transcode-only            # warm the H.264 cache for data already on disk
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download

REPO = "staerrobotics/warehouses"

# Files fetched for a single walkthrough slice
_SLICE_FILES = [
    "{scene}/scene_graph.json",
    "{scene}/thumbnail.jpg",
    "{scene}/walkthroughs/{walk}/manifest.json",
    "{scene}/walkthroughs/{walk}/metadata.json",
    "{scene}/walkthroughs/{walk}/preview.mp4",
    "{scene}/walkthroughs/{walk}/cam0/poses.csv",
    "{scene}/walkthroughs/{walk}/cam0/sensor.yaml",
    "{scene}/walkthroughs/{walk}/cam0/video.mp4",
]


def download_slice(
    scene: str = "scene01", walk: str = "001", local_dir: str = "data"
) -> dict[str, str]:
    """Download one scene-graph + one walkthrough's camera data into *local_dir*.

    Returns a mapping of relative path → local absolute path.
    """
    out: dict[str, str] = {}
    for template in _SLICE_FILES:
        rel = template.format(scene=scene, walk=walk)
        out[rel] = hf_hub_download(
            REPO, rel, repo_type="dataset", local_dir=local_dir
        )
    return out


def download_all(local_dir: str = "data", workers: int = 8) -> str:
    """Download the entire dataset (~15 GB) into *local_dir*. Resumable."""
    return snapshot_download(
        REPO, repo_type="dataset", local_dir=local_dir, max_workers=workers
    )


def _walks_under(local_dir: str) -> list[tuple[str, str]]:
    """Every (scene, walk) with a camera video on disk under *local_dir* (for pre-warming)."""
    root = Path(local_dir)
    out: list[tuple[str, str]] = []
    for scene_dir in sorted(root.glob("scene*")):
        wt = scene_dir / "walkthroughs"
        if not wt.is_dir():
            continue
        for wd in sorted(p for p in wt.iterdir() if p.is_dir()):
            if (wd / "cam0" / "video.mp4").exists():
                out.append((scene_dir.name, wd.name))
    return out


def pretranscode(walks: list[tuple[str, str]], local_dir: str = "data", workers: int = 2) -> None:
    """Warm the browser-playable (H.264) video cache for *walks*, in parallel, with a progress bar.

    One-time, so the web UI never blocks on a first-load transcode. Skips walks already cached; a
    no-op if ffmpeg is missing (each walk reports 'no-ffmpeg').
    """
    if not walks:
        return
    from wsa import webvideo         # lazy: a pure download / --no-transcode need not import cv2
    from tqdm import tqdm            # always installed (huggingface_hub depends on it)

    # Explain WHY this step is slow (the common "why is it hanging?" question): it is a one-time
    # HEVC -> H.264 pass so browsers can play the walkthroughs, and long walkthroughs dominate.
    print(f"\nTranscoding {len(walks)} walkthrough(s) from HEVC to browser-playable H.264, so the "
          "web UI never has to. One-time (the cache is reused); the long walkthroughs (a minute or "
          "two of video each) are the slow part.\n")

    states: list[str] = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = {ex.submit(webvideo.transcode_web_video, s, w, data_dir=local_dir): (s, w)
                   for s, w in walks}
        bar = tqdm(as_completed(futures), total=len(walks), unit="walk", desc="  transcoding")
        for fut in bar:
            scene, walk = futures[fut]
            state = fut.result()
            states.append(state)
            bar.set_postfix_str(f"{scene}/{walk}: {state}")   # what just finished

    done, skipped = states.count("done"), states.count("skipped")
    failed = len(states) - done - skipped - states.count("no-ffmpeg")
    print(f"\n  {done} transcoded, {skipped} already cached"
          + (f", {failed} failed" if failed else "") + ".")
    if "no-ffmpeg" in states:
        print("  (ffmpeg not found on PATH; install it so long walkthroughs load instantly.)")


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Download the Staer Warehouses dataset (or a single-walkthrough slice)."
    )
    ap.add_argument("--scene", default="scene01", help="Scene ID (default: scene01)")
    ap.add_argument("--walk", default="001", help="Walkthrough ID (default: 001)")
    ap.add_argument(
        "--all", action="store_true", help="Download the entire dataset (~15 GB)"
    )
    ap.add_argument(
        "--local-dir", default="data", help="Destination directory (default: data)"
    )
    ap.add_argument(
        "--no-transcode", action="store_true",
        help="Skip warming the browser-playable H.264 video cache (default: warm it)",
    )
    ap.add_argument(
        "--transcode-only", action="store_true",
        help="Skip downloading; only warm the H.264 cache for walkthroughs already on disk",
    )
    args = ap.parse_args()

    if args.transcode_only:
        walks = _walks_under(args.local_dir)
        print(f"Transcoding {len(walks)} walkthrough(s) already under {args.local_dir}/ "
              "(no download; cached ones are skipped) ...")
        pretranscode(walks, args.local_dir)
        return

    if args.all:
        print(f"Downloading FULL dataset (~15 GB) -> {args.local_dir}/ ...")
        path = download_all(args.local_dir)
        print(f"Done -> {path}")
        if not args.no_transcode:
            pretranscode(_walks_under(args.local_dir), args.local_dir)
        return

    print(
        f"Downloading {args.scene}/walkthroughs/{args.walk} -> {args.local_dir}/ ..."
    )
    out = download_slice(args.scene, args.walk, args.local_dir)
    for rel in out:
        print(f"  {rel}")
    print(f"\nDone. {len(out)} files under {args.local_dir}/")
    if not args.no_transcode:
        pretranscode([(args.scene, args.walk)], args.local_dir)


if __name__ == "__main__":
    main()
