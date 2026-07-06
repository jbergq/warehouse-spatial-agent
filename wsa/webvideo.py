"""Browser-playable walkthrough video: transcode the dataset's HEVC camera videos to H.264.

The Staer walkthroughs ship as HEVC (H.265), which Chrome/Firefox cannot play in a <video>
element. We transcode each to H.264 ONCE, kept at NATIVE resolution (so a click maps 1:1 to the
frame the agent reasons over), cached under ``cache/web_video/``. Both the web server (on demand)
and the download script (pre-warm) call ``transcode_web_video``, so there is ONE ffmpeg recipe.

Imports: wsa.config, wsa.dataset. NO FastAPI, so the download script can import it too.
"""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

from wsa import config, dataset


def web_video_path(scene: str, walk: str, cache_dir: str | None = None) -> Path:
    """Path to the browser-playable (H.264) copy of a walk's camera video."""
    return Path(cache_dir or config.CACHE_DIR) / "web_video" / f"{scene}__{walk}.mp4"


def transcode_web_video(
    scene: str,
    walk: str,
    *,
    data_dir: str | None = None,
    cache_dir: str | None = None,
    force: bool = False,
) -> str:
    """Transcode a walk's HEVC camera video to browser-playable H.264 under the web cache.

    Synchronous. Returns one of:
      'skipped'   - a cached copy already exists (and force=False),
      'done'      - transcoded successfully,
      'no-ffmpeg' - ffmpeg is not on PATH,
      'error'     - the transcode failed.

    Kept at native resolution (click pixels map 1:1 to the frame); +faststart so the browser can
    start playing before the whole file downloads. Writes atomically via a .tmp sibling.
    """
    out = web_video_path(scene, walk, cache_dir)
    if out.exists() and not force:
        return "skipped"
    if shutil.which("ffmpeg") is None:
        return "no-ffmpeg"
    src = dataset.slice_paths(scene, walk, data_dir or config.DATA_DIR)["video"]
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp.mp4")
    try:
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(src),
             "-c:v", "libx264", "-preset", "veryfast", "-crf", "30",
             "-an", "-movflags", "+faststart", str(tmp)],
            check=True, capture_output=True)
        tmp.replace(out)
        return "done"
    except Exception:
        tmp.unlink(missing_ok=True)
        return "error"
