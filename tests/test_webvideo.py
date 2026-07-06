"""Tests for wsa.webvideo: the shared HEVC->H.264 transcode used by the web server AND the
download script's pre-warm. No real ffmpeg here (the transcode is a minutes-long op); we cover the
path shape + the skip/no-ffmpeg branches so both callers can rely on the return contract.
"""
from __future__ import annotations

from wsa import webvideo


def test_web_video_path_shape(tmp_path):
    p = webvideo.web_video_path("scene09", "003", cache_dir=str(tmp_path))
    assert p == tmp_path / "web_video" / "scene09__003.mp4"


def test_transcode_skips_when_already_cached(tmp_path):
    out = webvideo.web_video_path("scene01", "001", cache_dir=str(tmp_path))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(b"cached")
    assert webvideo.transcode_web_video("scene01", "001", cache_dir=str(tmp_path)) == "skipped"


def test_transcode_reports_missing_ffmpeg(tmp_path, monkeypatch):
    # Not cached + ffmpeg absent -> 'no-ffmpeg' (graceful: the UI/download step degrades, no crash).
    monkeypatch.setattr(webvideo.shutil, "which", lambda _: None)
    assert webvideo.transcode_web_video("scene01", "001", cache_dir=str(tmp_path)) == "no-ffmpeg"
