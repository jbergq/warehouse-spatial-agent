import sys
sys.path.insert(0, "scripts")
import numpy as np
import make_demo as md


def test_load_recording_returns_reel_plan():
    plan = md.load_recording("retrieve-buried")            # the committed hero recording
    assert plan["query"] and plan["answer"]
    assert plan["duals"] and all("map" in d and "note" in d for d in plan["duals"])
    assert plan["duals"][0]["map"] is not None             # slides loaded as BGR arrays


def test_compose_dual_side_by_side_height_locked():
    ego = np.zeros((1080, 1920, 3), np.uint8)
    mp = np.zeros((514, 663, 3), np.uint8)
    f = md.compose_dual(ego, mp, out_h=300)
    assert f.shape[0] == 300 and f.shape[2] == 3
    assert f.shape[1] > 300 * (1920 / 1080)  # ego + map + gutter wider than ego alone


def test_add_caption_grows_height_and_is_deterministic():
    base = np.full((300, 1200, 3), 40, np.uint8)
    a = md.add_caption(base, "q", "step note")
    b = md.add_caption(base, "q", "step note")
    assert a.shape[0] > base.shape[0] and a.shape[1] == base.shape[1]
    assert np.array_equal(a, b)


def test_build_reel_constant_size_and_reasonable_length():
    frames = md.build_reel(md.load_recording("retrieve-buried"), fps=15)
    assert len(frames) >= 15 * 8                            # at least ~8 s of content
    assert all(f.shape == frames[0].shape for f in frames)  # constant size (MP4-safe)


def test_encoders_write_nonempty_and_webp_animates(tmp_path):
    frames = [np.full((64, 128, 3), v, np.uint8) for v in (0, 80, 160, 240)]
    for name, fn in (("d.webp", md.write_webp), ("d.gif", md.write_gif), ("d.mp4", md.write_mp4)):
        p = tmp_path / name
        fn(frames, p, fps=10)
        assert p.stat().st_size > 0
    from PIL import Image
    with Image.open(tmp_path / "d.webp") as im:
        assert getattr(im, "n_frames", 1) > 1        # animated, not a single frame
