"""Focus-plane geometry, camera pacing and wall-clock preview playback."""
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from PIL import Image
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from deepskycraft.camera_paths import build_camera_template, pose_stays_within_frustum, sample_focus_arc
from deepskycraft.pipeline import CameraExportConfig, VolumeSceneConfig, prepare_volume_scene, render_preview_sequence


POINTS = ((-0.48, -0.25), (0.43, -0.22), (0.35, 0.36), (-0.42, 0.28),
          (-0.60, 0.10), (-0.21, -0.15))


@pytest.fixture(scope="module")
def scene(tmp_path_factory):
    path = tmp_path_factory.mktemp("m11") / "nebula.png"
    y, x = np.mgrid[-1:1:400j, -1.5:1.5:600j]
    cloud = np.exp(-3 * ((x - 0.21)**2 + (y + 0.15)**2))
    photo = 43 + cloud[..., None] * (125, 85, 61) + (x + 1.5)[..., None] * (12, 8, 16)
    Image.fromarray(photo.astype(np.uint8)).save(path)
    return prepare_volume_scene(VolumeSceneConfig(path, use_gaia=False))


@pytest.mark.parametrize(("duration", "mode", "n", "limit"), [
    (6, "dual_focus", 2, None), (10, "multi_focus", 3, None), (14, "multi_focus", 4, None),
    (14, "multi_focus", 2, 12), (20, "dual_focus", 2, 1),
])
def test_preview_duration_and_gpu_frames(scene, duration, mode, n, limit, record_property):
    camera = CameraExportConfig(camera_mode=mode, duration_sec=duration, focus_points=POINTS[:n],
                                focus_xy=POINTS[0], focus_b_xy=POINTS[1])
    start = perf_counter()
    frames, fps = render_preview_sequence(scene, camera, **({"max_frames": limit} if limit else {}))
    elapsed = perf_counter() - start
    record_property("preview_render_seconds", round(elapsed, 3))
    assert len(frames) == (limit or duration * 24)
    assert len(frames) / fps == pytest.approx(duration)
    assert frames[0].shape[1] == 720
    np.testing.assert_array_equal(frames[0], frames[-1])
    assert all(np.max(frame, axis=2).min() > 0 for frame in frames)
    if len(frames) > 1:
        assert np.any(frames[0] != frames[len(frames)//2])


@pytest.mark.parametrize(("mode", "n"), [("dual_focus", 2), ("multi_focus", 2),
                                          ("multi_focus", 3), ("multi_focus", 4)])
def test_camera_follows_bowed_legs_and_stays_inside_frustum(mode, n):
    points = np.array(POINTS[:n])
    ticks = 80
    phases = 2*n + 1
    bounds = ((-1.5975, -1.065, 0), (1.5975, 1.065, 0))
    path = build_camera_template(mode, num_frames=ticks*phases + 1, focus_xy=POINTS[0],
                                 focus_b_xy=POINTS[1], focus_points=POINTS[:n])
    assert path.poses[0] == path.poses[-1]
    assert all(pose_stays_within_frustum(p, 1.5, *bounds, 0.02) for p in path.poses)
    guide = sample_focus_arc(points, ticks)
    np.testing.assert_allclose(guide[::ticks], points, atol=1e-12)
    for i, chord in enumerate(np.diff(points, axis=0)):
        # Halfway between two holds the camera reaches the guide's arc apex.
        apex = guide[i*ticks + ticks//2]
        pose = path.poses[(2*i + 2)*ticks + ticks//2]
        np.testing.assert_allclose(pose.target[:2], apex, atol=1e-10)
        offset = apex - (points[i] + points[i+1]) / 2
        assert np.dot(offset, chord) == pytest.approx(0, abs=1e-10)
        assert np.linalg.norm(offset) / np.linalg.norm(chord) == pytest.approx(0.20)
        assert np.dot(offset, points[i] + points[i+1]) <= 0


def test_spline_remains_bounded_and_c2_at_knots_and_midpoints():
    points = ((-0.49, 0.98), (0.48, 0.99), (0.50, -0.99), (0.50, -0.99), (-0.49, -0.94))
    steps = 2048
    xy = sample_focus_arc(points, steps, aspect=0.5)
    assert np.all(abs(xy) <= (0.5 + 1e-12, 1.0 + 1e-12))
    for k in range(steps//2, len(xy)-1, steps//2):
        # Independent one-sided, second-order finite differences at each join.
        left, right = xy[k-3:k+1][::-1], xy[k:k+4]
        def derivatives(side, sign):
            a, b, c, d = side
            return (sign * steps * (-3*a + 4*b - c) / 2,
                    steps**2 * (2*a - 5*b + 4*c - d))
        vl, al = derivatives(left, -1)
        vr, ar = derivatives(right, 1)
        np.testing.assert_allclose(vl, vr, atol=0.0001)
        np.testing.assert_allclose(al, ar, atol=0.002)


@pytest.mark.parametrize(("mode", "n"), [("dual_focus", 2), ("multi_focus", 6),
                                          ("push_in", 1), ("s_glide", 1), ("breathe", 1)])
def test_dwell_angular_motion_is_slow_and_free_of_repeated_reversals(mode, n):
    path = build_camera_template(mode, num_frames=781, focus_points=POINTS[:n],
                                 focus_xy=POINTS[0], focus_b_xy=POINTS[1])
    dt = 6 / (len(path.poses) - 1)
    eyes = np.array([p.eye for p in path.poses])
    direction = np.array([p.target for p in path.poses]) - eyes
    yaw = np.arctan2(direction[:, 0], -direction[:, 2])
    windows = {"push_in": [(0.32, 0.68)], "s_glide": [(0.24, 0.34), (0.66, 0.76)],
               "breathe": [(0.30, 0.38), (0.62, 0.70)]}
    holds = windows.get(mode, [((2*i+1)/(2*n+1), (2*i+2)/(2*n+1)) for i in range(n)])
    for start, end in holds:
        angles = yaw[round(start*780):round(end*780)+1]
        velocity = np.diff(angles) / dt
        directions = np.sign(velocity[abs(velocity) > 1e-6])
        assert np.ptp(angles) > 1e-5
        assert np.count_nonzero(np.diff(directions)) <= 1
        assert abs(velocity).max() < 0.30  # rad/s, even on a six-second cruise
        assert abs(np.diff(velocity) / dt).max() < 2.0  # rad/s²


def test_offscreen_dashed_arc_and_real_time_timer(tmp_path, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from deepskycraft.ui import workbench

    app = QApplication.instance() or QApplication([])
    window = workbench.DeepSkyCraftWorkbench(cache_root=tmp_path)
    try:
        canvas = window.preview
        canvas.resize(600, 400)
        canvas.set_image(np.zeros((400, 600, 3), dtype=np.uint8))
        for mode, n in (("dual_focus", 2), ("multi_focus", 4)):
            canvas.dual_focus, canvas.multi_focus = mode == "dual_focus", mode == "multi_focus"
            canvas.set_focus(POINTS[0])
            canvas.set_focus_b(POINTS[1])
            canvas.focus_points = POINTS[:n]
            image = canvas.grab().toImage()
            guide = sample_focus_arc(POINTS[:n])
            for i in range(n-1):
                def has_ink(xy):
                    p = canvas._marker_position(canvas.image_rect(), xy).toPoint()
                    return any(image.pixelColor(p.x()+dx, p.y()+dy).red() > 30
                               for dx in range(-4, 5) for dy in range(-4, 5))
                assert has_ink(guide[24*i + 12])
                assert not has_ink(np.mean(POINTS[i:i+2], axis=0))

        now = 100.0
        monkeypatch.setattr(workbench, "monotonic", lambda: now)
        for count, duration in ((150, 10), (12, 14)):
            window._set_duration(duration)
            frames = [np.full((6, 6, 3), i, np.uint8) for i in range(count)]
            cache = workbench._LivePreview(None, CameraExportConfig(duration_sec=duration),
                                           frames, count / duration)
            window._live_cache = cache
            window._play_live_preview(cache)
            assert window._live_timer.isActive()
            assert window._live_timer.interval() == pytest.approx(1000 / cache.fps, abs=1)
            assert f"1:1 实时节奏 · {duration}s" in window.statusBar().currentMessage()
            now += duration / 2
            window._show_live_frame()  # A late Qt callback catches up to wall-clock time.
            assert canvas._image.toImage().pixelColor(0, 0).red() == count // 2
            assert window.timeline.value() == round((count // 2) * window.timeline.maximum() / (count - 1))
            now += duration / 2
            window._show_live_frame()
            assert canvas._image.toImage().pixelColor(0, 0).red() == window.timeline.value() == 0
            window._stop_live_preview()
    finally:
        window.close()
        app.processEvents()
