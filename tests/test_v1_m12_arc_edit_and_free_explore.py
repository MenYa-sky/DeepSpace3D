"""Editable focus arcs, protected free flight, and interactive renderer ownership."""
from dataclasses import replace
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from deepskycraft import pipeline
from deepskycraft.camera_paths import pose_stays_within_frustum, sample_focus_arc
from deepskycraft.contracts import default_camera_z
from deepskycraft.free_explore import FreeExploreCamera
from deepskycraft.pipeline import CameraExportConfig, VolumeSceneConfig
from deepskycraft.project_io import ProjectState, _read_payload, load_project, save_project


POINTS = ((-0.38, -0.12), (0.38, -0.12), (0.25, 0.32))


@pytest.fixture(scope="module")
def photo(tmp_path_factory):
    path = tmp_path_factory.mktemp("m12-photo") / "cloud.png"
    y, x = np.mgrid[-1:1:128j, -1.5:1.5:192j]
    light = np.exp(-4 * ((x + .2)**2 + (y - .2)**2))
    Image.fromarray((53 + light[..., None] * (127, 94, 62)).astype(np.uint8)).save(path)
    return path


@pytest.fixture(scope="module")
def scene(photo):
    return pipeline.prepare_volume_scene(VolumeSceneConfig(photo, use_gaia=False))


@pytest.mark.parametrize("mode,count", [("dual_focus", 2), ("multi_focus", 3)])
@pytest.mark.parametrize("bow", [-0.65, 0.0, 0.65])
def test_edited_arc_matches_camera_and_rendered_loop(scene, mode, count, bow):
    points = POINTS[:count]
    ticks = 12
    camera = CameraExportConfig(camera_mode=mode, focus_xy=points[0], focus_b_xy=points[1],
                                focus_points=points, focus_arc_bows=(bow,), output_width=192,
                                duration_sec=1, fps=ticks * (2*count + 1) + 1)
    path, _ = pipeline.build_camera_path_for_scene(scene, camera)
    guide = sample_focus_arc(points, 2, focus_arc_bows=(bow,))
    # The quadratic control point must fit in the photograph. On this
    # off-center chord only the strongest negative bow reaches that limit.
    center_y = points[0][1]
    control_y = np.clip(center_y + 2 * bow * (points[1][0] - points[0][0]), -1, 1)
    assert guide[1, 1] == pytest.approx((center_y + control_y) / 2)
    if count > 2:
        np.testing.assert_allclose(guide[3], sample_focus_arc(points, 2)[3])
    for i in range(count - 1):
        np.testing.assert_allclose(path.poses[(2*i + 2)*ticks + ticks//2].target[:2], guide[2*i+1], atol=1e-8)
    volume = scene.volume
    home_z = default_camera_z(volume.fov_y_deg)
    assert all(pose_stays_within_frustum(p, scene.aspect, volume.bounds_min, volume.bounds_max,
                                         0.02, ray_aligned_home_z=home_z) for p in path.poses)
    with pipeline.preview_renderer(scene, scene.stars, 192, 128) as (renderer, config):
        first, middle, last = (renderer.render_frame(path.poses[i], config) for i in (0, 30, -1))
        assert np.abs(first.astype(float) - last).mean() == 0.0
        assert np.any(first != middle) and middle.max(axis=2).min() > 0


def test_project_roundtrip_old_projects_and_bow_limits(tmp_path, photo):
    state = ProjectState(VolumeSceneConfig(photo), CameraExportConfig(camera_mode="multi_focus",
                         focus_points=POINTS, focus_arc_bows=(-0.25, 0.62)))
    path = save_project(tmp_path / "arc.dscraft", state)
    assert load_project(path) == state
    data = _read_payload(path)
    path = path.with_suffix(".ds3d.json")
    del data["camera_config"]["focus_arc_bows"]
    path.write_text(json.dumps(data), encoding="utf8")
    assert load_project(path).camera_config == replace(state.camera_config, focus_arc_bows=())
    for invalid in (0.651, -0.651, np.nan, np.inf):
        with pytest.raises(ValueError):
            replace(state.camera_config, focus_arc_bows=(invalid,))


def test_free_flight_axes_speed_orientation_and_home():
    camera = FreeExploreCamera(safe_bounds=False)
    home = camera.to_pose()
    for key, opposite, direction in (("W", "S", (0, 0, -1)), ("A", "D", (-1, 0, 0)), ("Q", "E", (0, 1, 0))):
        camera.step(1, key)
        np.testing.assert_allclose(np.subtract(camera.eye, home.eye), np.multiply(direction, camera.move_speed))
        camera.step(1, opposite)
        np.testing.assert_allclose(camera.eye, home.eye)
    camera.step(1, {"W", "D"}, boost=True)
    assert np.linalg.norm(np.subtract(camera.eye, home.eye)) == pytest.approx(3 * camera.move_speed)
    camera.reset()
    camera.step(8, {"SHIFT", "W"})
    assert camera.eye[2] < 0
    camera.rotate(180/0.16, 0)
    assert camera.to_pose().target[2] > camera.eye[2]
    z = camera.eye[2]
    camera.step(1, "W")
    assert camera.eye[2] > z
    camera.rotate(0, -2000)
    assert 0 < camera.pitch_deg < 90
    camera.rotate(0, 4000)
    assert -90 < camera.pitch_deg < 0
    camera.safe_bounds = True
    assert camera.to_pose() == home
    camera.step(1, "W")
    camera.reset()
    assert camera.to_pose() == home


def test_soft_walls_slide_and_all_four_edges_stay_covered(scene):
    volume = scene.volume
    camera = FreeExploreCamera.for_volume(volume)
    home = camera.to_pose()
    with pipeline.preview_renderer(scene, scene.stars, 192, 128) as (renderer, config):
        for keys, turn in [(("D",), (0, 0)), (("D", "W"), (0, 0)), (("W", "Q"), (800, -400)),
                           (("E", "A"), (-1000, 800)), (("S",), (0, 0))]:
            previous = camera.eye
            camera.step(3, keys, boost=True)
            camera.rotate(*turn)
            if "D" in keys:
                assert camera.eye[0] > previous[0]
            if "W" in keys and "D" in keys:
                assert volume.main_depth.max() < camera.eye[2] < volume.bounds_max[2]
            pose = camera.to_pose()
            front_z = min(volume.bounds_max[2], np.nextafter(camera.eye[2], -np.inf))
            assert pose_stays_within_frustum(pose, scene.aspect, volume.bounds_min, (*volume.bounds_max[:2], front_z),
                                             0.02, ray_aligned_home_z=home.eye[2])
            frame = renderer.render_frame(pose, config)
            assert frame.max(axis=2).min() > 0


@pytest.fixture
def window(photo, scene, tmp_path, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from deepskycraft.ui.workbench import DeepSkyCraftWorkbench

    app = QApplication.instance() or QApplication([])
    w = DeepSkyCraftWorkbench(cache_root=tmp_path)
    w.show()
    assert not w.explore_button.isEnabled()
    w._source_loaded(photo, scene.reference_preview)
    w._scene_built(w._scene_config(), scene)
    w._sync_actions()
    app.processEvents()
    try:
        yield w
    finally:
        w.close()
        app.processEvents()


@pytest.mark.parametrize("mode,count", [("dual_focus", 2), ("multi_focus", 3)])
def test_drag_markers_and_midpoint_in_workbench(window, mode, count):
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest

    w, canvas = window, window.preview
    w.control_tabs.setCurrentIndex(1)
    w._restore_camera_settings(replace(w._camera_config(), camera_mode=mode, focus_points=POINTS[:count],
                                       focus_xy=POINTS[0], focus_b_xy=POINTS[1]))
    w._update_focus_status()
    left = Qt.MouseButton.LeftButton
    def pixel(point):
        return canvas._marker_position(canvas.image_rect(), point).toPoint()

    start = pixel(POINTS[1])
    end = start + QPoint(18, -14)
    QTest.mousePress(canvas, left, pos=start)
    QTest.mouseMove(canvas, end)
    QTest.mouseRelease(canvas, left, pos=end)
    points = canvas._foci()
    cfg = w._camera_config()
    assert pixel(points[1]) == end
    assert points[0] == POINTS[0]
    assert cfg.focus_points == points and w.point_list.currentRow() == 1

    leg = count - 2
    start = pixel(sample_focus_arc(points, 2)[leg*2 + 1])
    guide = sample_focus_arc(points, 2, focus_arc_bows=(0.0,) * leg + (-0.45,))
    end = pixel(guide[leg*2 + 1])
    QTest.mousePress(canvas, left, pos=start)
    QTest.mouseMove(canvas, end)
    assert canvas.focus_arc_bows[leg] == pytest.approx(-0.45, abs=0.02)
    assert not w._camera_config().focus_arc_bows
    QTest.mouseRelease(canvas, left, pos=end)
    assert w._camera_config().focus_arc_bows == canvas.focus_arc_bows
    if count == 3:
        np.testing.assert_allclose(canvas._guide(points, 2)[1], sample_focus_arc(points, 2)[1])
    w.reset_arc_button.click()
    assert w._camera_config().focus_arc_bows == ()
    if count == 3:
        for action in ("up", "down", "remove", "clear"):
            w._set_arc_bows((0.4,))
            w._edit_points(action)
            assert w._camera_config().focus_arc_bows == ()
        assert w.point_list.count() == 0


def test_workbench_explore_idle_capture_and_release(window, tmp_path, monkeypatch, wait_gui):
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QFileDialog

    uploaded, frames, closed = [], [], []
    class TrackedRenderer(pipeline.WgpuHdCloudRenderer):
        def upload_scene(self, *args):
            uploaded.append(self)
            return super().upload_scene(*args)

        def render_frame(self, pose, config):
            frames.append((self, pose, config.width))
            return super().render_frame(pose, config)

        def close(self):
            closed.append(self)
            super().close()

    monkeypatch.setattr(pipeline, "WgpuHdCloudRenderer", TrackedRenderer)
    w, canvas = window, window.preview
    w.explore_button.click()
    assert w.explore_safe.isChecked() and w.explore_bar.isVisible()
    wait_gui(lambda: w._explore_display_pose is not None)
    assert len(frames) == len(uploaded) == 1 and not w._explore_timer.isActive()
    home = frames[0][1]
    QTest.keyPress(canvas, Qt.Key.Key_W)
    QTest.qWait(75)
    QTest.keyRelease(canvas, Qt.Key.Key_W)
    wait_gui(lambda: w._explore_display_pose == w._explore_camera.to_pose())
    assert frames[-1][1].eye[2] < home.eye[2] and not w._explore_timer.isActive()
    left = Qt.MouseButton.LeftButton
    start = canvas.rect().center()
    end = start + QPoint(14, -5)
    QTest.mousePress(canvas, left, pos=start)
    QTest.mouseMove(canvas, end)
    QTest.mouseRelease(canvas, left, pos=end)
    QTest.qWait(50)
    assert w._explore_camera.yaw_deg > 0 and w._explore_camera.pitch_deg > 0
    wait_gui(lambda: w._explore_display_pose == w._explore_camera.to_pose())
    idle_count = len(frames)
    QTest.qWait(50)
    assert len(frames) == idle_count and len(uploaded) == 1 and not closed
    assert not w.local_edits
    destination = tmp_path / "explored.png"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *args: (str(destination), "PNG"))
    w.explore_save.click()
    wait_gui(lambda: w._capture_job is None)
    with Image.open(destination) as img:
        assert img.format == "PNG" and max(img.size) >= 1920
    assert frames[-1][1] == frames[-2][1] and frames[-1][1] != home
    assert len(uploaded) == 2 and closed == [uploaded[1]]
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *args: (str(w.sample_path), "PNG"))
    w.explore_save.click()
    assert "不能覆盖" in w.statusBar().currentMessage() and len(uploaded) == 2
    QTest.keyClick(canvas, Qt.Key.Key_R)
    wait_gui(lambda: w._explore_display_pose == home)
    assert frames[-1][1] == home
    w.explore_exit_button.click()
    wait_gui(lambda: len(closed) == 2)
    assert closed == [uploaded[1], uploaded[0]]
    assert w.focus_mode_button.isChecked() and canvas.show_guides and not w.explore_bar.isVisible()
    w.explore_button.click()
    wait_gui(lambda: w._explore_display_pose is not None)
    w._source_loaded(None, None)
    wait_gui(lambda: len(closed) == 3)
    assert closed[-1] is uploaded[-1] and not w.explore_button.isEnabled()


def test_volume_unprotected_back_view_and_window_close(window, photo, wait_gui, monkeypatch):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    w = window
    w.engine.setCurrentIndex(w.engine.findData("volume_r5"))
    cfg = replace(w._scene_config(), use_gaia=False, grid_long_edge=80, depth_slices=40)
    scene = pipeline.prepare_volume_scene(cfg)
    w._restore_scene_settings(cfg)
    w._scene_built(w._scene_config(), scene)
    w._sync_actions()
    from contextlib import contextmanager
    from deepskycraft.ui import workbench
    handles = []

    @contextmanager
    def tracked(*args, **kwargs):
        with pipeline.preview_renderer(*args, **kwargs) as pair:
            handles.append(pair)
            yield pair

    monkeypatch.setattr(workbench, "preview_renderer", tracked)
    w.explore_button.click()
    wait_gui(lambda: w._explore_display_pose is not None)
    renderer, config = handles[0]
    assert config.step_count == 96
    w.explore_safe.click()
    camera = w._explore_camera
    camera.step(8, "W")
    camera.rotate(180 / 0.16, 0)
    w._explore_tick()
    wait_gui(lambda: w._explore_display_pose == camera.to_pose())
    assert w._explore_display_pose.eye[2] < scene.volume.bounds_min[2]
    assert w._explore_display_pose.target[2] > camera.eye[2]
    w.explore_safe.click()
    assert camera.safe_bounds and camera.yaw_deg == 0
    QTest.keyPress(w.preview, Qt.Key.Key_D)
    w.close()
    wait_gui(lambda: renderer._closed)
    assert renderer._closed and not w._explore_timer.isActive()
