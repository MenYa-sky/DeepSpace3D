"""Close-range cloud detail, shared web profiles and settled exploration frames."""
from dataclasses import replace
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from deepskycraft import pipeline
from deepskycraft.camera_paths import build_safe_cinematic_path
from deepskycraft.hd_cloud import HdCloudConfig, build_hd_nebula_cloud
from deepskycraft.renderers import wgpu_hd_cloud_renderer as hd
from deepskycraft.web_export import export_web_bundle


def _texture(height=192, width=288):
    y, x = np.mgrid[:height, :width]
    filament = np.sin(x * 1.27 + 2 * np.sin(y / 11)) * np.cos(y / 4)
    return np.rint(100 + filament[..., None] * [47, 38, 31]).astype(np.uint8)


def _sobel_energy(frame):
    gray = cv2.cvtColor(frame.astype(np.float32), cv2.COLOR_RGB2GRAY)
    dx = cv2.Sobel(gray, -1, 1, 0)
    dy = cv2.Sobel(gray, -1, 0, 1)
    return float(np.mean(dx**2 + dy**2))


@pytest.mark.parametrize("count", [8, 16])
def test_main_slice_closeup_and_home_identity(count, monkeypatch):
    photo = _texture(480, 720)
    rgb = photo.astype(np.float32) / 255
    cloud = build_hd_nebula_cloud(rgb, config=HdCloudConfig(depth_samples=count, mesh_long_edge=80))
    # Isolate the photographic underlay from stellar and dust gradients.
    cloud = replace(cloud, underlay_rgb=rgb, foreground_alpha=np.zeros_like(cloud.foreground_alpha))
    path = build_safe_cinematic_path(num_frames=151, aspect=cloud.aspect, dolly_fraction=.56,
                                     focus_xy=(.34, .08), ray_aligned_bounds=True,
                                     bounds_min=cloud.bounds_min, bounds_max=cloud.bounds_max)
    home, near = path.poses[0], path.poses[75]
    assert abs(near.eye[0]) > .05
    config = hd.HdCloudRenderConfig(width=photo.shape[1], height=photo.shape[0])
    profile = hd._slices

    def uniform(n, front):
        slices = profile(n, front)
        if not front:
            slices[:, 0] = (np.arange(n) + .5) / n - .5
            slices[:, 1] = 1 / n
        return slices

    with hd.WgpuHdCloudRenderer() as renderer:
        renderer.upload_scene(cloud)
        np.testing.assert_array_equal(renderer.render_frame(home, config), photo)
        sharp = renderer.render_frame(near, config)
        monkeypatch.setattr(hd, "_slices", uniform)
        renderer.upload_scene(cloud)
        np.testing.assert_array_equal(renderer.render_frame(home, config), photo)
        blurred = renderer.render_frame(near, config)
    area = np.s_[24:-24, 24:-24]
    assert _sobel_energy(sharp[area]) > 1.25 * _sobel_energy(blurred[area])


@pytest.mark.parametrize("vram,edge", [(12, 3200), (8, 3200), (7.99, 2400), (None, 2400)])
def test_hd_working_edge(vram, edge, monkeypatch):
    monkeypatch.delenv("DEEPSKYCRAFT_HD_WORKING_EDGE", raising=False)
    monkeypatch.setattr(pipeline, "gpu_vram_gb", lambda: vram)
    assert pipeline._hd_working_edge() == edge
    monkeypatch.setenv("DEEPSKYCRAFT_HD_WORKING_EDGE", "128")
    assert pipeline._hd_working_edge() == 128


@pytest.fixture
def scene(tmp_path):
    source = tmp_path / "nebula.png"
    Image.fromarray(_texture()).save(source)
    return pipeline.prepare_volume_scene(pipeline.VolumeSceneConfig(source, use_gaia=False))


def test_exported_web_slice_profiles_match_gpu(scene, tmp_path):
    bundle = tmp_path / "web"
    export_web_bundle(scene, pipeline.CameraExportConfig(), bundle)
    profiles = json.loads((bundle / "scene.json").read_text("utf-8"))["slice_profiles"]
    for tier, main, front in (("desktop", 12, 6), ("mobile", 8, 4)):
        slices = np.asarray(profiles[tier])
        np.testing.assert_array_equal(slices, np.concatenate((hd._slices(main, False), hd._slices(front, True))))
        weights = slices[:main, 1]
        assert weights.sum() == pytest.approx(1, abs=1e-7)
        assert weights[main//2-1:main//2+1].sum() > .87
        np.testing.assert_array_equal(weights, weights[::-1])
        np.testing.assert_array_equal(slices[:main, 0], -slices[:main, 0][::-1])


def test_explore_settles_cancels_and_reuses_gpu(scene, tmp_path, monkeypatch, wait_gui):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication
    from deepskycraft.ui import workbench

    app = QApplication.instance() or QApplication([])
    window = workbench.DeepSkyCraftWorkbench(cache_root=tmp_path / "cache")
    calls = []
    render = hd.WgpuHdCloudRenderer.render_frame

    def record(renderer, pose, config):
        frame = render(renderer, pose, config)
        calls.append((renderer, pose, frame))
        return frame

    monkeypatch.setattr(hd.WgpuHdCloudRenderer, "render_frame", record)
    try:
        window.show()
        window._source_loaded(scene._input_paths[0], scene.reference_preview)
        window._scene_built(window._scene_config(), scene)
        window._sync_actions()
        app.processEvents()
        window.exposure.setValue(125)
        window.explore_button.click()
        canvas = window.preview
        wait_gui(lambda: window._explore_display_pose is not None)
        timer = window._explore_settle_timer
        assert calls[-1][2].shape[1] == 720 and timer.isActive()
        QTest.keyPress(canvas, Qt.Key.Key_W)
        assert not timer.isActive()
        QTest.qWait(timer.interval() + 70)
        assert all(frame.shape[1] == 720 for _, _, frame in calls)
        QTest.keyRelease(canvas, Qt.Key.Key_W)
        assert timer.isActive()
        left = Qt.MouseButton.LeftButton
        start = canvas.rect().center()
        QTest.mousePress(canvas, left, pos=start)
        assert not timer.isActive()
        QTest.mouseMove(canvas, start + QPoint(19, 8))
        QTest.mouseRelease(canvas, left, pos=start + QPoint(19, 8))
        wait_gui(lambda: canvas._image.width() == 1280)
        renderer, pose, frame = calls[-1]
        assert frame.shape[1] == canvas._image.width() == 1280
        assert pose == calls[-2][1] and all(item[0] is renderer for item in calls)
        graded = workbench.apply_post_process(frame, window._post_process())
        x, y = 500, 300
        assert canvas._image.toImage().pixelColor(x, y).getRgb()[:3] == tuple(graded[y, x])
        assert sum(f.shape[1] == 1280 for _, _, f in calls) == 1 and not timer.isActive()
        QTest.keyClick(canvas, Qt.Key.Key_D)
        wait_gui(lambda: canvas._image.width() == 720)
        assert calls[-1][2].shape[1] == 720 and timer.isActive()
        window.explore_exit_button.click()
        assert not timer.isActive()
    finally:
        window.close()
        app.processEvents()
