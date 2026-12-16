from dataclasses import replace
import json
from pathlib import Path
import sys
from threading import Event
from time import perf_counter

import numpy as np
from PIL import Image
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from deepskycraft.project_io import _read_payload
from deepskycraft import (
    TARGET_PROFILES, TARGET_TYPES, NebulaDepthConfig, PostProcessConfig, TargetProfile,
    detect_target_type, estimate_nebula_depth_and_thickness, load_project, render_preview_sequence,
)
from deepskycraft import pipeline


@pytest.fixture
def galaxy() -> np.ndarray:
    y, x = np.mgrid[-80:81, -120:121]
    glow = 0.025 + 0.81 * np.exp(-0.5 * ((x / 30)**2 + (y / 15)**2))
    return np.repeat(glow[:, :, None], 3, axis=2).astype(np.float32)


@pytest.fixture
def photo(tmp_path, galaxy) -> Path:
    path = tmp_path / "m33.jpg"
    Image.fromarray(np.rint(galaxy * 255).astype(np.uint8)).save(path)
    return path


@pytest.mark.parametrize(("name", "target"), [
    ("m33.jpg", "galaxy"), ("IMG_NGC 7000.fit", "emission"), ("ldn1235", "dark_dust"),
    ("IC434-v2.tif", "dark_dust"), ("M45.jpg", "reflection"), ("M1.jpg", "remnant"),
    ("m330.jpg", "emission"), ("custom33.jpg", "emission"),
])
def test_catalog_hints(name, target):
    assert detect_target_type(np.zeros((8, 8, 3), dtype=np.uint8), name) == target


def test_target_morphology_and_profiles(galaxy):
    assert TARGET_TYPES == ("auto", "emission", "dark_dust", "reflection", "galaxy", "remnant")
    assert isinstance(TARGET_PROFILES["galaxy"], TargetProfile)
    assert detect_target_type(galaxy, "untitled.jpg") == "galaxy"
    assert detect_target_type(galaxy * (0.35, 0.5, 1.0)) == "reflection"
    y, x = np.mgrid[-80:81, -120:121]
    lane = 0.6 - 0.5 * np.exp(-0.5 * ((x / 7)**2 + (y / 47)**4))
    assert detect_target_type(np.repeat(lane[:, :, None], 3, axis=2)) == "dark_dust"
    ring = 0.03 + 0.65 * np.exp(-0.5 * ((np.hypot(x, y) - 28) / 4)**2)
    assert detect_target_type(np.repeat(ring[:, :, None], 3, axis=2)) == "remnant"
    arc = np.where(np.abs(np.arctan2(y, x)) < np.radians(85), ring, 0.03)
    assert detect_target_type(np.repeat(arc[:, :, None], 3, axis=2)) == "remnant"


@pytest.mark.parametrize(("name", "expected"), [
    ("dd", "emission"), ("ngc7000", "emission"), ("ic1396-1", "emission"),
    ("ic1805", "emission"), ("NGC281", "emission"), ("m31", "galaxy"),
    ("m33", "galaxy"), ("M51", "galaxy"), ("m81", "galaxy"), ("M45", "reflection"),
    ("LDN_1235_LRGB1", "dark_dust"), ("M1", "remnant"), ("ngc6992", "remnant"),
])
def test_image_only_on_read_only_photos(name, expected):
    from deepskycraft.io_loader import load_image_rgb_float32
    photo = Path(r"E:\photo_out\0-深空天体") / f"{name}.jpg"
    if not photo.is_file():
        pytest.skip("本机未安装实测素材")
    assert detect_target_type(load_image_rgb_float32(photo, 1280), source_name="") == expected


def test_bright_emission_core_with_galaxy_silhouette(galaxy):
    assert detect_target_type(galaxy * (1.0, 0.53, 0.82), "") == "emission"


def test_galaxy_depth_has_bulge_inclination_and_thin_outer_disk(galaxy):
    config = NebulaDepthConfig(preset="galaxy", depth_range=0.72)
    maps = estimate_nebula_depth_and_thickness(galaxy, config)
    emission = estimate_nebula_depth_and_thickness(galaxy, replace(config, preset="emission"))
    cy, cx = (size // 2 for size in galaxy.shape[:2])
    assert maps.depth[cy, cx] > max(maps.depth[cy + 17, cx], maps.depth[cy - 17, cx]) + 0.12
    assert maps.depth[cy + 17, cx] - maps.depth[cy - 17, cx] > 0.15
    assert maps.depth[0, 0] == pytest.approx(0.0)
    assert maps.thickness[cy, cx + 44] < emission.thickness[cy, cx + 44] - 0.04
    assert config.thickness_min <= maps.thickness[cy, cx + 44] < maps.thickness[cy, cx]


def test_remnant_depth_brings_rim_forward_and_recesses_cavity():
    y, x = np.mgrid[-80:81, -120:121]
    ring = 0.025 + 0.74 * np.exp(-0.5 * ((np.hypot(x, y) - 26) / 3)**2)
    rgb = np.repeat(ring[:, :, None], 3, axis=2).astype(np.float32)
    maps = estimate_nebula_depth_and_thickness(rgb, NebulaDepthConfig(preset="remnant"))
    assert maps.depth[80, 120 + 26] > 0.08
    assert maps.depth[80, 120] < -0.02
    assert maps.depth[0, 0] == pytest.approx(0.0, abs=1e-5)


@pytest.mark.parametrize(("engine", "renderer_name", "aspect", "shape"), [
    ("hd_cloud", "WgpuHdCloudRenderer", "9:16", (64, 36, 3)),
    ("volume_r5", "WgpuVolumeRenderer", "16:9", (36, 64, 3)),
])
def test_preview_samples_export_path_grades_frames_and_cancels(photo, monkeypatch, engine, renderer_name, aspect, shape):
    scene = pipeline.prepare_volume_scene(pipeline.VolumeSceneConfig(
        photo, engine=engine, use_gaia=False, grid_long_edge=48, depth_slices=12,
    ))
    assert scene.resolved_target_type == "galaxy"
    if engine == "hd_cloud":
        assert scene.depth_config.preset == "galaxy"
    camera = pipeline.CameraExportConfig(duration_sec=3, fps=30, aspect_preset=aspect,
                                         post_process=PostProcessConfig(exposure=1.5))
    path, _ = pipeline.build_camera_path_for_scene(scene, camera)
    uploaded, poses, closed = [], [], []

    class Renderer:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            closed.append(True)

        def upload_scene(self, *args):
            uploaded.append(args)

        def render_frame(self, pose, config):
            poses.append(pose)
            return np.full((config.height, config.width, 3), (40, 80, 100), dtype=np.uint8)

    monkeypatch.setattr(pipeline, renderer_name, Renderer)
    progress = []
    frames, fps = render_preview_sequence(scene, camera, preview_width=64, max_frames=25,
                                          on_progress=lambda *args: progress.append(args))
    assert len(frames) == 25
    assert len(frames) / fps == pytest.approx(camera.duration_sec)
    assert all(frame.dtype == np.uint8 and frame.shape == shape for frame in frames)
    np.testing.assert_array_equal(frames[0][0, 0], [60, 120, 150])
    assert len(uploaded) == len(closed) == 1
    assert poses == [path.poses[round(t)] for t in np.linspace(0, path.num_frames - 1, len(frames))]
    assert progress[0] == (0, 25, "upload") and progress[-1] == (25, 25, "render")

    cancel = Event()

    def cancel_after_two(done, total, stage):
        if done == 2:
            cancel.set()

    poses.clear()
    assert render_preview_sequence(scene, camera, preview_width=64, on_progress=cancel_after_two,
                                   cancel_event=cancel) == ([], 0)
    assert len(poses) == 2 and len(uploaded) == len(closed) == 2
    assert render_preview_sequence(scene, camera, cancel_event=cancel) == ([], 0)
    assert len(uploaded) == 2


def test_offscreen_workbench_target_and_live_preview(photo, tmp_path, monkeypatch, record_property):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import QEventLoop, QTimer
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication, QFileDialog

    from deepskycraft.ui import workbench

    app = QApplication.instance() or QApplication([])
    window = workbench.DeepSkyCraftWorkbench()
    assert window._cache_root.is_relative_to(tmp_path)
    project = tmp_path / "preview.dscraft"
    render_times = []
    with Image.open(photo) as image:
        full_size_photo = image.resize((1680, 1120), Image.Resampling.BICUBIC)
    full_size_photo.save(photo)

    def timed_preview(*args, **kwargs):
        start = perf_counter()
        result = render_preview_sequence(*args, **kwargs)
        if result[0]:
            render_times.append(perf_counter() - start)
        return result

    monkeypatch.setattr(workbench, "render_preview_sequence", timed_preview)

    def wait_for_job():
        assert window._job is not None
        loop = QEventLoop()
        timeout = QTimer()
        timeout.setSingleShot(True)
        timeout.timeout.connect(loop.quit)
        window._job.finished.connect(loop.quit)
        timeout.start(20_000)
        loop.exec()
        assert window._job is None and "操作失败" not in window.statusBar().currentMessage()

    try:
        window.show()
        window._load_source(photo)
        wait_for_job()
        assert window.target_type.currentData() == "auto"
        assert window.target_type.currentText() == "自动识别（星系）"
        assert (window.depth_range.value(), window.cloud_thickness.value(), window.depth_samples.currentData()) == (95, 20, 16)
        assert (window._camera_config().camera_mode, window._camera_config().duration_sec) == ("elliptical", 12)

        window.target_type.setCurrentIndex(window.target_type.findData("reflection"))
        assert window.preset_combo.currentText() == "反射星云默认"
        assert window.depth_range.value() == 80 and window.camera_mode.currentData() == "breathe"
        window.depth_range.setValue(77)
        window.use_gaia.setChecked(False)
        window.play_preview_button.click()
        assert window.play_preview_button.text() == "停止预览"
        wait_for_job()
        assert window.scene.resolved_target_type == window.scene.depth_config.preset == "reflection"
        assert window.scene.depth_config.depth_range == 0.77
        assert window._live_timer.isActive() and window.preview._image.width() == 720
        cache = window._live_cache
        assert len(cache.frames) / cache.fps == pytest.approx(window._camera_config().duration_sec)
        assert np.any(cache.frames[0] != cache.frames[len(cache.frames) // 2])
        record_property("preview_render_seconds", round(render_times[0], 3))
        QTest.qWait(180)
        assert window.timeline.value() > 0
        window.play_preview_button.click()
        assert not window._live_timer.isActive() and window.play_preview_button.text() == "动态预览"
        assert window.timeline.value() == 0 and window.preview.show_guides

        window.control_tabs.setCurrentIndex(3)
        window.export_preview_button.click()
        assert window._live_timer.isActive() and window._job is None
        assert len(render_times) == 1
        window.exposure.setValue(120)
        assert not window._live_timer.isActive()
        window.export_preview_button.click()
        assert window._job is not None and window.export_preview_button.text() == "停止预览"
        cancelled_job = window._job
        window.export_preview_button.click()
        assert window._job is None and window.export_preview_button.isEnabled()
        assert cancelled_job.wait(500)
        app.processEvents()
        assert not window._live_timer.isActive()

        monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *_: (str(project), ""))
        monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *_: (str(project), ""))
        window.save_project_button.click()
        assert load_project(project).scene_config.target_type == "reflection"
        window.target_type.setCurrentIndex(0)
        window.open_project_button.click()
        wait_for_job()
        assert window.target_type.currentData() == "reflection" and window.depth_range.value() == 77
        assert window._camera_config().post_process.exposure == 1.2

        legacy = _read_payload(project)
        project = project.with_suffix(".ds3d.json")
        del legacy["scene_config"]["target_type"]
        project.write_text(json.dumps(legacy), encoding="utf-8")
        window.open_project_button.click()
        wait_for_job()
        assert window.target_type.currentData() == "auto" and window.target_type.currentText() == "自动识别（星系）"
        assert window.depth_range.value() == 77
        assert window.close()
    finally:
        if window._job is not None:
            window._job.wait()
        app.processEvents()
        window.close()
