"""POC-13 focus, export, and headless workbench regression tests."""

from dataclasses import replace
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from deepskycraft import build_safe_cinematic_path, default_camera_z, estimate_salient_focus, load_sample_dir
from deepskycraft.camera_paths import pose_stays_within_frustum
from deepskycraft.pipeline import (
    CameraExportConfig, VolumeSceneConfig, build_camera_path_for_scene,
    export_scene_video, prepare_volume_scene, render_single_preview_frame,
)
from deepskycraft.star_separation import separate_stars_and_nebula


def _ridge_photo(height: int, width: int) -> np.ndarray:
    y, x = np.mgrid[1:-1:complex(0, height), -1:1:complex(0, width)]
    void = np.hypot(x + 0.28, y - 0.16)
    neutral = 0.26 + 0.44 * np.exp(-((void - 0.145) / 0.02)**2)
    neutral[void < 0.12] = 0.015
    local_x = x - 0.32
    axis = -0.18 + 0.36 * local_x
    warm = np.exp(-(local_x / 0.20)**2 - ((y - axis) / 0.048)**2)
    cool = np.exp(-(local_x / 0.19)**2 - ((y - axis + 0.084) / 0.055)**2)
    rgb = neutral[..., None] + warm[..., None] * (0.60, 0.33, 0.04) + cool[..., None] * (0.04, 0.34, 0.58)
    return np.clip(rgb, 0.0, 1.0).astype(np.float32)


def test_focus_selects_the_colorful_ridge_over_a_dark_void() -> None:
    rgb = _ridge_photo(192, 288)
    fx, fy = estimate_salient_focus(rgb)
    assert 0.16 < fx / 1.5 < 0.49
    assert -0.34 < fy < -0.10
    np.testing.assert_allclose(
        estimate_salient_focus(np.rint(rgb * 255).astype(np.uint8)), (fx, fy), atol=0.02,
    )


def test_ngc7000_focus_is_luminous_and_chromatic() -> None:
    sample = ROOT / "datasets" / "samples" / "ngc7000"
    if not (sample / "composite.jpg").is_file():
        pytest.skip("NGC 7000 sample is unavailable")
    starless = separate_stars_and_nebula(load_sample_dir(sample, max_dim=2048)).starless
    height, width = starless.shape[:2]
    fx, fy = estimate_salient_focus(starless)
    rgb = cv2.resize(starless, (384, round(384 * height / width)), interpolation=cv2.INTER_AREA)
    luma, a, b = cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB))
    chroma = np.hypot(a, b)
    h, w = luma.shape
    row = int((1 - fy) * h / 2)
    col = int((1 + fx / (width / height)) * w / 2)
    patch = np.s_[row - 3:row + 4, col - 3:col + 4]
    assert np.median(luma[patch]) > np.percentile(luma, 75)
    assert np.median(chroma[patch]) > np.percentile(chroma, 75)


def test_safe_default_dolly_clears_all_four_corners_at_each_depth() -> None:
    aspect = 1.5
    bounds_min, bounds_max = (-2.12, -1.42, -0.8), (2.12, 1.42, 0.8)
    kwargs = dict(num_frames=101, aspect=aspect, bounds_min=bounds_min, bounds_max=bounds_max)
    centered = build_safe_cinematic_path(**kwargs, orbit_x_deg=0.0, orbit_y_deg=0.0, roll_deg=0.0)
    assert centered.poses[50].eye[2] == pytest.approx(default_camera_z() * (1 - 0.46))
    path = build_safe_cinematic_path(**kwargs, dolly_fraction=0.46, focus_xy=(1.05, -0.5), orbit_x_deg=30)
    assert path.poses[0] == path.poses[-1]
    assert all(pose_stays_within_frustum(pose, aspect, bounds_min, bounds_max, 0.02) for pose in path.poses)


def _save_photo(path: Path) -> Path:
    Image.fromarray(np.rint(_ridge_photo(64, 96) * 255).astype(np.uint8)).save(path)
    return path


def test_pipeline_exports_a_single_photo(tmp_path: Path) -> None:
    photo = _save_photo(tmp_path / "星云.png")
    stages = []

    def progress(*event):
        stages.append(event)

    scene = prepare_volume_scene(
        VolumeSceneConfig(photo, grid_long_edge=48, depth_slices=12, use_gaia=False, seed=13, engine="volume_r5"), progress,
    )
    assert scene.sample_name == photo.stem
    assert scene.reference_preview.shape == (64, 96, 3)
    assert scene.reference_preview.dtype == np.uint8
    assert scene.volume.seed == scene.stars.seed == 13
    assert scene.wcs_solver is None and scene.gaia_matched_stars == 0
    assert stages[0] == (0, 4, "load") and stages[-1] == (4, 4, "ready")

    config = CameraExportConfig(duration_sec=1, fps=8, output_width=96, out_dir=tmp_path / "输出")
    path, focus = build_camera_path_for_scene(scene, config)
    assert path.num_frames == 8 and focus == scene.auto_focus_xy
    home = render_single_preview_frame(scene, config, 0.0, preview_width=96)
    peak = render_single_preview_frame(scene, config, 0.5, preview_width=96)
    assert home.shape == peak.shape == (64, 96, 3) and peak.dtype == np.uint8
    assert np.any(peak != home)

    stages.clear()
    metrics = export_scene_video(scene, config, progress)
    video = Path(metrics["video_path"])
    assert video.read_bytes()[4:8] == b"ftyp"
    assert metrics["frames"] == 8 and metrics["max_black_pixels_per_frame"] == 0
    assert metrics["loop_mae"] == 0
    assert [n for n, _, phase in stages if phase == "render"] == list(range(1, 9))
    assert stages[-1] == (8, 8, "done")
    assert json.loads((config.out_dir / "metrics.json").read_text(encoding="utf-8"))["video_path"] == str(video)
    with Image.open(config.out_dir / "frame_004.png") as saved:
        np.testing.assert_array_equal(np.asarray(saved), peak)


def test_offscreen_workbench_loads_builds_and_picks_focus(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import QEventLoop, QPoint, Qt, QTimer
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication, QFileDialog, QPushButton
    from deepskycraft.ui import workbench

    def wait_for_job(window):
        if job := window._job:
            loop = QEventLoop()
            deadline = QTimer()
            deadline.setSingleShot(True)
            deadline.timeout.connect(loop.quit)
            job.finished.connect(loop.quit)
            deadline.start(20_000)
            loop.exec()
        assert window._job is None, window.statusBar().currentMessage()
        assert "操作失败" not in window.statusBar().currentMessage()

    sample = tmp_path / "sample"
    sample.mkdir()
    _save_photo(sample / "composite.png")
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *args: str(sample))
    app = QApplication.instance() or QApplication([])
    window = workbench.DeepSkyCraftWorkbench()
    window.show()
    app.processEvents()
    try:
        assert window.use_gaia.isChecked()
        choose = next(b for b in window.input_group.findChildren(QPushButton) if b.text() == "选择样本目录")
        choose.click()
        wait_for_job(window)
        assert window.sample_path == sample
        assert window.build_button.isEnabled() and not window.export_button.isEnabled()

        rect = window.preview.image_rect()
        top_right = QPoint(round(rect.left() + 0.75 * rect.width()), round(rect.top() + 0.25 * rect.height()))
        QTest.mouseClick(window.preview, Qt.MouseButton.LeftButton, pos=top_right)
        assert window._camera_config().focus_xy == pytest.approx((0.75, 0.5), abs=0.01)
        assert window.preview.focus_xy == window._camera_config().focus_xy
        if rect.top() > 2:
            QTest.mouseClick(window.preview, Qt.MouseButton.LeftButton, pos=QPoint(top_right.x(), 1))
            assert window.preview.focus_xy == pytest.approx((0.75, 0.5), abs=0.01)

        window.depth_samples.setCurrentIndex(0)
        window.use_gaia.setChecked(False)
        window.build_button.click()
        assert not window.build_button.isEnabled()
        wait_for_job(window)
        assert window.scene is not None and window.export_button.isEnabled()
        assert window._camera_config().focus_xy == pytest.approx((0.75, 0.5), abs=0.01)
        window.reset_focus_button.click()
        assert window._camera_config().focus_xy is None and window.preview.focus_xy == window.scene.auto_focus_xy

        window.dolly.setValue(53)
        window.orbit.setValue(20)
        window.duration.setValue(window._durations.index(12))
        window.output_width.setCurrentIndex(2)
        window.engine.setCurrentIndex(window.engine.findData("volume_r5"))
        window._select_camera_mode("starship_voyage")
        assert (window.orbit.minimum(), window.orbit.maximum(), window.orbit.value()) == (15, 60, 35)
        window.orbit.setValue(50)
        window._select_camera_mode("elliptical")
        window.engine.setCurrentIndex(window.engine.findData("hd_cloud"))
        cfg = window._camera_config()
        assert (cfg.dolly_fraction, cfg.orbit_deg, cfg.duration_sec, cfg.output_width) == (0.53, 20, 12, 3840)
        assert window.timeline.maximum() == cfg.duration_sec * cfg.fps - 1
        window.timeline.setValue(window.timeline.maximum() // 2)
        assert window.timeline_value.text() == "50%"
        window.preview_button.click()
        wait_for_job(window)
        assert window.preview._pose is not None
        center = window.preview.image_rect().center().toPoint()
        QTest.mouseClick(window.preview, Qt.MouseButton.LeftButton, pos=center)
        assert window.preview.focus_xy == pytest.approx(window.preview._pose.target[:2], abs=0.01)

        window.depth_samples.setCurrentIndex(1)
        assert not window.preview_button.isEnabled() and not window.export_button.isEnabled()
        window.depth_samples.setCurrentIndex(0)
        window._output_dir = tmp_path / "gui-export"

        def export_small_video(scene, cfg, on_progress, *, cancel_event):
            small = replace(cfg, duration_sec=1, fps=8, output_width=96)
            return export_scene_video(scene, small, on_progress, cancel_event=cancel_event)

        monkeypatch.setattr(workbench, "export_scene_video", export_small_video)
        window.export_button.click()
        assert window._job is not None and not window.export_button.isEnabled()
        wait_for_job(window)
        assert (window._output_dir / "sample_flythrough.mp4").is_file()
        assert window.progress_bar.value() == 8 and window.isVisible()
    finally:
        if window._job is not None:
            wait_for_job(window)
        assert window.close()
        app.processEvents()
