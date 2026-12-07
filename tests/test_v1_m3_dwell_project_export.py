"""Cinematic pacing, project persistence, crop framing and variant export."""

from dataclasses import replace
import json
import math
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from deepspace3d import (
    ASPECT_PRESETS, CAMERA_TEMPLATES, LocalEdit, ProjectState, build_camera_template,
    default_camera_z, load_project, resolve_output_dimensions, save_project,
)
from deepspace3d.camera_paths import pose_stays_within_frustum
from deepspace3d.pipeline import (
    CameraExportConfig, VolumeSceneConfig, build_camera_path_for_scene, export_scene_video, prepare_volume_scene,
)
from deepspace3d.video_export import VideoWriter, transcode_share_video


def test_dual_focus_glides_through_both_dwells_and_eases_between() -> None:
    a, b = (-0.48, -0.27), (0.53, 0.31)
    aspect, home_z, margin = 16 / 9, default_camera_z(), 0.02
    lower, upper = (-2.45, -1.52, -0.62), (2.45, 1.52, 0.54)
    path = build_camera_template(
        "dual_focus", num_frames=401, aspect=aspect, focus_xy=a, focus_b_xy=b,
        bounds_min=lower, bounds_max=upper, margin=margin, ray_aligned_bounds=True,
        photo_aspect=1.5, framing_scale=1.5 / aspect,
    )
    assert path.poses[0] == path.poses[-1]
    assert all(pose_stays_within_frustum(
        pose, aspect, lower, upper, margin, ray_aligned_home_z=home_z,
    ) for pose in path.poses)
    eyes = np.asarray([pose.eye for pose in path.poses])
    targets = np.asarray([pose.target[:2] for pose in path.poses])
    for start, end, focus in ((80, 152, a), (248, 320, b)):
        dwell = eyes[start:end + 1]
        np.testing.assert_allclose(targets[start:end + 1], np.tile(focus, (end - start + 1, 1)), atol=0.08)
        assert abs(dwell[:, 2].mean() / home_z - 0.54) < 0.02
        assert np.ptp(dwell[:, 2]) < 0.025
        dx = np.diff(dwell[:, 0])
        assert dx.min() >= -1e-10 and dx.sum() > 0.001
        assert np.max(abs(np.diff(dx))) < 0.0002
    transfer = targets[152:249]
    chord = transfer[-1] - transfer[0]
    normal = np.array([-chord[1], chord[0]]) / np.linalg.norm(chord)
    assert abs((transfer[48] - transfer[0]) @ normal) > 0.1 * np.linalg.norm(chord)
    steps = np.diff(transfer[:, 0])
    assert (steps > 0).all() and steps.max() < 0.025
    assert max(steps[0], steps[-1]) < 0.12 * steps.max()
    for seam in (80, 320):
        assert np.linalg.norm(eyes[seam + 1] - eyes[seam - 1]) < 0.0002
    for seam in (160, 240):
        assert np.linalg.norm(eyes[seam + 1] - 2 * eyes[seam] + eyes[seam - 1]) < 0.0002


def test_push_in_dwells_at_depth_with_a_gentle_one_way_sweep() -> None:
    path = build_camera_template("push_in", num_frames=401, focus_xy=(0.23, -0.16))
    eyes = np.asarray([pose.eye for pose in path.poses])
    dwell = eyes[128:273]
    assert path.poses[0] == path.poses[-1]
    assert np.max(dwell[:, 2]) < 0.56 * eyes[0, 2] and np.ptp(dwell[:, 2]) < 0.01
    assert 0.035 < np.ptp(dwell[:, 0]) < 0.10
    dx = np.diff(dwell[:, 0])
    assert dx.min() >= -1e-10
    assert max(dx[0], dx[-1]) < 0.01 * dx.max()
    assert np.max(abs(np.diff(dx))) < 0.05 * dx.max()
    for pose in path.poses[128:273]:
        assert pose.target[:2] == pytest.approx((0.23, -0.16), abs=0.02)
    for seam in (128, 272):
        assert np.linalg.norm(eyes[seam + 1] - eyes[seam - 1]) < 0.0001


def test_project_round_trip_and_atomic_overwrite(tmp_path) -> None:
    path = tmp_path / "星云工程.ds3d.json"
    scene = VolumeSceneConfig(
        tmp_path / "原图.png", starless_path=tmp_path / "无星.png", stars_path=tmp_path / "恒星.png",
        depth_range=0.91, cloud_thickness=0.33, depth_samples=24, use_gaia=False,
        local_edits=(LocalEdit(0.3, 0.4, 0.08, depth_delta=0.11), LocalEdit(0.6, 0.2, 0.12, thickness_delta=-0.14)),
    )
    camera = CameraExportConfig(
        camera_mode="dual_focus", focus_xy=(-0.35, 0.22), focus_b_xy=(0.33, -0.27),
        duration_sec=14, fps=60, aspect_preset="9:16", output_width=3840,
        also_export_1080p=True, out_dir=tmp_path / "导出",
    )
    state = ProjectState(scene, camera)
    assert save_project(path, state) == path
    assert json.loads(path.read_text(encoding="utf-8"))["version"] == 1
    assert load_project(path) == state
    invalid = replace(state, camera_config=replace(camera, duration_sec=math.nan))
    with pytest.raises(ValueError):
        save_project(path, invalid)
    assert load_project(path) == state
    updated = replace(state, camera_config=replace(camera, aspect_preset="1:1"))
    save_project(path, updated)
    assert load_project(path) == updated
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize(("src", "preset", "edge", "size"), [
    (1.5, "original", 1920, (1920, 1280)),
    (0.625, "original", 1920, (1200, 1920)),
    (1.5, "16:9", 3840, (3840, 2160)),
    (1.5, "9:16", 1920, (1080, 1920)),
    (1.5, "1:1", 1081, (1080, 1080)),
])
def test_output_dimensions(src, preset, edge, size) -> None:
    assert preset in ASPECT_PRESETS
    assert resolve_output_dimensions(src, preset, edge) == size


def _photo() -> np.ndarray:
    y, x = np.mgrid[-1:1:128j, -1.5:1.5:192j]
    disc = np.exp(-4 * ((x - 0.2)**2 + (y + 0.17)**2))
    return np.rint(55 + disc[..., None] * (112, 52, 31) + (x + 1.5)[..., None] * (13, 25, 38)).astype(np.uint8)


def test_vertical_gpu_export_is_inscribed_and_all_templates_remain_safe(tmp_path) -> None:
    photo = _photo()
    source = tmp_path / "nebula.png"
    Image.fromarray(photo).save(source)
    scene = prepare_volume_scene(VolumeSceneConfig(source, use_gaia=False))
    config = CameraExportConfig(
        camera_mode="dual_focus", duration_sec=2, fps=6, output_width=192, aspect_preset="9:16",
        out_dir=tmp_path / "vertical", also_export_1080p=True,
    )
    for preset in ASPECT_PRESETS:
        width, height = resolve_output_dimensions(scene.aspect, preset, config.output_width)
        for name in CAMERA_TEMPLATES:
            if name in ("turntable", "starship_voyage"):
                continue
            path, _ = build_camera_path_for_scene(scene, replace(
                config, camera_mode=name, aspect_preset=preset, duration_sec=4, fps=30,
            ))
            assert path.poses[0] == path.poses[-1]
            assert all(pose_stays_within_frustum(
                pose, width / height, scene.volume.bounds_min, scene.volume.bounds_max, 0.02,
                ray_aligned_home_z=default_camera_z(scene.volume.fov_y_deg),
            ) for pose in path.poses)

    result = export_scene_video(scene, config)
    assert (result["resolution"], result["frames"], result["loop_mae"]) == ("108x192", 12, 0.0)
    assert result["max_black_pixels_per_frame"] == 0
    assert "share_video_path" not in result
    frame = np.asarray(Image.open(config.out_dir / "frame_000.png"))
    # The central 72×128 source pixels have the portrait aspect, with equal
    # horizontal and vertical enlargement in the 108×192 output.
    with Image.fromarray(photo[:, 60:132]) as crop:
        expected = np.asarray(crop.resize((108, 192), Image.Resampling.LANCZOS))
    assert frame.shape == expected.shape and np.isfinite(frame).all()
    assert np.abs(frame.astype(float) - expected).mean() < 4.0


def test_transcode_creates_playable_share_mp4_from_master(tmp_path) -> None:
    from imageio_ffmpeg import read_frames

    width, height = 1216, 2160
    master, share = tmp_path / "高画质.mp4", tmp_path / "分享" / "竖屏.mp4"
    frame = np.full((height, width, 3), (43, 76, 91), dtype=np.uint8)
    with VideoWriter(master, width, height, 30) as video:
        for _ in range(3):
            video.write_frame(frame)
    original_bytes = master.read_bytes()
    assert transcode_share_video(master, share) == share
    assert master.read_bytes() == original_bytes
    atoms = share.read_bytes()
    assert 0 < atoms.index(b"moov") < atoms.index(b"mdat")
    with_frames = read_frames(str(share))
    try:
        meta = next(with_frames)
        assert meta["codec"] == "h264" and meta["size"] == (1080, 1920) and meta["fps"] == 30
        assert sum(len(data) == 1080 * 1920 * 3 for data in with_frames) == 3
    finally:
        with_frames.close()


def test_offscreen_workbench_reloads_layers_edits_and_framing(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import QEventLoop, QTimer
    from PySide6.QtWidgets import QApplication, QFileDialog
    from deepspace3d.ui.workbench import DeepSpaceWorkbench

    photo = _photo()
    source, starless, stars = (tmp_path / name for name in ("原图.png", "无星.png", "恒星.png"))
    for layer in (source, starless, stars):
        Image.fromarray(photo).save(layer)
    project = tmp_path / "工作台.ds3d.json"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *_: (str(project.with_suffix("").with_suffix("")), ""))
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *_: (str(project), ""))
    app = QApplication.instance() or QApplication([])
    workbench, restored = DeepSpaceWorkbench(), DeepSpaceWorkbench()
    try:
        workbench._source_loaded(source, photo, starless, stars)
        workbench.use_gaia.setChecked(False)
        workbench.depth_range.setValue(93)
        workbench.cloud_thickness.setValue(27)
        workbench.depth_samples.setCurrentIndex(2)
        workbench.camera_mode.setCurrentIndex(workbench.camera_mode.findData("dual_focus"))
        workbench._pick_focus(-0.38, 0.16)
        workbench._pick_focus_b(0.28, -0.21)
        workbench._start_stroke(0.4, 0.6)
        workbench._finish_stroke()
        workbench.aspect_preset.setCurrentIndex(workbench.aspect_preset.findData("9:16"))
        workbench.output_width.setCurrentIndex(2)
        workbench.also_export_1080p.setChecked(True)
        workbench.duration.setValue(workbench._durations.index(14))
        workbench._set_output_dir(tmp_path / "输出")
        workbench.save_project_button.click()
        assert project.is_file()

        restored.show()
        restored.open_project_button.click()
        assert restored._job is not None
        loop = QEventLoop()
        restored._job.finished.connect(loop.quit)
        QTimer.singleShot(10_000, loop.quit)
        loop.exec()
        assert restored._job is None
        assert restored._scene_config() == workbench._scene_config()
        assert restored._camera_config() == workbench._camera_config()
        assert restored.local_edits == workbench.local_edits == restored.preview.brush_edits
        assert restored.preview.focus_xy == (-0.38, 0.16)
        assert restored.preview.focus_b_xy == (0.28, -0.21)
        assert restored.duration_value.text() == "14s" and restored.timeline.maximum() == 419
        crop, image = restored.preview.crop_rect(), restored.preview.image_rect()
        assert crop is not None and crop.width() / crop.height() == pytest.approx(9 / 16)
        assert crop.center() == image.center() and crop.height() == image.height()
        restored.aspect_preset.setCurrentIndex(restored.aspect_preset.findData("original"))
        assert restored.preview.crop_rect() is None
        assert restored.close()
    finally:
        if restored._job is not None:
            restored._job.wait()
        workbench.close()
        restored.close()
        app.processEvents()
