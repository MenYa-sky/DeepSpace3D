"""M4 regression coverage for grading, project batches and stereo exports."""

from dataclasses import replace
import json
from pathlib import Path
import sys
from threading import Event

import numpy as np
from PIL import Image
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from deepspace3d import (
    BUILTIN_PRESETS, PostProcessConfig, ProjectState, StereoExportConfig, apply_post_process,
    export_anaglyph, export_stereo_sbs, export_wiggle_gif, load_project, run_batch_projects, save_project,
)
from deepspace3d.pipeline import (
    CameraExportConfig, VolumeSceneConfig, prepare_volume_scene, render_single_preview_frame,
)


@pytest.fixture
def photo(tmp_path: Path) -> tuple[Path, np.ndarray]:
    y, x = np.mgrid[-1:1:128j, -1.5:1.5:192j]
    ridge = np.exp(-5 * ((x - 0.3 - 0.4 * y)**2 + (y + 0.2)**2))
    texture = 12 * np.sin(x * 95) * np.cos(y * 65)
    rgb = np.rint(48 + ridge[..., None] * (105, 42, 25) + (x + 1.5)[..., None] * (8, 15, 25)
                  + texture[..., None]).astype(np.uint8)
    for row, column in ((23, 24), (55, 130), (34, 155), (86, 71), (99, 100)):
        rgb[row - 1:row + 2, column - 1:column + 2] = 221
        rgb[row, column] = 255
    source = tmp_path / "星云.png"
    Image.fromarray(rgb).save(source)
    return source, rgb


def _project_state(source: Path, out: Path) -> ProjectState:
    return ProjectState(
        VolumeSceneConfig(source, use_gaia=False),
        CameraExportConfig(duration_sec=1, fps=4, output_width=96, out_dir=out),
    )


def test_builtin_presets_and_grade() -> None:
    assert {
        key: (p.name, p.depth_range, p.cloud_thickness, p.depth_samples, p.camera_mode, p.dolly_fraction,
              p.orbit_deg, p.duration_sec)
        for key, p in BUILTIN_PRESETS.items()
    } == {
        "emission_wide": ("大视场发射星云", 0.85, 0.24, 16, "elliptical", 0.34, 16.0, 10.0),
        "dark_dust": ("暗尘埃分子云", 0.95, 0.28, 18, "s_glide", 0.32, 18.0, 12.0),
        "crisp_detail": ("高锐度细节展示", 0.72, 0.18, 16, "breathe", 0.28, 16.0, 10.0),
        "dual_cinema": ("双焦点电影巡航", 0.88, 0.24, 16, "dual_focus", 0.34, 18.0, 14.0),
    }
    yy, xx = np.indices((128, 192))
    pattern = ((xx + yy) % 2).astype(np.uint8)
    rgb = np.asarray((90, 65, 30), dtype=np.uint8) + pattern[..., None] * 45
    pristine = rgb.copy()
    assert PostProcessConfig().is_identity
    assert apply_post_process(rgb, None) is rgb
    assert apply_post_process(rgb, PostProcessConfig()) is rgb
    assert apply_post_process(rgb, PostProcessConfig(exposure=1.4)).mean() > rgb.mean() + 20
    high_contrast = apply_post_process(rgb, PostProcessConfig(contrast=1.4))
    assert high_contrast.std() > rgb.std()
    gray = apply_post_process(rgb, PostProcessConfig(saturation=0.0))
    assert np.max(np.ptp(gray, axis=2)) == 0
    dof = apply_post_process(rgb, PostProcessConfig(dof_strength=1), focus_uv=(0.25, 0.5))
    np.testing.assert_array_equal(dof[56:72, 40:56], rgb[56:72, 40:56])
    assert dof[:, -12:, 0].std() < rgb[:, -12:, 0].std() / 2
    np.testing.assert_array_equal(rgb, pristine)
    with pytest.raises(ValueError, match="dof_strength"):
        PostProcessConfig(dof_strength=1.1)


def test_project_grade_round_trip_and_v1_defaults(tmp_path: Path, photo) -> None:
    path = tmp_path / "调色.ds3d.json"
    state = _project_state(photo[0], tmp_path / "输出")
    grade = PostProcessConfig(1.32, 0.95, 1.26, 0.38)
    state = replace(state, camera_config=replace(state.camera_config, post_process=grade))
    save_project(path, state)
    assert load_project(path) == state
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["version"] == 1
    assert data["camera_config"].pop("post_process") == {
        "exposure": 1.32, "contrast": 0.95, "saturation": 1.26, "dof_strength": 0.38,
        "closeup_sharpen": 0.0, "micro_filament": 0.0,
    }
    path.write_text(json.dumps(data), encoding="utf-8")
    assert load_project(path).camera_config.post_process.is_identity


def test_stereo_gpu_outputs_and_preview_grade(tmp_path: Path, photo) -> None:
    scene = prepare_volume_scene(VolumeSceneConfig(photo[0], use_gaia=False))
    grade = PostProcessConfig(exposure=1.17)
    camera = CameraExportConfig(duration_sec=1, fps=6, output_width=192)
    raw = render_single_preview_frame(scene, camera, 0.5, preview_width=192)
    graded = render_single_preview_frame(scene, replace(camera, post_process=grade), 0.5, preview_width=192)
    np.testing.assert_array_equal(graded, apply_post_process(raw, grade))

    cfg = StereoExportConfig(long_edge=192, wiggle_frames=7, focus_xy=(0.25, -0.18), post_process=grade)
    sbs = export_stereo_sbs(scene, cfg, tmp_path / "左右.png")
    cross = export_stereo_sbs(scene, cfg, tmp_path / "交叉.png", cross_eye=True)
    anaglyph = export_anaglyph(scene, cfg, tmp_path / "红蓝.png")
    with Image.open(sbs) as image:
        assert image.format == "PNG" and image.size == (384, 128)
        left, right = np.split(np.asarray(image), 2, axis=1)
    assert np.any(left != right)
    for eye in (left, right):
        assert np.all(eye[[0, -1], :, :].any(axis=2))
        assert np.all(eye[:, [0, -1], :].any(axis=2))
    with Image.open(cross) as image:
        np.testing.assert_array_equal(np.asarray(image), np.concatenate((right, left), axis=1))
    with Image.open(anaglyph) as image:
        assert image.format == "PNG" and image.size == (192, 128)
        np.testing.assert_array_equal(np.asarray(image)[..., 0], left[..., 0])
        np.testing.assert_array_equal(np.asarray(image)[..., 1:], right[..., 1:])

    for separation in (cfg.eye_separation, 0.0):
        wiggle = export_wiggle_gif(scene, replace(cfg, eye_separation=separation), tmp_path / f"摆动-{separation}.gif")
        with Image.open(wiggle) as image:
            assert image.format == "GIF" and image.size == (192, 128)
            assert image.n_frames == cfg.wiggle_frames and image.info["loop"] == 0
            first = np.asarray(image.convert("RGB"))
            image.seek(image.n_frames // 2)
            delta = np.abs(first.astype(float) - np.asarray(image.convert("RGB"))).mean()
            assert delta > 0.1 if separation else delta == 0


def test_batch_skips_failed_project_and_keeps_each_export(tmp_path: Path, photo) -> None:
    state = _project_state(photo[0], tmp_path / "输出")
    first = save_project(tmp_path / "first.ds3d.json", state)
    invalid = tmp_path / "invalid.ds3d.json"
    invalid.write_text("{}", encoding="utf-8")
    graded = replace(state, camera_config=replace(state.camera_config, post_process=PostProcessConfig(exposure=1.5)))
    last = save_project(tmp_path / "last.ds3d.json", graded)
    progress = []
    results = run_batch_projects([first, str(invalid), last], on_progress=lambda *update: progress.append(update))
    assert [result.status for result in results] == ["completed", "failed", "completed"]
    assert [result.project_path for result in results] == [first, invalid, last]
    assert results[1].error
    master_a, master_b = results[0].video_path, results[2].video_path
    assert master_a != master_b and master_a.is_file() and master_b.is_file()
    with Image.open(master_a.parent / "frame_000.png") as a, Image.open(master_b.parent / "frame_000.png") as b:
        assert np.asarray(b).mean() > np.asarray(a).mean() + 10
    assert [(i, stage) for i, _, _, stage, _ in progress if stage in ("completed", "failed")] == [
        (1, "completed"), (2, "failed"), (3, "completed"),
    ]


def test_batch_cancels_active_render_and_marks_remaining_jobs(tmp_path: Path, photo) -> None:
    state = _project_state(photo[0], tmp_path / "cancelled-output")
    first = save_project(tmp_path / "first.ds3d.json", state)
    second = save_project(tmp_path / "second.ds3d.json", state)
    cancel = Event()
    events = []

    def on_progress(index, total, path, stage, message):
        events.append((index, stage))
        if stage == "render":
            cancel.set()

    results = run_batch_projects([first, second], on_progress=on_progress, cancel_event=cancel)
    assert [item.status for item in results] == ["cancelled", "cancelled"]
    assert events[-3:] == [(1, "render"), (1, "cancelled"), (2, "cancelled")]
    assert not list(state.camera_config.out_dir.iterdir())


def test_offscreen_workbench_presets_snapshots_stereo_and_batch(tmp_path: Path, photo, monkeypatch) -> None:
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import QEventLoop, QTimer
    from PySide6.QtWidgets import QApplication, QFileDialog

    from deepspace3d.ui.workbench import DeepSpaceWorkbench

    source, rgb = photo
    path = save_project(tmp_path / "batch.ds3d.json", _project_state(source, tmp_path / "batch-outputs"))
    monkeypatch.setattr(QFileDialog, "getOpenFileNames", lambda *_: ([str(path)], ""))
    app = QApplication.instance() or QApplication([])
    window = DeepSpaceWorkbench()

    def wait_for_job() -> None:
        assert window._job is not None
        loop = QEventLoop()
        watchdog = QTimer()
        watchdog.setSingleShot(True)
        watchdog.timeout.connect(loop.quit)
        window._job.finished.connect(loop.quit)
        watchdog.start(15_000)
        loop.exec()
        assert window._job is None and "操作失败" not in window.statusBar().currentMessage()

    try:
        window.show()
        assert [window.control_tabs.tabText(i) for i in range(window.control_tabs.count())] == [
            "场景与深度", "运镜与调色", "导出与批量",
        ]
        window._source_loaded(source, rgb)
        window.use_gaia.setChecked(False)
        window.preset_combo.setCurrentIndex(window.preset_combo.findData("dark_dust"))
        window.apply_preset_button.click()
        assert window.depth_samples.currentData() == 18 and window.camera_mode.currentData() == "s_glide"
        window.build_button.click()
        wait_for_job()
        window._start_stroke(0.4, 0.6)
        window._finish_stroke()
        edits = window.local_edits
        window._pick_focus(-0.2, 0.1)
        window.control_tabs.setCurrentIndex(1)
        window.save_snapshot_a_button.click()
        window.undo_button.click()
        window.brush_radius.setValue(14)
        window.preset_combo.setCurrentIndex(window.preset_combo.findData("dual_cinema"))
        window.apply_preset_button.click()
        window.exposure.setValue(132)
        window.contrast.setValue(109)
        window.saturation.setValue(118)
        window.dof_strength.setValue(48)
        window._pick_focus_b(0.3, -0.15)
        grade = window._camera_config().post_process
        window.save_snapshot_b_button.click()
        wait_for_job()
        window.toggle_snapshot_button.click()
        assert window._job is None and window.depth_range.value() == 95
        assert window.local_edits == edits and not window.redo_button.isEnabled()
        defaults = PostProcessConfig(closeup_sharpen=0.35, micro_filament=0.28)
        assert window._camera_config().post_process == defaults
        window.toggle_snapshot_button.click()
        assert window._job is None
        assert window.local_edits == () and window.redo_button.isEnabled()
        assert window.brush_radius.value() == 14 and window.depth_range.value() == 88
        assert window._camera_config().post_process == grade == replace(
            defaults, exposure=1.32, contrast=1.09, saturation=1.18, dof_strength=0.48,
        )
        assert window._camera_config().focus_b_xy == (0.3, -0.15)
        window.toggle_snapshot_button.click()
        window.toggle_snapshot_button.click()
        assert window._job is None

        window.control_tabs.setCurrentIndex(2)
        window.add_batch_button.click()
        assert window.batch_list.count() == 1 and "等待" in window.batch_list.item(0).text()
        window.start_batch_button.click()
        wait_for_job()
        assert "已完成" in window.batch_list.item(0).text()
        window.control_tabs.setCurrentIndex(0)
        window.clear_source_button.click()
        assert window.sample_path is None and window.preview.image_rect().isNull()
        assert not window.toggle_snapshot_button.isEnabled() and not window.export_button.isEnabled()
        assert window.close()
    finally:
        if window._job is not None:
            window._job.wait()
        app.processEvents()
        window.close()
