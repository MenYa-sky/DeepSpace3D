"""M10 hardware advice, durable serial queues, channel composition and camera cruises."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys
from threading import Event

import cv2
import numpy as np
import pytest
from astropy.io import fits
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from deepskycraft import batch_queue as batch, hardware
from deepskycraft.camera_paths import build_camera_template, pose_stays_within_frustum, resolve_focus_points
from deepskycraft.channel_compose import compose_channels, save_composite
from deepskycraft.contracts import default_camera_z
from deepskycraft.pipeline import (
    CameraExportConfig, VolumeSceneConfig, build_camera_path_for_scene, export_scene_video,
    prepare_volume_scene, render_camera_route,
)
from deepskycraft.project_io import ProjectState, _read_payload, load_project, save_project


@pytest.mark.parametrize("memory,ram,width,preview,layers", [
    (12, 32, 3840, 640, 16), (8, 16, 3840, 640, 16), (8, 8, 2560, 512, 16),
    (6, 16, 2560, 512, 16), (4, 16, 1920, 512, 16), (3, 16, 1920, 384, 12),
    (None, None, 1920, 384, 12),
])
def test_hardware_profiles(monkeypatch, memory, ram, width, preview, layers):
    info = {"device": "NVIDIA Test GPU", "vendor": "nvidia"} if memory else {"device": "Integrated GPU"}
    monkeypatch.setattr(hardware, "_adapter_info", lambda: info)
    monkeypatch.setattr(hardware, "_system_memory", lambda: ram)

    def nvidia(*args, **kwargs):
        assert kwargs["timeout"] <= 2 and memory
        return subprocess.CompletedProcess(args, 0, f"Other GPU, 2048\nNVIDIA Test GPU, {memory * 1024}\n")

    monkeypatch.setattr(subprocess, "run", nvidia)
    profile = hardware.detect_hardware_profile()
    assert (profile.gpu_name, profile.vram_gb, profile.ram_gb) == (info["device"], memory, ram)
    assert profile.cpu_cores >= 1
    assert hardware.recommend_settings(profile) == hardware.HardwareRecommendation("hd_cloud", layers, width, preview)


def test_missing_gpu_tools(monkeypatch):
    import wgpu

    def unavailable(*args, **kwargs):
        raise OSError("unavailable")

    monkeypatch.setattr(wgpu.gpu, "request_adapter_sync", unavailable)
    monkeypatch.setattr(subprocess, "run", unavailable)
    profile = hardware.detect_hardware_profile()
    assert profile.gpu_name is profile.vram_gb is None
    assert profile.ram_gb is None or profile.ram_gb > 0


@pytest.fixture
def channels(tmp_path):
    y, x = np.mgrid[:48, :64]
    background = 0.08 + 0.001 * (x % 9)
    paths = {}
    for index, key in enumerate(("R", "G", "B")):
        plane = background + index * 0.05
        plane[12:20, 8 + 16 * index:16 + 16 * index] += 0.42
        path = tmp_path / (key + (".fits" if key == "G" else ".png" if key == "R" else ".tiff"))
        if key == "G":
            fits.writeto(path, plane.astype(np.float32))
        else:
            Image.fromarray(np.rint(plane * 65535).astype(np.uint16)).save(path)
        paths[key] = path
    return paths


def test_color_composition_and_depth(tmp_path, channels):
    rgb = compose_channels("LRGB", channels)
    assert rgb.shape == (48, 64, 3) and rgb.dtype == np.float32
    assert 0 <= rgb.min() < rgb.max() <= 1
    np.testing.assert_allclose(rgb[2, :, 0], rgb[2, :, 1], atol=0.0001)
    # Preserve differences below a single 8-bit code in the 16-bit red input.
    assert 0.0008 < rgb[2, 1, 0] - rgb[2, 0, 0] < 0.0012
    sho_paths = dict(zip(("SII", "Ha", "OIII"), channels.values()))
    sho = compose_channels("SHO", sho_paths)
    for i in range(3):
        assert sho[15, 10 + 16*i].argmax() == i
    assert rgb[15, 26, 1] > sho[15, 26, 1] > sho[15, 26, 0] + 0.2
    np.testing.assert_allclose(sho[2], rgb[2], atol=0.0001)

    light = tmp_path / "亮度.jpg"
    Image.fromarray(np.full((48, 64), 150, np.uint8)).save(light)
    for mode, inputs, base in (("LRGB", channels, rgb), ("SHO", sho_paths, sho)):
        lit = compose_channels(mode, dict(inputs, L=light))
        assert lit[2].mean() > base[2].mean() + 0.2
        assert lit[15, 10, 0] > lit[15, 10, 2]
    path = save_composite(tmp_path / "合成.png", rgb)
    actual = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_UNCHANGED)
    assert actual.dtype == np.uint16
    np.testing.assert_allclose(actual[..., ::-1] / 65535, rgb, atol=1 / 65535)
    with pytest.raises(FileExistsError):
        save_composite(path, rgb)


def test_channel_errors(tmp_path, channels):
    with pytest.raises(ValueError, match="缺少.*B"):
        compose_channels("LRGB", {"R": channels["R"], "G": channels["G"]})
    short = tmp_path / "偏小.png"
    Image.fromarray(np.zeros((32, 32), np.uint8)).save(short)
    with pytest.raises(ValueError, match="L 通道尺寸不一致.*32×32.*64×48"):
        compose_channels("LRGB", dict(channels, L=short))


def fake_batch(monkeypatch, export):
    monkeypatch.setattr(batch, "prepare_volume_scene", lambda *a, **kw: object())
    monkeypatch.setattr(batch, "_check_video_output_dir", lambda *a: None)
    monkeypatch.setattr(batch, "export_scene_video", export)


@pytest.mark.parametrize("cancel_at_frame", [False, True])
def test_batch_pause_at_frame_and_interrupt(tmp_path, monkeypatch, cancel_at_frame):
    pause, cancel, at_frame, after_frame = (Event() for _ in range(4))
    path = save_project(tmp_path / "星云.dscraft", ProjectState(
        VolumeSceneConfig(tmp_path / "test.png"), CameraExportConfig(out_dir=tmp_path / "out")))
    checkpoint = tmp_path / "batch" / "queue_state.json"

    def export(scene, camera, on_progress):
        on_progress(1, 3, "render")
        after_frame.set()
        return {"video_path": camera.out_dir / "test.mp4"}

    def progress(i, total, project, stage, message):
        if stage == "render":
            pause.set()
            at_frame.set()

    fake_batch(monkeypatch, export)
    with ThreadPoolExecutor(1) as worker:
        job = worker.submit(batch.run_batch_projects, [path], on_progress=progress, cancel_event=cancel,
                            pause_event=pause, state_path=checkpoint)
        try:
            assert at_frame.wait(3)
            assert batch.load_batch_state(checkpoint)[0].status == "pending"
            assert not after_frame.wait(0.12)
            if cancel_at_frame:
                cancel.set()
            else:
                pause.clear()
            result = job.result(timeout=3)
        finally:
            cancel.set()
            pause.clear()
    assert after_frame.is_set() != cancel_at_frame
    assert result[0].status == ("cancelled" if cancel_at_frame else "completed")
    assert batch.load_batch_state(checkpoint) == result


def test_queue_retries_and_resume(tmp_path, monkeypatch):
    checkpoint = tmp_path / "queue.json"
    state = ProjectState(VolumeSceneConfig(Path("source.png")), CameraExportConfig(out_dir=tmp_path / "out"))
    paths = [save_project(tmp_path / f"{name}.dscraft", state) for name in ("a", "b", "c", "d")]
    attempts = []

    def export(scene, config, on_progress):
        attempts.append(config.out_dir.name)
        if attempts == ["b"]:
            raise OSError("encoder failed")
        return {"video_path": config.out_dir / "v.mp4"}

    fake_batch(monkeypatch, export)
    batch.save_batch_state([batch.BatchJobResult(path, status) for path, status in
                           zip(paths, ("completed", "failed", "cancelled", "pending"))], checkpoint)
    result = batch.run_batch_projects(state_path=checkpoint, retry_failed=True)
    assert attempts == ["b", "c"] and result[1].error == "encoder failed"
    assert [job.status for job in result] == ["completed", "failed", "completed", "pending"]
    assert batch.load_batch_state(checkpoint) == result
    retried = batch.run_batch_projects(paths, state_path=checkpoint, retry_failed=True)
    assert attempts == ["b", "c", "b"] and retried[1].status == "completed"
    resumed = batch.run_batch_projects(state_path=checkpoint, skip_completed=True)
    assert attempts == ["b", "c", "b", "d"]
    assert all(job.status == "completed" for job in resumed)
    assert resumed[:3] == retried[:3]


POINTS = ((-0.28, 0.16), (0.25, -0.1), (-0.15, -0.24), (0.32, 0.19))


@pytest.mark.parametrize("n", [3, 4, 6])
def test_cruise_order_holds_and_frustum(n):
    points = (POINTS + ((-0.33, 0.0), (0.03, 0.2)))[:n]
    intervals = 32 * (2*n + 1)
    path = build_camera_template("multi_focus", focus_points=points, num_frames=intervals+1)
    assert path.poses[0] == path.poses[-1]
    assert all(pose_stays_within_frustum(p, 1.5, (-1.5975, -1.065, 0), (1.5975, 1.065, 0), 0.02)
               for p in path.poses)
    for i, point in enumerate(points):
        start = 32 * (2*i + 1)
        dwell = path.poses[start:start+33]
        for pose in dwell:
            np.testing.assert_allclose(pose.target[:2], point, atol=0.06)
        xy = np.asarray([pose.eye[:2] for pose in dwell])
        velocity = np.diff(xy, axis=0)
        speed = np.linalg.norm(velocity, axis=1)
        assert 0 < speed.max() < 0.002
        assert np.max(np.linalg.norm(np.diff(velocity, axis=0), axis=1)) < 0.0002
        # A curved pass can turn once in X; repeated reversals indicate jitter.
        dx = velocity[:, 0]
        directions = np.sign(dx[abs(dx) > 1e-8])
        assert np.count_nonzero(np.diff(directions)) <= 1


def test_focus_defaults_and_project(tmp_path):
    camera = CameraExportConfig(camera_mode="multi_focus", focus_points=POINTS)
    state = ProjectState(VolumeSceneConfig(Path("image.png")), camera)
    path = save_project(tmp_path / "巡航.dscraft", state)
    assert load_project(path) == state
    data = _read_payload(path)
    path = path.with_suffix(".ds3d.json")
    del data["camera_config"]["focus_points"]
    data["camera_config"]["camera_mode"] = "elliptical"
    path.write_text(json.dumps(data), encoding="utf8")
    assert load_project(path).camera_config.focus_points == ()
    a, b = POINTS[:2]
    assert resolve_focus_points((), a, b, 1.5) == (a, b)
    assert resolve_focus_points((b,), a, b, 1.5) == (b, a)
    with pytest.raises(ValueError, match="最多"):
        replace(camera, focus_points=POINTS*2)
    with pytest.raises(ValueError):
        replace(camera, focus_points=((0, np.nan),))


@pytest.mark.parametrize("n", [3, 4])
def test_gpu_cruise_returns_home_without_black_borders(tmp_path, channels, n):
    source = save_composite(tmp_path / "photo.png", compose_channels("LRGB", channels))
    scene = prepare_volume_scene(VolumeSceneConfig(source, use_gaia=False))
    camera = CameraExportConfig(camera_mode="multi_focus", focus_points=POINTS[:n], out_dir=tmp_path/"out",
                                fps=15, duration_sec=3, output_width=96, aspect_preset="16:9")
    path, _ = build_camera_path_for_scene(scene, camera)
    assert all(pose_stays_within_frustum(p, 96/54, scene.volume.bounds_min, scene.volume.bounds_max,
                                         0.02, ray_aligned_home_z=default_camera_z(scene.volume.fov_y_deg))
               for p in path.poses)
    route = render_camera_route(scene, camera, scene.reference_preview)
    assert np.any(route != scene.reference_preview)
    assert not np.array_equal(route, render_camera_route(scene, replace(camera, focus_points=POINTS[:n][::-1]),
                                                         scene.reference_preview))
    metrics = export_scene_video(scene, camera)
    assert metrics["loop_mae"] == 0.0 and metrics["max_black_pixels_per_frame"] == 0


@pytest.fixture
def workbench(tmp_path, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from deepskycraft.ui import workbench as ui

    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(ui, "detect_hardware_profile", lambda: hardware.HardwareProfile("集成显卡", None, 8, 4))
    window = ui.DeepSkyCraftWorkbench(cache_root=tmp_path / "cache")
    window._set_output_dir(tmp_path / "output")
    window.show()
    try:
        yield window
    finally:
        if window._job is not None:
            window._cancel_batch()
            window._job.wait(5000)
        app.processEvents()
        window.close()


def wait_job(window):
    from PySide6.QtCore import QEventLoop, QTimer
    loop = QEventLoop()
    timeout = QTimer()
    timeout.setSingleShot(True)
    timeout.timeout.connect(loop.quit)
    window._job.finished.connect(loop.quit)
    timeout.start(10_000)
    loop.exec()
    assert window._job is None, window.statusBar().currentMessage()


def test_workbench_recommendation_and_export(workbench, monkeypatch):
    from deepskycraft.ui import workbench as ui
    w = workbench
    ui._select_data(w.output_width, 3840)
    w.control_tabs.setCurrentIndex(3)
    assert "集成显卡" in w.hardware_summary.text() and w.export_hint.isVisible()
    assert w._camera_config().output_width == 3840
    exported = []
    monkeypatch.setattr(ui, "export_scene_video", lambda scene, camera, **kwargs: exported.append(camera.output_width))
    monkeypatch.setattr(w, "_start_job", lambda operation, receive, label, **kwargs: operation())
    w.scene = object()
    w._request_export()
    w.scene = None
    assert exported == [3840]
    w.apply_hardware_button.click()
    assert w.output_width.currentData() == 1920 and w.preview_width.currentData() == 384
    assert w.export_hint.isHidden() and w.depth_samples.currentData() == 12


def test_workbench_compose_and_manage_canvas_points(workbench, channels, monkeypatch):
    from PySide6.QtCore import QPointF, Qt, QTimer
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication, QDialogButtonBox, QFileDialog, QPushButton

    w = workbench
    paths = iter(channels.values())
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *args: (str(next(paths)), ""))

    def fill_dialog():
        dialog = QApplication.activeModalWidget()
        for button in dialog.findChildren(QPushButton):
            if button.isVisible() and button.text() == "选择文件…" and dialog.layout().labelForField(button).text() != "L（可选）":
                button.click()
        dialog.findChild(QDialogButtonBox).button(QDialogButtonBox.StandardButton.Ok).click()

    QTimer.singleShot(0, fill_dialog)
    w.compose_button.click()
    wait_job(w)
    assert w.sample_path.is_file() and w.build_button.isEnabled()
    w.control_tabs.setCurrentIndex(1)
    w.camera_mode.setCurrentIndex(w.camera_mode.findData("multi_focus"))
    assert w.point_panel.isVisible()
    rect = w.preview.image_rect()
    for fraction in (0.32, 0.49, 0.65):
        pos = QPointF(rect.left() + fraction*rect.width(), rect.center().y())
        QTest.mouseClick(w.preview, Qt.MouseButton.LeftButton, pos=pos.toPoint())
    points = w._camera_config().focus_points
    assert len(points) == w.point_list.count() == 3 and w.preview.focus_points == points
    canvas = w.preview.grab().toImage()
    w.preview.show_guides = False
    plain = w.preview.grab().toImage()
    w.preview.show_guides = True
    # The marker and its label alter the vicinity of each projected point.
    for point in points:
        marker = w.preview._marker_position(rect, point).toPoint()
        assert canvas.copy(marker.x()-18, marker.y()-24, 45, 43) != plain.copy(marker.x()-18, marker.y()-24, 45, 43)
    buttons = {b.text(): b for b in w.point_panel.findChildren(QPushButton)}
    buttons["上移"].click()
    assert w.preview.focus_points == (points[0], points[2], points[1])
    buttons["下移"].click()
    assert w.preview.focus_points == points
    buttons["删除选中"].click()
    assert w.preview.focus_points == points[:2]
    buttons["清空"].click()
    assert w.preview.focus_points == () and w.point_list.count() == 0


def test_workbench_batch_pause_retry_and_recovery(workbench, tmp_path, monkeypatch):
    w = workbench
    w.control_tabs.setCurrentIndex(3)
    w.export_modes.group.button(2).click()
    state = ProjectState(VolumeSceneConfig(Path("input.png")), CameraExportConfig(out_dir=tmp_path / "renders"))
    good = save_project(tmp_path / "good.dscraft", state)
    bad = tmp_path / "bad.dscraft"
    entered, release = Event(), Event()
    calls = []

    def export(scene, cfg, on_progress):
        calls.append(cfg.out_dir.name)
        entered.set()
        assert release.wait(4)
        on_progress(1, 3, "render")
        return {"video_path": cfg.out_dir / "master.mp4"}

    fake_batch(monkeypatch, export)
    w._add_batch_projects([good, bad])
    w.start_batch_button.click()
    try:
        assert entered.wait(3)
        w.pause_batch_button.click()
        release.set()
        assert w.pause_batch_button.text() == "继续" and w._batch_pause_event.is_set()
        assert w.cancel_batch_button.isEnabled() and not w.retry_batch_button.isEnabled()
        w.pause_batch_button.click()
        wait_job(w)
    finally:
        release.set()
    assert w.retry_batch_button.isEnabled() and "失败" in w.batch_list.item(1).text()
    save_project(bad, state)
    w.retry_batch_button.click()
    wait_job(w)
    assert calls == ["good", "bad"] and not w.retry_batch_button.isEnabled()
    w.clear_batch_button.click()
    w.resume_batch_button.click()
    assert w.batch_list.count() == 2 and all("已完成" in w.batch_list.item(i).text() for i in range(2))
    assert w._job is None and calls == ["good", "bad"]
