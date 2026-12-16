"""V1.0-M2 layer import, cloud sculpting, and offscreen workbench tests."""

from dataclasses import replace
from pathlib import Path
import runpy
import sys

import cv2
import numpy as np
from PIL import Image
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from deepskycraft import LocalEdit, apply_local_edits_to_scene, render_auxiliary_view
from deepskycraft import pipeline, star_separation
from deepskycraft.pipeline import CameraExportConfig, VolumeSceneConfig, prepare_volume_scene, render_single_preview_frame


@pytest.fixture
def sample_layers(tmp_path):
    sample = tmp_path / "双层样本"
    sample.mkdir()
    h, w = 112, 160
    y, x = np.ogrid[:h, :w]
    glow = 54 * np.exp(-((x - 89 - 0.2 * (y - 56)) / 20)**2)
    dust = 36 * np.exp(-((x - 69) / 5)**2)
    starless = np.round(np.stack((78 + glow - dust, 67 + 0.6 * glow - dust, 83 + 0.4 * glow - dust), axis=-1))
    starless = starless.astype(np.uint8)
    y, x = np.ogrid[:h // 2, :w // 2]
    peak = 180 * np.exp(-((x - 58)**2 + (y - 32)**2) / 1.5)
    stars = np.repeat(np.round(peak).astype(np.uint8)[..., None], 3, axis=2)
    expanded = cv2.resize(stars.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    composite = np.round(np.clip(starless + expanded, 0, 255)).astype(np.uint8)
    for name, rgb in (("composite", composite), ("starless", starless), ("stars", stars)):
        Image.fromarray(rgb).save(sample / f"{name}.png")
    return sample, starless, stars


def _unexpected(*args, **kwargs):
    pytest.fail("Unexpected image, astrometry, star separation, or sprite work")


@pytest.mark.parametrize("use_starless,use_stars", [(True, True), (True, False), (False, True)])
def test_supplied_layers_bypass_builtin_removal(sample_layers, monkeypatch, use_starless, use_stars):
    sample, starless, stars = sample_layers
    monkeypatch.setattr(star_separation, "_saturated_cores", _unexpected)
    monkeypatch.setattr(star_separation, "_remove_cores", _unexpected)
    monkeypatch.setattr(star_separation, "find_starnet_cli", _unexpected)
    detect = star_separation._detect_peaks
    detected_layers = []

    def detect_peaks(rgb):
        detected_layers.append(rgb)
        return detect(rgb)

    monkeypatch.setattr(star_separation, "_detect_peaks", detect_peaks)
    scene = prepare_volume_scene(VolumeSceneConfig(
        sample / "composite.png",
        starless_path=sample / "starless.png" if use_starless else None,
        stars_path=sample / "stars.png" if use_stars else None,
        use_gaia=False, prefer_starnet=True,
    ))
    assert len(detected_layers) == 1
    if use_stars:
        h, w = starless.shape[:2]
        resized = cv2.resize(stars.astype(np.float32) / 255.0, (w, h), interpolation=cv2.INTER_LINEAR)
        np.testing.assert_array_equal(detected_layers[0], resized)
    if use_starless:
        np.testing.assert_array_equal(scene.starless_working, starless.astype(np.float32) / 255.0)
    assert scene.stars.count > 0 and scene.sprite_count > 0


def test_cloud_only_rebuild_and_auxiliary_views(sample_layers, monkeypatch):
    sample, starless, _ = sample_layers
    cfg = VolumeSceneConfig(sample, use_gaia=False)
    scene = prepare_volume_scene(cfg)
    h, w = starless.shape[:2]
    row, col = 56, 81
    edit = LocalEdit((col + 0.5) / w, (row + 0.5) / h, 0.14, depth_delta=-0.16, thickness_delta=0.15)
    full_build = prepare_volume_scene(replace(cfg, local_edits=(edit,)))
    for name in (
        "load_image_rgb_float32", "solve_image_wcs", "query_gaia_dr3_cone",
        "query_hipparcos_cone", "separate_stars_and_nebula", "extract_star_sprite_atlas",
    ):
        monkeypatch.setattr(pipeline, name, _unexpected)

    edited = apply_local_edits_to_scene(scene, [edit])
    assert edited.volume is not scene.volume
    assert edited.stars is scene.stars and edited.sprites is scene.sprites
    assert edited.starless_working is scene.starless_working and edited.star_peak_xy is scene.star_peak_xy
    assert edited.volume.underlay_rgb is scene.volume.underlay_rgb
    assert edited.volume.main_depth[row, col] < scene.volume.main_depth[row, col] - 0.025
    assert edited.volume.main_thickness[row, col] > scene.volume.main_thickness[row, col] + 0.025
    for field in ("main_depth", "main_thickness", "front_depth", "front_thickness"):
        np.testing.assert_array_equal(getattr(edited.volume, field), getattr(full_build.volume, field))
    restored = apply_local_edits_to_scene(edited, ())
    np.testing.assert_array_equal(restored.volume.main_depth, scene.volume.main_depth)
    np.testing.assert_array_equal(restored.volume.main_thickness, scene.volume.main_thickness)

    cam = CameraExportConfig(duration_sec=1, fps=5, output_width=160)
    for t in (0.0, 0.5):
        frame = render_single_preview_frame(edited, cam, t, preview_width=w)
        assert frame.shape == (h, w, 3) and np.isfinite(frame).all() and np.any(frame)

    depth = render_auxiliary_view(edited, "depth")
    dust = render_auxiliary_view(edited, "dust")
    for view in (depth, dust):
        assert view.shape == (h, w, 3) and view.dtype == np.uint8 and np.ptp(view) > 0
    assert not np.array_equal(depth, render_auxiliary_view(scene, "depth"))
    np.testing.assert_array_equal(dust, render_auxiliary_view(scene, "dust"))
    for plane in (edited.volume.depth_map, edited.volume.dust_mask):
        assert plane.shape == (h, w) and plane.dtype == np.float32 and np.isfinite(plane).all()
    with pytest.raises(ValueError, match="Unknown auxiliary view"):
        render_auxiliary_view(edited, "invalid")


def test_reflection_edits_reanchor_stars_from_original_measurements(sample_layers, monkeypatch):
    sample, _, _ = sample_layers
    cfg = VolumeSceneConfig(sample, use_gaia=False, target_type="reflection")
    edit = LocalEdit(0.73, 0.57, 0.18, depth_delta=0.25)
    original = prepare_volume_scene(cfg)
    rebuilt = prepare_volume_scene(replace(cfg, cavity_mode=True, local_edits=(edit,)))
    assert original.sprite_count > 0
    assert not np.array_equal(original.stars.positions, rebuilt.stars.positions)
    monkeypatch.setattr(pipeline, "separate_stars_and_nebula", _unexpected)
    monkeypatch.setattr(pipeline, "extract_star_sprite_atlas", _unexpected)
    current = original
    for _ in range(2):
        for edits, cavity, expected in (((edit,), True, rebuilt), ((), False, original)):
            current = apply_local_edits_to_scene(current, edits, cavity_mode=cavity)
            np.testing.assert_array_equal(current.stars.positions, expected.stars.positions)
            np.testing.assert_array_equal(current.stars.radii, expected.stars.radii)
            np.testing.assert_array_equal(current.sprites.positions, expected.sprites.positions)
            np.testing.assert_array_equal(current.sprites.half_sizes, expected.sprites.half_sizes)
            assert current.sprites.atlas_rgb is original.sprites.atlas_rgb


def test_static_and_live_preview_cap_portrait_long_edge(sample_layers, monkeypatch):
    from contextlib import contextmanager
    from types import SimpleNamespace

    scene = prepare_volume_scene(VolumeSceneConfig(sample_layers[0], use_gaia=False))
    camera = CameraExportConfig(duration_sec=1, fps=5, output_width=1920, aspect_preset="custom:1:100")

    @contextmanager
    def renderer(scene, stars, width, height, **kwargs):
        assert (width, height) == (10, 960)
        yield SimpleNamespace(render_frame=lambda *args: np.zeros((height, width, 3), np.uint8)), None

    monkeypatch.setattr(pipeline, "preview_renderer", renderer)
    still = render_single_preview_frame(scene, camera, 0.5)
    frames, _ = pipeline.render_preview_sequence(scene, camera, preview_width=960, max_frames=2)
    assert still.shape == frames[0].shape == (960, 10, 3)


def test_offscreen_workbench_layers_and_auxiliary_views(sample_layers, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import QEventLoop, QMimeData, QPoint, QPointF, Qt, QTimer, QUrl
    from PySide6.QtGui import QDragEnterEvent, QDropEvent, QImage
    from PySide6.QtWidgets import QApplication, QFileDialog, QPushButton
    from deepskycraft.ui.workbench import DeepSkyCraftWorkbench

    sample, _, _ = sample_layers
    app = QApplication.instance() or QApplication([])
    window = DeepSkyCraftWorkbench()
    window.show()
    app.processEvents()
    left = Qt.MouseButton.LeftButton

    def wait_for_job():
        job = window._job
        if job is not None:
            loop, timer = QEventLoop(), QTimer()
            timer.setSingleShot(True)
            timer.timeout.connect(loop.quit)
            job.finished.connect(loop.quit)
            if not job.wait(0):
                timer.start(20_000)
                loop.exec()
            app.processEvents()
        assert window._job is None, window.statusBar().currentMessage()
        assert "失败" not in window.statusBar().currentMessage()

    def drop(path):
        mime = QMimeData()
        mime.setUrls([QUrl.fromLocalFile(str(path))])
        pos = QPoint(30, 50)
        drag = QDragEnterEvent(pos, Qt.DropAction.CopyAction, mime, left, Qt.KeyboardModifier.NoModifier)
        event = QDropEvent(QPointF(pos), Qt.DropAction.CopyAction, mime, left, Qt.KeyboardModifier.NoModifier)
        QApplication.sendEvent(window, drag)
        QApplication.sendEvent(window, event)
        assert drag.isAccepted() and event.isAccepted()
        wait_for_job()

    def preview_rgb():
        image = window.preview._image.toImage().convertToFormat(QImage.Format.Format_RGB888)
        return np.frombuffer(image.constBits(), dtype=np.uint8).reshape(image.height(), image.bytesPerLine())[
            :, :image.width() * 3
        ].reshape(image.height(), image.width(), 3).copy()

    try:
        drop(sample / "composite.png")
        assert window.sample_path == sample / "composite.png" and window.starless_path is None
        drop(sample)
        assert window.sample_path == sample
        assert window.starless_path == sample / "starless.png" and window.stars_path == sample / "stars.png"
        window._layer_clear_buttons["starless"].click()
        assert window._scene_config().starless_path is None and not window._scene_config().discover_sample_layers
        monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *args: (str(sample / "starless.png"), ""))
        picker = next(button for button in window.input_group.findChildren(QPushButton) if button.text() == "无星图…")
        picker.click()
        assert window._scene_config().starless_path == sample / "starless.png"
        assert window._scene_config().stars_path == sample / "stars.png"
        window.use_gaia.setChecked(False)
        window.build_button.click()
        wait_for_job()
        base = window.scene
        assert base is not None and base.sprite_count > 0
        window.view_selector.setCurrentText("暗尘埃掩膜")
        np.testing.assert_array_equal(preview_rgb(), render_auxiliary_view(base, "dust"))
        window.view_selector.setCurrentText("深度图")
        original_depth = preview_rgb()
        np.testing.assert_array_equal(original_depth, render_auxiliary_view(base, "depth"))
        window.view_selector.setCurrentText("厚度图")
        np.testing.assert_array_equal(preview_rgb(), render_auxiliary_view(base, "thickness"))
        window.view_selector.setCurrentText("星云预览")
        assert window.preview._pose is None and window.export_button.isEnabled()
        np.testing.assert_array_equal(preview_rgb(), base.reference_preview)
    finally:
        if window._job is not None:
            window._job.wait()
            app.processEvents()
        window.close()
        app.processEvents()


@pytest.mark.parametrize("linked", [False, True])
def test_launch_ui_script_opens_workbench(monkeypatch, tmp_path, linked):
    sample = tmp_path / "nebula.jpg"
    if linked:
        Image.new("RGB", (128, 96), (24, 12, 36)).save(sample)
    monkeypatch.setenv("DEEPSKYCRAFT_WORKBENCH_CACHE", str(tmp_path / "cache"))
    args = ["--sample", str(sample), "--out-dir", str(tmp_path)] if linked else []
    monkeypatch.setattr(sys, "argv", ["launch_ui.py", *args])
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import QEventLoop, QTimer
    from PySide6.QtWidgets import QApplication
    from deepskycraft.ui import workbench

    app = QApplication.instance() or QApplication([])
    # This process also owns the Qt event loop of subsequent workbench tests.
    loop = QEventLoop()
    monkeypatch.setattr(app, "exec", loop.exec)
    monkeypatch.setattr(workbench, "QApplication", lambda _: app)
    opened = []
    screens = []

    def close_window():
        for window in app.topLevelWidgets():
            assert not isinstance(window, workbench.Opening)
            if isinstance(window, workbench.DeepSkyCraftWorkbench) and window.isVisible():
                assert window.opening.window() is window
                if linked:
                    assert window.opening.capture is None
                if linked and window._job is not None:
                    QTimer.singleShot(20, close_window)
                    return
                screens.append(window.screens.currentWidget() is window.home)
                opened.append((window.view_selector.currentText(), window._output_dir, window.sample_path))
                window.close()
        loop.quit()

    QTimer.singleShot(0, close_window)
    with pytest.raises(SystemExit) as stopped:
        runpy.run_path(str(ROOT / "scripts" / "launch_ui.py"), run_name="__main__")
    assert stopped.value.code == 0 and [name for name, _, _ in opened] == ["星云预览"]
    assert screens == [not linked]
    assert opened[0][2] == (sample if linked else None)
    if linked:
        assert opened[0][1] == tmp_path
