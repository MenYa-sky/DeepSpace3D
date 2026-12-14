"""Round trips through desktop controls that display approximate project values."""

from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image
import pytest

from deepskycraft.pipeline import CameraExportConfig, VolumeSceneConfig
from deepskycraft.project_io import ProjectState, autosave_path, load_project, save_project


@pytest.fixture
def window(tmp_path, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from deepskycraft.ui.workbench import DeepSkyCraftWorkbench

    app = QApplication.instance() or QApplication([])
    # A test runner can put tmp_path in .cache, where durable presets are disallowed.
    with TemporaryDirectory(dir=Path(__file__).resolve().parents[1], prefix=".test-motion-") as folder:
        w = DeepSkyCraftWorkbench(cache_root=tmp_path / "cache", preset_path=Path(folder) / "presets.json")
        try:
            yield w
        finally:
            w.close()
            app.processEvents()


def open_project(window, folder, camera, target="reflection"):
    source = folder / "M45.png"
    Image.new("RGB", (40, 30), "navy").save(source)
    config = VolumeSceneConfig(source, use_gaia=False, target_type=target)
    project = save_project(folder / "input.ds3d.json", ProjectState(config, camera))
    window._project_loaded(project, (load_project(project), window._read_source_preview(source)[0]))


@pytest.mark.parametrize(("dolly", "angle"), [(0.0, 5.4), (0.34256, 16.125)])
def test_preserves_motion_until_that_slider_changes(window, tmp_path, monkeypatch, dolly, angle):
    from PySide6.QtWidgets import QFileDialog

    camera = CameraExportConfig(camera_mode="elliptical", dolly_fraction=dolly, orbit_deg=angle)
    open_project(window, tmp_path, camera)
    assert window.dolly.value() == round(dolly * 100)
    assert window.orbit.value() == round(angle)
    assert window.orbit_value.text() == f"{angle:g}°"
    saved = tmp_path / "saved.ds3d.json"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *_: (str(saved), ""))
    window._save_project()
    assert load_project(saved).camera_config == camera
    window._select_camera_mode("starship_voyage")
    window._select_camera_mode("elliptical")
    window.dolly.setValue(42)
    assert window._camera_config() == replace(camera, dolly_fraction=0.42)
    window.orbit.setValue(11)
    assert window._camera_config() == replace(camera, dolly_fraction=0.42, orbit_deg=11)


def test_reveal_travel_is_independent_of_the_standard_slider(window, tmp_path):
    camera = CameraExportConfig(camera_mode="cloud_volume", dolly_fraction=.39256, orbit_deg=19.)
    open_project(window, tmp_path, camera)
    window._select_camera_mode("cloud_reveal")
    assert (window.dolly.maximum(), window.dolly.value(), window.orbit.value()) == (100, 57, 27)
    window.dolly.setValue(86)
    window._select_camera_mode("cloud_volume")
    assert window.dolly.maximum() == 60 and window._camera_config() == camera
    window._select_camera_mode("cloud_reveal")
    assert window.dolly.value() == 86 and window._camera_config().dolly_fraction == .86
    deep = replace(camera, camera_mode="cloud_reveal", dolly_fraction=.9132, orbit_deg=35.)
    window._restore_camera_settings(deep)
    assert window.dolly.value() == 91 and window._camera_config() == deep
    window._select_camera_mode("cloud_immersion")
    assert window._camera_config() == replace(deep, camera_mode="cloud_immersion")
    window._select_camera_mode("cloud_reveal")
    assert window._camera_config() == deep


@pytest.mark.parametrize(("target", "angle"), [("galaxy", 45), ("auto", 32)])
def test_starship_auto_survives_snapshot_and_mode_changes(window, tmp_path, target, angle):
    camera = CameraExportConfig(camera_mode="starship_voyage", duration_sec=25)
    open_project(window, tmp_path, camera, target)
    assert window._camera_config() == camera
    assert (window.orbit.minimum(), window.orbit.maximum(), window.orbit.value()) == (15, 60, angle)
    assert window.orbit_value.text() == f"自动 {angle}°"
    window._save_snapshot("A")
    window.orbit.setValue(54)
    window._save_snapshot("B")
    window._toggle_snapshot()
    window._select_camera_mode("elliptical")
    window._select_camera_mode("starship_voyage")
    assert window._camera_config() == camera
    window._toggle_snapshot()
    assert window._camera_config() == replace(camera, orbit_deg=54)
    other = CameraExportConfig(camera_mode="push_in", duration_sec=6)
    open_project(window, tmp_path, other)
    assert window._camera_config() == other


def test_named_reconstruction_preserves_cavity_and_loads_old_presets(window, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QInputDialog

    camera = CameraExportConfig(camera_mode="starship_voyage", orbit_deg=44.5)
    open_project(window, tmp_path, camera)
    monkeypatch.setattr(QInputDialog, "getText", lambda *_: ("test", True))
    window.cavity_mode.setChecked(True)
    window._save_named("reconstruction")
    window.cavity_mode.setChecked(False)
    window.orbit.setValue(25)
    window._apply_named("reconstruction")
    assert window._scene_config().cavity_mode
    assert window._camera_config() == camera
    path = window._presets.path
    data = json.loads(path.read_text(encoding="utf-8"))
    del data["reconstruction"]["test"]["scene"]["cavity_mode"]
    path.write_text(json.dumps(data), encoding="utf-8")
    for current in (False, True):
        window.cavity_mode.setChecked(current)
        window.orbit.setValue(25)
        window._apply_named("reconstruction")
        assert window._scene_config().cavity_mode == current
        assert window._camera_config() == camera


def test_clean_cache_before_restoring_autosaved_camera(window, tmp_path):
    from PySide6.QtWidgets import QApplication

    source = tmp_path / "M31.png"
    Image.new("RGB", (40, 30), "navy").save(source)
    camera = CameraExportConfig(camera_mode="starship_voyage")
    state = ProjectState(VolumeSceneConfig(source, use_gaia=False), camera)
    save_project(autosave_path(window._cache_root), state)
    window._refresh_recovery()
    assert window.sample_path is None and not window.restore_session_button.isHidden()
    window.clean_cache_button.click()
    assert window._job.wait(5000)
    QApplication.processEvents()
    assert not window.restore_session_button.isHidden()
    window.restore_session_button.click()
    assert window._job.wait(5000)
    QApplication.processEvents()
    assert window.sample_path == source and window._camera_config() == camera
    assert window.orbit.value() == 45
