"""M9 workflows through the project, renderer, preset store and offscreen workbench."""

from dataclasses import replace
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from deepskycraft import pipeline
from deepskycraft.astro_catalog import resolve_target_hint
from deepskycraft.camera_paths import pose_stays_within_frustum
from deepskycraft.contracts import default_camera_z
from deepskycraft.cache_manager import cache_usage, clean_reproducible_cache
from deepskycraft.nebula_depth import LocalEdit
from deepskycraft.pipeline import (
    build_camera_path_for_scene,
    CameraExportConfig, VolumeSceneConfig, apply_local_edits_to_scene, export_intermediate_maps,
    inspect_scene_quality, prepare_volume_scene, render_auxiliary_view, render_camera_route,
)
from deepskycraft.presets import PostProcessConfig, apply_post_process
from deepskycraft.project_io import ProjectState, _read_payload, autosave_path, load_project, save_project
from deepskycraft.user_presets import UserPresets
from deepskycraft.video_export import resolve_output_dimensions


@pytest.mark.parametrize("ratio, expected", [
    ("21:9", (840, 360)), ("custom:2.39:1", (840, 352)), ("4:3", (840, 630)),
    ("custom:3:7", (360, 840)),
])
def test_output_framing(ratio, expected):
    assert resolve_output_dimensions(1.5, ratio, 840) == expected


@pytest.mark.parametrize("ratio", ["0:1", "3:-1", "custom", "2:1:1", "inf:1", "nan:1"])
def test_invalid_framing(ratio):
    with pytest.raises(ValueError):
        resolve_output_dimensions(1, ratio, 840)


def test_temperature_identity_and_endpoints():
    ramp = np.repeat(np.linspace(0, 1, 256, dtype=np.float32)[None, :, None], 3, axis=2)
    assert apply_post_process(ramp, PostProcessConfig()) is ramp
    for level in (-1, 0.5, 1):
        graded = apply_post_process(ramp, PostProcessConfig(temperature=level))
        assert np.all(np.diff(graded, axis=1) > 0)
        np.testing.assert_array_equal(graded[:, [0, -1]], ramp[:, [0, -1]])
        assert (graded[0, 128, 0] - graded[0, 128, 2]) * level > 0
    with pytest.raises(ValueError):
        PostProcessConfig(temperature=1.01)


def test_project_compatibility(tmp_path):
    cfg = VolumeSceneConfig(tmp_path / "原图.png", depth_map_path=tmp_path / "depth.png",
                            thickness_map_path=tmp_path / "thin.png", astrometry_hint="猎户座")
    camera = CameraExportConfig(aspect_preset="custom:2.39:1", post_process=PostProcessConfig(temperature=-0.6))
    state = ProjectState(cfg, camera)
    path = save_project(tmp_path / "project.dscraft", state)
    assert load_project(path) == state
    data = _read_payload(path)
    path = path.with_suffix(".ds3d.json")
    del data["camera_config"]["post_process"]["temperature"]
    data["camera_config"]["aspect_preset"] = "original"
    for name in ("depth_map_path", "thickness_map_path", "astrometry_hint"):
        del data["scene_config"][name]
    path.write_text(json.dumps(data), encoding="utf-8")
    legacy = load_project(path)
    assert legacy.camera_config.post_process.is_identity
    assert legacy.scene_config == VolumeSceneConfig(cfg.sample_path)


@pytest.mark.parametrize("name,expected", [
    ("猎户座/M42", (83.82, -5.39)), ("Orion Nebula", (83.82, -5.39)), ("昴星团", (56.75, 24.12)),
    ("NGC 7000", (315, 44.59)), ("马头", (85.25, -2.46)), ("面纱", (313, 31.72)),
    ("83.82, -5.39", (83.82, -5.39)), ("05:35:17 -05:23:28", (83.8208333, -5.391111)),
    ("05h35m17s -05d23m28s", (83.8208333, -5.391111)), ("00:00:00 -00:30:00", (0, -0.5)),
])
def test_offline_hint(name, expected):
    assert resolve_target_hint(name) == pytest.approx(expected, abs=1e-5)


@pytest.mark.parametrize("bad", ["", "M12345", "24:00:00 -00:00:00", "11h60m04s 12d00m00s", "22,-91", "nan,1"])
def test_invalid_hint(bad):
    assert resolve_target_hint(bad) is None


@pytest.fixture
def source(tmp_path):
    y, x = np.mgrid[:80, :120]
    gray = 40 + 30 * np.exp(-((x - 75)**2 + (y - 34)**2) / 220)
    for cy, cx in [(21, 20), (56, 47), (26, 83)]:
        gray += 170 * np.exp(-((x-cx)**2 + (y-cy)**2) / 3)
    photo = np.repeat(np.uint8(gray)[..., None], 3, axis=2)
    path = tmp_path / "M42.png"
    Image.fromarray(photo).save(path)
    return path, photo


def test_hint_reaches_solver(source, monkeypatch):
    called = {}
    def solve(path, **options):
        called.update(options)
        return None
    monkeypatch.setattr(pipeline, "solve_image_wcs", solve)
    scene = prepare_volume_scene(VolumeSceneConfig(source[0], astrometry_hint="M42"))
    assert (called["ra_hint_deg"], called["dec_hint_deg"]) == resolve_target_hint("M42")
    assert "WCS" in inspect_scene_quality(scene)[0]


def test_map_round_trip_and_brush(tmp_path, source):
    depth = tmp_path / "depth_map.png"
    thick = tmp_path / "thickness_map.png"
    Image.fromarray(np.tile(np.array([0, 65535], np.uint16), (3, 1))).save(depth)
    Image.fromarray(np.array([[0], [255]], np.uint8)).save(thick)
    cfg = VolumeSceneConfig(source[0], depth_map_path=depth, thickness_map_path=thick, use_gaia=False)
    scene = prepare_volume_scene(cfg)
    cloud = scene.volume
    assert cloud.main_depth.shape == (80, 120)
    np.testing.assert_allclose(cloud.edited_depth[40, [0, -1]], [-0.425, 0.425])
    np.testing.assert_allclose(cloud.edited_thickness[[0, -1], 60], [0.06, 0.28])
    edited = apply_local_edits_to_scene(scene, [LocalEdit(0.5, 0.5, 0.15, 0.1, 0.05)])
    assert edited.volume.main_depth[40, 60] > cloud.main_depth[40, 60]
    assert edited.volume.main_thickness[40, 60] > cloud.main_thickness[40, 60]
    paths = export_intermediate_maps(edited, tmp_path / "中间图")
    assert {p.name for p in paths.values()} == {
        "starless.png", "stars.png", "depth_map.png", "thickness_map.png", "dust_mask.png"}
    assert all(Image.open(p).size == (120, 80) for p in paths.values())
    replay = prepare_volume_scene(replace(cfg, depth_map_path=paths["depth_map"], thickness_map_path=paths["thickness_map"]))
    np.testing.assert_allclose(replay.volume.main_depth, edited.volume.main_depth, atol=2e-5)
    np.testing.assert_allclose(replay.volume.main_thickness, edited.volume.main_thickness, atol=2e-5)
    with pytest.raises(ValueError):
        export_intermediate_maps(edited, tmp_path)


@pytest.fixture
def preset_path():
    # Exercise the durable store outside the project's cache, even with a cached pytest basetemp.
    with TemporaryDirectory(dir=ROOT, prefix=".m9-preset-test-") as folder:
        yield Path(folder) / "user_presets.json"


@pytest.mark.parametrize("kind", ["camera", "reconstruction"])
def test_named_settings_cross_scene_and_atomic_failure(kind, preset_path, tmp_path, monkeypatch, source):
    store = UserPresets(preset_path)
    state = ProjectState(VolumeSceneConfig(tmp_path / "M45.jpg", depth_range=1.1),
                         CameraExportConfig(camera_mode="breathe", focus_xy=(0.8, 0),
                                            aspect_preset="4:3", post_process=PostProcessConfig(temperature=0.6)))
    store.save(kind, "巡航", state)
    assert UserPresets(preset_path).names(kind) == ["巡航"]
    other = ProjectState(VolumeSceneConfig(tmp_path / "M42.jpg", depth_map_path=tmp_path / "d.png",
                                          astrometry_hint="M42", local_edits=(LocalEdit(0.5, 0.5, 0.2),)),
                         CameraExportConfig(focus_xy=(-0.1, 0.2), out_dir=tmp_path / "output"))
    applied = store.apply(kind, "巡航", other)
    expected_scene = replace(other.scene_config, depth_range=1.1) if kind == "reconstruction" else other.scene_config
    assert applied.scene_config == expected_scene
    assert applied.camera_config == replace(state.camera_config, focus_xy=other.camera_config.focus_xy,
                                            out_dir=other.camera_config.out_dir)
    other_cfg = replace(applied.scene_config, sample_path=source[0], depth_map_path=None, use_gaia=False)
    scene = prepare_volume_scene(other_cfg)
    path, focus = build_camera_path_for_scene(scene, applied.camera_config)
    assert focus == other.camera_config.focus_xy
    assert all(pose_stays_within_frustum(
        pose, 4 / 3, scene.volume.bounds_min, scene.volume.bounds_max, 0.02,
        ray_aligned_home_z=default_camera_z(scene.volume.fov_y_deg),
    ) for pose in path.poses)
    with monkeypatch.context() as mp:
        def fail_replace(*_):
            raise OSError("模拟替换失败")
        mp.setattr(Path, "replace", fail_replace)
        with pytest.raises(OSError):
            store.save(kind, "失败", other)
    assert store.names(kind) == ["巡航"]
    assert list(preset_path.parent.iterdir()) == [preset_path]
    store.delete(kind, "巡航")
    assert store.names(kind) == []
    with pytest.raises(ValueError):
        UserPresets(tmp_path / ".cache" / "user_presets.json")


def catalog_entry(root, key="a"):
    directory = root / "gaia"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / (key * 64 + ".json")
    path.write_bytes(b"[]")
    return path


def test_cache_protection(tmp_path):
    root = tmp_path / "cache"
    free, active, locked = [catalog_entry(root, k) for k in "abc"]
    unknown = free.with_name("素材.png")
    unknown.write_bytes(b"image")
    assert cache_usage(root).total_bytes == 11
    assert cache_usage(root).reproducible_bytes == 6
    with locked.open("ab"):
        result = clean_reproducible_cache(root, active_paths=(active,))
        assert result.freed_bytes == 2 and result.retained
    assert not free.exists() and active.exists() and locked.exists() and unknown.exists()


def test_cache_does_not_follow_links(tmp_path):
    root, external = tmp_path / "cache", tmp_path / "elsewhere"
    valuable = catalog_entry(external)
    root.mkdir()
    link = root / "hd_cloud"
    try:
        link.symlink_to(external, target_is_directory=True)
    except OSError:
        if os.name != "nt":
            raise
        subprocess.run(["cmd", "/d", "/c", "mklink", "/J", str(link), str(external)], check=True)
    assert cache_usage(root).total_bytes == 0
    assert clean_reproducible_cache(root).freed_bytes == 0
    assert clean_reproducible_cache(link).freed_bytes == 0
    assert valuable.read_bytes() == b"[]"


def test_quality_messages(source):
    scene = prepare_volume_scene(VolumeSceneConfig(source[0], use_gaia=False))
    assert inspect_scene_quality(replace(scene, single_image=False)) == []
    flagged = replace(scene, gaia_requested=True, residual_star_count=20)
    warnings = inspect_scene_quality(flagged, {"first_frame_psnr_db": 33.9, "max_black_pixels_per_frame": 2})
    for text in ("WCS", "PSNR", "纯黑像素", "星点偏少", "残留"):
        assert any(text in warning for warning in warnings)
    assert inspect_scene_quality(replace(scene, single_image=False), {"first_frame_psnr_db": 34.0}) == []


def test_workbench_workflows(source, tmp_path, monkeypatch, preset_path):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import QEventLoop, QTimer
    from PySide6.QtWidgets import QApplication, QInputDialog
    from PySide6.QtTest import QTest
    from deepskycraft.ui.workbench import DeepSkyCraftWorkbench

    app = QApplication.instance() or QApplication([])
    root = tmp_path / "cache"
    window = DeepSkyCraftWorkbench(cache_root=root, preset_path=preset_path)
    def wait_job(w):
        loop = QEventLoop()
        w._job.finished.connect(loop.quit)
        QTimer.singleShot(10000, loop.quit)
        loop.exec()
        app.processEvents()
        assert w._job is None, w.statusBar().currentMessage()
    try:
        window.show()
        window._source_loaded(*source)
        window.use_gaia.setChecked(False)
        cfg = window._scene_config()
        scene = prepare_volume_scene(cfg)
        window._scene_built(cfg, scene)
        window._sync_actions()
        for view in ("thickness", "star_distance", "camera_route"):
            window.view_selector.setCurrentIndex(window.view_selector.findData(view))
            assert window.preview._image.width() == 120
            canvas = window.preview._image.toImage()
            expected = (render_camera_route(scene, window._camera_config(), scene.reference_preview)
                        if view == "camera_route" else render_auxiliary_view(scene, view))
            assert canvas.pixelColor(60, 40).getRgb()[:3] == tuple(expected[40, 60])
            assert window.view_legend.isHidden() == (view == "thickness")
        window.view_selector.setCurrentIndex(0)
        window.aspect_preset.setCurrentIndex(window.aspect_preset.findData("custom"))
        window.custom_width.setValue(4)
        window.custom_height.setValue(3)
        assert not window.custom_ratio_row.isHidden()
        crop = window.preview.crop_rect()
        assert crop.width() / crop.height() == pytest.approx(4 / 3)
        window.temperature.setValue(51)
        assert window._camera_config().post_process.temperature == 0.51
        monkeypatch.setattr(QInputDialog, "getText", lambda *_: ("暖调", True))
        assert not window.delete_preset_action.isEnabled()
        window.save_preset_action.trigger()
        window.save_template_action.trigger()
        window.reset_grade_button.click()
        window.apply_template_action.trigger()
        assert window.temperature.value() == 51
        window.depth_range.setValue(107)
        window.apply_preset_button.click()
        assert window.depth_range.value() == round(cfg.depth_range * 100)
        window.delete_preset_action.trigger()
        window.delete_template_action.trigger()
        assert window.template_combo.count() == 0 and window.preset_combo.findData("user:暖调") == -1
        window._pick_focus(0.12, -0.3)
        QTest.qWait(800)
        snapshot = autosave_path(root)
        assert load_project(snapshot).camera_config == window._camera_config()
        disposable = catalog_entry(root)
        window.settings_button.click()
        window.clean_cache_button.click()
        window.settings_dialog.close()
        wait_job(window)
        assert snapshot.is_file() and not disposable.exists() and "5.0 GB" in window.cache_label.text()
        window._job_progress(45, 100, "render")
        assert "约剩" in window.progress_card.elapsed.text() and "45%" in window.progress_card.elapsed.text()
        window.temperature.setValue(-23)
    finally:
        window.close()
    restored = DeepSkyCraftWorkbench(cache_root=root, preset_path=preset_path)
    try:
        assert not restored.restore_session_button.isHidden()
        restored.restore_session_button.click()
        wait_job(restored)
        assert restored.sample_path == source[0] and restored.temperature.value() == -23
        assert restored._camera_config().focus_xy == (0.12, -0.3)
        assert restored._camera_config().aspect_preset == "custom:4:3"
    finally:
        restored.close()
