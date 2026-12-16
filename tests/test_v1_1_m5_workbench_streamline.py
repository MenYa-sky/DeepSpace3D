"""Four-page workbench and cancellable lightweight dynamic previews."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Event
from time import perf_counter

import cv2
import numpy as np
import pytest
from PIL import Image

from deepskycraft import astro_catalog, pipeline
from deepskycraft.nebula_depth import LocalEdit
from deepskycraft.project_io import ProjectState, load_project, save_project


@pytest.fixture
def photo(tmp_path):
    y, x = np.mgrid[-1:1:314j, -1:1:540j]
    glow = 0.1 + 0.7 * np.exp(-4 * (x**2 + 2 * y**2))
    path = tmp_path / "m42.png"
    Image.fromarray(np.uint8(255 * glow[..., None] * (1, 0.65, 0.5))).save(path)
    return path


@pytest.fixture
def scene(photo):
    return pipeline.prepare_volume_scene(pipeline.VolumeSceneConfig(photo, use_gaia=False))


@pytest.fixture
def window(tmp_path, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from deepskycraft.ui.workbench import DeepSkyCraftWorkbench

    app = QApplication.instance() or QApplication([])
    window = DeepSkyCraftWorkbench(cache_root=tmp_path / "cache")
    window.show()
    app.processEvents()
    try:
        yield window, app
    finally:
        window.close()
        app.processEvents()


def test_workbench_rail_optional_layers_and_cavity(window, photo):
    from PySide6.QtWidgets import QPushButton

    workbench, _ = window
    for step, caption in enumerate(("素材与重建", "运镜设计", "调色与细节", "检查与导出")):
        button = workbench.step_buttons.button(step)
        assert button.text() == caption
        button.click()
        assert workbench.control_tabs.currentIndex() == step
        assert workbench.step_title.text() == caption
    assert len(workbench.step_buttons.buttons()) == workbench.control_tabs.count() == 4
    assert set(workbench._layer_labels) == {"starless", "stars"}
    buttons = [button.text() for button in workbench.findChildren(QPushButton)]
    assert "无星图…" in buttons and "恒星图…" in buttons
    assert not any(word in label for label in buttons for word in ("雕刻", "笔刷", "深度图", "厚度图", "中间图"))
    assert workbench.pick_button.text() == "画面选点"
    assert [button.text() for button in workbench.interaction_mode.buttons()] == ["退出探索", "自由探索"]
    assert not hasattr(workbench.preview, "brush_mode")
    workbench.step_buttons.button(0).click()
    workbench._source_loaded(photo, *workbench._read_source_preview(photo))
    form = workbench.build_form
    cavity = workbench.cavity_mode
    assert cavity.text() == "电离空腔深度 (Cavity)" and cavity.isVisible()
    assert form.getWidgetPosition(cavity)[0] == form.getWidgetPosition(workbench.cloud_thickness_row)[0] + 1
    cavity.click()
    assert workbench._scene_config().cavity_mode


@pytest.mark.parametrize(("legacy", "mapped"), [
    ("dual_focus", "multi_focus"), ("s_glide", "s_glide"), ("turntable", "turntable"),
    ("cinematic", "elliptical"), ("interstellar", "interstellar"),
])
def test_workbench_loads_legacy_camera_and_scene_inputs(window, photo, tmp_path, legacy, mapped):
    workbench, app = window
    depths = [tmp_path / name for name in ("depth.png", "thickness.png")]
    for path in depths:
        Image.new("L", (20, 20), 120).save(path)
    edit = LocalEdit(0.4, 0.5, 0.1, -0.12, 0.0)
    cfg = pipeline.VolumeSceneConfig(photo, use_gaia=False, depth_map_path=depths[0],
                                     thickness_map_path=depths[1], local_edits=(edit,))
    points = ((-0.34, 0.25), (0.29, -0.17))
    camera = pipeline.CameraExportConfig(camera_mode=legacy, focus_xy=points[0], focus_b_xy=points[1])
    project = save_project(tmp_path / "legacy.ds3d.json", ProjectState(cfg, camera))
    assert load_project(project).camera_config.camera_mode == legacy
    workbench._open_project_path(project)
    assert workbench._job.wait(5000)
    app.processEvents()
    assert workbench._job is None
    assert workbench._scene_config() == cfg
    assert [workbench.camera_mode.itemData(i) for i in range(workbench.camera_mode.count())] == [
        "starship_voyage", "elliptical", "cloud_drift", "cloud_volume", "cloud_reveal", "cloud_immersion",
        "push_in", "breathe", "multi_focus",
    ] + ([legacy] if mapped == legacy else [])
    assert workbench.camera_mode.currentData() == mapped
    saved = save_project(tmp_path / "loaded.dscraft", workbench._project_state())
    assert load_project(saved).camera_config.camera_mode == mapped
    if legacy == "dual_focus":
        assert workbench._camera_config().focus_points == points


def test_workbench_maps_legacy_target_profile(window, monkeypatch):
    from deepskycraft.presets import TARGET_PROFILES

    workbench, _ = window
    original_modes = [workbench.camera_mode.itemData(i) for i in range(workbench.camera_mode.count())]
    monkeypatch.setitem(TARGET_PROFILES, "remnant", replace(TARGET_PROFILES["remnant"], camera_mode="turntable"))
    workbench.target_type.setCurrentIndex(workbench.target_type.findData("remnant"))
    assert workbench.camera_mode.currentData() == "elliptical"
    assert [workbench.camera_mode.itemData(i) for i in range(workbench.camera_mode.count())] == original_modes


def test_starship_preview_resizes_floating_planes_and_preserves_export_assets(scene, monkeypatch):
    uploads = []

    class Renderer:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def upload_scene(self, volume, stars, sprites):
            uploads.append(volume)

        def render_frame(self, pose, cfg):
            assert cfg.floating_mode
            return np.zeros((cfg.height, cfg.width, 3), dtype=np.uint8)

    monkeypatch.setattr(pipeline, "WgpuHdCloudRenderer", Renderer)
    camera = pipeline.CameraExportConfig(camera_mode="starship_voyage", duration_sec=12)
    frames, fps = pipeline.render_preview_sequence(scene, camera, preview_width=128)
    assert len(frames) == 288 and fps == 24 and len(frames) / fps == 12
    assert scene._starship_cached is None
    edge, preview = scene._starship_preview_cached
    assert edge == 256 and max(preview.volume.main_depth.shape) == edge
    uploaded, = uploads
    assert uploaded.config.floating_sky_cut
    assert (uploaded.config.depth_samples, uploaded.config.foreground_samples, uploaded.config.mesh_long_edge) == (8, 4, 112)
    assert max(uploaded.main_depth.shape) <= 129
    size = uploaded.main_depth.shape[::-1]
    for name in ("main_depth", "main_thickness", "front_depth", "front_thickness"):
        np.testing.assert_array_equal(getattr(uploaded, name), cv2.resize(
            getattr(preview.volume, name), size, interpolation=cv2.INTER_AREA,
        ))
    for name in ("underlay_rgb", "foreground_rgb", "foreground_alpha", "dust_transmittance", "veil_rgb", "veil_alpha"):
        plane = getattr(uploaded, name)
        border = 1.0 if name == "dust_transmittance" else 0.0
        assert np.all(plane[[0, -1]] == border) and np.all(plane[:, [0, -1]] == border)
    native = scene._starship_scene
    assert native is scene._starship_scene
    assert native.volume.main_depth.shape == scene.volume.main_depth.shape
    assert (native.volume.config.depth_samples, native.volume.config.foreground_samples) == (16, 8)


@pytest.mark.parametrize("stage", ["cloud", "widefield", "frame"])
def test_preview_returns_while_cancelled_native_work_unwinds(scene, monkeypatch, stage):
    entered, release, cancel = Event(), Event(), Event()
    camera = pipeline.CameraExportConfig(camera_mode="starship_voyage", duration_sec=2)

    def block():
        entered.set()
        assert release.wait(5)

    if stage == "cloud":
        original = pipeline.build_hd_nebula_cloud

        def build(*args, **kwargs):
            block()
            return original(*args, **kwargs)

        monkeypatch.setattr(pipeline, "build_hd_nebula_cloud", build)
    elif stage == "widefield":
        scene = replace(scene, gaia_requested=True, wcs_center_radec=(84, -5), wcs_fov_deg=(1, 1))

        def gaia(*args, cancel_event, **kwargs):
            assert cancel_event is cancel

            def request():
                block()
                return ()

            return astro_catalog._catalog_request(request, 4, cancel_event)

        monkeypatch.setattr(astro_catalog, "query_gaia_dr3_cone", gaia)
        monkeypatch.setattr(astro_catalog, "query_hipparcos_cone", lambda *a, **kw: pytest.fail("Gaia was cancelled"))
    else:
        scene = scene._starship_scene

        class Renderer:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                pass

            def upload_scene(self, *args):
                pass

            def render_frame(self, pose, config):
                block()
                return np.zeros((config.height, config.width, 3), dtype=np.uint8)

        monkeypatch.setattr(pipeline, "WgpuHdCloudRenderer", Renderer)

    with ThreadPoolExecutor() as executor:
        task = executor.submit(pipeline.render_preview_sequence, scene, camera, preview_width=96, cancel_event=cancel)
        try:
            assert entered.wait(5)
            start = perf_counter()
            cancel.set()
            assert task.result(timeout=0.5) == ([], 0)
            assert perf_counter() - start < 0.5
        finally:
            release.set()
    with scene._starship_lock:
        assert scene._starship_cached is None and scene._starship_preview_cached is None


@pytest.mark.parametrize("action", ["stop_preview", "close_preview", "close_build", "close_export"])
def test_workbench_immediately_cancels_active_jobs(window, scene, photo, monkeypatch, action):
    from deepskycraft.ui import workbench as ui

    workbench, app = window
    workbench._source_loaded(photo, *workbench._read_source_preview(photo))
    workbench.use_gaia.setChecked(False)
    entered, release = Event(), Event()

    def blocked(*args, cancel_event=None, **kwargs):
        entered.set()
        assert release.wait(5)
        assert cancel_event.is_set()
        return ([], 0)

    if action == "close_build":
        def build(cfg, progress, cancel_event):
            return blocked(cancel_event=cancel_event)

        monkeypatch.setattr(ui, "prepare_volume_scene", build)
        workbench._request_build()
    else:
        workbench._scene_built(workbench._scene_config(), scene)
        workbench._sync_actions()
        if action == "close_export":
            monkeypatch.setattr(ui, "export_scene_video", blocked)
            workbench._request_export()
        else:
            workbench._select_camera_mode("starship_voyage")
            monkeypatch.setattr(ui, "render_preview_sequence", blocked)
            workbench.play_preview_button.click()

    job = workbench._job
    try:
        assert entered.wait(5)
        start = perf_counter()
        if action == "stop_preview":
            workbench.play_preview_button.click()
            assert workbench.play_preview_button.isEnabled()
            assert workbench.play_preview_button.text() == "动态预览"
            assert workbench.statusBar().currentMessage() == "已停止动态预览"
        else:
            assert workbench.close() and not workbench.isVisible()
        assert perf_counter() - start < 0.5
        assert workbench._job is None and job.cancel.is_set() and not workbench._live_timer.isActive()
    finally:
        release.set()
        assert job.wait(5000)
        app.processEvents()
    assert not workbench._retiring_jobs
