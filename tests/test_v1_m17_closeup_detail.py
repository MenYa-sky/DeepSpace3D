"""Close-up detail must track cloud material, preserve the sky and leave stars sharp."""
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
from deepskycraft.contracts import CameraPose, StarField, default_camera_z
from deepskycraft.hd_cloud import HdCloudConfig, build_hd_nebula_cloud
from deepskycraft.presets import BUILTIN_PRESETS, TARGET_PROFILES, PostProcessConfig
from deepskycraft.project_io import ProjectState, _read_payload, load_project, save_project
from deepskycraft.renderers.wgpu_hd_cloud_renderer import HdCloudRenderConfig, WgpuHdCloudRenderer
from deepskycraft.web_export import export_web_bundle


def test_settings_and_legacy_projects(tmp_path):
    for field in ("closeup_sharpen", "micro_filament"):
        assert getattr(PostProcessConfig(), field) == 0
        for invalid in (-0.01, 1.01, float("nan")):
            with pytest.raises(ValueError, match=field):
                PostProcessConfig(**{field: invalid})
    for preset in (*TARGET_PROFILES.values(), *BUILTIN_PRESETS.values()):
        assert 0.26 <= preset.dolly_fraction <= 0.34 and 16 <= preset.orbit_deg <= 18

    grade = PostProcessConfig(closeup_sharpen=.51, micro_filament=.73)
    state = ProjectState(pipeline.VolumeSceneConfig(tmp_path / "photo.png"),
                         pipeline.CameraExportConfig(post_process=grade))
    project = save_project(tmp_path / "detail.dscraft", state)
    assert load_project(project) == state
    data = _read_payload(project)
    project = project.with_suffix(".ds3d.json")
    saved = data["camera_config"]["post_process"]
    assert saved.pop("closeup_sharpen") == .51 and saved.pop("micro_filament") == .73
    project.write_text(json.dumps(data), "utf-8")
    assert load_project(project).camera_config.post_process == PostProcessConfig()


def _photo():
    y, x = np.mgrid[:384, :640]
    waves = np.sin(.81*x + 1.8*np.sin(.08*y)) * np.cos(.39*y)
    cloud = 120 + waves[..., None]*[18, 16, 14]
    sky = (4 + np.sin(.2*x))[..., None]
    return np.rint(np.where(x[..., None] < 320, sky, cloud)).astype(np.uint8)


@pytest.mark.parametrize("foreground", [False, True], ids=["main", "front"])
def test_gpu_detail_home_sky_star_and_world_lock(foreground):
    photo = _photo()
    rgb = photo.astype(np.float32) / 255
    cloud = build_hd_nebula_cloud(rgb, config=HdCloudConfig(mesh_long_edge=32))
    # A planar emitting sheet gives an exact correspondence between views.
    # Exercise the foreground pass independently with an opaque foreground.
    flat = np.zeros_like(cloud.main_depth)
    cloud = replace(cloud, main_depth=flat, front_depth=flat, main_thickness=flat, front_thickness=flat,
                    underlay_rgb=rgb, foreground_rgb=rgb, foreground_alpha=flat + float(foreground))
    star = StarField(np.array([[-.3, 0, .1]], np.float32), np.ones((1, 3), np.float32),
                     np.array([.07], np.float32), np.array([.8], np.float32), np.ones(1, np.float32),
                     np.zeros(1, np.uint8), seed=1)
    home_z = default_camera_z(cloud.fov_y_deg)
    home = CameraPose((0, 0, home_z), (0, 0, 0))
    zoom = 2.4
    near = replace(home, eye=(0, 0, home_z / zoom))
    off = HdCloudRenderConfig(640, 384)
    sharp = replace(off, closeup_sharpen=.35)
    both = replace(sharp, micro_filament=.28)
    with WgpuHdCloudRenderer() as renderer:
        renderer.upload_scene(cloud, star)
        np.testing.assert_array_equal(renderer.render_frame(home, off), renderer.render_frame(
            home, replace(off, closeup_sharpen=.8, micro_filament=.8)))
        base, a, ab = (renderer.render_frame(near, cfg) for cfg in (off, sharp, both))
        # Include the stellar core and its entire annulus in the dark-sky control.
        sky = np.s_[:, :290]
        assert base[sky].max() > 170 and np.median(base[sky]) < 7
        for frame in (a, ab):
            np.testing.assert_array_equal(frame[sky], base[sky])

        area = np.s_[20:-20, 350:-20]
        def gray(frame):
            return cv2.cvtColor(frame[area].astype(np.float32), cv2.COLOR_RGB2GRAY)

        def energy(frame):
            luma = gray(frame)
            dx, dy = cv2.Sobel(luma, -1, 1, 0), cv2.Sobel(luma, -1, 0, 1)
            return (dx**2 + dy**2).mean()

        assert energy(a) > 1.10 * energy(base)
        assert energy(ab) > 1.02 * energy(a)
        residual = gray(ab) - gray(a)
        assert residual.std() > .7
        # Pan exactly two screen pixels. Material at the old pixel x+2 now
        # projects to x. A screen-space pattern would stay at x and fail.
        shift = 2 * (2 / off.height) / zoom
        moved = replace(near, eye=(shift, 0, near.eye[2]), target=(shift, 0, 0))
        moved_detail = gray(renderer.render_frame(moved, both)) - gray(renderer.render_frame(moved, sharp))
        assert np.abs(moved_detail[:, :-2] - residual[:, 2:]).mean() < .10


def test_controls_project_reload_and_web_bundle(tmp_path, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from deepskycraft.ui.workbench import DeepSkyCraftWorkbench

    app = QApplication.instance() or QApplication([])
    window = DeepSkyCraftWorkbench(cache_root=tmp_path / "cache")
    try:
        path = tmp_path / "cloud.png"
        photo = _photo()
        Image.fromarray(photo).save(path)
        window._source_loaded(path, photo)
        window.use_gaia.setChecked(False)
        recommended = PostProcessConfig(closeup_sharpen=.35, micro_filament=.28)
        assert window._camera_config().post_process == recommended and window.dolly.maximum() == 60
        window.closeup_sharpen.setValue(61)
        window.micro_filament.setValue(42)
        window.temperature.setValue(-25)
        cfg = window._camera_config()
        assert cfg.post_process == PostProcessConfig(temperature=-.25, closeup_sharpen=.61, micro_filament=.42)
        assert window._preview_config().post_process == replace(cfg.post_process, temperature=0)
        assert window._live_camera_config().post_process == cfg.post_process
        state = ProjectState(window._scene_config(), cfg)
        project = save_project(tmp_path / "cloud.dscraft", state)
        window.reset_grade_button.click()
        assert window._camera_config().post_process == recommended
        window._project_loaded(project, (load_project(project), photo))
        assert window._camera_config().post_process == cfg.post_process
        window.closeup_sharpen.setValue(0)
        window.micro_filament.setValue(0)
        assert window._preview_config().post_process == PostProcessConfig()

        bundle = tmp_path / "web"
        export_web_bundle(pipeline.prepare_volume_scene(state.scene_config), cfg, bundle)
        saved = json.loads((bundle / "scene.json").read_text("utf-8"))["post_process"]
        viewer = (bundle / "viewer.js").read_text("utf-8")
        for name in ("closeup_sharpen", "micro_filament"):
            assert saved[name] == getattr(cfg.post_process, name)
            assert f"gl.uniform1f(u.{name},grade.{name} ?? 0)" in viewer
    finally:
        window.close()
        app.processEvents()
