"""Floating HD voyage optics, sculpting, path, and launch photometry."""

from dataclasses import replace
import json
import time

import cv2
import numpy as np
from PIL import Image
import pytest

from deepskycraft.project_io import _read_payload
from deepskycraft import CameraPose, ProjectState, StarField, load_project, save_project
from deepskycraft.astro_catalog import GaiaSource
from deepskycraft.camera_paths import STARSHIP_APPROACH_END, STARSHIP_ORBIT_END
from deepskycraft.contracts import default_camera_z
from deepskycraft.hd_cloud import HdCloudConfig, _to_optical, build_hd_nebula_cloud
from deepskycraft.nebula_depth import NebulaDepthConfig, estimate_nebula_depth_and_thickness
from deepskycraft.pipeline import CameraExportConfig, VolumeSceneConfig, build_camera_path_for_scene, prepare_volume_scene
from deepskycraft.renderers.wgpu_hd_cloud_renderer import HdCloudRenderConfig, WgpuHdCloudRenderer
from deepskycraft.star_separation import augment_starship_corridor_starfield


def _nebula():
    y, x = np.mgrid[-1:1:160j, -1.3:1.3:208j]
    halo = 0.30 * np.exp(-0.5 * ((x / 0.48)**2 + (y / 0.35)**2))
    core = 0.48 * np.exp(-0.5 * ((x / 0.12)**2 + (y / 0.12)**2))
    dust = 0.22 * np.exp(-0.5 * (((x + 0.21) / 0.035)**2 + ((y + 0.05) / 0.16)**2))
    image = np.stack((0.09 + halo + core - dust, 0.055 + 0.75 * (halo + core - dust),
                      0.04 + 0.6 * (halo + core - dust)), axis=-1)
    return image.astype(np.float32)


def _stars(positions, intensities, radii):
    pos = np.asarray(positions, dtype=np.float32).reshape(-1, 3)
    n = len(pos)
    return StarField(pos, np.ones_like(pos), np.full(n, radii, dtype=np.float32),
                     np.asarray(intensities, dtype=np.float32), np.zeros(n, "f"), np.zeros(n, "B"), seed=42)


def _composite(cloud):
    light = (_to_optical(cloud.underlay_rgb) * (1.0 - cloud.foreground_alpha[..., None])
             + _to_optical(cloud.foreground_rgb) * cloud.foreground_alpha[..., None])
    if cloud.veil_rgb is not None:
        alpha = cloud.veil_alpha[..., None]
        light = (1 - alpha) * light + _to_optical(cloud.veil_rgb) * alpha
    return -np.expm1(-light)


def test_floating_optics_have_clear_edges_and_conserve_the_diffuse_light():
    rgb = _nebula()
    config = HdCloudConfig(floating_sky_cut=True)
    plain = build_hd_nebula_cloud(rgb, config=config)
    mist = build_hd_nebula_cloud(rgb, config=replace(config, veil_strength=0.42))
    for cloud in (plain, mist):
        for plane in (cloud.underlay_rgb, cloud.foreground_rgb, cloud.foreground_alpha, 1 - cloud.dust_transmittance):
            assert not plane[[0, -1]].any() and not plane[:, [0, -1]].any()
        assert cloud.underlay_rgb.shape == rgb.shape
        assert cloud.dust_transmittance.min() < 0.8
    assert plain.veil_rgb is None and mist.veil_rgb is not None
    assert 0.045 < mist.veil_alpha.max() <= 0.28 * 0.42
    assert not mist.veil_alpha[[0, -1]].any()
    assert mist.veil_offset == pytest.approx(0.36 + 0.12 * mist.config.veil_strength)
    assert mist.bounds_max[2] == pytest.approx(np.max(mist.main_depth + 0.5 * mist.main_thickness) + mist.veil_offset)
    np.testing.assert_allclose(_composite(mist), _composite(plain), atol=2e-6)
    blank = build_hd_nebula_cloud(np.full((12, 18, 3), 0.14, "f"), config=mist.config)
    assert not blank.underlay_rgb.any() and not blank.veil_alpha.any()


def test_cavity_recesses_the_core_lifts_the_ridge_and_respects_imported_depth():
    rgb = _nebula()
    cfg = NebulaDepthConfig(preset="emission")
    before = estimate_nebula_depth_and_thickness(rgb, cfg)
    after = estimate_nebula_depth_and_thickness(rgb, replace(cfg, cavity_mode=True))
    change = after.depth - before.depth
    assert change[80, 104] < -0.12
    assert change.max() > 0.02
    assert after.depth[80, 87] > after.depth[80, 104]
    assert np.min(change[before.dust_mask > 0.65], initial=0.0) > -0.04
    np.testing.assert_array_equal(before.dust_mask, after.dust_mask)
    imported = np.full(rgb.shape[:2], 0.30, dtype="f")
    overridden = estimate_nebula_depth_and_thickness(
        rgb, replace(cfg, cavity_mode=True, cavity_center_xy=(0.60, 0.45)), depth_input=imported,
    )
    np.testing.assert_allclose(overridden.depth, -0.20 * cfg.depth_range, atol=2e-8)


def test_target_aware_sweep_and_project_cavity_round_trip(tmp_path):
    source = tmp_path / "target.png"
    Image.fromarray(np.rint(255 * _nebula()).astype(np.uint8)).save(source)
    cfg = VolumeSceneConfig(source, use_gaia=False, target_type="emission", cavity_mode=True)
    scene = prepare_volume_scene(cfg)
    camera = CameraExportConfig(camera_mode="starship_voyage")
    state = ProjectState(cfg, camera)
    project = save_project(tmp_path / "voyage.dscraft", state)
    assert load_project(project) == state
    assert scene.depth_config.cavity_mode
    data = _read_payload(project)
    project = project.with_suffix(".ds3d.json")
    data["scene_config"].pop("cavity_mode")
    data["camera_config"]["orbit_deg"] = 90
    project.write_text(json.dumps(data), encoding="utf-8")
    migrated = load_project(project)
    assert migrated.camera_config.orbit_deg == 60 and not migrated.scene_config.cavity_mode
    for target, sweep, peak_pitch in (("emission", 32, 9), ("galaxy", 45, 14)):
        path, focus = build_camera_path_for_scene(replace(scene, resolved_target_type=target), camera)
        offset = np.array([p.eye for p in path.poses]) - [p.target for p in path.poses]
        radius = np.linalg.norm(offset, axis=1)
        yaw = np.degrees(np.arctan2(offset[:, 0], offset[:, 2]))
        pitch = np.degrees(np.arcsin(offset[:, 1] / radius))
        t = np.linspace(0.0, 1.0, path.num_frames)
        start, end = np.interp((STARSHIP_APPROACH_END, STARSHIP_ORBIT_END), t, yaw)
        assert end - start == pytest.approx(sweep, abs=0.03)
        assert np.max(pitch) == pytest.approx(peak_pitch, abs=0.01)
        assert radius[0] == pytest.approx(2.85 * default_camera_z())
        assert radius[-1] / radius.min() == pytest.approx(1.35)


def test_clean_corridor_power_law_and_real_catalog_flux():
    photo = _stars([[0, 0, 0]], [0.1], 0.003)
    sources = (
        GaiaSource(1, 0.6, 0, None, None, 6, -0.2),
        GaiaSource(2, 0.7, 0, None, None, 11, 2, "hipparcos"),
        GaiaSource(3, 0.3, 0, None, None, 7, 1),
    )
    stars = augment_starship_corridor_starfield(
        photo, aspect=1.33, optical=True, widefield_sources=sources,
        field_center_radec=(0.0, 0.0), field_fov_deg=(1.0, 1.0),
    )
    assert stars.count == 1 + 1550 + 2700 + 2
    np.testing.assert_array_equal(stars.positions[:1], photo.positions)
    np.testing.assert_array_equal(stars.intensities[:1], photo.intensities)
    np.testing.assert_array_equal(stars.source_codes[-2:], [1, 2])
    assert stars.intensities[-2] > 3 * stars.intensities[-1]
    assert stars.colors[-2, 2] > stars.colors[-2, 0]
    assert 0.76 < np.mean(stars.intensities[1:-2] <= 0.45) < 0.87
    assert 0.02 < np.mean(stars.intensities[1:-2] >= 0.8) < 0.06
    corridor = stars.positions[1:1551]
    assert np.min(corridor[:, 2]) >= 1.0 and np.max(corridor[:, 2]) <= 9.0
    assert np.min(np.linalg.norm(corridor[:, :2], axis=1)) >= 0.32


def test_gpu_faint_photo_star_emerges_and_outside_star_keeps_flux():
    rgb = _nebula()
    cloud = build_hd_nebula_cloud(rgb, config=HdCloudConfig(floating_sky_cut=True, veil_strength=0.42))
    home = default_camera_z()
    starless_cloud = build_hd_nebula_cloud(np.zeros_like(rgb), config=cloud.config)
    stars = _stars([[-0.4, 0, 0.2], [1.75, 0, -0.3]], [0.38, 0.46], 0.032)
    quality = HdCloudRenderConfig(416, 320, floating_mode=True, photo_star_count=1, supersample=False)
    near = CameraPose(eye=(0, 0, home), target=(0, 0, 0))
    far = replace(near, eye=(0, 0, 2.85 * home))
    with WgpuHdCloudRenderer() as renderer:
        renderer.upload_scene(starless_cloud, stars)
        close, launch = [renderer.render_frame(pose, quality) for pose in (near, far)]
        assert close[:, :200].max() > 60
        assert launch[:, :200].max() < 10
        assert launch[:, 220:].max() > 35
        renderer.upload_scene(cloud)
        floating = renderer.render_frame(far, quality)
        assert not floating[[0, -1]].any() and not floating[:, [0, -1]].any()
        gray = cv2.cvtColor(floating, cv2.COLOR_RGB2GRAY)
        assert gray.max() > 100


def test_workbench_cavity_toggle_rebuilds_the_loaded_scene(tmp_path, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication
    from deepskycraft.ui.workbench import DeepSkyCraftWorkbench

    app = QApplication.instance() or QApplication([])
    window = DeepSkyCraftWorkbench(cache_root=tmp_path / "cache")
    try:
        source = tmp_path / "emission.png"
        Image.fromarray(np.rint(255 * _nebula()).astype(np.uint8)).save(source)
        cfg = VolumeSceneConfig(source, use_gaia=False, target_type="emission")
        scene = prepare_volume_scene(cfg)
        assert scene._starship_scene.depth_config.cavity_mode
        window.sample_path = source
        window._restore_scene_settings(cfg)
        window._scene_built(cfg, scene)
        window._sync_actions()
        assert window.cavity_mode.isEnabled()
        window.cavity_mode.setChecked(True)
        assert window._job is not None
        deadline = time.monotonic() + 30
        while window._job is not None and time.monotonic() < deadline:
            app.processEvents()
            QTest.qWait(20)
        assert window._job is None
        assert window._built_cfg == window._scene_config()
        assert window.scene.depth_config.cavity_mode
        change = window.scene.volume.main_depth - scene.volume.main_depth
        assert change[80, 104] < -0.01
        assert change.min() < -0.04
    finally:
        window.close()
        app.processEvents()
