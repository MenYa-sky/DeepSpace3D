"""Depth, lens, star geometry and near-plane coverage for the M6 flyby."""

from dataclasses import replace

import numpy as np
from PIL import Image
import pytest

from deepskycraft import StarField, build_starship_voyage_path, pipeline
from deepskycraft.camera_paths import STARSHIP_APPROACH_END, STARSHIP_ORBIT_END
from deepskycraft.contracts import CameraPose, default_camera_z
from deepskycraft.hd_cloud import HdCloudConfig, build_hd_nebula_cloud
from deepskycraft.nebula_depth import NebulaDepthConfig, estimate_nebula_depth_and_thickness
from deepskycraft.renderers.wgpu_hd_cloud_renderer import HdCloudRenderConfig, WgpuHdCloudRenderer
from deepskycraft.star_separation import augment_starship_corridor_starfield


def test_dive_lens_and_grazing_pose_are_smooth_through_act_boundaries():
    focus = np.array((0.19, -0.11, 0.0))
    path = build_starship_voyage_path(num_frames=1001, focus_xy=tuple(focus[:2]), sweep_deg=60)
    eyes = np.array([pose.eye for pose in path.poses])
    targets = np.array([pose.target for pose in path.poses])
    relative = eyes - targets
    fovs = np.array([pose.fov_y_deg for pose in path.poses])
    entry, exit = (round(t * 1000) for t in (STARSHIP_APPROACH_END, STARSHIP_ORBIT_END))
    np.testing.assert_allclose(fovs[[0, 650, -1]], [42.3, 50.4, 46.8], atol=1e-10)
    assert np.max(np.abs(np.diff(fovs, n=2))) < 0.001
    assert np.linalg.norm(relative, axis=1).min() == pytest.approx(0.50 * default_camera_z())
    np.testing.assert_allclose(targets[[0, entry, exit, -1]], np.tile(focus, (4, 1)), atol=1e-14)
    assert np.max(targets[:, 0] - focus[0]) == pytest.approx(0.14)
    assert np.ptp(targets[:, 1]) == pytest.approx(0.12, abs=1e-4)
    yaw = np.rad2deg(np.arctan2(relative[:, 0], relative[:, 2]))
    assert yaw[exit] - yaw[entry] == pytest.approx(60)
    assert yaw.max() <= 60.000001
    custom = build_starship_voyage_path(fov_y_deg=78, orbit_radius=0.8)
    assert all(20 < pose.fov_y_deg < 75 for pose in custom.poses)
    assert min(np.linalg.norm(np.subtract(p.eye, p.target)) for p in custom.poses) == pytest.approx(0.8)


def _two_lobes():
    y, x = np.mgrid[-1:1:112j, -1:1:160j]
    left = np.exp(-((x + 0.38)**2 + y**2) / 0.10)
    right = np.exp(-((x - 0.38)**2 + y**2) / 0.10)
    lane = 1.0 - 0.8 * np.exp(-((x + 0.17)**2 / 0.003 + y**2 / 0.07))
    return (0.04 + lane[..., None] * (left[..., None] * (0.63, 0.27, 0.15)
                                     + right[..., None] * (0.15, 0.34, 0.63))).astype(np.float32)


def test_floating_depth_lifts_dust_and_separates_chromatic_lobes():
    image = _two_lobes()
    config = NebulaDepthConfig(preset="emission", depth_range=1.18)
    standard = estimate_nebula_depth_and_thickness(image, config)
    voyage = estimate_nebula_depth_and_thickness(image, replace(config, floating_sky_cut=True))
    change = voyage.depth - standard.depth
    assert np.quantile(change[standard.dust_mask > 0.65], 0.5) > 0.10
    assert change[56, 48] - change[56, 110] > 0.08
    imported = np.full(image.shape[:2], 0.6, np.float32)
    mapped = estimate_nebula_depth_and_thickness(image, replace(config, floating_sky_cut=True), depth_input=imported)
    np.testing.assert_allclose(mapped.depth, 0.118, atol=1e-7)


@pytest.mark.parametrize(("target", "span", "thickness", "strength"), [
    ("emission", 1.18, 0.36, 0.62), ("galaxy", 1.05, 0.30, 0.0),
])
def test_voyage_owns_its_depth_layers(tmp_path, target, span, thickness, strength):
    photo = tmp_path / f"{target}.png"
    Image.fromarray(np.uint8(255 * _two_lobes())).save(photo)
    scene = pipeline.prepare_volume_scene(pipeline.VolumeSceneConfig(photo, use_gaia=False, target_type=target))
    normal = scene.volume
    voyage = scene._starship_scene
    cloud = voyage.volume
    assert scene.volume is normal and not normal.config.floating_sky_cut
    assert not scene.depth_config.floating_sky_cut and voyage.depth_config.floating_sky_cut
    assert cloud.config.depth_range == voyage.depth_config.depth_range == span
    assert cloud.config.cloud_thickness == thickness and cloud.config.veil_strength == strength
    camera = pipeline.CameraExportConfig(camera_mode="starship_voyage", duration_sec=12)
    path, _ = pipeline.build_camera_path_for_scene(scene, camera)
    target_z = np.array([pose.target[2] for pose in path.poses])
    assert target_z[0] == target_z[-1] == 0.0
    assert target_z.min() == pytest.approx(-0.19 * default_camera_z() if strength else 0.0, abs=1e-5)
    assert np.max(np.abs(np.diff(target_z, n=2))) < 0.001
    main_near = cloud.main_depth + 0.5 * cloud.main_thickness
    front_far = cloud.front_depth - 0.5 * cloud.front_thickness
    front_near = cloud.front_depth + 0.5 * cloud.front_thickness
    assert np.min(front_far - main_near) > 0.04
    if strength:
        assert cloud.veil_offset == pytest.approx(0.36 + 0.12 * strength)
        assert np.min(main_near + cloud.veil_offset - front_near) > 0.07
        assert cloud.bounds_max[2] <= 0.62 * default_camera_z()
    else:
        assert cloud.veil_rgb is None and cloud.veil_offset == 0.0


def test_inner_flight_shell_and_photo_depths_preserve_catalog_order_and_home_rays():
    home = default_camera_z()
    z = np.linspace(-3.2, 1.85, 31, dtype=np.float32)[::-1]
    positions = np.column_stack((0.3 * (1 - z / home), -0.27 * (1 - z / home), z))
    stars = StarField(positions, np.ones_like(positions), 0.012 * (1 - z / home),
                      np.full(len(z), 0.3, "f"), np.ones(len(z), "f"), np.resize(np.array([1, 2], "B"), len(z)), 42)
    field = augment_starship_corridor_starfield(stars, aspect=1.5, optical=True, ambient_count=0)
    photo = field.positions[:stars.count]
    assert np.all(np.diff(photo[:, 2]) < 0.0)
    assert -1.45 < photo[:, 2].min() < -1.4 and 1.05 < photo[:, 2].max() < 1.10
    scale = 1 - photo[:, 2] / home
    np.testing.assert_allclose(photo[:, :2] / scale[:, None], np.tile((0.3, -0.27), (len(z), 1)), atol=1e-7)
    np.testing.assert_allclose(field.radii[:stars.count] / scale, 0.012, atol=1e-8)
    np.testing.assert_array_equal(field.source_codes[:stars.count], stars.source_codes)
    corridor = field.positions[stars.count:]
    radial = np.linalg.norm(corridor[:, :2], axis=1)
    close = (radial >= 0.32) & (radial <= 1.85) & (corridor[:, 2] >= 1.15) & (corridor[:, 2] <= 5.8)
    assert close.sum() == round(0.35 * len(corridor))


def test_gpu_veil_fades_before_the_near_plane():
    blank = np.zeros((48, 48, 3), dtype=np.float32)
    zero = blank[..., 0]
    cloud = build_hd_nebula_cloud(blank, config=HdCloudConfig(floating_sky_cut=True, veil_strength=0.62))
    cloud = replace(cloud, main_depth=zero, main_thickness=zero,
                    _photometry=replace(cloud._photometry, veil_rgb=np.full_like(blank, 0.7),
                                        veil_alpha=np.full_like(zero, 0.2)))
    config = HdCloudRenderConfig(64, 64, floating_mode=True)
    with WgpuHdCloudRenderer() as renderer:
        renderer.upload_scene(cloud)
        levels = [renderer.render_frame(CameraPose((0, 0, cloud.veil_offset + depth), (0, 0, 0)), config)[32, 32, 0]
                  for depth in (0.8, 0.48, 0.32, 0.19, 0.12, 0.08, 0.04, -0.02)]
    assert levels[0] > levels[1] > levels[2] > levels[3] > 0
    assert levels[4:] == [0, 0, 0, 0]


def test_gpu_dust_attenuates_only_the_star_behind_it():
    cloud = build_hd_nebula_cloud(np.zeros((48, 48, 3), dtype=np.float32),
                                  config=HdCloudConfig(floating_sky_cut=True))
    cloud = replace(cloud, front_depth=np.full_like(cloud.front_depth, 0.32))
    dusty = replace(cloud, dust_transmittance=np.full_like(cloud.dust_transmittance, 0.2))
    pose = CameraPose((0.0, 0.0, 1.21), (0.0, 0.0, 0.0))
    config = HdCloudRenderConfig(128, 128, floating_mode=True, photo_star_count=1)
    with WgpuHdCloudRenderer() as renderer:
        for z, expected_transmission in ((0.72, 1.0), (-0.85, 0.2)):
            stars = StarField(np.array([[0.0, 0.0, z]], "f"), np.ones((1, 3), "f"), np.array([0.045], "f"),
                              np.array([0.4], "f"), np.ones(1, "f"), np.zeros(1, "B"), 42)
            peak = []
            for volume in (cloud, dusty):
                renderer.upload_scene(volume, stars)
                peak.append(float(renderer.render_frame(pose, config).max()))
            assert peak[0] >= 25
            assert peak[1] / peak[0] == pytest.approx(expected_transmission, abs=0.03)
