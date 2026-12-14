"""Regression coverage for stellar extraction and the volumetric flythrough."""

from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from deepskycraft import (
    CameraPose,
    ParticleCloud,
    RenderConfig,
    SceneImageSet,
    StarField,
    build_nasa_flythrough_path,
    default_camera_z,
    load_sample_dir,
)
from deepskycraft.renderers import WgpuRenderer
from deepskycraft.star_separation import separate_stars_and_nebula
from deepskycraft.volumetric_nebula import VolumetricNebulaConfig, build_volumetric_nebula


def test_separation_preserves_a_bright_filament_and_accepts_supplied_layers() -> None:
    y, x = np.mgrid[:100, :140]
    ridge = np.exp(-0.5 * ((x - 70) / 1.0)**2) * (0.25 + 0.12 * np.cos(y / 8))
    nebula = (0.18 + ridge[:, :, None] * np.array([1, 0.8, 0.4])).astype(np.float32)
    star_layer = np.zeros_like(nebula)
    centers = [(16, 18), (33, 61), (108, 23), (119, 78), (57, 45), (90, 55)]
    for cx, cy in centers:
        core = np.exp(-0.5 * ((x - cx)**2 + (y - cy)**2) / 0.85**2)
        star_layer += core[:, :, None] * np.array([0.39, 0.48, 0.56], dtype=np.float32)
    composite = nebula + star_layer
    split = separate_stars_and_nebula(SceneImageSet("ridge", composite))
    assert split.stars.count == len(centers)
    assert np.isfinite(split.starless).all()
    np.testing.assert_allclose(split.starless[:, 68:73], nebula[:, 68:73], atol=1e-6)
    np.testing.assert_allclose(split.starless, nebula, atol=0.03)
    np.testing.assert_allclose(split.starless + split.stars_rgb, composite, atol=1e-6)

    for provided in ((nebula, star_layer), (nebula, None), (None, star_layer)):
        supplied = separate_stars_and_nebula(SceneImageSet("supplied", composite, *provided))
        assert supplied.stars.count == len(centers)
        np.testing.assert_allclose(supplied.starless, nebula, atol=1e-6)
        np.testing.assert_allclose(supplied.stars_rgb, star_layer, atol=1e-6)


def test_sample_star_depths_are_ray_aligned() -> None:
    image = load_sample_dir(ROOT / "datasets/samples/ngc7000", max_dim=1440)
    split = separate_stars_and_nebula(image)
    field = split.stars
    field.validate()
    assert 3_500 <= field.count <= 7_000
    x, y, z = field.positions.T
    camera_z = default_camera_z()
    for low, high, ratio in ((0.55, camera_z * 0.72, 0.28), (-0.55, 0.55, 0.42), (-2.60, -0.75, 0.30)):
        assert np.count_nonzero((low <= z) & (z <= high)) / field.count == pytest.approx(ratio, abs=0.002)
    np.testing.assert_array_equal(field.source_codes, 0)
    np.testing.assert_array_equal(field.confidences, 0.25)
    scale = (camera_z - z) / camera_z
    pixel_x = x / scale * image.height / 2 + image.width / 2 - 0.5
    pixel_y = -y / scale * image.height / 2 + image.height / 2 - 0.5
    np.testing.assert_allclose(np.column_stack((pixel_x, pixel_y)), split.peak_xy, atol=0.0002, rtol=0)


def test_separation_recovers_stars_on_a_bright_blue_nebula_slope() -> None:
    y, x = np.mgrid[:100, :140]
    brightness = 0.20 + 0.53 / (1.0 + np.exp(-0.22 * (x - 70)))
    nebula = (brightness[..., None] * np.array([0.64, 0.92, 1.16])).astype(np.float32)
    centers = [(70, 32), (70, 68)]
    widths = [0.75, 1.10]
    amplitudes = [0.08, 0.13]
    composite = nebula.copy()
    for (cx, cy), sigma, amplitude in zip(centers, widths, amplitudes, strict=True):
        core = amplitude * np.exp(-0.5 * ((x - cx)**2 + (y - cy)**2) / sigma**2)
        composite += core[..., None]

    split = separate_stars_and_nebula(SceneImageSet("bright-blue-slope", composite))
    assert split.stars.count == len(centers)
    order = np.argsort(split.peak_xy[:, 1])
    np.testing.assert_allclose(split.peak_xy[order], centers, atol=0.2, rtol=0)
    for (cx, cy), amplitude in zip(centers, amplitudes, strict=True):
        np.testing.assert_allclose(split.starless[cy, cx], nebula[cy, cx], atol=0.25 * amplitude)
        assert np.min(split.stars_rgb[cy, cx]) > 0.75 * amplitude
    np.testing.assert_allclose(split.starless + split.stars_rgb, composite, atol=1e-6)


def test_volumetric_layers_fill_behind_dust_and_bright_ridges() -> None:
    rgb = np.full((112, 168, 3), (0.51, 0.38, 0.25), dtype=np.float32)
    rgb[:, 41:46] = (0.10, 0.08, 0.06)
    rgb[:, 107:110] = (0.88, 0.72, 0.49)
    config = VolumetricNebulaConfig(background_particles=450, midground_particles=900, foreground_particles=1400)
    volume = build_volumetric_nebula(rgb, config)
    volume.cloud.validate()
    assert volume.cloud.count == 2750
    for z, low, high in (
        (volume.cloud.positions[:450, 2], -0.95, -0.55),
        (volume.cloud.positions[450:1350, 2], -0.40, 0.20),
    ):
        assert z.min() >= low and z.max() <= high
        assert np.ptp(z) > 0.001
    # Any bright crest left in the backing image can reappear beside the
    # foreground ridge when their projections separate on the push-in.
    baseline = rgb[0, 100]
    assert np.max(np.abs(volume.bg_filled_starless[:, 107:110] - baseline)) < 0.04
    assert np.max(np.abs(volume.bg_filled_starless[:, 42:45] - baseline)) < 0.04
    assert volume.foreground_mask[56, 43] > volume.foreground_mask[56, 20] + 0.3
    assert np.max(np.abs(np.diff(volume.macro_depth, axis=1))) < 0.025

    x, y, z = volume.cloud.positions[1350:].T
    scale = (default_camera_z() - z) / default_camera_z()
    height, width = rgb.shape[:2]
    px = np.clip(np.rint(x / scale * height / 2 + width / 2 - 0.5).astype(int), 0, width - 1)
    py = np.clip(np.rint(-y / scale * height / 2 + height / 2 - 0.5).astype(int), 0, height - 1)
    offset = z - volume.macro_depth[py, px]
    ridge = offset[(107 <= px) & (px < 110)]
    dust = offset[(42 <= px) & (px < 45)]
    assert ridge.size and dust.size
    assert 0.12 <= np.median(ridge) <= 0.30
    assert 0.26 <= np.median(dust) <= 0.54
    assert np.median(dust) > np.median(ridge) + 0.07


def test_bright_ridge_has_no_strong_midground_ghost_on_the_push_in() -> None:
    height, width = 180, 270
    center = 181
    baseline = 0.35
    rgb = np.full((height, width, 3), (baseline, 0.27, 0.25), dtype=np.float32)
    ridge = np.exp(-0.5 * ((np.arange(width) - center) / 2.5)**2)
    rgb += ridge[None, :, None] * np.array([0.52, 0.39, 0.19])
    volume = build_volumetric_nebula(rgb, VolumetricNebulaConfig(25_000, 65_000, 42_000))

    shift, distance = 0.85, 1.40
    pose = CameraPose((shift, 0, distance), (shift, 0, 0))
    config = RenderConfig(width=540, height=360, normalize_alpha=True, alpha_floor=0.12, dolly_size_boost=0)
    with WgpuRenderer() as renderer:
        renderer.upload_scene(volume.cloud)
        profile = renderer.render_frame(pose, config)[150:210, :, 0].mean(axis=0)

    # Project the original ridge's midground ray into the offset push-in view.
    mid_z = volume.macro_depth[height // 2, center]
    home_z = default_camera_z()
    home_x = (center + 0.5 - width / 2) / (height / 2)
    mid_x = home_x * (1.0 - mid_z / home_z)
    mid_px = round(config.width / 2 + config.height / 2 * (mid_x - shift) * home_z / (distance - mid_z))
    main_contrast = profile.max() - baseline * 255
    ghost_contrast = profile[mid_px - 6:mid_px + 7].max() - baseline * 255
    assert main_contrast > 95
    assert ghost_contrast < 0.17 * main_contrast


def test_wgpu_stars_keep_their_cores_and_are_attenuated_by_nearer_particles() -> None:
    width = 129
    pixel_x = np.array([32, 64, 96])
    plane_x = 2.0 * (pixel_x + 0.5) / width - 1.0
    camera_z = default_camera_z()

    def rays(x: np.ndarray, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        scale = (camera_z - z) / camera_z
        return np.column_stack((x * scale, np.zeros_like(z), z)).astype(np.float32), scale

    cloud_z = np.repeat(np.array([0.35, -0.40]), 3)
    positions, scale = rays(np.tile(plane_x, 2), cloud_z)
    cloud = ParticleCloud(
        positions, np.full((6, 3), 0.10, dtype=np.float32),
        (scale * 0.18).astype(np.float32), np.repeat(np.array([0.70, 0.45], dtype=np.float32), 3),
        seed=4, aspect=1.0,
    )
    positions, scale = rays(plane_x, np.array([0.80, 0.0, -1.40]))
    stars = StarField(
        positions, np.tile(np.array([1, 0.6, 0.2], dtype=np.float32), (3, 1)),
        (scale * 10 / width).astype(np.float32), np.full(3, 0.70, dtype=np.float32),
        np.full(3, 0.25, dtype=np.float32), np.zeros(3, dtype=np.uint8), seed=1,
    )
    pose = build_nasa_flythrough_path().poses[0]
    config = RenderConfig(width=width, height=width, normalize_alpha=True)
    with WgpuRenderer() as renderer:
        renderer.upload_scene(cloud)
        baseline = renderer.render_frame(pose, config).astype(int)
        renderer.upload_scene(cloud, stars)
        output = renderer.render_frame(pose, config).astype(int)
        delta = output - baseline
        front, middle, back = delta[64, pixel_x, 0]
        assert front > 165 and 0.27 < middle / front < 0.34 and 0.14 < back / front < 0.19
        assert delta[64, 35, 0] < 0.12 * front
        assert delta[64, 32, 1] == pytest.approx(front * 0.6, abs=2)

        renderer.upload_scene(cloud, StarField(
            np.array([[0, 0, 1.20]], dtype=np.float32), stars.colors[:1], stars.radii[:1],
            stars.intensities[:1], stars.confidences[:1], stars.source_codes[:1], seed=1,
        ))
        lens_values = [
            renderer.render_frame(CameraPose((0, 0, z), (0, 0, 0)), config)[64, 64, 0]
            for z in (1.60, 1.41, 1.29, 1.10)
        ]
        assert lens_values[0] > lens_values[1] > lens_values[2] == lens_values[3]


def test_nasa_path_has_one_push_and_returns_exactly_to_home() -> None:
    path = build_nasa_flythrough_path()
    assert path.num_frames == 180 and path.fps == 30
    assert path.poses[0] == path.poses[-1]
    assert path.poses[0].up == (0.0, 1.0, 0.0)
    assert path.poses[90].eye[2] == pytest.approx(default_camera_z() * 0.48)
    assert path.poses[90].up != path.poses[0].up
    route = np.array([pose.eye for pose in path.poses])
    assert np.all(np.diff(route[:90, 0]) > 0)
    assert np.all(np.diff(route[:90, 2]) < 0)
    assert abs(route[89, 2] - route[88, 2]) < 0.01 * abs(route[45, 2] - route[44, 2])
