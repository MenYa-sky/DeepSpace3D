"""Regression coverage for the emission–absorption volume and orbit renderer."""

from dataclasses import replace
from itertools import combinations
from pathlib import Path
import sys

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from deepskycraft import (
    CameraPose,
    NebulaVolume,
    StarField,
    VolumeGridConfig,
    VolumeRenderConfig,
    WgpuVolumeRenderer,
    build_nebula_volume,
    build_volume_orbit_path,
    default_camera_z,
    look_at,
    perspective,
)


@pytest.fixture(scope="module")
def gas_and_dust() -> np.ndarray:
    """A diffuse blue cloud, a warm curved ridge, and a dark dust lane."""
    y, x = np.mgrid[-1:1:64j, -1:1:96j]
    cloud = np.exp(-((x + 0.26) / 0.46) ** 2 - ((y - 0.12) / 0.60) ** 2)
    ridge = np.exp(-((x - 0.24 - 0.22 * y**2) / 0.095) ** 2 - (y / 0.52) ** 2)
    dust = np.exp(-((x + 0.10 + 0.33 * y) / 0.085) ** 2 - (y / 0.60) ** 2)
    gas = cloud[..., None] * [0.24, 0.36, 0.54] + ridge[..., None] * [0.65, 0.36, 0.18]
    sky = np.array([0.065, 0.085, 0.105])
    return (sky + gas * (1.0 - 0.78 * dust[..., None])).astype(np.float32)


def test_volume_grids_are_finite_repeatable_and_mode_specific(gas_and_dust: np.ndarray) -> None:
    config = VolumeGridConfig(grid_long_edge=72, depth_slices=24, seed=9, mode="field")
    volumes = {
        mode: build_nebula_volume(gas_and_dust, replace(config, mode=mode))
        for mode in ("field", "shell", "pillar")
    }
    for mode, volume in volumes.items():
        assert volume.mode == mode
        assert volume.emission.ndim == 4 and volume.emission.shape[-1] == 3
        assert volume.emission.shape[0] == config.depth_slices
        assert volume.emission.shape == volume.absorption.shape
        assert volume.emission.shape[1:3] == (48, 72)
        for coefficients in (volume.emission, volume.absorption):
            assert coefficients.dtype == np.float32
            assert np.isfinite(coefficients).all()
            assert coefficients.min() >= 0.0
            assert coefficients.max() > 0.0
        assert volume.aspect == pytest.approx(gas_and_dust.shape[1] / gas_and_dust.shape[0])
        assert volume.fov_y_deg == config.fov_y_deg
        assert volume.seed == config.seed
        assert volume.background_rgb.shape == (3,)
        assert volume.photo_detail.shape == gas_and_dust.shape[:2]
        assert volume.background_rgb.dtype == volume.photo_detail.dtype == np.float32
        assert np.isfinite(volume.background_rgb).all()
        assert np.isfinite(volume.photo_detail).all()
        minimum, maximum = np.asarray(volume.bounds_min), np.asarray(volume.bounds_max)
        assert minimum.shape == maximum.shape == (3,)
        assert np.isfinite(minimum).all() and np.isfinite(maximum).all()
        assert np.all(maximum > minimum)

    original = volumes["field"]
    repeat = build_nebula_volume(gas_and_dust, config)
    for name in ("emission", "absorption", "background_rgb", "photo_detail", "bounds_min", "bounds_max"):
        np.testing.assert_array_equal(getattr(original, name), getattr(repeat, name))
    for (mode_a, a), (mode_b, b) in combinations(volumes.items(), 2):
        assert not np.array_equal(a.emission, b.emission), (mode_a, mode_b)
        assert not np.array_equal(a.absorption, b.absorption), (mode_a, mode_b)


def test_render_matches_home_view_and_changes_along_orbit(gas_and_dust: np.ndarray) -> None:
    height, width = gas_and_dust.shape[:2]
    volume = build_nebula_volume(gas_and_dust, VolumeGridConfig(grid_long_edge=width, depth_slices=32))
    path = build_volume_orbit_path(num_frames=31, fov_y_deg=volume.fov_y_deg)
    oblique_pose = path.poses[path.num_frames // 2]
    config = VolumeRenderConfig(width=width, height=height, step_count=96)
    with WgpuVolumeRenderer() as renderer:
        renderer.upload_scene(volume)
        home = renderer.render_frame(path.poses[0], config)
        oblique = renderer.render_frame(oblique_pose, config)
        returned = renderer.render_frame(path.poses[-1], config)

    for image in (home, oblique, returned):
        assert image.shape == gas_and_dust.shape
        assert image.dtype == np.uint8
    np.testing.assert_array_equal(home, returned)
    mse = float(np.mean((home.astype(np.float32) / 255.0 - gas_and_dust) ** 2))
    psnr = -10.0 * np.log10(mse) if mse > 0.0 else np.inf
    assert psnr >= 26.0, f"Home view PSNR: {psnr:.2f} dB"
    mae = float(np.abs(oblique.astype(np.float32) - home).mean())
    assert mae > 2.5, f"Oblique frame changed by only {mae:.2f} levels"
    assert np.all(oblique.max(axis=-1) > 0), "Oblique frame contains black gaps"
    assert np.ptp(oblique.astype(np.float32).mean(axis=-1)) > 20.0
    # Compare with the same camera move applied to a flat photograph at Z=0.
    projection = perspective(oblique_pose.fov_y_deg, width / height, oblique_pose.near, oblique_pose.far)
    view_projection = projection @ look_at(oblique_pose.eye, oblique_pose.target, oblique_pose.up)
    image_to_plane = np.array([[2 / height, 0, (1 - width) / height],
                               [0, -2 / height, (height - 1) / height], [0, 0, 1]])
    ndc_to_image = np.array([[width / 2, 0, (width - 1) / 2],
                             [0, -height / 2, (height - 1) / 2], [0, 0, 1]])
    planar_motion = ndc_to_image @ view_projection[np.ix_([0, 1, 3], [0, 1, 3])] @ image_to_plane
    flat = cv2.warpPerspective(home, planar_motion, (width, height))
    core = np.s_[height // 4:3 * height // 4, width // 4:3 * width // 4]
    parallax_mae = float(np.abs(oblique[core].astype(np.float32) - flat[core]).mean())
    assert parallax_mae > 1.0, f"Oblique image closely resembles a flat reprojection: {parallax_mae:.2f}"


def test_nebula_extinguishes_a_background_star() -> None:
    width = 97
    volume = NebulaVolume(
        emission=np.zeros((16, 16, 16, 3), dtype=np.float32),
        absorption=np.ones((16, 16, 16, 3), dtype=np.float32),
        bounds_min=(-1.0, -1.0, -0.5),
        bounds_max=(1.0, 1.0, 0.5),
        background_rgb=np.full(3, 0.025, dtype=np.float32),
        photo_detail=np.ones((16, 16), dtype=np.float32),
        aspect=1.0,
        fov_y_deg=45.0,
        seed=9,
    )
    camera_z = default_camera_z(volume.fov_y_deg)
    pose = CameraPose((0.0, 0.0, camera_z), (0.0, 0.0, 0.0), fov_y_deg=volume.fov_y_deg)
    config = VolumeRenderConfig(width=width, height=width, step_count=96, detail_strength=0.0)
    patch = slice(width // 2 - 6, width // 2 + 7)

    with WgpuVolumeRenderer() as renderer:
        renderer.upload_scene(volume)
        baseline = renderer.render_frame(pose, config)[patch, patch, 0].astype(np.float32)
        flux = []
        for z in (0.75, -0.75):
            # Keep the projected radius fixed at both distances from the camera.
            radius = (8.0 / width) * (camera_z - z) / camera_z
            star = StarField(
                positions=np.array([[0.0, 0.0, z]], dtype=np.float32),
                colors=np.array([[0.80, 0.63, 0.46]], dtype=np.float32),
                radii=np.array([radius], dtype=np.float32),
                intensities=np.array([0.75], dtype=np.float32),
                confidences=np.full(1, 0.25, dtype=np.float32),
                source_codes=np.zeros(1, dtype=np.uint8),
                seed=9,
            )
            renderer.upload_scene(volume, star)
            image = renderer.render_frame(pose, config)
            flux.append(float((image[patch, patch, 0] - baseline).sum()))

    front, back = flux
    assert front > 100.0, f"Foreground star signal: {front:.1f}"
    assert 0.10 < back / front < 0.80, f"Background-to-foreground star signal: {back / front:.3f}"


@pytest.mark.parametrize("num_frames", [31, 32])
def test_orbit_eases_into_a_symmetric_retrace(num_frames: int) -> None:
    fov = 52.0
    path = build_volume_orbit_path(num_frames=num_frames, fps=24, fov_y_deg=fov)
    home = CameraPose((0.0, 0.0, default_camera_z(fov)), (0.0, 0.0, 0.0), fov_y_deg=fov)
    assert path.num_frames == num_frames
    assert path.fps == 24
    assert path.poses[0] == path.poses[-1] == home

    for name in ("eye", "target", "up"):
        values = np.asarray([getattr(pose, name) for pose in path.poses])
        assert np.isfinite(values).all()
        np.testing.assert_allclose(values, values[::-1], rtol=0.0, atol=1e-10)

    eyes = np.asarray([pose.eye for pose in path.poses])
    middle = (num_frames - 1) // 2
    assert np.linalg.norm(eyes[middle]) < np.linalg.norm(eyes[0])
    assert np.linalg.norm(eyes[middle, :2]) > 0.05
    assert path.poses[middle].up != home.up
    steps = np.linalg.norm(np.diff(eyes[: middle + 1], axis=0), axis=1)
    assert steps[0] < 0.2 * steps.max()
    assert steps[-1] < 0.2 * steps.max()
