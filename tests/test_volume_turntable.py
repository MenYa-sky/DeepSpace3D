"""Coverage for wide-angle trajectories, volume feathering, and orbit renders."""

from dataclasses import replace
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from deepskycraft import (
    CameraPose,
    VolumeGridConfig,
    VolumeRenderConfig,
    WgpuVolumeRenderer,
    build_nebula_volume,
    build_volume_turntable_path,
    default_camera_z,
    look_at,
)


@pytest.mark.parametrize("sweep", [180.0, 360.0])
@pytest.mark.parametrize("num_frames", [180, 181])
def test_turntable_eases_out_and_returns_home(sweep: float, num_frames: int) -> None:
    fov, pullback, elevation = 50.0, 1.6, 14.0
    path = build_volume_turntable_path(num_frames, 24, fov, sweep, pullback, elevation, 5.0)
    camera_z = default_camera_z(fov)
    target = (0.0, 0.0, 0.0)
    home = CameraPose((0.0, 0.0, camera_z), target, fov_y_deg=fov)
    assert path.num_frames == num_frames
    assert path.fps == 24
    assert path.poses[0] == path.poses[-1] == home
    assert all(pose.target == target for pose in path.poses)
    assert all(np.isfinite(look_at(pose.eye, pose.target, pose.up)).all() for pose in path.poses)

    eyes = np.array([pose.eye for pose in path.poses])
    middle = num_frames // 2
    radii = np.linalg.norm(eyes, axis=1)
    assert radii.max() == pytest.approx(camera_z)
    assert radii[middle] == pytest.approx(min(0.46 * camera_z, 1.05))
    assert np.rad2deg(np.arcsin(eyes[:, 1] / radii)).max() == pytest.approx(elevation)
    azimuths = np.rad2deg(np.unwrap(np.arctan2(eyes[:, 0], eyes[:, 2])))
    yaw_steps = np.diff(azimuths)
    if sweep == 360.0:
        assert np.all(yaw_steps >= -1e-10)
        assert yaw_steps[middle] < 0.60 * yaw_steps.max()
        assert azimuths[-1] == pytest.approx(sweep)
        assert azimuths[middle] == pytest.approx(180.0, abs=2.0)
    else:
        assert azimuths[middle] == pytest.approx(sweep)
        assert path.poses == path.poses[::-1]
    assert np.max(np.abs(yaw_steps[[0, -1]])) < 0.01 * np.max(np.abs(yaw_steps))
    radial_steps = np.abs(np.diff(radii))
    assert radial_steps[[0, -1]].max() < 0.01 * radial_steps.max()


@pytest.mark.parametrize("kwargs", [
    {"num_frames": 3},
    {"fps": 0},
    {"sweep_deg": 0.0},
    {"sweep_deg": np.inf},
    {"pullback_scale": 0.0},
    {"pullback_scale": np.inf},
    {"elevation_deg": np.nan},
    {"roll_deg": np.inf},
])
def test_turntable_rejects_invalid_parameters(kwargs: dict[str, int | float]) -> None:
    with pytest.raises(ValueError):
        build_volume_turntable_path(**kwargs)


def test_turntable_scale_adjusts_the_interior_orbit() -> None:
    default = build_volume_turntable_path()
    tight = build_volume_turntable_path(pullback_scale=0.30)
    wide = build_volume_turntable_path(pullback_scale=1.60)
    assert default.num_frames == 360 and default.fps == 30
    radii = [np.linalg.norm(path.poses[path.num_frames // 2].eye) for path in (tight, default, wide)]
    np.testing.assert_allclose(radii, [0.30 * 1.05, 0.62 * 1.05, 1.05])


@pytest.fixture(scope="module")
def nebula_image() -> np.ndarray:
    y, x = np.mgrid[-1:1:48j, -1:1:72j]
    cloud = np.exp(-((x + 0.2) / 0.75)**2 - (y / 0.65)**2)
    ridge = np.exp(-((x - 0.15 - 0.3 * y**2) / 0.12)**2 - (y / 0.55)**2)
    dust = np.exp(-((x + 0.25 + 0.2 * y) / 0.13)**2)
    gas = cloud[..., None] * [0.24, 0.34, 0.46] + ridge[..., None] * [0.49, 0.23, 0.13]
    return (0.09 + gas * (1.0 - 0.72 * dust[..., None])).astype(np.float32)


def test_feather_tapers_all_axes_and_preserves_the_volume_core(nebula_image: np.ndarray) -> None:
    config = VolumeGridConfig(grid_long_edge=72, depth_slices=36)
    baseline = build_nebula_volume(nebula_image, config)
    feathered = build_nebula_volume(nebula_image, replace(config, edge_feather=0.18))

    core = tuple(slice(size // 3, 2 * size // 3) for size in baseline.emission.shape[:3])
    for name in ("emission", "absorption"):
        original = getattr(baseline, name)
        tapered = getattr(feathered, name)
        assert tapered.dtype == np.float32
        assert np.isfinite(tapered).all()
        assert np.all((tapered >= 0.0) & (tapered <= original))
        assert np.count_nonzero(original[core]) > 0
        np.testing.assert_array_equal(tapered[core], original[core])
        for axis in range(3):
            cross_section = list(core)
            cross_section[axis] = slice(None)
            section = tuple(cross_section)
            sum_axes = tuple(i for i in range(4) if i != axis)
            original_profile = original[section].sum(axis=sum_axes, dtype=np.float64)
            tapered_profile = tapered[section].sum(axis=sum_axes, dtype=np.float64)
            for edge in (slice(0, 4), slice(-1, -5, -1)):
                assert np.all(original_profile[edge] > 0.0)
                weights = tapered_profile[edge] / original_profile[edge]
                assert 0.0 < weights[0] < 0.1
                assert np.all(np.diff(weights) > 0.0)


@pytest.mark.parametrize("edge_feather", [-0.01, 0.46, np.nan])
def test_volume_grid_rejects_invalid_edge_feather(edge_feather: float) -> None:
    with pytest.raises(ValueError, match="edge_feather"):
        VolumeGridConfig(edge_feather=edge_feather)


@pytest.mark.parametrize("mode", ["pillar", "shell"])
def test_wgpu_renders_feathered_side_and_rear_views(mode: str, nebula_image: np.ndarray) -> None:
    height, width = nebula_image.shape[:2]
    volume = build_nebula_volume(
        nebula_image, VolumeGridConfig(grid_long_edge=width, depth_slices=32, mode=mode, edge_feather=0.18),
    )
    config = VolumeRenderConfig(width=width, height=height, step_count=96)
    with WgpuVolumeRenderer() as renderer:
        renderer.upload_scene(volume)
        frames = [
            renderer.render_frame(build_volume_turntable_path(num_frames=9, sweep_deg=sweep).poses[4], config)
            for sweep in (90.0, 180.0)
        ]

    for frame in frames:
        assert frame.shape == nebula_image.shape
        assert np.isfinite(frame).all()
        assert np.ptp(frame.astype(np.float32).mean(axis=-1)) > 20.0
    assert np.abs(frames[0].astype(np.float32) - frames[1]).mean() > 2.0
