"""POC-12 coverage for the safe camera, resized astrometry and 4K output."""

from pathlib import Path
import sys
import time

from astropy.wcs import WCS
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from deepskycraft import (
    CameraPose,
    NebulaVolume,
    VolumeRenderConfig,
    WgpuVolumeRenderer,
    build_safe_cinematic_path,
    default_camera_z,
)
from deepskycraft.camera_paths import pose_stays_within_frustum
from scripts.render_poc_video import _scale_wcs


def test_cinematic_path_sweeps_and_contains_every_corner() -> None:
    aspect = 1.5
    lower, upper = (-2.12, -1.42, -0.8), (2.12, 1.42, 0.8)
    margin = 0.02
    focus = (2.0, -1.0)
    path = build_safe_cinematic_path(
        aspect=aspect, orbit_x_deg=45.0, orbit_y_deg=18.0, focus_xy=focus,
        bounds_min=lower, bounds_max=upper, margin=margin,
    )
    camera_z = default_camera_z()
    home = CameraPose((0.0, 0.0, camera_z), (0.0, 0.0, 0.0))
    assert path.num_frames == 300 and path.fps == 30
    assert path.poses[0] == path.poses[-1] == home
    mid = path.poses[path.num_frames // 2]
    assert 0.0 < mid.target[0] < focus[0]
    assert upper[2] < mid.eye[2] < camera_z
    assert mid.up != home.up
    eyes = np.asarray([pose.eye for pose in path.poses])
    speed = np.linalg.norm(np.diff(eyes, axis=0), axis=1)
    assert speed[[0, -1]].max() < 0.01 * speed.max()
    assert speed[148:151].min() > 0.01 * speed.max()

    for pose in path.poses:
        assert pose_stays_within_frustum(pose, aspect, lower, upper, margin)
        eye = np.array(pose.eye)
        forward = np.asarray(pose.target) - eye
        forward /= np.linalg.norm(forward)
        right = np.cross(forward, pose.up)
        right /= np.linalg.norm(right)
        up = np.cross(right, forward)
        for sx, sy in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
            ray = forward + (sx * aspect * right + sy * up) / default_camera_z(pose.fov_y_deg)
            for z in (lower[2], 0.0, upper[2]):
                distance = (z - eye[2]) / ray[2]
                assert distance > 0.0
                hit = (eye + distance * ray)[:2]
                assert np.all(hit > np.asarray(lower[:2]) + margin)
                assert np.all(hit < np.asarray(upper[:2]) - margin)


def test_cinematic_path_validates_home_and_default_envelope() -> None:
    path = build_safe_cinematic_path(num_frames=5)
    assert path.poses[2].eye[2] < path.poses[0].eye[2]
    assert not pose_stays_within_frustum(
        path.poses[0], 1.5, (-1.5, -1.0, 0.0), (1.5, 1.0, 0.0), 0.0,
    )
    with pytest.raises(ValueError, match="exact home"):
        build_safe_cinematic_path(
            bounds_min=(-1.5, -1.0, 0.0), bounds_max=(1.5, 1.0, 0.0),
        )


@pytest.mark.parametrize(
    ("use_cd", "working_size"), [(True, (400, 300)), (False, (379, 284))],
)
def test_scaled_wcs_preserves_icrs_at_resized_pixel_centers(
    use_cd: bool, working_size: tuple[int, int],
) -> None:
    original_size = (800, 600)
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    wcs.wcs.crval = [314.33, 44.19]
    wcs.wcs.crpix = [382.1, 288.7]
    rotation = np.array([[0.8, -0.6], [0.6, 0.8]])
    scales = np.array([-0.00062, 0.00060])
    if use_cd:
        wcs.wcs.cd = scales[:, None] * rotation
    else:
        wcs.wcs.cdelt = scales
        wcs.wcs.pc = rotation
    wcs.pixel_shape = original_size

    positions = np.array([[0.0, 0.0], [251.25, 147.4], [working_size[0] - 1, working_size[1] - 1]])
    original_positions = (positions + 0.5) * np.asarray(original_size) / working_size - 0.5
    expected = wcs.pixel_to_world(*original_positions.T).icrs
    scaled = _scale_wcs(wcs, original_size, working_size)
    assert scaled.pixel_shape == working_size and wcs.pixel_shape == original_size
    np.testing.assert_array_equal(wcs.wcs.crpix, [382.1, 288.7])
    assert np.max(expected.separation(scaled.pixel_to_world(*positions.T).icrs).arcsec) < 1e-8


def test_safe_cinematic_volume_renders_4k_without_black_strips() -> None:
    width, height = 3840, 2160
    aspect = width / height
    emission = np.full((8, 24, 32, 3), 0.2, dtype=np.float32)
    volume = NebulaVolume(
        emission, np.full_like(emission, 0.1),
        (-1.35 * aspect, -1.35, -0.6), (1.35 * aspect, 1.35, 0.6),
        np.zeros(3, dtype=np.float32), np.ones((24, 32), dtype=np.float32),
        aspect, 45.0, 42,
    )
    mid_pose = build_safe_cinematic_path(
        num_frames=5, aspect=aspect, orbit_x_deg=45.0, focus_xy=(0.9, -0.42),
        bounds_min=volume.bounds_min, bounds_max=volume.bounds_max,
    ).poses[2]
    with WgpuVolumeRenderer() as renderer:
        renderer.upload_scene(volume)
        start = time.perf_counter()
        frame = renderer.render_frame(mid_pose, VolumeRenderConfig(width, height, step_count=48))
        elapsed = time.perf_counter() - start
    assert frame.shape == (height, width, 3) and frame.dtype == np.uint8
    assert np.isfinite(frame).all()
    assert np.any(frame != 0, axis=2).all()
    assert elapsed < 10.0
