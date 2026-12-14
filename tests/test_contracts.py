"""Unit tests for POC-03 unified data contracts, loader, and baseline scene."""

from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from deepskycraft import (
    ParticleCloud,
    build_baseline_particle_cloud,
    build_return_flythrough_path,
    default_camera_z,
    load_sample_dir,
    look_at,
    perspective,
)


@pytest.mark.parametrize("z_zero_to_one", [False, True])
def test_frame0_ray_projection_alignment(z_zero_to_one: bool) -> None:
    """Particles placed along the frame-0 camera ray must project back to exact NDC."""
    fov_y = 45.0
    aspect = 1.5
    cam_z = default_camera_z(fov_y)

    view = look_at((0.0, 0.0, cam_z), (0.0, 0.0, 0.0), (0.0, 1.0, 0.0))
    proj = perspective(fov_y, aspect, near=0.05, far=50.0, z_zero_to_one=z_zero_to_one)
    mvp = proj @ view

    # Sample nominal plane coordinates (x0, y0) and varying depths z.
    pts_x0 = np.array([-aspect, 0.0, aspect * 0.5, -aspect * 0.25], dtype=np.float64)
    pts_y0 = np.array([-1.0, 0.0, 0.75, -0.5], dtype=np.float64)
    zs = np.array([-0.4, 0.0, 0.35, 0.6], dtype=np.float64)

    for x0, y0, z in zip(pts_x0, pts_y0, zs):
        scale = (cam_z - z) / cam_z
        pos = np.array([x0 * scale, y0 * scale, z, 1.0], dtype=np.float32)
        clip = mvp @ pos
        ndc = clip[:3] / clip[3]

        expected_x_ndc = x0 / aspect
        expected_y_ndc = y0
        assert abs(float(ndc[0]) - expected_x_ndc) < 1e-5
        assert abs(float(ndc[1]) - expected_y_ndc) < 1e-5
        if z_zero_to_one:
            assert 0.0 <= float(ndc[2]) <= 1.0
        else:
            assert -1.0 <= float(ndc[2]) <= 1.0


def test_return_flythrough_path_starts_and_ends_at_origin_view() -> None:
    path = build_return_flythrough_path(num_frames=60, fov_y_deg=45.0)
    assert path.num_frames == 60
    assert path.poses[0] == path.poses[-1]
    assert path.poses[0].eye == (0.0, 0.0, pytest.approx(default_camera_z(45.0)))
    # Midpoint must dolly closer than start.
    mid = path.poses[30]
    assert mid.eye[2] < path.poses[0].eye[2]


def test_real_sample_loading_and_deterministic_cloud(tmp_path: Path) -> None:
    sample_dir = ROOT / "datasets" / "samples" / "ngc7000"
    assert sample_dir.is_dir(), f"Missing sample dir: {sample_dir}"

    image_set = load_sample_dir(sample_dir, max_dim=512)
    assert image_set.composite.dtype == np.float32
    assert max(image_set.width, image_set.height) == 512
    assert 0.0 <= float(image_set.composite.min()) <= float(image_set.composite.max()) <= 1.0

    cloud_a = build_baseline_particle_cloud(image_set, max_particles=8000, seed=123)
    cloud_b = build_baseline_particle_cloud(image_set, max_particles=8000, seed=123)

    assert cloud_a.count == 8000
    np.testing.assert_array_equal(cloud_a.positions, cloud_b.positions)
    np.testing.assert_array_equal(cloud_a.colors, cloud_b.colors)
    np.testing.assert_array_equal(cloud_a.sizes, cloud_b.sizes)
    np.testing.assert_array_equal(cloud_a.opacities, cloud_b.opacities)

    # Round-trip serialization check.
    npz_path = cloud_a.save_npz(tmp_path / "cloud.npz")
    loaded = ParticleCloud.load_npz(npz_path)
    np.testing.assert_array_equal(cloud_a.positions, loaded.positions)
    assert loaded.seed == cloud_a.seed
    assert loaded.aspect == pytest.approx(cloud_a.aspect)
