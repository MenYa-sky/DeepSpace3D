"""Regression tests for nebula maps, normalized splatting, and video export."""

from pathlib import Path
import sys

import numpy as np
from PIL import Image
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from deepskycraft import (
    DepthThicknessMaps,
    LocalEdit,
    NebulaDepthConfig,
    NebulaParticleConfig,
    ParticleCloud,
    RenderConfig,
    SceneImageSet,
    VideoWriter,
    build_nebula_particle_cloud,
    build_return_flythrough_path,
    default_camera_z,
    estimate_nebula_depth_and_thickness,
    save_depth_diagnostics,
)
from deepskycraft.renderers import WgpuRenderer


def test_depth_presets_foreground_dust_and_local_brush(tmp_path: Path) -> None:
    rgb = np.full((128, 165, 3), 0.02, dtype=np.float32)
    rgb[12:-12, 20:-20] = (0.56, 0.43, 0.32)
    rgb[12:-12, 81:84] = 0.035
    for preset in ("auto", "emission", "reflection", "dark_dust"):
        config = NebulaDepthConfig(preset=preset)
        maps = estimate_nebula_depth_and_thickness(rgb, config)
        for array, low, high in (
            (maps.depth, -config.depth_range / 2, config.depth_range / 2),
            (maps.thickness, config.thickness_min, config.thickness_max),
            (maps.density_weight, 0, 1),
            (maps.dust_mask, 0, 1),
        ):
            assert array.shape == rgb.shape[:2] and array.dtype == np.float32
            assert np.all((array >= low) & (array <= high))

    config = NebulaDepthConfig(preset="dark_dust")
    full = estimate_nebula_depth_and_thickness(rgb, config)
    no_lift = estimate_nebula_depth_and_thickness(
        rgb, NebulaDepthConfig(preset="dark_dust", dark_dust_foreground_boost=0)
    )
    assert full.dust_mask[64, 82] > 0.4
    assert full.depth[64, 82] > no_lift.depth[64, 82] + 0.10
    assert full.dust_mask[64, 0] < 0.01
    assert full.depth[64, 0] == no_lift.depth[64, 0]

    edit = LocalEdit(cx=0.5, cy=0.5, radius=0.05, depth_delta=0.04, thickness_delta=0.05)
    flat_rgb = np.full_like(rgb, 0.3)
    base = estimate_nebula_depth_and_thickness(flat_rgb)
    painted = estimate_nebula_depth_and_thickness(flat_rgb, edits=[edit])
    assert painted.depth[64, 82] - base.depth[64, 82] == pytest.approx(0.04, abs=0.001)
    assert painted.thickness[64, 82] - base.thickness[64, 82] == pytest.approx(0.05, abs=0.001)
    assert painted.depth[64, 0] == base.depth[64, 0]
    for file in save_depth_diagnostics(full, tmp_path / "星云诊断").values():
        with Image.open(file) as diagnostic:
            assert diagnostic.format == "PNG"
            assert diagnostic.size == (165, 128)


def test_multiscale_particles_are_deterministic_and_ray_aligned() -> None:
    height, width = 24, 36
    y, x = np.mgrid[:height, :width].astype(np.float32)
    rgb = np.stack(((x + 0.5) / width, (y + 0.5) / height, np.full_like(x, 0.3)), axis=-1)
    scene = SceneImageSet("rays", rgb)
    depth = np.full_like(x, 0.10)
    thickness = np.full_like(x, 0.24)
    maps = DepthThicknessMaps(depth, thickness, rgb[:, :, 0], np.zeros_like(x))
    config = NebulaParticleConfig(base_particles=173, detail_particles=307, seed=23)
    cloud = build_nebula_particle_cloud(scene, maps, config)
    repeat = build_nebula_particle_cloud(scene, maps, config)
    assert cloud.count == 480
    for attribute in ("positions", "colors", "sizes", "opacities"):
        np.testing.assert_array_equal(getattr(cloud, attribute), getattr(repeat, attribute))

    camera_z = default_camera_z(config.fov_y_deg)
    px, py, z = cloud.positions.T
    scale = (camera_z - z) / camera_z
    u = (1 + px / (scene.aspect * scale)) / 2
    v = (1 - py / scale) / 2
    np.testing.assert_allclose(cloud.colors[:, 0], np.clip(u, 0.5 / width, 1 - 0.5 / width), atol=1e-6)
    np.testing.assert_allclose(cloud.colors[:, 1], np.clip(v, 0.5 / height, 1 - 0.5 / height), atol=1e-6)
    detail_z = z[config.base_particles:]
    assert np.ptp(detail_z) > 0.20
    assert np.all(np.abs(detail_z - depth[0, 0]) <= thickness[0, 0] / 2)
    projected_radius = cloud.sizes / scale
    assert projected_radius[:173].min() > projected_radius[173:].max()


def test_normalized_wgpu_covers_edges_and_respects_occlusion() -> None:
    rgb = np.full((48, 72, 3), (0.65, 0.38, 0.22), dtype=np.float32)
    scene = SceneImageSet("coverage", rgb)
    cloud = build_nebula_particle_cloud(
        scene, estimate_nebula_depth_and_thickness(rgb),
        NebulaParticleConfig(base_particles=320, detail_particles=0),
    )
    path = build_return_flythrough_path(num_frames=5)
    config = RenderConfig(width=96, height=64, normalize_alpha=True)
    with WgpuRenderer() as renderer:
        renderer.upload_scene(cloud)
        first = renderer.render_frame(path.poses[0], config)
        renderer.render_frame(path.poses[2], config)
        last = renderer.render_frame(path.poses[-1], config)
        np.testing.assert_array_equal(first, last)
        assert np.max(np.abs(first.astype(np.float32) - rgb[0, 0] * 255)) < 3

        # The foreground is deliberately first in the uploaded data; drawing
        # it last is necessary for blue to dominate the central pixel.
        overlap = ParticleCloud(
            positions=np.array([[0, 0, 0.3], [0, 0, -0.3]], dtype=np.float32),
            colors=np.array([[0, 0, 1], [1, 0, 0]], dtype=np.float32),
            sizes=np.full(2, 0.4, dtype=np.float32),
            opacities=np.full(2, 0.8, dtype=np.float32),
            seed=5, aspect=1.0,
        )
        renderer.upload_scene(overlap)
        config = RenderConfig(width=65, height=65, normalize_alpha=True, background_rgb=(0, 0.2, 0))
        image = renderer.render_frame(path.poses[0], config)
        assert image[32, 32, 2] > 4 * int(image[32, 32, 0])
        np.testing.assert_array_equal(image[0, 0], [0, 51, 0])

        renderer.render_frame(path.poses[0], RenderConfig(width=48, height=48))
        np.testing.assert_array_equal(image, renderer.render_frame(path.poses[0], config))


def test_video_writer_encodes_and_retains_destination_on_failure(tmp_path: Path) -> None:
    out = tmp_path / "穿越" / "星云.mp4"
    with pytest.raises(ValueError, match="even"):
        VideoWriter(out, 33, 24)

    frame = np.full((24, 32, 3), 128, dtype=np.uint8)
    with VideoWriter(out, 32, 24, fps=30) as writer:
        writer.write_frame(frame[:, ::-1])
        writer.write_frame(frame)
        assert not out.exists()
    encoded = out.read_bytes()
    assert encoded[4:8] == b"ftyp"
    assert b"avc1" in encoded

    with pytest.raises(RuntimeError, match="FFmpeg exited"):
        with VideoWriter(out, 32, 24):
            pass
    assert out.read_bytes() == encoded
    assert list(out.parent.iterdir()) == [out]
