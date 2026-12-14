"""Tests for full-resolution cloud relief, optical color, and stellar extinction."""

from dataclasses import replace
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from deepskycraft import (
    HdCloudConfig,
    HdCloudRenderConfig,
    NebulaDepthConfig,
    StarField,
    WgpuHdCloudRenderer,
    build_hd_nebula_cloud,
    build_safe_cinematic_path,
    default_camera_z,
    estimate_nebula_depth_and_thickness,
)
from deepskycraft.nebula_depth import _guided_filter


def test_guided_depth_keeps_step_sharper_than_gaussian() -> None:
    guide = np.full((100, 160), 0.17, dtype=np.float32)
    guide[:, 80:] = 0.74
    depth = (guide - 0.45) * 0.80
    guided = _guided_filter(guide, depth, 8, 0.00035)
    gaussian = cv2.GaussianBlur(depth, (0, 0), 4)
    assert guided[50, 80] - guided[50, 79] > 4 * (gaussian[50, 80] - gaussian[50, 79])


def test_warm_and_cool_emission_separate_at_equal_luminance() -> None:
    rgb = np.empty((96, 160, 3), dtype=np.float32)
    rgb[:, :80] = (0.76, 0.36, 0.12)
    # Match OpenCV luminance across both bands.
    level = float(rgb[0, 0] @ np.array([0.299, 0.587, 0.114]))
    rgb[:, 80:] = (0.17, (level - 0.299 * 0.17 - 0.114 * 0.80) / 0.587, 0.80)
    plain = estimate_nebula_depth_and_thickness(rgb, NebulaDepthConfig(chromatic_layering=0, chromatic_weight=0))
    layered = estimate_nebula_depth_and_thickness(rgb, NebulaDepthConfig(chromatic_weight=0))
    assert abs(plain.depth[40, 40] - plain.depth[40, 120]) < 0.001
    assert layered.depth[40, 40] - layered.depth[40, 120] > 0.075
    np.testing.assert_array_equal(plain.thickness, layered.thickness)


def test_star_depletion_strengthens_one_of_two_dark_lanes() -> None:
    rgb = np.full((200, 280, 3), 0.42, dtype=np.float32)
    rgb[52:148, 35:105] = rgb[52:148, 175:245] = 0.23
    x, y = np.meshgrid(np.arange(3, 280, 6), np.arange(3, 200, 6))
    stars = np.stack((x, y), axis=-1)[~((x > 23) & (x < 116) & (y > 38) & (y < 162))]
    photo = estimate_nebula_depth_and_thickness(rgb)
    combined = estimate_nebula_depth_and_thickness(rgb, star_xy=stars)
    assert combined.dust_mask[100, 70] > photo.dust_mask[100, 70] + 0.17
    assert combined.dust_mask[100, 70] > combined.dust_mask[100, 210] + 0.17


def _photo() -> np.ndarray:
    y, x = np.mgrid[:180, :256]
    texture = 0.040 * np.sin(2 * np.pi * x / 5.0) * np.cos(2 * np.pi * y / 7.0)
    ridge = 0.32 * np.exp(-((x - 121 - 0.35 * (y - 90)) / 17.0)**2)
    dust = 0.28 * np.exp(-((x - 90 - 0.18 * (y - 90)) / 8.0)**2)
    return np.stack((
        0.34 + texture + ridge - dust,
        0.32 + texture + 0.56 * ridge - 0.78 * dust,
        0.37 + texture - 0.15 * ridge - 0.72 * dust,
    ), axis=-1).astype(np.float32)


def _one_star(u: float, v: float, z: float, aspect: float, home_z: float) -> StarField:
    scale = 1.0 - z / home_z
    return StarField(
        positions=np.array([[(2 * u - 1) * aspect * scale, (1 - 2 * v) * scale, z]], dtype=np.float32),
        colors=np.ones((1, 3), dtype=np.float32), radii=np.array([0.08 * scale], dtype=np.float32),
        intensities=np.full(1, 0.45, dtype=np.float32), confidences=np.ones(1, dtype=np.float32),
        source_codes=np.zeros(1, dtype=np.uint8), seed=2,
    )


def test_hd_gpu_fidelity_zoom_coverage_and_stellar_dust_occlusion() -> None:
    rgb = _photo()
    h, w = rgb.shape[:2]
    cloud = build_hd_nebula_cloud(rgb, config=HdCloudConfig(mesh_long_edge=96))
    active = cloud.foreground_alpha > 0.15
    assert np.any(active)
    np.testing.assert_allclose(cloud.front_depth[active] - 0.5 * cloud.front_thickness[active],
                               cloud.main_depth[active] + 0.5 * cloud.main_thickness[active], atol=1e-6)
    config = HdCloudRenderConfig(width=w, height=h)
    path = build_safe_cinematic_path(
        num_frames=5, aspect=cloud.aspect, dolly_fraction=0.46, focus_xy=(0.07, 0.04),
        bounds_min=cloud.bounds_min, bounds_max=cloud.bounds_max,
    )
    home, peak = path.poses[0], path.poses[2]
    home_z = default_camera_z(cloud.fov_y_deg)
    assert peak.eye[2] < 0.60 * home_z
    row, col = np.unravel_index(np.argmin(cloud.dust_transmittance), (h, w))
    u, v = (col + 0.5) / w, (row + 0.5) / h

    with WgpuHdCloudRenderer() as renderer:
        renderer.upload_scene(cloud)
        first = renderer.render_frame(home, config)
        zoom = renderer.render_frame(peak, config)
        np.testing.assert_array_equal(first, renderer.render_frame(path.poses[-1], config))
        assert cv2.PSNR(first, np.rint(255 * rgb).astype(np.uint8)) >= 32.0
        assert not np.any(np.all(first == 0, axis=2))
        assert not np.any(np.all(zoom == 0, axis=2))

        def texture_gradient(image: np.ndarray) -> float:
            # Suppress large-scale cloud contrast and measure the resolved ripples.
            luma = cv2.cvtColor(image[25:-25, 155:-12].astype(np.float32), cv2.COLOR_RGB2GRAY)
            detail = luma - cv2.GaussianBlur(luma, (0, 0), 2.0)
            return float(np.sqrt(np.mean(np.diff(detail, axis=1)**2)))

        single = replace(cloud, config=replace(cloud.config, depth_samples=1, foreground_samples=1))
        renderer.upload_scene(single)
        sharp_zoom = renderer.render_frame(peak, config)
        assert texture_gradient(zoom) > 0.82 * texture_gradient(sharp_zoom)
        assert texture_gradient(zoom) > 2.0
        behind = _one_star(u, v, cloud.bounds_min[2] - 0.35, cloud.aspect, home_z)
        in_front = _one_star(u, v, cloud.bounds_max[2] + 0.20, cloud.aspect, home_z)
        renderer.upload_scene(cloud, behind)
        dim = renderer.render_frame(home, config)[row, col].astype(float)
        renderer.upload_scene(cloud, in_front)
        bright = renderer.render_frame(home, config)[row, col].astype(float)
        background = first[row, col].astype(float)
        assert np.mean(bright - background) > 65
        assert 0 < np.mean(dim - background) < 0.55 * np.mean(bright - background)
