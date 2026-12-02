"""Deterministic baseline 3D particle scene & return flythrough path (POC-03).

This module provides a fast, reproducible proxy depth/thickness + ray-aligned
particle cloud so POC-07 can benchmark ModernGL vs wgpu-py on identical 3D data
before full POC-04..06 nebula depth/thickness algorithms are built.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from .contracts import CameraPath, CameraPose, ParticleCloud, SceneImageSet, default_camera_z


def estimate_proxy_depth_and_thickness(
    rgb: np.ndarray,
    depth_range: float = 0.65,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute a fast multi-scale luminance/structure proxy depth & thickness map.

    Returns:
        depth: (H, W) float32 in [-depth_range/2, +depth_range/2] (+Z is closer)
        thickness: (H, W) float32 in [0.05, 0.25]
    """
    luma = (0.2126 * rgb[:, :, 0] + 0.7152 * rgb[:, :, 1] + 0.0722 * rgb[:, :, 2]).astype(
        np.float32
    )
    h, w = luma.shape
    k_large = max(3, int(min(h, w) * 0.08) | 1)
    k_med = max(3, int(min(h, w) * 0.025) | 1)

    broad = cv2.GaussianBlur(luma, (k_large, k_large), 0)
    medium = cv2.GaussianBlur(luma, (k_med, k_med), 0)
    local_detail = np.clip(medium - broad, -0.5, 0.5)

    # Combine broad glow and local ridge prominence into normalized [0, 1] relief.
    raw = 0.65 * broad + 0.35 * np.clip(medium + 0.6 * local_detail, 0.0, 1.0)
    p5, p95 = float(np.percentile(raw, 5)), float(np.percentile(raw, 95))
    denom = max(p95 - p5, 1e-5)
    norm = np.clip((raw - p5) / denom, 0.0, 1.0)

    depth = ((norm - 0.5) * depth_range).astype(np.float32)
    thickness = (0.05 + 0.20 * (0.5 * norm + 0.5 * np.clip(np.abs(local_detail) * 4.0, 0.0, 1.0))).astype(
        np.float32
    )
    return depth, thickness


def build_baseline_particle_cloud(
    image_set: SceneImageSet,
    max_particles: int = 120_000,
    seed: int = 42,
    fov_y_deg: float = 45.0,
    depth_range: float = 0.65,
) -> ParticleCloud:
    """Build a deterministic ray-aligned 3D ParticleCloud from a SceneImageSet.

    Every particle sampled from nominal plane coordinate (x0, y0) at depth z is
    placed along the frame-0 camera ray:
        scale = (camera_z - z) / camera_z
        x = x0 * scale, y = y0 * scale
    guaranteeing exact geometric alignment with the original photo at frame 0.
    """
    src = image_set.starless if image_set.starless is not None else image_set.composite
    h, w, _ = src.shape
    aspect = w / float(h)
    camera_z = default_camera_z(fov_y_deg)

    depth_map, thickness_map = estimate_proxy_depth_and_thickness(src, depth_range=depth_range)

    # Importance weights: denser sampling on visible nebula/structures, sparser on empty sky.
    luma = 0.2126 * src[:, :, 0] + 0.7152 * src[:, :, 1] + 0.0722 * src[:, :, 2]
    grad_x = cv2.Sobel(luma, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(luma, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.sqrt(grad_x * grad_x + grad_y * grad_y)

    weights = 0.03 + 0.72 * np.power(np.clip(luma, 0.0, 1.0), 0.75) + 0.25 * np.clip(grad_mag * 2.5, 0.0, 1.0)
    flat_w = weights.reshape(-1).astype(np.float64)
    probs = flat_w / flat_w.sum()

    n_pixels = h * w
    n_samples = min(max_particles, n_pixels)
    rng = np.random.default_rng(seed)
    indices = rng.choice(n_pixels, size=n_samples, replace=False, p=probs)

    rows = indices // w
    cols = indices % w

    # Subpixel jitter within the pixel footprint to prevent regular grid aliasing.
    u = (cols.astype(np.float64) + rng.uniform(0.0, 1.0, size=n_samples)) / float(w)
    v = (rows.astype(np.float64) + rng.uniform(0.0, 1.0, size=n_samples)) / float(h)

    # Nominal plane coordinates at z=0: x0 in [-aspect, +aspect], y0 in [-1, +1] (+Y up).
    x0 = (u * 2.0 - 1.0) * aspect
    y0 = 1.0 - v * 2.0

    z_base = depth_map[rows, cols].astype(np.float64)
    thick = thickness_map[rows, cols].astype(np.float64)
    z = z_base + rng.normal(0.0, 0.25, size=n_samples) * thick
    z = np.clip(z, -depth_range * 0.75, min(depth_range * 0.75, camera_z * 0.45))

    # Ray alignment from frame-0 camera (0, 0, camera_z) through (x0, y0, 0).
    scale = (camera_z - z) / camera_z
    x = x0 * scale
    y = y0 * scale

    positions = np.stack([x, y, z], axis=1).astype(np.float32)
    colors = np.clip(src[rows, cols], 0.0, 1.0).astype(np.float32)

    # Particle world-space radius scales with average spacing & local perspective scale.
    plane_area = (2.0 * aspect) * 2.0
    avg_spacing = math.sqrt(plane_area / float(n_samples))
    density_boost = np.clip(1.0 / np.sqrt(np.maximum(probs[indices] * n_pixels, 0.15)), 0.7, 2.2)
    sizes = (avg_spacing * 1.45 * density_boost * scale).astype(np.float32)

    # Opacity modulated gently by luminance so dark background particles stay subtle.
    sampled_luma = luma[rows, cols]
    opacities = np.clip(0.18 + 0.52 * np.power(np.clip(sampled_luma, 0.0, 1.0), 0.6), 0.05, 0.85).astype(
        np.float32
    )

    return ParticleCloud(
        positions=positions,
        colors=colors,
        sizes=sizes,
        opacities=opacities,
        seed=seed,
        aspect=aspect,
        fov_y_deg=fov_y_deg,
    )


def build_return_flythrough_path(
    num_frames: int = 60,
    fov_y_deg: float = 45.0,
    dolly_fraction: float = 0.28,
    sway_x: float = 0.14,
    sway_y: float = 0.06,
    fps: int = 30,
) -> CameraPath:
    """Create a smooth trajectory: original view -> fly-in arc -> exact original view."""
    if num_frames < 2:
        raise ValueError(f"num_frames must be >= 2, got {num_frames}")

    cam_z = default_camera_z(fov_y_deg)
    poses: list[CameraPose] = []
    for i in range(num_frames):
        t = i / float(num_frames - 1)  # 0.0 -> 1.0
        # Smooth bell envelope: 0 at t=0 and t=1, peak 1.0 at t=0.5.
        envelope = 0.5 * (1.0 - math.cos(2.0 * math.pi * t))
        # Lateral figure/arc that is exactly 0 at t=0 and t=1.
        arc_x = math.sin(2.0 * math.pi * t) * sway_x * math.sin(math.pi * t)
        arc_y = math.sin(math.pi * t) * sway_y * envelope

        eye = (
            float(arc_x),
            float(arc_y),
            float(cam_z * (1.0 - dolly_fraction * envelope)),
        )
        poses.append(
            CameraPose(
                eye=eye,
                target=(0.0, 0.0, 0.0),
                up=(0.0, 1.0, 0.0),
                fov_y_deg=fov_y_deg,
            )
        )

    # Guarantee exact equality for frame 0 and final frame (avoid floating-point -0.0).
    start_pose = CameraPose(
        eye=(0.0, 0.0, float(cam_z)),
        target=(0.0, 0.0, 0.0),
        up=(0.0, 1.0, 0.0),
        fov_y_deg=fov_y_deg,
    )
    poses[0] = start_pose
    poses[-1] = start_pose
    return CameraPath(poses=poses, fps=fps)
