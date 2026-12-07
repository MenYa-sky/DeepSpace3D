"""Photo-sampled anisotropic stellar disks and nebular emission and dust ribbons."""

from __future__ import annotations

from dataclasses import dataclass
import math

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from .contracts import default_camera_z
from .nebula_depth import _weighted_ellipse, estimate_nebula_depth_and_thickness
from .volume_grid import _LUMA, _as_starless, _floating_signal


@dataclass(frozen=True)
class GaussianCloudConfig:
    working_long_edge: int = 1600
    base_count: int = 65_000
    detail_count: int = 185_000
    mode: str = "auto"
    thickness_scale: float = 0.85
    fov_y_deg: float = 45.0
    seed: int = 42
    edge_feather: float = 0.18

    def __post_init__(self):
        if self.mode not in ("auto", "nebula", "galaxy_disk"):
            raise ValueError("Unknown Gaussian cloud mode")
        if self.working_long_edge < 2 or self.base_count < 1 or self.detail_count < 0:
            raise ValueError("Invalid Gaussian cloud sampling budget")
        if not 0 < self.thickness_scale < math.inf or not 0 <= self.edge_feather <= 1:
            raise ValueError("Invalid Gaussian cloud thickness or feather")
        default_camera_z(self.fov_y_deg)


@dataclass(frozen=True)
class GaussianNebulaCloud:
    positions: np.ndarray
    scales: np.ndarray
    rotations: np.ndarray
    colors: np.ndarray
    opacities: np.ndarray
    bounds_min: tuple[float, float, float]
    bounds_max: tuple[float, float, float]
    aspect: float
    fov_y_deg: float
    mode: str
    seed: int

    @property
    def count(self) -> int:
        return len(self.positions)


def _samples(weights, count, rng):
    """Systematic sampling with a local footprint proportional to the area per sample."""
    cdf = np.cumsum(weights.ravel(), dtype=np.float64)
    ids = np.searchsorted(cdf, (np.arange(count) + rng.random(count)) * (cdf[-1] / max(1, count)),
                          side="right")
    spacing = np.sqrt(cdf[-1] / (max(1, count) * weights.ravel()[ids]))
    return ids, spacing


def _disk_surface(luma, support):
    h, w = luma.shape
    (cx, cy), variances, axes = _weighted_ellipse(luma * support)
    minor, major = np.sqrt(np.maximum(variances, 1))
    cosine = np.clip(minor / major, 0.22, 0.96)
    slope = np.sqrt(1 - cosine**2) / cosine
    # A single photo leaves the near side ambiguous. Face the disk normal
    # toward the positive-X voyage orbit to retain projected arm separation.
    axis = axes[:, 0] * (1 if axes[0, 0] <= 0 else -1)
    y, x = np.ogrid[:h, :w]
    offset = axis[0] * (x - cx) + axis[1] * (y - cy)
    large = axes[0, 1] * (x - cx) + axes[1, 1] * (y - cy)
    radius_sq = large**2 + (offset / cosine)**2
    bulge = np.exp(-0.5 * radius_sq / max(1.0, 0.28 * major)**2)
    return (offset * slope * 2 / h).astype('f'), (0.026 + 0.42 * major / h * bulge).astype('f')


def build_gaussian_cloud(
    starless_rgb: np.ndarray, cfg: GaussianCloudConfig = GaussianCloudConfig(), *,
    depth_input: np.ndarray | None = None, thickness_input: np.ndarray | None = None,
) -> GaussianNebulaCloud:
    rgb = _as_starless(starless_rgb)
    source_h, source_w = rgb.shape[:2]
    shrink = min(1.0, cfg.working_long_edge / max(source_h, source_w))
    if shrink < 1:
        rgb = cv2.resize(rgb, (max(1, round(source_w * shrink)), max(1, round(source_h * shrink))),
                         interpolation=cv2.INTER_AREA)
    h, w = rgb.shape[:2]
    pixel = 2 / h
    aspect = source_w / source_h
    mode = "galaxy_disk" if cfg.mode == "galaxy_disk" else "nebula"
    linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055)**2.4)
    signal, support = _floating_signal(linear, max(pixel, cfg.edge_feather))
    luma = signal @ _LUMA
    if not luma.any():
        empty = np.empty((0, 3), np.float32)
        return GaussianNebulaCloud(empty, empty, np.empty((0, 4), np.float32), empty,
                                   empty.ravel(), (0.,)*3, (0.,)*3, aspect, cfg.fov_y_deg, mode, cfg.seed)

    def working_map(plane):
        if plane is None:
            return None
        plane = np.asarray(plane, np.float32)
        if plane.shape != (source_h, source_w) or not np.isfinite(plane).all() or np.any((plane < 0) | (plane > 1)):
            raise ValueError("Depth and thickness must be normalized planes matching the photo")
        return cv2.resize(plane, (w, h), interpolation=cv2.INTER_AREA)

    hp = signal - cv2.GaussianBlur(signal, (0, 0), 2.5)
    gx = cv2.Sobel(luma, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(luma, cv2.CV_32F, 0, 1)
    gradient = cv2.magnitude(gx, gy)
    angle = 0.5 * np.arctan2(cv2.GaussianBlur(2 * gx * gy, (0, 0), 1.4),
                              cv2.GaussianBlur(gx*gx - gy*gy, (0, 0), 1.4)) + np.pi / 2
    detail = 0.35*luma + 0.95*gradient + 0.55*np.abs(hp @ _LUMA)
    dust_count = 0
    if mode == "galaxy_disk":
        depth, thickness = _disk_surface(luma, support)
        detail += 0.35 * np.ptp(signal, axis=2)
    else:
        maps = estimate_nebula_depth_and_thickness(rgb, depth_input=working_map(depth_input),
                                                    thickness_input=working_map(thickness_input))
        # Low-frequency relief carries the sheet. Photographic high frequencies stay in radiance.
        depth = cv2.GaussianBlur(maps.depth, (0, 0), max(1.2, 0.018 * h))
        if depth_input is None:
            depth *= 0.64
        thickness = maps.thickness
        dust = maps.dust_mask
        dust_weight = support * np.maximum(dust - 0.25, 0)**2
        if dust_weight.any():
            dust_count = cfg.base_count // 8
        detail += 0.35 * cv2.magnitude(cv2.Sobel(dust, cv2.CV_32F, 1, 0),
                                       cv2.Sobel(dust, cv2.CV_32F, 0, 1))
    rng = np.random.default_rng(cfg.seed)
    body_count = cfg.base_count - dust_count
    base = support * (0.035 + np.sqrt(luma))
    parts = [_samples(base, body_count, rng)]
    if dust_count:
        parts.append(_samples(dust_weight, dust_count, rng))
    parts.append(_samples(support * (detail + 0.002), cfg.detail_count, rng))
    ids = np.concatenate([p[0] for p in parts])
    spacing = np.concatenate([p[1] for p in parts])
    row, col = np.unravel_index(ids, (h, w))
    local_width = thickness[row, col] * cfg.thickness_scale
    body = slice(0, body_count)
    lane = slice(body_count, cfg.base_count)
    fine = slice(cfg.base_count, None)
    # Four depth strata for diffuse gas. Detail belongs to a continuous front surface.
    offsets = np.full(len(ids), 0.52)
    offsets[body] = ((rng.permutation(body_count) % 4 + rng.random(body_count)) / 4 - 0.5) * 2
    offsets[lane] = 0.72
    z = depth[row, col] + local_width * offsets
    x = (col + rng.random(len(ids)) - w/2) * pixel
    y = (h/2 - row - rng.random(len(ids))) * pixel
    if mode == "nebula":
        # Preserve the home-camera image across sheet relief and body strata.
        distance_scale = 1 - z / default_camera_z(cfg.fov_y_deg)
        x *= distance_scale
        y *= distance_scale
    positions = np.column_stack((x, y, z)).astype('f')

    # Lift image tangents into the smoothed macroscopic sheet; clamp slope so bright cores never form radial spikes.
    surface = depth + 0.52 * cfg.thickness_scale * thickness
    if mode == "nebula":
        surface = cv2.GaussianBlur(surface, (0, 0), max(2.0, 0.025 * h))
    dzdx = np.clip(cv2.Sobel(surface, cv2.CV_32F, 1, 0, scale=1/(8*pixel))[row, col], -0.65, 0.65)
    dzdy = np.clip(-cv2.Sobel(surface, cv2.CV_32F, 0, 1, scale=1/(8*pixel))[row, col], -0.65, 0.65)
    theta = angle[row, col]
    tx, ty = np.cos(theta), -np.sin(theta)
    tangent = np.column_stack((tx, ty, dzdx*tx + dzdy*ty))
    normal = np.column_stack((-dzdx, -dzdy, np.ones_like(tx)))
    lift = np.linalg.norm(tangent, axis=1)
    tangent /= lift[:, None]
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    basis = np.stack((tangent, np.cross(normal, tangent), normal), axis=2)
    rotations = Rotation.from_matrix(basis).as_quat()[:, [3, 0, 1, 2]].astype('f')
    radius = pixel * np.clip(spacing, 0.45, max(4, h * 0.025))
    stretch = np.full(len(ids), 1.2)
    stretch[fine] = 1.45
    scales = np.column_stack((radius * stretch * np.minimum(lift, 1.35), radius / stretch, radius * 0.55))
    scales[body, 2] = np.minimum(np.maximum(scales[body, 2], 0.05 * local_width[body]), radius[body] * 2.2)
    radiance = np.maximum(0, signal[row, col] + 0.58 * hp[row, col])
    # Invert the display shoulder through the midtones, keeping a finite HDR peak.
    colors = 1.30 * radiance / np.maximum(0.14, 1 - radiance)
    colors[lane] *= 0.04
    alpha = np.full(len(ids), 0.72, np.float32)
    alpha[body] = 0.42
    if dust_count:
        alpha[lane] = 0.25 + 0.4 * dust[row[lane], col[lane]]
    scales = scales.astype('f')
    reach = 3 * np.sqrt(np.sum((basis * scales[:, None, :])**2, axis=2))
    return GaussianNebulaCloud(positions, scales, rotations, colors.astype('f'), alpha,
                               tuple((positions-reach).min(axis=0).tolist()),
                               tuple((positions+reach).max(axis=0).tolist()),
                               aspect, cfg.fov_y_deg, mode, cfg.seed)
