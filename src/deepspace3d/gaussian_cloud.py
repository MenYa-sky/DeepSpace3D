"""Photo-sampled volumes for inclined galaxies and nebular emission and dust."""

from __future__ import annotations

from dataclasses import dataclass
import math

import cv2
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.spatial.transform import Rotation
from scipy.special import ndtr, ndtri

from .contracts import default_camera_z
from .nebula_depth import _smooth, _weighted_ellipse, estimate_nebula_depth_and_thickness
from .volume_grid import _LUMA, _as_starless, _floating_signal, _smoothstep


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


def _disk_surface(luma, support, signal):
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
    radius = (np.hypot(large, offset / cosine) / major).astype('f')
    plane = (offset * slope * 2 / h).astype('f')
    bulge = np.sqrt(np.maximum(1 - (radius / 0.34)**2, 0))
    disk = 0.075 * (1 - 0.65 * _smoothstep((radius - 1.65) / 1.55))
    # The profile is specified perpendicular to the disk. Convert to vertical
    # offsets at fixed photo coordinates, with a cap for nearly edge-on photos.
    thickness = np.hypot(disk, 0.38 * major / h * bulge) / max(0.72, cosine)

    local = _smooth(luma, max(0.8, h * 0.006))
    broad = _smooth(luma, max(2.0, h * 0.026))
    ridge = _smoothstep((local - broad) / (0.004 + 0.30 * broad))
    color = _smooth(np.ptp(signal, axis=2), max(1.0, h * 0.009))
    color = _smoothstep(color / (0.006 + broad))
    azimuth = np.arctan2(offset / cosine, large).astype('f')
    warp = 0.04 * np.sin(azimuth) * _smoothstep((radius - 0.45) / 1.2)
    waves = 0.05 * np.sin(2 * azimuth - 2.2 * np.log1p(radius)) * ridge * (0.5 + 0.5 * color)
    midplane = plane + warp
    depth = midplane + _smoothstep((radius - 0.34) / 0.24) * waves
    dust = _smoothstep((broad - local) / (0.008 + 0.36 * broad)) * _smoothstep(broad / 0.023)
    return depth, thickness, bulge, midplane, dust


def _nebula_cavity(luma, signal, dust):
    """Separate the ionization front, reflected light and the foreground dust."""
    h = luma.shape[0]
    broad = _smooth(luma, max(1.2, 0.023 * h))
    norm = broad / max(0.025, float(np.percentile(broad, 99.8)))
    core = _smoothstep((norm - 0.55) / 0.37)
    rim = _smoothstep((norm - 0.18) / 0.37) * (1 - core)
    red, _, blue = signal.transpose(2, 0, 1)
    contrast = _smooth(blue - red, max(1.2, 0.023 * h))
    reflect = _smoothstep((contrast - 0.015 * broad) / (0.002 + 0.34 * broad))
    curtains = _smoothstep((-contrast - 0.05 * broad) / (0.004 + 0.52 * broad))
    # Keep the ionization front continuous across its color changes.
    lobes = (0.27 * reflect - 0.12 * curtains) * (1 - 0.85 * np.maximum(core, rim))
    depth = _smooth(0.15 * rim - 0.28 * core + lobes + 0.35 * dust, max(1.2, 0.03 * h))
    # Limit steep local features without reducing the separation of distant lobes.
    def lower_envelope(surface):
        for axis, count in enumerate(surface.shape):
            ramp = np.arange(count, dtype=np.float32) * (0.4499 * 2 / h)
            ramp = ramp[:, None] if axis == 0 else ramp
            forward = np.minimum.accumulate(surface - ramp, axis=axis) + ramp
            backward = np.flip(np.minimum.accumulate(np.flip(surface + ramp, axis=axis), axis=axis), axis=axis) - ramp
            surface = np.minimum(forward, backward)
        return surface

    depth = _smooth(0.5 * (lower_envelope(depth) - lower_envelope(-depth)), max(1, 0.006 * h))
    return depth, core, rim


def _cloud_offsets(row, col, h, w, rng):
    """Populate interleaved strata with coherent 3D displacement and local scatter."""
    strata = rng.choice([-0.43, 0.0, 0.43], size=len(row), p=[0.27, 0.46, 0.27])
    phase = np.zeros(len(row))
    for frequency, amplitude in ((5, 0.24), (13, 0.12)):
        width = max(2, round(w * frequency / h))
        noise = rng.uniform(-1, 1, (frequency, frequency, width))
        coords = ((strata + 0.5) * (frequency - 1), row / h * (frequency - 1), col / w * (width - 1))
        phase += amplitude * map_coordinates(noise, coords, order=3, mode="reflect")
    center = strata + phase
    low = ndtr((-1 - center) / 0.34)
    high = ndtr((1 - center) / 0.34)
    return center + 0.34 * ndtri(rng.uniform(low, high))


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
    if mode == "galaxy_disk":
        depth, thickness, bulge, midplane, dust = _disk_surface(luma, support, signal)
        detail += 0.35 * np.ptp(signal, axis=2)
    else:
        maps = estimate_nebula_depth_and_thickness(rgb, depth_input=working_map(depth_input),
                                                    thickness_input=working_map(thickness_input))
        thickness = maps.thickness
        dust = maps.dust_mask
        if depth_input is None:
            depth, core, rim = _nebula_cavity(luma, signal, dust)
            if thickness_input is None:
                thickness = 0.065 + 1.24 * _smooth(thickness, max(1.0, 0.010 * h))
                thickness *= 1 - 0.28 * core + 0.16 * rim
        else:
            depth = _smooth(maps.depth, max(1.2, 0.03 * h))
        detail += 0.35 * cv2.magnitude(cv2.Sobel(dust, cv2.CV_32F, 1, 0),
                                       cv2.Sobel(dust, cv2.CV_32F, 0, 1))
    dust_weight = support * np.maximum(dust - 0.25, 0)**2
    dust_count = cfg.base_count // 8 if dust_weight.any() else 0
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
    offsets = np.empty(len(ids))
    offsets[body] = 2 * (rng.permutation(body_count) + rng.random(body_count)) / body_count - 1
    if mode == "galaxy_disk":
        volume_bulge = bulge[row, col]
        red, green, blue = signal[row[fine], col[fine]].T
        hii = _smoothstep((np.minimum(red, blue) - green) / (0.008 + 0.35 * green))
        offsets[fine] = np.clip(rng.normal(0, 0.32 + 0.10 * volume_bulge[fine])
                                + 0.45 * hii * rng.uniform(-1, 1, cfg.detail_count), -1, 1)
        offsets[lane] = np.clip(rng.normal(0, 0.10, dust_count), -0.25, 0.25)
    else:
        offsets[fine] = _cloud_offsets(row[fine], col[fine], h, w, rng)
        offsets[lane] = np.clip(rng.normal(0.78, 0.12, dust_count), 0.35, 1)
    z = depth[row, col] + local_width * offsets
    if mode == "galaxy_disk":
        z[lane] = midplane[row[lane], col[lane]] + local_width[lane] * offsets[lane]
    x = (col + rng.random(len(ids)) - w/2) * pixel
    y = (h/2 - row - rng.random(len(ids))) * pixel
    if mode == "nebula":
        # Preserve the home-camera image across all cloud strata.
        distance_scale = 1 - z / default_camera_z(cfg.fov_y_deg)
        x *= distance_scale
        y *= distance_scale
    positions = np.column_stack((x, y, z)).astype('f')

    # Orient fine splats along the projected filaments and low-frequency relief.
    limit = 0.45 if mode == "nebula" else 0.65
    dzdx = np.clip(cv2.Sobel(depth, cv2.CV_32F, 1, 0, scale=1/(8*pixel))[row, col], -limit, limit)
    dzdy = np.clip(-cv2.Sobel(depth, cv2.CV_32F, 0, 1, scale=1/(8*pixel))[row, col], -limit, limit)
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
    if mode == "galaxy_disk":
        depth_scale = 0.58 + 0.82 * volume_bulge
        depth_scale[lane] = 0.45
    else:
        depth_scale = 1.0 + 0.40 * np.abs(offsets) + 0.40 * np.clip(local_width / 0.32, 0, 1)
        depth_scale[body] = np.clip(0.06 * local_width[body] / radius[body], 0.85, 1.8)
        depth_scale[lane] = 0.70
    scales = np.column_stack((radius * stretch * np.minimum(lift, 1.35), radius / stretch, radius * depth_scale))
    contrast = 0.80 if mode == "galaxy_disk" else 0.58
    radiance = np.maximum(0, signal[row, col] + contrast * hp[row, col])
    if mode == "galaxy_disk":
        radiance *= 1 + 0.13 * volume_bulge[:, None]
    # Invert the display shoulder through the midtones, keeping a finite HDR peak.
    colors = 1.30 * radiance / np.maximum(0.14, 1 - radiance)
    colors[lane] *= 0.04
    alpha = np.full(len(ids), 0.72 if mode == "galaxy_disk" else 0.62, np.float32)
    alpha[body] = 0.42
    if dust_count:
        alpha[lane] = 0.25 + 0.4 * dust[row[lane], col[lane]]
    scales = scales.astype('f')
    reach = 3 * np.sqrt(np.sum((basis * scales[:, None, :])**2, axis=2))
    return GaussianNebulaCloud(positions, scales, rotations, colors.astype('f'), alpha,
                               tuple((positions-reach).min(axis=0).tolist()),
                               tuple((positions+reach).max(axis=0).tolist()),
                               aspect, cfg.fov_y_deg, mode, cfg.seed)
