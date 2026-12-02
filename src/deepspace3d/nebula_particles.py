"""Deterministic image-aligned volume sampling for nebulae."""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Integral

import cv2
import numpy as np

from .contracts import ParticleCloud, SceneImageSet, default_camera_z
from .nebula_depth import DepthThicknessMaps


@dataclass(frozen=True)
class NebulaParticleConfig:
    base_particles: int = 80_000
    detail_particles: int = 160_000
    seed: int = 42
    fov_y_deg: float = 45.0
    base_radius_mult: float = 2.6
    detail_radius_mult: float = 1.65
    thickness_layers: int = 3

    def __post_init__(self) -> None:
        if not isinstance(self.base_particles, Integral) or self.base_particles < 1:
            raise ValueError("base_particles must be a positive integer")
        if not isinstance(self.detail_particles, Integral) or self.detail_particles < 0:
            raise ValueError("detail_particles must be a nonnegative integer")
        if not isinstance(self.seed, Integral) or self.seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        if not 0.0 < self.fov_y_deg < 180.0:
            raise ValueError("fov_y_deg must be in (0, 180)")
        for name, value in (
            ("base_radius_mult", self.base_radius_mult),
            ("detail_radius_mult", self.detail_radius_mult),
        ):
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be positive and finite")
        if not isinstance(self.thickness_layers, Integral) or self.thickness_layers < 1:
            raise ValueError("thickness_layers must be a positive integer")


def _sample_base_grid(
    count: int, aspect: float, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # Partition each row explicitly, distributing remainder cells across the
    # rows so that every cell is occupied even when count is prime.
    row_count = min(count, max(1, round(math.sqrt(count / aspect))))
    offsets = np.arange(row_count + 1, dtype=np.int64) * count // row_count
    columns_per_row = np.diff(offsets)
    rows = np.repeat(np.arange(row_count), columns_per_row)
    columns = np.arange(count) - offsets[rows]
    cols_in_row = columns_per_row[rows]

    # Bounded jitter prevents grid alignment while keeping neighboring
    # centers close enough to cover their cells and the frame boundary.
    u = (columns + rng.uniform(0.18, 0.82, count)) / cols_in_row
    v = (rows + rng.uniform(0.18, 0.82, count)) / row_count
    # The wider dimension controls coverage if the aspect or count leaves
    # cells that cannot be close to square.
    spacing = np.maximum(2.0 * aspect / cols_in_row, 2.0 / row_count)
    return u, v, spacing


def _sample_details(
    count: int, luma: np.ndarray, maps: DepthThicknessMaps, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    h, w = luma.shape
    lum_dx = cv2.Sobel(luma, cv2.CV_32F, 1, 0)
    lum_dy = cv2.Sobel(luma, cv2.CV_32F, 0, 1)
    dust_dx = cv2.Sobel(maps.dust_mask, cv2.CV_32F, 1, 0)
    dust_dy = cv2.Sobel(maps.dust_mask, cv2.CV_32F, 0, 1)
    filaments = np.clip(cv2.magnitude(lum_dx, lum_dy) * 1.45, 0.0, 1.0)
    dust_edges = np.clip(cv2.magnitude(dust_dx, dust_dy) * 1.10, 0.0, 1.0)

    importance = (
        0.035
        + 0.54 * luma
        + 0.42 * maps.density_weight
        + 0.72 * filaments
        + 0.58 * dust_edges
    )
    probs = importance.ravel().astype(np.float64)
    probs /= probs.sum()
    # Systematic draws preserve relative densities with less sampling noise,
    # and still work when there are more particles than source pixels.
    cdf = np.cumsum(probs)
    cdf[-1] = 1.0
    draws = (np.arange(count) + rng.random(count)) / count
    indices = np.searchsorted(cdf, draws, side="right")
    u = (indices % w + rng.random(count)) / w
    v = (indices // w + rng.random(count)) / h
    density_scale = np.clip(1.0 / np.sqrt(probs[indices] * (h * w)), 0.67, 1.15)
    return u, v, density_scale


def _bilinear(plane: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Read values at normalized coordinates whose pixel centers are half-integers."""
    h, w = plane.shape[:2]
    x = np.clip(u * w - 0.5, 0.0, w - 1)
    y = np.clip(v * h - 0.5, 0.0, h - 1)
    x0 = x.astype(np.intp)
    y0 = y.astype(np.intp)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    dx = (x - x0).astype(np.float32)
    dy = (y - y0).astype(np.float32)
    if plane.ndim == 3:
        dx = dx[:, None]
        dy = dy[:, None]
    top = plane[y0, x0] * (1.0 - dx) + plane[y0, x1] * dx
    bottom = plane[y1, x0] * (1.0 - dx) + plane[y1, x1] * dx
    return top * (1.0 - dy) + bottom * dy


def _depth_offsets(
    count: int, layers: int, rng: np.random.Generator
) -> np.ndarray:
    layer_count = min(count, layers)
    strata = rng.permutation(count) % layer_count
    return (strata + rng.random(count)) / layer_count - 0.5


def build_nebula_particle_cloud(
    image_set: SceneImageSet,
    maps: DepthThicknessMaps,
    config: NebulaParticleConfig | None = None,
) -> ParticleCloud:
    """Sample a full-frame base and smaller detail splats along home-camera rays."""
    config = config or NebulaParticleConfig()
    h, w = image_set.composite.shape[:2]
    if h == 0 or w == 0:
        raise ValueError("Image set must be nonempty")
    for name, plane, low, high in (
        ("depth", maps.depth, -math.inf, math.inf),
        ("thickness", maps.thickness, 0.0, math.inf),
        ("density_weight", maps.density_weight, 0.0, 1.0),
        ("dust_mask", maps.dust_mask, 0.0, 1.0),
    ):
        if plane.shape != (h, w) or plane.dtype != np.float32:
            raise ValueError(f"{name} must be float32 with image shape {(h, w)}")
        if not np.isfinite(plane).all() or np.any((plane < low) | (plane > high)):
            raise ValueError(f"{name} contains out-of-range or non-finite values")

    aspect = w / h
    camera_z = default_camera_z(config.fov_y_deg)
    rng = np.random.default_rng(config.seed)
    base_count = config.base_particles
    detail_count = config.detail_particles
    u, v, base_spacing = _sample_base_grid(base_count, aspect, rng)
    base_radius = config.base_radius_mult * base_spacing
    # Assign base layers before detail sampling so the base stays fixed.
    offsets = _depth_offsets(base_count, config.thickness_layers, rng)

    if detail_count:
        feature_rgb = image_set.starless if image_set.starless is not None else image_set.composite
        luma = cv2.cvtColor(feature_rgb, cv2.COLOR_RGB2GRAY)
        detail_u, detail_v, density_scale = _sample_details(detail_count, luma, maps, rng)
        u = np.concatenate((u, detail_u))
        v = np.concatenate((v, detail_v))
        # Cap detail spacing at base spacing, even with a sparse detail budget.
        detail_spacing = math.sqrt(4.0 * aspect / max(base_count, detail_count))
        detail_radius = config.detail_radius_mult * detail_spacing * density_scale
        # Keep detail splats smaller than base splats for custom configurations.
        detail_radius = np.minimum(detail_radius, 0.95 * base_radius.min())
        plane_radius = np.concatenate((base_radius, detail_radius))
    else:
        plane_radius = base_radius

    if detail_count:
        offsets = np.concatenate((offsets, _depth_offsets(detail_count, config.thickness_layers, rng)))
    z = _bilinear(maps.depth, u, v) + offsets * _bilinear(maps.thickness, u, v)
    z = np.minimum(z, 0.92 * camera_z)
    scale = (camera_z - z) / camera_z
    x = (2.0 * u - 1.0) * aspect * scale
    y = (1.0 - 2.0 * v) * scale

    colors = np.clip(_bilinear(image_set.composite, u, v), 0.0, 1.0)
    # The broad base must remain opaque enough at bright frame boundaries.
    # Detail opacity is gentler where the source has little contrast.
    dust = _bilinear(maps.dust_mask, u, v)
    opacities = np.empty(base_count + detail_count, dtype=np.float32)
    edge_distance = np.minimum(
        np.minimum(u[:base_count], 1.0 - u[:base_count]) * (2.0 * aspect),
        np.minimum(v[:base_count], 1.0 - v[:base_count]) * 2.0,
    )
    edge_boost = 0.15 * np.clip(1.0 - edge_distance / base_spacing, 0.0, 1.0)
    opacities[:base_count] = np.clip(
        0.80 + edge_boost + 0.14 * dust[:base_count], 0.0, 1.0
    )
    if detail_count:
        density = _bilinear(maps.density_weight, u[base_count:], v[base_count:])
        opacities[base_count:] = np.clip(
            0.26 + 0.37 * density + 0.21 * dust[base_count:], 0.25, 0.90
        )

    return ParticleCloud(
        positions=np.stack((x, y, z), axis=1).astype(np.float32),
        colors=colors.astype(np.float32, copy=False),
        sizes=(plane_radius * scale).astype(np.float32),
        opacities=opacities,
        seed=config.seed,
        aspect=aspect,
        fov_y_deg=config.fov_y_deg,
    )
