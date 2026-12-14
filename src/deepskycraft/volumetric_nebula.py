"""Build a starless nebula from coherent depth bands and soft feature mattes."""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Integral

import cv2
import numpy as np

from .contracts import ParticleCloud, default_camera_z
from .nebula_depth import DepthThicknessMaps, _smooth, estimate_nebula_depth_and_thickness
from .nebula_particles import _bilinear, _sample_base_grid, _sample_details

# Integral of exp(-2.2 * r**2) * (1 - r**2) over the unit disc used by wgpu.
_SPLAT_INTEGRAL = math.pi * (2.2 - 1.0 + math.exp(-2.2)) / 2.2**2
_OVERSCAN = 1.12


@dataclass(frozen=True)
class VolumetricNebulaConfig:
    background_particles: int = 90_000
    midground_particles: int = 220_000
    foreground_particles: int = 140_000
    seed: int = 42
    fov_y_deg: float = 45.0

    def __post_init__(self) -> None:
        for name in ("background_particles", "midground_particles", "foreground_particles"):
            value = getattr(self, name)
            if not isinstance(value, Integral) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if not isinstance(self.seed, Integral) or self.seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        if default_camera_z(self.fov_y_deg) <= 0.67:
            raise ValueError("fov_y_deg must keep the foreground band beyond the home near plane")


@dataclass(frozen=True)
class VolumetricNebula:
    """A particle cloud and image-space diagnostics for the inferred volume.

    The filled image is the glow behind the foreground at its original rays.
    The foreground mask is its effective normalized blend weight at home.
    Macro depth is the smooth middle coverage surface, in world units.
    The three particle bands are stored in background, middle, foreground order.
    """

    cloud: ParticleCloud
    bg_filled_starless: np.ndarray
    foreground_mask: np.ndarray
    macro_depth: np.ndarray


def _smoothstep(value: np.ndarray) -> np.ndarray:
    value = np.clip(value, 0.0, 1.0)
    return value * value * (3.0 - 2.0 * value)


def _blur_rgb(rgb: np.ndarray, sigma: float) -> np.ndarray:
    return cv2.merge([_smooth(channel, sigma) for channel in cv2.split(rgb)])


def _pull_glow(rgb: np.ndarray, confidence: np.ndarray) -> np.ndarray:
    """Push known RGB and its weights down a Gaussian pyramid and pull back fill."""
    weighted = rgb * confidence[:, :, None]
    pyramid = [(weighted, confidence)]
    while max(confidence.shape) > 1:
        weighted = cv2.pyrDown(weighted)
        confidence = cv2.pyrDown(confidence)
        pyramid.append((weighted, confidence))

    if confidence[0, 0] <= 1e-6:
        return np.broadcast_to(np.mean(rgb, axis=(0, 1)), rgb.shape).copy()

    glow = weighted / confidence[:, :, None]
    for weighted, confidence in reversed(pyramid[:-1]):
        h, w = confidence.shape
        prior = cv2.resize(glow, (w, h), interpolation=cv2.INTER_LINEAR)
        local = weighted / np.maximum(confidence[:, :, None], 1e-6)
        reliability = _smoothstep((confidence - 0.04) / 0.50)[:, :, None]
        glow = prior + reliability * (local - prior)
    return glow


def _scene_maps(
    rgb: np.ndarray, luma: np.ndarray, maps: DepthThicknessMaps
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    short_side = min(luma.shape)
    fine = _smooth(luma, max(0.75, 0.0015 * short_side))
    medium = _smooth(luma, max(2.2, 0.012 * short_side))
    broad = _smooth(luma, max(3.0, 0.050 * short_side))
    dark, bright = np.percentile(medium, (10, 97))
    span = max(float(bright - dark), 0.06)
    glow = _smoothstep((medium - dark) / span)

    # Lift positive crests and enclosed dark lanes. Use neighboring emission
    # to distinguish an absorbing lane from the edge of the sky.
    dust = _smoothstep((maps.dust_mask - 0.04) / 0.60)
    crest = 0.48 * (fine - medium) + 0.52 * (fine - broad)
    ridge = _smoothstep((crest / span - 0.045) / 0.25)
    ridge *= _smoothstep((fine - dark) / (0.66 * span))
    feather = max(0.65, short_side * 0.0030)
    mask = _smooth(np.maximum(dust, ridge), feather)
    dust_weight = _smooth(dust, feather)

    # Remove the core and nearby shoulders from the known-color pyramid.
    kernel_radius = max(1, round(0.006 * short_side))
    diameter = 2 * kernel_radius + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (diameter, diameter))
    ridge_extent = _smooth(cv2.dilate(ridge, kernel), max(feather, 0.014 * short_side))
    exclusion = np.maximum(cv2.dilate(mask, kernel), ridge_extent)
    confidence = 1.0 - _smoothstep((exclusion - 0.025) / 0.20)
    filled = _pull_glow(rgb, confidence)
    lift = _smoothstep((mask - 0.02) / 0.72) * (0.94 + 0.06 * dust_weight)
    # Extend a bright crest's matte onto its shoulders only where they still
    # emit above the reconstructed glow.
    excess = luma - cv2.cvtColor(filled, cv2.COLOR_RGB2GRAY)
    shoulder = _smoothstep((ridge_extent - 0.015) / 0.09)
    shoulder *= 0.94 * _smoothstep((excess - 0.004) / (0.06 * span))
    lift = np.maximum(lift, shoulder)
    underlay = np.clip(rgb + lift[:, :, None] * (filled - rgb), 0.0, 1.0)
    # Give lifted shoulders enough coverage to carry their color without
    # saturating isolated, nearly transparent foreground splats.
    mask = np.maximum(mask, 0.50 * shoulder * _smoothstep(excess / (0.55 * span)))

    relief = _smooth(np.clip(maps.depth / 0.70 + 0.5, 0.0, 1.0), 0.060 * short_side)
    contour = _smooth(mask, 0.026 * short_side)
    dust_contour = _smoothstep(_smooth(dust_weight, 0.014 * short_side) / 0.65)
    return underlay, mask, glow, relief, contour, dust_contour


def _layer_colors(
    source: np.ndarray,
    underlay: np.ndarray,
    mask: np.ndarray,
    back_tau: np.ndarray,
    mid_tau: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    background = _blur_rgb(underlay, max(1.15, 0.005 * min(mask.shape)))
    back_alpha = -np.expm1(-back_tau)
    mid_alpha = -np.expm1(-mid_tau)
    rear_weight = back_alpha * (1.0 - mid_alpha)
    underlying_alpha = mid_alpha + rear_weight

    # The renderer normalizes by coverage. Precompensate the middle color so
    # the deep and middle bands reconstruct the filled image along home rays.
    middle = (underlay * underlying_alpha[:, :, None] - background * rear_weight[:, :, None])
    middle = np.clip(middle / mid_alpha[:, :, None], 0.0, 1.0)

    difference = source - underlay
    # A larger blend is required to reconstruct very dark or saturated pixels
    # without asking the foreground splats to emit out-of-range colors.
    room = np.where(difference < 0.0, underlay, 1.0 - underlay)
    required_blend = np.max(np.abs(difference) / np.maximum(room, 1e-6), axis=2)
    blend = np.maximum(0.82 * mask, required_blend)
    blend = np.minimum(blend, 0.97)
    foreground = np.clip(underlay + difference / np.maximum(blend[:, :, None], 1e-6), 0.0, 1.0)

    front_alpha = blend * underlying_alpha / (1.0 - blend + blend * underlying_alpha)
    front_tau = -np.log1p(-front_alpha)
    return background, middle, foreground, blend, front_tau


@dataclass(frozen=True)
class _Layer:
    color: np.ndarray
    tau: np.ndarray
    depth: np.ndarray
    radius_mult: float
    detail_fraction: float = 0.0
    detail_offset: float = 0.0
    detail_radius_mult: float = 0.88
    adaptive_coverage: bool = False


def _sample_foreground_grid(
    count: int, aspect: float, tau: np.ndarray, rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Allocate more coverage cells where foreground absorption or emission is strongest."""
    height, width = tau.shape
    rows = min(12, height)
    cols = min(max(1, round(rows * aspect)), width)
    tile_tau = cv2.resize(tau, (cols, rows), interpolation=cv2.INTER_AREA)
    weights = 0.025 + np.sqrt(tile_tau)
    allocation = np.cumsum(weights.ravel(), dtype=np.float64)
    offsets = np.rint(allocation / allocation[-1] * count).astype(int)
    tile_counts = np.diff(offsets, prepend=0)
    tile_aspect = aspect * rows / cols
    samples = []
    for index in np.flatnonzero(tile_counts):
        u, v, spacing = _sample_base_grid(tile_counts[index], tile_aspect, rng)
        row, col = divmod(index, cols)
        samples.append(((u + col) / cols, (v + row) / rows, spacing / rows))
    return tuple(np.concatenate(column) for column in zip(*samples))


def _sample_layer(
    layer: _Layer,
    count: int,
    luma: np.ndarray,
    maps: DepthThicknessMaps,
    camera_z: float,
    aspect: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    detail_count = min(count - 1, round(count * layer.detail_fraction))
    grid_count = count - detail_count
    if layer.adaptive_coverage:
        u, v, grid_spacing = _sample_foreground_grid(grid_count, aspect, layer.tau, rng)
    else:
        u, v, grid_spacing = _sample_base_grid(grid_count, aspect, rng)
        u = (u - 0.5) * _OVERSCAN + 0.5
        v = (v - 0.5) * _OVERSCAN + 0.5
        grid_spacing *= _OVERSCAN
    radius = grid_spacing * layer.radius_mult
    z = _bilinear(layer.depth, u, v)

    # Keep most optical depth on the overlapping coverage grid so narrow
    # splats can add detail without creating visible opacity clumps.
    detail_tau_share = (0.08 if layer.adaptive_coverage else 0.24) if detail_count else 0.0
    tau = _bilinear(layer.tau, u, v) * (1.0 - detail_tau_share)
    support = np.full(grid_count, _SPLAT_INTEGRAL * layer.radius_mult**2)
    if detail_count:
        if layer.adaptive_coverage:
            # Keep one jittered detail point per cell even in thick dust lanes.
            ud, vd, detail_spacing = _sample_foreground_grid(detail_count, aspect, layer.tau, rng)
        else:
            ud, vd, density_scale = _sample_details(detail_count, luma, maps, rng)
            detail_spacing = math.sqrt(4.0 * aspect / detail_count) * density_scale
        detail_radius = detail_spacing * layer.detail_radius_mult
        detail_support = _SPLAT_INTEGRAL * layer.detail_radius_mult**2
        u = np.concatenate((u, ud))
        v = np.concatenate((v, vd))
        detail_depth = _bilinear(layer.depth, ud, vd) + layer.detail_offset
        detail_depth += rng.uniform(-0.012, 0.012, detail_count)
        z = np.concatenate((z, detail_depth))
        radius = np.concatenate((radius, detail_radius))
        tau = np.concatenate((tau, _bilinear(layer.tau, ud, vd) * detail_tau_share))
        support = np.concatenate((support, np.full(detail_count, detail_support)))

    scale = (camera_z - z) / camera_z
    positions = np.stack(((2.0 * u - 1.0) * aspect * scale, (1.0 - 2.0 * v) * scale, z), axis=1)
    colors = _bilinear(layer.color, u, v)
    opacity = -np.expm1(-tau / support)
    return positions, colors, radius * scale, np.clip(opacity, 1e-5, 1.0)


def build_volumetric_nebula(
    starless: np.ndarray, config: VolumetricNebulaConfig | None = None
) -> VolumetricNebula:
    """Decompose normalized starless RGB into a deterministic three-band volume."""
    config = config or VolumetricNebulaConfig()
    if starless.ndim != 3 or starless.shape[2] != 3 or min(starless.shape[:2]) == 0:
        raise ValueError("starless must have nonempty shape (H, W, 3)")
    if starless.dtype != np.float32:
        raise ValueError("starless must be float32")
    if not np.isfinite(starless).all() or starless.min() < 0.0 or starless.max() > 1.0:
        raise ValueError("starless must be finite and in [0, 1]")

    height, width = starless.shape[:2]
    aspect = width / height
    camera_z = default_camera_z(config.fov_y_deg)
    luma = cv2.cvtColor(starless, cv2.COLOR_RGB2GRAY)
    maps = estimate_nebula_depth_and_thickness(starless)
    underlay, mask, glow, relief, contour, dust_contour = _scene_maps(starless, luma, maps)
    back_tau = 0.15 + 0.24 * glow
    mid_tau = 0.25 + 0.56 * glow
    background, middle, foreground, blend, front_tau = _layer_colors(
        starless, underlay, mask, back_tau, mid_tau
    )

    back_depth = -0.93 + 0.33 * relief
    mid_depth = -0.37 + 0.41 * relief
    # Bright crests follow the middle body. Only dust separates substantially
    # from it, with the offset changing continuously over the local contour.
    front_depth = mid_depth + 0.12 + 0.18 * contour + dust_contour * (0.14 + 0.10 * contour)
    layers = (
        (_Layer(background, back_tau, back_depth, 1.50), config.background_particles),
        (
            _Layer(middle, mid_tau, mid_depth, 1.48, detail_fraction=0.34, detail_offset=0.055),
            config.midground_particles,
        ),
        (
            _Layer(
                foreground, front_tau, front_depth, 1.72,
                detail_fraction=0.30, detail_offset=0.025, detail_radius_mult=0.78, adaptive_coverage=True,
            ),
            config.foreground_particles,
        ),
    )
    underlay_luma = cv2.cvtColor(underlay, cv2.COLOR_RGB2GRAY)
    rng = np.random.default_rng(config.seed)
    groups = (
        _sample_layer(layer, count, underlay_luma, maps, camera_z, aspect, rng)
        for layer, count in layers
    )
    positions, colors, sizes, opacities = (
        np.concatenate(values, axis=0).astype(np.float32) for values in zip(*groups)
    )
    cloud = ParticleCloud(positions, colors, sizes, opacities, config.seed, aspect, config.fov_y_deg)
    return VolumetricNebula(cloud, underlay, blend, mid_depth)
