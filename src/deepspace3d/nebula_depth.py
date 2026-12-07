"""Multiscale depth, thickness, and dust estimates for an RGB nebula image."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
from PIL import Image


@dataclass(frozen=True)
class LocalEdit:
    """Gaussian edit centered in normalized image coordinates from the top left.

    Radius is the standard deviation in units of the image's shorter side.
    Deltas are in scene units and apply to the respective maps independently.
    """

    cx: float
    cy: float
    radius: float
    depth_delta: float = 0.0
    thickness_delta: float = 0.0

    def __post_init__(self) -> None:
        if not (0.0 <= self.cx <= 1.0 and 0.0 <= self.cy <= 1.0):
            raise ValueError("Local edit center must be in [0, 1] on both axes")
        if not 0.01 <= self.radius <= 1.0:
            raise ValueError("Local edit radius must be in [0.01, 1]")
        if not (math.isfinite(self.depth_delta) and math.isfinite(self.thickness_delta)):
            raise ValueError("Local edit deltas must be finite")


@dataclass(frozen=True)
class NebulaDepthConfig:
    preset: str = "auto"
    depth_range: float = 0.70
    thickness_min: float = 0.06
    thickness_max: float = 0.28
    dark_dust_foreground_boost: float = 0.45
    chromatic_weight: float = 0.20
    smooth_sigma_frac: float = 0.03
    chromatic_layering: float = 0.28
    cavity_mode: bool = False
    cavity_center_xy: tuple[float, float] | None = None
    floating_sky_cut: bool = False

    def __post_init__(self) -> None:
        if self.preset not in ("auto", "emission", "reflection", "dark_dust", "galaxy", "remnant"):
            raise ValueError(f"Unknown nebula preset: {self.preset!r}")
        if not math.isfinite(self.depth_range) or self.depth_range < 0.0:
            raise ValueError("depth_range must be nonnegative and finite")
        if not (0.0 <= self.thickness_min <= self.thickness_max < math.inf):
            raise ValueError("Require 0 <= thickness_min <= thickness_max < infinity")
        if not 0.0 <= self.dark_dust_foreground_boost <= 1.0:
            raise ValueError("dark_dust_foreground_boost must be in [0, 1]")
        if not 0.0 <= self.chromatic_weight <= 1.0:
            raise ValueError("chromatic_weight must be in [0, 1]")
        if not 0.0 <= self.smooth_sigma_frac <= 1.0:
            raise ValueError("smooth_sigma_frac must be in [0, 1]")
        if not 0.0 <= self.chromatic_layering <= 1.0:
            raise ValueError("chromatic_layering must be in [0, 1]")
        center = self.cavity_center_xy
        if center is not None and (len(center) != 2 or not all(0.0 <= v <= 1.0 for v in center)):
            raise ValueError("Cavity center must be normalized image coordinates in [0, 1]")


@dataclass(frozen=True)
class DepthThicknessMaps:
    """Image-sized float32 maps. Positive depth points toward the home camera.

    Depth is in [-depth_range/2, depth_range/2], thickness is in
    [thickness_min, thickness_max], and both weights are in [0, 1].
    """

    depth: np.ndarray
    thickness: np.ndarray
    density_weight: np.ndarray
    dust_mask: np.ndarray


def _smooth(image: np.ndarray, sigma: float) -> np.ndarray:
    if sigma < 0.3:
        return image
    if sigma <= 8.0:
        return cv2.GaussianBlur(image, (0, 0), sigmaX=sigma, sigmaY=sigma)

    # Large Gaussian scales are evaluated on an area-downsampled image.
    h, w = image.shape
    step = math.ceil(sigma / 6.0)
    small_w = max(1, math.ceil(w / step))
    small_h = max(1, math.ceil(h / step))
    small = cv2.resize(image, (small_w, small_h), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(
        small, (0, 0), sigmaX=sigma * small_w / w, sigmaY=sigma * small_h / h
    )
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def _guided_filter(guide: np.ndarray, src: np.ndarray, radius: int, eps: float) -> np.ndarray:
    """Average local linear models of the source using constant-time box filters."""
    guide = np.asarray(guide, dtype=np.float32)
    src = np.asarray(src, dtype=np.float32)
    size = (2 * radius + 1, 2 * radius + 1)
    mean_guide = cv2.boxFilter(guide, -1, size)
    mean_src = cv2.boxFilter(src, -1, size)
    variance = cv2.boxFilter(guide * guide, -1, size) - mean_guide**2
    covariance = cv2.boxFilter(guide * src, -1, size) - mean_guide * mean_src
    slope = covariance / (np.maximum(variance, 0.0) + eps)
    intercept = mean_src - slope * mean_guide
    return cv2.boxFilter(slope, -1, size) * guide + cv2.boxFilter(intercept, -1, size)


def estimate_dust_from_star_counts(
    star_xy: np.ndarray, luma: np.ndarray, *, backdrop_luma: np.ndarray | None = None,
) -> np.ndarray:
    """Estimate dust from missing stars where the image also shows a light deficit."""
    h, w = luma.shape
    xy = np.asarray(star_xy, dtype=np.float32)
    if xy.ndim != 2 or xy.shape[1] != 2:
        raise ValueError("star_xy must have shape (N, 2) in pixel coordinates")
    xy = xy[np.isfinite(xy).all(axis=1) & (xy >= 0).all(axis=1)
            & (xy[:, 0] < w) & (xy[:, 1] < h)]
    if len(xy) < 64:
        return np.zeros_like(luma, dtype=np.float32)

    cell = max(1.0, min(math.sqrt(10.0 * h * w / len(xy)), min(h, w) / 14))
    cols, rows = math.ceil(w / cell), math.ceil(h / cell)
    x, y = np.minimum(((xy + 0.5) * (cols / w, rows / h)).astype(np.intp), (cols - 1, rows - 1)).T
    counts = np.bincount(y * cols + x, minlength=rows * cols).reshape(rows, cols).astype(np.float32)
    local = _smooth(counts, 1.15)
    broad = _smooth(counts, 4.5)
    depletion = np.clip(1.0 - local / np.maximum(broad, 1e-6), 0.0, 1.0)
    # In sparse fields, a broad signal needs more than a single isolated star.
    depletion *= np.clip(broad * 1.5, 0.0, 1.0)
    depletion = cv2.resize(depletion, (w, h), interpolation=cv2.INTER_LINEAR)
    if backdrop_luma is None:
        backdrop_luma = _smooth(luma, max(2.0, 0.16 * min(h, w)))
    darkness = np.clip((backdrop_luma - luma - 0.006) / (0.025 + 0.30 * backdrop_luma), 0.0, 1.0)
    return depletion * darkness


def _dust_from_surround(
    fine: np.ndarray, medium: np.ndarray, broad: np.ndarray, distance: int
) -> tuple[np.ndarray, np.ndarray]:
    h, w = medium.shape
    # Brighter material on both sides of a cloud distinguishes a dust lane
    # from empty sky next to a single illuminated boundary.
    rows = np.arange(h)
    cols = np.arange(w)
    vertical = np.minimum(medium[np.maximum(rows - distance, 0)], medium[np.minimum(rows + distance, h - 1)])
    horizontal = np.minimum(
        medium[:, np.maximum(cols - distance, 0)], medium[:, np.minimum(cols + distance, w - 1)]
    )
    enclosed = np.maximum(vertical, horizontal)
    local = 0.65 * medium + 0.35 * fine
    deficit = 0.45 * broad + 0.55 * enclosed - local
    contrast = np.clip((deficit - 0.012) / (0.045 + 0.24 * broad), 0.0, 1.0)
    bright_surround = np.clip((np.minimum(broad, enclosed) - 0.035) / 0.15, 0.0, 1.0)
    return contrast * bright_surround, np.maximum(broad, enclosed)


def _weighted_ellipse(weights: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the centroid and the minor/major variances and axes in pixel coordinates."""
    moments = cv2.moments(weights)
    mass = moments["m00"]
    center = np.array((moments["m10"], moments["m01"])) / mass
    covariance = np.array(((moments["mu20"], moments["mu11"]), (moments["mu11"], moments["mu02"]))) / mass
    variances, axes = np.linalg.eigh(covariance)
    return center, variances, axes


def _galaxy_geometry(
    medium: np.ndarray, fine: np.ndarray, ridges: np.ndarray, dust: np.ndarray, rgb: np.ndarray,
    span: float, radius: int, guide_eps: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Place resolved arm structure on an inclined stellar disk and central bulge."""
    sky, peak = np.percentile(medium, (25, 99.7))
    if peak - sky < 1e-5:
        return np.zeros_like(medium), np.zeros_like(medium)
    signal = np.clip((medium - sky) / (peak - sky), 0.0, 1.0)
    weights = np.maximum(signal - 0.07, 0.0)**1.5
    (cx, cy), variances, axes = _weighted_ellipse(weights)
    minor_sigma, major_sigma = np.sqrt(np.maximum(variances, 1.0))
    if axes[1, 0] < 0.0:
        axes[:, 0] *= -1  # Define a consistent near side for a given orientation.
    y, x = np.ogrid[:medium.shape[0], :medium.shape[1]]
    dx, dy = x.astype(np.float32) - np.float32(cx), y.astype(np.float32) - np.float32(cy)
    minor_x, minor_y = (axes[:, 0] / minor_sigma).astype(np.float32)
    major_x, major_y = (axes[:, 1] / major_sigma).astype(np.float32)
    minor = dx * minor_x + dy * minor_y
    major = dx * major_x + dy * major_y
    r_squared = minor**2 + major**2
    bulge = np.exp(-r_squared)
    support = np.clip((signal - 0.015) / 0.115, 0.0, 1.0)
    support = support**2 * (3.0 - 2.0 * support)
    inclination = math.sqrt(max(0.0, 1.0 - (minor_sigma / major_sigma)**2))
    disk = 0.46 * inclination * np.tanh(minor / 1.65) * np.exp(-0.075 * r_squared)
    # Resolve lanes narrower than the multiscale dust estimate. Smooth before
    # measuring contrast so pixel noise cannot lift individual mesh vertices.
    deficit = np.clip((medium - fine) / span, 0.0, 1.0)
    lanes = np.clip(dust + 1.6 * deficit, 0.0, 1.0)
    # Both pink HII knots and blue associations have excess red or blue
    # relative to green. Only luminous arm crests receive the extra thickness.
    red, green, blue = cv2.split(rgb)
    chroma = _smooth(np.maximum(red, blue) - green, max(0.9, radius * 0.45))
    knots = np.clip(chroma / (medium + 0.08), 0.0, 1.0)
    arms = np.clip(ridges * (1.8 + 3.0 * knots), 0.0, 1.0)
    relief = _guided_filter(fine, 0.16 * lanes + 0.12 * arms, radius, guide_eps)
    body = _guided_filter(fine, 0.10 * lanes + 0.35 * arms, radius, guide_eps)
    depth = support * (disk + 0.51 * bulge + (1.0 - bulge) * relief)
    thickness = support * (0.05 + 0.30 * bulge + body)
    return depth, thickness


def _remnant_geometry(medium: np.ndarray, glow: np.ndarray, ridges: np.ndarray, span: float) -> np.ndarray:
    short = min(medium.shape)
    # Closing the luminous shell estimates the glow that would fill its cavity.
    # Work on a compact map so the closing radius stays cheap on large photos.
    scale = min(1.0, 192 / max(medium.shape))
    width, height = (max(1, round(size * scale)) for size in medium.shape[::-1])
    small = cv2.resize(medium, (width, height), interpolation=cv2.INTER_AREA)
    diameter = 2 * max(1, round(0.19 * short * scale)) + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (diameter, diameter))
    fill = _smooth(cv2.morphologyEx(small, cv2.MORPH_CLOSE, kernel), max(0.6, 0.012 * short * scale))
    fill = cv2.resize(fill, medium.shape[::-1], interpolation=cv2.INTER_LINEAR)
    cavity = np.clip((fill - medium) / span, 0.0, 1.0)
    return 0.18 * glow + 0.55 * ridges - 0.23 * cavity


def _nebula_relief(
    rgb: np.ndarray, config: NebulaDepthConfig, luma: np.ndarray, fine: np.ndarray, medium: np.ndarray,
    glow: np.ndarray, ridges: np.ndarray, dust: np.ndarray, backdrop_luma: np.ndarray, *,
    scale: float, low: float, span: float, radius: int, guide_eps: float,
) -> np.ndarray:
    # Smooth color before forming the signed warm/cool signal. Faint color
    # differences in near-black sky have little effect on depth.
    warm = _smooth(rgb[:, :, 0] - rgb[:, :, 2], max(0.7, 0.20 * scale))
    chroma = np.clip(warm / (medium + 0.12), -1.0, 1.0)

    preset = config.preset
    if preset == "auto":
        # Estimate color and dust contributions continuously for mixed targets.
        color_bias = float(np.sum(chroma * medium, dtype=np.float64))
        color_bias /= max(float(np.sum(medium, dtype=np.float64)), 1e-6)
        chroma_sign = float(np.clip(3.0 * color_bias, -1.0, 1.0))
        dust_strength = 1.0 + min(0.6, 4.0 * float(np.mean(dust)))
        glow_weight = 0.76
    else:
        glow_weight, chroma_sign, dust_strength = {
            "emission": (0.84, 1.0, 0.90),
            "reflection": (0.73, -1.0, 0.80),
            "dark_dust": (0.60, 0.35, 1.65),
        }[preset]

    relief = (
        glow_weight * glow
        + 0.48 * ridges
        + config.chromatic_weight * chroma_sign * chroma * glow
    )
    # A dark lane overlays the luminous material around it. Use the broad
    # backdrop as its reference surface before bringing it forward.
    backdrop = glow_weight * np.clip((backdrop_luma - low) / span, 0.0, 1.0)
    boost = config.dark_dust_foreground_boost
    dust_foreground = np.clip(dust * dust_strength * (boost / 0.35), 0.0, 1.0)
    relief += dust_foreground * np.maximum(backdrop + boost - relief, 0.0)
    relief = _guided_filter(luma, relief, radius, guide_eps)
    if config.chromatic_layering:
        red, green, blue = cv2.split(rgb)
        # Red and gold advance. Cyan and blue recede, even in mixed palettes
        # where a single global color bias would cancel their separation.
        opponent = (red - 0.70 * blue - 0.30 * green) / (np.maximum.reduce((red, green, blue)) + 0.10)
        warm_score = np.clip((opponent - 0.055) / 0.65, 0.0, 1.0)
        cool_score = np.clip((-opponent - 0.055) / 0.65, 0.0, 1.0)
        emission = np.clip((fine - low + 0.06) / (0.60 * span + 0.06), 0.0, 1.0)
        layering = (warm_score - cool_score) * emission * (1.0 - dust)
        relief += config.chromatic_layering * _guided_filter(opponent, layering, radius, guide_eps)
    return np.clip(relief, 0.0, 1.0) - 0.5


def estimate_nebula_depth_and_thickness(
    rgb: np.ndarray,
    config: NebulaDepthConfig | None = None,
    edits: Sequence[LocalEdit] | None = None,
    *,
    star_xy: np.ndarray | None = None,
    depth_input: np.ndarray | None = None,
    thickness_input: np.ndarray | None = None,
) -> DepthThicknessMaps:
    """Estimate image-space relief and thickness from normalized RGB."""
    config = config or NebulaDepthConfig()
    rgb = np.asarray(rgb, dtype=np.float32)
    if rgb.ndim != 3 or rgb.shape[2] != 3 or min(rgb.shape[:2]) == 0:
        raise ValueError("RGB image must have nonempty shape (H, W, 3)")
    if not np.isfinite(rgb).all() or np.any((rgb < 0.0) | (rgb > 1.0)):
        raise ValueError("RGB values must be finite and in [0, 1]")

    h, w = rgb.shape[:2]
    short_side = min(h, w)
    scale = config.smooth_sigma_frac * short_side
    luma = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    fine = _smooth(luma, max(0.6, 0.04 * scale))
    medium = _smooth(luma, max(1.0, 0.30 * scale))
    broad = _smooth(luma, max(1.5, scale))

    # Set the tone scale from the smoothed image so individual stars are
    # less likely to dominate the depth or thickness of a cloud.
    low, high = map(float, np.percentile(medium, (8, 97)))
    span = max(high - low, 0.075)
    glow = np.clip((0.55 * broad + 0.45 * medium - low) / span, 0.0, 1.0)
    ridges = np.clip((0.75 * (medium - broad) + 0.25 * (fine - medium)) / span, 0.0, 1.0)
    structure = np.clip((np.abs(medium - broad) + 0.45 * np.abs(fine - medium)) / span, 0.0, 1.0)

    radius = max(0, round(0.16 * scale))
    guide_eps = 0.00035
    dust, backdrop_luma = _dust_from_surround(fine, medium, broad, max(2, round(2.0 * scale)))
    dust = np.clip(_guided_filter(luma, dust, radius, guide_eps), 0.0, 1.0)
    if star_xy is not None and len(star_xy) >= 64:
        regional_luma = np.maximum(backdrop_luma, _smooth(luma, max(2.0, 0.16 * short_side)))
        star_dust = estimate_dust_from_star_counts(star_xy, luma, backdrop_luma=regional_luma)
        # Independent evidence can increase the photometric lane probability.
        dust += (1.0 - dust) * np.clip(_guided_filter(luma, star_dust, radius, guide_eps), 0.0, 1.0)
        backdrop_luma = backdrop_luma + star_dust * (regional_luma - backdrop_luma)
    preset = config.preset
    if preset == "galaxy":
        relief, body = _galaxy_geometry(medium, fine, ridges, dust, rgb, span, radius, guide_eps)
    else:
        body = _guided_filter(luma, 0.58 * glow + 0.60 * structure + 0.27 * dust, radius, guide_eps)
        body = np.clip(body, 0.0, 1.0)
        if preset == "remnant":
            relief = _remnant_geometry(medium, glow, ridges, span)
        else:
            relief = _nebula_relief(
                rgb, config, luma, fine, medium, glow, ridges, dust, backdrop_luma,
                scale=scale, low=low, span=span, radius=radius, guide_eps=guide_eps,
            )
    if config.cavity_mode and depth_input is None and preset in ("emission", "reflection"):
        core = _smooth(luma, max(1.0, 0.035 * short_side))
        if config.cavity_center_xy is None:
            cy, cx = np.unravel_index(core.argmax(), core.shape)
        else:
            u, v = config.cavity_center_xy
            cx, cy = u * (w - 1), v * (h - 1)
        y, x = np.ogrid[:h, :w]
        r2 = ((x.astype(np.float32) - cx)**2 + (y.astype(np.float32) - cy)**2) / (0.12 * short_side)**2
        brightness = np.clip((core - low) / span, 0.0, 1.0)
        bowl = np.exp(-0.5 * r2) * brightness
        ring = (r2 / 2.0) * np.exp(1.0 - 0.5 * r2) * np.clip(0.65 * glow + 2.0 * ridges, 0.0, 1.0)
        shift = -0.24 * bowl * (1.0 - dust)**2 + 0.12 * ring + 0.10 * bowl * dust
        relief += _smooth(shift, max(0.8, 0.006 * short_side))
    if config.floating_sky_cut and depth_input is None:
        # Broad relief separates large structures without embossing fine photographic texture.
        wall = _smooth(dust, max(0.8, 0.012 * short_side))
        relief += (0.16 if preset == "galaxy" else 0.22) * wall
        if preset != "galaxy":
            red, green, blue = cv2.split(rgb)
            opponent = (red - 0.75 * blue - 0.25 * green) / (np.maximum(red, blue) + 0.10)
            lobes = np.clip(opponent / 0.55, -1.0, 1.0) * np.clip(1.5 * glow, 0.0, 1.0)
            relief += 0.08 * _smooth(lobes, max(1.0, 0.045 * short_side)) * (1.0 - wall)
    # Imported planes are normalized pixel values, on the working image grid.
    if depth_input is not None:
        relief = depth_input - 0.5
    if thickness_input is not None:
        body = thickness_input
    depth = relief * config.depth_range
    thickness = config.thickness_min + (config.thickness_max - config.thickness_min) * body
    density = np.clip(0.50 * np.sqrt(medium) + 0.27 * glow + 0.34 * structure + 0.36 * dust, 0.0, 1.0)

    if edits:
        # Use pixel centers, preserving an isotropic edit in image space.
        x = (np.arange(w, dtype=np.float64) + 0.5) / w
        y = (np.arange(h, dtype=np.float64) + 0.5) / h
        depth = depth.astype(np.float64)
        thickness = thickness.astype(np.float64)
        for edit in edits:
            dx = (x - edit.cx) * (w / short_side) / edit.radius
            dy = (y - edit.cy) * (h / short_side) / edit.radius
            # Evaluate the Gaussian along each axis. A dab normally changes
            # just one map, so scale one axis before forming the outer product.
            gx, gy = np.exp(-0.5 * dx**2), np.exp(-0.5 * dy**2)
            if edit.depth_delta:
                depth += np.multiply.outer(gy * edit.depth_delta, gx)
            if edit.thickness_delta:
                thickness += np.multiply.outer(gy * edit.thickness_delta, gx)

    return DepthThicknessMaps(
        np.clip(depth, -0.5 * config.depth_range, 0.5 * config.depth_range).astype(np.float32),
        np.clip(thickness, config.thickness_min, config.thickness_max).astype(np.float32),
        density.astype(np.float32),
        dust.astype(np.float32),
    )


def save_depth_diagnostics(maps: DepthThicknessMaps, out_dir: str | Path) -> dict[str, Path]:
    """Save depth centered on middle gray, relative thickness, and absolute dust weight."""
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    depth_extent = max(float(np.max(np.abs(maps.depth))), 1e-6)
    thickness_min = float(np.min(maps.thickness))
    thickness_extent = max(float(np.max(maps.thickness)) - thickness_min, 1e-6)
    planes = {
        "depth": ("depth_map.png", 0.5 + 0.5 * maps.depth / depth_extent),
        "thickness": ("thickness_map.png", (maps.thickness - thickness_min) / thickness_extent),
        "dust_mask": ("dust_mask.png", maps.dust_mask),
    }
    paths = {}
    for name, (filename, plane) in planes.items():
        path = root / filename
        pixels = np.rint(255 * np.clip(plane, 0.0, 1.0)).astype(np.uint8)
        Image.fromarray(pixels).save(path)
        paths[name] = path
    return paths
