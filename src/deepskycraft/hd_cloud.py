"""Full-resolution optical layers and ray-aligned relief for a nebula photograph."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
from numbers import Integral
from typing import TYPE_CHECKING

import cv2
import numpy as np

from .contracts import default_camera_z
from .nebula_depth import LocalEdit, NebulaDepthConfig, _smooth, estimate_nebula_depth_and_thickness
from .volumetric_nebula import _pull_glow, _smoothstep

if TYPE_CHECKING:
    from .cloud_drift import DriftField
    from .local_volume import LocalVolume


_OVERSCAN = 0.085  # Fraction of the half image extent added to each edge.
_WHITE_LIMIT = 1.0 - 2.0**-16
_OPTICAL_LIMIT = -math.log1p(-_WHITE_LIMIT)


@dataclass(frozen=True)
class HdCloudConfig:
    depth_range: float = 0.85
    cloud_thickness: float = 0.24
    depth_samples: int = 16
    foreground_samples: int = 8
    mesh_long_edge: int = 280
    fov_y_deg: float = 45.0
    seed: int = 42
    floating_sky_cut: bool = False
    veil_strength: float = 0.0

    def __post_init__(self) -> None:
        if any(not math.isfinite(value) or value < 0 for value in (self.depth_range, self.cloud_thickness)):
            raise ValueError("depth_range and cloud_thickness must be finite and nonnegative")
        for value, minimum in ((self.depth_samples, 1), (self.foreground_samples, 1), (self.mesh_long_edge, 2)):
            if not isinstance(value, Integral) or value < minimum:
                raise ValueError("Slice counts must be positive and the mesh needs at least two vertices per edge")
        if not 0.0 < self.fov_y_deg < 180.0:
            raise ValueError("fov_y_deg must be in (0, 180)")
        if not 0.0 <= self.veil_strength <= 1.0:
            raise ValueError("veil_strength must be in [0, 1]")


@dataclass(frozen=True)
class _CloudPhotometry:
    underlay: np.ndarray
    foreground: np.ndarray
    alpha: np.ndarray
    depth_blend: np.ndarray
    front_mask: np.ndarray
    transmittance: np.ndarray
    veil_rgb: np.ndarray | None = None
    veil_alpha: np.ndarray | None = None


@dataclass(frozen=True)
class HdNebulaCloud:
    """Scene planes at photo resolution. Positive world Z points toward the camera.

    The two RGB arrays use the photo's sRGB encoding. In optical space the matte
    replaces a fraction of the underlay with the foreground color.
    """

    underlay_rgb: np.ndarray
    foreground_rgb: np.ndarray
    foreground_alpha: np.ndarray
    main_depth: np.ndarray
    main_thickness: np.ndarray
    front_depth: np.ndarray
    front_thickness: np.ndarray
    dust_transmittance: np.ndarray
    aspect: float
    fov_y_deg: float
    bounds_min: tuple[float, float, float]
    bounds_max: tuple[float, float, float]
    config: HdCloudConfig
    dust_mask: np.ndarray
    _photometry: _CloudPhotometry
    edited_depth: np.ndarray
    edited_thickness: np.ndarray
    veil_offset: float = 0.0
    drift: DriftField | None = None
    local_volume: LocalVolume | None = None

    @property
    def depth_map(self) -> np.ndarray:
        """Image-sized float32 depth after smoothing and slope limiting."""
        return self.main_depth

    @property
    def veil_rgb(self) -> np.ndarray | None:
        return self._photometry.veil_rgb

    @property
    def veil_alpha(self) -> np.ndarray | None:
        return self._photometry.veil_alpha


def _to_optical(rgb: np.ndarray) -> np.ndarray:
    return -np.log1p(-np.minimum(rgb, _WHITE_LIMIT))


def _split_optical(
    rgb: np.ndarray, underlay: np.ndarray, matte: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    background = _to_optical(underlay)
    delta = _to_optical(rgb) - background
    headroom = np.where(delta < 0.0, background, _OPTICAL_LIMIT - background)
    required = np.max(np.abs(delta) / np.maximum(headroom, 1e-7), axis=2)
    alpha = np.clip(np.maximum(matte, required), 0.0, _WHITE_LIMIT)
    foreground = background + delta / np.maximum(alpha[..., None], 1e-7)
    return -np.expm1(-np.clip(foreground, 0.0, _OPTICAL_LIMIT)), alpha


def _limit_slice_slope(surface: np.ndarray, bevel: float, slope: float = 0.42) -> np.ndarray:
    """Round steep relief with upper and lower slope-limited envelopes."""
    height, width = surface.shape
    # Ray-aligned relief can project through itself on a dolly. Bound its
    # world-space slopes while leaving the optical texture at photo resolution.
    step = slope * (2.0 / height)
    axes = ((0, np.arange(height, dtype=np.float32)[:, None] * step),
            (1, np.arange(width, dtype=np.float32)[None, :] * step))

    def lower(values: np.ndarray) -> np.ndarray:
        for axis, ramp in axes:
            forward = np.minimum.accumulate(values - ramp, axis=axis) + ramp
            backward = np.flip(np.minimum.accumulate(np.flip(forward + ramp, axis), axis=axis), axis)
            values = backward - ramp
        return values

    return _smooth(0.5 * (lower(surface) - lower(-surface)), bevel)


def _build_photometry(rgb: np.ndarray, dust_mask: np.ndarray, short: int, bevel: float) -> _CloudPhotometry:
    luma = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    fine = _smooth(luma, max(0.8, short * 0.0015))
    local = _smooth(luma, max(2.0, short * 0.012))
    broad = _smooth(luma, max(3.0, short * 0.045))
    # Only darker-than-surrounding lanes need background reconstruction.
    # Keep a continuous copy of luminous cloud detail on the main relief.
    dust = _smoothstep((dust_mask - 0.08) / 0.65)
    absorption = dust * _smoothstep((broad - fine) / 0.085)
    mask = _smooth(absorption, max(0.65, short * 0.0017))
    confidence = 1.0 - _smoothstep(mask / 0.45)
    filled = _pull_glow(rgb, confidence)
    lift = mask
    underlay = rgb + 0.35 * lift[..., None] * np.clip(filled - rgb, 0, 0.18)
    filament = 0.025 * _smoothstep((fine - local) / 0.1)
    foreground, alpha = _split_optical(rgb, underlay, filament)
    return _CloudPhotometry(
        underlay, foreground, alpha, _smooth(lift, bevel), _smooth(mask, bevel), np.exp(-2.4 * dust),
    )


def _floating_signal(rgb: np.ndarray, short: int) -> tuple[np.ndarray, np.ndarray]:
    border = np.concatenate((rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]))
    sky_rgb = np.quantile(border, 0.20, axis=0).astype(np.float32)
    signal = np.maximum(rgb - sky_rgb, 0.0)
    luma = cv2.cvtColor(signal, cv2.COLOR_RGB2GRAY)
    broad = _smooth(luma, max(0.6, 0.018 * short))
    support = _smoothstep((np.maximum(broad, luma) - 0.008) / 0.048)
    for axis, size in enumerate(luma.shape):
        pixels = np.arange(size, dtype=np.float32)
        feather = _smoothstep(np.minimum(pixels, pixels[::-1]) / (0.14 * short))
        support *= feather[:, None] if axis == 0 else feather
    return signal, support


def _floating_photometry(
    signal: np.ndarray, support: np.ndarray, dust: np.ndarray, short: int, bevel: float, strength: float,
) -> _CloudPhotometry:
    photo = _build_photometry(signal, dust, short, bevel)
    target = signal * support[..., None]
    underlay = photo.underlay * support[..., None]
    matte = photo.alpha * support
    veil_rgb = veil_alpha = None
    if strength > 0.0:
        diffuse = cv2.merge([_smooth(channel, max(0.6, 0.035 * short)) for channel in cv2.split(signal)])
        diffuse *= support[..., None]
        luma = cv2.cvtColor(target, cv2.COLOR_RGB2GRAY)
        glow = cv2.cvtColor(diffuse, cv2.COLOR_RGB2GRAY)
        outer = _smoothstep((glow - 0.008) / 0.10) * (1.0 - _smoothstep((luma - 0.28) / 0.48))
        veil_alpha = (0.14 + 0.14 * outer) * outer * strength * support
        optical = _to_optical(target)
        # Move diffuse light forward while solving the rear optical composite
        # through the veil's transmission. The home ray retains its target RGB.
        emission = np.minimum(veil_alpha[..., None] * _to_optical(diffuse), 0.22 * strength * optical)
        veil_rgb = -np.expm1(-emission / np.maximum(veil_alpha[..., None], 1e-7))
        target = -np.expm1(-(optical - emission) / (1.0 - veil_alpha[..., None]))
        back = (_to_optical(underlay) - emission) / (1.0 - veil_alpha[..., None])
        underlay = -np.expm1(-np.clip(back, 0.0, _OPTICAL_LIMIT))
    foreground, alpha = _split_optical(target, underlay, matte)
    return _CloudPhotometry(
        underlay, foreground, alpha, photo.depth_blend, photo.front_mask,
        1.0 - support * (1.0 - photo.transmittance), veil_rgb, veil_alpha,
    )


def build_hd_nebula_cloud(
    starless: np.ndarray, *, star_xy: np.ndarray | None = None,
    depth_config: NebulaDepthConfig | None = None, config: HdCloudConfig | None = None,
    local_edits: Sequence[LocalEdit] | None = None,
    depth_input: np.ndarray | None = None, thickness_input: np.ndarray | None = None,
    _photometry: _CloudPhotometry | None = None,
) -> HdNebulaCloud:
    """Lift dust lanes and bright crests from a filled, full-resolution underlay."""
    config = config or HdCloudConfig()
    depth_config = depth_config or NebulaDepthConfig(depth_range=config.depth_range,
                                                     floating_sky_cut=config.floating_sky_cut)
    rgb = np.asarray(starless, dtype=np.float32)
    maps = estimate_nebula_depth_and_thickness(
        rgb, depth_config, edits=local_edits, star_xy=star_xy,
        depth_input=depth_input, thickness_input=thickness_input,
    )
    h, w = rgb.shape[:2]
    short = min(h, w)
    bevel = max(0.85, 0.006 * short)
    # Depth and thickness edits leave the dust estimate and optical layers unchanged.
    photo = _photometry
    if photo is None:
        if config.floating_sky_cut:
            signal, support = _floating_signal(rgb, short)
            photo = _floating_photometry(signal, support, maps.dust_mask, short, bevel, config.veil_strength)
        else:
            photo = _build_photometry(rgb, maps.dust_mask, short, bevel)

    # Round geometry over a few pixels to keep photographic boundaries crisp
    # while limiting the slope that the displaced mesh must cover.
    body_depth = _smooth(maps.depth, bevel)
    footing = _smooth(body_depth, 2.5 * bevel)
    body_depth += photo.depth_blend * (footing - body_depth)
    body_spread = config.cloud_thickness * _smooth(maps.thickness, bevel) / 0.28
    front_spread = config.cloud_thickness * (0.30 + 0.34 * photo.front_mask)
    if depth_config.preset == "galaxy":
        front_spread *= 0.62
    # Limit each envelope wall independently. Intermediate slices are convex
    # combinations of the two walls, so their slopes obey the same bound.
    slope = 0.32 if config.floating_sky_cut else 0.42
    main_far = _limit_slice_slope(body_depth - 0.5 * body_spread, bevel, slope)
    main_near = _limit_slice_slope(body_depth + 0.5 * body_spread, bevel, slope)
    if config.floating_sky_cut:
        # Lift the dust matte off the luminous body while preserving its home rays.
        gap = _smooth(0.07 + 0.17 * photo.front_mask, 2.5 * bevel)
        front_far = _limit_slice_slope(main_near + gap, bevel, slope)
        front_near = _limit_slice_slope(main_near + gap + np.minimum(front_spread, 0.34 - gap), bevel, slope)
    else:
        front_far = main_near
        front_near = _limit_slice_slope(body_depth + 0.5 * body_spread + front_spread, bevel)
    main_depth, main_thickness = 0.5 * (main_near + main_far), np.maximum(0.0, main_near - main_far)
    front_depth, front_thickness = 0.5 * (front_near + front_far), np.maximum(0.0, front_near - front_far)

    aspect = w / h
    home_z = default_camera_z(config.fov_y_deg)
    z_min = float(np.min(main_far))
    z_max = float(np.max(front_near))
    veil_offset = 0.0
    if photo.veil_rgb is not None:
        main_z = float(np.max(main_near))
        veil_offset = max(0.0, min(0.36 + 0.12 * config.veil_strength, 0.62 * home_z - main_z))
        z_max = max(z_max, main_z + veil_offset)
    if z_max >= home_z:
        raise ValueError("Cloud layers must fit in front of the home camera")
    extent = (1.0 + _OVERSCAN) * (1.0 - z_min / home_z)
    return HdNebulaCloud(
        photo.underlay, photo.foreground, photo.alpha, main_depth, main_thickness,
        front_depth, front_thickness, photo.transmittance,
        aspect, config.fov_y_deg, (-extent * aspect, -extent, z_min), (extent * aspect, extent, z_max), config,
        maps.dust_mask, photo, maps.depth, maps.thickness, veil_offset,
    )
