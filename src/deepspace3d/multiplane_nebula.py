"""Ray-aligned, disconnected nebula sheets with reconstructed backgrounds."""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Integral

import cv2
import numpy as np

from .contracts import default_camera_z
from .hd_cloud import HdCloudConfig, HdNebulaCloud, _limit_slice_slope
from .nebula_depth import _smooth, estimate_nebula_depth_and_thickness
from .volumetric_nebula import _pull_glow, _smoothstep


_LAYER_DEPTHS = (-0.58, -0.20, 0.16, 0.46)
_LAYER_NAMES = ("deep_base", "cool_cavity", "warm_ridge", "front_dust")
_RELIEF_AMPLITUDES = (0.045, 0.055, 0.065, 0.075)
_OVERSCAN = 0.18  # UV width of the tapered edge continuation.
_BASE_GUARD = 0.55  # Guard band for custom poses outside the canyon path.
_LUMA_WEIGHTS = np.array(((0.2126, 0.7152, 0.0722),), dtype=np.float32)


@dataclass(frozen=True)
class MultiplaneLayer:
    """Straight-alpha sRGB texture and a world-space displacement map."""

    rgb: np.ndarray
    alpha: np.ndarray
    depth_z: float
    relief: np.ndarray
    name: str


@dataclass(frozen=True)
class MultiplaneNebulaCloud:
    """Four separate sheets in back-to-front order."""

    layers: tuple[MultiplaneLayer, ...]
    aspect: float
    fov_y_deg: float
    bounds_min: tuple[float, float, float]
    bounds_max: tuple[float, float, float]
    dust_mask: np.ndarray


def _resize_photo(rgb: np.ndarray, edge: int) -> np.ndarray:
    h, w = rgb.shape[:2]
    scale = min(1.0, edge / max(h, w))
    if scale == 1.0:
        return rgb
    return cv2.resize(rgb, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA)


def is_widefield_nebula(starless_rgb: np.ndarray, target_type: str) -> bool:
    """Look for nebula emission crossing the outer eight percent of the photo."""
    if target_type in ("galaxy", "remnant"):
        return False
    luma = cv2.cvtColor(_resize_photo(np.asarray(starless_rgb, dtype=np.float32), 480), cv2.COLOR_RGB2GRAY)
    h, w = luma.shape
    my, mx = math.ceil(0.08 * h), math.ceil(0.08 * w)
    edge = np.ones((h, w), dtype=bool)
    edge[my:h - my, mx:w - mx] = False
    border = luma[edge]
    # Estimate a sky percentile from faint sky candidates. Emission may occupy
    # most of the border and would bias a percentile of the whole border upward.
    sky_count = max(1, border.size // 8)
    sky = np.partition(border, sky_count - 1)[:sky_count]
    sky_p15 = np.percentile(sky, 15)
    return bool(np.mean(border > sky_p15 + 0.045) >= 0.35)


def _srgb_to_linear(rgb: np.ndarray) -> np.ndarray:
    return np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055)**2.4)


def _linear_to_srgb(rgb: np.ndarray) -> np.ndarray:
    return np.where(rgb <= 0.0031308, 12.92 * rgb, 1.055 * rgb**(1.0 / 2.4) - 0.055)


def _split_linear(target: np.ndarray, background: np.ndarray, matte: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Recover the source on aligned rays using a feasible straight-alpha cutout."""
    delta = target - background
    available = np.where(delta < 0.0, background, 1.0 - background)
    needed = np.max(np.abs(delta) / np.maximum(available, 1e-7), axis=2)
    alpha = np.clip(np.maximum(matte, needed), 0.0, 1.0)
    color = background + delta / np.maximum(alpha[..., None], 1e-7)
    return _linear_to_srgb(np.clip(color, 0.0, 1.0)), alpha


def _filament_texture(shape: tuple[int, int], seed: int) -> np.ndarray:
    """Low-amplitude, anisotropic bands for pixels missing photographic texture."""
    h, w = shape
    unit = max(0.4, min(h, w) / 1200)
    rng = np.random.default_rng(seed)
    texture = np.zeros(shape, np.float32)
    for dy, dx, angle, weight in ((7.0, 3.7, 33.0, 0.55), (3.0, 5.0, -27.0, 0.30), (1.8, 1.8, 0.0, 0.15)):
        grain = rng.standard_normal((max(2, math.ceil(h / (dy * unit))), max(2, math.ceil(w / (dx * unit)))), dtype=np.float32)
        band = cv2.resize(grain, (w, h), interpolation=cv2.INTER_CUBIC)
        rotation = cv2.getRotationMatrix2D((0.5 * w, 0.5 * h), angle, 1.0)
        texture += weight * cv2.warpAffine(band, rotation, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    return np.tanh(texture)


def _inpaint_glow(rgb: np.ndarray, alpha: np.ndarray, threshold: float, texture: np.ndarray,
                  *, cool: np.ndarray | None = None) -> np.ndarray:
    """Diffuse nearby known colors under the whole matte and feather its shoulders."""
    short = min(alpha.shape)
    fill = _smoothstep((alpha - 0.56 * threshold) / (0.44 * threshold))
    radius = max(1, round(0.0035 * short))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    fill = _smooth(cv2.dilate(fill, kernel), max(0.65, 0.0035 * short))
    fill = _smoothstep(fill / 0.90)
    confidence = 1.0 - fill
    if cool is not None:
        confidence *= 0.23 + 0.77 * cool
    small = _resize_photo(rgb, 512)
    size = small.shape[1], small.shape[0]
    weights = cv2.resize(confidence, size, interpolation=cv2.INTER_AREA)
    known = cv2.resize(rgb * confidence[..., None], size, interpolation=cv2.INTER_AREA)
    if float(weights.mean()) <= 1e-6:
        # A matte can cover the whole photo in a single-color emission field.
        glow = cv2.GaussianBlur(small, (0, 0), sigmaX=max(0.8, 0.04 * min(small.shape[:2])))
    else:
        glow = _pull_glow(known / np.maximum(weights[..., None], 1e-6), weights)
    if size != (rgb.shape[1], rgb.shape[0]):
        glow = cv2.resize(glow, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_CUBIC)
    # Keep fine photographic filaments and fill low-detail patches with faint
    # anisotropic texture at the same spatial scales as the surrounding gas.
    luma = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    detail = luma - _smooth(luma, max(1.0, 0.006 * short))
    glow_luma = cv2.cvtColor(glow, cv2.COLOR_RGB2GRAY)
    contrast = np.clip(0.58 * detail, -0.03, 0.03) / np.maximum(0.12, glow_luma)
    glow *= (1.0 + contrast + 0.065 * texture)[..., None]
    return np.clip(rgb + fill[..., None] * (glow - rgb), 0.0, 1.0)


def build_multiplane_nebula(
    starless_rgb: np.ndarray, *, star_xy: np.ndarray | None = None, fov_y_deg: float = 45.0,
    max_edge: int = 2400, seed: int = 42, source_cloud: HdNebulaCloud | None = None,
) -> MultiplaneNebulaCloud:
    """Separate photographic color and dust, then reconstruct the gas behind each cutout.

    Color is evidence for placement, with no narrowband calibration assumed.
    The seed controls the subtle texture in reconstructed regions.
    """
    if not isinstance(max_edge, Integral) or max_edge < 1:
        raise ValueError("max_edge must be a positive integer")
    home_z = default_camera_z(fov_y_deg)
    if home_z <= _LAYER_DEPTHS[-1] + _RELIEF_AMPLITUDES[-1]:
        raise ValueError("The home camera must be in front of all nebula layers")
    rgb = np.asarray(starless_rgb, dtype=np.float32)
    if rgb.ndim != 3 or rgb.shape[2] != 3 or min(rgb.shape[:2]) < 1:
        raise ValueError("RGB image must have nonempty shape (H, W, 3)")
    h, w = rgb.shape[:2]
    rgb = _resize_photo(rgb, min(max_edge, 2400))
    height, width = rgb.shape[:2]
    if source_cloud is None:
        if star_xy is not None and (height, width) != (h, w):
            star_xy = (star_xy + 0.5) * np.float32((width / w, height / h)) - 0.5
        maps = estimate_nebula_depth_and_thickness(rgb, star_xy=star_xy)
        dust_mask, depth = maps.dust_mask, maps.depth
    else:
        # These maps already include the target preset, cavity, imported maps
        # and local edits. Downsample the same geometry for live preview.
        if source_cloud.edited_depth.shape != (h, w):
            raise ValueError("Source cloud dimensions must match the starless image")
        dust_mask = _resize_photo(source_cloud.dust_mask, max(height, width))
        depth = _resize_photo(source_cloud.edited_depth, max(height, width))
    short = min(height, width)
    luma = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    fine = _smooth(luma, max(0.65, 0.0015 * short))
    local = _smooth(luma, max(1.0, 0.012 * short))
    broad = _smooth(luma, max(1.5, 0.045 * short))
    feather = max(0.65, 0.004 * short)
    texture = _filament_texture(luma.shape, seed)

    # Boost weaker dust evidence in softly stretched photos. Retain the
    # surrounding-light test so dark sky alone cannot form an opaque cliff.
    dust_scale = max(0.32, float(np.percentile(dust_mask, 98)))
    dust = _smoothstep((dust_mask * max(1.0, 0.66 / dust_scale) - 0.16) / 0.55)
    obscuration = dust * _smoothstep((broad - local + 0.03) / 0.12)
    dust_matte = 0.88 * _smooth(obscuration, feather)
    dust_rgb = 0.08 * rgb
    source = _srgb_to_linear(rgb)
    dust_light = _srgb_to_linear(dust_rgb)
    dust_glow = _srgb_to_linear(_inpaint_glow(rgb, dust_matte, 0.20, texture))
    # Match the dust's attenuation to the recovered light on its home ray.
    # This keeps registered lanes from imprinting a second, darker silhouette.
    dust_bevel = max(0.65, 0.0025 * short)
    observed = _smooth(cv2.transform(source - dust_light, _LUMA_WEIGHTS), dust_bevel)
    restored = _smooth(cv2.transform(dust_glow - dust_light, _LUMA_WEIGHTS), dust_bevel)
    transmission = observed / np.maximum(restored, 1e-7)
    dust_alpha = np.minimum(dust_matte, np.clip(1.0 - transmission, 0.0, 1.0))
    # Keep every channel representable after compensating the transmission.
    channel_limit = np.min((1.0 - source) / np.maximum(1.0 - dust_light, 1e-7), axis=2)
    dust_alpha = np.minimum(dust_alpha, channel_limit)
    behind_dust_light = (source - dust_alpha[..., None] * dust_light) / (1.0 - dust_alpha[..., None])
    behind_dust = _linear_to_srgb(np.clip(behind_dust_light, 0.0, 1.0))

    red, green, blue = cv2.split(rgb)
    warm = np.clip(red - 0.72 * blue - 0.12 * green, 0.0, 1.0)
    warm_color = _smoothstep((warm - 0.04) / 0.18)
    crest = _smoothstep((fine - broad - 0.007) / 0.075)
    warm_matte = 0.82 * _smooth(warm_color * (0.62 + 0.38 * crest) * (1.0 - 0.85 * dust_alpha), feather)
    red, green, blue = cv2.split(behind_dust)
    cool = np.clip(blue + 0.35 * green - 0.45 * red, 0.0, 1.0)
    cool_preference = _smoothstep((cool / (0.08 + np.maximum(red, blue)) - 0.23) / 0.53)
    behind_warm = _inpaint_glow(behind_dust, warm_matte, 0.25, texture, cool=cool_preference)
    behind_warm_light = _srgb_to_linear(behind_warm)
    # A warm emission ridge should not introduce a second absorbing layer.
    # Bound the fill's luminance before solving its foreground color.
    observed = cv2.transform(behind_dust_light, _LUMA_WEIGHTS)
    restored = cv2.transform(behind_warm_light, _LUMA_WEIGHTS)
    fill_limit = np.minimum(1.0, observed * (1.0 + 0.15 * warm_matte) / np.maximum(restored, 1e-7))
    behind_warm_light *= fill_limit[..., None]
    behind_warm = _linear_to_srgb(behind_warm_light)
    warm_rgb, warm_alpha = _split_linear(behind_dust_light, behind_warm_light, warm_matte)

    red, green, blue = cv2.split(behind_warm)
    cool = np.clip(blue + 0.35 * green - 0.45 * red, 0.0, 1.0)
    cavity_luma = cv2.cvtColor(behind_warm, cv2.COLOR_RGB2GRAY)
    support = _smoothstep((cavity_luma - np.percentile(luma, 12)) / 0.18)
    cool_matte = 0.78 * _smooth(_smoothstep((cool - 0.045) / 0.29) * (0.32 + 0.68 * support), feather)
    diffuse = cv2.GaussianBlur(behind_warm, (0, 0), sigmaX=max(0.7, 0.0025 * short))
    deep_rgb = 0.26 * diffuse + 0.74 * behind_warm
    cool_rgb, cool_alpha = _split_linear(behind_warm_light, _srgb_to_linear(deep_rgb), cool_matte)

    sigma = max(1.0, 0.025 * short)
    depth = _smooth(depth, sigma)
    spacing = 1.0
    spread = None
    if source_cloud is None:
        depth = depth / max(0.04, float(np.max(np.abs(depth))))
    else:
        # Keep the base sheet fixed for the camera's frustum test. Even at
        # minimum thickness leave room between the sheets for the star bands.
        defaults = HdCloudConfig()
        thickness_scale = source_cloud.config.cloud_thickness / defaults.cloud_thickness
        spacing += 0.12 * (min(thickness_scale, 2.5) - 1.0)
        thickness = _resize_photo(source_cloud.edited_thickness, max(height, width))
        spread = (_smooth(thickness, sigma) - 0.17) * thickness_scale
        # A fixed reference preserves the strength slider and uniform map edits.
        # Bound the displacement so no two neighboring sheets can intersect.
        depth = depth / (0.25 * defaults.depth_range)
    textures = ((deep_rgb, np.ones_like(luma)), (cool_rgb, cool_alpha), (warm_rgb, warm_alpha), (dust_rgb, dust_alpha))
    layers = []
    for (color, alpha), z, amplitude, name in zip(textures, _LAYER_DEPTHS, _RELIEF_AMPLITUDES, _LAYER_NAMES):
        offset = z - _LAYER_DEPTHS[0]
        surface = depth if spread is None else np.tanh(depth + offset * spread / amplitude)
        relief = _limit_slice_slope(surface * amplitude, feather, slope=0.26)
        layers.append(MultiplaneLayer(color, alpha, z + offset * (spacing - 1.0), relief, name))
    aspect = w / h
    z_min = layers[0].depth_z + float(layers[0].relief.min())
    z_max = layers[-1].depth_z + float(layers[-1].relief.max())
    half_height = (1.0 + 2.0 * _BASE_GUARD) * (1.0 - z_min / home_z)
    return MultiplaneNebulaCloud(tuple(layers), aspect, fov_y_deg, (-aspect * half_height, -half_height, z_min),
                                (aspect * half_height, half_height, z_max), dust_mask)
