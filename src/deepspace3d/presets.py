"""Built-in nebula settings and lightweight RGB post-processing."""

from __future__ import annotations

from dataclasses import dataclass
import math
import re

import cv2
import numpy as np

from .contracts import CameraPose, default_camera_z, look_at
from .nebula_depth import _dust_from_surround, _weighted_ellipse
from .volume_grid import _shell_geometry


TARGET_TYPES = ("auto", "emission", "dark_dust", "reflection", "galaxy", "remnant")


@dataclass(frozen=True)
class TargetProfile:
    key: str
    label: str
    depth_preset: str
    depth_range: float
    cloud_thickness: float
    depth_samples: int
    camera_mode: str
    dolly_fraction: float
    orbit_deg: float
    duration_sec: float
    engine: str = "hd_cloud"


TARGET_PROFILES: dict[str, TargetProfile] = {
    "emission": TargetProfile("emission", "发射星云", "emission", 0.85, 0.24, 16, "elliptical", 0.34, 16.0, 10.0),
    "dark_dust": TargetProfile("dark_dust", "暗尘埃分子云", "dark_dust", 0.95, 0.28, 18, "s_glide", 0.32, 18.0, 12.0),
    "reflection": TargetProfile("reflection", "反射星云", "reflection", 0.80, 0.22, 16, "breathe", 0.28, 18.0, 10.0),
    "galaxy": TargetProfile("galaxy", "星系", "galaxy", 0.95, 0.20, 16, "elliptical", 0.26, 18.0, 12.0),
    "remnant": TargetProfile("remnant", "孤立遗迹/壳层", "remnant", 0.82, 0.22, 16, "push_in", 0.32, 16.0, 10.0),
}

_CATALOG_HINTS = re.compile(
    r"(?<![a-z0-9])(?:"
    r"(?P<galaxy>m[ _-]?(?:31|33|51|63|64|74|81|82|94|101|104|106)|ngc[ _-]?(?:253|891|4565)|andromeda|markarian|仙女座星系|马卡良)|"
    r"(?P<dark_dust>ldn(?:[ _-]?\d+)?|barnard(?:[ _-]?\d+)?|b[ _-]?33|ic[ _-]?434|shark|horsehead)|"
    r"(?P<reflection>m[ _-]?45|ngc[ _-]?7023|iris|witch|pleiades|昴星团|小蓝鲸)|"
    r"(?P<remnant>m[ _-]?(?:1|97)|面纱|蟹状|ngc[ _-]?(?:6960|6992|6888)|veil|crescent)|"
    r"(?P<emission>orion|猎户|北美星云|ngc[ _-]?(?:281|1499|7000|7380)|ic[ _-]?(?:410|1396|1805|1848)|m[ _-]?(?:42|8|16|17|20)|sh2(?:[ _-]?\d+)?)"
    r")(?![a-z0-9])", re.IGNORECASE,
)


def _has_shell(mask: np.ndarray, signal: np.ndarray) -> bool:
    contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None:
        return False
    arc_candidate = False
    for contour, (_, _, child, parent) in zip(contours, hierarchy[0], strict=True):
        area = cv2.contourArea(contour)
        x, y, w, h = cv2.boundingRect(contour)
        touches_edge = x == 0 or y == 0 or x + w == mask.shape[1] or y + h == mask.shape[0]
        if parent >= 0 or area < 0.012 * mask.size or touches_edge:
            continue
        if child >= 0:
            hole = contours[child]
            hole_area = cv2.contourArea(hole)
            perimeter = cv2.arcLength(hole, True)
            if hole_area >= 0.20 * area and perimeter and 4 * math.pi * hole_area / perimeter**2 > 0.40:
                return True
        arc_candidate |= area < 0.72 * cv2.contourArea(cv2.convexHull(contour))
    if not arc_candidate:
        return False
    # Search for a shared radius only when a bright component can trace an open arc.
    scale = min(1.0, 96 / max(mask.shape))
    size = tuple(max(1, round(length * scale)) for length in mask.shape[::-1])
    return min(size) >= 16 and _shell_geometry(cv2.resize(signal, size, interpolation=cv2.INTER_AREA)) is not None


def detect_target_type(rgb: np.ndarray, source_name: str | None = None) -> str:
    """Identify a catalog target or infer its type from normalized or 8-bit RGB."""
    hint = _CATALOG_HINTS.search(source_name or "")
    if hint is not None:
        return hint.lastgroup

    rgb = np.asarray(rgb)
    if rgb.ndim != 3 or rgb.shape[2] != 3 or min(rgb.shape[:2]) == 0:
        raise ValueError("RGB image must have nonempty shape (H, W, 3)")
    height, width = rgb.shape[:2]
    scale = min(1.0, 256 / max(height, width))
    size = max(1, round(width * scale)), max(1, round(height * scale))
    if rgb.dtype not in (np.uint8, np.float32):
        rgb = rgb.astype(np.float32)
    small = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA).astype(np.float32, copy=False)
    if rgb.dtype == np.uint8:
        small *= 1 / 255
    short = min(size)
    small = cv2.GaussianBlur(small, (0, 0), max(0.9, 0.012 * short))
    luma = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    sky, peak = np.percentile(luma, (2, 99.7))
    span = peak - sky
    if span < 0.025:
        return "emission"
    signal = np.clip((luma - sky) / span, 0.0, 1.0)
    mask = (signal > 0.24).astype(np.uint8)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if len(stats) == 1:
        return "emission"
    region_id = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x, y, w, h, area = stats[region_id]
    weights = np.maximum(signal - 0.24, 0.0)
    red, green, blue = cv2.split(small)
    blue_bias = np.sum(weights * (blue - np.maximum(red, green))) / np.sum(weights) / span

    # A warm stellar continuum raises red and green together. H-alpha regions
    # have excess red relative to green, often alongside cyan or blue oxygen.
    maximum = np.maximum(small.max(axis=2), 1e-5)
    red_bias = (red - green) / maximum
    blue_excess = (blue - red) / maximum
    saturation = 1.0 - small.min(axis=2) / maximum
    red_share = np.average(red_bias > 0.20, weights=weights)
    blue_share = np.average(blue_excess > 0.14, weights=weights)
    colorful = np.average(saturation > 0.30, weights=weights)
    emission_colors = red_share > 0.28 or (red_share > 0.10 and blue_share > 0.10 and colorful > 0.25)

    isolated = x > 0 and y > 0 and x + w < size[0] and y + h < size[1]
    if not emission_colors and isolated and 0.007 < area / mask.size < 0.48 and area > 0.80 * mask.sum() and blue_bias < 0.22:
        center, variances, _ = _weighted_ellipse(weights * (labels == region_id))
        cx, cy = np.rint(center).astype(int)
        if (0.18 * w * h < area and variances[0] <= 0.85 * variances[1]
                and signal[cy, cx] > 0.72 and np.percentile(signal, 55) < 0.16):
            return "galaxy"
    # Compact oxygen-bright nebulae can be unresolved shells at thumbnail
    # scale. Their cyan interior differs from extended blue reflection dust.
    cyan = ((green - red) > 0.13 * maximum) & ((blue - green) < 0.20 * maximum)
    compact_shell = isolated and area / mask.size < 0.025 and np.average(cyan, weights=weights) > 0.5
    if compact_shell or _has_shell(mask, signal):
        return "remnant"

    if emission_colors:
        return "emission"

    distance = max(2, round(0.10 * short))
    surround = cv2.GaussianBlur(luma, (0, 0), distance)
    dust, _ = _dust_from_surround(luma, luma, surround, distance)
    if np.mean(dust > 0.40) > 0.014:
        return "dark_dust"
    if blue_bias >= 0.22:
        return "reflection"
    return "emission"


@dataclass(frozen=True)
class PostProcessConfig:
    exposure: float = 1.0
    contrast: float = 1.0
    saturation: float = 1.0
    dof_strength: float = 0.0
    temperature: float = 0.0
    closeup_sharpen: float = 0.0
    micro_filament: float = 0.0

    def __post_init__(self) -> None:
        for name, low, high in (
            ("exposure", 0.5, 1.8), ("contrast", 0.6, 1.6),
            ("saturation", 0.0, 1.8), ("dof_strength", 0.0, 1.0), ("temperature", -1.0, 1.0),
            ("closeup_sharpen", 0.0, 1.0), ("micro_filament", 0.0, 1.0),
        ):
            if not low <= getattr(self, name) <= high:
                raise ValueError(f"{name} must be in [{low}, {high}]")

    @property
    def is_identity(self) -> bool:
        return self.rgb_is_identity and self.closeup_sharpen == self.micro_filament == 0.0

    @property
    def rgb_is_identity(self) -> bool:
        return self.exposure == self.contrast == self.saturation == 1.0 and self.dof_strength == self.temperature == 0.0


def apply_post_process(
    frame_rgb: np.ndarray, cfg: PostProcessConfig | None, *, focus_uv: tuple[float, float] = (0.5, 0.5),
) -> np.ndarray:
    """Grade uint8 or normalized floating-point RGB, preserving the input dtype."""
    if cfg is None or cfg.rgb_is_identity:
        return frame_rgb

    rgb8 = frame_rgb.dtype == np.uint8
    rgb = frame_rgb.astype(np.float32, copy=True)
    if rgb8:
        rgb *= 1 / 255
    rgb *= cfg.exposure
    if cfg.contrast != 1.0:
        rgb -= 0.5
        rgb *= cfg.contrast
        rgb += 0.5
    if cfg.saturation != 1.0:
        luma = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)[..., None]
        rgb -= luma
        rgb *= cfg.saturation
        rgb += luma
    np.clip(rgb, 0.0, 1.0, out=rgb)

    if cfg.temperature:
        # Bounded monotone channel curves keep both black and white anchored.
        balance = np.array((0.42, 0.08, -0.46), np.float32) * cfg.temperature
        rgb += balance * rgb * (1.0 - rgb)

    if cfg.dof_strength > 0.0:
        height, width = rgb.shape[:2]
        short_edge = min(height, width)
        u, v = np.clip(focus_uv, 0.0, 1.0)
        x = (np.arange(width, dtype=np.float32) + 0.5 - u * width) / short_edge
        y = (np.arange(height, dtype=np.float32) + 0.5 - v * height) / short_edge
        blend = np.clip((np.hypot(x, y[:, None]) - 0.16) / 0.5, 0.0, 1.0)
        blend = (cfg.dof_strength * blend**2 * (3.0 - 2.0 * blend))[..., None]
        blurred = cv2.GaussianBlur(rgb, (0, 0), max(0.1, 0.006 * short_edge * cfg.dof_strength))
        rgb += blend * (blurred - rgb)
    return np.rint(rgb * 255).astype(np.uint8) if rgb8 else rgb.astype(frame_rgb.dtype, copy=False)


def _project_focus_uv(
    focus_xy: tuple[float, float], aspect: float, pose: CameraPose | None = None,
) -> tuple[float, float]:
    if pose is None:
        x, y = focus_xy
        return (1.0 + x / aspect) / 2, (1.0 - y) / 2
    view = look_at(pose.eye, pose.target, pose.up)
    x, y, depth, _ = view @ (*focus_xy, 0.0, 1.0)
    if depth >= -pose.near:
        return 0.5, 0.5
    scale = default_camera_z(pose.fov_y_deg) / -depth
    return (1.0 + x * scale / aspect) / 2, (1.0 - y * scale) / 2


@dataclass(frozen=True)
class NebulaPreset:
    name: str
    depth_range: float
    cloud_thickness: float
    depth_samples: int
    camera_mode: str
    dolly_fraction: float
    orbit_deg: float
    duration_sec: float


BUILTIN_PRESETS: dict[str, NebulaPreset] = {
    "emission_wide": NebulaPreset("大视场发射星云", 0.85, 0.24, 16, "elliptical", 0.34, 16.0, 10.0),
    "dark_dust": NebulaPreset("暗尘埃分子云", 0.95, 0.28, 18, "s_glide", 0.32, 18.0, 12.0),
    "crisp_detail": NebulaPreset("高锐度细节展示", 0.72, 0.18, 16, "breathe", 0.28, 16.0, 10.0),
    "dual_cinema": NebulaPreset("双焦点电影巡航", 0.88, 0.24, 16, "dual_focus", 0.34, 18.0, 14.0),
}
