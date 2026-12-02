"""Reconstruct a linear RGB emission/absorption volume from a single image."""

from __future__ import annotations

from dataclasses import dataclass
import math

import cv2
import numpy as np

from .contracts import default_camera_z
from .nebula_depth import estimate_nebula_depth_and_thickness

_LUMA = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)


@dataclass(frozen=True)
class VolumeGridConfig:
    grid_long_edge: int = 384
    depth_slices: int = 96
    thickness_scale: float = 0.72
    seed: int = 42
    fov_y_deg: float = 45.0
    mode: str = "auto"
    edge_feather: float = 0.0

    def __post_init__(self) -> None:
        if self.mode not in ("auto", "field", "shell", "pillar"):
            raise ValueError(f"Unknown volume mode: {self.mode!r}")
        if self.grid_long_edge < 2 or self.depth_slices < 2:
            raise ValueError("Grid long edge and depth slices must be at least 2")
        if not 0.0 < self.thickness_scale < math.inf:
            raise ValueError("thickness_scale must be positive and finite")
        if not 0.0 <= self.edge_feather <= 0.45:
            raise ValueError("edge_feather must be in [0, 0.45]")
        default_camera_z(self.fov_y_deg)


@dataclass(frozen=True)
class NebulaVolume:
    """Cell-centered world grid ordered (Z far to near, Y up, X right, RGB).

    Bounds enclose the outer cell faces. Emission and absorption are per
    world unit. Photo detail follows normal image row order (top to bottom).
    """

    emission: np.ndarray
    absorption: np.ndarray
    bounds_min: tuple[float, float, float]
    bounds_max: tuple[float, float, float]
    background_rgb: np.ndarray
    photo_detail: np.ndarray
    aspect: float
    fov_y_deg: float
    seed: int
    mode: str = "field"


def _resize(rgb: np.ndarray, long_edge: int) -> np.ndarray:
    h, w = rgb.shape[:2]
    scale = min(1.0, long_edge / max(h, w))
    return cv2.resize(
        rgb, (max(1, round(w * scale)), max(1, round(h * scale))),
        interpolation=cv2.INTER_AREA,
    )


def _gaussian(value: np.ndarray, sigma: float) -> np.ndarray:
    return cv2.GaussianBlur(value, (0, 0), sigmaX=sigma, sigmaY=sigma)


def _shell_geometry(luma: np.ndarray) -> tuple[float, float, float, float, float] | None:
    """Find a thin ridge with a darker interior and exterior along a common arc."""
    h, w = luma.shape
    short = min(h, w)
    low, high = np.percentile(luma, (10, 95))
    contrast = max(high - low, 0.06)
    angles = np.arange(48) * (math.tau / 48)
    spacing = max(3, round(0.055 * short))
    cy, cx, r = (a.ravel()[:, None] for a in np.meshgrid(
        np.arange(spacing, h, spacing), np.arange(spacing, w, spacing),
        short * np.arange(0.105, 0.65, 0.026), indexing="ij",
    ))
    best = None
    best_score = 0.0
    for sx, sy in ((1.0, 1.0), (0.75, 1.0), (1.33, 1.0), (1.0, 0.75), (1.0, 1.33)):
        ux, uy = sx * np.cos(angles), sy * np.sin(angles)
        gap = r * 0.16 + 1.0
        for start in range(0, len(r), 8192):
            part = slice(start, start + 8192)
            rings = []
            valid = np.ones((len(r[part]), len(angles)), dtype=bool)
            for offset in (-gap[part], 0, gap[part]):
                radius = r[part] + offset
                x = (cx[part] + radius * ux).astype(np.float32)
                y = (cy[part] + radius * uy).astype(np.float32)
                valid &= (x >= 0) & (x < w - 1) & (y >= 0) & (y < h - 1)
                rings.append(cv2.remap(luma, x, y, cv2.INTER_LINEAR))
            inner, ridge, outer = rings
            prominence = ridge - np.maximum(inner, outer)
            found = valid & (prominence > 0.10 * contrast) & (ridge > low + 0.30 * contrast)
            # Require a continuous arc of roughly a third turn. Doubling the
            # angular samples allows a run to cross the zero-angle boundary.
            run = np.zeros(len(found), dtype=np.int16)
            longest = run.copy()
            for column in np.tile(found, (1, 2)).T:
                run = (run + 1) * column
                np.maximum(longest, run, out=longest)
            strength = np.maximum(prominence, 0.0) * found
            score = (np.minimum(longest, len(angles)) + 0.15 * found.sum(axis=1)) * (
                1.0 + 2.0 * strength.sum(axis=1) / (contrast * np.maximum(found.sum(axis=1), 1))
            )
            score[longest < 17] = 0.0
            index = int(score.argmax())
            if score[index] > best_score:
                best_score = score[index]
                n = start + index
                best = (float(cx[n, 0]), float(cy[n, 0]), float(r[n, 0]), sx, sy)
    return best


def _classify_morphology(rgb: np.ndarray) -> tuple[str, tuple[float, ...] | None]:
    thumb = _resize(rgb, 128) @ _LUMA
    short = min(thumb.shape)
    if short < 16 or np.ptp(thumb) < 0.025:
        return "field", None
    shape = _shell_geometry(_gaussian(thumb, short * 0.013 + 0.5))
    if shape is not None:
        return "shell", shape

    luma = _resize(rgb, 224) @ _LUMA
    short = min(luma.shape)
    smooth = _gaussian(luma, short * 0.024)

    def component(mask: np.ndarray) -> tuple[float, float]:
        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
        if count < 2:
            return 0.0, 0.0
        index = int(stats[1:, cv2.CC_STAT_AREA].argmax()) + 1
        points = np.column_stack(np.nonzero(labels == index)).astype(np.float32)
        if len(points) < 4:
            return 0.0, 0.0
        eigenvalues = np.linalg.eigvalsh(np.cov(points, rowvar=False))
        return len(points) / mask.size, math.sqrt(eigenvalues[1] / max(eigenvalues[0], 1e-5))

    # Dark bodies can be backlit silhouettes or warm, reflective spines. A
    # persistent narrow bright bank distinguishes both from broad emission.
    low, high = np.percentile(smooth, (10, 95))
    outer_area, outer_axis = component(smooth > max(np.quantile(smooth, 0.75), low + 0.20 * (high - low)))
    inner_area, inner_axis = component(smooth > max(np.quantile(smooth, 0.85), low + 0.33 * (high - low)))
    if outer_area >= 0.13 and outer_axis >= 1.60 and inner_area >= 0.07 and inner_axis >= 1.65:
        return "pillar", None

    local_sky = _gaussian(luma, short * 0.05)
    dust = (local_sky - luma) / np.maximum(local_sky, 0.05)
    area, axis = component(dust > 0.28)
    if 0.006 <= area <= 0.065 and axis >= 1.6 and (luma > 0.40).mean() > 0.55:
        return "pillar", None
    return "field", None


def classify_volume_mode(starless: np.ndarray) -> str:
    """Classify starless morphology as a shell, dust pillar, or emission field."""
    return _classify_morphology(_as_starless(starless))[0]


def _centered_axis(size: int, half_extent: float) -> np.ndarray:
    return ((np.arange(size, dtype=np.float32) + 0.5) / size * 2.0 - 1.0) * half_extent


def _filament_fields(ndi, shape: tuple[int, int, int], seed: int) -> tuple[np.ndarray, ...]:
    rng = np.random.default_rng(seed)

    def noise(cells: int) -> np.ndarray:
        coarse = tuple(min(n, max(2, round(n / max(shape) * cells))) for n in shape)
        source = rng.standard_normal(coarse, dtype=np.float32)
        return ndi.zoom(source, tuple(n / m for n, m in zip(shape, coarse)), order=3, mode="reflect")

    def derivative(field: np.ndarray, axis: int) -> np.ndarray:
        if shape[axis] == 1:
            return np.zeros_like(field)
        return np.gradient(field, axis=axis)

    # The curl of a smooth potential is divergence-free. A single common
    # scale keeps the curl property while bounding typical displacements.
    az, ay, ax = (noise(11) for _ in range(3))
    curl = np.empty((3, *shape), dtype=np.float32)
    curl[0] = derivative(ay, 2) - derivative(ax, 1)
    curl[1] = derivative(ax, 0) - derivative(az, 2)
    curl[2] = derivative(az, 1) - derivative(ay, 0)
    del az, ay, ax
    curl *= 2.5 / max(float(curl.std()), 1e-6)
    for axis, size in enumerate(shape):
        broadcast_shape = [1, 1, 1]
        broadcast_shape[axis] = size
        curl[axis] += np.arange(size, dtype=np.float32).reshape(broadcast_shape)
    f1, f2 = (
        ndi.map_coordinates(noise(19), curl, order=1, mode="reflect") for _ in range(2)
    )
    filaments = np.exp(-(f1 * f1 + f2 * f2) / (2.0 * 0.35**2))
    turbulence = 0.30 * noise(8) + 0.22 * noise(22) + 0.12 * noise(44)
    return filaments, turbulence, noise(13)


def _integrate_prefix(rho: np.ndarray, step: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # The stored Z axis starts at the far side, so integrate the reversed view.
    front_rho = rho[::-1]
    optical_step = front_rho * step
    prefix = np.empty_like(optical_step)
    prefix[0] = 0.0
    np.cumsum(optical_step[:-1], axis=0, out=prefix[1:])
    trans_to_end = np.exp(-(prefix[-1] + optical_step[-1]))
    step_int = np.broadcast_to(step, rho.shape).copy()
    np.divide(-np.expm1(-optical_step), front_rho, out=step_int, where=front_rho > 1e-8)
    return (np.exp(-prefix) * step_int)[::-1], trans_to_end


def _to_world(
    ndi, emission: np.ndarray, absorption: np.ndarray, z: np.ndarray,
    aspect: float, camera_z: float, half_x: float, half_y: float,
) -> None:
    nz, ny, nx, _ = emission.shape
    x = _centered_axis(nx, half_x)[None, :]
    y = _centered_axis(ny, half_y)[:, None]
    coordinates = np.empty((2, ny, nx), dtype=np.float32)
    plane = np.empty((ny, nx), dtype=np.float32)
    for layer, zi in enumerate(z):
        scale = 1.0 - float(zi) / camera_z
        u = x / (aspect * scale)
        v = -y / scale
        # Extend edge pixels gently so an oblique camera sees a fading cloud
        # outside the photographed frustum instead of a hard rectangular wall.
        fade = np.clip((np.maximum(np.abs(u), np.abs(v)) - 1.0) / 0.30, 0.0, 1.0)
        support = 1.0 - fade * fade * (3.0 - 2.0 * fade)
        coordinates[0] = np.clip((v + 1.0) * (ny / 2) - 0.5, 0, ny - 1)
        coordinates[1] = np.clip((u + 1.0) * (nx / 2) - 0.5, 0, nx - 1)
        # Each world slice shares the projective Z cell center, so trilinear
        # resampling at that Z reduces to bilinear interpolation of this plane.
        # Resample into a single scratch plane before overwriting its source.
        for grid in (emission, absorption):
            for channel in range(3):
                ndi.map_coordinates(
                    grid[layer, :, :, channel], coordinates, output=plane, order=1, mode="constant",
                )
                grid[layer, :, :, channel] = plane * support


def _feather_world_edges(emission: np.ndarray, absorption: np.ndarray, fraction: float) -> None:
    # Evaluate a smoothstep over a fraction of each axis measured from the
    # nearest box face. The separable ramps leave the interior at weight 1.
    for axis, size in enumerate(emission.shape[:3]):
        cells = np.arange(size, dtype=np.float64)
        distance = (np.minimum(cells, size - 1 - cells) + 0.5) / size
        t = np.minimum(distance, fraction) / fraction
        weights = (t * t * (3.0 - 2.0 * t)).astype(np.float32)
        shape = [1, 1, 1, 1]
        shape[axis] = size
        weights = weights.reshape(shape)
        emission *= weights
        absorption *= weights


def _home_luma(
    ndi, emission: np.ndarray, absorption: np.ndarray, background: np.ndarray,
    aspect: float, camera_z: float, half_x: float, half_y: float, half_z: float,
) -> np.ndarray:
    """Measure the home-view luma after interpolation onto the world grid."""
    nz, ny, nx, _ = emission.shape
    x = _centered_axis(nx, aspect)[None, :]
    y = -_centered_axis(ny, 1.0)[:, None]
    step = (2.0 * half_z / nz) * np.sqrt(1.0 + (x / camera_z)**2 + (y / camera_z)**2)
    coordinates = np.empty((3, ny, nx), dtype=np.float32)
    trans = np.ones((ny, nx, 3), dtype=np.float32)
    color = np.zeros_like(trans)
    for layer in range(nz - 1, -1, -1):
        scale = 1.0 - half_z * ((layer + 0.5) * 2.0 / nz - 1.0) / camera_z
        coordinates[0] = layer
        coordinates[1] = (y * (scale / half_y) + 1.0) * (ny / 2) - 0.5
        coordinates[2] = (x * (scale / half_x) + 1.0) * (nx / 2) - 0.5
        for channel in range(3):
            rho = ndi.map_coordinates(absorption[..., channel], coordinates, order=1, mode="nearest")
            source = ndi.map_coordinates(emission[..., channel], coordinates, order=1, mode="nearest")
            loss = -np.expm1(-rho * step)
            integral = np.divide(loss, rho, out=step.copy(), where=rho > 1e-8)
            color[..., channel] += trans[..., channel] * source * integral
            trans[..., channel] *= 1.0 - loss
    return (color + trans * background) @ _LUMA


def _as_starless(starless: np.ndarray) -> np.ndarray:
    rgb = np.asarray(starless, dtype=np.float32)
    if (
        rgb.ndim != 3 or rgb.shape[2] != 3 or min(rgb.shape[:2]) == 0
        or not np.isfinite(rgb).all() or np.any((rgb < 0.0) | (rgb > 1.0))
    ):
        raise ValueError("starless must be a nonempty finite sRGB image in [0, 1]")
    return rgb


def build_nebula_volume(starless: np.ndarray, config: VolumeGridConfig | None = None) -> NebulaVolume:
    """Lift a starless sRGB photograph into a finite, home-view-calibrated volume."""
    from scipy import ndimage as ndi

    cfg = config or VolumeGridConfig()
    rgb = _as_starless(starless)
    mode, shell_geometry = _classify_morphology(rgb) if cfg.mode == "auto" else (cfg.mode, None)
    aspect = rgb.shape[1] / rgb.shape[0]
    camera_z = default_camera_z(cfg.fov_y_deg)
    linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055)**2.4)
    coarse = _resize(linear, cfg.grid_long_edge)
    luma = coarse @ _LUMA
    ny, nx = luma.shape
    nz = cfg.depth_slices
    maps = estimate_nebula_depth_and_thickness(_resize(rgb, cfg.grid_long_edge))
    background = np.quantile(coarse.reshape(-1, 3), 0.08, axis=0).astype(np.float32)
    background *= 0.52

    smooth = _gaussian(luma, max(1.0, min(nx, ny) * 0.038))
    deficit = np.clip((smooth - luma) / (0.017 + smooth), 0.0, 1.0)
    dust = np.clip(_gaussian(0.72 * maps.dust_mask + 0.55 * deficit, 0.8), 0.0, 1.0)
    pillar = _gaussian(dust, max(1.0, min(nx, ny) * 0.025))
    tau = dust[..., None] * np.array([1.65, 2.00, 2.38], dtype=np.float32)
    if mode == "pillar":
        tau *= 1.0 + 1.2 * pillar[..., None]
    # Keep the transmitted pedestal below the target even in the deepest lanes.
    np.maximum(tau, np.log((background + 1e-8) / (coarse + 1e-8)), out=tau)

    low, high = map(float, np.percentile(luma, (10, 95)))
    brightness = np.clip((luma - low) / max(high - low, 0.012), 0.0, 1.0)
    footprint = (brightness > 0.12) | (dust > 0.14)
    width = ndi.distance_transform_edt(np.pad(footprint, 1))[1:-1, 1:-1]
    width = np.clip(width * (2.0 / ny), 0.0, 1.0).astype(np.float32)
    broad_half_depth = (0.16 + 0.43 * width) * (0.78 + 0.22 * np.sqrt(brightness))
    half_z = min(1.15 * cfg.thickness_scale, 0.46 * camera_z)
    z = _centered_axis(nz, half_z)
    zz = z[:, None, None] / half_z
    center = 0.70 * maps.depth
    if mode == "pillar":
        # Place emission behind a coherent absorbing body. Compact emission
        # stays on the same side so it cannot fill the silhouette from the front.
        center = 0.45 * center - 0.16 * pillar
        broad_half_depth *= 1.0 - 0.32 * pillar
    dust_center = center + 0.14 + 0.20 * dust
    dust_width = 0.14 + 0.18 * dust
    if mode == "pillar":
        dust_center = 0.20 + 0.12 * pillar
        dust_width = 0.13 + 0.30 * pillar

    filaments, turbulence, chroma = _filament_fields(ndi, (nz, ny, nx), cfg.seed)
    offset = zz - center - 0.065 * turbulence
    envelope = np.exp(-0.5 * (offset / (0.55 * broad_half_depth))**2)
    if mode == "shell":
        xx = _centered_axis(nx, 1.0)[None, :]
        yy = _centered_axis(ny, 1.0)[:, None]
        if shell_geometry is None:
            x_center, y_center, x_radius, y_radius = 0.0, 0.0, 0.95, 0.88
        else:
            x, y, radius, sx, sy = shell_geometry
            h, w = _resize(rgb, 128).shape[:2]
            x_center, y_center = 2.0 * (x + 0.5) / w - 1.0, 2.0 * (y + 0.5) / h - 1.0
            x_radius, y_radius = 2.0 * radius * sx / w, 2.0 * radius * sy / h
        radial = ((xx - x_center) / x_radius)**2 + ((yy - y_center) / y_radius)**2
        shell = 0.52 * np.sqrt(np.maximum(1.0 - radial, 0.0))
        shell_width = 0.09 + 0.12 * broad_half_depth
        envelope = np.exp(-0.5 * ((np.abs(offset) - shell) / shell_width)**2)
        dust_center = center + shell + 0.14 * dust
        dust_width = shell_width + 0.06 * dust
    knots = np.exp(-0.5 * (offset / (0.24 * broad_half_depth + 0.028))**2)
    # A soft Z taper leaves empty space before the front and rear box faces.
    taper = np.clip((1.0 - np.abs(zz)) * 7.0, 0.0, 1.0)
    taper *= taper * (3.0 - 2.0 * taper)
    gas = (0.70 + 1.55 * filaments) * np.exp(0.48 * turbulence) * taper
    dust_profile = np.exp(-0.5 * ((zz - dust_center) / dust_width)**2)
    dust_profile *= taper * np.exp(0.45 * turbulence + 0.35 * filaments)

    x = _centered_axis(nx, aspect)[None, :]
    y = _centered_axis(ny, 1.0)[:, None]
    step = (2.0 * half_z / nz) * np.sqrt(1.0 + (x / camera_z)**2 + (y / camera_z)**2)
    dust_integral = dust_profile.sum(axis=0) * step
    dust_profile /= np.maximum(dust_integral, 1e-8)
    absorption = (dust_profile[..., None] * tau).astype(np.float32, copy=False)
    emission = np.empty_like(absorption)
    opening_size = max(3, round(min(ny, nx) * 0.026) | 1)
    for channel, spectral_shift in enumerate((-0.28, 0.06, 0.28)):
        weight, bg_trans = _integrate_prefix(absorption[..., channel], step)
        target = np.maximum(coarse[..., channel] - background[channel] * bg_trans, 0.0)
        diffuse = ndi.grey_opening(target, size=(opening_size, opening_size))
        compact_fraction = (target - diffuse) / np.maximum(target, 1e-8)
        # Blend compact highlights into the broad profile in proportion to
        # their recovered flux. Each color also has independent fluctuations.
        channel_noise = np.roll(chroma, shift=channel * max(1, nz // 5), axis=0)
        profile = envelope * (1.0 - compact_fraction) + knots * compact_fraction
        profile *= gas * np.exp(spectral_shift * turbulence + 0.22 * channel_noise)
        unit_flux = np.sum(profile * weight, axis=0)
        emission[..., channel] = profile * (target / np.maximum(unit_flux, 1e-8))

    box_scale = 1.0 + half_z / camera_z + 0.065
    half_x, half_y = aspect * box_scale, box_scale
    _to_world(ndi, emission, absorption, z, aspect, camera_z, half_x, half_y)
    if cfg.edge_feather > 0.0:
        _feather_world_edges(emission, absorption, cfg.edge_feather)
    detail_luma = _resize(linear, 2048) @ _LUMA
    detail_h, detail_w = detail_luma.shape
    blur = _gaussian(detail_luma, max(detail_w / nx, detail_h / ny) * 0.48)
    projected = _home_luma(ndi, emission, absorption, background, aspect, camera_z, half_x, half_y, half_z)
    projected = cv2.resize(projected, (detail_w, detail_h), interpolation=cv2.INTER_LINEAR)
    # Use the measured footprint of the grid to correct resampling loss in
    # the cell-scale Gaussian baseline. A pedestal suppresses dark-sky noise.
    base = 0.12 * blur + 0.88 * projected
    detail = np.clip((detail_luma + 0.0015) / (base + 0.0015), 0.45, 2.2)
    detail = 1.0 + (detail - 1.0) * np.clip(blur / 0.018, 0.0, 1.0)
    return NebulaVolume(
        emission, absorption, (-half_x, -half_y, -half_z), (half_x, half_y, half_z),
        background, detail, aspect, cfg.fov_y_deg, cfg.seed, mode,
    )
