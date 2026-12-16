"""Separate compact stellar sources from a nebula image."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
import math
from numbers import Integral
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

import cv2
import numpy as np
from scipy.spatial import cKDTree

from ._env import setting
from .astro_catalog import (
    ESTIMATED_DEPTH_CONFIDENCE,
    ESTIMATED_DEPTH_SOURCE,
    GAIA_DR3_DEPTH_SOURCE, HIPPARCOS_DEPTH_SOURCE, GaiaSource, bailer_jones_distance_pc,
    assign_star_depths,
    match_stars_to_gaia,
)
from .contracts import SceneImageSet, StarField, default_camera_z

if TYPE_CHECKING:
    from astropy.wcs import WCS

_DOG_SCALES = ((0.65, 2.0, 6.8), (1.4, 5.0, 8.5), (2.5, 8.0, 6.8))
_LUMA_WEIGHTS = np.array([0.299, 0.587, 0.114], dtype=np.float32)
_VOYAGE_LAUNCH_Z = 7.2  # Match the default starship approach distance in camera_paths.


@dataclass(frozen=True)
class StarSeparationConfig:
    fov_y_deg: float = 45.0
    seed: int = 42
    starnet_cli: str | Path | None = None
    prefer_starnet: bool = False
    gaia_wcs: WCS | None = None  # Pixel coordinates of the supplied composite.
    gaia_sources: Sequence[GaiaSource] | None = None
    nebula_distance_pc: float | None = None
    starnet_cache_dir: Path | None = None
    hipparcos_sources: Sequence[GaiaSource] | None = None
    min_parallax_snr: float = 3.0
    deeper_starfield: bool = False
    preserve_galaxy_core: bool = False

    def __post_init__(self) -> None:
        default_camera_z(self.fov_y_deg)
        if not isinstance(self.seed, Integral) or self.seed < 0:
            raise ValueError("seed must be a nonnegative integer")


@dataclass(frozen=True)
class SeparatedScene:
    starless: np.ndarray
    stars_rgb: np.ndarray
    stars: StarField
    peak_xy: np.ndarray  # (N, 2) float32, zero-based (column, row) pixel centers


@dataclass(frozen=True)
class StarSpriteAtlas:
    """Soft-edged photographic RGB cutouts indexed by their original stars."""

    atlas_rgb: np.ndarray
    positions: np.ndarray
    half_sizes: np.ndarray
    uv_rects: np.ndarray
    star_indices: np.ndarray
    uncaptured_halo: np.ndarray | None = None


def extract_star_sprite_atlas(
    stars_rgb: np.ndarray, peak_xy: np.ndarray, stars: StarField, *,
    max_sprites: int = 384, tile_size: int = 65, fov_y_deg: float = 45.0, compact_tiles: bool = False,
) -> StarSpriteAtlas:
    """Partition the photographic light and pack the brightest star cutouts."""
    rgb = np.asarray(stars_rgb, dtype=np.float32)
    xy = np.asarray(peak_xy, dtype=np.float32)
    if rgb.ndim != 3 or rgb.shape[2] != 3 or min(rgb.shape[:2]) == 0 or not np.isfinite(rgb).all():
        raise ValueError("stars_rgb must contain a finite (H, W, 3) image")
    if xy.shape != (stars.count, 2) or not np.isfinite(xy).all():
        raise ValueError("peak_xy must contain one finite pixel center per star")
    if not isinstance(max_sprites, Integral) or max_sprites < 0:
        raise ValueError("max_sprites must be a nonnegative integer")
    if not isinstance(tile_size, Integral) or tile_size < 3 or tile_size % 2 == 0:
        raise ValueError("tile_size must be an odd integer of at least 3")
    stars.validate()
    camera_z = default_camera_z(fov_y_deg)
    height, width = rgb.shape[:2]
    scale = 1.0 - stars.positions[:, 2] / camera_z
    per_pixel = (2.0 / height) * scale
    sigma = np.maximum(stars.radii / (4.0 * np.maximum(per_pixel, 1e-8)), 0.55)
    brightness = (stars.colors @ _LUMA_WEIGHTS) * stars.intensities
    on_image = ((xy >= 0) & (xy <= (width - 1, height - 1))).all(axis=1)
    eligible = np.flatnonzero(on_image & (scale > 0) & (brightness > 0))
    ranked = eligible[np.argsort(-(brightness * sigma**2)[eligible], kind="stable")]
    large = ranked[:max_sprites]
    # Compact photographic cores preserve asymmetric PSFs which a Gaussian
    # point cannot reconstruct. Keep the faint tail and ambient stars analytic.
    small = ranked[max_sprites:] if compact_tiles else ranked[:0]
    small = small[brightness[small] > 0.045][:24576]
    indices = np.concatenate((large, small)).astype(np.int32)
    giant_count = min(32, len(large)) if compact_tiles and len(small) else 0
    groups = ((2*tile_size+1, giant_count), (tile_size, len(large)-giant_count), (17, len(small)))
    sizes = np.concatenate([np.full(count, size, dtype=int) for size, count in groups])
    atlas_width = max(tile_size + 2, math.ceil(np.sqrt(np.sum((sizes + 2)**2))))
    slots = []
    windows = {}
    row_start = 0
    for size, count in groups:
        if not count:
            continue
        pitch = size + 2
        columns = atlas_width // pitch
        slots.extend(((i % columns)*pitch+1, row_start+(i // columns)*pitch+1) for i in range(count))
        row_start += math.ceil(count / columns) * pitch
        half = size // 2
        yy, xx = np.ogrid[-half:half+1, -half:half+1]
        fade = np.clip((half - np.hypot(xx, yy)) / max(1, 0.5*half), 0, 1)
        windows[size] = yy, xx, fade**2 * (3 - 2*fade)
    atlas = np.zeros((max(1, row_start), atlas_width, 3), dtype=np.float32)
    rects = np.empty((len(indices), 4), dtype=np.float32)

    # Reserve the actual truncated Gaussian footprints of non-atlas stars.
    captured = np.zeros_like(rgb)
    point_ids = np.setdiff1d(eligible, indices, assume_unique=True)
    for index in point_ids:
        x, y = xy[index]
        radius = stars.radii[index] / per_pixel[index]
        left, right = max(0, math.ceil(x - radius)), min(width, int(x + radius) + 1)
        top, bottom = max(0, math.ceil(y - radius)), min(height, int(y + radius) + 1)
        rows, cols = np.ogrid[top:bottom, left:right]
        r2 = ((cols - x)**2 + (rows - y)**2) / radius**2
        psf = np.exp(-8.0 * r2) * (r2 <= 1.0)
        captured[top:bottom, left:right] += psf[..., None] * (stars.colors[index] * stars.intensities[index])

    available = np.maximum(rgb - captured, 0.0)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
    smooth = cv2.GaussianBlur(cv2.morphologyEx(available, cv2.MORPH_OPEN, kernel), (0, 0), 2)
    halo = np.minimum(available, smooth)
    detail = available - halo
    # Normalize only among overlapping cutouts. In particular, a nearby
    # point star cannot claim a bright star's broad wings with its peak flux.
    total = np.zeros((height, width), np.float32)
    wide_total = np.zeros_like(total)
    wide_coverage = np.zeros_like(total)
    footprints = []
    for index, size in zip(indices, sizes, strict=True):
        half = size // 2
        yy, xx, window = windows[size]
        cx, cy = np.rint(xy[index]).astype(int)
        left, top = max(0, cx - half), max(0, cy - half)
        right, bottom = min(width, cx + half + 1), min(height, cy + half + 1)
        area = np.s_[top:bottom, left:right]
        local = np.s_[top-cy+half:bottom-cy+half, left-cx+half:right-cx+half]
        r2 = ((xx + cx - xy[index, 0])**2 + (yy + cy - xy[index, 1])**2) / sigma[index]**2
        weight = (brightness[index] * (np.exp(-0.5*r2) + 0.02/(1+r2/9)**2) * window)[local]
        total[area] += weight
        if len(footprints) < len(large):
            wide_total[area] += weight
            np.maximum(wide_coverage[area], window[local], out=wide_coverage[area])
        footprints.append((area, local, weight))

    for slot, (index, (area, local, weight)) in enumerate(zip(indices, footprints, strict=True)):
        size = sizes[slot]
        window = windows[size][2]
        cx, cy = np.rint(xy[index]).astype(int)
        share = weight / np.maximum(total[area], 1e-20)
        pixels = detail[area] * (share * window[local])[..., None]
        if slot < len(large):
            halo_share = weight / np.maximum(wide_total[area], 1e-20)
            pixels += halo[area] * (halo_share * wide_coverage[area])[..., None]
        captured[area] += pixels
        u, v = slots[slot]
        atlas[v:v+size, u:u+size][local] = pixels

        # Shift the UVs by the fitted subpixel centroid. A texel center still
        # maps to the exact photo pixel center at the home pose.
        dx, dy = xy[index] - (cx, cy)
        rects[slot] = np.array((u + dx, v + dy, u + size + dx, v + size + dy)) / (
            atlas.shape[1], atlas.shape[0], atlas.shape[1], atlas.shape[0],
        )

    # Only the low-frequency component outside wide cutouts is eligible
    # for return to the cloud. An uncaptured point cannot become a new halo.
    residual = np.maximum(rgb - captured, 0.0)
    halo = np.minimum(residual, halo * (1.0 - wide_coverage[..., None]))
    return StarSpriteAtlas(
        atlas, stars.positions[indices], (0.5 * sizes * per_pixel[indices]).astype(np.float32),
        rects, indices, halo,
    )


def find_starnet_cli(explicit_path: str | Path | None = None) -> Path | None:
    for candidate in (explicit_path, setting("STARNET_CLI")):
        if candidate and Path(candidate).expanduser().is_file():
            return Path(candidate).expanduser().resolve()
    for name in ("starnet++", "starnet2"):
        if found := shutil.which(name):
            return Path(found).resolve()
    return None


def run_starnet_cli(
    composite: np.ndarray,
    cli_path: Path,
    *,
    cache_dir: Path = Path(".cache/starnet"),
    timeout_sec: float = 300.0,
) -> np.ndarray:
    """Run a local StarNet++ CLI with a 16-bit RGB TIFF and return normalized RGB."""
    if composite.ndim != 3 or composite.shape[2] != 3 or not composite.size:
        raise ValueError("composite must be a nonempty RGB image")
    if not np.isfinite(composite).all() or np.any((composite < 0) | (composite > 1)):
        raise ValueError("composite must contain only finite RGB values in [0, 1]")

    executable = Path(cli_path).resolve()
    directory = Path(cache_dir).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory) as temporary:
        input_tiff = Path(temporary) / "input.tif"
        output_tiff = Path(temporary) / "starless.tif"
        rgb16 = np.rint(composite * 65535.0).astype(np.uint16)
        ok, encoded = cv2.imencode(".tif", rgb16[:, :, ::-1], [cv2.IMWRITE_TIFF_COMPRESSION, 1])
        if not ok:
            raise ValueError("Could not encode StarNet++ input TIFF")
        encoded.tofile(input_tiff)
        # StarNet++ distributions may load their model files relative to cwd.
        subprocess.run(
            [str(executable), str(input_tiff), str(output_tiff)],
            cwd=executable.parent, timeout=timeout_sec, check=True, capture_output=True,
            stdin=subprocess.DEVNULL, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        output = cv2.imdecode(np.fromfile(output_tiff, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
        if output is None or output.shape != composite.shape or output.dtype not in (np.uint8, np.uint16):
            raise ValueError("StarNet++ did not produce a matching RGB TIFF")
        return output[:, :, ::-1].astype(np.float32) / np.iinfo(output.dtype).max


def _round_structure(luma: np.ndarray, y: np.ndarray, x: np.ndarray) -> np.ndarray:
    # The two eigenvalues of the local gradient tensor distinguish closed
    # PSFs from tilted filaments between the eight sampled directions.
    eigen = cv2.cornerEigenValsAndVecs(luma, 11, 3)[y, x, :2]
    return eigen[:, 1] > 0.13 * eigen[:, 0]


def _detect_peaks(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Find subpixel centers and estimate Gaussian core widths in pixels."""
    luma = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    background = cv2.GaussianBlur(luma, (0, 0), 4.5)
    residual = luma - background
    response = np.zeros_like(luma)
    for core_sigma, background_sigma, min_snr in _DOG_SCALES:
        band = (
            cv2.GaussianBlur(luma, (0, 0), core_sigma)
            - cv2.GaussianBlur(luma, (0, 0), background_sigma)
        )
        local_median, noise = _local_noise(band, background)
        # Compare each band relative to its own detection threshold.
        score = (band - np.maximum(local_median, 0.0) - 0.003) / (noise * min_snr)
        np.maximum(response, score, out=response)

    # A compact source can peak on a slope, and its DoG maximum can be one
    # pixel away from its core. Rank only local maxima of the residual.
    local_max = cv2.dilate(residual, np.ones((3, 3), dtype=np.uint8))
    response[residual != local_max] = 0.0

    # Use the first pixel in row order for ties within the 5x5 window.
    nms_kernel = np.ones((5, 5), dtype=np.uint8)
    earlier = nms_kernel.copy()
    earlier[2, 2:] = 0
    earlier[3:] = 0
    centers = (
        (response >= 1.0)
        & (response == cv2.dilate(response, nms_kernel))
        & (response > cv2.dilate(response, earlier))
    )
    y, x = np.nonzero(centers)
    if not x.size:
        return np.empty((0, 2), dtype=np.float32), np.empty(0, dtype=np.float32)

    padded = np.pad(residual, 9, mode="reflect")
    py, px = y + 9, x + 9
    apex = residual[y, x]
    d3 = _directional_drops(padded, py, px, apex, axial=3, diagonal=2)
    d5 = _directional_drops(padded, py, px, apex, axial=5, diagonal=4)
    median3 = np.median(d3, axis=0)
    median5 = np.median(d5, axis=0)

    # A filament stays bright along at least one axis. A star instead falls
    # off in every sampled direction and has already faded at three pixels.
    compact = (
        (median3 >= 0.012)
        & (median3 >= 0.42 * median5)
        & (np.min(d3, axis=0) >= 0.30 * median3)
        & (np.quantile(d5, 0.25, axis=0) >= 0.35 * median5)
    )
    # A broad PSF may barely fall at radius three. Require a closed
    # shoulder at nine pixels in the low-frequency band as well.
    wide = cv2.GaussianBlur(luma, (0, 0), 1.5) - cv2.GaussianBlur(luma, (0, 0), 10.0)
    wide_pad = np.pad(wide, 9, mode="reflect")
    w5 = _directional_drops(wide_pad, py, px, wide[y, x], axial=5, diagonal=4)
    w9 = _directional_drops(wide_pad, py, px, wide[y, x], axial=9, diagonal=6)
    fall5, fall9 = np.median(w5, axis=0), np.median(w9, axis=0)
    broad = ((fall9 > 0.030) & (fall5 >= 0.28 * fall9)
             & (w9.min(axis=0) > 0.25 * fall9) & (w5.min(axis=0) > 0.15 * fall5))
    # Invert the half-profile ratio, retaining the sharper estimator for
    # ordinary small cores. This also controls the inpaint footprint.
    ratio = np.clip(fall5 / np.maximum(fall9, 1e-6), 0.25, 0.98)
    broad_width = np.clip(5 / np.sqrt(-2 * np.log1p(-ratio)), 1.5, 6.0)
    broad &= _round_structure(luma, y, x) & (x >= 3) & (y >= 3) & (x < luma.shape[1]-3) & (y < luma.shape[0]-3)
    broad &= ~compact
    compact |= broad
    y, x, py, px = y[compact], x[compact], py[compact], px[compact]
    apex, contrast = apex[compact], np.maximum(median5[compact], 0.012)
    left, right = padded[py, px - 1], padded[py, px + 1]
    top, bottom = padded[py - 1, px], padded[py + 1, px]
    height, width = luma.shape
    peak_xy = np.column_stack(
        (
            np.clip(x + _peak_offset(left, apex, right), 0, width - 1),
            np.clip(y + _peak_offset(top, apex, bottom), 0, height - 1),
        )
    ).astype(np.float32)
    neighbor = (left + right + top + bottom) * 0.25
    fraction = np.clip(1.0 - (apex - neighbor) / contrast, 0.10, 0.965)
    sigma_px = 1.0 / np.sqrt(-2.0 * np.log(fraction))
    sigma_px = np.where(broad[compact], np.maximum(sigma_px, broad_width[compact] - 0.6), sigma_px)
    return peak_xy, sigma_px


def _local_noise(band: np.ndarray, background: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Interpolate the residual baseline and MAD measured across image tiles."""
    height, width = band.shape
    # Measuring a neighborhood around every tile center avoids a sliding
    # median over every pixel while retaining spatially varying thresholds.
    row_count = max(1, round(height / 64))
    col_count = max(1, round(width / 64))
    medians = np.empty((row_count, col_count), dtype=np.float32)
    deviations = np.empty_like(medians)
    brightness = np.empty_like(medians)
    band_rows = np.array_split(band, row_count, axis=0)
    background_rows = np.array_split(background, row_count, axis=0)
    for i, (row, background_row) in enumerate(zip(band_rows, background_rows, strict=True)):
        tiles = np.array_split(row, col_count, axis=1)
        background_tiles = np.array_split(background_row, col_count, axis=1)
        for j, (tile, background_tile) in enumerate(zip(tiles, background_tiles, strict=True)):
            median = np.median(tile)
            medians[i, j] = median
            deviations[i, j] = np.median(np.abs(tile - median))
            brightness[i, j] = np.median(background_tile)

    # Bright nebulosity can inflate the DoG MAD through image structure.
    # Cap only the high MADs in bright tiles, against a dimmer-tile reference.
    bright_cutoff = max(0.25, float(np.quantile(brightness, 0.75)))
    bright = brightness > bright_cutoff
    if np.any(bright):
        mad_cap = 1.25 * np.quantile(deviations[~bright], 0.85)
        deviations[bright] = np.minimum(deviations[bright], mad_cap)

    size = (width, height)
    baseline = cv2.resize(medians, size, interpolation=cv2.INTER_LINEAR)
    mad = cv2.resize(deviations, size, interpolation=cv2.INTER_LINEAR)
    return baseline, np.maximum(1.4826 * mad, 0.0015)


def _directional_drops(
    luma: np.ndarray, y: np.ndarray, x: np.ndarray, apex: np.ndarray, *, axial: int, diagonal: int
) -> np.ndarray:
    offsets = (
        (-axial, 0), (axial, 0), (0, -axial), (0, axial),
        (-diagonal, -diagonal), (-diagonal, diagonal),
        (diagonal, -diagonal), (diagonal, diagonal),
    )
    return np.stack([apex - luma[y + dy, x + dx] for dy, dx in offsets])


def _peak_offset(before: np.ndarray, peak: np.ndarray, after: np.ndarray) -> np.ndarray:
    curvature = before + after - 2.0 * peak
    offset = np.divide(
        0.5 * (before - after), curvature,
        out=np.zeros_like(peak), where=curvature < -1e-6,
    )
    return np.clip(offset, -0.49, 0.49)


def _repair_widths(rgb: np.ndarray, peaks: np.ndarray, widths: np.ndarray) -> np.ndarray:
    """Include the shoulders of clipped, aberrated and blended bright PSFs."""
    luma = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    x, y = np.rint(peaks).astype(int).T
    bright = luma[y, x] > 0.42
    x, y = x[bright], y[bright]
    widths = widths.copy()
    angles = np.arange(16) * math.tau / 16

    def ring(radius):
        cols = (x[:, None] + np.rint(radius * np.cos(angles)).astype(int)).clip(0, luma.shape[1]-1)
        rows = (y[:, None] + np.rint(radius * np.sin(angles)).astype(int)).clip(0, luma.shape[0]-1)
        return luma[rows, cols]

    sky = ring(32)
    contrast = np.maximum(0.03, 0.32 * (luma[y, x] - np.median(sky, axis=1)))
    fitted = widths[bright]
    active = np.ones(len(x), bool)
    for radius in (4, 7, 11, 16, 22):
        active &= np.quantile(ring(radius) - sky, 0.3, axis=1) > contrast
        fitted[active] = np.maximum(fitted[active], 0.55 * radius)
    widths[bright] = np.where(fitted > 1.8 * widths[bright], fitted, widths[bright])
    return widths


def _remove_cores(composite: np.ndarray, peak_xy: np.ndarray, sigma_px: np.ndarray) -> np.ndarray:
    """Interpolate just the detected footprints with a width-dependent feather."""
    height, width = composite.shape[:2]
    weight = np.zeros((height, width), dtype=np.float32)
    for (x, y), sigma in zip(peak_xy, sigma_px, strict=True):
        radius = max(2.4, 4.0 * sigma)
        x0, x1 = max(0, int(np.floor(x - radius))), min(width, int(np.ceil(x + radius)) + 1)
        y0, y1 = max(0, int(np.floor(y - radius))), min(height, int(np.ceil(y + radius)) + 1)
        rows, cols = np.ogrid[y0:y1, x0:x1]
        distance = np.hypot(cols - x, rows - y)
        patch = np.clip((radius - distance) / max(1.2, 0.40 * radius), 0.0, 1.0)
        patch = patch * patch * (3.0 - 2.0 * patch)
        view = weight[y0:y1, x0:x1]
        np.maximum(view, patch, out=view)

    mask = (weight > 0.0).astype(np.uint8)
    # Navier-Stokes inpainting accepts each original float32 channel.
    filled = np.stack(
        [cv2.inpaint(composite[:, :, channel], mask, 3.0, cv2.INPAINT_NS) for channel in range(3)],
        axis=-1,
    )
    reduction = np.maximum(composite - np.maximum(filled, 0.0), 0.0)
    return composite - weight[:, :, None] * reduction


def _remaining_cores(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Find isolated positive PSFs exposed by the first background fit."""
    luma = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    fine = cv2.GaussianBlur(luma, (0, 0), 1.0)
    response = fine - cv2.GaussianBlur(fine, (0, 0), 8)
    y, x = np.nonzero((response > 0.035) & (response == cv2.dilate(response, np.ones((7, 7), np.uint8))))
    pad = np.pad(fine, 10, mode="reflect")
    peak = fine[y, x]
    d3 = _directional_drops(pad, y+10, x+10, peak, axial=3, diagonal=2)
    d9 = _directional_drops(pad, y+10, x+10, peak, axial=9, diagonal=6)
    contrast = np.median(d9, axis=0)
    fraction = np.median(d3, axis=0) / np.maximum(contrast, 1e-5)
    closed = ((contrast > 0.048) & (d9.min(axis=0) > 0.18 * contrast)
              & (fraction > 0.13) & (d3.min(axis=0) > -0.003))
    interior = (x >= 3) & (y >= 3) & (x < fine.shape[1]-3) & (y < fine.shape[0]-3)
    closed &= _round_structure(fine, y, x) & (interior | (d9.min(axis=0) > 0.30))
    width = 3 / np.sqrt(-2 * np.log1p(-np.clip(fraction[closed], 0.13, 0.98)))
    return np.column_stack((x[closed], y[closed])).astype(np.float32), np.maximum(width, 1.25)


def _saturated_cores(composite: np.ndarray, peaks: np.ndarray, widths: np.ndarray, *,
                     preserve_galaxy_core=False) -> tuple[np.ndarray, np.ndarray]:
    """Recover clipped stellar plateaus that lack a detectable compact maximum."""
    luma = cv2.cvtColor(composite, cv2.COLOR_RGB2GRAY)
    _, _, stats, centers = cv2.connectedComponentsWithStats((luma >= 0.90).astype(np.uint8))
    for (x, y), (left, top, width, height, area) in zip(centers[1:], stats[1:], strict=True):
        if area < 9 or min(width, height) < 0.60 * max(width, height) or area < 0.55 * width * height:
            continue
        if max(width, height) > min(80, 0.12 * min(luma.shape)):
            continue
        angles = np.arange(24) * math.tau / 24
        distance = max(7, 1.2 * max(width, height))
        cols = np.rint(x + distance * np.cos(angles)).astype(int).clip(0, luma.shape[1]-1)
        rows = np.rint(y + distance * np.sin(angles)).astype(int).clip(0, luma.shape[0]-1)
        ring = luma[rows, cols]
        # A resolved galactic nucleus can also saturate. A large plateau
        # on an extended luminous pedestal cannot be a single stellar PSF.
        # Leave the compact detections on that pedestal intact.
        if (preserve_galaxy_core and min(width, height) >= max(10, .018 * min(luma.shape))
                and np.percentile(ring, 25) > .32):
            continue
        if luma[round(y), round(x)] - np.percentile(ring, 80) < 0.085:
            continue
        # Replace any false peaks on the plateau rim with its centroid.
        radius = 0.55 * max(width, height)
        keep = np.hypot(peaks[:, 0] - x, peaks[:, 1] - y) > radius
        if not preserve_galaxy_core and area >= 40:
            # A blue reflection ridge or a companion can pull the 90%
            # contour off the actual star. Prefer a single well-resolved
            # inner plateau, never the midpoint of two saturated peaks.
            patch = luma[top:top+height, left:left+width]
            _, _, cores, xy = cv2.connectedComponentsWithStats((patch >= .98).astype(np.uint8))
            large = np.flatnonzero(cores[1:, cv2.CC_STAT_AREA] >= max(6, .08 * area)) + 1
            if len(large) == 1:
                cx, cy = xy[large[0]] + (left, top)
                if 1.0 < math.hypot(cx - x, cy - y) < .35 * radius:
                    x, y = cx, cy
        peaks = np.concatenate((peaks[keep], np.array([[x, y]], dtype=np.float32)))
        widths = np.append(widths[keep], np.float32(max(1.5, 0.52 * radius)))
    return peaks, widths


def _galaxy_peaks(luma: np.ndarray, peaks: np.ndarray, widths: np.ndarray):
    """Separate compact contrast from a resolved bulge, including satellite nuclei."""
    x, y = np.rint(peaks).astype(np.intp).T
    angles = np.arange(24) * math.tau / 24
    # Keep the outer probe well outside the three-pixel core on small previews.
    scale = max(7.5, .010 * min(luma.shape))

    def ring(radius):
        cols = (x[:, None] + np.rint(radius * np.cos(angles)).astype(int)).clip(0, luma.shape[1]-1)
        rows = (y[:, None] + np.rint(radius * np.sin(angles)).astype(int)).clip(0, luma.shape[0]-1)
        return luma[rows, cols]

    # A companion can have a tiny saturated peak on a very broad pedestal.
    # A bright foreground star on the pedestal still has a steep inner profile.
    pedestal, shoulder = np.quantile(ring(scale), [.25, .80], axis=1)
    extended = pedestal > .44
    inner = np.quantile(ring(max(3., .32 * scale)), .65, axis=1)
    excess = luma[y, x] - inner
    keep = ~extended | (excess > np.maximum(.055, .55 * (luma[y, x] - pedestal)))
    # A star beside the nucleus can borrow its slope when fitting wings.
    # Keep its compact footprint, but don't grow it across the bright side.
    return peaks[keep], widths[keep], (shoulder > .44)[keep]


def _suppress_bright_star_halos(
    composite: np.ndarray, starless: np.ndarray, peaks: np.ndarray, widths: np.ndarray,
) -> np.ndarray:
    """Subtract coherent radial wings while leaving non-radial nebula detail in place."""
    height, width = starless.shape[:2]
    ix, iy = np.rint(peaks).astype(np.intp).T
    peak_rgb = composite[iy, ix]
    bright = ((peak_rgb @ _LUMA_WEIGHTS >= 0.78) & (widths >= 1.15)) | (widths >= 2.6)
    angles = np.linspace(0, math.tau, 96, endpoint=False)
    cosines, sines = np.cos(angles), np.sin(angles)
    for (x, y), sigma, peak in zip(peaks[bright], widths[bright], peak_rgb[bright], strict=True):
        core = max(2.4, 3.7 * float(sigma))
        limit = min(max(28.0, 20.0 * core), 0.25 * min(height, width))
        if limit <= core * 2:
            continue
        radii = np.geomspace(core * 0.85, limit, 30)
        cols = (x + radii[:, None] * cosines).astype(np.float32)
        rows = (y + radii[:, None] * sines).astype(np.float32)
        samples = cv2.remap(starless, cols, rows, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        # Measured on the same rays at successive scales, so a nearby bright
        # ridge or a sloping sky affects only part of the radial estimate.
        drops = samples[:-2] - samples[2:]
        luma_drops = drops @ _LUMA_WEIGHTS
        signal = np.quantile(luma_drops, 0.32, axis=1)
        threshold = max(0.004, 0.009 * float(peak @ _LUMA_WEIGHTS))
        # Start near the core and stop after two quiet radial bands. A later
        # falloff (for example at the end of a bright cloud) cannot restart it.
        first = np.flatnonzero(signal[:5] > threshold)
        if not first.size:
            continue
        start = int(first[0])
        quiet = signal <= threshold
        ends = np.flatnonzero(quiet[start:-1] & quiet[start + 1:])
        stop = min(len(signal) - 1, start + int(ends[0])) if ends.size else len(signal) - 1
        if radii[stop + 2] < core * 1.4:
            continue
        # Integrate robust per-channel falloff inward. The two-bin difference
        # spans two radial steps, hence the factor 0.5.
        delta = np.maximum(np.median(drops[start:stop + 1], axis=1), 0.0) * 0.5
        profile = np.vstack((np.cumsum(delta[::-1], axis=0)[::-1], np.zeros((1, 3))))
        knots = radii[start + 1:stop + 3]
        outer = knots[-1]
        x0, x1 = max(0, int(x - outer)), min(width, int(x + outer) + 2)
        y0, y1 = max(0, int(y - outer)), min(height, int(y + outer) + 2)
        yy, xx = np.ogrid[y0:y1, x0:x1]
        distance = np.hypot(xx - x, yy - y)
        patch = starless[y0:y1, x0:x1]
        reduction = np.stack([np.interp(distance, knots, band) for band in profile.T], axis=-1)
        # Bound subtraction on the naturally dim side of a cloud edge.
        baseline = np.minimum(patch, np.quantile(samples[stop + 2], 0.28, axis=0))
        np.maximum(patch - reduction, baseline, out=patch)

        # The saturated core carries no recoverable structure. Fill it from
        # the halo-corrected annulus and feather the join into the retained detail.
        join = min(outer, 1.28 * core)
        mask = (distance < join).astype(np.uint8)
        feather = np.clip((join - distance) / (0.55 * core), 0.0, 1.0)
        feather = (feather * feather * (3.0 - 2.0 * feather))[..., None]
        filled = np.stack([cv2.inpaint(patch[..., c], mask, 3.0, cv2.INPAINT_NS) for c in range(3)], axis=-1)
        # Permit an over-subtracted core to recover to its surroundings.
        filled = np.clip(filled, 0.0, composite[y0:y1, x0:x1])
        patch += feather * (filled - patch)
    return starless


def augment_surrounding_starfield(
    stars: StarField, *, aspect: float, fov_y_deg: float = 45.0,
    ambient_count: int = 4500, seed: int = 42,
) -> StarField:
    """Append a deterministic spherical starfield with no home-frame coverage."""
    if not math.isfinite(aspect) or aspect <= 0.0:
        raise ValueError("aspect must be finite and positive")
    if not isinstance(ambient_count, Integral) or ambient_count < 0:
        raise ValueError("ambient_count must be a nonnegative integer")
    camera_z = default_camera_z(fov_y_deg)
    if not ambient_count:
        return stars

    rng = np.random.default_rng(seed)
    # Resample complete photometry tuples, including their color/size/flux
    # correlations. Keep their angular sizes at the new scene distances.
    if stars.count:
        donor = rng.integers(stars.count, size=ambient_count)
        colors, intensities = stars.colors[donor], stars.intensities[donor]
        angular_radii = stars.radii[donor] / np.maximum(camera_z - stars.positions[donor, 2], 0.05)
        # Keep exceptional saturated foreground stars from being cloned as
        # giant glows across the synthetic sky.
        angular_radii = np.minimum(angular_radii, 0.012)
    else:
        colors = rng.uniform(0.68, 1.0, (ambient_count, 3)).astype(np.float32)
        intensities = rng.uniform(0.18, 0.63, ambient_count).astype(np.float32)
        angular_radii = rng.uniform(0.0018, 0.0035, ambient_count)

    positions = np.empty((ambient_count, 3), dtype=np.float32)
    radii = np.empty(ambient_count, dtype=np.float32)
    remaining = np.arange(ambient_count)
    mid_range = remaining < ambient_count // 7
    while remaining.size:
        direction = rng.normal(size=(remaining.size, 3))
        direction /= np.linalg.norm(direction, axis=1, keepdims=True)
        mid = mid_range[remaining]
        # The cube of radius is proportional to enclosed volume.
        inner = np.where(mid, 0.85, 1.8)
        outer = np.where(mid, 1.8, 5.5)
        distance = camera_z * np.cbrt(rng.uniform(inner**3, outer**3))
        xyz = (direction * distance[:, None]).astype(np.float32)
        radius = (angular_radii[remaining] * distance).astype(np.float32)
        depth = camera_z - xyz[:, 2]
        # Reject even billboards whose centers lie just outside the frustum
        # if their luminous footprint could still touch the home frame.
        outside = (depth <= 0) | (
            (np.abs(xyz[:, 0]) - radius > 1.05 * aspect * depth / camera_z)
            | (np.abs(xyz[:, 1]) - radius > 1.05 * depth / camera_z)
        )
        positions[remaining[outside]], radii[remaining[outside]] = xyz[outside], radius[outside]
        remaining = remaining[~outside]

    return StarField(
        positions=np.concatenate((stars.positions, positions)),
        colors=np.concatenate((stars.colors, colors)),
        radii=np.concatenate((stars.radii, radii)),
        intensities=np.concatenate((stars.intensities, intensities)),
        confidences=np.concatenate((stars.confidences, np.zeros(ambient_count, dtype=np.float32))),
        source_codes=np.concatenate((
            stars.source_codes, np.full(ambient_count, ESTIMATED_DEPTH_SOURCE, dtype=np.uint8),
        )),
        seed=stars.seed,
    )


def _project_voyage_catalog(sources, center, fov, sky_to_image, aspect, corridor_z_max, donors, *,
                            optical=False, launch_z=_VOYAGE_LAUNCH_Z):
    """Embed gnomonic catalog rays around the photo footprint in the approach camera."""
    ra0, dec0 = np.radians(center)
    ra, dec = np.radians([(s.ra_deg, s.dec_deg) for s in sources]).T
    delta = ra - ra0
    cos_dist = np.sin(dec0)*np.sin(dec) + np.cos(dec0)*np.cos(dec)*np.cos(delta)
    east = np.cos(dec)*np.sin(delta)
    north = np.cos(dec0)*np.sin(dec) - np.sin(dec0)*np.cos(dec)*np.cos(delta)
    offsets = np.column_stack((east, north)) / np.maximum(1e-9, cos_dist[:, None])
    # The normalized inverse WCS matrix includes image rotation and handedness.
    offsets = offsets @ np.asarray(sky_to_image).T
    photo_xy = offsets / np.tan(np.radians(fov) / 2)
    keep = (cos_dist > 0) & np.any(np.abs(photo_xy) > 1.0, axis=1)
    selected = [s for s, valid in zip(sources, keep) if valid]
    if not selected:
        return None
    xy = photo_xy[keep] * (aspect, 1)
    if optical:
        magnitude = np.array([s.g_mag if s.g_mag is not None and math.isfinite(s.g_mag) else 16.0 for s in selected])
        order = np.argsort(magnitude, kind="stable")[:1600]
        order = order[:min(len(order), max(500, np.count_nonzero(magnitude <= 12.5)))]
        selected = [selected[i] for i in order]
        xy = xy[order]
    pc = np.array([bailer_jones_distance_pc(s.parallax_mas, s.parallax_error_mas)
                   if s.parallax_mas is not None and s.parallax_error_mas and s.parallax_error_mas > 0
                   else 12000.0 for s in selected])
    # A ray through its nominal-plane photo coordinate sets both the azimuth
    # and angular separation. Intersect far rays with the outer scene sphere.
    radius = 6 + 12 * np.clip(np.log(pc / 350) / np.log(12000 / 350), 0, 1)
    slopes = xy / launch_z
    a = 1 + np.sum(slopes**2, axis=1)
    # Choose the enclosing sphere for rays missing a sphere smaller than the launch radius.
    radius = np.maximum(radius, launch_z + 0.01)
    distance = (launch_z + np.sqrt(launch_z**2 + a*(radius**2-launch_z**2))) / a
    near = pc < 350
    corridor_floor = 1.0 if optical else 0.8
    corridor_z = corridor_floor + (min(corridor_z_max, launch_z - 0.06) - corridor_floor) * np.clip(
        np.log(350 / pc) / np.log(350 / 5), 0, 1,
    )
    distance[near] = launch_z - corridor_z[near]
    positions = np.column_stack((slopes * distance[:, None], launch_z - distance))
    mag = np.array([13.5 if s.g_mag is None else s.g_mag for s in selected])
    # Quantile-match the catalog luminosity function to the measured PSFs.
    order = np.argsort(mag, kind="stable")
    rank = np.empty(len(mag))
    rank[order] = (np.arange(len(mag))[::-1] + 0.5) / len(mag)
    if donors.count:
        ids = np.argsort(donors.intensities)[np.minimum((rank * donors.count).astype(int), donors.count - 1)]
        colors = donors.colors[ids].copy()
        angular = donors.radii[ids] / np.maximum(0.05, launch_z - donors.positions[ids, 2])
        flux = donors.intensities[ids]
    else:
        colors = np.ones((len(mag), 3))
        angular = 0.002 + 0.003 * rank
        flux = 0.25 + rank
    for i, s in enumerate(selected):
        if s.bp_rp is not None:
            colors[i] = [np.interp(s.bp_rp, [-0.4, 0.8, 3], ch)
                         for ch in ([0.62, 1, 1], [0.77, 0.97, 0.6], [1, 0.92, 0.34])]
    if optical:
        # Astronomical magnitude is logarithmic in flux. Use a soft display
        # shoulder for the bright end, keeping relative order and color.
        relative_flux = 10**np.clip(-0.4 * (mag - 9.2), -6.0, 6.0)
        intensity = 0.13 + 1.05 * relative_flux / (1.0 + relative_flux)
        angular = 0.0034 + 0.0013 * np.sqrt(intensity)
    else:
        intensity = np.clip(flux + 0.12 * 10**np.clip(-0.24*(mag-6), -3, 1), 0, 1.45)
    codes = np.array([HIPPARCOS_DEPTH_SOURCE if s.catalog == "hipparcos" else GAIA_DR3_DEPTH_SOURCE
                      for s in selected], dtype=np.uint8)
    return StarField(positions.astype('f'), colors.astype('f'), (angular*distance).astype('f'),
                     intensity.astype('f'), np.where(near, 0.9, 0.5).astype('f'), codes, donors.seed)


def _rectangle_radius(xy, aspect):
    return np.max(np.abs(xy) / (aspect, 1), axis=1)


def _photo_edge(stars, aspect, home_z):
    """Blend faint estimated depths toward the halo while preserving arrival rays."""
    if not stars.count:
        return stars
    z = stars.positions[:, 2]
    footprint = stars.positions[:, :2] / np.maximum(0.05, 1 - z[:, None] / home_z)
    edge = np.clip((_rectangle_radius(footprint, aspect) - 0.85) / 0.15, 0, 1)
    edge = edge**2 * (3 - 2 * edge)
    bright_limit = min(0.38, np.percentile(stars.intensities, 80))
    faint = np.clip((bright_limit - stars.intensities) / 0.26, 0, 1)
    weight = edge * faint * (stars.source_codes == ESTIMATED_DEPTH_SOURCE) * (z < _VOYAGE_LAUNCH_Z - 0.05)
    depth = z + 0.7 * weight * (np.clip(z, -3.5, 0.6) - z)
    ray_scale = 1 + (z - depth) / np.maximum(0.05, _VOYAGE_LAUNCH_Z - z)
    xy = stars.positions[:, :2] * ray_scale[:, None]
    return replace(stars, positions=np.column_stack((xy, depth)).astype('f'),
                   radii=(stars.radii * ray_scale * (1 - 0.08 * weight)).astype('f'),
                   intensities=(stars.intensities * (1 - 0.06 * weight)).astype('f'))


def _launch_appearance(field, aspect, focal):
    """Measure rectangular radius and approximate displayed peak at launch."""
    distance = _VOYAGE_LAUNCH_Z - field.positions[:, 2]
    safe_distance = np.maximum(0.05, distance)
    radius = _rectangle_radius(field.positions[:, :2] * (_VOYAGE_LAUNCH_Z / safe_distance[:, None]), aspect)
    radius[distance <= 0.05] = np.inf
    angular = field.radii / safe_distance
    # Match the renderer's one-pixel filter on faint undersampled stars.
    flux = np.clip((focal * angular / 4)**2, 0.11, 1)
    brightness = (field.colors @ _LUMA_WEIGHTS) * field.intensities * flux**(1 / 2.4)
    return radius, angular, brightness


def _voyage_halo(photo, background, aspect, home_z, rng):
    """Fill the deficit left by the photo and catalog in each surrounding annulus."""
    focal = 640 * home_z / max(1, aspect)
    radius, angular, brightness = _launch_appearance(photo, aspect, focal)
    outer = (radius >= 0.5) & (radius <= 1)
    if not outer.any():
        return None
    # The ambient sky overlaps the photo's outer rim. Photo stars at different
    # depths project inside that rim at launch and can leave a narrow deficit.
    edges = np.concatenate(([0.65, 0.78, 0.88, 0.95], np.linspace(1, 3.6, 14)))
    areas = 4 * aspect * np.diff(edges**2)
    center = (edges[1:] + edges[:-1]) / 2
    taper = np.clip((3.6 - center) / 2.0, 0, 1)
    taper = taper**2 * (3 - 2 * taper)
    overlap = np.clip((center - 0.65) / 0.25, 0, 1)
    overlap = overlap**2 * (3 - 2 * overlap)
    thresholds = np.quantile(brightness[outer], [0.25, 0.60, 0.88])
    photo_bins = np.searchsorted(thresholds, brightness)
    sky_radius, sky_bins = [radius], [photo_bins]
    for field in background:
        r, _, light = _launch_appearance(field, aspect, focal)
        sky_radius.append(r)
        sky_bins.append(np.searchsorted(thresholds, light))
    sky_radius = np.concatenate(sky_radius)
    sky_bins = np.concatenate(sky_bins)

    donors, locations, depths = [], [], []
    for band in range(len(thresholds) + 1):
        ids = np.flatnonzero(outer & (photo_bins == band))
        if not len(ids):
            continue
        radii = sky_radius[sky_bins == band]
        inside = np.count_nonzero((radii >= 0.5) & (radii <= 1)) / (3 * aspect)
        ambient = np.count_nonzero((radii >= 3.4) & (radii < 4.6)) / (4 * aspect * (4.6**2 - 3.4**2))
        existing, _ = np.histogram(radii, bins=edges)
        target = areas * (ambient + (inside - ambient) * taper)
        deficit = np.maximum(0, target - existing) * overlap
        for low, high, n in zip(edges[:-1], edges[1:], np.rint(np.maximum(0, deficit)).astype(int)):
            ids_sample = rng.choice(ids, n)
            r = np.sqrt(rng.uniform(low**2, high**2, n))
            edge = rng.choice([-1, 1], n)
            along = rng.uniform(-1, 1, n)
            vertical = rng.random(n) < 0.5
            xy = np.column_stack((np.where(vertical, edge, along) * aspect, np.where(vertical, along, edge)))
            z = np.clip(photo.positions[ids_sample, 2], -3.5, 0.6)
            mix = np.clip((r - 1) / 0.6, 0, 1)
            z += (rng.uniform(-3.5, 0.6, n) - z) * mix**2 * (3 - 2 * mix)
            donors.append(ids_sample)
            locations.append(xy * (r * (1 - z / _VOYAGE_LAUNCH_Z))[:, None])
            depths.append(z)
    ids = np.concatenate(donors)
    z = np.concatenate(depths)
    return StarField(np.column_stack((np.concatenate(locations), z)).astype('f'), photo.colors[ids],
                     (angular[ids] * (_VOYAGE_LAUNCH_Z - z)).astype('f'), photo.intensities[ids],
                     np.zeros(len(ids), 'f'), np.zeros(len(ids), 'B'), photo.seed)


def augment_starship_corridor_starfield(
    stars: StarField, *, aspect: float, fov_y_deg: float = 45.0, corridor_z_max: float = 9.0,
    corridor_count: int | None = None, ambient_count: int | None = None, seed: int = 42,
    widefield_sources: Sequence[GaiaSource] = (), field_center_radec: tuple[float, float] | None = None,
    field_fov_deg: tuple[float, float] | None = None, sky_to_image=((-1., 0.), (0., 1.)),
    optical: bool = False,
) -> StarField:
    """Join photo stars to the voyage sky. Optical mode uses a sparse, flux-mapped field."""
    if not 0.0 < aspect < math.inf or not 0.8 <= corridor_z_max < math.inf:
        raise ValueError("Aspect must be positive and corridor_z_max must be at least 0.8")
    if corridor_count is None:
        corridor_count = 1550 if optical else int(np.clip(round(2.0 * stars.count), 3200, 14000))
    if ambient_count is None:
        ambient_count = 2700 if optical else int(np.clip(round(3.2 * stars.count), 4500, 20000))
    if any(not isinstance(count, (int, np.integer)) or count < 0 for count in (corridor_count, ambient_count)):
        raise ValueError("Star counts must be nonnegative integers")
    home_z = default_camera_z(fov_y_deg)
    rng = np.random.default_rng(seed)
    if optical:
        if corridor_z_max < 1.0:
            raise ValueError("Optical corridor_z_max must be at least 1.0")
        return _optical_voyage_stars(stars, aspect, home_z, corridor_z_max, corridor_count, ambient_count, rng,
                                    widefield_sources, field_center_radec, field_fov_deg, sky_to_image)
    photo = _photo_edge(stars, aspect, home_z)
    z = rng.uniform(0.8, corridor_z_max, corridor_count)
    phi = rng.uniform(0.0, math.tau, corridor_count)
    # Sample by area and widen the outer corridor toward the deep-space end.
    outer = (2.0 + 0.26 * z) * max(1.0, aspect**0.35)
    radial = np.sqrt(rng.uniform(0.22**2, outer**2))
    close_count = corridor_count // 10 if corridor_z_max >= 1.2 else 0
    z[:close_count] = rng.uniform(1.2, corridor_z_max, close_count)
    radial[:close_count] = np.sqrt(rng.uniform(0.35**2, 1.8**2, close_count))
    corridor = np.column_stack((radial * np.cos(phi), radial * np.sin(phi), z))
    direction = rng.normal(size=(ambient_count, 3))
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)
    distance = rng.uniform(5.5, 16.0, ambient_count)
    ambient = direction * distance[:, None]

    count = corridor_count + ambient_count
    if stars.count:
        donors = rng.integers(stars.count, size=count)
        colors = stars.colors[donors]
        intensity = stars.intensities[donors]
        angular = stars.radii[donors] / np.maximum(home_z - stars.positions[donors, 2], 0.05)
    else:
        colors = rng.uniform(0.68, 1.0, (count, 3))
        intensity = rng.uniform(0.10, 0.55, count)
        angular = rng.uniform(0.0015, 0.005, count)
    corridor_radii = 2.25 * angular[:corridor_count]
    if stars.count:
        # Limit initial glare, keeping a strong increase in angular size on approach.
        launch_angular = photo.radii[donors[:close_count]] / np.maximum(
            0.05, _VOYAGE_LAUNCH_Z - photo.positions[donors[:close_count], 2])
        corridor_radii[:close_count] = launch_angular * np.clip(_VOYAGE_LAUNCH_Z - z[:close_count], 0.55, 5)
    ambient_radii = angular[corridor_count:] * distance
    extra = StarField(np.concatenate((corridor, ambient)).astype('f'), colors.astype('f'),
                      np.concatenate((corridor_radii, ambient_radii)).astype('f'), intensity.astype('f'),
                      np.zeros(count, np.float32), np.zeros(count, np.uint8), stars.seed)
    real = None
    if widefield_sources and field_center_radec is not None and field_fov_deg is not None:
        real = _project_voyage_catalog(widefield_sources, field_center_radec, field_fov_deg, sky_to_image,
                                       aspect, corridor_z_max, photo)
    halo = _voyage_halo(photo, [extra] if real is None else [extra, real], aspect, home_z, rng)
    fields = [field for field in (photo, extra, halo, real) if field is not None]
    return StarField(**{key: np.concatenate([getattr(f, key) for f in fields])
                        for key in ("positions", "colors", "radii", "intensities", "confidences", "source_codes")},
                     seed=stars.seed)


def _optical_voyage_stars(stars, aspect, home_z, z_max, corridor_count, ambient_count, rng,
                          sources, center, fov, sky_to_image) -> StarField:
    launch_z = 2.85 * home_z
    # Fit the measured and estimated depths to the flyby in one monotonic map.
    # Moving along home rays preserves the photograph's angular PSF and position.
    photo_z = stars.positions[:, 2]
    limits = np.where(photo_z >= 0.0, min(1.10, 0.72 * home_z), 1.45)
    depth = limits * np.tanh(1.25 * photo_z / limits)
    ray_scale = (home_z - depth) / np.maximum(0.05, home_z - photo_z)
    stars = replace(stars, positions=np.column_stack((stars.positions[:, :2] * ray_scale[:, None], depth)).astype("f"),
                    radii=(stars.radii * ray_scale).astype("f"))

    z = rng.uniform(1.0, z_max, corridor_count)
    phi = rng.uniform(0.0, math.tau, corridor_count)
    outer = (2.5 + 0.20 * z) * max(1.0, aspect**0.35)
    close_max = min(5.8, z_max)
    in_flight_span = (z >= 1.15) & (z <= close_max)
    inner = np.where(in_flight_span, 1.85, 0.32)
    radial = np.sqrt(rng.uniform(inner**2, outer**2))
    close = round(0.35 * corridor_count) if close_max >= 1.15 else 0
    if close:
        z[:close] = rng.uniform(1.15, close_max, close)
        radial[:close] = np.sqrt(rng.uniform(0.32**2, 1.85**2, close))
    corridor = np.column_stack((radial * np.cos(phi), radial * np.sin(phi), z))
    direction = rng.normal(size=(ambient_count, 3))
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)
    distance = rng.uniform(12.0, 24.0, ambient_count)
    sky = direction * distance[:, None] + (0.0, 0.0, launch_z)

    count = corridor_count + ambient_count
    # Inverse CDF of a truncated power law gives a sparse bright tail.
    slope = -1.45
    intensity = (0.15**slope + rng.random(count) * (1.25**slope - 0.15**slope))**(1.0 / slope)
    angular = 0.0033 + 0.0015 * np.sqrt(intensity)
    if stars.count:
        colors = stars.colors[rng.integers(stars.count, size=count)]
    else:
        color_index = np.clip(rng.normal(0.85, 0.65, count), -0.4, 3.0)
        colors = np.column_stack([np.interp(color_index, [-0.4, 0.8, 3.0], channel)
                                  for channel in ([0.62, 1, 1], [0.77, 0.97, 0.6], [1, 0.92, 0.34])])
    corridor_radius = angular[:corridor_count] * np.clip(launch_z - z, 1.3, 5.0)
    extra = StarField(np.concatenate((corridor, sky)).astype("f"), colors.astype("f"),
                      np.concatenate((corridor_radius, angular[corridor_count:] * distance)).astype("f"),
                      intensity.astype("f"), np.zeros(count, "f"), np.zeros(count, "B"), stars.seed)
    fields = [stars, extra]
    if sources and center is not None and fov is not None:
        catalog = _project_voyage_catalog(sources, center, fov, sky_to_image, aspect, z_max, stars,
                                          optical=True, launch_z=launch_z)
        if catalog is not None:
            fields.append(catalog)
    return StarField(**{key: np.concatenate([getattr(field, key) for field in fields])
                        for key in ("positions", "colors", "radii", "intensities", "confidences", "source_codes")},
                     seed=stars.seed)


def _unblended_centers(
    photo: np.ndarray, stellar: np.ndarray, xy: np.ndarray, widths: np.ndarray,
) -> np.ndarray:
    """Keep a luminous PSF and unresolved knots in its wings on one billboard."""
    keep = np.ones(len(xy), bool)
    if not len(xy):
        return keep
    x, y = np.rint(xy).astype(int).T
    peak = photo[y, x] @ _LUMA_WEIGHTS
    amplitude = stellar[y, x] @ _LUMA_WEIGHTS
    tree = cKDTree(xy)
    primaries = np.flatnonzero((widths > 2.1) & (peak > 0.72) & (amplitude > 0.18))
    order = np.argsort(-(widths[primaries]**2 * amplitude[primaries]))
    for primary in primaries[order]:
        if not keep[primary]:
            continue
        close = np.array(tree.query_ball_point(xy[primary], 7.5 * widths[primary]))
        others = close[(close != primary) & keep[close]]
        if not len(others):
            continue
        # A genuine resolved companion has a valley toward the primary.
        # Peaks produced by inpainting the core are absent from the photo.
        line = xy[others,None] + np.linspace(0, 1, 13)[None,:,None] * (xy[primary]-xy[others,None])
        cols, rows = np.rint(line).astype(int).transpose(2, 0, 1)
        saddle = np.min(photo[rows, cols] @ _LUMA_WEIGHTS, axis=1)
        distinct = np.minimum(peak[primary], peak[others]) - saddle > np.maximum(0.065, 0.26*amplitude[others])
        keep[others[~distinct]] = False
    return keep


def _build_star_field(
    stars_rgb: np.ndarray, peak_xy: np.ndarray, sigma_px: np.ndarray, config: StarSeparationConfig
) -> tuple[StarField, np.ndarray]:
    # Correct a pixel-center peak sample for the fitted fractional displacement.
    centers = np.rint(peak_xy).astype(np.intp)
    offset_2 = np.sum((peak_xy - centers) ** 2, axis=1)
    peak_rgb = stars_rgb[centers[:, 1], centers[:, 0]]
    peak = np.max(peak_rgb, axis=1)
    visible = peak > 1e-6
    peak_xy, sigma_px, peak = peak_xy[visible], sigma_px[visible], peak[visible]
    colors = peak_rgb[visible] / peak[:, None]
    intensities = np.minimum(peak * np.exp(offset_2[visible] / (2.0 * sigma_px**2)), 1.0)
    flux_proxy = (colors @ _LUMA_WEIGHTS) * intensities * sigma_px**2
    magnitude = -2.5 * np.log10(np.maximum(flux_proxy, 1e-12))

    camera_z = default_camera_z(config.fov_y_deg)
    if config.gaia_wcs is not None and (config.gaia_sources is not None or config.hipparcos_sources is not None):
        matches = match_stars_to_gaia(
            peak_xy, magnitude, config.gaia_wcs,
            () if config.gaia_sources is None else config.gaia_sources, camera_z=camera_z,
            seed=config.seed, nebula_distance_pc=config.nebula_distance_pc,
            hipparcos_sources=config.hipparcos_sources, min_parallax_snr=config.min_parallax_snr,
            deeper=config.deeper_starfield,
        )
        z, confidences, source_codes = matches.z, matches.confidences, matches.source_codes
    else:
        z = assign_star_depths(magnitude, camera_z=camera_z, seed=config.seed, deeper=config.deeper_starfield)
        confidences = np.full(len(z), ESTIMATED_DEPTH_CONFIDENCE, dtype=np.float32)
        source_codes = np.full(len(z), ESTIMATED_DEPTH_SOURCE, dtype=np.uint8)
    height, width = stars_rgb.shape[:2]
    scale = (camera_z - z) / camera_z
    plane_per_px = 2.0 / height
    x = (peak_xy[:, 0] + 0.5 - width / 2.0) * plane_per_px * scale
    y = (height / 2.0 - peak_xy[:, 1] - 0.5) * plane_per_px * scale
    stars = StarField(
        positions=np.column_stack((x, y, z)).astype(np.float32),
        colors=colors.astype(np.float32, copy=False),
        radii=(4.0 * sigma_px * plane_per_px * scale).astype(np.float32),
        intensities=intensities.astype(np.float32),
        confidences=confidences,
        source_codes=source_codes,
        seed=config.seed,
    )
    return stars, peak_xy


def separate_stars_and_nebula(
    image_set: SceneImageSet, config: StarSeparationConfig | None = None
) -> SeparatedScene:
    """Use optional input layers or extract compact stars from the composite."""
    config = config or StarSeparationConfig()
    composite, starless, stars_rgb = image_set.composite, image_set.starless, image_set.stars
    if not composite.size:
        raise ValueError("Image set must be nonempty")
    for name, rgb in (("composite", composite), ("starless", starless), ("stars", stars_rgb)):
        if rgb is not None and (not np.isfinite(rgb).all() or np.any((rgb < 0.0) | (rgb > 1.0))):
            raise ValueError(f"{name} must contain only finite RGB values in [0, 1]")

    if starless is None and stars_rgb is None and config.prefer_starnet:
        if cli := find_starnet_cli(config.starnet_cli):
            try:
                cache = {} if config.starnet_cache_dir is None else {"cache_dir": config.starnet_cache_dir}
                starless = run_starnet_cli(composite, cli, **cache)
            except (OSError, ValueError, cv2.error, subprocess.SubprocessError):
                pass

    if starless is not None or stars_rgb is not None:
        if stars_rgb is None:
            stars_rgb = np.maximum(composite - starless, 0.0)
        if starless is None:
            starless = np.maximum(composite - stars_rgb, 0.0)
        peak_xy, sigma_px = _detect_peaks(stars_rgb)
    else:
        peak_xy, sigma_px = _detect_peaks(composite)
        peak_xy, sigma_px = _saturated_cores(composite, peak_xy, sigma_px,
                                             preserve_galaxy_core=config.preserve_galaxy_core)
        galaxy = cv2.cvtColor(composite, cv2.COLOR_RGB2GRAY) if config.preserve_galaxy_core else None
        if galaxy is not None and len(peak_xy):
            peak_xy, sigma_px, on_bulge = _galaxy_peaks(galaxy, peak_xy, sigma_px)
        if len(peak_xy):
            repair = _repair_widths(composite, peak_xy, sigma_px)
            if galaxy is not None:
                repair[on_bulge] = sigma_px[on_bulge]
            starless = _remove_cores(composite, peak_xy, repair)
            extra_xy, extra_width = _remaining_cores(starless)
            if galaxy is not None and len(extra_xy):
                extra_xy, extra_width, extra_bulge = _galaxy_peaks(galaxy, extra_xy, extra_width)
            if len(extra_xy):
                starless = _remove_cores(starless, extra_xy, extra_width)
                # A residual on an existing star needs a larger repair, but
                # only one billboard at that location.
                new = cKDTree(peak_xy).query(extra_xy)[0] > 3
                peak_xy = np.concatenate((peak_xy, extra_xy[new]))
                sigma_px = np.concatenate((sigma_px, extra_width[new]))
                if galaxy is not None:
                    on_bulge = np.concatenate((on_bulge, extra_bulge[new]))
            # Radial falloff across a bulge belongs to the galaxy, not the PSF.
            halo = ~on_bulge if galaxy is not None else slice(None)
            starless = _suppress_bright_star_halos(composite, starless, peak_xy[halo], sigma_px[halo])
        else:
            starless = composite
        stars_rgb = composite - starless
        keep = _unblended_centers(composite, stars_rgb, peak_xy, sigma_px)
        peak_xy, sigma_px = peak_xy[keep], sigma_px[keep]

    stars, peak_xy = _build_star_field(stars_rgb, peak_xy, sigma_px, config)
    return SeparatedScene(starless=starless, stars_rgb=stars_rgb, stars=stars, peak_xy=peak_xy)
