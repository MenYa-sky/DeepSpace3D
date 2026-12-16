"""Infer short, separated columns of illuminated gas on photographic rays.

The material is fitted to a single observation. Hidden light is a local
continuation of nearby gas, not a measurement of the far side of a nebula.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from threading import Event

import cv2
import numpy as np
from scipy.spatial import cKDTree

from .astro_catalog import check_cancelled
from .contracts import StarField, default_camera_z
from .hd_cloud import HdNebulaCloud, _limit_slice_slope, _to_optical
from .nebula_depth import _smooth
from .star_separation import StarSpriteAtlas
from .volumetric_nebula import _blur_rgb, _smoothstep


@dataclass(frozen=True)
class DriftProfile:
    separation: float
    cavity: float
    wall: float
    dust: float
    mist: float
    starlight: float


# Reflection filaments share their illumination with the cluster. A galaxy
# keeps most of its light in the measured disc, a remnant in its shell.
PROFILES = {
    "emission": DriftProfile(1.00, 0.95, 0.90, 0.84, 0.12, 0.22),
    "reflection": DriftProfile(0.80, 0.32, 0.74, 0.52, 0.18, 0.92),
    "dark_dust": DriftProfile(1.05, 0.35, 0.58, 1.12, 0.16, 0.28),
    "galaxy": DriftProfile(0.34, 0.00, 0.38, 0.55, 0.025, 0.08),
    "remnant": DriftProfile(0.88, 1.00, 0.96, 0.52, 0.08, 0.16),
}

# Conservative support including the farthest quadrature nodes of each column.
DRIFT_Z = (-0.86, 0.92)


@dataclass(frozen=True)
class DriftField:
    """RGBA16F optical sources in far-to-near order, plus their four centres.

    Far alpha stores the local width scale. Other alphas are integrated
    optical depths. RGB stores source functions, never premultiplied color.
    """

    centers: np.ndarray
    far: np.ndarray
    wall: np.ndarray
    dust: np.ndarray
    mist: np.ndarray

    def planes(self) -> tuple[np.ndarray, ...]:
        return self.centers, self.far, self.wall, self.dust, self.mist

    def resized(self, size: tuple[int, int]) -> DriftField:
        return DriftField(*(cv2.resize(p.astype(np.float32), size, interpolation=cv2.INTER_AREA)
                            .astype(np.float16) for p in self.planes()))


def _small(rgb: np.ndarray, edge: int) -> np.ndarray:
    h, w = rgb.shape[:2]
    scale = min(1., edge / max(h, w))
    size = max(1, round(w * scale)), max(1, round(h * scale))
    return rgb if size == (w, h) else cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)


def drift_composition(
    rgb: np.ndarray, target: str, fallback: tuple[float, float],
    *, focus: tuple[float, float] | None = None,
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Choose a sustained light/dark junction and cross its local tangent."""
    aspect = rgb.shape[1] / rgb.shape[0]
    small = _small(rgb, 480)
    h, w = small.shape[:2]
    sigma = max(1.0, 0.012 * min(h, w))
    y = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    soft = _smooth(y, sigma)
    dx = cv2.Sobel(soft, cv2.CV_32F, 1, 0, scale=0.125)
    dy = cv2.Sobel(soft, cv2.CV_32F, 0, 1, scale=0.125)
    strength = cv2.magnitude(dx, dy)
    if focus is None and target != "galaxy" and float(strength.max()) > 1e-5:
        # Favor an extended, turning edge over a single bright star or a
        # clipped core. Color separation is useful even in near-isoluminant SHO.
        bend = _smooth(strength, 3 * sigma)
        contrast = np.max(np.abs(small - _blur_rgb(small, 4 * sigma)), axis=-1)
        structure = _smooth(contrast, 2 * sigma)
        yy, xx = np.ogrid[-1:1:complex(h), -1:1:complex(w)]
        center = np.exp(-2.0 * (xx**2 + yy**2))
        score = (0.35 * strength + 0.65 * bend) * center * (0.03 + structure)
        chroma = small.max(axis=2) - small.min(axis=2)
        score *= 1.0 + 2.2 * _smoothstep(_smooth(chroma, 2 * sigma) / 0.26)
        score *= 1.0 + _smoothstep((bend - cv2.magnitude(_smooth(dx, 3 * sigma),
                                                         _smooth(dy, 3 * sigma))) * sigma / 0.06)
        score *= 1.0 - _smoothstep((soft - 0.60) / 0.32)
        score = _smooth(score.astype(np.float32), sigma)
        if float(score.max()) > 0:
            row, col = np.unravel_index(score.argmax(), score.shape)
            focus = (float(((col + 0.5) * 2 / w - 1) * aspect), float(1 - (row + 0.5) * 2 / h))
    focus = fallback if focus is None else focus
    col = int(np.clip((1 + focus[0] / aspect) * w / 2, 0, w - 1))
    row = int(np.clip((1 - focus[1]) * h / 2, 0, h - 1))
    # The dominant eigenvector stays stable on both sides of a bright ridge.
    xx, xy, yy = (_smooth(v, 2.5 * sigma)[row, col] for v in (dx * dx, -dx * dy, dy * dy))
    angle = 0.5 * math.atan2(2 * xy, xx - yy) if xx + yy > 1e-10 else 0.0
    angle = max(-1.12, min(1.12, angle))
    return focus, (math.cos(angle), math.sin(angle))


def drift_stars(
    stars: StarField, sprites: StarSpriteAtlas | None, cloud: HdNebulaCloud, field: DriftField,
    *, measured: StarField | None = None,
) -> tuple[StarField, StarSpriteAtlas | None]:
    """Keep estimated knots with their parent cloud and retain measured distances."""
    if not stars.count:
        return stars, sprites
    home = default_camera_z(cloud.fov_y_deg)
    old = stars.positions[:, 2]
    h, w = cloud.main_depth.shape
    uv = stars.positions[:, :2] / np.maximum(1e-6, 1 - old[:, None] / home)
    x = np.clip((uv[:, 0] / cloud.aspect + 1) * 0.5 * w, 0, w - 1).astype(int)
    y = np.clip((1 - uv[:, 1]) * 0.5 * h, 0, h - 1).astype(int)
    # A saturated, highly chromatic knot in a luminous filament is poor
    # evidence for a fast foreground star. Keep some depth for faint stars.
    color = stars.colors.min(axis=1)
    ambient = field.far[y, x, :3].astype(np.float32).mean(axis=1)
    structure = _smoothstep((field.wall[y, x, 3].astype(np.float32) + ambient - 0.10) / 0.32)
    affinity = structure * (1 - _smoothstep((color - 0.10) / 0.40))
    # Resolved stars embedded in a luminous core are strong visual anchors.
    # During a deep approach, do not let a random foreground estimate carry
    # them out of the knot. Faint field stars still provide motion parallax.
    glow = -np.expm1(-ambient)
    sigma = stars.radii * h / (8 * np.maximum(0.01, 1 - old / home))
    embedded = _smoothstep((glow - 0.46) / 0.24) * _smoothstep((sigma - 0.85) / 1.25)
    affinity = np.maximum(affinity, embedded)
    surface = field.centers[y, x, 1].astype(np.float32)
    # Limit foreground flybys in this slow shot. A star close to the home
    # camera can otherwise cross the near plane before the sideways reveal.
    z = np.where(old > 0, 0.73 * np.tanh(old / 0.94), old)
    z += affinity * (surface - z)
    # Reflection scenes may already have anchored the whole cluster to
    # the gas. Restore catalogue distances from before that adjustment.
    z = np.where(stars.source_codes == 0, z, old if measured is None else measured.positions[:, 2])
    return _move_on_rays(stars, sprites, z, home)


def reflection_members(stars, sprites, cloud, reference):
    """Place likely illuminators immediately behind the fitted scattering face."""
    home = default_camera_z(cloud.fov_y_deg)
    old = stars.positions[:, 2]
    factor = np.maximum(.01, 1 - old / home)
    uv = stars.positions[:, :2] / factor[:, None]
    h, w = reference.shape[:2]
    x = np.clip((uv[:, 0] / cloud.aspect + 1) * .5 * w, 0, w-1).astype(int)
    y = np.clip((1 - uv[:, 1]) * .5 * h, 0, h-1).astype(int)
    samples = reference[y, x].astype(np.float32)
    rgb = -np.expm1(-samples[:, :3])
    sigma = stars.radii * len(cloud.main_depth) / (8 * factor)
    blue = _smoothstep((rgb[:, 2] - rgb[:, 0] - .025) / .12)
    strength = _smoothstep((stars.intensities * sigma**2 - 1.) / 5.)
    member = blue * strength * _smoothstep((rgb.mean(axis=1) - .20) / .22)
    member[stars.source_codes != 0] = 0.
    # Use the final wall rather than the earlier drift estimate. A gap
    # larger than the thin scattering layer detaches the photographic glow.
    gap = .012 * min(1., cloud.config.depth_range / .85)
    z = old + member * (samples[:, 3] - gap - old)
    return _move_on_rays(stars, sprites, z, home)


def _move_on_rays(stars, sprites, z, home):
    old = stars.positions[:, 2]
    scale = (home - z) / np.maximum(1e-6, home - old)
    points = np.column_stack((stars.positions[:, :2] * scale[:, None], z))
    moved = replace(stars, positions=points, radii=stars.radii * scale)
    if sprites is not None:
        ids = sprites.star_indices
        sprites = replace(sprites, positions=points[ids], half_sizes=sprites.half_sizes * scale[ids])
    return moved, sprites


def _join_stellar_wings(
    atlas: np.ndarray, tiles: np.ndarray, xy: np.ndarray, sigma: np.ndarray,
    gray: np.ndarray, sky: np.ndarray, inferred: np.ndarray, cancel_event: Event | None,
) -> None:
    """Keep light from a single unresolved PSF on one moving sprite.

    Repairing a clipped core can reveal a false secondary peak in its
    wings. Work only on the private drift atlas, after catalogue matching.
    Transfer coincident texels; the sum on every original ray is unchanged.
    """
    centers = np.rint(xy).astype(np.int32)
    x, y = centers.T
    peak = gray[y, x]
    bright = (sigma >= 1.35) & (sigma <= 2.1) & (peak > 0.88) & (peak - sky[y, x] > 0.32)
    if not bright.any():
        return
    tree = cKDTree(xy)
    half = (tiles[:, 2] - tiles[:, 0]) // 2
    origin = centers - half[:, None]
    end = centers + half[:, None] + 1
    steps = np.linspace(0, 1, 13)[:, None]
    for i in np.flatnonzero(bright):
        check_cancelled(cancel_event)
        for j in tree.query_ball_point(xy[i], 4.5 * sigma[i]):
            if not inferred[j] or peak[j] >= peak[i] or bright[j]:
                continue
            line = np.rint(xy[j] + steps * (xy[i] - xy[j])).astype(int)
            if peak[j] - gray[line[:, 1], line[:, 0]].min() > 0.025:
                continue  # A resolved companion has its own maximum.
            start = np.maximum(origin[i], origin[j])
            stop = np.minimum(end[i], end[j])
            w, h = stop - start
            if min(w, h) <= 0:
                continue
            sx, sy = start - xy[i]
            dist = np.hypot(np.arange(w) + sx, np.arange(h)[:, None] + sy)
            weight = _smoothstep((5.5 - dist / sigma[i]) / 1.5)
            ax, ay = tiles[i, :2] + start - origin[i]
            bx, by = tiles[j, :2] + start - origin[j]
            donor = atlas[by:by+h, bx:bx+w]
            share = donor * weight[..., None].astype(np.float32)
            atlas[ay:ay+h, ax:ax+w] += share
            donor -= share


def _recover_reflection_glow(
    rgb: np.ndarray, stellar: np.ndarray, sky: np.ndarray, atlas: np.ndarray,
    tiles: np.ndarray, centers: np.ndarray, sigma: np.ndarray, cancel_event: Event | None,
) -> np.ndarray:
    """Return broad reflection light shared among overlapping PSFs to the gas."""
    h, w = sky.shape
    # Estimate the diffuse pedestal on the combined residual. Doing this
    # separately on each cutout would preserve the holes around neighbouring
    # stars. Remove compact peaks before measuring that pedestal.
    small = _small(stellar, 1100)
    radius = max(5, round(10 * small.shape[0] / h))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
    opened = cv2.morphologyEx(small, cv2.MORPH_OPEN, kernel)
    diffuse = cv2.GaussianBlur(opened.astype(np.float32), (0, 0), 1.4)
    weight = _smoothstep((diffuse.max(axis=2) - 4) / 14)
    weight *= _smoothstep((_small(sky, 1100) - 0.20) / 0.16)
    if not np.any(weight):
        return rgb
    diffuse = cv2.resize(diffuse, (w, h))
    weight = cv2.resize(weight, (w, h))
    restored = rgb.copy()
    for k, (x0, y0, x1, _) in enumerate(tiles):
        if k % 512 == 0:
            check_cancelled(cancel_event)
        cx, cy = centers[k]
        r = (x1 - x0) // 2
        x, y = max(0, cx-r), max(0, cy-r)
        right, bottom = min(w, cx+r+1), min(h, cy+r+1)
        area = np.s_[y:bottom, x:right]
        if not np.any(weight[area]):
            continue
        # Every tile contributes the same fraction of its own light. A
        # shared ray is therefore recovered once, even in a dense cluster.
        u, v = x0+x-cx+r, y0+y-cy+r
        patch = atlas[v:v+bottom-y, u:u+right-x]
        share = np.minimum(1., diffuse[area] / np.maximum(1, stellar[area]))
        transfer = patch * (share * weight[area][..., None])
        # A large stellar PSF survives the opening above. Keep its core and
        # radial wings on the star so a lateral move cannot reveal a second
        # bright spot on the dust. Only transfer the diffuse remainder.
        if sigma[k] > 2.:
            yy, xx = np.ogrid[y:bottom, x:right]
            radius = np.hypot(xx-cx, yy-cy) / sigma[k]
            retained = _smoothstep((sigma[k] - 2.) / 2.) * _smoothstep((7. - radius) / 4.)
            transfer *= 1. - .40 * retained[..., None]
        restored[area] += transfer
        patch -= transfer
    return np.minimum(restored, 1.)


def recover_cloud_detail(
    rgb: np.ndarray, stellar: np.ndarray, xy: np.ndarray, stars: StarField, sprites: StarSpriteAtlas,
    home: float, *, cancel_event: Event | None = None, reflection: bool = False,
) -> tuple[np.ndarray, StarSpriteAtlas]:
    """Return extended, non-stellar light in PSF cutouts to its original ray.

    The built-in separator can include part of a bright rim in a large stellar
    cutout. Keep compact maxima and their symmetric halos. Transfer the exact
    residual from each atlas tile, including fractional shares on overlaps.
    """
    h, w = rgb.shape[:2]
    atlas = sprites.atlas_rgb.copy()
    ah, aw = atlas.shape[:2]
    ids = sprites.star_indices
    sigma = np.maximum(0.65, stars.radii[ids] * h / (8 * np.maximum(0.01, 1 - stars.positions[ids, 2] / home)))
    sky = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gray = sky + cv2.cvtColor(stellar, cv2.COLOR_RGB2GRAY) / np.float32(255)
    centers = np.rint(xy[ids]).astype(np.int32)
    tiles = np.rint(sprites.uv_rects * (aw, ah, aw, ah) -
                    np.tile(xy[ids] - centers, (1, 2))).astype(np.int32)
    _join_stellar_wings(atlas, tiles, xy[ids], sigma, gray, sky, stars.source_codes[ids] == 0, cancel_event)
    if reflection:
        restored = _recover_reflection_glow(rgb, stellar, sky, atlas, tiles, centers, sigma, cancel_event)
        return restored, replace(sprites, atlas_rgb=atlas)
    # A true star drops away in most directions. An elongated cloud knot
    # continues along at least one side, even if its color is almost white.
    angles = np.arange(12, dtype=np.float32) * (math.pi / 6)
    r = np.maximum(3., 2.8 * sigma[:, None])
    ring = cv2.remap(gray, xy[ids, 0:1] + r * np.cos(angles), xy[ids, 1:2] + r * np.sin(angles),
                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    peaks = gray[centers[:, 1], centers[:, 0]]
    prominence = peaks - np.percentile(ring, 80, axis=1)
    near = cv2.remap(gray, xy[ids, 0:1] + 2.5 * np.cos(angles), xy[ids, 1:2] + 2.5 * np.sin(angles),
                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    contrast = peaks - np.percentile(near, 80, axis=1)
    clipped = _smoothstep((peaks - 0.76) / 0.18)
    located = _smoothstep((contrast - 0.007) / np.maximum(0.025, stars.intensities[ids] * 0.24))
    confidence = _smoothstep((prominence - 0.009) / np.maximum(0.034, stars.intensities[ids] * 0.52))
    confidence *= np.maximum(located, clipped)
    confidence[stars.source_codes[ids] != 0] = 1.
    halo_strength = _smoothstep((prominence - 0.12) / 0.25) * _smoothstep((peaks - 0.40) / 0.29)
    # Do not detach a real star's halo and leave an empty ring in the cloud.
    # A clipped white PSF with steep sides retains its entire measured core.
    # The residual of a white star on a luminous nebula can be strongly
    # colored. Use the observed peak, not just its background-subtracted RGB.
    saturated = (peaks > 0.95) & (prominence > 0.085) & (confidence > 0.90)
    stellar_core = saturated | ((peaks > 0.68) & (prominence > 0.17) & (stars.colors[ids].min(axis=1) > 0.45))
    confidence[stellar_core] = 1.
    restored = rgb.copy()
    distances = {}
    for k, (x0, y0, x1, y1) in enumerate(tiles):
        if k % 512 == 0:
            check_cancelled(cancel_event)
        half = (x1 - x0) // 2
        if confidence[k] >= 0.99 and half <= 8:
            continue
        if half not in distances:
            q = np.arange(-half, half + 1, dtype=np.float32)
            distances[half] = np.hypot(q, q[:, None])
        patch = atlas[y0:y1, x0:x1]
        if stellar_core[k]:
            # Protect the *connected* halo, not every object in its square
            # cutout. A detached filament beyond the PSF belongs to the gas.
            _, labels = cv2.connectedComponents((patch.max(axis=-1) > 1 / 255).astype(np.uint8))
            detached = (labels != labels[half, half]) & (labels != 0)
            detached &= distances[half] > 6 * sigma[k]
            if not np.any(detached):
                continue
            retain = np.where(detached[..., None], 0., patch)
        else:
            core = min(sigma[k], 1.35 + 4.0 * halo_strength[k])
            radial = _smoothstep((4.1 + 2.5 * halo_strength[k] - distances[half] / core) / 1.8)[..., None]
            halo = 0.
            if halo_strength[k] > 0:
                smooth = cv2.GaussianBlur(patch, (0, 0), 1.1)
                halo = np.minimum(patch, 2.5 * smooth[::-1, ::-1]) * halo_strength[k]
            retain = confidence[k] * (halo + radial * (patch - halo))
        cx, cy = centers[k]
        left, top = max(0, cx - half), max(0, cy - half)
        right, bottom = min(w, cx + half + 1), min(h, cy + half + 1)
        local = np.s_[top-cy+half:bottom-cy+half, left-cx+half:right-cx+half]
        restored[top:bottom, left:right] += patch[local] - retain[local]
        patch[:] = retain
    return np.minimum(restored, 1.), replace(sprites, atlas_rgb=atlas)


def _illumination(
    rgb: np.ndarray, cloud: HdNebulaCloud, stars: StarField, profile: DriftProfile,
) -> np.ndarray:
    """Diffuse incident color from local emission and the measured bright PSFs."""
    h, w = rgb.shape[:2]
    sigma = max(1.0, 0.042 * min(w, h))
    ambient = _blur_rgb(rgb, sigma)
    if not stars.count:
        return ambient
    scale = 1 - stars.positions[:, 2] / default_camera_z(cloud.fov_y_deg)
    scale = np.maximum(scale, 0.01)
    u = (0.5 + 0.5 * stars.positions[:, 0] / (cloud.aspect * scale)) * w
    v = (0.5 - 0.5 * stars.positions[:, 1] / scale) * h
    flux = stars.intensities * (stars.radii / scale)**2
    keep = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    light = np.zeros_like(rgb)
    np.add.at(light, (v[keep].astype(int), u[keep].astype(int)), flux[keep, None] * stars.colors[keep])
    halo = _blur_rgb(light, sigma) + 0.28 * _blur_rgb(light, 0.32 * sigma)
    unit = max(1e-9, float(np.percentile(halo.max(axis=2), 99.5)))
    return np.clip(ambient + (0.42 * profile.starlight) * halo / (unit + halo), 0, 1)


def build_drift_field(
    rgb: np.ndarray, cloud: HdNebulaCloud, stars: StarField, target: str, *, cancel_event: Event | None = None,
) -> DriftField:
    """Fit the four media at full photo resolution with bounded CPU scratch."""
    check_cancelled(cancel_event)
    profile = PROFILES[target]
    h, w = cloud.main_depth.shape
    if rgb.shape != (h, w, 3):
        raise ValueError("Cloud drift needs the matching starless photograph")
    # The material varies continuously. Preserve the full sampling rate only
    # for photographic color/detail, avoiding several full-size float32 copies.
    small = _small(rgb, 960)
    sh, sw = small.shape[:2]
    sigma = max(0.8, min(sh, sw) * 0.004)
    y = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    fine, local, wide = (_smooth(y, k * sigma) for k in (0.55, 3, 12))
    illumination = _illumination(small, cloud, stars, profile)
    dust_map = _small(cloud.dust_mask, 960)
    dark = _smoothstep((wide - fine - 0.003) / (0.032 + 0.21 * wide))
    dust = dark * _smoothstep(dust_map / 0.50)
    dust *= _smoothstep((wide - np.percentile(wide, 5)) / 0.065)
    crest = _smoothstep((fine - wide - 0.004) / (0.030 + 0.15 * wide))
    threads = _smoothstep((fine - local) / (0.015 + 0.10 * local))
    edge = _smoothstep(cv2.magnitude(cv2.Sobel(local, cv2.CV_32F, 1, 0),
                                     cv2.Sobel(local, cv2.CV_32F, 0, 1)) * sigma / 0.085)
    # Recess broad luminous pockets while keeping their intricate rim forward.
    cavity = profile.cavity * _smoothstep((wide - np.median(wide)) / 0.26) * (1 - 0.85 * edge)
    wall = (0.58 * crest + 0.30 * edge + 0.12 * threads) * (1 - 0.82 * cavity)
    gas = _smoothstep((wide - np.percentile(wide, 8)) / 0.11)
    mist = gas * (0.09 + 0.55 * threads + 0.36 * dark) * (1 - _smoothstep((fine - 0.53) / 0.38))
    # A wide, bright nebula is visible *through* its folds. Cutting every
    # luminous pixel out of the background leaves holes as soon as the
    # camera moves. Estimate the continuous, low-frequency emission without
    # using the wall mask as a missing-data mask. The wall alone carries the
    # residual, so even a long filament crossing the mask stays together.
    check_cancelled(cancel_event)
    backlight = _blur_rgb(_to_optical(small), 6.0 * sigma)
    coverage = 0.10 + 0.24 * gas + 0.50 * profile.wall * _smooth(wall, 1.5 * sigma)
    depth = _small(cloud.main_depth, 960)
    spread = _small(cloud.main_thickness, 960)
    strength = min(1.0, cloud.config.depth_range / 0.85)
    spacing = profile.separation * strength
    body = 0.18 * np.tanh(depth / 0.25)
    width = np.clip(spread / 0.22, 0, 1.5)
    # Ordered centres. Vary each gap independently so a dark finger and an
    # illuminated fold do not share a single embossed surface.
    centers = (
        body - spacing * (0.29 + 0.17 * cavity + 0.05 * gas),
        body + spacing * (0.055 + 0.115 * wall - 0.095 * cavity),
        body + spacing * (0.31 + 0.115 * dust + 0.035 * width),
        body + spacing * (0.555 + 0.055 * mist + 0.035 * width),
    )
    geometry = np.stack([_limit_slice_slope(z, sigma, slope=0.48) for z in centers], axis=-1)
    density = np.stack((width, coverage, profile.dust * dust, profile.mist * mist), axis=-1)
    check_cancelled(cancel_event)
    field = DriftField(*(np.empty((h, w, 4), dtype=np.float16) for _ in range(5)))
    for top in range(0, h, 192):
        check_cancelled(cancel_event)
        rows = slice(top, min(top + 192, h))
        x, v = np.meshgrid((np.arange(w, dtype=np.float32) + 0.5) * sw / w - 0.5,
                           (np.arange(top, rows.stop, dtype=np.float32) + 0.5) * sh / h - 0.5)

        def sample(data: np.ndarray) -> np.ndarray:
            return cv2.remap(data, x, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

        field.centers[rows] = sample(geometry)
        widths, opacity, lane, veil = cv2.split(sample(density))
        field.far[rows, :, 3] = widths
        light = _to_optical(rgb[rows])
        incident = _to_optical(sample(illumination))
        # Invert the Beer-Lambert composite front-to-back. The scatter is
        # bounded by the observed light on this ray, including near black.
        for layer, tau, albedo, limit in ((field.mist, veil, 0.72, 1.25), (field.dust, lane, 0.23, 0.58)):
            scatter = np.minimum(incident * albedo, light * limit)
            layer[rows, :, :3] = scatter
            layer[rows, :, 3] = tau
            light += np.expm1(tau[..., None]) * (light - scatter)
        # Solve L = T * B + (1 - T) * S. Merely enforcing S >= 0 can
        # subtract all the blue from a filament and leave a green fringe
        # when the layers move. Bound the spread of (L - T*B)/L across
        # channels to 1/3 of its minimum, except at the density limit.
        rear = sample(backlight)
        ratio = rear / np.maximum(light, 1e-6)
        peak = ratio.max(axis=-1)
        low = ratio.min(axis=-1)
        bound = 1 / np.maximum(1., peak + 3 * (peak - low))
        # A clipped channel or black sky alone is not evidence for an
        # opaque foreground wall. Limit the rear source instead, preserving
        # the spectral bound and the exact black level on the home ray.
        floor = 0.84 - 0.68 * _smoothstep(light.max(axis=-1) / 0.08)
        transmission = np.minimum(1 - opacity, np.maximum(floor, bound))
        cap = np.minimum(0.95 / transmission, (1 / transmission + 3 * low) * 0.25)
        rear = np.minimum(rear, light * cap[..., None])
        transmission = transmission[..., None]
        field.far[rows, :, :3] = rear
        field.wall[rows, :, :3] = np.maximum(0., light - transmission * rear) / (1 - transmission)
        field.wall[rows, :, 3] = -np.log(transmission[..., 0])
    return field
