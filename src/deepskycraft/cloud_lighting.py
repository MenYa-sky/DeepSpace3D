"""Photo-constrained, scene-fixed lighting for the local cloud.

All lengths refer to the reconstruction, not parsecs. Flux is in the HD
renderer’s optical display space, not an estimate of stellar luminosity.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
import os
from threading import Event

import cv2
import numpy as np
from scipy.ndimage import map_coordinates

from .astro_catalog import check_cancelled
from .cloud_drift import DRIFT_Z
from .contracts import StarField
from .local_volume import LocalVolume


# Relative scattering efficiency, angular asymmetry, source power, maximum
# fraction of measured radiance explained by scattering. The existing two
# reveal-camera calibrations remain unchanged for old projects.
MATERIALS = {
    "emission": (.54, .51, 1.04, .50),
    "reflection": (.83, .64, 1.09, .81),
    "dark_dust": (.31, .42, .59, .30),
    "galaxy": (.18, .28, .42, .18),
    "remnant": (.38, .39, .74, .32),
}


@dataclass(frozen=True)
class Emitter:
    xyz: tuple[float, float, float]
    color: tuple[float, float, float]
    radius: float
    power: float
    g: float  # Henyey-Greenstein asymmetry

    def uniforms(self) -> tuple[float, ...]:
        return *self.xyz, self.radius, *self.color, self.g


@dataclass(frozen=True)
class Illumination:
    sources: tuple[Emitter, Emitter]
    # Incident light times scattering coefficient, before the angular term.
    incident: np.ndarray
    albedo: float
    # Shared unlit camera/route representation to return to on mode change.
    unlit: LocalVolume


def choose_sources(
    grid: LocalVolume, stars: StarField, aspect: float, home: float, target: str,
) -> tuple[Emitter, Emitter]:
    """Fit two finite emitters. Require nebulosity around stellar candidates."""
    ref = grid.reference.astype(np.float32)
    h, w = ref.shape[:2]
    scale = max(1., min(h, w) * .021)
    rgb = cv2.GaussianBlur(1 - np.exp(-ref[..., :3]), (0, 0), scale)
    intensity = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    star_map = np.zeros_like(intensity)
    reflection = target == "reflection"
    candidates = np.empty(0, dtype=int)
    if stars.count:
        x, y, z = stars.positions.T
        factor = np.maximum(.01, 1 - z / home)
        col = ((1 + x / (aspect * factor)) * .5 * w).astype(int)
        row = ((1 - y / factor) * .5 * h).astype(int)
        ok = (col >= 0) & (col < w) & (row >= 0) & (row < h)
        flux = np.maximum(0., stars.intensities * stars.colors.max(axis=1)) * (stars.radii / factor)**2
        if reflection:
            # Exclude remote foreground/background objects and very faint
            # field stars. A measured distance is never moved to fit a lamp.
            ids = np.flatnonzero(ok & (flux > 0))
            i, j = row[ids], col[ids]
            close = np.abs(z[ids] - ref[i, j, 3]) < .24
            lit = (intensity[i, j] > .18) & (rgb[i, j, 2] > rgb[i, j, 0])
            ids = ids[close & lit]
            candidates = ids[flux[ids] >= .10 * flux[ids].max(initial=0.)]
        np.add.at(star_map, (row[ok], col[ok]), flux[ok])
        star_map = cv2.GaussianBlur(star_map, (0, 0), scale * .72)
        star_map /= max(1e-12, float(star_map.max()))
    yy, xx = np.mgrid[:h, :w].astype(np.float32)
    xx = ((xx + .5) * 2 / w - 1) * aspect
    yy = 1 - (yy + .5) * 2 / h
    contrast = np.maximum(0., intensity - cv2.GaussianBlur(intensity, (0, 0), 3 * scale))
    support = intensity + .8 * contrast
    score = support**2 * (1 + (4.8 if reflection else .55) * np.sqrt(star_map))
    result = []
    for index in range(2):
        i, j = np.unravel_index(score.argmax(), score.shape)
        source = None
        if candidates.size:
            ranks = score[row[candidates], col[candidates]] * np.sqrt(flux[candidates])
            source = candidates[ranks.argmax()]
            i, j = row[source], col[source]
            candidates = candidates[candidates != source]
        peak = float(intensity[i, j])
        local = rgb[i, j] / max(1e-6, float(rgb[i, j].max()))
        tint = np.array([.61, .83, 1.]) if reflection else np.array([1., .78, .70])
        color = .18 + .45 * local + .37 * tint
        radius = (.155 if reflection else .195) * min(1., max(.4, aspect))
        if source is not None:
            # Use the exact sprite position, including its line-of-sight depth.
            center = tuple(map(float, stars.positions[source]))
        else:
            # For unresolved sources infer a luminous pocket behind the wall.
            depth = float(ref[i, j, 3]) - (.105 if reflection else .155) - .035 * index
            center = (float(xx[i, j]) * (1 - depth / home), float(yy[i, j]) * (1 - depth / home), depth)
        power = (5.5 if reflection else 4.3) * min(1., peak / .65)**2
        result.append(Emitter(center, tuple(map(float, color)), radius, power, .62 if reflection else .55))
        # Suppress the whole luminous complex, not just its brightest pixel.
        dist2 = (xx - xx[i, j])**2 + (yy - yy[i, j])**2
        score *= (1. - np.exp(-dist2 / (.115 if reflection else .20)))**3
    return result[0], result[1]


def _coordinates(shape: tuple[int, int, int], aspect: float, home: float):
    d, h, w = shape
    y, x = np.mgrid[:h, :w].astype(np.float32)
    x = ((x + .5) * 2 / w - 1) * aspect
    y = 1 - (y + .5) * 2 / h
    dz = (DRIFT_Z[1] - DRIFT_Z[0]) / d
    z = DRIFT_Z[0] + (np.arange(d, dtype=np.float32) + .5) * dz
    return x, y, z, dz * np.sqrt(1 + (x*x + y*y) / home**2)


def optical_depth_to_source(
    sigma: np.ndarray, x: np.ndarray, y: np.ndarray, z: np.ndarray, lamp: Emitter,
    aspect: float, home: float, *, steps: int = 32,
) -> np.ndarray:
    """Integrate a finite segment in world space through the projective grid."""
    d, h, w = sigma.shape
    dx, dy, dz = lamp.xyz[0] - x, lamp.xyz[1] - y, lamp.xyz[2] - z
    total = np.zeros(np.broadcast_shapes(x.shape, y.shape, z.shape), np.float32)
    # Both endpoints of fitted lamps lie in the convex frustum. An external
    # light can be beyond a wall. Outside it there is no absorbing material.
    lx, ly, lz = lamp.xyz
    radius = 1 - lz / home
    stop = np.ones_like(total)
    for margin, at_source in (
        (z - DRIFT_Z[0], lz - DRIFT_Z[0]), (DRIFT_Z[1] - z, DRIFT_Z[1] - lz),
        ((1 - z/home)*aspect + x, radius*aspect + lx), ((1 - z/home)*aspect - x, radius*aspect - lx),
        (1 - z/home + y, radius + ly), (1 - z/home - y, radius - ly),
    ):
        if at_source < 0:
            np.minimum(stop, np.maximum(0., margin) / (np.maximum(0., margin) - at_source), out=stop)
    dx, dy, dz = dx*stop, dy*stop, dz*stop
    coord = np.empty((3, *total.shape), np.float32)
    for i in range(steps):
        t = (i + .5) / steps
        depth = z + dz * t
        inv = 1 / (1 - depth / home)
        coord[0] = (depth - DRIFT_Z[0]) * (d / (DRIFT_Z[1] - DRIFT_Z[0])) - .5
        coord[1] = (.5 - .5 * (y + dy * t) * inv) * h - .5
        coord[2] = (.5 + (.5 / aspect) * (x + dx * t) * inv) * w - .5
        total += map_coordinates(sigma, coord, order=1, mode="nearest", prefilter=False)
    return total * (np.sqrt(dx*dx + dy*dy + dz*dz) / steps)


def _shadow_maps(sigma, sources, aspect, home, cancel_event):
    # Store only visibility at lower angular resolution. Evaluate the
    # inverse-square falloff and the phase function at every full-size cell.
    d, h, w = sigma.shape
    ratio = min(1., 144 / max(h, w))
    shape = (d, max(1, round(h * ratio)), max(1, round(w * ratio)))
    x, y, z, _ = _coordinates(shape, aspect, home)
    vis = np.empty((*shape, 2), np.float32)

    def trace(start):
        check_cancelled(cancel_event)
        rows = slice(start, start + 4)
        zz = z[rows, None, None]
        scale = 1 - zz / home
        for i, lamp in enumerate(sources):
            check_cancelled(cancel_event)
            tau = optical_depth_to_source(sigma, x * scale, y * scale, zz, lamp, aspect, home)
            vis[rows, ..., i] = np.exp(-tau)

    # Each slab reads the same immutable extinction grid and writes its own
    # rows. Preserve the summation order along each ray. Bound scratch space
    # and leave CPU headroom for the preview and video encoder.
    starts = range(0, d, 4)
    workers = min(4, len(starts), max(1, (os.cpu_count() or 1) - 1))
    if workers <= 1 or vis.size < 100_000:
        for start in starts:
            trace(start)
    else:
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="cloud-shadow") as pool:
            list(pool.map(trace, starts))
    return vis


def _resolve_shadow(sigma, k, low, x, y, z, sources, aspect, home):
    """Re-integrate only high-contrast shadow boundaries at the voxel centres."""
    _, h, w = sigma.shape
    vis = cv2.resize(low, (w, h), interpolation=cv2.INTER_LINEAR)
    if low.shape[:2] == (h, w):
        return vis
    plane = sigma[k]
    footprint = cv2.resize(plane, low.shape[1::-1], interpolation=cv2.INTER_AREA)
    unresolved = np.abs(plane - cv2.resize(footprint, (w, h), interpolation=cv2.INTER_LINEAR))
    # Include both banks of a shadow even when only one contains dense dust.
    edge = cv2.dilate(vis, None) - cv2.erode(vis, None)
    priority = np.maximum(edge.max(axis=2), np.minimum(unresolved * .07, .26))
    gate = np.clip((priority - .035) / .115, 0, 1)
    rows, cols = np.nonzero(gate > 0)
    if not len(rows):
        return vis
    factor = 1 - z / home
    weight = gate[rows, cols]
    for i, lamp in enumerate(sources):
        tau = optical_depth_to_source(sigma, x[rows, cols]*factor, y[rows, cols]*factor, z, lamp, aspect, home)
        old = vis[rows, cols, i]
        vis[rows, cols, i] = old + weight * (np.exp(-tau) - old)
    return vis


def phase_function(mu: np.ndarray, g: float) -> np.ndarray:
    """Henyey-Greenstein relative to an isotropic phase of one."""
    denom = 1 + g*g - 2*g*np.clip(mu, -1., 1.)
    return (1 - g*g) / (denom * np.sqrt(denom))


def extinction(plane: np.ndarray, reflection: bool) -> np.ndarray:
    """The camera planner and light transport must see the same absorbing gas."""
    gas = cv2.cvtColor(plane[..., :3].astype(np.float32), cv2.COLOR_RGB2GRAY)
    return plane[..., 3].astype(np.float32) + (.84 if reflection else .62) * np.log1p(gas)


def illuminate_volume(
    grid: LocalVolume, stars: StarField, aspect: float, home: float, target: str, *,
    cancel_event: Event | None = None, sources: tuple[Emitter, Emitter] | None = None,
    albedo: float | None = None,
) -> LocalVolume:
    """Fit intrinsic emission plus in-scattering to the original projection.

    Extinction includes both absorption and out-scattering. Fix the incident
    light and the fitted emission once, then change only the phase and path
    to the viewer at render time. No feedback from previous video frames.
    """
    check_cancelled(cancel_event)
    if grid.illumination is not None:
        raise ValueError("Lighting requires the unlit cloud")
    reflection = target == "reflection"
    material = MATERIALS[target] if grid.supports is not None else None
    if sources is None:
        sources = choose_sources(grid, stars, aspect, home, target)
        if material is not None:
            sources = tuple(replace(lamp, g=material[1], power=lamp.power*material[2]) for lamp in sources)
    if albedo is None:
        albedo = material[0] if material is not None else (.78 if reflection else .60)
    if not 0 <= albedo <= 1 or len(sources) != 2 or any(
        not np.isfinite((*s.uniforms(), s.power)).all() or min(s.color) < 0
        or abs(s.g) >= 1 or s.radius <= 0 or s.power < 0 for s in sources
    ):
        raise ValueError("Invalid scattering parameters")
    d, h, w = grid.voxels.shape[:3]
    x, y, zs, ds = _coordinates((d, h, w), aspect, home)
    # Diffuse gas between the bright folds also participates in transport.
    # Retain the fitted foreground dust and add gas in proportion to emission.
    sigma = np.empty((d, h, w), np.float32)
    for k, plane in enumerate(grid.voxels):
        check_cancelled(cancel_event)
        sigma[k] = extinction(plane, reflection)
    vis = _shadow_maps(sigma, sources, aspect, home, cancel_event)
    # Simultaneously project two bases through the new extinction. The
    # observer at home must see the measured light, including any light
    # already scattered into the photograph.
    incident = np.empty((d, h, w, 2), np.float16)
    direct = np.zeros((h, w, 3), np.float32)
    scatter = np.zeros_like(direct)
    through = np.ones((h, w), np.float32)
    unit = 1 / np.sqrt(home*home + x*x + y*y)
    for k in range(d - 1, -1, -1):
        check_cancelled(cancel_event)
        z = zs[k]
        tau = sigma[k] * ds
        weight = through * ds * np.divide(-np.expm1(-tau), tau, out=np.ones_like(tau), where=tau > 0)
        through *= np.exp(-tau)
        direct += grid.voxels[k, ..., :3].astype(np.float32) * weight[..., None]
        transmittance = (_resolve_shadow(sigma, k, vis[k], x, y, z, sources, aspect, home)
                         if material is not None else cv2.resize(vis[k], (w, h), interpolation=cv2.INTER_LINEAR))
        for i, lamp in enumerate(sources):
            dx = x * (1 - z / home) - lamp.xyz[0]
            dy = y * (1 - z / home) - lamp.xyz[1]
            dz = z - lamp.xyz[2]
            distance2 = dx*dx + dy*dy + dz*dz
            core2 = lamp.radius**2
            mu = (-dx*x - dy*y + dz*home) * unit / np.sqrt(distance2 + .16*core2)
            flux = lamp.power * core2 / (core2 + distance2)
            # sigma_s = albedo * sigma_t. The remainder is true absorption.
            strength = albedo * sigma[k] * transmittance[..., i] * flux
            incident[k, ..., i] = strength
            amount = weight * strength * phase_function(mu, lamp.g)
            scatter += amount[..., None] * np.asarray(lamp.color, np.float32)
    reference = grid.reference[..., :3].astype(np.float32)
    budget = material[3] if material is not None else (.78 if reflection else .56)
    # A shared factor preserves the light colour even for saturated pixels.
    cap = np.min((budget * reference + .0001) / np.maximum(scatter, 1e-8), axis=2)
    gain = np.minimum(1., cap)
    remaining = np.maximum(reference - scatter * gain[..., None], 0.)
    fit = np.minimum(100., remaining / np.maximum(direct, 1e-8))
    voxels = np.empty_like(grid.voxels)
    for k, plane in enumerate(grid.voxels):
        check_cancelled(cancel_event)
        voxels[k, ..., :3] = plane[..., :3].astype(np.float32) * fit
        voxels[k, ..., 3] = sigma[k]
        incident[k] = incident[k].astype(np.float32) * gain[..., None]
    return replace(grid, voxels=voxels, illumination=Illumination(sources, incident, albedo, grid))
