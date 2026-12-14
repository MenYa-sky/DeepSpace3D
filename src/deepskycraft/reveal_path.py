"""Plan a one-take reveal from line-of-sight changes in a reconstructed cloud."""

from __future__ import annotations

from dataclasses import dataclass
import math
from threading import Event

import cv2
import numpy as np
from scipy.ndimage import map_coordinates

from .astro_catalog import check_cancelled
from .cloud_drift import DRIFT_Z
from .cloud_lighting import extinction
from .contracts import CameraPath, CameraPose, default_camera_z
from .local_volume import LocalVolume


@dataclass(frozen=True)
class RevealPlan:
    path: CameraPath
    direction: tuple[float, float]
    clearance_scale: float
    visibility_gain: float
    candidate_count: int
    foreground_xy: tuple[float, float]


def luminous_focus(rgb: np.ndarray, fallback: tuple[float, float]) -> tuple[float, float]:
    """Look into the main extended glow, leaving the dark approach to the planner."""
    h, w = rgb.shape[:2]
    scale = min(1., 400 / max(h, w))
    small = cv2.resize(rgb, (max(1, round(w*scale)), max(1, round(h*scale))), interpolation=cv2.INTER_AREA)
    y = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    smooth = cv2.GaussianBlur(y, (0, 0), max(1., min(y.shape) * .034))
    floor, peak = np.percentile(smooth, [25, 99.5])
    if peak - floor < .035:
        return fallback
    # A handful of PSF cores cannot outweigh an extended luminous region.
    weight = np.clip((smooth - floor) / (peak - floor) - .40, 0., .66)**2
    yy, xx = np.mgrid[:y.shape[0], :y.shape[1]]
    u = 2*(xx+.5)/y.shape[1] - 1
    v = 1 - 2*(yy+.5)/y.shape[0]
    weight *= np.exp(-1.35 * (u*u + v*v))
    return float(np.average(u, weights=weight) * w/h), float(np.average(v, weights=weight))


def _s_curve(t):
    x = np.clip(t, 0., 1.)
    return x*x*x * (10 + x * (-15 + 6*x))


def _samples(grid: LocalVolume, focus, aspect, home):
    """Follow real bright cells behind the foreground across candidate views."""
    depth, h, w = grid.voxels.shape[:3]
    radius = min(.39, .52 * aspect)
    y, x = np.mgrid[-1:1:27j, -1:1:27j]
    x, y = x.ravel(), y.ravel()
    envelope = np.exp(-1.6*(x*x + y*y))
    px = np.clip(((focus[0] + radius*x) / aspect + 1) * .5 * w, 0, w-1).astype(int)
    py = np.clip((1 - (focus[1] + radius*y)) * .5 * h, 0, h-1).astype(int)
    z = DRIFT_Z[0] + (np.arange(depth) + .5) * (DRIFT_Z[1] - DRIFT_Z[0]) / depth
    columns = grid.voxels[:, py, px].astype(np.float32)
    emitted = columns[..., :3].mean(axis=2)
    energy = emitted.sum(axis=0)
    # A far-side centroid, excluding nearby haze. The rest of the medium
    # participates in the visibility test between this point and the eye.
    rear = emitted * (np.cumsum(emitted, axis=0) <= .78 * energy + .5 * emitted)
    zc = (rear * z[:, None]).sum(axis=0) / np.maximum(1e-6, rear.sum(axis=0))
    x = ((px + .5) * 2 / w - 1) * aspect
    y = 1 - (py + .5) * 2 / h
    points = np.stack((x*(1 - zc/home), y*(1 - zc/home), zc), axis=1)
    weight = envelope * np.sqrt(energy) * (.12 + grid.occlusion[py, px])
    return points.astype(np.float32), (weight / max(1e-8, weight.sum())).astype(np.float32)


def _density(grid, reflection, cancel_event):
    d, h, w = grid.voxels.shape[:3]
    # Downsample the transverse footprint only. Keep thin absorbing lanes
    # in Z even when almost all the potential camera positions are far away.
    size = (max(1, w//2), max(1, h//2))
    density = np.empty((d, size[1], size[0]), np.float32)
    for i, plane in enumerate(grid.voxels):
        if i % 8 == 0:
            check_cancelled(cancel_event)
        density[i] = cv2.resize(extinction(plane, reflection), size, interpolation=cv2.INTER_AREA)
    return density


def _transmission(density, eyes, points, aspect, home, cancel_event):
    """Optical depth on the actual eye-to-feature segments, batched by depth."""
    d, h, w = density.shape
    lo, hi = DRIFT_Z
    delta = eyes[:, None, :].astype(np.float32) - points
    dx, dy, dz = np.moveaxis(delta, 2, 0)
    length = np.sqrt(dx*dx + dy*dy + dz*dz)
    x, y, z = points.T
    fraction = np.minimum(1., (hi - z) / np.maximum(1e-6, dz))
    coord = np.empty((3, *dx.shape), np.float32)
    tau = np.zeros_like(dx)
    steps = 42
    for step in range(steps):
        if step % 6 == 0:
            check_cancelled(cancel_event)
        t = (step + .5) / steps * fraction
        depth = z + t*dz
        factor = .5 / (1 - depth / home)
        coord[0] = (depth - lo) / (hi - lo) * d - .5
        coord[1] = (.5 - factor * (y + t*dy)) * h - .5
        coord[2] = (.5 + factor * (x + t*dx) / aspect) * w - .5
        tau += map_coordinates(density, coord, order=1, mode="nearest", prefilter=False)
    return np.exp(-tau * (fraction * length / steps))


def _axes(eye, aim, bank):
    forward = aim - eye
    forward /= np.linalg.norm(forward, axis=-1, keepdims=True)
    horizontal = np.cross(forward, (0., 1., 0.))
    horizontal /= np.linalg.norm(horizontal, axis=-1, keepdims=True)
    up = np.cross(horizontal, forward)
    cs, sn = np.cos(bank)[..., None], np.sin(bank)[..., None]
    return forward, horizontal*cs + up*sn, up*cs - horizontal*sn


def _in_frame(points, aspect, eye, aim, bank, tangent):
    """Fade the outer 15% of the composition and reject off-screen probes."""
    forward, right, up = _axes(eye, aim, bank)
    offset = points - eye[..., None, :]
    def project(axis):
        return np.sum(offset * axis[..., None, :], axis=-1)
    height = project(forward) * tangent[..., None]
    distance = np.maximum(np.abs(project(right)) / aspect, np.abs(project(up)))
    return _s_curve((1 - distance / np.maximum(1e-8, height)) / .15) * (height > 0)


def _covered(eye, aim, bank, tangent, aspect, photo_aspect, home):
    """All four corners must remain inside the tapered photo footprint.

    When the camera is inside, check the eye instead of extending rays
    backwards to the unseen front plane. Convexity covers the interior.
    """
    forward, right, up = _axes(eye, aim, bank)
    outside = np.zeros(eye.shape[:-1], dtype=bool)
    for a, b in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
        ray = forward + tangent[..., None] * (a*aspect*right + b*up)
        outside |= ray[..., 2] > -.08
        for z in (DRIFT_Z[0], np.minimum(DRIFT_Z[1], eye[..., 2])):
            t = (z - eye[..., 2]) / np.minimum(-.01, ray[..., 2])
            half = (1. - z / home) * (1 + 1e-6)
            outside |= np.abs(eye[..., 0] + ray[..., 0]*t) > half * photo_aspect
            outside |= np.abs(eye[..., 1] + ray[..., 1]*t) > half
    return ~outside.any(axis=-1)


def plan_reveal(
    grid: LocalVolume | None, *, num_frames: int, fps: int, fov_y_deg: float,
    aspect: float, photo_aspect: float, framing_scale: float,
    dolly_fraction: float, orbit_deg: float, focus_xy: tuple[float, float],
    cancel_event: Event | None = None, reflection: bool = False,
) -> RevealPlan:
    """Score complete continuous camera arcs, never choose a direction per frame."""
    if (num_frames < 2 or fps <= 0 or not 0 <= dolly_fraction <= 1 or not 0 < framing_scale <= 1
            or min(aspect, photo_aspect) <= 0 or not 0 < fov_y_deg < 180
            or not all(math.isfinite(v) for v in (aspect, photo_aspect, orbit_deg, *focus_xy))):
        raise ValueError("Invalid reveal framing or motion")
    check_cancelled(cancel_event)
    home = default_camera_z(fov_y_deg)
    if home <= DRIFT_Z[1]:
        raise ValueError("Reference camera intersects the cloud")
    progress = 1 - (1 - dolly_fraction)**3
    end_z = home - progress * (home - .455)
    # Stand off a little from the brightest fold, including at maximum push.
    anchor = np.clip(focus_xy, (-photo_aspect, -1.), (photo_aspect, 1.))
    focus_z = 0.
    if grid is not None:
        h, w = grid.reference.shape[:2]
        j = int(np.clip((anchor[0] / photo_aspect + 1) * .5 * w, 0, w-1))
        i = int(np.clip((1 - anchor[1]) * .5 * h, 0, h-1))
        focus_z = float(np.clip(grid.reference[i, j, 3], -.13, .17))
        end_z = max(end_z, focus_z + .37)
    arc = math.radians(float(np.clip(orbit_deg, -40., 40.)))
    foreground = anchor.copy()
    phases = np.arange(16) * (math.pi / 8) if grid is not None and arc and progress else np.zeros(1)
    directions = np.stack((np.cos(phases), np.sin(phases)), axis=-1)

    def motion(t, axes, limit):
        # Approach the near silhouette off-centre. Swing across the gap
        # while opening the lens, then let the newly visible pocket settle.
        along = _s_curve(t)
        enter = _s_curve(t / .46)
        turn = _s_curve((t - .29) / .70)
        z = home * np.exp(math.log(end_z / home) * along)
        side = (-.42*enter + .88*turn) * math.sin(arc) * progress
        lift = .14 * np.sin(math.pi * along) * math.sin(arc) * progress
        perp = np.stack((-axes[:, 1], axes[:, 0]), axis=1)
        offset = axes[:, None, :] * side[None, :, None] + perp[:, None, :] * lift[None, :, None]
        k = limit[:, None, None]
        # Lock the focal point unless it would force an uncovered image edge.
        pivot = anchor * (1. - focus_z / home)
        center = pivot * (progress * _s_curve(t / .79))[None, :, None] * k
        # Frame the silhouette on the approach. The eye and the point of
        # interest travel together until the arc reveals the bright pocket.
        pause = enter * (1 - _s_curve((t - .43) / .49))
        center += k * (foreground - anchor) * (pause * progress)[None, :, None]
        eye_xy = center * ((home-z) / (home-focus_z))[None, :, None] + k*offset
        eye = np.concatenate((eye_xy, np.broadcast_to(z[None, :, None], (*eye_xy.shape[:2], 1))), axis=-1)
        aim = np.concatenate((center, np.full_like(eye[..., 2:], focus_z)), axis=-1)
        bank = (np.sin(math.pi*turn) - .45*np.sin(math.pi*enter)) * arc * .16 * progress * limit[:, None]
        lens = 1 + progress * limit[:, None] * (-.11*enter + .37*turn)
        return eye, aim, bank, lens * framing_scale / home

    def clearance(times, axes):
        low = np.zeros(len(axes))
        high = np.ones(len(axes))
        for _ in range(11):
            trial = (low + high) * .5
            safe = _covered(*motion(times, axes, trial), aspect, photo_aspect, home)
            low = np.where(safe, trial, low)
            high = np.where(safe, high, trial)
        return low

    # Use a constant clearance for a whole shot. This also prevents an
    # avoidable focal-length twitch whenever a corner brushes the boundary.
    limits = clearance(np.linspace(0., 1., 81), directions)
    gains = np.zeros(len(directions))
    selected = 0
    if len(directions) > 1:
        points, importance = _samples(grid, anchor, photo_aspect, home)
        probe_times = np.array([.39, .60, .79, 1.])
        views = motion(probe_times, directions, limits)
        eyes = views[0]
        density = _density(grid, reflection, cancel_event)
        coverage = _in_frame(points, aspect, *views)
        shared = np.minimum(coverage[:, :2].mean(axis=1), coverage[:, 2:].mean(axis=1))
        tr = _transmission(density, eyes.reshape(-1, 3), points, photo_aspect, home, cancel_event)
        tr = tr.reshape(len(directions), 4, -1)
        # Reward a substantial reveal of previously obscured light, not
        # merely a path that stays clear or crosses a dark empty corner.
        early = .42*tr[:, 0] + .58*tr[:, 1]
        late = .35*tr[:, 2] + .65*tr[:, 3]
        gains = (np.maximum(late - early, 0.) * shared) @ importance
        loss = (np.maximum(early - late, 0.) * shared) @ importance
        readable = (late * coverage[:, -1]) @ importance
        span = (np.abs(tr[:, 1:] - tr[:, :-1]).sum(axis=1) * shared) @ importance
        score = (gains - .52*loss + .16*span + .055*readable) * limits**.65
        selected = int(np.argmax(score + .003 * limits))
        uncover = np.maximum(0., late[selected] - early[selected])
        support = importance * uncover**2 * shared[selected]
        if support.sum() > 1e-6:
            xy = points[:, :2] / (1 - points[:, 2:] / home)
            silhouette = np.average(xy, weights=support, axis=0)
            move = silhouette - anchor
            foreground += move * min(.88, .19 / max(1e-6, np.linalg.norm(move)))
    check_cancelled(cancel_event)
    times = np.linspace(0., 1., num_frames)
    direction = directions[selected:selected+1]
    limit = limits[selected:selected+1]
    values = motion(times, direction, limit)
    if not _covered(*values, aspect, photo_aspect, home)[0]:
        limit = clearance(times, direction)
        values = motion(times, direction, limit)
    if not _covered(*values, aspect, photo_aspect, home)[0]:
        raise ValueError("Requested aspect is outside the source photograph")
    eye, aim, bank, tangent = [v[0] for v in values]
    if len(directions) > 1:
        # Report the path that survived framing and the silhouette adjustment.
        indices = np.rint(probe_times * (num_frames - 1)).astype(int)
        a, b, c, d = _transmission(density, eye[indices], points, photo_aspect, home, cancel_event)
        visible = _in_frame(points, aspect, eye[indices], aim[indices], bank[indices], tangent[indices])
        shared = np.minimum(visible[:2].mean(axis=0), visible[2:].mean(axis=0))
        gains[selected] = (np.maximum(0., .35*c + .65*d - .42*a - .58*b) * shared) @ importance
    _, _, up = _axes(eye, aim, bank)
    fovs = np.degrees(2 * np.arctan(tangent))
    poses = [CameraPose(tuple(e), tuple(a), up=tuple(u), fov_y_deg=float(f))
             for e, a, u, f in zip(eye, aim, up, fovs)]
    poses[0] = CameraPose((0., 0., home), (0., 0., 0.), fov_y_deg=float(fovs[0]))
    return RevealPlan(CameraPath(poses, fps), tuple(map(float, direction[0])), float(limit[0]),
                      float(gains[selected]), len(directions), tuple(map(float, foreground)))
