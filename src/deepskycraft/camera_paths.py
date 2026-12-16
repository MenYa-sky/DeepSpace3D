"""Camera trajectories for fixed cinematic flythroughs and turntables."""

from __future__ import annotations

from dataclasses import replace
import math

import cv2
import numpy as np
from scipy.interpolate import BPoly

from .contracts import CameraPath, CameraPose, default_camera_z, look_at
from .cloud_drift import DRIFT_Z
from .reveal_path import plan_reveal
from .multiplane_nebula import _LAYER_DEPTHS, _RELIEF_AMPLITUDES


REVEAL_CAMERAS = ("cloud_reveal", "cloud_immersion")
CLOUD_CAMERAS = ("cloud_drift", "cloud_volume", *REVEAL_CAMERAS)
CAMERA_TEMPLATES = (
    "elliptical", "push_in", "s_glide", "dual_focus", "breathe", "multi_focus", "turntable", "starship_voyage",
    *CLOUD_CAMERAS,
)
DESKTOP_CAMERAS = ("starship_voyage", *CLOUD_CAMERAS)
STARSHIP_ORBIT_RANGE = (15, 60)
STARSHIP_SWEEP_DEG = 35.0
STARSHIP_APPROACH_END = 0.45
STARSHIP_ORBIT_END = 0.85
MAX_FOCUS_BOW = 0.65
_CORNER_SIGNS = np.array(((-1, -1), (-1, 1), (1, -1), (1, 1)))
_FOCUS_LIMIT = 0.55


def default_starship_orbit_deg(target_type: str) -> float:
    return 45.0 if target_type == "galaxy" else 32.0


def pose_stays_within_frustum(
    pose: CameraPose,
    aspect: float,
    bounds_min: tuple[float, float, float],
    bounds_max: tuple[float, float, float],
    margin: float,
    *,
    ray_aligned_home_z: float | None = None,
) -> bool:
    """Check that the whole viewport stays inside the box across its depth."""
    return _poses_within_frustum([pose], aspect, bounds_min, bounds_max, margin, ray_aligned_home_z)


def _poses_within_frustum(
    poses: list[CameraPose], aspect: float, bounds_min, bounds_max, margin: float, ray_aligned_home_z: float | None,
    *, clip_front: bool = False,
) -> bool:
    # Keep the geometry in float64 when a candidate is close to the margin.
    eyes = np.asarray([pose.eye for pose in poses], dtype=np.float64)
    forward = np.asarray([pose.target for pose in poses]) - eyes
    right = np.cross(forward, [pose.up for pose in poses])
    forward_length = np.linalg.norm(forward, axis=1, keepdims=True)
    right_length = np.linalg.norm(right, axis=1, keepdims=True)
    if np.any(forward_length == 0.0) or np.any(right_length == 0.0):
        return False
    forward /= forward_length
    right /= right_length
    up = np.cross(right, forward)
    lens = np.array([default_camera_z(pose.fov_y_deg) for pose in poses])
    offsets = _CORNER_SIGNS * (aspect, 1.0) / lens[:, None, None]
    rays = forward[:, None] + offsets[:, :, :1] * right[:, None] + offsets[:, :, 1:] * up[:, None]
    z_planes = np.broadcast_to((bounds_min[2], bounds_max[2]), (len(poses), 2)).copy().astype(np.float64)
    if clip_front:
        z_planes[:, 1] = np.minimum(z_planes[:, 1], np.nextafter(eyes[:, 2], -np.inf))
    if np.any(rays[:, :, 2] >= 0.0) or np.any(z_planes[:, 1] >= eyes[:, 2]):
        return False
    # Axes are frame, depth plane, viewport corner, XY.
    distances = (z_planes[:, :, None] - eyes[:, None, 2:3]) / rays[:, None, :, 2]
    hits = eyes[:, None, None, :2] + distances[..., None] * rays[:, None, :, :2]
    lower = np.asarray(bounds_min[:2]) + margin
    upper = np.asarray(bounds_max[:2]) - margin
    if ray_aligned_home_z is not None:
        # Photo layers taper toward the home eye. The stored box gives the
        # widest extent, at the rear plane, so also check the narrower front.
        taper = (ray_aligned_home_z - z_planes) / (ray_aligned_home_z - bounds_min[2])
        lower = (lower - margin) * taper[:, :, None, None] + margin
        upper = (upper + margin) * taper[:, :, None, None] - margin
    # A ray's X/Y is affine in Z. At either plane the four extremes
    # bound the entire viewport, and convexity covers all intermediate slices.
    return bool(np.all((hits > lower) & (hits < upper)))


def build_safe_cinematic_path(
    num_frames: int = 300,
    fps: int = 30,
    fov_y_deg: float = 45.0,
    aspect: float = 1.5,
    dolly_fraction: float = 0.46,
    orbit_x_deg: float = 14.0,
    orbit_y_deg: float = 4.5,
    focus_xy: tuple[float, float] = (0.0, 0.0),
    roll_deg: float = 1.8,
    bounds_min: tuple[float, float, float] | None = None,
    bounds_max: tuple[float, float, float] | None = None,
    margin: float = 0.02,
    *,
    ray_aligned_bounds: bool = False,
) -> CameraPath:
    """Push in, sweep laterally at depth and return to the exact home pose."""
    return build_camera_template(
        "elliptical", num_frames=num_frames, fps=fps, fov_y_deg=fov_y_deg, aspect=aspect,
        dolly_fraction=dolly_fraction, orbit_x_deg=orbit_x_deg, orbit_y_deg=orbit_y_deg,
        focus_xy=focus_xy, roll_deg=roll_deg, bounds_min=bounds_min, bounds_max=bounds_max,
        margin=margin, ray_aligned_bounds=ray_aligned_bounds,
    )


def build_camera_template(
    template: str = "elliptical",
    *,
    num_frames: int = 300,
    fps: int = 30,
    fov_y_deg: float = 45.0,
    aspect: float = 1.5,
    dolly_fraction: float = 0.46,
    orbit_x_deg: float = 14.0,
    orbit_y_deg: float = 4.5,
    focus_xy: tuple[float, float] = (0.0, 0.0),
    focus_b_xy: tuple[float, float] | None = None,
    focus_points: tuple[tuple[float, float], ...] = (),
    focus_arc_bows: tuple[float, ...] = (),
    focus_aspect: float | None = None,
    roll_deg: float = 1.8,
    bounds_min: tuple[float, float, float] | None = None,
    bounds_max: tuple[float, float, float] | None = None,
    margin: float = 0.02,
    ray_aligned_bounds: bool = False,
    photo_aspect: float | None = None,
    sweep_deg: float | None = None,
    pullback_scale: float | None = None,
    framing_scale: float = 1.0,
) -> CameraPath:
    """Build a camera template, with a viewport-safe closed loop for cinematic moves."""
    if template == "cinematic":
        template = "elliptical"
    if template not in CAMERA_TEMPLATES:
        raise ValueError(f"Unknown camera template: {template!r}")
    if not 0.0 < framing_scale <= 1.0:
        raise ValueError("framing_scale must be in (0, 1]")
    if template in REVEAL_CAMERAS:
        # Scene-free callers can inspect the lens and the nominal envelope.
        # The scene pipeline supplies the actual occluding medium.
        return plan_reveal(
            None, num_frames=num_frames, fps=fps, fov_y_deg=fov_y_deg, aspect=aspect,
            photo_aspect=photo_aspect or aspect, framing_scale=framing_scale, dolly_fraction=dolly_fraction,
            orbit_deg=orbit_x_deg, focus_xy=focus_xy,
        ).path
    if template in CLOUD_CAMERAS:
        return build_cloud_drift_path(
            num_frames=num_frames, fps=fps, fov_y_deg=fov_y_deg, focus_xy=focus_xy,
            aspect=aspect, photo_aspect=photo_aspect or aspect, framing_scale=framing_scale,
            dolly_fraction=dolly_fraction, orbit_deg=orbit_x_deg,
        )
    if template == "starship_voyage":
        path = build_starship_voyage_path(
            num_frames=num_frames, fps=fps, fov_y_deg=fov_y_deg, focus_xy=focus_xy,
            sweep_deg=STARSHIP_SWEEP_DEG if sweep_deg is None else sweep_deg,
        )
        return _crop_camera_path(path, framing_scale)
    if template == "turntable":
        path = build_volume_turntable_path(
            num_frames=num_frames, fps=fps, fov_y_deg=fov_y_deg, focus_xy=focus_xy,
            sweep_deg=360.0 if sweep_deg is None else sweep_deg,
            pullback_scale=1.08 - dolly_fraction if pullback_scale is None else pullback_scale,
        )
        return _crop_camera_path(path, framing_scale)
    if template == "multi_focus":
        focus_points = resolve_focus_points(focus_points, focus_xy, focus_b_xy, aspect)
        if len(focus_points) == 2:
            # Keep the established A/B pacing for two-stop cruises.
            template = "dual_focus"
            focus_xy, focus_b_xy = focus_points
    return _build_safe_path(
        template, num_frames=num_frames, fps=fps, fov_y_deg=fov_y_deg, aspect=aspect,
        dolly_fraction=dolly_fraction, orbit_x_deg=orbit_x_deg, orbit_y_deg=orbit_y_deg,
        focus_xy=focus_xy, focus_b_xy=focus_b_xy, roll_deg=roll_deg, bounds_min=bounds_min,
        bounds_max=bounds_max, margin=margin, ray_aligned_bounds=ray_aligned_bounds,
        photo_aspect=photo_aspect, framing_scale=framing_scale, focus_points=focus_points,
        focus_aspect=focus_aspect, focus_arc_bows=focus_arc_bows,
    )


def build_cloud_drift_path(
    *, num_frames: int, fps: int, fov_y_deg: float, focus_xy: tuple[float, float],
    aspect: float, photo_aspect: float, framing_scale: float, dolly_fraction: float, orbit_deg: float,
    direction: tuple[float, float] = (1., 0.), focus_z: float = 0.,
) -> CameraPath:
    """Establish, approach, cross the selected rim and settle. Fixed lens, one way."""
    if num_frames < 2 or fps < 1 or not 0 <= dolly_fraction <= 1:
        raise ValueError("Cloud drift needs two frames, positive FPS and dolly in [0, 1]")
    if not all(math.isfinite(v) for v in (*focus_xy, *direction, focus_z, orbit_deg)):
        raise ValueError("Cloud drift focus and motion must be finite")
    home = default_camera_z(fov_y_deg)
    if home <= DRIFT_Z[1] or not (0 < aspect < math.inf and 0 < photo_aspect < math.inf and 0 < framing_scale <= 1):
        raise ValueError("Invalid cloud drift camera geometry")
    fov = fov_y_deg if framing_scale == 1 else _framing_fov(home, framing_scale)
    first = CameraPose((0., 0., home), (0., 0., 0.), fov_y_deg=fov)
    limit = 0.82 * (home - DRIFT_Z[1])
    reach = home * dolly_fraction
    if reach > 0.8 * limit:
        # Ease into the near-wall clearance instead of giving the top end
        # of the depth slider several identical camera paths.
        reach = limit - 0.2 * limit * math.exp(-(reach - 0.8 * limit) / (0.2 * limit))
    # Start on the exact observed ray. Move gently toward the subject before
    # traversing it. Rotation about the off-axis pivot preserves its framing.
    pivot = np.array([*(v * (1 - focus_z / home) for v in focus_xy), focus_z])
    approach = np.array([*(v * 1.52 / home for v in focus_xy), -1.]) * reach
    phase = np.linspace(0., 1., num_frames)
    # A deep take needs room to pass the foreground *during* the reveal.
    # Blend smoothly from the short approach to a sustained forward arc.
    # Keep the earlier trajectory unchanged for modest pushes.
    depth = _ease_between(dolly_fraction, 0.35, 0.55)
    approach_t = np.array([_ease_between(t, 0., 0.43) for t in phase])
    through_t = np.array([_ease_between(t, 0., 0.96) for t in phase])
    travel = approach_t + 0.60 * depth * (through_t - approach_t)
    cross = np.array([_ease_between(t, 0.235, 0.98) for t in phase])
    sweep = travel * (0.88 * cross - 0.32)
    sweep += depth * (0.08 * travel * cross - 0.16 * (approach_t - travel) * (1 - cross))
    angle = np.radians(np.clip(orbit_deg, -30., 30.)) * sweep
    # One global limit for the whole take. No per-frame clamps or lens pumping.
    extent = (1 - DRIFT_Z[0] / home) * (1.0 + 1e-6)
    half_w = max(photo_aspect, aspect * framing_scale) * extent
    low, high = (-half_w, -extent, DRIFT_Z[0]), (half_w, extent, DRIFT_Z[1])

    def candidate(scale: float) -> list[CameraPose]:
        eye = np.array(first.eye) + travel[:, None] * approach * (scale, scale, 1.)
        az, el = (angle * scale * v for v in direction)
        ca, sa, ce, se = np.cos(az), np.sin(az), np.cos(el), np.sin(el)
        right = np.column_stack((ca, np.zeros_like(ca), -sa))
        up = np.column_stack((-sa * se, ce, -ca * se))
        back = np.column_stack((sa * ce, se, ca * ce))
        x, y, z = np.split(eye - pivot, 3, axis=1)
        eye = pivot + x * right + y * up + z * back
        aim = eye - back * eye[:, 2:3] / back[:, 2:3]
        return [first, *(CameraPose(tuple(e), tuple(a), up=tuple(u), fov_y_deg=fov)
                         for e, a, u in zip(eye[1:], aim[1:], up[1:]))]

    poses = candidate(1.)
    if not _poses_within_frustum(poses, aspect, low, high, 0., home):
        lo, hi = 0., 1.
        poses = candidate(0.)
        for _ in range(14):
            scale = (lo + hi) / 2
            trial = candidate(scale)
            if _poses_within_frustum(trial, aspect, low, high, 0., home):
                lo, poses = scale, trial
            else:
                hi = scale
    return CameraPath(poses, fps)


def build_isolated_orbit_path(
    *, num_frames: int = 300, fps: int = 30, fov_y_deg: float = 45.0, aspect: float = 1.5,
    dolly_fraction: float = 0.20, orbit_deg: float = 22.0, focus_xy: tuple[float, float] = (0.0, 0.0),
    bounds_min: tuple[float, float, float] | None = None,
    bounds_max: tuple[float, float, float] | None = None, margin: float = 0.02,
    photo_aspect: float | None = None, framing_scale: float = 1.0, focus_z: float = 0.0,
) -> CameraPath:
    """Show an isolated photographic subject along a closed, front-facing orbital arc."""
    if not math.isfinite(orbit_deg) or not 0 <= dolly_fraction <= 1 or not 0 < framing_scale <= 1:
        raise ValueError("invalid isolated orbit angle, dolly or framing scale")
    return _build_safe_path(
        "isolated_orbit", num_frames=num_frames, fps=fps, fov_y_deg=fov_y_deg, aspect=aspect,
        dolly_fraction=min(dolly_fraction, 0.22), orbit_x_deg=min(abs(orbit_deg), 26.0),
        orbit_y_deg=9.0, focus_xy=focus_xy, focus_b_xy=None, roll_deg=0.0, bounds_min=bounds_min,
        bounds_max=bounds_max, margin=margin, ray_aligned_bounds=True, photo_aspect=photo_aspect,
        framing_scale=framing_scale, focus_z=focus_z,
    )


def _build_safe_path(
    template: str, *, num_frames: int, fps: int, fov_y_deg: float, aspect: float,
    dolly_fraction: float, orbit_x_deg: float, orbit_y_deg: float,
    focus_xy: tuple[float, float], focus_b_xy: tuple[float, float] | None, roll_deg: float,
    bounds_min: tuple[float, float, float] | None, bounds_max: tuple[float, float, float] | None,
    margin: float, ray_aligned_bounds: bool, photo_aspect: float | None, framing_scale: float,
    focus_z: float = 0.0, focus_points: tuple[tuple[float, float], ...] = (),
    focus_aspect: float | None = None,
    focus_arc_bows: tuple[float, ...] = (),
) -> CameraPath:
    camera_z = default_camera_z(fov_y_deg)
    home_fov = fov_y_deg if framing_scale == 1.0 else _framing_fov(camera_z, framing_scale)
    if num_frames < 2 or fps < 1:
        raise ValueError("num_frames must be at least 2 and fps must be positive")
    if not 0.0 <= dolly_fraction <= 0.6:
        raise ValueError("dolly_fraction must be in [0, 0.6]")
    if not 0.0 < aspect < math.inf or not 0.0 <= margin < math.inf:
        raise ValueError("aspect must be positive and margin nonnegative, both finite")
    if len(focus_xy) != 2 or not all(
        math.isfinite(value) for value in (*focus_xy, orbit_x_deg, orbit_y_deg, roll_deg)
    ):
        raise ValueError("focus_xy must contain two finite coordinates and angles must be finite")
    if template == "dual_focus":
        if focus_b_xy is None:
            focus_b_xy = (-focus_xy[0], -focus_xy[1]) if any(focus_xy) else (0.4 * aspect, 0.0)
        if len(focus_b_xy) != 2 or not all(math.isfinite(value) for value in focus_b_xy):
            raise ValueError("focus_b_xy must contain two finite coordinates")
        focus_points = (focus_xy, focus_b_xy)

    if bounds_min is None and bounds_max is None:
        # The nominal photograph fills the home viewport at Z=0. Use the same
        # 6.5% overscan as the volume builder so even home can clear a margin.
        bounds_min = (-1.065 * aspect, -1.065, 0.0)
        bounds_max = (1.065 * aspect, 1.065, 0.0)
    elif bounds_min is None or bounds_max is None:
        raise ValueError("bounds_min and bounds_max must be supplied together")
    if (
        len(bounds_min) != 3 or len(bounds_max) != 3
        or not all(math.isfinite(value) for value in (*bounds_min, *bounds_max))
        or any(low >= high for low, high in zip(bounds_min[:2], bounds_max[:2]))
        or bounds_min[2] > bounds_max[2]
    ):
        raise ValueError("bounds must describe a finite X/Y rectangle and ordered Z planes")

    # The crop changes the lens cone. The source photo's reference eye and
    # depth-dependent bounds are still defined by the reconstruction FOV.
    home = CameraPose((0.0, 0.0, camera_z), (0.0, 0.0, 0.0), fov_y_deg=home_fov)
    photo_bounds = None
    if photo_aspect is not None:
        if not ray_aligned_bounds or not 0.0 < photo_aspect < math.inf:
            raise ValueError("photo_aspect must be finite and positive with ray_aligned_bounds enabled")
        # HD layers extend past the source pixels with clamped texture edges.
        # Limit travel to the source footprint, allowing for output aspect rounding.
        extent = (1.0 - bounds_min[2] / camera_z) * (1.0 + 1e-7)
        extent_x = extent * max(aspect * framing_scale, photo_aspect)
        photo_bounds = ((-extent_x, -extent, bounds_min[2]), (extent_x, extent, bounds_max[2]))

    def is_safe(poses: list[CameraPose]) -> bool:
        return _poses_within_frustum(
            poses, aspect, bounds_min, bounds_max, margin, camera_z if ray_aligned_bounds else None,
        ) and (photo_bounds is None or _poses_within_frustum(poses, aspect, *photo_bounds, 0.0, camera_z))

    if not is_safe([home]):
        raise ValueError("the exact home viewport must clear the volume bounds and margin")

    # Preserve stand-off from the front slice even at the strongest push-in.
    depth = min(dolly_fraction, 0.28) if template == "breathe" else dolly_fraction
    travel_z = min(camera_z * depth, 0.9 * (camera_z - bounds_max[2]))
    isolated = template == "isolated_orbit"
    if isolated:
        # The nearest relief, including the raised galactic bulge, sets the zoom budget.
        travel_z = depth * (camera_z - max(0.0, bounds_max[2]))
    yaw, pitch, roll = map(math.radians, (orbit_x_deg, orbit_y_deg, roll_deg))
    if isolated and not (math.isfinite(focus_z) and focus_z < camera_z):
        raise ValueError("orbit focus must lie in front of the home camera")
    last = num_frames - 1
    arc = None
    if template in ("dual_focus", "multi_focus"):
        arc = _focus_arc(focus_points, focus_aspect if focus_aspect is not None else photo_aspect or aspect,
                         focus_arc_bows)
    phases = []
    for i in range(1, last):
        t = i / last
        if arc is not None:
            phases.append(_focus_cruise_phase(t, arc, len(focus_points)))
        else:
            phases.append(_template_phase(template, t, focus_xy))

    def candidate(scale: float, *, narrower_lens: bool = False, full_pitch: bool = False,
                  lens_reduction: float = 0.14) -> list[CameraPose]:
        poses = [home]
        for travel, aim_xy, arc_x, arc_y, bank in phases:
            lateral = travel * scale
            if isolated:
                # Rotate the whole home camera about the actual relief point. Scaling
                # the eye-to-pivot vector preserves its off-axis screen position.
                az = yaw * lateral * arc_x
                el = pitch * (travel if full_pitch else lateral) * arc_y
                pivot_scale = 1.0 - focus_z / camera_z
                px, py = (v * pivot_scale for v in aim_xy)
                dz = camera_z - focus_z
                cy, sy = math.cos(az), math.sin(az)
                cp, sp = math.cos(el), math.sin(el)
                forward = (sy * cp, sp, cy * cp)
                right = (cy, 0.0, -sy)
                up = (-sy * sp, cp, -cy * sp)
                # A small lens adjustment buys clearance at the far corners of
                # wide photos. Scale the off-axis offsets to keep the pivot locked.
                lens = 1.0 - 0.085 * travel if narrower_lens else 1.0
                fov = _framing_fov(camera_z, framing_scale * lens) if narrower_lens else home_fov
                radius_scale = 1.0 - travel_z * travel / dz
                eye = tuple(p + radius_scale * (dz * f - lens * (px * r + py * u))
                            for p, f, r, u in zip((px, py, focus_z), forward, right, up))
                target = tuple(e - dz * f for e, f in zip(eye, forward))
                poses.append(CameraPose(eye, target, up=up, fov_y_deg=fov))
                continue
            focus_x, focus_y = (coordinate * lateral for coordinate in aim_xy)
            # At closest approach, follow the photographed line of sight to the
            # focus so its filaments stay aligned through the volume depth.
            home_xz = math.hypot(camera_z, focus_x)
            home_radius = math.hypot(home_xz, focus_y)
            fov = home_fov
            if narrower_lens:
                # Reserve room for the sweep at the rear of deep scenes.
                fov = _framing_fov(camera_z, framing_scale * (1.0 - lens_reduction * travel))
            pose = _volume_orbit_pose(
                home_radius * (1.0 - travel_z / camera_z * travel),
                math.atan2(-focus_x, camera_z) + yaw * lateral * arc_x,
                math.atan2(-focus_y, home_xz) + pitch * lateral * arc_y,
                roll * lateral * bank, fov,
                focus_xy=(focus_x, focus_y),
            )
            poses.append(pose)
        poses.append(home)
        return poses

    poses = candidate(1.0)
    if is_safe(poses):
        return CameraPath(poses, fps)
    poses = candidate(1.0, narrower_lens=True)
    if is_safe(poses):
        return CameraPath(poses, fps)

    def largest_safe_path(make_poses):
        safe_poses = make_poses(0.0)
        if not is_safe(safe_poses):
            return None
        low, high = 0.0, 1.0
        for _ in range(24):
            scale = (low + high) / 2.0
            trial = make_poses(scale)
            if is_safe(trial):
                low, safe_poses = scale, trial
            else:
                high = scale
        return safe_poses

    if arc is not None and focus_arc_bows:
        # Preserve the drawn aim points. Find one smooth lens envelope for the
        # entire cruise before resorting to XY limiting at unreachable edges.
        poses = largest_safe_path(lambda scale: candidate(
            1.0, narrower_lens=True, lens_reduction=0.99 - 0.85 * scale,
        ))
        if poses is not None:
            return CameraPath(poses, fps)
    # Preserve the pitch arc when only the horizontal sweep needs limiting.
    full_pitch = isolated and is_safe(candidate(0.0, narrower_lens=True, full_pitch=True))
    poses = largest_safe_path(lambda scale: candidate(scale, narrower_lens=True, full_pitch=full_pitch))
    return CameraPath(poses or [home] * num_frames, fps)


def _framing_fov(camera_z: float, scale: float) -> float:
    return math.degrees(2.0 * math.atan(scale / camera_z))


def _crop_camera_path(path: CameraPath, scale: float) -> CameraPath:
    if scale == 1.0:
        return path
    return CameraPath([
        replace(pose, fov_y_deg=_framing_fov(default_camera_z(pose.fov_y_deg), scale))
        for pose in path.poses
    ], path.fps)


def _ease_between(t: float, start: float, end: float) -> float:
    return _quintic_ease(max(0.0, min(1.0, (t - start) / (end - start))))


def _dwell_sway(t: float, start: float, end: float) -> float:
    if not start < t < end:
        return 0.0
    phase = math.pi * (t - start) / (end - start)
    # A full left-right cycle with zero velocity at both boundaries.
    return math.sin(phase)**2 * math.sin(2.0 * phase)


def resolve_focus_points(points, primary, secondary, aspect) -> tuple[tuple[float, float], ...]:
    """Fill an incomplete itinerary with separated scene foci in nominal-plane coordinates."""
    if len(points) > 6 or any(len(p) != 2 or not all(map(math.isfinite, p)) for p in points):
        raise ValueError("巡航最多支持 6 个兴趣点，每个点须有两个有限坐标")
    if len(points) >= 2:
        return tuple(points)
    first = points[0] if points else primary
    candidates = [p for p in (primary, secondary) if p is not None]
    second = max(candidates, key=lambda p: math.dist(first, p))
    if first == second:
        second = (-math.copysign(0.4 * aspect, first[0]), -first[1])
    return first, second


def validate_focus_bows(bows) -> None:
    if any(not -MAX_FOCUS_BOW <= bow <= MAX_FOCUS_BOW for bow in bows):
        raise ValueError("焦点弧度须在 [-0.65, 0.65] 范围内")


def default_focus_bows(points) -> np.ndarray:
    """Signed midpoint displacement as a fraction of the chord length."""
    knots = np.asarray(points)
    centers = (knots[:-1] + knots[1:]) / 2
    offsets = np.diff(knots, axis=0)[:, ::-1] * (-0.40, 0.40)
    return np.where(np.sum(offsets * centers, axis=1) > 0, -0.20, 0.20)


def _focus_arc(points, aspect: float, focus_arc_bows: tuple[float, ...]) -> BPoly:
    """Interpolate nominal-plane foci inside the source photo's rectangle."""
    if not math.isfinite(aspect) or aspect <= 0:
        raise ValueError("focus aspect must be finite and positive")
    bounds = np.array([aspect, 1.0])
    knots = np.clip(points, -bounds, bounds)
    chords = np.diff(knots, axis=0)
    centers = (knots[:-1] + knots[1:]) / 2
    # A quadratic's apex rises half as far as its control point. Limit the
    # handle along its normal so the entire Bezier hull stays in the photo.
    validate_focus_bows(focus_arc_bows)
    bows = default_focus_bows(knots)
    bows[:len(focus_arc_bows)] = focus_arc_bows[:len(chords)]
    offsets = chords[:, ::-1] * (-2, 2) * bows[:, None]
    room = bounds - np.sign(offsets) * centers
    ratios = np.divide(room, abs(offsets), out=np.ones_like(room), where=offsets != 0)
    controls = centers + offsets * np.minimum(1, ratios.min(axis=1, keepdims=True))
    if len(knots) == 2:
        return BPoly(np.array([knots[0], controls[0], knots[1]])[:, None], [0, 1])

    # Retain each quadratic's position, tangent and curvature at mid-leg.
    # At a shared focus use one tangent and zero acceleration on both sides.
    # On each half-leg the two quintic handles at the focus lie at v/10
    # and v/5, so limiting v keeps those handles inside the same rectangle.
    departure = 2 * (controls - knots[:-1])
    arrival = 2 * (knots[1:] - controls)
    tangent = (arrival[:-1] + departure[1:]) / 2
    lengths = np.linalg.norm(chords, axis=1)
    limit = np.minimum(lengths[:-1], lengths[1:])
    speed = np.linalg.norm(tangent, axis=1)
    tangent *= np.divide(limit, speed, out=np.ones_like(speed), where=speed > limit)[:, None]
    clearance = 5 * (bounds - abs(knots[1:-1]))
    tangent = np.clip(tangent, -clearance, clearance)
    curvature = 2 * (knots[1:] - 2 * controls + knots[:-1])
    derivatives = [[knots[0], departure[0], curvature[0]]]
    for i, chord in enumerate(chords):
        derivatives.append([(centers[i] + controls[i]) / 2, chord, curvature[i]])
        if i < len(tangent):
            derivatives.append([knots[i+1], tangent[i], (0.0, 0.0)])
    derivatives.append([knots[-1], arrival[-1], curvature[-1]])
    return BPoly.from_derivatives(np.arange(len(derivatives)) / 2, derivatives)


def sample_focus_arc(points, samples_per_leg: int = 24, *, aspect: float = 1.5,
                     focus_arc_bows: tuple[float, ...] = ()) -> np.ndarray:
    """Sample the same focus-plane spline used by the camera, including each stop."""
    if len(points) < 2 or samples_per_leg < 1:
        raise ValueError("at least two foci and one sample interval per leg are required")
    legs = len(points) - 1
    return _focus_arc(points, aspect, focus_arc_bows)(np.linspace(0, legs, legs * samples_per_leg + 1))


def _focus_cruise_phase(t: float, arc: BPoly, count: int):
    phase = t * (2 * count + 1)
    travel = _ease_between(min(t, 1 - t) * (2 * count + 1), 0, 1)
    # Overlap the long, gentle tails across each hold. Their sum continues
    # forward through the focus even while the faster transfer eases out.
    distance = 0.0
    for i in range(count - 1):
        local = phase - 2 * i
        distance += 0.82 * _ease_between(local, 2, 3) + 0.18 * _ease_between(local, 1, 4)
    return travel, arc(distance), 0.0, 0.0, 0.0


def _template_phase(
    template: str, t: float, focus_xy: tuple[float, float],
) -> tuple[float, tuple[float, float], float, float, float]:
    if template == "isolated_orbit":
        travel = _ease_between(min(t, 1.0 - t), 0.0, 0.25)
        # Move over the top half of an ellipse between the two showcase holds.
        phase = math.pi * _ease_between(t, 0.30, 0.70)
        return travel, focus_xy, -math.cos(phase), math.sin(phase), 0.0
    ramp = {"elliptical": 0.24, "push_in": 0.32, "s_glide": 0.24, "breathe": 0.30}
    travel = _ease_between(min(t, 1.0 - t), 0.0, ramp[template])
    if template == "elliptical":
        phase = math.tau * t
        # Decelerate the entire ellipse at the lateral extrema, including Y.
        angle = phase + 0.38 * math.sin(2.0 * phase)
        sway = _dwell_sway(t, 0.17, 0.33) + _dwell_sway(t, 0.67, 0.83)
        return travel, focus_xy, -math.sin(angle) + 0.04 * sway, -math.cos(angle), 1.0
    if template == "push_in":
        return travel, focus_xy, 0.16 * (_ease_between(t, 0.32, 0.68) - 0.5), 0.0, 0.35
    if template == "s_glide":
        sweep = 1.8 * _ease_between(t, 0.34, 0.66) + 0.2 * _ease_between(t, 0.20, 0.80) - 1
        return travel, focus_xy, sweep, sweep - 0.62 * math.sin(math.pi * sweep), sweep
    sweep = 1.8 * _ease_between(t, 0.38, 0.62) + 0.2 * _ease_between(t, 0.26, 0.74) - 1
    return travel, focus_xy, 0.65 * sweep, 0.0, 0.2 * sweep


def estimate_salient_focus(starless: np.ndarray, *, aspect: float | None = None) -> tuple[float, float]:
    """Find a prominent nebula structure and project it onto the nominal Z=0 plane."""
    score, x, y = _focus_salience(starless, aspect)
    row, col = np.unravel_index(np.argmax(score), score.shape)
    if score[row, col] <= 1e-6:
        return (0.0, 0.0)
    return (float(x[col]), float(y[row]))


def estimate_luminous_focus(starless: np.ndarray) -> tuple[float, float]:
    """Centroid of the dominant diffuse object, robust to compact bright knots."""
    h, w = starless.shape[:2]
    scale = min(1.0, 320 / max(h, w))
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    small = cv2.resize(starless, size, interpolation=cv2.INTER_AREA)
    luma = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    glow = cv2.GaussianBlur(luma, (0, 0), max(1.0, 0.024 * min(size)))
    sky, peak = np.percentile(glow, (40, 99.7))
    if peak - sky < 1e-5:
        return 0.0, 0.0
    weights = np.clip((glow - sky) / (peak - sky) - 0.12, 0.0, 1.0)
    _, labels = cv2.connectedComponents((weights > 0).astype(np.uint8))
    masses = np.bincount(labels.ravel(), weights=weights.ravel())
    moments = cv2.moments(weights * (labels == masses.argmax()))
    x = (moments["m10"] / moments["m00"] + 0.5) / size[0]
    y = (moments["m01"] / moments["m00"] + 0.5) / size[1]
    return float((2 * x - 1) * w / h), float(1 - 2 * y)


def estimate_secondary_focus(
    starless: np.ndarray,
    primary_focus: tuple[float, float],
    *,
    aspect: float | None = None,
    min_separation: float = 0.35,
) -> tuple[float, float]:
    """Find the strongest safe feature outside a circular zone around Focus A."""
    fx, fy = primary_focus
    if not all(math.isfinite(v) for v in (fx, fy, min_separation)) or min_separation < 0.0:
        raise ValueError("primary_focus and min_separation must be finite, with nonnegative separation")
    score, x, y = _focus_salience(starless, aspect)
    separation = np.hypot(x[None, :] - fx, y[:, None] - fy)
    score[(separation < min_separation) | (separation == 0.0)] = 0.0
    row, col = np.unravel_index(np.argmax(score), score.shape)
    if score[row, col] > 1e-6:
        return (float(x[col]), float(y[row]))

    # Even a featureless photo (or a coarse salience grid) gets a safe second point.
    image_aspect = starless.shape[1] / starless.shape[0] if aspect is None else aspect
    fallback = (-math.copysign(_FOCUS_LIMIT * image_aspect, fx), -math.copysign(_FOCUS_LIMIT, fy))
    if math.dist(primary_focus, fallback) < min_separation:
        raise ValueError("min_separation exceeds the available safe focus area")
    return fallback


def _focus_salience(
    starless: np.ndarray, aspect: float | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if starless.ndim != 3 or starless.shape[2] != 3 or min(starless.shape[:2]) == 0:
        raise ValueError("starless must be a nonempty (H, W, 3) image")
    height, width = starless.shape[:2]
    aspect = width / height if aspect is None else aspect
    if not math.isfinite(aspect) or aspect <= 0.0:
        raise ValueError("aspect must be finite and positive")

    scale = min(1.0, 384 / max(height, width))
    width, height = max(1, round(width * scale)), max(1, round(height * scale))
    rgb = np.asarray(starless, dtype=np.float32)
    if starless.dtype == np.uint8:
        rgb /= 255.0
    rgb = cv2.resize(rgb, (width, height), interpolation=cv2.INTER_AREA)
    short_edge = min(width, height)
    ridge_scale = max(0.8, 0.008 * short_edge)
    fine = cv2.GaussianBlur(rgb, (0, 0), ridge_scale)
    luma, a, b = cv2.split(cv2.cvtColor(np.clip(fine, 0.0, 1.0), cv2.COLOR_RGB2LAB))
    luma *= 0.01
    local_scale = max(2.0, 0.045 * short_edge)
    surround = cv2.GaussianBlur(luma, (0, 0), local_scale)
    dx = cv2.Sobel(luma, cv2.CV_32F, 1, 0, scale=ridge_scale / 8)
    dy = cv2.Sobel(luma, cv2.CV_32F, 0, 1, scale=ridge_scale / 8)
    ridge = np.hypot(dx, dy) + 0.65 * np.maximum(luma - surround, 0.0)
    ridge = cv2.GaussianBlur(ridge, (0, 0), max(1.0, 0.018 * short_edge))

    chroma = np.hypot(a, b)
    mean_a = cv2.GaussianBlur(a, (0, 0), local_scale)
    mean_b = cv2.GaussianBlur(b, (0, 0), local_scale)
    chroma_var = cv2.GaussianBlur(chroma**2, (0, 0), local_scale) - mean_a**2 - mean_b**2
    color_contrast = np.sqrt(np.maximum(chroma_var, 0.0))
    color = (chroma / (chroma + 18.0)) * (color_contrast / (color_contrast + 8.0))
    # Use measured brightness at the focus itself, so pooled edges cannot
    # pull the focus onto the dark side of a ridge.
    dark, bright = np.percentile(luma, (35, 90))
    glow = np.clip((luma - dark) / max(bright - dark, 0.035), 0.0, 1.0)
    # A narrow colorful filament can occupy only a few percent of the image.
    colorful = np.clip((np.percentile(chroma, 99) - 3.0) / 17.0, 0.0, 1.0)
    salience = ridge * (0.20 + luma) * (0.25 + 0.75 * glow)
    salience += colorful * color * glow**2 * luma

    x = (np.arange(width) + 0.5) * (2.0 / width) - 1.0
    y = 1.0 - (np.arange(height) + 0.5) * (2.0 / height)
    center = np.exp(-0.5 * (x[None, :] ** 2 + y[:, None] ** 2) / 0.65**2)
    # Search the steerable area directly so we never pick a feature and then
    # move the focus onto a different pixel by clipping its coordinates.
    score = salience * center * (np.abs(y[:, None]) <= _FOCUS_LIMIT) * (np.abs(x[None, :]) <= _FOCUS_LIMIT)
    return score, x * aspect, y


def build_nasa_flythrough_path(
    num_frames: int = 180,
    fps: int = 30,
    fov_y_deg: float = 45.0,
    dolly_fraction: float = 0.52,
    focus_offset: tuple[float, float] = (0.08, -0.04),
    arc_x: float = 0.09,
    arc_y: float = 0.04,
    roll_deg: float = 2.5,
) -> CameraPath:
    """Fly toward a single focus, coast at maximum depth, and retrace to home."""
    if num_frames < 2:
        raise ValueError("num_frames must be at least 2")
    if not 0.0 <= dolly_fraction < 1.0:
        raise ValueError("dolly_fraction must be in [0, 1)")
    if not all(math.isfinite(value) for value in (*focus_offset, arc_x, arc_y, roll_deg)):
        raise ValueError("focus, arc, and roll must be finite")

    camera_z = default_camera_z(fov_y_deg)
    home = CameraPose(eye=(0.0, 0.0, camera_z), target=(0.0, 0.0, 0.0), fov_y_deg=fov_y_deg)
    poses = [home]
    for index in range(1, num_frames - 1):
        # A quintic ease approaches zero velocity before reversing at midpoint.
        t = min(index, num_frames - 1 - index) / ((num_frames - 1) // 2)
        travel = t**3 * (10.0 + t * (-15.0 + 6.0 * t))
        eye = (arc_x * travel, arc_y * travel**2, camera_z * (1.0 - dolly_fraction * travel))
        target = (focus_offset[0] * travel, focus_offset[1] * travel, 0.0)
        roll = math.radians(roll_deg) * travel
        view = look_at(eye, target)
        rolled_up = view[0, :3] * math.sin(roll) + view[1, :3] * math.cos(roll)
        poses.append(CameraPose(
            eye=eye,
            target=target,
            up=(float(rolled_up[0]), float(rolled_up[1]), float(rolled_up[2])),
            fov_y_deg=fov_y_deg,
        ))
    poses.append(home)
    return CameraPath(poses, fps)


def build_volume_orbit_path(
    num_frames: int = 180,
    fps: int = 30,
    fov_y_deg: float = 45.0,
    dolly_fraction: float = 0.72,
    orbit_x_deg: float = 18.0,
    orbit_y_deg: float = 6.0,
    roll_deg: float = 2.0,
) -> CameraPath:
    """Dolly along an oblique arc around the nebula center and retrace it."""
    if num_frames < 2:
        raise ValueError("num_frames must be at least 2")
    if not 0.0 <= dolly_fraction < 1.0:
        raise ValueError("dolly_fraction must be in [0, 1)")
    if not all(math.isfinite(angle) for angle in (orbit_x_deg, orbit_y_deg, roll_deg)):
        raise ValueError("Orbit and roll angles must be finite")

    camera_z = default_camera_z(fov_y_deg)
    target = (0.0, 0.0, 0.0)
    home = CameraPose(eye=(0.0, 0.0, camera_z), target=target, fov_y_deg=fov_y_deg)
    outbound = [home]
    halfway = (num_frames - 1) // 2
    for index in range(1, halfway + 1):
        t = index / halfway
        travel = t**3 * (10.0 + t * (-15.0 + 6.0 * t))
        yaw = math.radians(orbit_x_deg) * travel
        pitch = math.radians(orbit_y_deg) * travel
        radius = camera_z * (1.0 - dolly_fraction * travel)
        roll = math.radians(roll_deg) * travel
        outbound.append(_volume_orbit_pose(radius, yaw, pitch, roll, fov_y_deg))
    mirrored = outbound if num_frames % 2 == 0 else outbound[:-1]
    return CameraPath(outbound + mirrored[::-1], fps)


def build_interstellar_flythrough_path(
    num_frames: int = 360,
    fps: int = 30,
    fov_y_deg: float = 45.0,
    penetration_fraction: float = 0.46,
    lateral_arc: float = 0.52,
    vertical_arc: float = 0.16,
    look_yaw_deg: float = 55.0,
    roll_deg: float = 4.5,
    focus_xy: tuple[float, float] = (0.0, 0.0),
) -> CameraPath:
    """Glide into the nebula, sweep across it with a bank, and return home."""
    if num_frames < 2:
        raise ValueError("num_frames must be at least 2")
    if not 0.0 <= penetration_fraction <= 1.0:
        raise ValueError("penetration_fraction must be in [0, 1]")
    focus_x, focus_y = focus_xy
    if not all(math.isfinite(value) for value in (lateral_arc, vertical_arc, look_yaw_deg, roll_deg, focus_x, focus_y)):
        raise ValueError("Arc, look and focus parameters must be finite")

    camera_z = default_camera_z(fov_y_deg)
    home = CameraPose((0.0, 0.0, camera_z), (0.0, 0.0, 0.0), fov_y_deg=fov_y_deg)
    poses = [home]
    # Measure penetration from home toward a point just behind the cloud center.
    travel_z = penetration_fraction * (camera_z + min(0.65, 0.27 * camera_z))
    # Keep the aim ahead of the camera when high penetration crosses the focus plane.
    look_ahead = max(0.0, 0.30 - (camera_z - travel_z))
    for index in range(1, num_frames - 1):
        t = index / (num_frames - 1)
        dive = _quintic_ease(min(t, 1.0 - t) / 0.50)
        sweep = math.sin(math.tau * t)
        center_x, center_y = focus_x * dive, focus_y * dive
        arc_x = lateral_arc * dive * (0.78 * sweep + 0.38 * dive)
        arc_y = -vertical_arc * dive * math.cos(math.tau * t)
        eye_z = camera_z - travel_z * dive
        # Near the midpoint, approach along the home ray to the focus. This
        # keeps its photographed ridges aligned through the volume depth.
        alignment = dive**10
        focus_scale = 1.0 - alignment * eye_z / camera_z
        eye = (
            center_x * focus_scale + arc_x * (1.0 - alignment),
            center_y * focus_scale + arc_y * (1.0 - alignment),
            eye_z,
        )
        # Sweep to either side of the focus and face it at closest approach.
        yaw = math.radians(look_yaw_deg) * dive * sweep
        side_offset = eye[0] - center_x
        aim_z = -look_ahead * dive - eye[2]
        target = (
            eye[0] - side_offset * math.cos(yaw) + aim_z * math.sin(yaw),
            center_y,
            eye[2] + side_offset * math.sin(yaw) + aim_z * math.cos(yaw),
        )
        bank = math.radians(roll_deg) * dive * math.cos(math.tau * t)
        view = look_at(eye, target)
        up = view[0, :3] * math.sin(bank) + view[1, :3] * math.cos(bank)
        poses.append(CameraPose(eye, target, tuple(map(float, up)), fov_y_deg))
    poses.append(home)
    return CameraPath(poses, fps)


def build_starship_voyage_path(
    num_frames: int = 360,
    fps: int = 30,
    fov_y_deg: float = 45.0,
    focus_xy: tuple[float, float] = (0.0, 0.0),
    sweep_deg: float = STARSHIP_SWEEP_DEG,
    approach_z: float | None = None,
    orbit_radius: float | None = None,
    elevation_deg: float = 9.0,
    penetration_depth: float = 0.0,
) -> CameraPath:
    """Dive toward the subject, graze one flank, and coast past the core."""
    if num_frames < 2 or fps < 1:
        raise ValueError("At least two frames and positive FPS are required")
    home_z = default_camera_z(fov_y_deg)
    approach_z = 2.85 * home_z if approach_z is None else approach_z
    orbit_radius = 0.50 * home_z if orbit_radius is None else orbit_radius
    if len(focus_xy) != 2 or not all(map(math.isfinite, (*focus_xy, approach_z, orbit_radius, elevation_deg))):
        raise ValueError("Focus, distances, and elevation must be finite")
    if not STARSHIP_ORBIT_RANGE[0] <= sweep_deg <= STARSHIP_ORBIT_RANGE[1]:
        raise ValueError("Starship sweep must be in [15, 60] degrees")
    if not 0.0 < orbit_radius < approach_z or abs(elevation_deg) >= 65.0:
        raise ValueError("Orbit radius must be below the approach distance and elevation within (-65, 65)")
    if not 0.0 <= penetration_depth < orbit_radius:
        raise ValueError("Penetration depth must be nonnegative and below the orbit radius")

    entry, exit = STARSHIP_APPROACH_END, STARSHIP_ORBIT_END
    turn_in, turn_out = 0.06, 1.0 - exit
    elevation = math.radians(elevation_deg)

    def ease(t: float) -> float:
        return _quintic_ease(min(1.0, max(0.0, t)))

    def turn_ramp(t: float) -> float:
        # Integrate quintic angular speed so the eye keeps moving through both cuts.
        return t**4 * (2.5 + t * (-3.0 + t))

    turn_start = entry - turn_in / 2.0
    entry_offset = turn_in * turn_ramp(0.5)
    angular_speed = math.radians(sweep_deg) / (exit - entry - entry_offset)
    yaw_bias = min(0.0, math.radians(60.0 - sweep_deg) - 0.5 * angular_speed * turn_out)
    launch_fov, dive_fov, peak_fov, coast_fov = (
        min(74.999, max(20.001, scale * fov_y_deg)) for scale in (0.94, 1.10, 1.12, 1.04)
    )
    middle = (entry + exit) / 2.0
    poses = []
    for index in range(num_frames):
        t = index / (num_frames - 1)
        approach = ease(t / entry)
        orbit = ease((t - entry) / (exit - entry))
        coast = ease((t - exit) / (1.0 - exit))
        graze = math.sin(math.pi * orbit) if 0.0 < orbit < 1.0 else 0.0
        bank = 2.0 * graze * math.cos(math.pi * orbit)
        radius = approach_z + (orbit_radius - approach_z) * approach + 0.35 * orbit_radius * coast
        if t < turn_start + turn_in:
            q = max(0.0, (t - turn_start) / turn_in)
            yaw = angular_speed * (turn_in * turn_ramp(q) - entry_offset)
            yaw -= math.radians(2.8) * (1.0 - approach)
        elif t <= exit:
            yaw = angular_speed * (t - entry - entry_offset)
        else:
            q = min(1.0, (t - exit) / turn_out)
            yaw = math.radians(sweep_deg) + angular_speed * turn_out * (q - turn_ramp(q))
        pitch = elevation * (0.12 * (1.0 - approach) + 0.72 * approach
                             + 0.28 * graze - 0.12 * coast)
        fov = (launch_fov + (dive_fov - launch_fov) * approach + (peak_fov - dive_fov) * graze
               + (coast_fov - dive_fov) * ease((t - middle) / (1.0 - middle)))
        target_xy = (focus_xy[0] + 0.14 * graze, focus_xy[1] + 0.06 * bank)
        pose = _volume_orbit_pose(radius, yaw + yaw_bias, pitch, math.radians(4.5) * bank, fov, focus_xy=target_xy)
        if penetration_depth:
            # Carry the whole orbit backward through the veil after grazing the flank.
            descent = _ease_between(t, middle, exit)
            z = -penetration_depth * (descent - coast)
            pose = replace(pose, eye=(*pose.eye[:2], pose.eye[2] + z), target=(*target_xy, z))
        poses.append(pose)
    return CameraPath(poses, fps)


def build_nebula_canyon_path(
    num_frames: int = 360,
    fps: int = 30,
    fov_y_deg: float = 45.0,
    focus_xy: tuple[float, float] = (0.0, 0.0),
    sweep_deg: float = 26.0,
    *,
    aspect: float = 1.5,
) -> CameraPath:
    """Start on the original photo rays, dive inward and sweep along the canyon wall."""
    if num_frames < 2 or fps < 1:
        raise ValueError("At least two frames and positive FPS are required")
    if len(focus_xy) != 2 or not all(map(math.isfinite, (*focus_xy, sweep_deg))) or not 0.0 < aspect < math.inf:
        raise ValueError("Focus and sweep must be finite, and aspect must be positive and finite")
    home_z = default_camera_z(fov_y_deg)
    entry, exit = 0.40, 0.85
    # Shared velocities and accelerations keep the dive continuous at each cut.
    distance = BPoly.from_derivatives(
        (0.0, entry, exit, 1.0), ((1.0, -0.06, -2.0), (0.55, -0.24, 1.15),
                                  (0.505, -0.075, -0.12), (0.495, 0.0, 0.0)),
    )
    lateral = min(1.0, aspect / 1.25)
    if not 0 <= sweep_deg <= STARSHIP_ORBIT_RANGE[1]:
        raise ValueError("Canyon sweep must be between 0 and 60 degrees")
    start_yaw = -math.radians(sweep_deg) / 2.0
    # Let the camera pivot around the back sheet for the part of a wide
    # sweep that would otherwise pan beyond the photograph.
    pan_share = min(1.0, 28.0 * lateral / sweep_deg) if sweep_deg else 1.0
    focus_x = float(np.clip(focus_xy[0], -0.5 * aspect, 0.5 * aspect))
    focus_y = min(0.52, max(-0.52, focus_xy[1]))
    base_z, relief = _LAYER_DEPTHS[0], _RELIEF_AMPLITUDES[0]
    half_height = 1.0 - (base_z - relief) / home_z
    low = (-aspect * half_height, -half_height, base_z - relief)
    high = (aspect * half_height, half_height, base_z + relief)
    poses = [CameraPose((0.0, 0.0, home_z), (0.0, 0.0, 0.0), fov_y_deg=fov_y_deg)]
    for t in np.linspace(0.0, 1.0, num_frames)[1:]:
        dive = _ease_between(t, 0.0, entry)
        glide = _ease_between(t, entry, exit)
        coast = _ease_between(t, exit, 1.0)
        yaw = start_yaw * (dive - 2.0 * glide + 0.28 * coast)
        pitch = math.radians(-3.0 * dive + 7.5 * glide - 1.5 * coast)
        roll = math.radians(3.8) * math.sin(math.tau * glide)
        eye_z = float(distance(t)) * home_z
        shift = (eye_z - base_z) * (math.tan(yaw * pan_share) - math.tan(yaw))
        eye = (focus_x * (0.80 * dive - 0.24 * glide) + lateral * (0.04 * dive + 0.30 * glide + 0.025 * coast) + shift,
               focus_y * (0.80 * dive - 0.24 * glide) - 0.06 * dive + 0.14 * glide,
               eye_z)
        forward = (math.sin(yaw) * math.cos(pitch), math.sin(pitch), -math.cos(yaw) * math.cos(pitch))
        right = (math.cos(yaw), 0.0, math.sin(yaw))
        up = (-math.sin(yaw) * math.sin(pitch), math.cos(pitch), math.cos(yaw) * math.sin(pitch))
        target = tuple(p + d for p, d in zip(eye, forward))
        rolled_up = tuple(u * math.cos(roll) + r * math.sin(roll) for u, r in zip(up, right))
        fov = fov_y_deg - _ease_between(t, 0.0, 0.24) + 8.0 * _ease_between(t, 0.26, 0.69) - 2.0 * coast
        pose = CameraPose(eye, target, rolled_up, min(74.999, max(2.0, fov)))
        if not pose_stays_within_frustum(pose, aspect, low, high, 0.0, ray_aligned_home_z=home_z):
            # Limit the lens cone at the extreme of a sweep or an edge focus.
            narrow, wide = 0.0, pose.fov_y_deg
            for _ in range(13):
                candidate = replace(pose, fov_y_deg=(narrow + wide) / 2.0)
                if pose_stays_within_frustum(candidate, aspect, low, high, 0.0, ray_aligned_home_z=home_z):
                    narrow = candidate.fov_y_deg
                else:
                    wide = candidate.fov_y_deg
            pose = replace(pose, fov_y_deg=max(0.01, narrow))
        poses.append(pose)
    return CameraPath(poses, fps)


def build_volume_turntable_path(
    num_frames: int = 360,
    fps: int = 30,
    fov_y_deg: float = 45.0,
    sweep_deg: float = 360.0,
    pullback_scale: float = 0.62,
    elevation_deg: float = 12.0,
    roll_deg: float = 0.0,
    focus_xy: tuple[float, float] = (0.0, 0.0),
) -> CameraPath:
    """Enter the cloud before circling the focus or retracing a shorter sweep."""
    if num_frames < 4:
        raise ValueError("num_frames must be at least 4")
    if not fps >= 1:
        raise ValueError("fps must be at least 1")
    if not all(math.isfinite(angle) for angle in (fov_y_deg, sweep_deg, elevation_deg, roll_deg)):
        raise ValueError("FOV, sweep, elevation, and roll must be finite")
    focus_x, focus_y = focus_xy
    if not all(math.isfinite(value) for value in (focus_x, focus_y)):
        raise ValueError("Focus coordinates must be finite")
    if sweep_deg <= 0.0:
        raise ValueError("sweep_deg must be positive")
    if not 0.0 < pullback_scale < math.inf:
        raise ValueError("pullback_scale must be positive and finite")

    camera_z = default_camera_z(fov_y_deg)
    # Interpret the legacy parameter relative to the capped interior radius.
    interior_radius = min(0.46 * camera_z, 1.05) * min(pullback_scale, 1.0)
    home = CameraPose(eye=(0.0, 0.0, camera_z), target=(0.0, 0.0, 0.0), fov_y_deg=fov_y_deg)
    last = num_frames - 1
    full_turn = sweep_deg >= 359.0
    elevation = math.radians(elevation_deg)
    roll = math.radians(roll_deg)
    sweep = math.tau if full_turn else math.radians(sweep_deg)

    poses = [home]
    for index in range(1, last):
        t = index / last
        inward = min(index, last - index) / last
        entry = _quintic_ease(min(1.0, inward / 0.18))
        radius = camera_z + (interior_radius - camera_z) * entry
        if full_turn:
            turn = _quintic_ease(max(0.0, min(1.0, (t - 0.18) / 0.64)))
            yaw_progress = turn + 0.10 * math.sin(math.tau * turn)
        else:
            yaw_progress = _quintic_ease(max(0.0, min(1.0, (inward - 0.18) / 0.29)))
        poses.append(_volume_orbit_pose(
            radius, sweep * yaw_progress, elevation * entry, roll * entry, fov_y_deg,
            focus_xy=(focus_x * entry, focus_y * entry),
        ))
    poses.append(home)
    return CameraPath(poses, fps)


def _quintic_ease(t: float) -> float:
    return t**3 * (10.0 + t * (-15.0 + 6.0 * t))


def _volume_orbit_pose(
    radius: float, yaw: float, pitch: float, roll: float, fov_y_deg: float,
    *, focus_xy: tuple[float, float] = (0.0, 0.0),
) -> CameraPose:
    focus_x, focus_y = focus_xy
    eye = (
        focus_x + radius * math.cos(pitch) * math.sin(yaw),
        focus_y + radius * math.sin(pitch),
        radius * math.cos(pitch) * math.cos(yaw),
    )
    # Rotate the tangent up vector about the view direction. The tangent basis
    # stays defined at the orbit poles.
    right = (math.cos(yaw), 0.0, -math.sin(yaw))
    up = (-math.sin(pitch) * math.sin(yaw), math.cos(pitch), -math.sin(pitch) * math.cos(yaw))
    rolled_up = tuple(u * math.cos(roll) + r * math.sin(roll) for r, u in zip(right, up))
    return CameraPose(eye=eye, target=(focus_x, focus_y, 0.0), up=rolled_up, fov_y_deg=fov_y_deg)
