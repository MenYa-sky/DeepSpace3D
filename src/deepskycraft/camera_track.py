"""Authored camera positions shared by the studio timeline, preview and export."""

from dataclasses import dataclass, replace
import math

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from .camera_paths import _poses_within_frustum
from .contracts import CameraPath, CameraPose, default_camera_z
from .free_explore import FreeExploreCamera
from .hd_cloud import HdNebulaCloud

CURVES = {"smooth": "平滑起停", "pass": "连续飞行", "linear": "匀速", "ease_in": "渐快", "ease_out": "渐慢"}
MAX_KEYS = 32


@dataclass(frozen=True)
class ViewKey:
    eye: tuple[float, float, float]
    yaw: float = 0.
    pitch: float = 0.
    hold: float = 0.
    seconds: float = 2.
    curve: str = "smooth"
    roll: float = 0.
    push: float = 0.

    def __post_init__(self):
        if (not isinstance(self.eye, tuple) or len(self.eye) != 3
                or not all(type(x) in (int, float) and math.isfinite(x)
                           for x in (*self.eye, self.yaw, self.pitch, self.hold, self.seconds, self.roll, self.push))
                or max(map(abs, self.eye)) > 100 or abs(self.yaw) > 180 or abs(self.pitch) > 85
                or not 0 <= self.hold <= 10 or not .25 <= self.seconds <= 30
                or self.curve not in CURVES or abs(self.roll) > 45 or abs(self.push) > .8):
            raise ValueError("机位坐标、方向或时长不在可用范围内")


def duration(keys):
    return round(sum(k.hold for k in keys) + sum(k.seconds for k in keys[:-1]), 6)


def key_frames(keys, fps):
    elapsed = 0.
    last = round(duration(keys) * fps) - 1
    ticks = []
    for key in keys:
        ticks.append(min(last, round(elapsed * fps)))
        elapsed += key.hold + key.seconds
    return tuple(ticks)


def preview_indices(camera, count):
    """Place sample slots on authored arrivals and departures, even on long shots."""
    last = round(camera.duration_sec * camera.fps) - 1
    regular = np.rint(np.linspace(0, last, count)).astype(np.intp)
    if not camera.authored or count <= 1:
        return regular
    ticks = key_frames(camera.view_keys, camera.fps)
    anchors = {0, last, *ticks}
    for start, end, key in zip(ticks, ticks[1:], camera.view_keys):
        anchors.add(min(end-1, start + round(key.hold * camera.fps)))
    # Reserve key boundaries first and keep a hard cap on the stored frames.
    if len(anchors) > count:
        return regular
    selected = set(anchors)
    for tick in sorted(anchors):
        slot = int(np.argmin(np.abs(regular - tick)))
        regular[slot] = tick
    selected.update(map(int, regular))
    while len(selected) > count:
        ordered = sorted(selected)
        _, tick = min((b-a, t) for a,t,b in zip(ordered, ordered[1:], ordered[2:]) if t not in anchors)
        selected.remove(tick)
    while len(selected) < min(count, last+1):
        ordered = sorted(selected)
        _, tick = max((b-a, (a+b)//2) for a,b in zip(ordered, ordered[1:]))
        selected.add(tick)
    return np.array(sorted(selected), dtype=np.intp)


def _passing_curve(keys, ticks, fps):
    """Cubic Hermite interpolation with a shared velocity at each fly-through.

    Harmonic slopes keep short segments from overshooting the next position.
    Unwrap heading first so crossing 180 degrees never spins the camera.
    """
    values = np.array([(*k.eye, -k.yaw, k.pitch) for k in keys], dtype=float)
    values[:, 3] = np.unwrap(values[:, 3], period=360.)
    spans = np.maximum(1, np.diff(ticks) - [round(k.hold * fps) for k in keys[:-1]])
    rates = np.diff(values, axis=0) / spans[:, None]
    slopes = np.zeros_like(values)
    for i in range(1, len(keys)-1):
        if keys[i].hold or keys[i-1].curve != "pass" or keys[i].curve != "pass":
            continue
        a, b = rates[i-1], rates[i]
        np.divide(2*a*b, a+b, where=a*b > 0, out=slopes[i])

    def sample(i, t):
        u = t[:, None]
        return (values[i] + u*u*(3 - 2*u)*(values[i+1] - values[i])
                + spans[i]*u*(1-u)*((1-u)*slopes[i] - u*slopes[i+1]))

    return sample


def _sample(keys, fps, fov):
    count = round(duration(keys) * fps)
    if count < len(keys) or count > 36000:
        raise ValueError("请调整机位间隔或输出帧率")
    ticks = key_frames(keys, fps)
    times = np.arange(2 * count - 1) * .5
    rotations = Rotation.from_euler("YX", [(-k.yaw, k.pitch) for k in keys], degrees=True)
    directions = Slerp(np.arange(len(keys)), rotations)
    passing = _passing_curve(keys, ticks, fps) if any(k.curve == "pass" for k in keys) else None
    turns = []
    eyes = np.empty((len(times), 3))
    phase = np.zeros_like(times)
    roll = np.zeros_like(times)
    push = np.zeros_like(times)
    for i, (a, b) in enumerate(zip(keys, keys[1:])):
        start, end = ticks[i:i+2]
        if start >= end:
            raise ValueError(f"机位 {i+1} 和 {i+2} 间隔不足一帧")
        move = min(end - 1, start + round(a.hold * fps))
        span = slice(2 * start, 2 * end + 1)
        t = np.clip((times[span] - move) / (end - move), 0, 1)
        if a.curve == "smooth":
            t = t**3 * (10 + t * (-15 + 6*t))
        elif a.curve == "ease_in":
            t = t**2
        elif a.curve == "ease_out":
            t = t * (2 - t)
        phase[span] = i + t
        if a.curve == "pass":
            samples = passing(i, t)
            eyes[span] = samples[:, :3]
            turns.append((span, samples[:, 3:]))
        else:
            eyes[span] = a.eye + (np.asarray(b.eye) - a.eye) * t[:, None]
        envelope = 16 * (t * (1 - t))**2
        roll[span] = a.roll * envelope
        push[span] = a.push * envelope
    phase[2*ticks[-1]:] = len(keys) - 1
    eyes[2*ticks[-1]:] = keys[-1].eye
    attitude = directions(phase)
    for span, angles in turns:
        attitude[span] = Rotation.from_euler("YX", angles, degrees=True)
    basis = attitude * Rotation.from_euler("Z", roll[:, None], degrees=True)
    forward, up = basis.apply([0., 0., -1.]), basis.apply([0., 1., 0.])
    eyes += forward * push[:, None]
    targets = eyes + default_camera_z(fov) * forward
    return [CameraPose(tuple(e), tuple(t), tuple(u), fov_y_deg=fov)
            for e, t, u in zip(eyes.tolist(), targets.tolist(), up.tolist())]


def compile_track(keys: tuple[ViewKey, ...], fps: int, volume, aspect: float) -> CameraPath:
    """Check every output frame and midpoint. Keep the same lens for the whole shot."""
    if not 2 <= len(keys) <= MAX_KEYS:
        raise ValueError("自由运镜需要 2 至 32 个机位")
    guard = FreeExploreCamera.for_volume(volume)
    fov = volume.fov_y_deg
    views = _sample(keys, fps, fov)
    home = default_camera_z(fov)
    lower, upper, margin = guard.bounds_min, guard.bounds_max, guard._margin
    if isinstance(volume, HdNebulaCloud):
        # Stay inside the original photograph, including layers expanded at the border.
        h = (1 - lower[2] / home) * (1 + 1e-6)
        w = h * volume.aspect
        lower = max(lower[0] + margin, -w), max(lower[1] + margin, -h), lower[2]
        upper = min(upper[0] - margin, w), min(upper[1] - margin, h), upper[2]
        margin = 0.
    ratio = min(1., volume.aspect / aspect)

    def safe(scale, check=views):
        angle = math.degrees(2 * math.atan(ratio * scale / home))
        poses = [replace(p, fov_y_deg=angle) for p in check]
        near = poses[0].near * math.sqrt(1 + (1 + aspect**2) / default_camera_z(angle)**2)
        if (min(p.eye[2] for p in poses) > guard._backing_z + near
                and _poses_within_frustum(poses, aspect, lower, upper, margin, guard._ray_home, clip_front=True)):
            return poses
        return None

    result = safe(1.)
    if result is None:
        lo, hi = .5, 1.
        result = safe(lo)
        if result is None:
            ticks = key_frames(keys, fps)
            for i, start in enumerate(ticks[:-1]):
                if not safe(lo, views[2*start:2*ticks[i+1]+1]):
                    raise ValueError(f"机位 {i+1} → {i+2} 超出原片，请减小推进、旋转或重新取景")
            raise ValueError("镜头超出原片，请重新取景")
        for _ in range(10):
            scale = (lo + hi) / 2
            fitted = safe(scale)
            if fitted is not None:
                result, lo = fitted, scale
            else:
                hi = scale
    return CameraPath(result[::2], fps)
