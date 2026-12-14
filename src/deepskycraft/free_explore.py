"""Interactive photo-space camera shared by workbench exploration controls."""

from __future__ import annotations

import math

from .camera_paths import pose_stays_within_frustum
from .cloud_drift import DRIFT_Z
from .contracts import CameraPose, default_camera_z
from .hd_cloud import HdNebulaCloud


class FreeExploreCamera:
    def __init__(self, *, aspect: float = 1.5, fov_y_deg: float = 45.0, move_speed: float = 0.65,
                 bounds_min=None, bounds_max=None, ray_aligned_bounds: bool = True,
                 safe_bounds: bool = True, backing_surface_z: float | None = None,
                 frustum_margin: float = 0.02):
        self.aspect = aspect
        self.fov_y_deg = fov_y_deg
        self.move_speed = move_speed
        self._home_z = default_camera_z(fov_y_deg)
        self._home = (0.0, 0.0, self._home_z)
        self.bounds_min = bounds_min if bounds_min is not None else (-1.065 * aspect, -1.065, 0.0)
        self.bounds_max = bounds_max if bounds_max is not None else (1.065 * aspect, 1.065, 0.0)
        self._ray_home = self._home_z if ray_aligned_bounds else None
        self._margin = frustum_margin * min(1.0, aspect)
        self._backing_z = self.bounds_max[2] if backing_surface_z is None else backing_surface_z
        self.reset()
        self.safe_bounds = safe_bounds

    @classmethod
    def for_volume(cls, volume) -> FreeExploreCamera:
        hd = isinstance(volume, HdNebulaCloud)
        if hd and volume.local_volume is not None:
            # The voxel field ends exactly at the photo frustum. Permit
            # entry into foreground dust while keeping the gas in view.
            h = (1 + 1e-6) * (1 - DRIFT_Z[0] / default_camera_z(volume.fov_y_deg))
            w = h * volume.aspect
            return cls(aspect=volume.aspect, fov_y_deg=volume.fov_y_deg,
                       bounds_min=(-w, -h, DRIFT_Z[0]), bounds_max=(w, h, DRIFT_Z[1]),
                       backing_surface_z=0.15, frustum_margin=0.0)
        if hd and volume.drift is not None:
            h = 1.065 * (1 - DRIFT_Z[0] / default_camera_z(volume.fov_y_deg))
            w = h * volume.aspect
            return cls(aspect=volume.aspect, fov_y_deg=volume.fov_y_deg,
                       bounds_min=(-w, -h, DRIFT_Z[0]), bounds_max=(w, h, DRIFT_Z[1]))
        # The central main slice is continuous over the whole photograph. It
        # remains visible inside the dust envelope. Include FP16 upload rounding.
        backing_z = float(volume.main_depth.max()) + 0.002 if hd else None
        return cls(aspect=volume.aspect, fov_y_deg=volume.fov_y_deg, bounds_min=volume.bounds_min,
                   bounds_max=volume.bounds_max, ray_aligned_bounds=hd, backing_surface_z=backing_z)

    def reset(self) -> None:
        self.eye = self._home
        self.yaw_deg = self.pitch_deg = 0.0

    @property
    def safe_bounds(self) -> bool:
        return self._safe_bounds

    @safe_bounds.setter
    def safe_bounds(self, enabled: bool) -> None:
        self._safe_bounds = enabled
        if enabled and not self._safe(self.to_pose()):
            self.reset()
            if not self._safe(self.to_pose()):
                raise ValueError("原始视角不在场景的安全视锥内")

    def _safe(self, pose: CameraPose) -> bool:
        # Leave room for the near clip plane, also when looking obliquely.
        near_radius = pose.near * math.sqrt(1 + (1 + self.aspect**2) / self._home_z**2)
        if pose.eye[2] <= self._backing_z + near_radius:
            return False
        # When inside foreground dust, test the tapered footprint all the way
        # from the rear plane to the eye. Slices behind the eye cannot be seen.
        front_z = min(self.bounds_max[2], math.nextafter(pose.eye[2], -math.inf))
        return pose_stays_within_frustum(
            pose, self.aspect, self.bounds_min, (*self.bounds_max[:2], front_z),
            self._margin, ray_aligned_home_z=self._ray_home,
        )

    def _forward(self):
        yaw, pitch = math.radians(self.yaw_deg), math.radians(self.pitch_deg)
        return math.sin(yaw) * math.cos(pitch), math.sin(pitch), -math.cos(yaw) * math.cos(pitch)

    def to_pose(self) -> CameraPose:
        target = tuple(p + self._home_z * f for p, f in zip(self.eye, self._forward()))
        return CameraPose(self.eye, target, fov_y_deg=self.fov_y_deg)

    def _advance(self, delta, apply) -> None:
        """Accept the largest safe part of one independent motion component."""
        if not delta:
            return
        apply(delta)
        if not self.safe_bounds or self._safe(self.to_pose()):
            return
        low, high = 0.0, 1.0
        for _ in range(10):
            mid = (low + high) / 2
            apply(delta * mid)
            if self._safe(self.to_pose()):
                low = mid
            else:
                high = mid
        apply(delta * low)

    def step(self, dt: float, keys, *, boost: bool = False) -> None:
        keys = {key.upper() for key in keys}
        forward = ("W" in keys) - ("S" in keys)
        side = ("D" in keys) - ("A" in keys)
        up = ("Q" in keys) - ("E" in keys)
        yaw = math.radians(self.yaw_deg)
        right = (math.cos(yaw), 0.0, math.sin(yaw))
        motion = [forward * f + side * r for f, r in zip(self._forward(), right)]
        motion[1] += up
        length = math.hypot(*motion)
        if not length or dt <= 0:
            return
        distance = self.move_speed * dt * (3 if boost or "SHIFT" in keys else 1)
        # Forward travel buys clearance for simultaneous lateral movement.
        for axis in (2, 0, 1):
            start = self.eye

            def translate(amount):
                self.eye = (*start[:axis], start[axis] + amount, *start[axis + 1:])

            self._advance(distance * motion[axis] / length, translate)

    def rotate(self, dx_px: float, dy_px: float) -> None:
        yaw, pitch = self.yaw_deg, self.pitch_deg
        dx = dx_px * 0.16
        if self.safe_bounds:
            dx = max(-90.0, min(90.0, dx))
        self._advance(dx, lambda angle: setattr(self, "yaw_deg", (yaw + angle + 180) % 360 - 180))
        target_pitch = max(-85.0, min(85.0, pitch - dy_px * 0.16))
        self._advance(target_pitch - pitch, lambda angle: setattr(self, "pitch_deg", pitch + angle))
