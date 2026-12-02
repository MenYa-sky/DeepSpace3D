"""Unified data contracts, camera math, and renderer interface for DeepSpace 3D (POC-03).

Coordinate convention (right-handed):
- +X: right, +Y: up, +Z: toward the camera.
- Nominal image plane lies at Z = 0, spanning Y in [-1.0, +1.0] and
  X in [-aspect, +aspect], where aspect = width / height.
- Frame-0 camera sits at (0, 0, default_camera_z(fov_y_deg)), looking at (0, 0, 0),
  with up = (0, 1, 0), so the nominal image plane fills the viewport exactly.
- Matrices use standard mathematical column-vector layout: clip = P @ V @ pos_h.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Sequence

import numpy as np


def default_camera_z(fov_y_deg: float = 45.0) -> float:
    """Return camera Z distance so y in [-1, 1] at z=0 fills the vertical FOV."""
    if not (0.0 < fov_y_deg < 180.0):
        raise ValueError(f"fov_y_deg must be in (0, 180), got {fov_y_deg}")
    return 1.0 / math.tan(math.radians(fov_y_deg) * 0.5)


def look_at(
    eye: Sequence[float],
    target: Sequence[float],
    up: Sequence[float] = (0.0, 1.0, 0.0),
) -> np.ndarray:
    """Build a right-handed (4, 4) float32 view matrix (column-vector convention)."""
    eye_v = np.asarray(eye, dtype=np.float64)
    target_v = np.asarray(target, dtype=np.float64)
    up_v = np.asarray(up, dtype=np.float64)

    forward = target_v - eye_v
    f_norm = np.linalg.norm(forward)
    if f_norm < 1e-12:
        raise ValueError("eye and target must not coincide")
    f = forward / f_norm

    s = np.cross(f, up_v)
    s_norm = np.linalg.norm(s)
    if s_norm < 1e-12:
        raise ValueError("up vector must not be parallel to view direction")
    s /= s_norm

    u = np.cross(s, f)

    mat = np.eye(4, dtype=np.float64)
    mat[0, :3] = s
    mat[1, :3] = u
    mat[2, :3] = -f
    mat[0, 3] = -np.dot(s, eye_v)
    mat[1, 3] = -np.dot(u, eye_v)
    mat[2, 3] = np.dot(f, eye_v)
    return mat.astype(np.float32)


def perspective(
    fov_y_deg: float,
    aspect: float,
    near: float,
    far: float,
    *,
    z_zero_to_one: bool = False,
) -> np.ndarray:
    """Build a right-handed (4, 4) float32 perspective projection matrix.

    - z_zero_to_one=False: OpenGL / ModernGL clip depth z in [-1, 1].
    - z_zero_to_one=True: WebGPU / wgpu-py clip depth z in [0, 1].
    """
    if not (0.0 < fov_y_deg < 180.0):
        raise ValueError(f"fov_y_deg must be in (0, 180), got {fov_y_deg}")
    if aspect <= 0.0:
        raise ValueError(f"aspect must be > 0, got {aspect}")
    if near <= 0.0 or far <= near:
        raise ValueError(f"Require 0 < near < far, got near={near}, far={far}")

    f = 1.0 / math.tan(math.radians(fov_y_deg) * 0.5)
    mat = np.zeros((4, 4), dtype=np.float64)
    mat[0, 0] = f / aspect
    mat[1, 1] = f
    mat[3, 2] = -1.0

    if z_zero_to_one:
        mat[2, 2] = far / (near - far)
        mat[2, 3] = (far * near) / (near - far)
    else:
        mat[2, 2] = (far + near) / (near - far)
        mat[2, 3] = (2.0 * far * near) / (near - far)

    return mat.astype(np.float32)


@dataclass
class SceneImageSet:
    """Standardized read-only input images for one astronomical target."""

    name: str
    composite: np.ndarray  # (H, W, 3) float32 in [0, 1], RGB
    starless: np.ndarray | None = None
    stars: np.ndarray | None = None
    source_path: str | None = None

    def __post_init__(self) -> None:
        self._check_rgb("composite", self.composite)
        if self.starless is not None:
            self._check_rgb("starless", self.starless)
            if self.starless.shape != self.composite.shape:
                raise ValueError("starless shape must match composite shape")
        if self.stars is not None:
            self._check_rgb("stars", self.stars)
            if self.stars.shape != self.composite.shape:
                raise ValueError("stars shape must match composite shape")

    @staticmethod
    def _check_rgb(label: str, arr: np.ndarray) -> None:
        if arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError(f"{label} must have shape (H, W, 3), got {arr.shape}")
        if arr.dtype != np.float32:
            raise ValueError(f"{label} must be float32, got {arr.dtype}")

    @property
    def height(self) -> int:
        return int(self.composite.shape[0])

    @property
    def width(self) -> int:
        return int(self.composite.shape[1])

    @property
    def aspect(self) -> float:
        return self.width / self.height


@dataclass
class StarField:
    """Independent ray-aligned stars with photometry and depth provenance."""

    positions: np.ndarray
    colors: np.ndarray
    radii: np.ndarray
    intensities: np.ndarray
    confidences: np.ndarray
    source_codes: np.ndarray  # uint8: 0 = estimated_mag, 1 = gaia_dr3
    seed: int

    def __post_init__(self) -> None:
        self.validate()

    @property
    def count(self) -> int:
        return int(self.positions.shape[0])

    def validate(self) -> None:
        if self.positions.ndim != 2 or self.positions.shape[1] != 3:
            raise ValueError("Star positions must have shape (M, 3)")
        n = self.count
        for name, shape in (
            ("positions", (n, 3)), ("colors", (n, 3)), ("radii", (n,)),
            ("intensities", (n,)), ("confidences", (n,)),
        ):
            values = getattr(self, name)
            if values.shape != shape or values.dtype != np.float32:
                raise ValueError(f"Star {name} must be float32 with shape {shape}")
            if not np.isfinite(values).all():
                raise ValueError(f"Star {name} must be finite")
        if self.source_codes.shape != (n,) or self.source_codes.dtype != np.uint8:
            raise ValueError(f"Star source_codes must be uint8 with shape ({n},)")
        if np.any((self.colors < 0) | (self.colors > 1)):
            raise ValueError("Star colors must be in [0, 1]")
        if np.any(self.radii <= 0) or np.any(self.intensities <= 0):
            raise ValueError("Star radii and intensities must be positive")
        if np.any((self.confidences < 0) | (self.confidences > 1)):
            raise ValueError("Star confidences must be in [0, 1]")


@dataclass
class ParticleCloud:
    """Unified 3D particle scene shared across rendering backends."""

    positions: np.ndarray  # (N, 3) float32
    colors: np.ndarray     # (N, 3) float32 in [0, 1]
    sizes: np.ndarray      # (N,) float32 > 0 (world-space radius)
    opacities: np.ndarray  # (N,) float32 in (0, 1]
    seed: int
    aspect: float
    fov_y_deg: float = 45.0

    def __post_init__(self) -> None:
        self.validate()

    @property
    def count(self) -> int:
        return int(self.positions.shape[0])

    def validate(self) -> None:
        if self.positions.ndim != 2 or self.positions.shape[1] != 3:
            raise ValueError(f"positions must have shape (N, 3), got {self.positions.shape}")
        n = self.positions.shape[0]
        if n == 0:
            raise ValueError("ParticleCloud must contain at least 1 particle")
        if self.colors.shape != (n, 3):
            raise ValueError(f"colors must have shape ({n}, 3), got {self.colors.shape}")
        if self.sizes.shape != (n,):
            raise ValueError(f"sizes must have shape ({n},), got {self.sizes.shape}")
        if self.opacities.shape != (n,):
            raise ValueError(f"opacities must have shape ({n},), got {self.opacities.shape}")

        for name, arr in (
            ("positions", self.positions),
            ("colors", self.colors),
            ("sizes", self.sizes),
            ("opacities", self.opacities),
        ):
            if arr.dtype != np.float32:
                raise ValueError(f"{name} must be float32, got {arr.dtype}")
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"{name} contains non-finite values")

        if np.any(self.sizes <= 0.0):
            raise ValueError("sizes must be strictly positive")
        if np.any(self.opacities <= 0.0) or np.any(self.opacities > 1.0):
            raise ValueError("opacities must be in (0, 1]")
        if self.aspect <= 0.0:
            raise ValueError(f"aspect must be > 0, got {self.aspect}")

    def save_npz(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            out,
            positions=self.positions,
            colors=self.colors,
            sizes=self.sizes,
            opacities=self.opacities,
            meta=np.array([self.seed, self.aspect, self.fov_y_deg], dtype=np.float64),
        )
        return out

    @classmethod
    def load_npz(cls, path: str | Path) -> "ParticleCloud":
        with np.load(Path(path)) as data:
            meta = data["meta"]
            return cls(
                positions=data["positions"].astype(np.float32, copy=False),
                colors=data["colors"].astype(np.float32, copy=False),
                sizes=data["sizes"].astype(np.float32, copy=False),
                opacities=data["opacities"].astype(np.float32, copy=False),
                seed=int(meta[0]),
                aspect=float(meta[1]),
                fov_y_deg=float(meta[2]),
            )


@dataclass(frozen=True)
class CameraPose:
    """Single camera pose along a flythrough trajectory."""

    eye: tuple[float, float, float]
    target: tuple[float, float, float]
    up: tuple[float, float, float] = (0.0, 1.0, 0.0)
    fov_y_deg: float = 45.0
    near: float = 0.05
    far: float = 50.0


@dataclass
class CameraPath:
    """Fixed sequence of camera poses for a video."""

    poses: list[CameraPose]
    fps: int = 30

    def __post_init__(self) -> None:
        if not self.poses:
            raise ValueError("CameraPath must have at least one pose")
        if self.fps <= 0:
            raise ValueError(f"fps must be > 0, got {self.fps}")

    @property
    def num_frames(self) -> int:
        return len(self.poses)


@dataclass
class RenderConfig:
    """Shared rendering parameters for comparing backends fairly."""

    width: int = 1280
    height: int = 720
    softness: float = 1.0
    exposure: float = 1.0
    background_rgb: tuple[float, float, float] = (0.0, 0.0, 0.0)
    sort_back_to_front: bool = True
    normalize_alpha: bool = False  # Enable the wgpu two-pass cloud compositor.
    alpha_floor: float = 0.25     # Alpha at which normalized output reaches full coverage.
    dolly_size_boost: float = 0.35  # Maximum fractional size increase, capped at 1.


@dataclass
class RenderStats:
    """Benchmark telemetry collected from a renderer run."""

    backend: str
    num_particles: int
    width: int
    height: int
    upload_ms: float
    frame_times_ms: list[float] = field(default_factory=list)

    @property
    def avg_frame_ms(self) -> float:
        return float(np.mean(self.frame_times_ms)) if self.frame_times_ms else 0.0

    @property
    def fps(self) -> float:
        avg = self.avg_frame_ms
        return (1000.0 / avg) if avg > 0.0 else 0.0

    @property
    def p95_frame_ms(self) -> float:
        return float(np.percentile(self.frame_times_ms, 95)) if self.frame_times_ms else 0.0


class ParticleRenderer(ABC):
    """Abstract GPU particle renderer interface implemented by ModernGL & wgpu-py."""

    @property
    @abstractmethod
    def backend_name(self) -> str:
        """Identifier of the rendering backend (e.g. 'moderngl', 'wgpu')."""

    @abstractmethod
    def upload_scene(self, cloud: ParticleCloud) -> float:
        """Upload particle buffers to GPU and return upload duration in ms."""

    @abstractmethod
    def render_frame(self, pose: CameraPose, config: RenderConfig) -> np.ndarray:
        """Render a single frame as (H, W, 3) uint8 RGB in top-to-bottom row order."""

    @abstractmethod
    def close(self) -> None:
        """Release GPU resources."""

    def __enter__(self) -> "ParticleRenderer":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
