"""Render stereo stills and looping horizontal parallax with the GPU engines."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field, replace
import math
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from PIL import GifImagePlugin, Image

from .camera_paths import _framing_fov, pose_stays_within_frustum
from .contracts import CameraPose, default_camera_z
from .pipeline import PreparedVolumeScene, _ROOT
from .presets import PostProcessConfig, _project_focus_uv, apply_post_process
from .renderers.wgpu_hd_cloud_renderer import HdCloudRenderConfig, WgpuHdCloudRenderer
from .renderers.wgpu_volume_renderer import VolumeRenderConfig, WgpuVolumeRenderer
from .video_export import _crop_fractions, resolve_output_dimensions


@dataclass
class StereoExportConfig:
    """Resolution is the long edge of each eye's image."""

    long_edge: int = 1920
    aspect_preset: str = "original"
    eye_separation: float = 0.08
    dolly_fraction: float = 0.16
    focus_xy: tuple[float, float] | None = None
    wiggle_frames: int = 12
    wiggle_fps: int = 12
    post_process: PostProcessConfig = field(default_factory=PostProcessConfig)


def _build_stereo_pair_poses(
    scene: PreparedVolumeScene, cfg: StereoExportConfig, aspect: float,
    *, phase_fractions: Sequence[float] = (),
) -> tuple[CameraPose, CameraPose]:
    volume = scene.volume
    home_z = default_camera_z(volume.fov_y_deg)
    focus = scene.auto_focus_xy if cfg.focus_xy is None else cfg.focus_xy
    if len(focus) != 2 or not all(map(math.isfinite, focus)):
        raise ValueError("focus_xy must contain two finite coordinates")
    if not math.isfinite(cfg.eye_separation) or cfg.eye_separation < 0:
        raise ValueError("eye_separation must be finite and nonnegative")
    if not 0 <= cfg.dolly_fraction <= 1:
        raise ValueError("dolly_fraction must be in [0, 1]")

    z = home_z - min(home_z * cfg.dolly_fraction, 0.9 * (home_z - volume.bounds_max[2]))
    _, framing = _crop_fractions(scene.aspect, aspect)
    taper_z = home_z if scene.engine == "hd_cloud" else None
    # HD textures extend beyond the photo using clamped edge pixels. Fit
    # inside the photo footprint as well to avoid stretching those pixels.
    photo_y = 1 - volume.bounds_min[2] / home_z
    photo_x = photo_y * scene.aspect
    photo_min = (-photo_x, -photo_y, volume.bounds_min[2])
    photo_max = (photo_x, photo_y, volume.bounds_max[2])
    # Follow the reference ray toward the subject as the center between the eyes advances.
    center_x, center_y = (value * (1 - z / home_z) for value in focus)
    baseline = min(cfg.eye_separation / 2, scene.aspect)

    def make_pair(separation: float, aim: float, lens: float) -> tuple[CameraPose, CameraPose]:
        target = (focus[0] * aim, focus[1] * aim, 0.0)
        fov = _framing_fov(home_z, framing * lens)
        return (
            CameraPose((center_x * aim - separation, center_y * aim, z), target, fov_y_deg=fov),
            CameraPose((center_x * aim + separation, center_y * aim, z), target, fov_y_deg=fov),
        )

    def safe(pair: tuple[CameraPose, CameraPose]) -> bool:
        poses = (*pair, *(_between_eyes(*pair, fraction) for fraction in phase_fractions))
        for pose in poses:
            if not pose_stays_within_frustum(
                pose, aspect, volume.bounds_min, volume.bounds_max, 0.02, ray_aligned_home_z=taper_z,
            ):
                return False
            if taper_z is not None and not pose_stays_within_frustum(
                pose, aspect, photo_min, photo_max, 0.004, ray_aligned_home_z=home_z,
            ):
                return False
        return True

    # Prefer the full baseline and a common lens for both eyes. Reserve extra
    # framing room before reducing convergence toward a peripheral focus.
    lens = 0.85
    pair = make_pair(baseline, 0.0, lens)
    while not safe(pair):
        lens *= 0.75
        baseline *= 0.75
        pair = make_pair(baseline, 0.0, lens)
        if lens < 1e-3 and not safe(pair):
            raise ValueError("No stereo viewport fits within the scene bounds")

    full_aim = make_pair(baseline, 1.0, lens)
    if safe(full_aim):
        return full_aim
    low, high = 0.0, 1.0
    for _ in range(20):
        aim = (low + high) / 2
        candidate = make_pair(baseline, aim, lens)
        if safe(candidate):
            low, pair = aim, candidate
        else:
            high = aim
    return pair


def _between_eyes(left: CameraPose, right: CameraPose, fraction: float) -> CameraPose:
    x = left.eye[0] + fraction * (right.eye[0] - left.eye[0])
    return replace(left, eye=(x, *left.eye[1:]))


def _render_poses(
    scene: PreparedVolumeScene, cfg: StereoExportConfig, size: tuple[int, int], poses: Sequence[CameraPose],
) -> Iterator[np.ndarray]:
    width, height = size
    hd = scene.engine == "hd_cloud"
    render_cfg = HdCloudRenderConfig(width, height, calibrate_sprite_flux=True) if hd else VolumeRenderConfig(width, height)
    renderer_type = WgpuHdCloudRenderer if hd else WgpuVolumeRenderer
    focus = scene.auto_focus_xy if cfg.focus_xy is None else cfg.focus_xy
    with renderer_type() as renderer:
        if hd:
            renderer.upload_scene(scene.volume, scene.stars, scene.sprites)
        else:
            renderer.upload_scene(scene.volume, scene.stars)
        for pose in poses:
            frame = renderer.render_frame(pose, render_cfg)
            if cfg.post_process.dof_strength:
                uv = _project_focus_uv(focus, width / height, pose)
                yield apply_post_process(frame, cfg.post_process, focus_uv=uv)
            else:
                yield apply_post_process(frame, cfg.post_process)


def _output_path(scene: PreparedVolumeScene, path: Path) -> Path:
    path = Path(path).expanduser().resolve()
    if (path in scene._input_paths or path.is_relative_to((_ROOT / "datasets/samples").resolve())
            or (scene._sample_dir and path.is_relative_to(scene._sample_dir))):
        raise ValueError("Stereo output must be outside the sample directory and cannot replace an input image")
    return path


def _save_image(path: Path, image: Image.Image, format_name: str, **options) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=".stereo-", suffix=".tmp", delete=False) as file:
        temporary = Path(file.name)
    try:
        image.save(temporary, format_name, **options)
        if format_name == "GIF":
            frames = [image, *options["append_images"]]
            with Image.open(temporary) as saved:
                collapsed = saved.n_frames != len(frames)
            if collapsed:
                # Pillow merges identical consecutive frames. Preserve the selected
                # cadence even for zero separation or an almost featureless scene.
                palette_frames = [frame.quantize() for frame in frames]
                with temporary.open("wb") as file:
                    header, _ = GifImagePlugin.getheader(palette_frames[0], info={"loop": 0})
                    file.writelines(header)
                    for frame, duration in zip(palette_frames, options["duration"], strict=True):
                        file.writelines(GifImagePlugin.getdata(frame, duration=duration, include_color_table=True))
                    file.write(b";")
        return temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _render_pair(scene: PreparedVolumeScene, cfg: StereoExportConfig) -> tuple[np.ndarray, np.ndarray]:
    size = resolve_output_dimensions(scene.aspect, cfg.aspect_preset, cfg.long_edge)
    poses = _build_stereo_pair_poses(scene, cfg, size[0] / size[1])
    left, right = _render_poses(scene, cfg, size, poses)
    return left, right


def export_stereo_sbs(
    scene: PreparedVolumeScene, cfg: StereoExportConfig, out_path: Path, *, cross_eye: bool = False,
) -> Path:
    """Save a parallel-view or cross-eye stereo PNG."""
    path = _output_path(scene, out_path)
    left, right = _render_pair(scene, cfg)
    pair = (right, left) if cross_eye else (left, right)
    return _save_image(path, Image.fromarray(np.concatenate(pair, axis=1)), "PNG")


def export_anaglyph(scene: PreparedVolumeScene, cfg: StereoExportConfig, out_path: Path) -> Path:
    """Save left-eye red and right-eye cyan channels in a single PNG."""
    path = _output_path(scene, out_path)
    left, right = _render_pair(scene, cfg)
    right[..., 0] = left[..., 0]
    return _save_image(path, Image.fromarray(right), "PNG")


def export_wiggle_gif(scene: PreparedVolumeScene, cfg: StereoExportConfig, out_path: Path) -> Path:
    """Save a periodic cosine sweep with no duplicated endpoint."""
    path = _output_path(scene, out_path)
    if type(cfg.wiggle_frames) is not int or cfg.wiggle_frames < 2:
        raise ValueError("wiggle_frames must be an integer of at least 2")
    if type(cfg.wiggle_fps) is not int or not 1 <= cfg.wiggle_fps <= 100:
        raise ValueError("wiggle_fps must be an integer in [1, 100]")
    size = resolve_output_dimensions(scene.aspect, cfg.aspect_preset, cfg.long_edge)
    # Sample slightly off the extrema so odd frame counts also have no
    # equal neighbors at the turnarounds.
    fractions = [(1 - math.cos(math.tau * (index + 0.25) / cfg.wiggle_frames)) / 2
                 for index in range(cfg.wiggle_frames)]
    left, right = _build_stereo_pair_poses(scene, cfg, size[0] / size[1], phase_fractions=fractions)
    poses = [_between_eyes(left, right, fraction) for fraction in fractions]
    frames = [Image.fromarray(frame) for frame in _render_poses(scene, cfg, size, poses)]
    ticks = [round(index * 100 / cfg.wiggle_fps) for index in range(len(frames) + 1)]
    durations = [10 * (end - start) for start, end in zip(ticks, ticks[1:])]
    return _save_image(path, frames[0], "GIF", save_all=True, append_images=frames[1:],
                       duration=durations, loop=0, optimize=True)
