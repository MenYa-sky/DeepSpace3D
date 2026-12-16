"""Publish a prepared photographic cloud and its offline WebGL2 viewer."""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import ExitStack
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory
from urllib.parse import quote

import cv2
import numpy as np
from PIL import Image

from .camera_paths import CLOUD_CAMERAS, resolve_focus_points
from .celestial_dome import SKY_FILES, export_celestial_dome
from .contracts import default_camera_z
from .hd_cloud import _OVERSCAN
from .pipeline import (
    CameraExportConfig, PreparedVolumeScene, Progress, _camera_stars, _check_video_output_dir,
    _rgb8, build_camera_path_for_scene,
)
from .renderers.wgpu_hd_cloud_renderer import _slices
from .video_export import resolve_output_dimensions


@dataclass(frozen=True)
class WebExportConfig:
    max_texture_edge: int = 1600
    webp_quality: int = 90
    include_auto_tour: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.max_texture_edge, int) or self.max_texture_edge < 1:
            raise ValueError("纹理最长边必须为正整数")
        if not isinstance(self.webp_quality, int) or not 0 <= self.webp_quality <= 100:
            raise ValueError("WebP 质量必须是 0 到 100 的整数")


@dataclass(frozen=True)
class GalleryTargetSpec:
    id: str
    name: str
    scene: PreparedVolumeScene
    camera: CameraExportConfig
    accent: tuple[float, float, float] | None = None


_GALLERY_DATA = ("manifest.json", "underlay.webp", "foreground.webp", "alpha.webp",
                 "dust.webp", "geometry.webp", "sprites.webp", "stars.bin")
_VIEWER_FILES = ("index.html", "viewer.js")
_PREVIEW = "启动本地预览.cmd"
_PREVIEW_CMD = (
    '@echo off\n'
    'setlocal\n'
    'pushd "%~dp0" || exit /b 1\n'
    'set "gallery_python=python"\n'
    'if exist "..\\..\\.venv\\Scripts\\python.exe" set gallery_python="..\\..\\.venv\\Scripts\\python.exe"\n'
    '%gallery_python% -c "import http.server" >nul 2>nul || set "gallery_python=py -3"\n'
    '%gallery_python% -c "import http.server" >nul 2>nul || (echo Python 3 is required. & pause & exit /b 1)\n'
    '%gallery_python% -c "import atexit, re, subprocess, sys, webbrowser; '
    'server = subprocess.Popen([sys.executable, \'-u\', \'-m\', \'http.server\', \'0\', '
    '\'--bind\', \'127.0.0.1\'], stdout=subprocess.PIPE, text=True); atexit.register(server.terminate); '
    'match = re.search(r\'http://127[.]0[.]0[.]1:[0-9]+/\', server.stdout.readline()); '
    'url = match.group() if match else sys.exit(\'Could not start the preview server.\'); '
    'print(url, flush=True); webbrowser.open(url); server.wait()"\n'
    'popd\n'
)


def _resize(plane: np.ndarray, edge: int) -> np.ndarray:
    h, w = plane.shape[:2]
    scale = edge / max(h, w)
    if scale >= 1:
        return plane
    return cv2.resize(plane, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA)


def _write_stars(scene, camera_mode, folder, cfg):
    stars = _camera_stars(scene, camera_mode)
    sprites = scene.sprites
    mask = np.ones(stars.count, dtype=bool)
    atlas = np.zeros((1, 1, 3), dtype=np.float32)
    sprite_rows = np.empty((0, 8), dtype="<f4")
    if scene.sprite_count:
        mask[sprites.star_indices] = False
        sprite_rows = np.column_stack((sprites.positions, sprites.half_sizes, sprites.uv_rects))
        atlas = _resize(sprites.atlas_rgb, cfg.max_texture_edge)
    # Texel-edge UVs remain normalized to the whole atlas after resampling.
    Image.fromarray(_rgb8(atlas)).save(folder / "sprites.webp", lossless=True)
    point_rows = np.column_stack((stars.positions[mask], stars.radii[mask],
                                  stars.colors[mask] * stars.intensities[mask, None]))
    layout = {}
    with (folder / "stars.bin").open("wb") as stream:
        for name, rows in (("sprites", sprite_rows), ("points", point_rows)):
            layout[name] = dict(byte_offset=stream.tell(), count=len(rows), stride_bytes=4 * rows.shape[1])
            rows.astype("<f4", copy=False).tofile(stream)
    return layout


def _tour(scene, camera, enabled):
    if camera.camera_mode in CLOUD_CAMERAS:
        raise ValueError("云间漫游、云体穿行、穿云追光和沉浸穿云仅支持桌面预览与视频，请切换镜头后再导出网页")
    if not enabled:
        focus = camera.focus_xy or scene.default_camera_focus(camera.camera_mode)
        if camera.camera_mode == "multi_focus":
            focus = resolve_focus_points(camera.focus_points, scene.auto_focus_xy, scene.auto_focus_b_xy, scene.aspect)[0]
        return [], focus
    path, focus = build_camera_path_for_scene(scene, camera)
    # Uniform time samples, including both ends of the authored loop.
    indices = np.unique(np.rint(np.linspace(0, path.num_frames - 1, min(path.num_frames, 121))).astype(int))
    poses = []
    for i in indices:
        p = path.poses[i]
        poses.append([round(float(v), 7) for v in
                      (i / max(1, path.num_frames - 1), *p.eye, *p.target, p.fov_y_deg, *p.up)])
    return poses, focus


def _check_scene(scene: PreparedVolumeScene, out: Path) -> None:
    if scene.engine != "hd_cloud":
        raise ValueError("网页 3D 互动包仅支持高清云层，请切换到“高清云层”引擎后重新构建场景")
    _check_video_output_dir(scene, out)


def _write_scene(scene, cam_cfg, stage, cfg, progress, *, gallery=False):
    cloud = scene.volume
    w, h = resolve_output_dimensions(scene.aspect, cam_cfg.aspect_preset, cam_cfg.output_width)
    poses, focus = _tour(scene, cam_cfg, cfg.include_auto_tour)
    layers = (("underlay.webp", cloud.underlay_rgb), ("dust.webp" if gallery else "dust.png", cloud.dust_transmittance),
              ("foreground.webp", cloud.foreground_rgb),
              ("alpha.webp" if gallery else "foreground_alpha.png", cloud.foreground_alpha))
    for done, (name, pixels) in enumerate(layers, 1):
        image = Image.fromarray(_rgb8(_resize(pixels, cfg.max_texture_edge)))
        if name in ("underlay.webp", "foreground.webp"):
            image.save(stage / name, quality=cfg.webp_quality)
        elif gallery:
            image.save(stage / name, lossless=True)
        else:
            image.save(stage / name)
        progress(done, "编码云层纹理")

    ranges, channels = {}, []
    for name in ("main_depth", "main_thickness", "front_depth", "front_thickness"):
        plane = getattr(cloud, name)
        lo, hi = float(plane.min()), float(plane.max())
        ranges[name] = {"min": lo, "max": hi}
        reduced = _resize(plane, cfg.max_texture_edge)
        channels.append(_rgb8((reduced - lo) / (hi - lo)) if hi > lo else np.zeros(reduced.shape, np.uint8))
    geometry = Image.fromarray(np.stack(channels, axis=-1))
    if gallery:
        # All four channels carry data, including RGB where the fourth channel is zero.
        geometry.save(stage / "geometry.webp", lossless=True, exact=True)
    else:
        geometry.save(stage / "geometry.png")
    progress(5, "打包几何深度")
    layout = _write_stars(scene, cam_cfg.camera_mode, stage, cfg)
    progress(6, "打包恒星图集")
    metadata = dict(sample_name=scene.sample_name, aspect=cloud.aspect, fov_y_deg=cloud.fov_y_deg,
                    home_z=default_camera_z(cloud.fov_y_deg), bounds_min=cloud.bounds_min,
                    bounds_max=cloud.bounds_max, overscan=_OVERSCAN, geometry_ranges=ranges,
                    post_process={k: getattr(cam_cfg.post_process, k) for k in
                                  ("exposure", "contrast", "saturation", "temperature", "dof_strength",
                                   "closeup_sharpen", "micro_filament")},
                    focus_xy=tuple(map(float, focus)), moving_focus=cam_cfg.camera_mode in ("dual_focus", "multi_focus"),
                    tour_poses=poses, tour_aspect=w / h, tour_duration_sec=cam_cfg.duration_sec,
                    stars_layout=layout, slice_profiles={
                        name: np.concatenate((_slices(main, False), _slices(front, True))).tolist()
                        for name, main, front in (("desktop", 12, 6), ("mobile", 8, 4))})
    _write_json(stage / ("manifest.json" if gallery else "scene.json"), metadata)
    return layout


def _write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")), encoding="utf-8")


def _copy_viewer(stage):
    for name in _VIEWER_FILES:
        shutil.copyfile(Path(__file__).with_name("web") / name, stage / name)


def _stage_export(out, cleanup, *, gallery=False):
    out.mkdir(parents=True, exist_ok=True)
    lock = out / ".web-export-in-progress"
    try:
        lock.mkdir()
    except FileExistsError as exc:
        raise ValueError(f"此目录有未结束的网页导出任务：{out}") from exc
    cleanup.callback(lock.rmdir)
    # The viewer discovers the package type by these filenames. Never leave
    # conflicting entry points, or overwrite assets inside a gallery target.
    for name in ("scene.json" if gallery else "gallery.json", "manifest.json"):
        marker = out / name
        if marker.exists() or marker.is_symlink():
            raise ValueError(f"此目录已有其他类型的网页包（{name}），请另选输出目录：{out}")
    return Path(cleanup.enter_context(TemporaryDirectory(dir=lock)))


def _publish(stage, out, files, inputs):
    # Encode every asset before publishing. Each replacement is atomic and
    # all completed replacements are rolled back if publishing fails.
    for name in files:
        _check_destination(out / name, inputs, directory=False)
    backups = stage / "previous"
    with ExitStack() as rollback:
        for name in files:
            dest = out / name
            if dest.exists():
                old = backups / name
                old.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(dest, old)
                (stage / name).replace(dest)
                rollback.callback(old.replace, dest)
            else:
                (stage / name).replace(dest)
                rollback.callback(dest.unlink)
        rollback.pop_all()


def _check_destination(path, inputs, *, directory):
    if (path.is_symlink() or path.resolve() != path or path in inputs or
            (path.exists() and not (path.is_dir() if directory else path.is_file()))):
        raise ValueError(f"导出路径不能覆盖链接或原始素材：{path}")


def export_web_bundle(scene: PreparedVolumeScene, cam_cfg: CameraExportConfig, out_dir: str | Path,
                      config: WebExportConfig | None = None, *, on_progress: Progress | None = None) -> dict[str, object]:
    """Write a self-contained directory, reporting only files belonging to this export."""
    if cam_cfg.authored:
        raise ValueError("自由运镜仅支持桌面预览和视频导出，请先切回模板路线")
    out = Path(out_dir).expanduser().resolve()
    _check_scene(scene, out)
    cfg = config or WebExportConfig()
    with ExitStack() as cleanup:
        stage = _stage_export(out, cleanup)

        def progress(done, label):
            if on_progress:
                on_progress(done, 8, label)

        layout = _write_scene(scene, cam_cfg, stage, cfg, progress)
        _copy_viewer(stage)
        (stage / "EMBED_README.txt").write_text(
            f"将整个 {out.name} 文件夹上传到摄影主页，保持文件相对位置。把下面一行放进主页，按需调整路径与高度。\n\n"
            f'<iframe title="DeepSkyCraft · 深空摄影 3D 互动展示" src="./{quote(out.name)}/index.html" '
            'loading="lazy" style="width:100%;height:70vh;border:0"></iframe>\n\n'
            "本地预览：在本文件夹打开终端，运行 python -m http.server 8000 --bind 127.0.0.1\n"
            "在浏览器访问 http://127.0.0.1:8000/ 。按 Ctrl+C 结束预览。\n", encoding="utf-8")
        progress(7, "写入网页与巡航路线")
        files = [p.name for p in stage.iterdir()]
        total = sum((stage / name).stat().st_size for name in files)
        _publish(stage, out, files, scene._input_paths)
        progress(8, "网页包已就绪")
    return dict(bundle_dir=str(out), index_html=str(out / "index.html"), total_bytes=total, file_count=len(files),
                sprite_count=layout["sprites"]["count"], point_star_count=layout["points"]["count"])


def _sky_position(scene: PreparedVolumeScene, index: int) -> dict:
    if scene.wcs_center_radec is None or scene.wcs_fov_deg is None or scene.sky_to_image is None:
        # Give uncalibrated photos distinct anchors without labeling them as measured.
        fov_x = math.degrees(2 * math.atan(scene.aspect * math.tan(math.radians(5))))
        return dict(ra_deg=(23.5 + 137.507764 * index) % 360, dec_deg=25 * math.cos(index * 2),
                    fov_deg=(fov_x, 10), sky_to_image=((-1, 0), (0, 1)), wcs_solver=None)
    ra, dec = scene.wcs_center_radec
    hours, minutes = divmod(round(ra * 4) % 1440, 60)
    degrees, arcminutes = divmod(round(abs(dec) * 60), 60)
    sign = "+" if dec >= 0 else "−"
    return dict(ra_deg=ra % 360, dec_deg=dec, fov_deg=scene.wcs_fov_deg,
                sky_to_image=scene.sky_to_image, wcs_solver=scene.wcs_solver,
                coords_label=f"{hours:02d}h {minutes:02d}m {sign}{degrees:02d}° {arcminutes:02d}′")


def export_web_gallery(targets: Sequence[GalleryTargetSpec], out_dir: str | Path,
                       config: WebExportConfig | None = None, *, default_id: str | None = None,
                       sky_allow_network: bool = True) -> dict[str, object]:
    """Publish HD cloud targets with one shared WebGL2 viewer and ICRS dome."""
    targets = tuple(targets)
    if not targets:
        raise ValueError("星空画廊至少需要一个目标")
    out = Path(os.path.abspath(Path(out_dir).expanduser()))
    cfg = config or WebExportConfig()
    inputs = {path.resolve() for target in targets for path in target.scene._input_paths}
    descriptors = []
    ids = set()
    for index, target in enumerate(targets):
        folded_id = target.id.casefold()
        if (not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", target.id) or
                re.fullmatch(r"con|prn|aux|nul|(?:com|lpt)[0-9]", folded_id) or folded_id in ids):
            raise ValueError(f"画廊目标 ID 无效或重复：{target.id!r}")
        if not target.name.strip():
            raise ValueError(f"画廊目标名称为空：{target.id}")
        ids.add(folded_id)
        descriptor = dict(id=target.id, name=target.name, path=f"targets/{target.id}",
                          **_sky_position(target.scene, index))
        if target.accent is not None:
            if len(target.accent) != 3 or any(not math.isfinite(v) or not 0 <= v <= 1 for v in target.accent):
                raise ValueError(f"目标强调色必须包含 3 个 0 到 1 的分量：{target.id}")
            descriptor["accent"] = target.accent
        descriptors.append(descriptor)
    if default_id is None:
        default_id = targets[0].id
    if not any(target.id == default_id for target in targets):
        raise ValueError(f"默认目标不在画廊中：{default_id!r}")

    folders = [Path(descriptor["path"]) for descriptor in descriptors]
    for path in (out, *(out / folder for folder in folders)):
        for target in targets:
            _check_scene(target.scene, path.resolve())
    files = [folder / name for folder in folders for name in _GALLERY_DATA]
    files.extend(Path("sky") / name for name in SKY_FILES)
    files.extend((*_VIEWER_FILES, _PREVIEW, "gallery.json"))
    for folder in (out, out / "sky", out / "targets", *(out / folder for folder in folders)):
        _check_destination(folder, inputs, directory=True)
    for name in files:
        _check_destination(out / name, inputs, directory=False)

    with ExitStack() as cleanup:
        stage = _stage_export(out, cleanup, gallery=True)
        sizes = {}
        for target, folder in zip(targets, folders):
            destination = stage / folder
            destination.mkdir(parents=True)
            _write_scene(target.scene, target.camera, destination, cfg, lambda *_: None, gallery=True)
            sizes[target.id] = sum((destination / name).stat().st_size for name in _GALLERY_DATA)
        sky = export_celestial_dome(stage / "sky", allow_network=sky_allow_network)
        _copy_viewer(stage)
        (stage / _PREVIEW).write_bytes(_PREVIEW_CMD.replace("\n", "\r\n").encode("ascii"))
        _write_json(stage / "gallery.json", dict(version=1, default=default_id, sky="sky", targets=descriptors))
        total = sum((stage / name).stat().st_size for name in files)
        with ExitStack() as rollback:
            for folder in (out / "sky", out / "targets", *(out / folder for folder in folders)):
                _check_destination(folder, inputs, directory=True)
                if not folder.exists():
                    folder.mkdir()
                    rollback.callback(folder.rmdir)
            _publish(stage, out, files, inputs)
            rollback.pop_all()
    return dict(bundle_dir=str(out), index_html=str(out / "index.html"), total_bytes=total,
                file_count=len(files), target_bytes=sizes, sky=sky)
