"""Publish a prepared photographic cloud and its offline WebGL2 viewer."""

from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from urllib.parse import quote

import cv2
import numpy as np
from PIL import Image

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


def _tour(scene, camera):
    path, _ = build_camera_path_for_scene(scene, camera)
    # Uniform time samples, including both ends of the authored loop.
    indices = np.unique(np.rint(np.linspace(0, path.num_frames - 1, min(path.num_frames, 121))).astype(int))
    poses = []
    for i in indices:
        p = path.poses[i]
        poses.append([round(float(v), 7) for v in
                      (i / max(1, path.num_frames - 1), *p.eye, *p.target, p.fov_y_deg, *p.up)])
    return poses


def export_web_bundle(scene: PreparedVolumeScene, cam_cfg: CameraExportConfig, out_dir: str | Path,
                      config: WebExportConfig | None = None, *, on_progress: Progress | None = None) -> dict[str, object]:
    """Write a self-contained directory, reporting only files belonging to this export."""
    if scene.engine != "hd_cloud":
        raise ValueError("网页 3D 互动包仅支持高清云层，请切换到“高清云层”引擎后重新构建场景")
    out = Path(out_dir).expanduser().resolve()
    _check_video_output_dir(scene, out)
    cfg = config or WebExportConfig()
    cloud = scene.volume
    w, h = resolve_output_dimensions(scene.aspect, cam_cfg.aspect_preset, cam_cfg.output_width)
    poses = _tour(scene, cam_cfg) if cfg.include_auto_tour else []
    out.mkdir(parents=True, exist_ok=True)
    # A single publisher per destination. Encode everything before replacing any live asset.
    lock = out / ".web-export-in-progress"
    try:
        lock.mkdir()
    except FileExistsError as exc:
        raise ValueError(f"此目录有未结束的网页导出任务：{out}") from exc
    with ExitStack() as cleanup:
        cleanup.callback(lock.rmdir)
        stage = Path(cleanup.enter_context(TemporaryDirectory(dir=lock)))
        def progress(done, label):
            if on_progress:
                on_progress(done, 8, label)

        layers = (("underlay.webp", cloud.underlay_rgb), ("dust.png", cloud.dust_transmittance),
                  ("foreground.webp", cloud.foreground_rgb), ("foreground_alpha.png", cloud.foreground_alpha))
        for done, (name, pixels) in enumerate(layers, 1):
            image = Image.fromarray(_rgb8(_resize(pixels, cfg.max_texture_edge)))
            image.save(stage / name, **({"quality": cfg.webp_quality} if name.endswith(".webp") else {}))
            progress(done, "编码云层纹理")

        ranges, channels = {}, []
        for name in ("main_depth", "main_thickness", "front_depth", "front_thickness"):
            plane = getattr(cloud, name)
            lo, hi = float(plane.min()), float(plane.max())
            ranges[name] = {"min": lo, "max": hi}
            reduced = _resize(plane, cfg.max_texture_edge)
            channels.append(_rgb8((reduced - lo) / (hi - lo)) if hi > lo else np.zeros(reduced.shape, np.uint8))
        Image.fromarray(np.stack(channels, axis=-1)).save(stage / "geometry.png")
        progress(5, "打包几何深度")
        layout = _write_stars(scene, cam_cfg.camera_mode, stage, cfg)
        progress(6, "打包恒星图集")
        metadata = dict(sample_name=scene.sample_name, aspect=cloud.aspect, fov_y_deg=cloud.fov_y_deg,
                        home_z=default_camera_z(cloud.fov_y_deg), bounds_min=cloud.bounds_min,
                        bounds_max=cloud.bounds_max, overscan=_OVERSCAN, geometry_ranges=ranges,
                        post_process={k: getattr(cam_cfg.post_process, k) for k in
                                      ("exposure", "contrast", "saturation", "temperature",
                                       "closeup_sharpen", "micro_filament")},
                        tour_poses=poses, tour_aspect=w / h, tour_duration_sec=cam_cfg.duration_sec,
                        stars_layout=layout, slice_profiles={
                            name: np.concatenate((_slices(main, False), _slices(front, True))).tolist()
                            for name, main, front in (("desktop", 12, 6), ("mobile", 8, 4))})
        (stage / "scene.json").write_text(json.dumps(metadata, ensure_ascii=False, allow_nan=False,
                                                    separators=(",", ":")), encoding="utf-8")
        for name in ("viewer.js", "index.html"):
            shutil.copyfile(Path(__file__).with_name("web") / name, stage / name)
        (stage / "EMBED_README.txt").write_text(
            f"将整个 {out.name} 文件夹上传到摄影主页，保持文件相对位置。把下面一行放进主页，按需调整路径与高度。\n\n"
            f'<iframe title="深空摄影 3D 互动展示" src="./{quote(out.name)}/index.html" '
            'loading="lazy" style="width:100%;height:70vh;border:0"></iframe>\n\n'
            "本地预览：在本文件夹打开终端，运行 python -m http.server 8000 --bind 127.0.0.1\n"
            "在浏览器访问 http://127.0.0.1:8000/ 。按 Ctrl+C 结束预览。\n", encoding="utf-8")
        progress(7, "写入网页与巡航路线")
        files = list(stage.iterdir())
        total = sum(p.stat().st_size for p in files)
        backups = stage / "previous"
        backups.mkdir()
        with ExitStack() as rollback:
            for src in files:
                dest = out / src.name
                if dest.resolve() != dest or dest in scene._input_paths:
                    raise ValueError(f"导出文件不能覆盖链接或原始素材：{dest.name}")
                if dest.exists():
                    old = backups / dest.name
                    shutil.copy2(dest, old)
                    src.replace(dest)
                    rollback.callback(old.replace, dest)
                else:
                    src.replace(dest)
                    rollback.callback(dest.unlink)
            rollback.pop_all()
        progress(8, "网页包已就绪")
    return dict(bundle_dir=str(out), index_html=str(out / "index.html"), total_bytes=total, file_count=len(files),
                sprite_count=layout["sprites"]["count"], point_star_count=layout["points"]["count"])
