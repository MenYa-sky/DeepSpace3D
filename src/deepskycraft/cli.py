"""DeepSkyCraft — Render nebula videos and stereo images or open the desktop workbench."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
import math
from pathlib import Path
import signal
import sys
from threading import Event, current_thread, main_thread

from .batch_queue import run_batch_projects
from .camera_paths import CAMERA_TEMPLATES, CLOUD_CAMERAS, DESKTOP_CAMERAS
from .pipeline import CameraExportConfig, VolumeSceneConfig, export_scene_video, prepare_volume_scene
from .presets import TARGET_TYPES
from .stereo_export import StereoExportConfig, export_anaglyph, export_stereo_sbs, export_wiggle_gif
from .video_export import ASPECT_PRESETS
from .web_export import GalleryTargetSpec, WebExportConfig, export_web_bundle, export_web_gallery
from .volume_grid import VOLUME_MODES


def _parse_focus(value: str) -> tuple[float, float] | None:
    if value == "auto":
        return None
    try:
        x, y = map(float, value.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("focus must be auto or x,y") from exc
    if not math.isfinite(x) or not math.isfinite(y):
        raise argparse.ArgumentTypeError("focus coordinates must be finite")
    return x, y


def _add_scene_arguments(render: argparse.ArgumentParser, *, gallery: bool = False) -> None:
    if gallery:
        render.add_argument("--target", nargs=3, action="append", required=True, metavar=("ID", "NAME", "SAMPLE"),
                            help="Repeat for each target. SAMPLE is a photo or sample directory.")
        render.set_defaults(sample=None, starless=None, stars=None)
    else:
        render.add_argument("--sample", type=Path, required=True, help="Input photo or sample directory")
        render.add_argument("--starless", type=Path)
        render.add_argument("--stars", type=Path)
    render.add_argument("--target-type", choices=TARGET_TYPES, default="auto")
    render.add_argument("--engine", choices=("hd_cloud", "volume_r5"), default="hd_cloud")
    render.add_argument("--depth-range", type=float, default=0.85)
    render.add_argument("--cloud-thickness", type=float, default=0.24)
    render.add_argument("--depth-samples", type=int, default=16)
    render.add_argument("--volume-mode", choices=VOLUME_MODES, default="auto")
    render.add_argument("--grid-long-edge", type=int, default=384)
    render.add_argument("--depth-slices", type=int, default=96)
    render.add_argument("--gaia", "--use-gaia", action=argparse.BooleanOptionalAction, default=True,
                        help="Use catalog distances (Gaia DR3 and, in HD mode, Hipparcos)")
    render.add_argument("--prefer-starnet", action="store_true")
    render.add_argument("--seed", type=int, default=42)
    render.add_argument("--focus", type=_parse_focus, metavar="auto|x,y",
                        help="Nominal-plane coordinates, X in [-aspect, aspect] and Y up in [-1, 1]")
    render.add_argument("--width", type=int, default=1920, help="Output long edge (per eye for stereo)")
    render.add_argument("--aspect", choices=ASPECT_PRESETS, default="original")
    render.add_argument("--out-dir", type=Path, default=CameraExportConfig().out_dir)


def _run_batch(paths: list[Path]) -> int:
    cancel = Event()

    def progress(index: int, total: int, path: Path, stage: str, message: str) -> None:
        if stage != "render" or int(message.split("/")[0]) % 30 == 0:
            print(f"[{index}/{total}] {path.name} {stage} {message}".rstrip(), file=sys.stderr, flush=True)

    main = current_thread() is main_thread()
    if main:
        previous = signal.signal(signal.SIGINT, lambda *_: cancel.set())
    try:
        results = run_batch_projects(paths, on_progress=progress, cancel_event=cancel)
    finally:
        if main:
            signal.signal(signal.SIGINT, previous)
    if any(result.status == "cancelled" for result in results):
        return 130
    return int(any(result.status == "failed" for result in results))


def _camera_config(args):
    orbit = args.orbit_deg
    if orbit is None and args.camera == "turntable":
        orbit = 360.0
    return CameraExportConfig(
        args.camera, args.dolly, orbit, args.focus, args.duration, args.fps, args.width, args.out_dir,
        focus_b_xy=args.focus_b, aspect_preset=args.aspect, also_export_1080p=getattr(args, "also_1080p", False),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m deepskycraft.cli", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    render = sub.add_parser("render", help="Build and export a 3D flythrough")
    web = sub.add_parser("export-web", help="Export an offline WebGL2 viewer to <out-dir>/<sample>_web/")
    gallery = sub.add_parser("export-gallery", help="Export multiple targets with one shared offline WebGL2 viewer")
    gallery.add_argument("--default-id", help="Initial target ID (defaults to the first target)")
    for command in (render, web, gallery):
        _add_scene_arguments(command, gallery=command is gallery)
        templates = CAMERA_TEMPLATES if command is render else tuple(
            mode for mode in CAMERA_TEMPLATES if mode not in DESKTOP_CAMERAS
        )
        command.add_argument("--camera", choices=(*templates, "cinematic", "interstellar"), default="elliptical")
        command.add_argument("--dolly", type=float, default=0.46)
        command.add_argument("--orbit-deg", type=float, help="Default 14°, 27° for cloud_reveal and cloud_immersion, 360° for turntable, "
                            "15–60° for starship_voyage (default 45° for galaxies, 32° otherwise)")
        command.add_argument("--focus-b", type=_parse_focus, metavar="auto|x,y",
                             help="Secondary focus for dual_focus in the same nominal-plane coordinates")
        command.add_argument("--duration", type=float, default=10.0)
        command.add_argument("--fps", type=int, default=30)
    for command in (web, gallery):
        command.add_argument("--max-texture-edge", type=int, default=WebExportConfig().max_texture_edge)
        command.add_argument("--webp-quality", type=int, default=WebExportConfig().webp_quality)
        command.add_argument("--auto-tour", action=argparse.BooleanOptionalAction, default=True)
    render.add_argument("--also-1080p", action="store_true", help="Transcode a share MP4 from a larger master")
    stereo = sub.add_parser("stereo", help="Export a stereo PNG or looping Wiggle GIF")
    _add_scene_arguments(stereo)
    stereo.add_argument("--format", choices=("sbs", "cross_eye", "anaglyph", "wiggle"), required=True)
    stereo.add_argument("--eye-separation", type=float, default=StereoExportConfig().eye_separation)
    stereo.add_argument("--dolly", type=float, default=StereoExportConfig().dolly_fraction)
    stereo.add_argument("--wiggle-frames", type=int, default=StereoExportConfig().wiggle_frames)
    stereo.add_argument("--wiggle-fps", type=int, default=StereoExportConfig().wiggle_fps)
    batch = sub.add_parser("batch", help="Render DeepSkyCraft projects (.dscraft or legacy .ds3d.json) in order")
    batch.add_argument("projects", nargs="+", type=Path)
    ui = sub.add_parser("ui", help="Open the PySide6 workbench")
    ui.add_argument("--sample", type=Path, help="Open this photo or sample directory")
    ui.add_argument("--out-dir", type=Path, help="Default directory for workbench exports")
    argv = list(sys.argv[1:] if argv is None else argv)
    for i in range(len(argv) - 2, -1, -1):
        if argv[i] in ("--focus", "--focus-b") and argv[i + 1].startswith("-") and "," in argv[i + 1]:
            argv[i:i + 2] = [f"{argv[i]}={argv[i + 1]}"]
    args = parser.parse_args(argv)
    if args.command == "ui":
        from .ui.workbench import launch_workbench

        return launch_workbench(sample=args.sample, out_dir=args.out_dir)
    if args.command == "batch":
        return _run_batch(args.projects)

    scene_cfg = VolumeSceneConfig(
        args.sample, starless_path=args.starless, stars_path=args.stars, volume_mode=args.volume_mode,
        grid_long_edge=args.grid_long_edge, depth_slices=args.depth_slices, use_gaia=args.gaia,
        prefer_starnet=args.prefer_starnet, seed=args.seed, engine=args.engine, depth_range=args.depth_range,
        cloud_thickness=args.cloud_thickness, depth_samples=args.depth_samples, target_type=args.target_type,
    )
    def progress(done: int, total: int, stage: str) -> None:
        if stage != "render" or done % args.fps == 0 or done == total:
            print(f"{stage} {done}/{total}", file=sys.stderr, flush=True)

    try:
        if args.command in ("export-web", "export-gallery") and scene_cfg.engine != "hd_cloud":
            raise ValueError("请切换到“高清云层”引擎（--engine hd_cloud）再导出网页")
        if args.command == "export-gallery":
            camera = _camera_config(args)
            config = WebExportConfig(args.max_texture_edge, args.webp_quality, args.auto_tour)
            targets = []
            for target_id, name, sample in args.target:
                print(f"准备 {name}", file=sys.stderr, flush=True)
                prepared = prepare_volume_scene(replace(scene_cfg, sample_path=Path(sample)), on_progress=progress)
                targets.append(GalleryTargetSpec(target_id, name, prepared, camera))
            metrics = export_web_gallery(targets, args.out_dir, config, default_id=args.default_id)
            print(f"Gallery: {metrics['total_bytes'] / 1_000_000:.2f} MB", file=sys.stderr)
            for target_id, size in metrics["target_bytes"].items():
                print(f"  {target_id}: {size / 1_000_000:.2f} MB", file=sys.stderr)
            print(json.dumps(metrics, indent=2, allow_nan=False))
            return 0
        if getattr(args, "camera", None) in CLOUD_CAMERAS and scene_cfg.engine != "hd_cloud":
            raise ValueError("云间漫游、云体穿行、穿云追光和沉浸穿云需要高清云层（--engine hd_cloud）")
        scene = prepare_volume_scene(scene_cfg, on_progress=progress)
        if args.command == "stereo":
            cfg = StereoExportConfig(
                long_edge=args.width, aspect_preset=args.aspect, eye_separation=args.eye_separation,
                dolly_fraction=args.dolly, focus_xy=args.focus, wiggle_frames=args.wiggle_frames,
                wiggle_fps=args.wiggle_fps,
            )
            extension = "gif" if args.format == "wiggle" else "png"
            path = args.out_dir / f"{scene.sample_name}_{args.format}.{extension}"
            if args.format == "wiggle":
                path = export_wiggle_gif(scene, cfg, path)
            elif args.format == "anaglyph":
                path = export_anaglyph(scene, cfg, path)
            else:
                path = export_stereo_sbs(scene, cfg, path, cross_eye=args.format == "cross_eye")
            print(path)
            return 0
        cam_cfg = _camera_config(args)
        if args.command == "export-web":
            config = WebExportConfig(args.max_texture_edge, args.webp_quality, args.auto_tour)
            metrics = export_web_bundle(scene, cam_cfg, args.out_dir / f"{scene.sample_name}_web",
                                        config, on_progress=progress)
        else:
            metrics = export_scene_video(scene, cam_cfg, on_progress=progress)
    except (OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"Error: {exc}\n")
    print(json.dumps(metrics, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
