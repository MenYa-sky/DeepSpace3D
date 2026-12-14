"""Render a cinematic nebula flythrough and export diagnostic images."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from deepskycraft import (
    ASPECT_PRESETS,
    CAMERA_TEMPLATES,
    CameraPath,
    HdCloudConfig,
    NebulaDepthConfig,
    NebulaParticleConfig,
    ParticleCloud,
    RenderConfig,
    RenderStats,
    SceneImageSet,
    StarField,
    VideoWriter,
    VolumeGridConfig,
    augment_surrounding_starfield,
    build_interstellar_flythrough_path,
    build_nebula_particle_cloud,
    build_return_flythrough_path,
    build_volume_orbit_path,
    estimate_nebula_depth_and_thickness,
    load_sample_dir,
    resolve_output_dimensions,
    save_depth_diagnostics,
)
from deepskycraft.camera_paths import _crop_camera_path, build_nasa_flythrough_path
from deepskycraft.renderers import WgpuRenderer
from deepskycraft.volumetric_nebula import build_volumetric_nebula

from deepskycraft.pipeline import (
    CameraExportConfig,
    PreparedVolumeScene,
    _MAX_VOLUME_WORKING_EDGE,
    _add_share_video,
    _build_camera_path,
    _check_output_directory,
    _crop_reference,
    _reconstruct_hd_cloud,
    _reconstruct_volume,
    _render_volume_video,
    _rgb8,
    _save_png,
    _scale_wcs,
)
from deepskycraft.project_io import atomic_write_json
from deepskycraft.video_export import _crop_fractions, _even_pixels

_LUMA_BT709 = np.array([[0.2126, 0.7152, 0.0722]], dtype=np.float32)
_DEFAULT_RENDER_LONG_EDGE = 1440
_HD_WORKING_EDGE = 2400
_CINEMATIC_CAMERAS = (*CAMERA_TEMPLATES[:-1], "cinematic")


def _parse_focus(value: str) -> tuple[float, float] | None:
    if value == "auto":
        return None
    try:
        x, y = map(float, value.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("focus must be auto or x,y") from exc
    if not (-1.0 <= x <= 1.0 and -1.0 <= y <= 1.0):
        raise argparse.ArgumentTypeError("focus coordinates must be in [-1, 1]")
    return x, y


def _render_size(
    original: tuple[int, int], max_dim: int, width: int, height: int
) -> tuple[int, int]:
    src_width, src_height = original
    if width:
        return width, height or _even_pixels(width * src_height / src_width)
    if height:
        return _even_pixels(height * src_width / src_height), height
    long_edge = min(max_dim, max(original))
    long_edge -= long_edge % 2
    scale = long_edge / max(original)
    return _even_pixels(src_width * scale), _even_pixels(src_height * scale)


def _prepare_scene(sample: Path, args: argparse.Namespace) -> tuple[SceneImageSet, np.ndarray, tuple[int, int]]:
    load_limit = max(args.max_dim, args.width, args.height)
    if args.mode == "volume_r5":
        load_limit = min(load_limit, _MAX_VOLUME_WORKING_EDGE)
    hd_cloud = args.mode == "hd_cloud"
    if hd_cloud:
        load_limit = args.max_dim
    image_set = load_sample_dir(sample, max_dim=load_limit)
    assert image_set.source_path is not None
    loaded_size = (image_set.width, image_set.height)
    volumetric = args.mode in ("volumetric_r3", "volume_r5")
    render_limit = min(args.max_dim, _DEFAULT_RENDER_LONG_EDGE) if volumetric else args.max_dim
    with Image.open(image_set.source_path) as source:
        if args.aspect != "original":
            long_edge = args.width or args.height or min(render_limit, max(source.size))
            render_size = resolve_output_dimensions(source.width / source.height, args.aspect, long_edge)
            # Reconstruct the full photo and crop the camera projection at export.
            source.thumbnail((3840, 3840), Image.Resampling.LANCZOS)
            return image_set, np.asarray(source.convert("RGB")), render_size
        render_size = _render_size(source.size, render_limit, args.width, args.height)
        working_size = render_size
        if volumetric or hd_cloud:
            # Use the video aspect for reconstruction and star projection.
            working_edge = max(max(loaded_size), max(render_size))
            if args.mode == "volume_r5":
                working_edge = min(working_edge, _MAX_VOLUME_WORKING_EDGE)
            elif hd_cloud:
                working_edge = max(loaded_size)
            scale = working_edge / max(render_size)
            working_size = tuple(max(1, round(dim * scale)) for dim in render_size)
        if working_size != loaded_size or working_size != render_size:
            rgb = source.convert("RGB")
            if working_size != loaded_size:
                resized = rgb.resize(working_size, Image.Resampling.LANCZOS)
                image_set.composite = np.asarray(resized, dtype=np.float32) / 255.0
            reference = np.asarray(rgb.resize(render_size, Image.Resampling.LANCZOS))
        else:
            reference = _rgb8(image_set.composite)

    for layer_name in ("starless", "stars"):
        layer = getattr(image_set, layer_name)
        if layer is not None and layer.shape[:2] != working_size[::-1]:
            resized = Image.fromarray(_rgb8(layer)).resize(working_size, Image.Resampling.LANCZOS)
            setattr(image_set, layer_name, np.asarray(resized, dtype=np.float32) / 255.0)
    return image_set, reference, render_size


def _template_path(
    scene: PreparedVolumeScene, aspect: float, args: argparse.Namespace,
) -> tuple[CameraPath, tuple[float, float], tuple[float, float], float]:
    focus = scene.auto_focus_xy if args.focus is None else (args.focus[0] * scene.aspect, args.focus[1])
    focus_b = scene.auto_focus_b_xy if args.focus_b is None else (args.focus_b[0] * scene.aspect, args.focus_b[1])
    orbit = args.orbit_deg or (360.0 if args.camera == "turntable" else 14.0)
    config = CameraExportConfig(
        camera_mode=args.camera, duration_sec=args.frames / args.fps, fps=args.fps,
        dolly_fraction=0.46 if args.dolly is None else args.dolly, orbit_deg=orbit,
        focus_xy=focus, focus_b_xy=focus_b, aspect_preset=args.aspect,
    )
    path, _ = _build_camera_path(scene, config, aspect, pullback_scale=args.pullback_scale)
    return path, focus, focus_b, orbit


def _render_hd_video(
    out_dir: Path, image_set: SceneImageSet, reference: np.ndarray,
    size: tuple[int, int], args: argparse.Namespace,
) -> dict[str, object]:
    width, height = size
    config = HdCloudConfig()

    def progress(done: int, total: int, stage: str) -> None:
        if stage == "render" and (done % args.fps == 0 or done == total):
            print(f"Rendered {done}/{total} frames", flush=True)
        elif stage in ("astrometry", "separate", "reconstruct", "upload"):
            print(stage, flush=True)

    scene, gaia_sources_loaded = _reconstruct_hd_cloud(
        image_set, reference, config, use_gaia=args.use_gaia, on_progress=progress,
    )
    cloud = scene.volume
    path, focus, focus_b, orbit = _template_path(scene, width / height, args)
    if args.aspect != "original":
        reference = _crop_reference(reference, scene.aspect, size)
    stars = scene.stars
    if args.camera == "turntable":
        stars = augment_surrounding_starfield(stars, aspect=cloud.aspect, fov_y_deg=cloud.fov_y_deg)
    metrics = _render_volume_video(
        out_dir, image_set.name, reference, cloud, stars, path,
        center_peak_crop=args.camera != "turntable", sprites=scene.sprites, on_progress=progress,
    )
    if args.camera == "dual_focus":
        metrics["focus_b_xy"] = focus_b
    metrics.update(
        working_size=(image_set.width, image_set.height), depth_samples=config.depth_samples,
        foreground_samples=config.foreground_samples, mesh_long_edge=config.mesh_long_edge,
        build_cloud_sec=scene.build_volume_sec, focus_xy=focus, camera_mode=args.camera,
        dolly_fraction=args.dolly, orbit_deg=orbit, peak_eye=path.poses[path.num_frames // 2].eye,
        wcs_solver=scene.wcs_solver, gaia_sources_loaded=gaia_sources_loaded,
        gaia_matched_stars=scene.gaia_matched_stars, hipparcos_matched_stars=scene.hipparcos_matched_stars,
    )
    return metrics


def _render_video(
    out_dir: Path,
    sample_name: str,
    reference: np.ndarray,
    cloud: ParticleCloud,
    path: CameraPath,
    stars: StarField | None = None,
) -> dict[str, object]:
    height, width = reference.shape[:2]
    peak_index = path.num_frames // 2
    config = RenderConfig(width=width, height=height, normalize_alpha=True)
    video_path = out_dir / f"{sample_name}_flythrough.mp4"
    key_frames = (
        (0, "frame_000.png"),
        (peak_index, "frame_mid.png"),
        (path.num_frames - 1, "frame_last.png"),
    )
    if stars is not None:
        config.alpha_floor = 0.12
        config.dolly_size_boost = 0.0  # Preserve the tighter filament splats during the push-in.
        key_frames = (
            (0, "frame_000.png"),
            *((i, f"frame_{i:03d}.png") for i in (path.num_frames // 4, peak_index)),
            (path.num_frames - 1, "frame_last.png"),
        )
    luma_jumps: list[float] = []
    last_luma: np.ndarray | None = None
    max_black_pixels = 0

    with WgpuRenderer() as renderer:
        upload_ms = renderer.upload_scene(cloud, stars)
        stats = RenderStats(renderer.backend_name, cloud.count, width, height, upload_ms)
        print(f"{renderer.adapter_info}: {cloud.count:,} particles, {width}x{height}, "
              f"{path.num_frames} frames @ {path.fps} fps", flush=True)
        start = time.perf_counter()
        with VideoWriter(video_path, width, height, path.fps) as video:
            for index, pose in enumerate(path.poses):
                render_start = time.perf_counter()
                frame = renderer.render_frame(pose, config)
                stats.frame_times_ms.append((time.perf_counter() - render_start) * 1000)
                video.write_frame(frame)

                for key_index, name in key_frames:
                    if index == key_index:
                        _save_png(out_dir / name, Image.fromarray(frame))
                if stars is not None and sample_name.casefold() == "ngc7000" and index == peak_index:
                    # Keep native video pixels around the bottom-right Cygnus Wall.
                    crop = frame[round(0.53 * height):, round(0.57 * width):]
                    _save_png(out_dir / f"cygnus_wall_crop_f{index:03d}.png", Image.fromarray(crop))
                if index == 0:
                    first_frame = frame

                luma = cv2.transform(frame.astype(np.float32), _LUMA_BT709)
                max_black_pixels = max(max_black_pixels, luma.size - cv2.countNonZero(luma))
                if last_luma is not None:
                    luma_jumps.append(cv2.mean(cv2.absdiff(luma, last_luma))[0])
                last_luma = luma
                if (index + 1) % path.fps == 0 or index + 1 == path.num_frames:
                    print(f"Rendered {index + 1}/{path.num_frames} frames", flush=True)
        total_render_sec = time.perf_counter() - start

    ref_error = first_frame.astype(np.float32) - reference
    ref_mse = float(np.mean(ref_error**2))
    metrics = {
        "resolution": f"{width}x{height}",
        "num_particles": cloud.count,
        "frames": path.num_frames,
        "fps": path.fps,
        "avg_frame_ms": stats.avg_frame_ms,
        "p95_frame_ms": stats.p95_frame_ms,
        "total_render_sec": total_render_sec,
        "frame0_vs_ref_mae": float(np.abs(ref_error).mean()),
        "frame0_vs_ref_psnr_db": 10 * math.log10(255**2 / ref_mse) if ref_mse else None,
        "frame0_vs_last_mae": float(np.abs(first_frame.astype(np.float32) - frame).mean()),
        "mean_frame_to_frame_luma_jump": float(np.mean(luma_jumps)),
        "max_frame_to_frame_luma_jump": max(luma_jumps),
        "max_black_pixels_per_frame": max_black_pixels,
    }
    if stars is not None:
        metrics["num_stars"] = stars.count
        metrics["foreground_stars"] = int(np.count_nonzero(stars.positions[:, 2] >= 0.55))
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("volumetric_r3", "round2", "volume_r5", "hd_cloud"),
                        default="volumetric_r3")
    parser.add_argument("--sample", type=Path, default=Path("datasets/samples/ngc7000"))
    parser.add_argument("--max-dim", type=int,
                        help="Input long edge (hd_cloud: 2400, volumetric_r3: 2200, round2: 1440, volume_r5: 2048)")
    parser.add_argument("--width", type=int, default=0,
                        help="Even render width (long edge with --aspect), or 0 for automatic")
    parser.add_argument("--height", type=int, default=0, help="Even render height, or 0 for automatic")
    parser.add_argument("--aspect", choices=ASPECT_PRESETS, default="original")
    parser.add_argument("--also-1080p", action="store_true", help="Transcode a share MP4 from a larger master")
    parser.add_argument("--frames", type=int,
                        help="Frame count (cinematic templates: 300, interstellar/turntable: 360, orbit/R3: 180, round2: 150)")
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--preset", choices=("auto", "emission", "reflection", "dark_dust"),
                        help="Depth preset for round2")
    parser.add_argument("--base-particles", type=int, help="Base particle count for round2")
    parser.add_argument("--detail-particles", type=int, help="Detail particle count for round2")
    parser.add_argument("--dolly", type=float, help="Fraction of starting distance to travel")
    parser.add_argument("--volume-mode", choices=("auto", "field", "shell", "pillar"), default="auto",
                        help="Volume reconstruction model for volume_r5 (default: auto)")
    parser.add_argument("--camera", choices=(*CAMERA_TEMPLATES, "cinematic", "interstellar", "orbit"),
                        default="elliptical", help="Camera trajectory for hd_cloud or volume_r5")
    gaia = parser.add_mutually_exclusive_group()
    gaia.add_argument("--use-gaia", dest="use_gaia", action="store_true", default=True,
                      help="Use offline WCS and Gaia DR3 depths, with Hipparcos in hd_cloud (default)")
    gaia.add_argument("--no-gaia", dest="use_gaia", action="store_false",
                      help="Use estimated star depths in volume_r5 and hd_cloud")
    parser.add_argument("--focus", type=_parse_focus, default="auto", metavar="auto|x,y",
                        help="Focus with x,y in [-1, 1] and Y up")
    parser.add_argument("--focus-b", type=_parse_focus, metavar="auto|x,y",
                        help="Secondary focus for dual_focus, with x,y in [-1, 1] and Y up")
    parser.add_argument("--orbit-deg", type=float,
                        help="Azimuth sweep in degrees (cinematic: 14, orbit: 18, turntable: 360)")
    parser.add_argument("--pullback-scale", type=float, default=0.62,
                        help="Fraction of the maximum interior turntable radius (default: 0.62)")
    parser.add_argument("--edge-feather", type=float, default=-1.0,
                        help="Volume_r5 edge taper as a fraction of each axis (-1: automatic)")
    parser.add_argument("--out", "--out-dir", type=Path, help="Output directory")
    argv = sys.argv[1:]
    # argparse treats negative comma-separated values as options unless joined with '='.
    for i in range(len(argv) - 2, -1, -1):
        if argv[i] in ("--focus", "--focus-b") and argv[i + 1].startswith("-") and "," in argv[i + 1]:
            argv[i:i + 2] = [f"{argv[i]}={argv[i + 1]}"]
    args = parser.parse_args(argv)
    volumetric = args.mode == "volumetric_r3"
    raymarch = args.mode == "volume_r5"
    hd_cloud = args.mode == "hd_cloud"
    if args.max_dim is None:
        args.max_dim = {"hd_cloud": _HD_WORKING_EDGE, "volume_r5": 2048, "volumetric_r3": 2200}.get(
            args.mode, _DEFAULT_RENDER_LONG_EDGE,
        )
    if args.frames is None:
        if (raymarch or hd_cloud) and args.camera in _CINEMATIC_CAMERAS:
            args.frames = 300
        elif (raymarch or hd_cloud) and args.camera in ("interstellar", "turntable"):
            args.frames = 360
        else:
            args.frames = 180 if volumetric or raymarch else 150
    if args.dolly is None:
        if hd_cloud:
            args.dolly = 0.46
        elif not raymarch:
            args.dolly = 0.52 if volumetric else 0.26
        elif args.camera == "orbit":
            args.dolly = 0.72
    if args.out is None:
        args.out = Path({
            "volume_r5": "outputs/poc_round5_volume",
            "volumetric_r3": "outputs/poc_round4",
            "round2": "outputs/poc_round2",
            "hd_cloud": "outputs/poc_hd_cloud/ngc7000_hd",
        }[args.mode])

    if args.max_dim < 2 or any(dim < 0 or dim % 2 for dim in (args.width, args.height)):
        parser.error("--max-dim must be at least 2 and explicit dimensions must be positive and even")
    if args.frames < 2 or args.fps < 1:
        parser.error("--frames must be at least 2 and --fps must be positive")
    if args.dolly is not None and not 0.0 <= args.dolly < 1.0:
        parser.error("--dolly must be in [0, 1)")
    if (volumetric or raymarch or hd_cloud) and any(
        value is not None for value in (args.preset, args.base_particles, args.detail_particles)
    ):
        parser.error("--preset, --base-particles, and --detail-particles require --mode round2")
    if ((args.base_particles is not None and args.base_particles < 1)
            or (args.detail_particles is not None and args.detail_particles < 0)):
        parser.error("--base-particles must be positive and --detail-particles cannot be negative")
    if args.focus is not None and (not (raymarch or hd_cloud) or args.camera == "orbit"):
        parser.error("manual --focus requires a supported volume_r5 or hd_cloud camera")
    if args.focus_b is not None and (not (raymarch or hd_cloud) or args.camera != "dual_focus"):
        parser.error("manual --focus-b requires --camera dual_focus in volume_r5 or hd_cloud")
    if hd_cloud and args.camera not in (*CAMERA_TEMPLATES, "cinematic"):
        parser.error("--mode hd_cloud requires a camera template")
    if not (raymarch or hd_cloud) and args.camera in CAMERA_TEMPLATES[1:-1]:
        parser.error("the selected camera template requires --mode volume_r5 or hd_cloud")
    if raymarch or hd_cloud:
        if args.camera in _CINEMATIC_CAMERAS and args.dolly is not None and args.dolly > 0.6:
            parser.error("cinematic templates require --dolly in [0, 0.6]")
        if args.orbit_deg is not None and not 0.0 < args.orbit_deg < math.inf:
            parser.error("--orbit-deg must be positive and finite")
        if not 0.0 < args.pullback_scale < math.inf:
            parser.error("--pullback-scale must be positive and finite")
        if args.edge_feather != -1.0 and not 0.0 <= args.edge_feather <= 0.45:
            parser.error("--edge-feather must be -1 for automatic or in [0, 0.45]")
        if args.camera == "turntable" and args.frames < 4:
            parser.error("--frames must be at least 4 for a turntable")

    sample = (ROOT / args.sample).resolve()
    out_dir = (ROOT / args.out).resolve()
    try:
        _check_output_directory(out_dir, sample)
    except ValueError as exc:
        parser.error(str(exc))

    image_set, reference, size = _prepare_scene(sample, args)
    aspect = size[0] / size[1]
    out_dir.mkdir(parents=True, exist_ok=True)

    def finish(metrics: dict[str, object]) -> None:
        master = out_dir / f"{image_set.name}_flythrough.mp4"
        metrics.update(aspect_preset=args.aspect, video_path=str(master))
        _add_share_video(metrics, master, size, args.also_1080p)
        _write_metrics(out_dir, metrics)

    if hd_cloud:
        finish(_render_hd_video(out_dir, image_set, reference, size, args))
        return
    if raymarch:
        edge_feather = args.edge_feather
        if edge_feather == -1.0:
            edge_feather = 0.14 if args.camera == "turntable" else 0.0
        grid_config = VolumeGridConfig(mode=args.volume_mode, edge_feather=edge_feather)
        def report_build(_done: int, _total: int, stage: str) -> None:
            messages = {
                "astrometry": "Solving image WCS and matching Gaia DR3",
                "separate": f"Separating stars from {image_set.width}x{image_set.height} input",
                "reconstruct": "Building the emission and absorption grids",
            }
            if stage in messages:
                print(messages[stage], flush=True)

        scene, gaia_sources_loaded = _reconstruct_volume(
            image_set, reference, grid_config, use_gaia=args.use_gaia, on_progress=report_build,
        )
        volume = scene.volume
        focus_xy = (0.0, 0.0)
        focus_b = None
        orbit_deg = None
        if args.camera in (*_CINEMATIC_CAMERAS, "turntable"):
            path, focus_xy, focus_b, orbit_deg = _template_path(scene, aspect, args)
        elif args.camera == "orbit":
            orbit_deg = args.orbit_deg or 18.0
            path = build_volume_orbit_path(
                num_frames=args.frames, fps=args.fps, fov_y_deg=grid_config.fov_y_deg,
                dolly_fraction=args.dolly, orbit_x_deg=orbit_deg,
            )
        else:
            focus_xy = scene.auto_focus_xy if args.focus is None else (args.focus[0] * scene.aspect, args.focus[1])
            penetration = {} if args.dolly is None else {"penetration_fraction": args.dolly}
            path = build_interstellar_flythrough_path(
                num_frames=args.frames, fps=args.fps, fov_y_deg=grid_config.fov_y_deg,
                focus_xy=focus_xy, **penetration,
            )
        if args.aspect != "original":
            reference = _crop_reference(reference, scene.aspect, size)
            if args.camera in ("interstellar", "orbit"):
                path = _crop_camera_path(path, _crop_fractions(scene.aspect, aspect)[1])
        stars = scene.stars
        if args.camera in ("interstellar", "turntable"):
            stars = augment_surrounding_starfield(stars, aspect=volume.aspect, fov_y_deg=volume.fov_y_deg)
        def report_render(done: int, total: int, stage: str) -> None:
            if stage == "render" and (done % args.fps == 0 or done == total):
                print(f"Rendered {done}/{total} frames", flush=True)

        metrics = _render_volume_video(
            out_dir, image_set.name, reference, volume, stars, path,
            center_peak_crop=args.camera in (*_CINEMATIC_CAMERAS, "interstellar"),
            native_photometry=scene._native_photometry, on_progress=report_render,
        )
        if args.camera == "dual_focus":
            metrics["focus_b_xy"] = focus_b
        metrics.update(
            volume_mode=grid_config.mode, resolved_volume_mode=volume.mode, camera_mode=args.camera,
            orbit_deg=orbit_deg, edge_feather=grid_config.edge_feather, build_volume_sec=scene.build_volume_sec,
            focus_xy=focus_xy, wcs_solver=scene.wcs_solver, gaia_sources_loaded=gaia_sources_loaded,
            gaia_matched_stars=scene.gaia_matched_stars,
            render_size=reference.shape[1::-1], working_size=(image_set.width, image_set.height),
        )
        finish(metrics)
        return
    stars = None
    if volumetric:
        layers = separate_stars_and_nebula(image_set)
        volume = build_volumetric_nebula(layers.starless)
        cloud, stars = volume.cloud, layers.stars
        path = build_nasa_flythrough_path(
            num_frames=args.frames, fov_y_deg=cloud.fov_y_deg, dolly_fraction=args.dolly, fps=args.fps,
        )
        for name, rgb in (
            ("starless.png", layers.starless),
            ("stars_only.png", layers.stars_rgb),
            ("bg_inpainted.png", volume.bg_filled_starless),
        ):
            _save_png(out_dir / name, Image.fromarray(_rgb8(rgb)))
    else:
        depth_source = image_set.starless if image_set.starless is not None else image_set.composite
        maps = estimate_nebula_depth_and_thickness(depth_source, NebulaDepthConfig(preset=args.preset or "auto"))
        particle_config = NebulaParticleConfig(
            base_particles=args.base_particles if args.base_particles is not None else 80_000,
            detail_particles=args.detail_particles if args.detail_particles is not None else 160_000,
        )
        cloud = build_nebula_particle_cloud(image_set, maps, particle_config)
        path = build_return_flythrough_path(
            num_frames=args.frames, fov_y_deg=cloud.fov_y_deg, dolly_fraction=args.dolly, fps=args.fps,
        )
        save_depth_diagnostics(maps, out_dir)
    if args.aspect != "original":
        source_aspect = image_set.width / image_set.height
        reference = _crop_reference(reference, source_aspect, size)
        path = _crop_camera_path(path, _crop_fractions(source_aspect, aspect)[1])
    if not volumetric:
        _save_png(out_dir / "reference_original.png", Image.fromarray(reference))
    metrics = _render_video(out_dir, image_set.name, reference, cloud, path, stars)
    if volumetric:
        metrics["input_resolution"] = f"{image_set.width}x{image_set.height}"
    finish(metrics)


def _write_metrics(out_dir: Path, metrics: dict[str, object]) -> None:
    report = json.dumps(metrics, indent=2, allow_nan=False)
    atomic_write_json(out_dir / "metrics.json", metrics)
    print(report, flush=True)


if __name__ == "__main__":
    main()
