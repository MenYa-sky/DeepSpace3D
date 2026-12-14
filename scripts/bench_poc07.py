"""POC-07 Head-to-Head Benchmark: ModernGL vs wgpu-py on identical particle cloud."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from deepskycraft import (
    RenderConfig,
    RenderStats,
    build_baseline_particle_cloud,
    build_return_flythrough_path,
    load_sample_dir,
)
from deepskycraft.renderers import ModernGLRenderer, WgpuRenderer


def run_backend(renderer_cls, cloud, path, config: RenderConfig, out_dir: Path) -> tuple[RenderStats, dict[int, np.ndarray], str]:
    key_indices = {0, path.num_frames // 2, path.num_frames - 1}
    saved_frames: dict[int, np.ndarray] = {}

    with renderer_cls() as renderer:
        adapter_info = getattr(renderer, "adapter_info", "unknown")
        upload_ms = renderer.upload_scene(cloud)

        # Warm-up frame (not counted in steady-state stats)
        _ = renderer.render_frame(path.poses[0], config)

        frame_times: list[float] = []
        for idx, pose in enumerate(path.poses):
            t0 = time.perf_counter()
            frame = renderer.render_frame(pose, config)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            frame_times.append(dt_ms)
            if idx in key_indices:
                saved_frames[idx] = frame
                Image.fromarray(frame).save(out_dir / f"{renderer.backend_name}_frame_{idx:03d}.png")

        stats = RenderStats(
            backend=renderer.backend_name,
            num_particles=cloud.count,
            width=config.width,
            height=config.height,
            upload_ms=upload_ms,
            frame_times_ms=frame_times,
        )
        return stats, saved_frames, adapter_info


def main() -> None:
    parser = argparse.ArgumentParser(description="POC-07 ModernGL vs wgpu-py benchmark")
    parser.add_argument("--sample", default="datasets/samples/ngc7000", help="Sample directory")
    parser.add_argument("--max-dim", type=int, default=1280, help="Input downscale max dim")
    parser.add_argument("--particles", type=int, default=120_000, help="Particle count")
    parser.add_argument("--frames", type=int, default=30, help="Number of frames in flythrough")
    parser.add_argument("--width", type=int, default=1280, help="Render width")
    parser.add_argument("--height", type=int, default=720, help="Render height")
    parser.add_argument("--out", default="outputs/poc07", help="Output directory")
    args = parser.parse_args()

    out_dir = ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    image_set = load_sample_dir(ROOT / args.sample, max_dim=args.max_dim)
    cloud = build_baseline_particle_cloud(image_set, max_particles=args.particles, seed=42)
    path = build_return_flythrough_path(num_frames=args.frames, fov_y_deg=cloud.fov_y_deg)
    config = RenderConfig(width=args.width, height=args.height, softness=1.0, exposure=1.0)

    # Save reference composite resized to render size for visual inspection.
    ref_img = Image.fromarray((image_set.composite * 255.0).clip(0, 255).astype(np.uint8))
    ref_img.resize((args.width, args.height), Image.Resampling.LANCZOS).save(out_dir / "reference_composite.png")

    mgl_stats, mgl_frames, mgl_adapter = run_backend(ModernGLRenderer, cloud, path, config, out_dir)
    wgpu_stats, wgpu_frames, wgpu_adapter = run_backend(WgpuRenderer, cloud, path, config, out_dir)

    # Compare pixel consistency between backends at frame 0 and midpoint.
    mid_idx = path.num_frames // 2
    diff_f0 = np.abs(mgl_frames[0].astype(np.float32) - wgpu_frames[0].astype(np.float32))
    diff_mid = np.abs(mgl_frames[mid_idx].astype(np.float32) - wgpu_frames[mid_idx].astype(np.float32))

    # Also test 4K single-frame readiness (3840x2160).
    cfg_4k = RenderConfig(width=3840, height=2160, softness=1.0, exposure=1.0)
    t0 = time.perf_counter()
    with ModernGLRenderer() as r_mgl:
        r_mgl.upload_scene(cloud)
        _ = r_mgl.render_frame(path.poses[0], cfg_4k)
        t_start = time.perf_counter()
        f4k_mgl = r_mgl.render_frame(path.poses[mid_idx], cfg_4k)
        mgl_4k_ms = (time.perf_counter() - t_start) * 1000.0
    Image.fromarray(f4k_mgl).save(out_dir / "moderngl_4k_mid.png")

    with WgpuRenderer() as r_wgpu:
        r_wgpu.upload_scene(cloud)
        _ = r_wgpu.render_frame(path.poses[0], cfg_4k)
        t_start = time.perf_counter()
        f4k_wgpu = r_wgpu.render_frame(path.poses[mid_idx], cfg_4k)
        wgpu_4k_ms = (time.perf_counter() - t_start) * 1000.0
    Image.fromarray(f4k_wgpu).save(out_dir / "wgpu_4k_mid.png")

    summary = {
        "sample": image_set.name,
        "particles": cloud.count,
        "frames": path.num_frames,
        "resolution": f"{args.width}x{args.height}",
        "moderngl": {
            "adapter": mgl_adapter,
            "upload_ms": round(mgl_stats.upload_ms, 2),
            "avg_frame_ms": round(mgl_stats.avg_frame_ms, 2),
            "p95_frame_ms": round(mgl_stats.p95_frame_ms, 2),
            "fps": round(mgl_stats.fps, 2),
            "frame_4k_ms": round(mgl_4k_ms, 2),
        },
        "wgpu": {
            "adapter": wgpu_adapter,
            "upload_ms": round(wgpu_stats.upload_ms, 2),
            "avg_frame_ms": round(wgpu_stats.avg_frame_ms, 2),
            "p95_frame_ms": round(wgpu_stats.p95_frame_ms, 2),
            "fps": round(wgpu_stats.fps, 2),
            "frame_4k_ms": round(wgpu_4k_ms, 2),
        },
        "cross_backend_diff_uint8": {
            "frame_0_mae": round(float(diff_f0.mean()), 3),
            "frame_0_max": int(diff_f0.max()),
            "mid_frame_mae": round(float(diff_mid.mean()), 3),
            "mid_frame_max": int(diff_mid.max()),
        },
    }

    (out_dir / "benchmark_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
