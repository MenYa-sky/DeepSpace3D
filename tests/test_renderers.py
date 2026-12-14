"""Smoke tests for ModernGL and wgpu-py particle renderers (POC-07)."""

from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from deepskycraft import (
    RenderConfig,
    build_baseline_particle_cloud,
    build_return_flythrough_path,
    load_sample_dir,
)
from deepskycraft.renderers import ModernGLRenderer, WgpuRenderer


def test_moderngl_and_wgpu_match_on_same_scene() -> None:
    image_set = load_sample_dir(ROOT / "datasets" / "samples" / "ngc7000", max_dim=256)
    cloud = build_baseline_particle_cloud(image_set, max_particles=5000, seed=7)
    path = build_return_flythrough_path(num_frames=5, fov_y_deg=cloud.fov_y_deg)
    cfg = RenderConfig(width=320, height=200, softness=1.0, exposure=1.0)

    with ModernGLRenderer() as mgl:
        mgl.upload_scene(cloud)
        img_mgl = mgl.render_frame(path.poses[0], cfg)

    with WgpuRenderer() as wg:
        wg.upload_scene(cloud)
        img_wgpu = wg.render_frame(path.poses[0], cfg)

    assert img_mgl.shape == (200, 320, 3) and img_mgl.dtype == np.uint8
    assert img_wgpu.shape == (200, 320, 3) and img_wgpu.dtype == np.uint8
    assert img_mgl.mean() > 1.0, "ModernGL output appears blank"
    assert img_wgpu.mean() > 1.0, "wgpu output appears blank"

    mae = float(np.abs(img_mgl.astype(np.float32) - img_wgpu.astype(np.float32)).mean())
    assert mae < 2.5, f"Backends diverged too much: MAE={mae:.3f}"
