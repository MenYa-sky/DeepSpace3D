"""Coverage, disconnected geometry, and GPU compositing for wide-field voyages."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Event
import time

import numpy as np
from PIL import Image
import pytest

from deepskycraft import (
    CameraPose, MultiplaneRenderConfig, StarField, WgpuMultiplaneRenderer, build_multiplane_nebula,
    build_nebula_canyon_path, default_camera_z, is_widefield_nebula, pipeline,
)
from deepskycraft.camera_paths import _poses_within_frustum
from deepskycraft.multiplane_nebula import _srgb_to_linear
from deepskycraft.renderers.wgpu_multiplane_renderer import _layer_mesh, _star_order


@pytest.fixture
def photo_rgb():
    y, x = np.mgrid[-1:1:180j, -1:1:270j]
    warm = np.exp(-((x + 0.41 + 0.10 * np.sin(4 * y)) / 0.23)**2)
    cool = np.exp(-((x - 0.35) / 0.46)**2)
    dust = np.exp(-((x + 0.17 + 0.07 * np.cos(8 * y)) / 0.05)**2 - (y / 0.60)**4)
    detail = 0.016 * np.sin(67 * x + 18 * y) * np.sin(41 * y)
    return (0.075 + (1.0 - 0.90 * dust[..., None]) * (warm[..., None] * (0.72, 0.39, 0.12)
            + cool[..., None] * (0.12, 0.31, 0.64) + detail[..., None])).astype(np.float32)


def _stars(*depths):
    count = len(depths)
    positions = np.zeros((count, 3), np.float32)
    positions[:, 2] = depths
    return StarField(positions, np.ones_like(positions), np.full(count, 0.055, "f"), np.full(count, 0.40, "f"),
                     np.ones(count, "f"), np.zeros(count, "B"), 42)


def test_perimeter_emission_routes_only_widefield_nebulae(photo_rgb):
    assert is_widefield_nebula(photo_rgb, "emission")
    assert not is_widefield_nebula(photo_rgb, "galaxy")
    assert not is_widefield_nebula(photo_rgb, "remnant")
    isolated = np.pad(photo_rgb, ((60, 60), (60, 60), (0, 0)), constant_values=0.075)
    assert not is_widefield_nebula(isolated, "emission")


def test_layers_inpaint_the_dust_and_warm_cores_and_align_the_home_rays(photo_rgb):
    cloud = build_multiplane_nebula(photo_rgb, max_edge=240)
    deep, cool, warm, dust = cloud.layers
    assert [(layer.name, layer.depth_z) for layer in cloud.layers] == [
        ("deep_base", -0.58), ("cool_cavity", -0.20), ("warm_ridge", 0.16), ("front_dust", 0.46),
    ]
    assert all(layer.rgb.shape == (160, 240, 3) for layer in cloud.layers)
    assert np.all(deep.alpha == 1)
    assert 0.60 < dust.alpha.max() <= 0.88
    assert warm.alpha.max() > 0.78 and cool.alpha.max() > 0.72
    dark_core = dust.alpha > 0.55
    assert np.mean(deep.rgb[dark_core]) > 3 * np.mean(dust.rgb[dark_core])
    warm_core = warm.alpha > 0.65
    assert np.mean(deep.rgb[warm_core, 2]) > np.mean(deep.rgb[warm_core, 0])
    home_z = default_camera_z()
    for layer in cloud.layers:
        assert all(plane.dtype == np.float32 and np.isfinite(plane).all() for plane in (layer.rgb, layer.alpha, layer.relief))
        assert np.ptp(layer.relief) > 0.03 and np.abs(layer.relief).max() <= 0.075
        verts, _ = _layer_mesh(layer, cloud.aspect, home_z, 0.18)
        unprojected = verts[:, :2] / (1 - verts[:, 2:3] / home_z)
        np.testing.assert_allclose(unprojected, np.column_stack(((2 * verts[:, 3] - 1) * cloud.aspect,
                                                                1 - 2 * verts[:, 4])), atol=5e-7)
    assert all(a.depth_z + a.relief.max() < b.depth_z + b.relief.min() for a, b in zip(cloud.layers, cloud.layers[1:]))


def test_glow_reconstruction_preserves_aligned_photo_and_restores_detail(photo_rgb):
    cloud = build_multiplane_nebula(photo_rgb)
    combined = np.zeros_like(photo_rgb)
    for layer in cloud.layers:
        alpha = layer.alpha[..., None]
        combined = combined * (1 - alpha) + _srgb_to_linear(layer.rgb) * alpha
    np.testing.assert_allclose(combined, _srgb_to_linear(photo_rgb), atol=5e-7)
    np.testing.assert_allclose(cloud.layers[-1].rgb, 0.08 * photo_rgb, atol=1e-7)
    alternate = build_multiplane_nebula(photo_rgb, seed=17)
    difference = cloud.layers[0].rgb - alternate.layers[0].rgb
    assert 0.005 < np.abs(difference).max() < 0.15


def test_canyon_dive_and_sweep_are_continuous():
    path = build_nebula_canyon_path(1001, sweep_deg=35)
    eyes = np.array([pose.eye for pose in path.poses])
    dirs = np.array([pose.target for pose in path.poses]) - eyes
    angles = np.rad2deg(np.arctan2(dirs[:, 0], -dirs[:, 2]))
    fovs = [pose.fov_y_deg for pose in path.poses]
    np.testing.assert_array_equal(eyes[0], [0, 0, default_camera_z()])
    assert path.poses[0].target == (0, 0, 0)
    assert eyes[400, 2] == pytest.approx(0.55 * default_camera_z())
    assert eyes[-1, 2] == pytest.approx(0.495 * default_camera_z()) and np.all(np.diff(eyes[:, 2]) < 0)
    assert np.ptp(angles) == pytest.approx(35)
    assert fovs[0] == 45 and max(fovs) == pytest.approx(52, abs=0.1)
    assert np.max(np.abs(np.diff(eyes, n=2, axis=0))) < 0.001


@pytest.mark.parametrize("aspect", [1.5, 2 / 3])
def test_canyon_honors_the_entire_starship_angle_control(aspect):
    for sweep in (15, 28, 32, 45, 60):
        poses = build_nebula_canyon_path(41, aspect=aspect, sweep_deg=sweep).poses
        dirs = np.array([pose.target for pose in poses]) - np.array([pose.eye for pose in poses])
        angles = np.rad2deg(np.arctan2(dirs[:, 0], -dirs[:, 2]))
        assert np.ptp(angles) == pytest.approx(sweep)


def test_widefield_uses_prepared_geometry_for_live_and_full_resolution(tmp_path, photo_rgb):
    path = tmp_path / "ngc7000.png"
    Image.fromarray(np.uint8(255 * photo_rgb)).save(path)
    cfg = pipeline.VolumeSceneConfig(path, use_gaia=False, target_type="emission")
    original = pipeline.prepare_volume_scene(cfg)
    assert original._widefield_starship
    cloud = original._starship_scene.volume
    preview = original._build_starship_scene(working_edge=128).volume
    for name, delta in (("depth", (0.2, 0)), ("thickness", (0, -0.16))):
        edit = pipeline.LocalEdit(0.5, 0.5, 0.16, *delta)
        edited = pipeline.apply_local_edits_to_scene(original, [edit])
        for a, b in ((cloud, edited._starship_scene.volume),
                     (preview, edited._build_starship_scene(working_edge=128).volume)):
            assert np.max(np.abs(a.layers[2].relief - b.layers[2].relief)) > 0.001, name
            np.testing.assert_array_equal(a.layers[2].rgb, b.layers[2].rgb)

    plane = tmp_path / "map.png"
    Image.fromarray(np.full((80, 90), 245, dtype=np.uint8)).save(plane)
    for change in (dict(cavity_mode=True), dict(depth_range=0.05), dict(depth_map_path=plane),
                   dict(thickness_map_path=plane), dict(cloud_thickness=0), dict(cloud_thickness=0.6)):
        scene = pipeline.prepare_volume_scene(replace(cfg, **change))
        other = scene._starship_scene.volume
        assert np.max(np.abs(cloud.layers[2].relief - other.layers[2].relief)) > 1e-5, change
        assert other.layers[0].depth_z == cloud.layers[0].depth_z
        if "cloud_thickness" in change:
            assert other.layers[3].depth_z != cloud.layers[3].depth_z
        for a, b in zip(other.layers, other.layers[1:]):
            assert a.depth_z + a.relief.max() < b.depth_z + b.relief.min()


def test_star_bands_use_back_to_front_order_and_include_boundary_stars():
    depths = np.array([0.87, -0.20, -1.6, 0.4, -0.58, 0.16, 0.46], dtype=np.float32)
    order, offsets = _star_order(depths, np.array([-0.58, -0.20, 0.16, 0.46]))
    np.testing.assert_array_equal(order, [2, 4, 1, 5, 3, 6, 0])
    np.testing.assert_array_equal(offsets, [0, 1, 2, 3, 5, 7])


def test_gpu_dust_occludes_background_stars_and_slides_off_the_glow(photo_rgb):
    cloud = build_multiplane_nebula(photo_rgb)
    deep, cool, warm, dust = cloud.layers
    zero = np.zeros_like(deep.alpha)
    blue = np.full_like(deep.rgb, (0.04, 0.13, 0.45))
    stripe = np.zeros_like(zero)
    stripe[:, 116:154] = 0.88
    cloud = replace(cloud, layers=(replace(deep, rgb=blue, relief=zero), replace(cool, alpha=zero),
                                   replace(warm, alpha=zero), replace(dust, rgb=blue * 0, alpha=stripe, relief=zero)))
    cfg = MultiplaneRenderConfig(161, 107)
    home = CameraPose((0, 0, default_camera_z()), (0, 0, 0))
    side = CameraPose((0.59, 0, 2.0), (0, 0, -0.4))
    y, x = cfg.height // 2, cfg.width // 2
    with WgpuMultiplaneRenderer() as renderer:
        levels = []
        for field in (_stars(), _stars(0.32), _stars(1.1), _stars(-1.35)):
            renderer.upload_scene(cloud, field)
            levels.append(renderer.render_frame(home, cfg)[y, x].astype(int))
        assert levels[2][0] - levels[0][0] > 1.8 * (levels[1][0] - levels[0][0]) > 0
        np.testing.assert_array_equal(levels[3], levels[0])
        assert renderer.render_frame(side, cfg)[y, x, 2] > levels[0][2] + 55
        fades = [renderer.render_frame(CameraPose((0, 0, dust.depth_z + d), (0, 0, 0)), cfg)[y, x, 2]
                 for d in (0.65, 0.48, 0.32, 0.2, 0.12, -0.05)]
    assert fades[0] < fades[1] < fades[2] < fades[3] < fades[4] == fades[5]


@pytest.mark.parametrize("sweep", [35, 60])
def test_gpu_canyon_stays_inside_the_photo_with_no_black_rim(photo_rgb, sweep):
    with WgpuMultiplaneRenderer() as renderer:
        for photo, size in ((photo_rgb, (270, 180)), (photo_rgb.transpose(1, 0, 2), (120, 180))):
            cloud = build_multiplane_nebula(photo)
            renderer.upload_scene(cloud, _stars(), texture_edge=150)
            cfg = MultiplaneRenderConfig(*size)
            poses = build_nebula_canyon_path(25, sweep_deg=sweep, focus_xy=(0.7, 0.5), aspect=cloud.aspect).poses
            base = cloud.layers[0]
            home_z = default_camera_z()
            z_min, z_max = base.depth_z + float(base.relief.min()), base.depth_z + float(base.relief.max())
            extent = 1 - z_min / home_z
            assert _poses_within_frustum(poses, cloud.aspect, (-cloud.aspect * extent, -extent, z_min),
                                         (cloud.aspect * extent, extent, z_max), -1e-6, home_z)
            for pose in poses:
                assert np.all(np.any(renderer.render_frame(pose, cfg) != 0, axis=2))


def test_gpu_tonemap_keeps_photo_midtones_and_deepens_shadows(photo_rgb):
    cloud = build_multiplane_nebula(photo_rgb)
    base, *rest = cloud.layers
    rgb = np.full_like(base.rgb, 0.50)
    rgb[:, :90] = 0.14
    cloud = replace(cloud, layers=(replace(base, rgb=rgb), *(replace(layer, alpha=layer.alpha * 0) for layer in rest)))
    pose = CameraPose((0, 0, default_camera_z()), (0, 0, 0))
    with WgpuMultiplaneRenderer() as renderer:
        renderer.upload_scene(cloud, _stars())
        frame = renderer.render_frame(pose, MultiplaneRenderConfig(270, 180))
    assert 7 <= frame[90, 45, 0] <= 16
    assert 126 <= frame[90, 160, 0] <= 128


def test_pipeline_preview_uses_canyon_and_cancels_during_decomposition(tmp_path, monkeypatch, photo_rgb):
    path = tmp_path / "ngc7000.png"
    Image.fromarray(np.uint8(255 * photo_rgb)).save(path)
    scene = pipeline.prepare_volume_scene(pipeline.VolumeSceneConfig(path, use_gaia=False, target_type="emission"))
    camera = pipeline.CameraExportConfig(camera_mode="starship_voyage", duration_sec=2, output_width=160)
    assert scene.engine == "hd_cloud"
    route, _ = pipeline.build_camera_path_for_scene(scene, camera)
    assert route.poses[0].eye[2] == pytest.approx(default_camera_z())
    cancel, entered, release = Event(), Event(), Event()
    original = pipeline.build_multiplane_nebula

    def blocked(*args, **kwargs):
        entered.set()
        assert release.wait(5)
        return original(*args, **kwargs)

    with monkeypatch.context() as patch, ThreadPoolExecutor() as executor:
        patch.setattr(pipeline, "build_multiplane_nebula", blocked)
        job = executor.submit(pipeline.render_preview_sequence, scene, camera, preview_width=128, cancel_event=cancel)
        try:
            assert entered.wait(5)
            start = time.perf_counter()
            cancel.set()
            assert job.result(timeout=0.3) == ([], 0)
            assert time.perf_counter() - start < 0.3
        finally:
            release.set()
    with scene._starship_lock:
        assert scene._starship_cached is None and scene._starship_preview_cached is None
    frames, fps = pipeline.render_preview_sequence(scene, camera, preview_width=128, max_frames=4)
    assert len(frames) == 4 and fps == 2 and all(np.any(frame) for frame in frames)
    assert scene._starship_preview_cached[0] == 256 and scene._starship_cached is None
    canyon = scene._starship_scene
    assert canyon.engine == "multiplane_nebula" and max(canyon.volume.layers[0].alpha.shape) == 270
    stars_z = canyon.stars.positions[:, 2]
    assert len(np.unique(np.searchsorted([layer.depth_z for layer in canyon.volume.layers], stars_z))) == 5
    assert np.any((stars_z >= 3.0) & (stars_z <= 3.2))
    galaxy = replace(scene, resolved_target_type="galaxy")
    assert galaxy._starship_scene.engine == "hd_cloud"
