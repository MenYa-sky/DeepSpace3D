"""Regression coverage for star halos, salient focus, and interior rendering."""

from dataclasses import replace
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from deepskycraft import (
    CameraPose,
    NebulaVolume,
    SceneImageSet,
    StarField,
    VolumeRenderConfig,
    WgpuVolumeRenderer,
    augment_surrounding_starfield,
    build_interstellar_flythrough_path,
    build_volume_turntable_path,
    classify_volume_mode,
    default_camera_z,
    estimate_salient_focus,
    load_sample_dir,
)
from deepskycraft.renderers import wgpu_volume_renderer
from deepskycraft.star_separation import separate_stars_and_nebula


def _stars(positions, radii) -> StarField:
    n = len(positions)
    return StarField(
        np.array(positions, dtype=np.float32), np.full((n, 3), 0.76, dtype=np.float32),
        np.array(radii, dtype=np.float32), np.full(n, 0.87, dtype=np.float32),
        np.full(n, 0.25, dtype=np.float32), np.zeros(n, dtype=np.uint8), seed=42,
    )


def _slab() -> NebulaVolume:
    emission = np.zeros((4, 16, 16, 3), dtype=np.float32)
    absorption = np.zeros_like(emission)
    emission[..., 0] = 0.8
    absorption[..., 1] = 6.0
    return NebulaVolume(
        emission, absorption, (-1.0, -1.0, -0.2), (1.0, 1.0, 0.0),
        np.array([0.0, 0.3, 0.0], dtype=np.float32), np.ones((16, 16), dtype=np.float32),
        1.0, 45.0, 42,
    )


def test_saturated_star_halo_is_removed_without_erasing_filament() -> None:
    y, x = np.mgrid[:256, :256]
    radius = np.hypot(x - 128, y - 128)
    ridge = 0.15 * np.exp(-0.5 * ((y - 143 - 0.055 * (x - 128)) / 1.3) ** 2)
    nebula = 0.18 + 0.00025 * x + ridge
    halo = 1.4 * np.exp(-0.5 * (radius / 3.0) ** 2) + 0.32 * np.exp(-radius / 19.0)
    image = np.repeat(np.minimum(nebula + halo, 1.0)[..., None], 3, axis=2).astype(np.float32)
    layers = separate_stars_and_nebula(SceneImageSet(name="saturated star", composite=image))
    sky_annulus = (radius > 9) & (radius < 38) & (ridge < 0.01)
    before = np.mean(np.abs(image[..., 0][sky_annulus] - nebula[sky_annulus]))
    after = np.mean(np.abs(layers.starless[..., 0][sky_annulus] - nebula[sky_annulus]))
    assert after < 0.35 * before
    near_ridge = (ridge > 0.14) & (radius > 15) & (radius < 40)
    np.testing.assert_allclose(layers.starless[..., 0][near_ridge], nebula[near_ridge], atol=0.04)
    np.testing.assert_allclose(layers.starless + layers.stars_rgb, image, atol=1e-7)


@pytest.mark.parametrize(("sample", "mode"), [("ic434", "pillar"), ("ldn1235", "pillar"), ("ngc7000", "field")])
def test_real_sample_morphology_and_focus(sample: str, mode: str) -> None:
    directory = ROOT / "datasets/samples" / sample
    if not (directory / "composite.jpg").is_file():
        pytest.skip(f"{sample} sample is unavailable")
    layers = separate_stars_and_nebula(load_sample_dir(directory, max_dim=2048))
    assert classify_volume_mode(layers.starless) == mode
    height, width = layers.starless.shape[:2]
    fx, fy = estimate_salient_focus(layers.starless)
    assert np.isfinite((fx, fy)).all()
    assert abs(fx) <= 0.55 * width / height and abs(fy) <= 0.55


def test_salient_focus_finds_an_off_center_dust_ridge() -> None:
    y, x = np.mgrid[1:-1:161j, -1:1:241j]
    ridge = np.exp(-((x - 0.34 - 0.16 * (y + 0.25) ** 2) / 0.06) ** 2 - ((y + 0.25) / 0.13) ** 2)
    dust = np.exp(-((x - 0.24) / 0.06) ** 2 - ((y + 0.25) / 0.12) ** 2)
    border = np.exp(-((x + 0.99) / 0.11) ** 2 - ((y - 0.98) / 0.11) ** 2)
    luma = 0.21 + 0.56 * ridge - 0.16 * dust + 0.78 * border
    image = np.repeat(luma[..., None], 3, axis=2).astype(np.float32)

    fx, fy = estimate_salient_focus(image, aspect=2.0)
    assert fx / 2.0 == pytest.approx(0.34, abs=0.08)
    assert fy == pytest.approx(-0.25, abs=0.08)
    assert estimate_salient_focus(np.full_like(image, 0.2)) == (0.0, 0.0)


@pytest.mark.parametrize("arc", [False, True])
def test_hollow_annulus_and_arc_select_shell(arc: bool) -> None:
    y, x = np.mgrid[-1:1:140j, -1:1:160j]
    radius = np.hypot((x - 0.14) / 1.15, y + 0.12)
    gas = 0.56 * np.exp(-0.5 * ((radius - 0.44) / 0.040) ** 2)
    if arc:
        gas *= np.abs(np.arctan2(y + 0.12, x - 0.14)) < np.radians(78)
    assert classify_volume_mode(np.repeat((0.12 + gas)[..., None], 3, axis=2)) == "shell"


def test_interstellar_path_approaches_volume_and_eases_home() -> None:
    path = build_interstellar_flythrough_path()
    camera_z = default_camera_z()
    assert path.poses[0] == path.poses[-1] == CameraPose((0.0, 0.0, camera_z), (0.0, 0.0, 0.0))
    assert path.num_frames == 360 and path.fps == 30
    eye = np.asarray([pose.eye for pose in path.poses])
    forward = np.asarray([pose.target for pose in path.poses]) - eye
    assert np.max(eye[:, 2]) == camera_z
    closest_z = camera_z - 0.46 * (camera_z + min(0.65, 0.27 * camera_z))
    assert eye[:, 2].min() == pytest.approx(closest_z, abs=1e-6)
    assert eye[:, 0].min() < -0.10 and eye[:, 0].max() > 0.35
    assert np.ptp(np.degrees(np.arctan2(forward[:, 0], -forward[:, 2]))) > 45.0
    depth_speed = np.abs(np.diff(eye[:, 2]))
    assert depth_speed[[0, 179, -1]].max() < 0.01 * depth_speed.max()
    assert path.poses[180].up != path.poses[0].up


def test_interstellar_steers_toward_focus_and_returns_home() -> None:
    focus = (-0.41, 0.28)
    path = build_interstellar_flythrough_path(focus_xy=focus, look_yaw_deg=0.0)
    home = CameraPose((0.0, 0.0, default_camera_z()), (0.0, 0.0, 0.0))
    assert path.poses[0] == path.poses[-1] == home
    for index, blend in ((0, 0.0), (90, 0.5), (180, 1.0), (269, 0.5), (359, 0.0)):
        pose = path.poses[index]
        np.testing.assert_allclose(pose.target, (*(np.array(focus) * blend), 0.0), atol=0.005)
    closest = build_interstellar_flythrough_path(focus_xy=focus).poses[180]
    np.testing.assert_allclose(closest.target, (*focus, 0.0), atol=0.01)
    home_ray_scale = 1.0 - closest.eye[2] / home.eye[2]
    np.testing.assert_allclose(closest.eye[:2], np.array(focus) * home_ray_scale, atol=1e-5)


@pytest.mark.parametrize("sweep", [180.0, 360.0])
def test_turntable_orbits_focus_and_returns_home(sweep: float) -> None:
    focus = (0.48, -0.31)
    path = build_volume_turntable_path(focus_xy=focus, sweep_deg=sweep)
    home = CameraPose((0.0, 0.0, default_camera_z()), (0.0, 0.0, 0.0))
    assert path.poses[0] == path.poses[-1] == home
    assert path.num_frames == 360 and path.fps == 30
    assert 0.0 < path.poses[30].target[0] < focus[0]
    arc = path.poses[65:-65]
    assert all(pose.target == (*focus, 0.0) for pose in arc)
    relative_eyes = np.array([pose.eye for pose in arc]) - (*focus, 0.0)
    radii = np.linalg.norm(relative_eyes, axis=1)
    np.testing.assert_allclose(radii, radii[0], rtol=0.0, atol=1e-10)
    yaw = np.unwrap(np.arctan2(relative_eyes[:, 0], relative_eyes[:, 2]))
    assert np.rad2deg(yaw.max() - yaw.min()) == pytest.approx(sweep, abs=0.01)


def test_layered_dolly_keeps_home_detail_and_avoids_luma_ripples() -> None:
    size = 65
    depth = 80
    y, x = np.mgrid[-32:33, -32:33] / (size / 2)
    detail = (1.0 + 0.35 * np.sin(10.0 * x) * np.sin(9.0 * y)).astype(np.float32)
    layers = 0.10 + 0.08 * (-1.0) ** np.arange(depth)
    emission = np.broadcast_to(layers[:, None, None, None], (depth, 8, 8, 3)).astype(np.float32)
    volume = NebulaVolume(
        emission, np.full_like(emission, 0.4), (-1.5, -1.5, -0.8), (1.5, 1.5, 0.8),
        np.zeros(3, dtype=np.float32), detail, 1.0, 45.0, 42,
    )
    config = VolumeRenderConfig(size, size)
    assert config.step_count == 192
    no_detail = replace(config, detail_strength=0.0)
    home_z = default_camera_z()
    home = CameraPose((0.0, 0.0, home_z), (0.0, 0.0, 0.0))
    # Analytic solution for the mean of the alternating emission slices at home.
    length = 1.6 * np.sqrt(1.0 + (x**2 + y**2) / home_z**2)
    linear = 0.10 / 0.4 * (1.0 - np.exp(-0.4 * length))
    linear *= 1.0 + config.detail_strength * (detail - 1.0)
    expected = 1.055 * linear ** (1.0 / 2.4) - 0.055

    core = np.s_[16:49, 16:49]
    with WgpuVolumeRenderer() as renderer:
        renderer.upload_scene(volume)
        first = renderer.render_frame(home, config)
        mse = np.mean((first[..., 0] / 255.0 - expected) ** 2)
        assert mse <= 10 ** (-34.0 / 10.0)
        patches = []
        for z in np.linspace(1.1, -0.48, 37):
            pose = CameraPose((0.0, 0.0, z), (0.0, 0.0, -1.0))
            frame = renderer.render_frame(pose, config)
            patches.append(frame[core + (0,)].mean())
            midrange = 0.85 < z < 0.90
            if midrange or z <= -0.30:
                untextured = renderer.render_frame(pose, no_detail)
                difference = np.max(np.abs(frame.astype(np.int16) - untextured))
                if midrange:
                    assert difference > 1
                else:
                    assert difference <= 1
        np.testing.assert_array_equal(renderer.render_frame(home, config), first)

    assert np.max(np.diff(patches)) < 0.4
    assert np.max(np.abs(np.diff(patches, n=2))) < 0.7


def test_world_micro_detail_preserves_home_and_adds_close_up_structure(monkeypatch: pytest.MonkeyPatch) -> None:
    path = build_interstellar_flythrough_path(look_yaw_deg=0.0)
    home, close = path.poses[0], path.poses[path.num_frames // 2]
    config = VolumeRenderConfig(129, 129)
    volume = _slab()
    with WgpuVolumeRenderer() as renderer:
        renderer.upload_scene(volume)
        first = renderer.render_frame(home, config)
        close_with_micro = renderer.render_frame(close, config)
        np.testing.assert_array_equal(renderer.render_frame(home, config), first)

    shader = wgpu_volume_renderer._SHADER
    baseline = shader.replace("const MICRO_STRENGTH = 0.24;", "const MICRO_STRENGTH = 0.0;")
    assert baseline != shader
    monkeypatch.setattr(wgpu_volume_renderer, "_SHADER", baseline)
    with WgpuVolumeRenderer() as renderer:
        renderer.upload_scene(volume)
        np.testing.assert_array_equal(renderer.render_frame(home, config), first)
        close_without_micro = renderer.render_frame(close, config)

    def gradient_energy(frame: np.ndarray) -> float:
        core = frame[24:-24, 24:-24].astype(np.float32)
        return float(np.mean(np.diff(core, axis=0)**2) + np.mean(np.diff(core, axis=1)**2))

    assert gradient_energy(close_with_micro) > 1.35 * gradient_energy(close_without_micro)


def test_surrounding_stars_are_repeatable_and_excluded_from_home_frustum() -> None:
    scene = _stars([(0, 0, 0)], [0.03])
    aspect, fov = 1.5, 52.0
    result = augment_surrounding_starfield(scene, aspect=aspect, fov_y_deg=fov)
    repeated = augment_surrounding_starfield(scene, aspect=aspect, fov_y_deg=fov)
    np.testing.assert_array_equal(repeated.positions, result.positions)
    np.testing.assert_array_equal(result.positions[:1], scene.positions)
    assert result.count == 4501
    positions = result.positions[1:]
    radii = result.radii[1:]
    camera_z = default_camera_z(fov)
    depth = camera_z - positions[:, 2]
    outside = (depth <= 0.0) | (
        (np.abs(positions[:, 0]) - radii > 1.05 * aspect * depth / camera_z)
        | (np.abs(positions[:, 1]) - radii > 1.05 * depth / camera_z)
    )
    assert np.all(outside)
    assert len(np.unique(positions > 0.0, axis=0)) == 8
    assert np.count_nonzero(np.linalg.norm(positions, axis=1) < 1.8 * camera_z) > 400


def test_ambient_starfield_changes_side_view_but_leaves_home_pixels_identical() -> None:
    scene = _stars([(0.0, 0.0, -0.4)], [0.025])
    augmented = augment_surrounding_starfield(scene, aspect=1.0)
    config = VolumeRenderConfig(193, 193, step_count=48)
    home = build_interstellar_flythrough_path().poses[0]
    side = CameraPose((0.0, 0.0, 0.3), (1.0, 0.0, 0.3))
    with WgpuVolumeRenderer() as renderer:
        renderer.upload_scene(_slab(), scene)
        first = renderer.render_frame(home, config)
        side_before = renderer.render_frame(side, config)
        renderer.upload_scene(_slab(), augmented)
        np.testing.assert_array_equal(renderer.render_frame(home, config), first)
        side_after = renderer.render_frame(side, config)
    assert np.count_nonzero(side_after[..., 0] > side_before[..., 0]) > 100


def test_near_lens_fade_affects_emission_absorption_and_star_flux() -> None:
    config = VolumeRenderConfig(65, 65, step_count=96, detail_strength=0.0)
    center = (32, 32)
    with WgpuVolumeRenderer() as renderer:
        volume = _slab()
        renderer.upload_scene(volume)
        colors = [
            renderer.render_frame(CameraPose((0.0, 0.0, z), (0.0, 0.0, -1.0)), config)[center]
            for z in (0.4, 0.0, -0.1)
        ]
        assert colors[0][0] > colors[1][0] > colors[2][0]
        assert colors[0][1] < colors[1][1] < colors[2][1]
        flux = []
        pose = CameraPose((0.0, 0.0, 0.4), (0.0, 0.0, 0.0))
        for depth in (0.04, 0.051, 0.10, 0.20, 0.35):
            renderer.upload_scene(volume, _stars([(0.0, 0.0, 0.4 - depth)], [0.022]))
            flux.append(renderer.render_frame(pose, config)[center][2])
    assert flux[0] == 0
    assert flux[1] <= 2
    assert flux[1] < flux[2] < flux[3] < flux[4]
