"""Geometry, playback, and workbench coverage for the starship voyage."""

from dataclasses import replace
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from deepskycraft import (
    ProjectState, StarField, VolumeGridConfig, augment_starship_corridor_starfield, build_camera_template,
    build_nebula_volume, build_starship_voyage_path, load_project, save_project,
)
from deepskycraft import pipeline
from deepskycraft.camera_paths import STARSHIP_APPROACH_END, STARSHIP_ORBIT_END


def test_galaxy_disk_lifts_the_minor_axis_and_thickens_the_bulge():
    y, x = np.mgrid[-1:1:81j, -1.4:1.4:113j]
    oval = np.exp(-0.5 * ((x / 0.54)**2 + (y / 0.24)**2))
    core = np.exp(-0.5 * ((x / 0.13)**2 + (y / 0.13)**2))
    rgb = (0.10 + 0.45 * oval + 0.24 * core)[..., None] * np.array([1.0, 0.9, 0.8])
    volume = build_nebula_volume(rgb, VolumeGridConfig(
        mode="galaxy_disk", floating_sky_cut=True, grid_long_edge=128, depth_slices=100, thickness_scale=1.0,
    ))
    assert volume.mode == "galaxy_disk"
    nz, ny, nx, _ = volume.emission.shape
    lo, hi = volume.bounds_min[2], volume.bounds_max[2]
    z = lo + (np.arange(nz) + 0.5) * (hi - lo) / nz

    def moments(row, col):
        weights = volume.emission[:, row, col].sum(axis=-1)
        assert weights.sum() > 0
        center = float(np.average(z, weights=weights))
        return center, float(np.sqrt(np.average((z - center)**2, weights=weights)))

    upper, upper_width = moments(ny // 2 + 12, nx // 2)
    lower, lower_width = moments(ny // 2 - 12, nx // 2)
    center, core_width = moments(ny // 2, nx // 2)
    assert lower - upper > 0.40
    assert abs(center) < 0.02
    assert core_width > 1.5 * max(upper_width, lower_width)
    assert np.average(z, weights=volume.absorption[:, ny // 2 + 12, nx // 2].sum(axis=-1)) > upper


def test_floating_sky_cut_rejects_the_pedestal_and_fades_all_faces():
    y, x = np.mgrid[-1:1:65j, -1:1:87j]
    cloud = np.exp(-0.5 * ((x / 0.49)**2 + (y / 0.45)**2))
    rgb = (0.15 + 0.45 * cloud + 0.018 * x)[..., None] * np.array([1.0, 0.82, 0.77])
    config = VolumeGridConfig(grid_long_edge=96, depth_slices=54, mode="field", floating_sky_cut=True)
    volume = build_nebula_volume(rgb, config)
    assert np.max(volume.background_rgb) == 0.0
    for grid in (volume.emission, volume.absorption):
        peak = grid.max()
        assert peak > 0.05
        for axis in range(3):
            assert grid.take([0, -1], axis=axis).max() < 0.001 * peak
    blank = build_nebula_volume(np.full((20, 28, 3), 0.2, np.float32), config)
    assert not blank.emission.any() and not blank.absorption.any()


def test_corridor_depth_and_full_sky_are_seeded_from_donor_colors():
    stars = StarField(
        np.zeros((2, 3), np.float32), np.array([[1, 0.7, 0.6], [0.6, 0.7, 1]], np.float32),
        np.array([0.005, 0.10], np.float32), np.array([0.35, 0.9], np.float32),
        np.ones(2, np.float32), np.zeros(2, np.uint8), seed=23,
    )
    field = augment_starship_corridor_starfield(stars, aspect=1.4)
    repeated = augment_starship_corridor_starfield(stars, aspect=1.4)
    different = augment_starship_corridor_starfield(stars, aspect=1.4, seed=11)
    assert field.count == 7702
    for attr in ("positions", "radii", "colors", "intensities"):
        np.testing.assert_array_equal(getattr(field, attr), getattr(repeated, attr))
    assert not np.array_equal(field.positions, different.positions)
    corridor, sky = np.split(field.positions[2:], [3200])
    assert np.all(np.linalg.norm(corridor[:, :2], axis=1) >= 0.22)
    assert np.all((corridor[:, 2] >= 0.8) & (corridor[:, 2] <= 9.0))
    assert np.ptp(corridor[:, 2]) > 8.0
    close, wide = corridor[:320], corridor[320:]
    assert np.all((close[:, 2] >= 1.2) & (close[:, 2] <= 9.0))
    close_radius = np.linalg.norm(close[:, :2], axis=1)
    assert np.all((close_radius >= 0.35) & (close_radius <= 1.8))
    # Under the centered approach, the foreground stars grow and move outward.
    paired = close[(close[:, 2] > 1.2) & (close[:, 2] < 4.5)]
    assert np.median((7.2 - paired[:, 2]) / (5.0 - paired[:, 2])) > 1.8
    assert len(wide) == 2880
    np.testing.assert_allclose(np.unique(field.radii[322:3202]), 2.25 * stars.radii / pipeline.default_camera_z())
    assert np.all((np.linalg.norm(sky, axis=1) >= 5.5) & (np.linalg.norm(sky, axis=1) <= 16.0))
    assert abs((sky > 0).mean(axis=0) - 0.5).max() < 0.04
    np.testing.assert_array_equal(np.unique(field.colors, axis=0), np.unique(stars.colors, axis=0))


@pytest.mark.parametrize("sweep", (15.0, 35.0, 60.0))
def test_three_act_path_approaches_then_orbits_with_continuous_motion(sweep):
    focus = (0.12, -0.08)
    path = build_starship_voyage_path(focus_xy=focus, sweep_deg=sweep)
    assert path.num_frames == 360 and path.fps == 30
    assert path.poses[0].target == path.poses[-1].target == (*focus, 0.0)
    eyes = np.array([pose.eye for pose in path.poses])
    offset = eyes - [pose.target for pose in path.poses]
    radius = np.linalg.norm(offset, axis=1)
    t = np.linspace(0.0, 1.0, len(offset))
    approach = t <= STARSHIP_APPROACH_END
    np.testing.assert_array_less(np.diff(radius[approach]), 0.0)
    np.testing.assert_allclose(radius[(t >= STARSHIP_APPROACH_END) & (t <= STARSHIP_ORBIT_END)],
                               0.50 * pipeline.default_camera_z())
    yaw = np.unwrap(np.arctan2(offset[:, 0], offset[:, 2]))
    angles = np.interp([STARSHIP_APPROACH_END, STARSHIP_ORBIT_END], t, np.rad2deg(yaw))
    assert angles[1] - angles[0] == pytest.approx(sweep, abs=0.03)
    assert np.min(np.diff(yaw)) >= -1e-12
    assert yaw[-1] > np.deg2rad(angles[1]) and radius[-1] > radius[-2]
    assert np.linalg.norm(offset[-1] - offset[0]) > 5
    assert np.max(np.linalg.norm(np.diff(eyes, axis=0), axis=1)) < 0.08
    assert np.max(np.linalg.norm(np.diff(eyes, n=3, axis=0), axis=1)) < 0.001
    right = np.column_stack((np.cos(yaw), np.zeros(len(yaw)), -np.sin(yaw)))
    bank = np.rad2deg(np.arcsin(np.sum(right * [pose.up for pose in path.poses], axis=1)))
    assert np.max(np.abs(bank)) == pytest.approx(4.5, abs=0.01)


def test_starship_template_uses_35_degrees_and_export_defers_to_the_target():
    assert build_camera_template("starship_voyage") == build_starship_voyage_path(
        num_frames=300,
    )
    assert pipeline.CameraExportConfig(camera_mode="starship_voyage").orbit_deg is None
    with pytest.raises(ValueError, match="Starship sweep"):
        pipeline.CameraExportConfig(camera_mode="starship_voyage", orbit_deg=61)


@pytest.fixture
def hd_scene(tmp_path):
    y, x = np.mgrid[-1:1:92j, -1:1:128j]
    luma = 0.15 + 0.62 * np.exp(-0.5 * ((x / 0.31)**2 + ((y - 0.22 * x) / 0.19)**2))
    rgb = (luma[..., None] * np.array([1.0, 0.72, 0.61]) * 255).astype(np.uint8)
    photo = tmp_path / "m33.jpg"
    Image.fromarray(rgb).save(photo)
    settings = pipeline.VolumeSceneConfig(photo, use_gaia=False)
    return settings, pipeline.prepare_volume_scene(settings)


def test_hd_scene_lazily_reuses_voyage_assets_for_preview_and_project(tmp_path, hd_scene, monkeypatch):
    settings, prepared = hd_scene
    assert prepared.engine == "hd_cloud"
    built = []
    original = pipeline.build_hd_nebula_cloud

    def record_build(rgb, *, config, **maps):
        built.append(config)
        return original(rgb, config=config, **maps)

    monkeypatch.setattr(pipeline, "build_hd_nebula_cloud", record_build)
    cfg = pipeline.CameraExportConfig(camera_mode="starship_voyage", orbit_deg=45,
                                      output_width=128, duration_sec=1, out_dir=tmp_path / "video")
    path, _ = pipeline.build_camera_path_for_scene(prepared, cfg)
    assert not built
    assert 6.7 < path.poses[0].eye[2] < 7.0
    first = pipeline.render_single_preview_frame(prepared, cfg, 0.0, preview_width=128)
    frames, fps = pipeline.render_preview_sequence(prepared, cfg, preview_width=128, max_frames=5)
    np.testing.assert_allclose(first, frames[0], atol=1, rtol=0)
    assert len(frames) == 5 and fps == 5
    # Measure target growth independently of the now-visible foreground stars.
    voyage = prepared._starship_scene
    with pipeline.preview_renderer(voyage, None, 128, first.shape[0]) as (renderer, quality):
        far, near = [renderer.render_frame(path.poses[i], quality) for i in (0, path.num_frames // 2)]
    assert np.count_nonzero(near > 55) > np.count_nonzero(far > 55)
    assert len(built) == 1 and built[0].floating_sky_cut and built[0].veil_strength == 0
    assert voyage.sprites.atlas_rgb is prepared.sprites.atlas_rgb
    assert prepared.engine == "hd_cloud"
    state = ProjectState(replace(settings, volume_mode="galaxy_disk"), cfg)
    project = save_project(tmp_path / "voyage.ds3d.json", state)
    assert load_project(project) == state
    metrics = pipeline.export_scene_video(prepared, replace(cfg, fps=4))
    assert metrics["frames"] == 4 and metrics["engine"] == "hd_cloud"
    assert metrics["backend"] == "wgpu-hd-cloud"
    assert len(built) == 1


def test_offscreen_workbench_switches_mode_and_renders_current_frame(hd_scene, tmp_path, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication
    from deepskycraft.ui import workbench

    app = QApplication.instance() or QApplication([])
    window = workbench.DeepSkyCraftWorkbench(cache_root=tmp_path / "cache")
    try:
        config, scene = hd_scene
        window.sample_path = config.sample_path
        window._restore_scene_settings(config)
        window._scene_built(config, scene)
        previous_angle = window.orbit.value()
        window.camera_mode.setCurrentIndex(window.camera_mode.findData("starship_voyage"))
        assert (window.orbit.minimum(), window.orbit.maximum(), window.orbit.value()) == (15, 60, 35)
        assert window.timeline_middle.text() == "逼近 → 掠飞 → 滑出"
        assert not window.timeline_middle.isHidden()
        assert "逼近 → 掠飞 → 滑出" in window.timeline.toolTip()
        window.timeline.setValue(round(0.75 * window.timeline.maximum()))
        window.preview_button.click()
        assert window._job is not None
        deadline = time.monotonic() + 30
        while window._job is not None and time.monotonic() < deadline:
            app.processEvents()
            QTest.qWait(20)
        assert window._job is None
        frame, pose = window._camera_preview
        assert pose.eye[0] - pose.target[0] > 0.5
        assert frame.max() > 60
        assert scene._starship_scene.volume.config.floating_sky_cut
        assert window.scene.engine == "hd_cloud"
        window.camera_mode.setCurrentIndex(window.camera_mode.findData("elliptical"))
        assert (window.orbit.minimum(), window.orbit.maximum(), window.orbit.value()) == (0, 30, previous_angle)
        assert window.timeline_middle.isHidden()
    finally:
        window.close()
        app.processEvents()
