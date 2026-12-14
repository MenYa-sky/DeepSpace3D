"""Cloud reveal planning, radiative transfer and desktop integration."""

from concurrent.futures import CancelledError
from dataclasses import replace
from pathlib import Path
from threading import Event, get_ident

import numpy as np
import pytest

from test_cloud_drift import _scene
from deepskycraft import pipeline as p
from deepskycraft.cloud_drift import DRIFT_Z
from deepskycraft.cloud_lighting import Emitter, illuminate_volume, optical_depth_to_source, phase_function
from deepskycraft.contracts import CameraPose, default_camera_z
from deepskycraft.project_io import ProjectState, load_project, save_project
from deepskycraft.local_volume import LocalVolume
from deepskycraft.reveal_path import _in_frame, luminous_focus, plan_reveal


def curtain(side):
    # Uniform bright backing with a single off-axis foreground curtain.
    v = np.zeros((64, 64, 96, 4), np.float16)
    v[22:26, ..., :3] = 1.
    v[38:43, :, 42:47, 3] = 17.
    if side > 0:
        v = np.ascontiguousarray(v[:, :, ::-1])
    reference = np.ones((64, 96, 4), np.float16)
    reference[..., 3] = 0.
    return LocalVolume(v, reference, np.zeros((64, 96), 'f'))


def plan(grid, **kwargs):
    inputs = dict(num_frames=123, fps=24, fov_y_deg=45, aspect=1.5, photo_aspect=1.5,
                  framing_scale=1., dolly_fraction=.57, orbit_deg=28, focus_xy=(0., 0.))
    return plan_reveal(grid, **{**inputs, **kwargs})


def test_auto_focus_finds_extended_glow_and_ignores_an_isolated_star():
    rgb = np.full((100, 200, 3), .04, np.float32)
    fallback = (-.12, .06)
    assert luminous_focus(rgb, fallback) == fallback
    rgb[16, 10] = 1.
    rgb[50:70, 110:130] = .68
    x, y = luminous_focus(rgb, fallback)
    assert .34 < x < .42 and -.23 < y < -.15


def test_mirrored_foreground_reverses_camera_and_not_the_light():
    left, right = (plan(curtain(sign)) for sign in (-1, 1))
    assert left.direction[0] > .5 and right.direction[0] < -.5
    assert left.foreground_xy[0] < 0 < right.foreground_xy[0]
    for shot in (left, right):
        assert shot.candidate_count == 16 and shot.visibility_gain > .05
        assert shot.path.poses[0].eye == (0., 0., default_camera_z())
        assert shot.path.poses[-1].eye[2] < DRIFT_Z[1]
        assert shot.path.poses[-1].fov_y_deg > shot.path.poses[50].fov_y_deg
        steps = np.linalg.norm(np.diff([p.eye for p in shot.path.poses], axis=0), axis=1)
        assert max(steps[0], steps[-1]) < .002 * steps.max()
        assert np.abs(np.diff(steps)).max() < .008
    assert left == plan(curtain(-1))


def test_out_of_frame_or_behind_camera_cannot_drive_reveal():
    points = np.array([[0., 0., 0.], [1.4, 0., 0.], [0., -.3, 0.], [0., 0., 2.]])
    mask = _in_frame(points, 1., np.array([[0., 0., 1.]]), np.zeros((1, 3)), np.zeros(1), np.array([.25]))
    np.testing.assert_array_equal(mask, [[1, 0, 0, 0]])


@pytest.mark.parametrize("aspect,photo,focus", [
    (.64, .64, (.52, .6)), (16/9, 1., (.3, -.24)), (1., 1.5, (-.36, .24)), (1.5, 1.5, (.082, -.04)),
])
def test_reveal_respects_tapered_frame_at_every_pose(aspect, photo, focus):
    shot = plan(curtain(1), aspect=aspect, photo_aspect=photo, focus_xy=focus,
                dolly_fraction=.91, orbit_deg=36., framing_scale=min(1., photo/aspect))
    for pose in shot.path.poses:
        eye = np.asarray(pose.eye)
        axis = np.asarray(pose.target) - eye
        axis /= np.linalg.norm(axis)
        right = np.cross(axis, pose.up)
        for sx, sy in ((1, 1), (1, -1), (-1, -1), (-1, 1)):
            ray = axis + (aspect * sx * right + sy * np.asarray(pose.up)) / default_camera_z(pose.fov_y_deg)
            assert ray[2] < 0
            for depth in (DRIFT_Z[0], min(eye[2], DRIFT_Z[1])):
                point = eye + ray * ((depth - eye[2]) / ray[2])
                assert np.max(abs(point[:2] / (photo, 1))) < (1 - depth/default_camera_z()) * 1.000002


def test_straight_or_static_and_cancel():
    grid = curtain(-1)
    assert plan(grid, orbit_deg=0).candidate_count == 1
    fixed = plan(grid, dolly_fraction=0).path.poses
    assert np.max(np.abs(np.diff([pose.eye for pose in fixed], axis=0))) == 0
    cancel = Event()
    cancel.set()
    with pytest.raises(CancelledError):
        plan(grid, cancel_event=cancel)


def test_shadow_segments_use_world_length_finite_source_and_exit_plane():
    sigma = np.ones((80, 21, 31), 'f')
    home = default_camera_z()
    lamp = Emitter((0., 0., .6), (1., 1., 1.), .15, 1., .5)
    def tau(x, z, source=lamp):
        return optical_depth_to_source(sigma, np.array([x], 'f'), np.zeros(1, 'f'),
                                       np.array([z], 'f'), source, 1., home)[0]
    assert tau(.4, .3) == pytest.approx(.5, abs=1e-5)
    assert tau(0, .6) == pytest.approx(0, abs=1e-5)
    assert tau(0., 0., replace(lamp, xyz=(0., 0., 1.5))) == pytest.approx(.92, abs=1e-5)
    assert tau(0., 0., replace(lamp, xyz=(2., 0., 0.))) == pytest.approx(1., abs=1e-5)
    sigma.fill(0)
    sigma[42:47] = 18.
    assert tau(0., -.45) > 1.5
    assert tau(0., .31) == pytest.approx(0)
    assert tau(0., -.45, replace(lamp, xyz=(0., 0., -.12))) == pytest.approx(0)


def test_angular_phase_normalization_and_energy_bounds():
    mu = np.linspace(-1., 1., 10001)
    np.testing.assert_allclose(phase_function(mu, 0.), 1.)
    phase = phase_function(mu, .6)
    assert np.all(np.diff(phase) > 0)
    assert (phase[1:] + phase[:-1]).mean() / 2 == pytest.approx(1., abs=1e-5)
    s = _scene()
    original = p._scene_for_camera(s, "cloud_volume").volume.local_volume
    grey = illuminate_volume(original, s.stars, s.aspect, default_camera_z(), "emission", albedo=0.)
    assert grey.illumination.incident.max() == 0
    assert np.all(grey.voxels[..., 3] >= original.voxels[..., 3])
    with pytest.raises(ValueError):
        illuminate_volume(original, s.stars, s.aspect, default_camera_z(), "emission", albedo=1.2)


def test_lighting_keeps_home_changes_sides_and_releases_old_bindings():
    source = _scene()
    old = p._scene_for_camera(source, "cloud_volume")
    cancel = Event()
    cancel.set()
    with pytest.raises(CancelledError):
        p._scene_for_camera(source, "cloud_reveal", cancel_event=cancel)
    assert old._lit_cached is None
    lit = p._scene_for_camera(source, "cloud_reveal")
    assert p._scene_for_camera(source, "cloud_reveal", preview_edge=56) is lit
    assert lit.stars is old.stars
    assert p._scene_for_camera(lit, "cloud_volume").volume.local_volume is old.volume.local_volume
    g = lit.volume.local_volume
    assert g.illumination.incident.max() > .1
    assert np.isfinite(g.voxels).all() and g.voxels.min() >= 0
    home = CameraPose((0., 0., default_camera_z()), (0., 0., 0.))
    side = CameraPose((.28, .11, .71), (.06, .02, .02))
    config = p.HdCloudRenderConfig(192, 132, supersample=False)
    with p.WgpuHdCloudRenderer() as renderer:
        renderer.upload_scene(old.volume)
        baseline = renderer.render_frame(side, config)
        renderer.upload_scene(lit.volume)
        np.testing.assert_allclose(renderer.render_frame(home, config), source.reference_preview, atol=2.)
        relit = renderer.render_frame(side, config)
        assert np.abs(relit.astype('f') - baseline).mean() > 1.
        # Change only angular response to isolate the in-scattering pass.
        diffuse = replace(g.illumination, sources=tuple(replace(s, g=0.) for s in g.illumination.sources))
        renderer.upload_scene(replace(lit.volume, local_volume=replace(g, illumination=diffuse)))
        assert np.abs(relit.astype('f') - renderer.render_frame(side, config)).mean() > .2
        renderer.upload_scene(old.volume)
        np.testing.assert_array_equal(renderer.render_frame(side, config), baseline)


def test_project_path_matches_preview_and_is_invalidated_by_focus(tmp_path):
    source = _scene()
    config = p.CameraExportConfig("cloud_reveal", duration_sec=2, fps=12, output_width=192,
                                  dolly_fraction=.55, orbit_deg=27, focus_xy=(.08, -.04))
    file = save_project(tmp_path / "reveal.ds3d.json", ProjectState(p.VolumeSceneConfig(Path("test.jpg")), config))
    project = load_project(file)
    path, focus = p.build_camera_path_for_scene(source, project.camera_config)
    assert p.build_camera_path_for_scene(source, config)[0] is path
    _, pose = p._render_preview_with_pose(source, config, .63, preview_width=100)
    assert pose == path.poses[round(.63 * (path.num_frames - 1))]
    stages = []
    frames, fps = p.render_preview_sequence(source, config, preview_width=96, max_frames=6,
                                            on_progress=lambda i, n, stage: stages.append(stage))
    assert len(frames) == 6 and fps == 3
    assert stages[:3] == ["plan_reveal", "lighting", "upload"]
    other, _ = p.build_camera_path_for_scene(source, replace(config, focus_xy=(.32, .10)))
    assert other != path
    assert p.build_camera_path_for_scene(source, config)[0] == path


def test_export_includes_the_planned_path_and_optical_parameters(tmp_path):
    source = _scene()
    cfg = p.CameraExportConfig("cloud_reveal", duration_sec=1, fps=8, output_width=192,
                               dolly_fraction=.57, out_dir=tmp_path)
    stages = []
    metrics = p.export_scene_video(source, cfg, on_progress=lambda i, n, stage: stages.append(stage))
    assert stages[:3] == ["plan_reveal", "lighting", "upload"]
    assert stages.count("render") == 8 and stages[-1] == "done"
    assert Path(metrics["video_path"]).is_file()
    assert metrics["candidate_count"] == 16 and metrics["min_eye_z"] < DRIFT_Z[1]
    assert metrics["max_fov_y"] > metrics["min_fov_y"]
    assert len(metrics["light_positions"]) == len(metrics["scattering_g"]) == 2
    assert 0 < metrics["single_scattering_albedo"] < 1
    assert metrics["focus_xy"] == source.default_camera_focus("cloud_reveal")


def test_route_worker_discards_obsolete_settings(monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from deepskycraft.ui import workbench

    app = QApplication.instance() or QApplication([])
    w = workbench.DeepSkyCraftWorkbench(cache_root=Path(".cache/drift-ui-test").absolute())
    release = Event()
    calls = []
    original = workbench.build_camera_path_for_scene

    def calculate(scene, camera, **kwargs):
        calls.append((get_ident(), camera.orbit_deg))
        release.wait(4)
        return original(scene, camera, **kwargs)

    try:
        w.scene = _scene()
        w._input_aspect = w.scene.aspect
        w._restore_camera_settings(p.CameraExportConfig("cloud_reveal", duration_sec=8, orbit_deg=27))
        monkeypatch.setattr(workbench, "build_camera_path_for_scene", calculate)
        w.view_selector.setCurrentIndex(w.view_selector.findData("camera_route"))
        w._route_timer.stop()
        w._plan_route()
        job = w._route_job
        assert job is not None
        w.orbit.setValue(19)
        release.set()
        assert job.wait(10000)
        app.processEvents()
        assert w._route_result is None
        w._route_timer.stop()
        w._plan_route()
        assert w._route_job.wait(10000)
        app.processEvents()
        assert w._route_result is not None and w._route_settings.orbit_deg == 19
        assert calls[-1][1] == 19
        assert all(thread != get_ident() for thread, _ in calls)
        assert w._route_result == original(w.scene, w._camera_config())
    finally:
        release.set()
        w.close()
