"""Local cloud reconstruction, angular support and GPU integration."""

from concurrent.futures import CancelledError
from dataclasses import replace
from threading import Event

import numpy as np
import pytest

from test_cloud_drift import _scene
from deepskycraft import pipeline as p
from deepskycraft.cloud_drift import DRIFT_Z
from deepskycraft.contracts import CameraPose, default_camera_z
from deepskycraft.free_explore import FreeExploreCamera
from deepskycraft.local_volume import _continue_behind, _fit_coefficients, reconstruct_volume
from deepskycraft.nebula_depth import LocalEdit


def test_strands_continue_across_matching_banks_without_sampling_occluder():
    y, x = np.mgrid[:67, :83]
    blue = 0.1 + 0.7 * np.exp(-((y - 31.) / 2.2)**2)
    light = np.stack((blue * .22, blue * .48, blue), axis=-1).astype('f')
    missing = abs(x - 42) < 6
    masked = light.copy()
    masked[missing] = (1., 0., 0.)
    completed = _continue_behind(masked, missing.astype('f'), 22)
    np.testing.assert_array_equal(completed[~missing], light[~missing])
    assert completed[31, 42, 2] > 3 * completed[22, 42, 2]
    assert completed[31, 42, 0] < 0.25 * completed[31, 42, 2]
    np.testing.assert_array_equal(_continue_behind(light, np.ones_like(blue), 10), light)


def test_black_clip_does_not_delete_rear_emitter():
    # The observed column is quantized black. Radiance can be substantial
    # behind it without contributing even half an 8-bit level on this ray.
    mass = np.zeros((32, 3, 5, 3), 'f')
    mass[5:12, ..., 0] = 1.
    mass[13:18, ..., 1] = 1.
    mass[21:25, ..., 2] = 1.
    light = np.zeros((3, 5, 3), 'f')
    step = np.full((3, 5), 0.05, 'f')
    grid = _fit_coefficients(mass, step, light, light + 0.55, np.full_like(step, 8.0), None)
    rear = grid[:13, ..., 2].astype('f').sum(axis=0) * step
    assert rear.min() > .50
    assert (rear * np.exp(-grid[..., 3].astype('f').sum(axis=0) * step)).max() < .5 / 255


def test_shared_trajectory_and_stars_edit_invalidation_and_cancellation():
    source = _scene()
    cfg = p.CameraExportConfig("cloud_volume", duration_sec=8, fps=30, dolly_fraction=.55, orbit_deg=24)
    assert p.build_camera_path_for_scene(source, cfg) == p.build_camera_path_for_scene(
        source, replace(cfg, camera_mode="cloud_drift"))
    drift = p._scene_for_camera(source, "cloud_drift")
    cancel = Event()
    cancel.set()
    with pytest.raises(CancelledError):
        p._scene_for_camera(source, "cloud_volume", cancel_event=cancel)
    assert drift._volume_cached is None
    fitted = p._scene_for_camera(source, "cloud_volume")
    assert fitted is p._scene_for_camera(source, "cloud_volume", preview_edge=60)
    assert fitted.stars is drift.stars and fitted.sprites is drift.sprites
    assert drift.volume.local_volume is None and source.volume.drift is None
    camera = FreeExploreCamera.for_volume(fitted.volume)
    camera.step(3., {"W"})
    assert 0.15 < camera.eye[2] < DRIFT_Z[1]
    changed = p.apply_local_edits_to_scene(source, (LocalEdit(.5, .5, .18, .23, .07),))
    fresh = p._scene_for_camera(changed, "cloud_volume")
    assert np.max(np.abs(fitted.volume.local_volume.reference[..., 3]
                         - fresh.volume.local_volume.reference[..., 3])) > .01


def test_fitted_radiance_survives_real_voxel_integration():
    d = p._scene_for_camera(_scene(), "cloud_drift")
    field = reconstruct_volume(d.volume, "emission", long_edge=113, slices=63)
    cells = field.voxels.astype('f')
    assert cells.shape == (63, 78, 113, 4) and cells.min() >= 0 and np.isfinite(cells).all()
    z, h, w = cells.shape[:3]
    y, x = np.mgrid[:h, :w]
    ds = (DRIFT_Z[1] - DRIFT_Z[0]) / z * np.sqrt(
        1 + ((((x+.5)*2/w-1) * d.aspect)**2 + ((y+.5)*2/h-1)**2) / default_camera_z()**2)
    result = np.zeros((h, w, 3))
    for cell in cells:
        tau = cell[..., 3] * ds
        integral = np.divide(-np.expm1(-tau), tau, out=np.ones_like(ds), where=tau > 0)
        result = result * np.exp(-tau[..., None]) + cell[..., :3] * (ds * integral)[..., None]
    np.testing.assert_allclose(result, field.reference[..., :3], rtol=.001, atol=.0001)


def test_analytic_inside_reverse_lateral_and_empty_volume():
    fitted = p._scene_for_camera(_scene(), "cloud_volume")
    shape = (37, 29, 45, 4)
    grid = np.full(shape, (.5, .25, .125, 1.), np.float16)
    data = replace(fitted.volume.local_volume, voxels=grid, reference=np.zeros(shape[1:], np.float16))
    volume = replace(fitted.volume, local_volume=data)
    config = p.HdCloudRenderConfig(99, 79, supersample=False)
    with p.WgpuHdCloudRenderer() as renderer:
        renderer.upload_scene(volume)
        for eye, target, length in (
            ((0., 0., -1.6), (0., 0., 0.), DRIFT_Z[1] - DRIFT_Z[0]),
            ((0., 0., 0.), (0., 0., 1.), DRIFT_Z[1] - .05),
            ((0., 0., 0.), (1., 0., 0.), volume.aspect - .05),
        ):
            observed = renderer.render_frame(CameraPose(eye, target), config)[39, 49]
            optical = np.array([.5, .25, .125]) * (-np.expm1(-length))
            np.testing.assert_allclose(observed, -255 * np.expm1(-optical), atol=1)
        grid.fill(0.)
        renderer.upload_scene(volume)
        home = CameraPose((0., 0., default_camera_z()), (0., 0., 0.))
        assert not renderer.render_frame(home, config).any()
        back = CameraPose((0., 0., -.5), (0., 0., .5))
        renderer.upload_scene(volume, replace(fitted.stars, radii=np.full(2, .09, 'f')))
        assert renderer.render_frame(back, config).max() > 0


def test_hidden_return_changes_side_view_without_stars_and_keeps_home():
    scene = _scene()
    drift = p._scene_for_camera(scene, "cloud_drift")
    fitted = p._scene_for_camera(scene, "cloud_volume")
    full = fitted.volume.local_volume
    control = reconstruct_volume(drift.volume, "emission", complete_hidden=False)
    np.testing.assert_array_equal(full.reference, control.reference)
    np.testing.assert_array_equal(full.voxels[..., 3], control.voxels[..., 3])
    cfg = p.CameraExportConfig("cloud_volume", dolly_fraction=.55, orbit_deg=24, output_width=192,
                               duration_sec=2, fps=12)
    path, _ = p.build_camera_path_for_scene(scene, cfg)
    config = p.HdCloudRenderConfig(192, 132, supersample=False)
    with p.WgpuHdCloudRenderer() as r:
        r.upload_scene(drift.volume)
        old = r.render_frame(path.poses[-1], config)
        r.upload_scene(fitted.volume)
        np.testing.assert_allclose(r.render_frame(path.poses[0], config), scene.reference_preview, atol=2)
        side = r.render_frame(path.poses[-1], config)
        assert side.min() > 0
        r.upload_scene(replace(fitted.volume, local_volume=control))
        np.testing.assert_allclose(r.render_frame(path.poses[0], config), scene.reference_preview, atol=2)
        assert np.abs(side.astype('f') - r.render_frame(path.poses[-1], config)).mean() > .2
        r.upload_scene(drift.volume)
        np.testing.assert_array_equal(r.render_frame(path.poses[-1], config), old)
    frames, fps = p.render_preview_sequence(scene, cfg, preview_width=96, max_frames=8)
    assert len(frames) == 8 and fps == 4 and frames[-1].shape == (66, 96, 3)


def test_clipping_near_plane_keeps_distant_thin_emitter_stationary():
    fitted = p._scene_for_camera(_scene(), "cloud_volume")
    cells = np.zeros((51, 25, 31, 4), np.float16)
    cells[16, ..., 0] = 15.
    reference = np.zeros(cells.shape[1:], np.float16)
    reference[..., 3] = .91  # photographed detail lies behind the camera
    grid = replace(fitted.volume.local_volume, voxels=cells, reference=reference)
    config = p.HdCloudRenderConfig(51, 35, supersample=False)
    with p.WgpuHdCloudRenderer() as renderer:
        renderer.upload_scene(replace(fitted.volume, local_volume=grid))
        values = []
        for z in np.linspace(.86, .03, 27):
            pose = CameraPose((0., 0., z), (0., 0., -1.))
            values.append(int(renderer.render_frame(pose, config)[17, 25, 0]))
        assert min(values) > 90 and max(values) - min(values) <= 1
        passed = CameraPose((0., 0., -.45), (0., 0., -1.))
        assert not renderer.render_frame(passed, config).any()


def test_foreground_dust_attenuates_only_stars_behind_it():
    fitted = p._scene_for_camera(_scene(), "cloud_volume")
    cells = np.zeros((96, 64, 128, 4), np.float16)
    cells[53:69, :, 67:, 3] = 14.  # right of centre, between the two stars
    grid = replace(fitted.volume.local_volume, voxels=cells, reference=np.zeros(cells.shape[1:], np.float16))
    stars = replace(fitted.stars, positions=np.array([[0., .42, .72], [0., -.24, -.50]], 'f'),
                    radii=np.array([.075, .09], 'f'))
    config = p.HdCloudRenderConfig(192, 132, calibrate_sprite_flux=True, supersample=False)
    with p.WgpuHdCloudRenderer() as renderer:
        renderer.upload_scene(replace(fitted.volume, local_volume=grid), stars)
        home = renderer.render_frame(CameraPose((0., 0., default_camera_z()), (0., 0., 0.)), config)
        side = renderer.render_frame(CameraPose((.60, 0., 2.20), (0., 0., -.5)), config)
        assert home[66:].max() > 30
        assert side[:66].max() > .7 * home[:66].max()
        assert side[66:].max() < .25 * home[66:].max()


def test_rear_light_in_front_of_a_dust_sheet_keeps_its_flux():
    # Half of the rear basis lies on the camera side of the absorber.
    mass = np.zeros((4, 2, 3, 3), "f")
    mass[[0, 2], ..., 0] = 1
    mass[1, ..., 2] = 1
    mass[3, ..., 1] = 1
    step = np.ones((2, 3), "f")
    light = np.ones((2, 3, 3), "f")
    grid = _fit_coefficients(mass, step, light, light * .5, step * 2., None).astype("f")
    np.testing.assert_allclose(grid[[0, 2], ..., :3], .25, atol=.0005)
    actual = grid[3, ..., :3] + grid[2, ..., :3] + np.exp(-2.) * grid[0, ..., :3]
    np.testing.assert_allclose(actual, light, atol=.001)


def test_galaxy_dust_and_nucleus_move_with_depth_offset():
    from deepskycraft.cloud_structure import fit_form
    y, x = np.mgrid[-1:1:56j, -1:1:84j].astype("f")
    disk = np.exp(-4*x*x - 12*y*y)
    rgb = np.repeat(disk[..., None], 3, axis=2)
    mid = .1*y + .12*disk

    def make(z):
        return fit_form("galaxy", z, z, z, disk, disk, disk, disk, disk, rgb, disk, .45, .75)
    first, shifted = make(mid), make(mid+.045)
    np.testing.assert_allclose(shifted.supports[..., :3].astype('f') - first.supports[..., :3],
                               .045, atol=.0004)
