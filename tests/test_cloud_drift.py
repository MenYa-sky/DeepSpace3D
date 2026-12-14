"""Projection, material, stellar photometry and UI contracts for cloud drift."""

from concurrent.futures import CancelledError
from dataclasses import replace
from pathlib import Path
import sys
from threading import Event, get_ident

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from deepskycraft import pipeline as p
from deepskycraft.camera_paths import build_camera_template, pose_stays_within_frustum
from deepskycraft.cloud_drift import (
    DRIFT_Z, PROFILES, build_drift_field, drift_composition, drift_stars, recover_cloud_detail,
)
from deepskycraft.contracts import CameraPose, StarField, default_camera_z
from deepskycraft.free_explore import FreeExploreCamera
from deepskycraft.hd_cloud import build_hd_nebula_cloud
from deepskycraft.nebula_depth import LocalEdit
from deepskycraft.project_io import ProjectState, _validate_settings
from deepskycraft.star_separation import extract_star_sprite_atlas
from deepskycraft.web_export import _tour


def _scene():
    y, x = np.mgrid[-1:1:132j, -1:1:192j]
    wall = np.exp(-((x - 0.15 - 0.12 * np.cos(4 * y)) / 0.07)**2)
    dust = np.exp(-((x + 0.09 - y * 0.15) / 0.04)**2)
    gas = 0.06 * np.sin(31 * x) * np.cos(20 * y)
    photo = np.stack((0.31 + wall * 0.54 - dust * 0.2,
                      0.34 + 0.18 * wall - dust * 0.22, 0.48 + gas - 0.22 * dust), axis=-1).astype('f')
    cloud = build_hd_nebula_cloud(photo)
    stars = StarField(np.array([[0.05, 0., 1.72], [0.1, 0.2, 0.8]], 'f'),
                      np.ones((2, 3), 'f'), np.full(2, 0.02, 'f'), np.full(2, 0.6, 'f'),
                      np.array([0.3, 0.9], 'f'), np.array([0, 1], 'uint8'), 42)
    return p.PreparedVolumeScene("gas", p._rgb8(photo), cloud, stars, (0., 0.), None, 1, 0., cloud.aspect,
                                 starless_working=photo)


@pytest.mark.parametrize("target", PROFILES)
def test_fitted_columns_keep_original_radiance_and_have_gaps(target):
    scene = _scene()
    field = build_drift_field(scene.starless_working, scene.volume, scene.stars, target)
    assert all(np.isfinite(plane).all() for plane in field.planes())
    assert np.all(np.diff(field.centers, axis=-1) > 0)
    assert np.min(field.centers) > DRIFT_Z[0] and np.max(field.centers) < DRIFT_Z[1]
    light = field.far[..., :3].astype('f')
    for material in (field.wall, field.dust, field.mist):
        assert material[..., 3].max() > 0
        tr = np.exp(-material[..., 3:].astype('f'))
        light = light * tr + material[..., :3] * (1 - tr)
    np.testing.assert_allclose(-np.expm1(-light), scene.starless_working, atol=0.0005)


@pytest.mark.parametrize("target", ["emission", "reflection"])
def test_side_view_keeps_a_smooth_core_and_a_curved_filament_unbroken(target):
    # Each horizontal section of the scene has one luminous peak. The old
    # cut-out backing produced a second one only after a lateral move.
    y, x = np.mgrid[-1:1:256j, -1:1:256j].astype("f")
    cloud = np.exp(-((x / 0.42)**2 + (y / 0.39)**2))
    if target == "emission":
        light = 0.50 * cloud + 0.26 * np.exp(-((x / 0.16)**2 + ((y - 0.02) / 0.18)**2))
        photo = 0.12 + light[..., None] * np.array([1., 0.83, 0.78], "f")
        channel = 0
    else:
        band = np.exp(-((x - 0.09 * np.sin(5 * y)) / 0.047)**2)
        light = 0.36 * cloud + 0.29 * band + 0.14 * np.exp(-((x + 0.07) / 0.07)**2 - y*y / 0.08)
        photo = 0.10 + light[..., None] * np.array([0.39, 0.72, 1.], "f")
        channel = 2
    volume = build_hd_nebula_cloud(photo)
    empty = StarField(np.empty((0, 3), "f"), np.empty((0, 3), "f"), np.empty(0, "f"),
                      np.empty(0, "f"), np.empty(0, "f"), np.empty(0, "uint8"), 42)
    field = build_drift_field(photo, volume, empty, target)
    config = p.HdCloudRenderConfig(256, 256, supersample=False)
    with p.WgpuHdCloudRenderer() as renderer:
        renderer.upload_scene(replace(volume, drift=field))
        for side in (-0.35, 0., 0.35):
            frame = renderer.render_frame(CameraPose((side, 0., 1.47), (0., 0., 0.)), config)
            rows = frame[66:189, 40:216, channel].astype("f")
            left = np.maximum.accumulate(rows, axis=1)
            right = np.maximum.accumulate(rows[:, ::-1], axis=1)[:, ::-1]
            # Check the dip between peaks, not whether pixels hit pure black.
            assert (np.minimum(left, right) - rows).max() < 16
            assert rows.max() > 185
            if target == "reflection":
                assert rows.max(axis=1).min() > 125


def test_blue_filament_does_not_leave_a_green_edge_in_the_wall():
    photo = np.full((128, 128, 3), [0.11, 0.23, 0.31], "f")
    photo[:, 60:68] = (0.14, 0.54, 0.94)
    photo[:, :3] = 0
    field = build_drift_field(photo, build_hd_nebula_cloud(photo), _scene().stars, "reflection")
    wall = field.wall.astype("f")
    rear = field.far.astype("f")
    assert np.isfinite(wall).all()
    assert not np.any(wall[:, :3, :3]) and not np.any(rear[:, :3, :3])
    assert np.exp(-wall[:, :3, 3]).min() > 0.55
    # Both shoulders remain blue after the diffuse backlight moves away.
    assert np.all(wall[:, 54:74, 2] > wall[:, 54:74, 1])


def test_luminous_core_anchors_only_inferred_resolved_stars():
    scene = _scene()
    field = build_drift_field(scene.starless_working, scene.volume, scene.stars, "emission")
    field.far[..., :3] = 2.
    field.centers[..., 1] = 0.125
    resolved = replace(scene.stars, radii=np.full(2, 0.18, "f"))
    moved, _ = drift_stars(resolved, None, scene.volume, field)
    assert moved.positions[0, 2] == pytest.approx(0.125)
    np.testing.assert_array_equal(moved.positions[1], resolved.positions[1])
    small, _ = drift_stars(scene.stars, None, scene.volume, field)
    assert small.positions[0, 2] > 0.45


@pytest.mark.parametrize("aspect", [0.5625, 1., 1.52, 2.333])
def test_fixed_lens_single_pass_stays_on_photo(aspect):
    source = 1.52
    z = default_camera_z()
    path = build_camera_template("cloud_drift", num_frames=181, aspect=aspect, photo_aspect=source,
                                 focus_xy=(0.56, -0.42), framing_scale=min(1., source / aspect))
    assert path.poses[0].eye == (0., 0., z)
    assert len({pose.fov_y_deg for pose in path.poses}) == 1
    assert path.poses[-1] != path.poses[0] and path.poses[-1] == path.poses[-2]
    assert np.ptp([pose.eye[0] for pose in path.poses[74:]]) > 0.1
    extent = (1. - DRIFT_Z[0] / z) * 1.000002
    assert all(pose_stays_within_frustum(pose, aspect, (-extent * source, -extent, DRIFT_Z[0]),
                                        (extent * source, extent, DRIFT_Z[1]), 0., ray_aligned_home_z=z)
               for pose in path.poses)


def test_focus_edits_cancellation_and_inferred_stars():
    scene = _scene()
    focus, direction = scene._drift_composition
    assert abs(direction[0]) > 0.7
    assert focus != scene.auto_focus_xy
    manual = (0.4, 0.25)
    assert p.build_camera_path_for_scene(scene, p.CameraExportConfig("cloud_drift", focus_xy=manual))[1] == manual
    assert drift_composition(np.full((18, 21, 3), 0.14, 'f'), "emission", manual)[0] == manual
    cancel = Event()
    cancel.set()
    with pytest.raises(CancelledError):
        p._scene_for_camera(scene, "cloud_drift", cancel_event=cancel)
    assert scene._drift_cached is None
    drift = p._scene_for_camera(scene, "cloud_drift")
    assert drift is p._scene_for_camera(scene, "cloud_drift", preview_edge=96)
    assert p._scene_for_camera(scene, "elliptical").volume.drift is None
    camera = FreeExploreCamera.for_volume(drift.volume)
    assert camera.bounds_max[2] == DRIFT_Z[1]
    old, new = scene.stars, drift.stars
    np.testing.assert_array_equal(old.positions[1], new.positions[1])
    assert new.positions[0, 2] < 0.8
    def home_pixels(s):
        return np.column_stack((s.positions[:, :2], s.radii)) / (default_camera_z() - s.positions[:, 2:])
    np.testing.assert_allclose(home_pixels(old), home_pixels(new), rtol=1e-6)
    edited = p.apply_local_edits_to_scene(scene, (LocalEdit(0.5, 0.5, 0.16, 0.18, 0.07),))
    assert edited._drift_cached is None
    other = p._scene_for_camera(edited, "cloud_drift").volume.drift
    assert np.max(np.abs(other.centers - drift.volume.drift.centers)) > 0.02
    assert np.max(np.abs(other.far[..., 3] - drift.volume.drift.far[..., 3])) > 0.02


def test_strong_dollies_keep_moving_inside_the_safe_volume():
    depths = [build_camera_template("cloud_drift", num_frames=81, dolly_fraction=d).poses[-1].eye[2]
              for d in (0.50, 0.55, 0.60)]
    assert depths[0] > depths[1] > depths[2] > DRIFT_Z[1] + 0.05


def test_deep_approach_continues_during_sideways_arc():
    def track(dolly):
        path = build_camera_template("cloud_drift", num_frames=241, orbit_x_deg=0, dolly_fraction=dolly)
        return np.array([p.eye[2] for p in path.poses])

    # Keep the short take for existing comparisons. Stronger takes should
    # still be approaching in the middle of the reveal, even with zero yaw.
    shallow, deep = track(0.34), track(0.55)
    assert shallow[120] == shallow[-1]
    assert deep[120] - deep[194] > 0.2
    assert np.all(np.diff(deep) <= 1e-8)
    assert deep[-1] == deep[-2]


def test_return_extended_structure_without_removing_star_or_adding_light():
    rgb = np.full((64, 64, 3), 0.12, 'f')
    stars = StarField(np.zeros((1, 3), 'f'), np.ones((1, 3), 'f'), np.array([0.125], 'f'),
                      np.array([0.65], 'f'), np.ones(1, 'f'), np.zeros(1, 'uint8'), 42)
    peaks = np.array([[32., 32.]], 'f')
    residual = np.zeros_like(rgb)
    residual[32, 32] = 0.65
    residual[30:36, 43:47, 0] = 0.4
    atlas = extract_star_sprite_atlas(residual, peaks, stars)
    original = atlas.atlas_rgb.copy()
    corrected, sprites = recover_cloud_detail(rgb, p._rgb8(residual), peaks, stars, atlas, default_camera_z())
    assert corrected[32, 44, 0] > 0.4
    assert sprites.atlas_rgb.max() > 0.6
    np.testing.assert_array_equal(original, atlas.atlas_rgb)
    np.testing.assert_allclose(np.sum(corrected - rgb), np.sum(original - sprites.atlas_rgb), atol=1e-5)


def test_clipped_white_star_on_bright_gas_leaves_no_ring():
    y, x = np.mgrid[:96, :96]
    sky = np.broadcast_to(np.array([.93, .83, .80], "f"), (96, 96, 3)).copy()
    peak = 1. - sky[48, 48]
    residual = np.exp(-((x-48)**2 + (y-48)**2) / (2 * 3.5**2)).astype("f")[..., None] * peak
    stars = StarField(np.zeros((1, 3), "f"), (peak / peak.max())[None, :], np.array([8*3.5/96], "f"),
                      np.array([peak.max()], "f"), np.ones(1, "f"), np.zeros(1, "uint8"), 42)
    peaks = np.array([[48., 48.]], "f")
    atlas = extract_star_sprite_atlas(residual, peaks, stars)
    corrected, sprites = recover_cloud_detail(sky, p._rgb8(residual), peaks, stars, atlas, default_camera_z())
    np.testing.assert_allclose(corrected, sky, atol=1/255)
    np.testing.assert_allclose(sprites.atlas_rgb, atlas.atlas_rgb, atol=1/255)


def test_unresolved_wing_shares_motion_without_changing_input_atlas_or_catalogue():
    y, x = np.mgrid[:96, :96]
    light = .79 * np.exp(-((x-48)**2 + (y-48)**2)/17)
    light += .46 * np.exp(-((x-55)**2 + (y-48)**2)/2)
    signal = np.repeat(light[..., None], 3, axis=2).astype("f")
    sky = np.full_like(signal, .20)
    # The candidate on the left sits on a continuous wing of the primary.
    # The companion on the right has a distinct maximum on the photo.
    xy = np.array([[48, 48], [43, 48], [55, 48]], "f")
    positions = np.column_stack(((xy+.5-48)*[2/96, -2/96], np.zeros(3))).astype("f")
    stars = StarField(positions, np.ones((3, 3), "f"), np.array([1.7, 3.6, 1.2], "f")*8/96,
                      np.array([.79, .18, .46], "f"), np.ones(3, "f"), np.zeros(3, "uint8"), 42)
    atlas = extract_star_sprite_atlas(signal, xy, stars, tile_size=33)
    original = atlas.atlas_rgb.copy()
    scene = replace(_scene(), starless_working=sky, volume=build_hd_nebula_cloud(sky), stars=stars,
                    star_peak_xy=xy, stars_image=p._rgb8(signal), sprites=atlas, single_image=True,
                    resolved_target_type="reflection", aspect=1.)

    def tiles(sprites):
        result = np.zeros((3, *sky.shape), dtype="f")
        h, w = sprites.atlas_rgb.shape[:2]
        for i, rect in zip(sprites.star_indices, sprites.uv_rects):
            l, t, r, b = np.rint(rect * [w, h, w, h]).astype(int)
            cx, cy = xy[i].astype(int)
            result[i, cy-16:cy+17, cx-16:cx+17] = sprites.atlas_rgb[t:b, l:r]
        return result

    before = tiles(atlas)
    after = tiles(p._scene_for_camera(scene, "cloud_drift").sprites)
    assert after[1].sum() < .20 * before[1].sum()
    np.testing.assert_allclose(after.sum(axis=0), before.sum(axis=0), atol=1e-6)
    np.testing.assert_array_equal(after[2], before[2])
    np.testing.assert_array_equal(atlas.atlas_rgb, original)
    assert p._scene_for_camera(scene, "elliptical").sprites is atlas
    for source in (replace(scene, single_image=False),
                   replace(scene, stars=replace(stars, source_codes=np.array([0, 1, 0], "uint8")))):
        result = p._scene_for_camera(source, "cloud_drift")
        np.testing.assert_array_equal(result.sprites.atlas_rgb, original)


def test_reflection_scene_recovers_catalogue_distance_and_sprite_size():
    scene = _scene()
    stars = replace(scene.stars, radii=np.full(2, .35, "f"))
    h, w = scene.starless_working.shape[:2]
    uv = stars.positions[:, :2] / (1 - stars.positions[:, 2:] / default_camera_z())
    xy = ((uv / [w/h, -1] + 1) * [w/2, h/2] - .5).astype("f")
    atlas = extract_star_sprite_atlas(np.zeros_like(scene.starless_working), xy, stars)
    anchored, sprites = p._anchor_reflection_stars(scene.volume, xy, stars, atlas)
    assert abs(anchored.positions[1, 2] - stars.positions[1, 2]) > .2
    scene = replace(scene, stars=anchored, sprites=sprites, resolved_target_type="reflection",
                    _reflection_source=(stars, atlas))
    result = p._scene_for_camera(scene, "cloud_drift")
    np.testing.assert_allclose(result.stars.positions[1], stars.positions[1], rtol=1e-6)
    idx = np.flatnonzero(atlas.star_indices == 1)[0]
    np.testing.assert_allclose(result.sprites.half_sizes[idx], atlas.half_sizes[idx], rtol=1e-6)
    assert scene.stars is anchored


def test_reflection_glow_returns_once_even_where_two_stellar_cutouts_overlap():
    y, x = np.mgrid[:120, :120]
    sky = np.full((120, 120, 3), [.30, .43, .55], "f")
    xy = np.array([[50, 60], [70, 60]], "f")
    signal = np.exp(-((x-60)**2 + (y-60)**2)/1100)[..., None] * [.10, .22, .20]
    for cx, cy in xy:
        signal += .21 * np.exp(-((x-cx)**2 + (y-cy)**2)/5)[..., None]
    stars = StarField(np.zeros((2, 3), "f"), np.ones((2, 3), "f"), np.full(2, .11, "f"),
                      np.full(2, .4, "f"), np.ones(2, "f"), np.zeros(2, "uint8"), 42)
    atlas = extract_star_sprite_atlas(signal, xy, stars, tile_size=81)
    gas, sprites = recover_cloud_detail(sky, p._rgb8(signal), xy, stars, atlas,
                                        default_camera_z(), reflection=True)

    def combined(rgb, source):
        merged = rgb.copy()
        h, w = source.atlas_rgb.shape[:2]
        for i, rect in zip(source.star_indices, source.uv_rects):
            l, t, r, b = np.rint(rect * [w, h, w, h]).astype(int)
            cx, cy = xy[i].astype(int)
            merged[cy-40:cy+41, cx-40:cx+41] += source.atlas_rgb[t:b, l:r]
        return merged

    np.testing.assert_allclose(combined(gas, sprites), combined(sky, atlas), atol=1e-6)
    assert (gas[60, 50:71, 1] - sky[60, 50:71, 1]).min() > .10
    assert sprites.atlas_rgb.max() > .17


def test_gpu_integrates_without_stars_and_switches_back_to_hd():
    scene = _scene()
    drift = p._scene_for_camera(scene, "cloud_drift")
    cfg = p.CameraExportConfig("cloud_drift", output_width=192, duration_sec=2, fps=12)
    path, _ = p.build_camera_path_for_scene(scene, cfg)
    render = p.HdCloudRenderConfig(192, 132, supersample=False)
    with p.WgpuHdCloudRenderer() as r:
        r.upload_scene(scene.volume)
        baseline = r.render_frame(path.poses[-1], render)
        r.upload_scene(drift.volume)
        aligned = r.render_frame(path.poses[0], render)
        np.testing.assert_allclose(aligned, scene.reference_preview, atol=1)
        final = r.render_frame(path.poses[-1], render)
        assert np.min(final) > 0
        assert np.mean(np.abs(final.astype('f') - baseline)) > 1.
        behind = CameraPose((0., 0., -1.), (0., 0., -2.))
        assert not np.any(r.render_frame(behind, render))
        reverse = CameraPose((0., 0., default_camera_z()), (0., 0., 5.))
        assert not np.any(r.render_frame(reverse, render))
        r.upload_scene(scene.volume)
        np.testing.assert_array_equal(r.render_frame(path.poses[-1], render), baseline)
    frames, fps = p.render_preview_sequence(scene, cfg, preview_width=96, max_frames=8)
    assert len(frames) == 8 and fps == 4 and frames[-1].shape == (66, 96, 3)


@pytest.mark.parametrize("mode", ["cloud_drift", "cloud_volume", "cloud_reveal", "cloud_immersion"])
def test_desktop_camera_contract(mode):
    scene = _scene()
    camera = p.CameraExportConfig(mode)
    cfg = p.VolumeSceneConfig(Path("sample.jpg"))
    _validate_settings(ProjectState(cfg, camera))
    with pytest.raises(ValueError, match="高清云层"):
        _validate_settings(ProjectState(replace(cfg, engine="volume_r5"), camera))
    with pytest.raises(ValueError, match="云间漫游"):
        _tour(scene, camera, False)


def test_dust_moving_across_a_star_changes_only_the_background_psf():
    scene = _scene()
    field = p._scene_for_camera(scene, "cloud_drift").volume.drift
    field.centers[:] = (-0.6, 0., 0.36, 0.64)
    for plane in (field.far, field.wall, field.dust, field.mist):
        plane[:] = (0.10, 0.10, 0.10, 0.)
    field.dust[:, 101:, 3] = 1.3
    stars = replace(scene.stars, positions=np.array([[0., 0.42, 0.72], [0., -0.24, -0.50]], 'f'),
                    radii=np.array([0.12, 0.21], 'f'))
    config = p.HdCloudRenderConfig(192, 132, calibrate_sprite_flux=True, supersample=False)
    with p.WgpuHdCloudRenderer() as renderer:
        renderer.upload_scene(replace(scene.volume, drift=field), stars)
        home = renderer.render_frame(CameraPose((0., 0., default_camera_z()), (0., 0., 0.)), config)
        side = renderer.render_frame(CameraPose((0.60, 0., 2.20), (0., 0., -0.5)), config)
    assert side[:66].max() >= 0.85 * home[:66].max()
    assert side[66:].max() < 0.55 * home[66:].max()


@pytest.mark.parametrize("camera", ["cloud_drift", "cloud_volume", "cloud_reveal", "cloud_immersion"])
def test_workbench_cloud_drift_prepares_exploration_off_thread(monkeypatch, camera):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from deepskycraft.ui import workbench

    app = QApplication.instance() or QApplication([])
    w = workbench.DeepSkyCraftWorkbench(cache_root=Path(".cache/drift-ui-test").absolute())
    try:
        scene = _scene()
        w._restore_camera_settings(p.CameraExportConfig(camera, duration_sec=8, output_width=1920))
        w.sample_path = Path("missing-drift-fixture.jpg")
        w.scene, w._input_aspect = scene, scene.aspect
        w._built_cfg = w._scene_config()
        w._sync_actions()
        assert w._camera_config().camera_mode == camera
        assert w.timeline.maximum() == 239
        assert w.export_button.isEnabled() and not w.web_export_button.isEnabled()
        calls = []
        def prepare(source, mode, *, cancel_event):
            calls.append((get_ident(), cancel_event, mode))
            return p._scene_for_camera(source, mode, cancel_event=cancel_event)
        monkeypatch.setattr(workbench, "_scene_for_camera", prepare)
        w.explore_button.click()
        assert w._job.wait(10000)
        app.processEvents()
        assert calls[0][0] != get_ident() and calls[0][1] is not None and calls[0][2] == camera
        assert w._explore_camera is not None and w.explore_button.isChecked()
        w.focus_mode_button.click()
        assert w._explore_camera is None
        w._select_camera_mode("elliptical")
        assert w.web_export_button.isEnabled()
        w._select_camera_mode(camera)
        w.engine.setCurrentIndex(w.engine.findData("volume_r5"))
        assert w.camera_mode.currentData() == "elliptical"
        assert not w.camera_mode.model().item(w.camera_mode.findData(camera)).isEnabled()
    finally:
        w.sample_path = None
        w.close()
