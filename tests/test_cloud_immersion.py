"""Independent physical supports, source fidelity and immersive camera integration."""

from concurrent.futures import CancelledError
from dataclasses import replace
from pathlib import Path
from threading import Event

import cv2
import numpy as np
from PIL import Image
import pytest

from test_cloud_drift import _scene
from deepskycraft import cli, pipeline as p
from deepskycraft.cloud_detail import PhotoSource, _native_band, _oriented_fibres, _strand_contrast, build_detail
from deepskycraft.cloud_lighting import MATERIALS, Emitter, _shadow_maps, illuminate_volume
from deepskycraft.cloud_structure import fit_form
from deepskycraft.contracts import CameraPose, StarField, default_camera_z
from deepskycraft.local_volume import reconstruct_volume
from deepskycraft.presets import TARGET_PROFILES
from deepskycraft.project_io import ProjectState, load_project, save_project
from deepskycraft.star_separation import extract_star_sprite_atlas
from deepskycraft.stellar_profiles import _core_profile


@pytest.mark.parametrize("target", sorted(TARGET_PROFILES))
def test_target_material_preserves_energy_and_shape(target):
    scene = replace(_scene(), resolved_target_type=target)
    cloud = p._scene_for_camera(scene, "cloud_drift").volume
    raw = reconstruct_volume(cloud, target, multiscale=True, long_edge=84, slices=48)
    grid = illuminate_volume(raw, scene.stars, scene.aspect, default_camera_z(), target)
    assert grid.illumination.albedo == MATERIALS[target][0]
    assert all(s.g == MATERIALS[target][1] for s in grid.illumination.sources)
    assert np.isfinite(grid.voxels).all() and grid.voxels.min() >= 0
    assert grid.voxels[..., :3].max() > 0 and grid.voxels[..., 3].max() > 0
    assert grid.supports.shape == grid.reference.shape
    np.testing.assert_array_equal(grid.supports[..., 0], grid.reference[..., 3])
    assert (grid.supports[..., 2] >= grid.supports[..., 1]).mean() > .98
    assert np.all(np.isfinite(grid.illumination.incident))


def test_parallel_shadow_slabs_match_serial_including_partial_last_slab(monkeypatch):
    sigma = np.random.default_rng(42).uniform(0., 5., size=(27, 47, 58)).astype('f')
    lamps = (Emitter((.25, .12, -.37), (1., .5, .8), .09, 3., .53),
             Emitter((-.11, .1, .45), (1., .8, .38), .1, 2., .48))
    monkeypatch.setattr("deepskycraft.cloud_lighting.os.cpu_count", lambda: 1)
    serial = _shadow_maps(sigma, lamps, 1.23, default_camera_z(), None)
    monkeypatch.setattr("deepskycraft.cloud_lighting.os.cpu_count", lambda: 8)
    parallel = _shadow_maps(sigma, lamps, 1.23, default_camera_z(), None)
    np.testing.assert_array_equal(serial, parallel)
    cancel = Event()
    cancel.set()
    with pytest.raises(CancelledError):
        _shadow_maps(sigma, lamps, 1.23, default_camera_z(), cancel)


def test_material_geometry_responds_to_observed_shape():
    y, x = np.mgrid[-1:1:96j, -1:1:96j].astype('f')
    ring = np.exp(-((np.hypot(x, y) - .64)/.055)**2)
    disk = np.exp(-3*x*x - 11*y*y)
    lane = np.exp(-((y - .20)/.14)**2)
    def fit(t, signal, blue=1.):
        rgb = np.stack((signal, signal, signal*blue), axis=2)
        z = np.zeros_like(x)
        return fit_form(t, z, z+.07, z+.25, signal, signal, lane, ring, signal, rgb, z+.8, 1., .8)
    galaxy = fit("galaxy", disk)
    assert galaxy.width[48, 48] > 1.3 * galaxy.width[14, 14]
    assert galaxy.absorber[48, 48] < galaxy.face[48, 48]
    assert galaxy.absorber[58, 48] > galaxy.absorber[38, 48]
    shell = fit("remnant", ring)
    assert (shell.face-shell.back)[48, 48] > (shell.face-shell.back)[48, 86] + .15
    dark = fit("dark_dust", disk)
    assert dark.absorber[57, 48] > dark.absorber[30, 48] > dark.face[30, 48]
    gas = fit("emission", disk)
    assert gas.back[48, 48] < gas.back[10, 12] - .12
    blue = fit("reflection", .45*disk, blue=2)
    assert blue.face[48, 48] > fit("reflection", .45*disk).face[48, 48] + .02


def test_fibres_are_directional_not_per_frame_grain():
    y, x = np.indices((140, 200), dtype='f')
    field = .43 + .17*np.cos(x*.44)
    coherence, bands = _oriented_fibres(field, 1., 13, None)
    assert coherence.mean() > .90
    np.testing.assert_array_equal(bands, _oriented_fibres(field, 1., 13, None)[1])
    along = np.abs(np.diff(bands[..., 0], axis=0)).mean()
    across = np.abs(np.diff(bands[..., 0], axis=1)).mean()
    assert along < .5*across
    assert np.corrcoef(field.ravel(), bands[..., 1].ravel())[0, 1] > .9
    assert not np.any(_oriented_fibres(np.full_like(y, .4), 1., 13, None)[0])


def test_native_band_excludes_star_and_replaced_file(tmp_path):
    y, x = np.indices((180, 240), dtype='f')
    photo = np.uint8(110 + np.sin(x*1.5)*5)
    photo[82:88, 72:78] = 255
    path = tmp_path / "细丝.png"
    Image.fromarray(photo).save(path)
    source = PhotoSource.capture(path)
    raw = source.luminance((60, 80))
    intensity = np.full((60, 80), 110/255, np.float32)
    mask = np.ones_like(intensity)
    band = _native_band(raw, intensity, mask, mask, None)
    assert band.shape == (*photo.shape, 1)
    assert np.mean(np.abs(band[:, 105:])) > .001
    assert np.max(np.abs(band[82:88, 72:78])) < .008
    Image.fromarray(photo[:64, :64]).save(path)
    assert source.luminance((60, 80)) is None


def test_stellar_mask_and_blue_clipping_protect_luminance():
    drift = p._scene_for_camera(_scene(), "cloud_drift").volume.drift
    signal = np.array([.2, .6, .9999], 'f')
    for layer in (drift.wall, drift.mist, drift.dust):
        layer[..., 3] = 0
    drift.far[..., :3] = -np.log1p(-signal)
    drift.far[:, ::2, 2] = -np.log(.006)
    stars = np.zeros((*drift.wall.shape[:2], 3), np.uint8)
    stars[40:70, 80:120] = 255
    detail = build_detail(drift, "reflection", 42, stars_image=stars)
    assert np.max(abs(detail.bands[..., 0])) < .006
    assert not np.any(detail.bands[48:60, 88:112])


@pytest.fixture(scope="module")
def shots():
    scene = _scene()
    reveal = p._scene_for_camera(scene, "cloud_reveal")
    immersion = p._scene_for_camera(scene, "cloud_immersion")
    return scene, reveal, immersion


def test_shares_camera_stars_and_unlit_cache_but_not_detail(shots):
    scene, previous, current = shots
    assert previous.stars is current.stars and previous.sprites is current.sprites
    assert previous.volume.local_volume.detail is None
    assert current.volume.local_volume.detail.target == "emission"
    assert p._scene_for_camera(scene, "cloud_immersion", preview_edge=128) is current
    assert p._scene_for_camera(scene, "cloud_reveal") is previous
    assert p._scene_for_camera(current, "cloud_volume").volume.local_volume is previous.volume.local_volume.illumination.unlit
    cfg = p.CameraExportConfig("cloud_immersion", orbit_deg=25., duration_sec=2, fps=12, dolly_fraction=.57)
    path = p.build_camera_path_for_scene(scene, cfg)[0]
    assert p.build_camera_path_for_scene(scene, replace(cfg, camera_mode="cloud_reveal"))[0] is path
    assert p.build_camera_path_for_scene(current, cfg)[0] == path
    _, pose = p._render_preview_with_pose(scene, cfg, .73, preview_width=128)
    assert pose == path.poses[round(.73*(path.num_frames-1))]
    frames, fps = p.render_preview_sequence(scene, cfg, preview_width=112, max_frames=5)
    assert len(frames) == 5 and fps == 2.5
    stop = Event()
    stop.set()
    with pytest.raises(CancelledError):
        p._scene_for_camera(scene, "cloud_immersion", cancel_event=stop)


def test_gpu_home_and_close_range_texture_binding(shots):
    scene, previous, current = shots
    home = CameraPose((0., 0., default_camera_z()), (0., 0., 0.))
    near = CameraPose((.13, .03, .64), (.02, 0., .03))
    cfg = p.HdCloudRenderConfig(192, 132, supersample=False)
    micro = replace(cfg, micro_filament=1.)
    with p.WgpuHdCloudRenderer() as gpu:
        gpu.upload_scene(previous.volume)
        original = gpu.render_frame(near, cfg)
        gpu.upload_scene(current.volume)
        launch = gpu.render_frame(home, cfg)
        np.testing.assert_allclose(launch, scene.reference_preview, atol=2.)
        np.testing.assert_array_equal(launch, gpu.render_frame(home, micro))
        off = gpu.render_frame(near, cfg)
        on = gpu.render_frame(near, micro)
        assert cv2.absdiff(on, off).mean() > .1
        assert cv2.absdiff(on, original).mean() > 1
        assert on.max(axis=2).min() > 0
        gpu.render_frame(home, cfg)
        np.testing.assert_array_equal(on, gpu.render_frame(near, micro))
        gpu.upload_scene(previous.volume)
        np.testing.assert_array_equal(original, gpu.render_frame(near, cfg))


def test_bright_wings_reject_holes_and_coloured_debris_without_mutating_atlas():
    y, x = np.mgrid[-32:33, -32:33].astype('f')
    clean = np.exp(-(x*x+y*y)/50.)[..., None] * np.array([.55, .39, .28], 'f')
    contaminated = clean.copy()
    for offset in (-8., 9.):
        contaminated[(x-offset)**2+(y+4)**2 < 8] = 0.
    contaminated[(x+11)**2+(y-6)**2 < 14] += [0., .13, .1]
    before = contaminated.copy()
    profile, peak = _core_profile(contaminated, np.zeros(2, 'f'), 5.)
    assert profile[28, 24] > .08
    assert profile[38, 21] < .08
    np.testing.assert_allclose(profile[32, 32:], profile[32, 32::-1])
    assert (np.diff(profile[32, 32:]) <= 0).all()
    np.testing.assert_allclose(peak, clean[32, 32])
    np.testing.assert_array_equal(before, contaminated)
    assert _core_profile(np.zeros_like(clean), np.zeros(2, 'f'), 4.) is None


def test_tangent_detail_resolves_parallel_fibres_without_tile_seams():
    y, x = np.indices((352, 224), dtype='f')
    ridge = .42 + .018 * np.cos(.96*x + .12*y)
    response = _strand_contrast(ridge)
    assert np.corrcoef(response[18:-18, 18:-18].ravel(), ridge[18:-18, 18:-18].ravel())[0, 1] > .99
    assert np.max(np.abs(_strand_contrast(np.full_like(ridge, .4)))) < 1e-6
    for start in (160, 320):
        tiled = _strand_contrast(ridge[start-20:start+21])
        np.testing.assert_allclose(tiled[20], response[start], atol=1e-6)


@pytest.mark.parametrize("photographic", [False, True])
def test_fast_stars_have_one_smooth_exposure_and_keep_flux(shots, photographic):
    # A single isolated, unsaturated star. Recover the stellar contribution
    # from the same view without stars, allowing for screen headroom.
    volume = shots[2].volume
    home = default_camera_z()
    poses = [CameraPose((dx, 0., home), (dx, 0., 0.)) for dx in (-.23, 0., .23)]
    path = p.CameraPath(poses)
    cfg = p.HdCloudRenderConfig(576, 396, supersample=False)
    assert p._exposure_config(cfg, path, 1, False) is cfg
    assert p._exposure_config(cfg, path, 0, True) is cfg
    assert p._exposure_config(cfg, path, 2, True) is cfg
    moving = p._exposure_config(cfg, path, 1, True)
    assert moving.shutter_poses == (poses[0], poses[2])
    star = StarField(np.zeros((1, 3), 'f'), np.ones((1, 3), 'f'), np.array([.072], 'f'),
                     np.array([.21], 'f'), np.ones(1, 'f'), np.zeros(1, 'uint8'), 42)
    sprites = None
    if photographic:
        y, x = np.indices((132, 192), dtype='f')
        photo = .21 * np.exp(-((x-95.5)**2+(y-65.5)**2)/(2*1.19**2))
        sprites = extract_star_sprite_atlas(np.repeat(photo[..., None], 3, axis=2),
                                            np.array([[95.5, 65.5]], 'f'), star)
    with p.WgpuHdCloudRenderer() as gpu:
        gpu.upload_scene(volume)
        sky = gpu.render_frame(poses[1], cfg).astype('f')
        gpu.upload_scene(volume, star, sprites)
        still = gpu.render_frame(poses[1], cfg)
        exposed = gpu.render_frame(poses[1], moving)
        # The adjacent frame, but not this exposure, has just crossed
        # the lens. A vertical streak should survive that boundary.
        crossing = []
        for z in (.051, .049):
            shutter = replace(cfg, shutter_poses=(
                CameraPose((0., -.15, home), (0., -.15, 0.)),
                CameraPose((0., .15, z), (0., .15, z-1.))))
            crossing.append(gpu.render_frame(poses[1], shutter))
        static = replace(cfg, shutter_poses=(poses[1], poses[1]))
        np.testing.assert_array_equal(still, gpu.render_frame(poses[1], static))
    def signal(frame):
        return np.maximum(0, frame-sky) / np.maximum(1, 255-sky)
    a, b = signal(still), signal(exposed)
    for frame in crossing:
        stripe = signal(frame)
        assert stripe.max() < .75 * a.max()
        np.testing.assert_allclose(stripe.sum((0, 1)), a.sum((0, 1)), rtol=.09)
    assert np.abs(crossing[0].astype(float) - crossing[1]).max() <= 2
    np.testing.assert_allclose(b.sum((0, 1)), a.sum((0, 1)), rtol=.08)
    assert b.max() < .65*a.max()
    line = b[198].mean(axis=1)
    assert np.all(line[280:296] > .45*line.max())
    assert np.count_nonzero(np.diff((line > .16*line.max()).astype(int))) == 2
    assert abs(np.average(np.arange(len(line)), weights=line)-287.5) < 1.
    np.testing.assert_array_equal(still[:, :240], exposed[:, :240])


def test_measured_ridge_has_one_projection_and_near_clip_keeps_base_band(shots):
    volume = shots[2].volume
    g = volume.local_volume
    h, w = g.detail.bands.shape[:2]
    pose = CameraPose((.16, .0, .64), (.0, .0, .0))
    cfg = p.HdCloudRenderConfig(384, 264, supersample=False)
    supports = np.empty_like(g.supports)
    supports[:] = (0., .12, .25, .5)
    ref = g.reference.copy()
    ref[..., 3] = 0
    bands = np.zeros_like(g.detail.bands)
    native = np.zeros((h, w, 1), np.float16)

    def render():
        detail = replace(g.detail, bands=bands, native=native)
        grid = replace(g, reference=ref, supports=supports, detail=detail)
        gpu.upload_scene(replace(volume, local_volume=grid))
        return gpu.render_frame(pose, cfg)

    with p.WgpuHdCloudRenderer() as gpu:
        base = render()
        native[:, w//2:w//2+2] = .078
        change = cv2.absdiff(base, render())[132].max(axis=1) > 1
        assert change.any() and np.count_nonzero(np.diff(change.astype(int)) == 1) == 1
        # Neither receiver intersects the central ray beyond the near plane.
        # The underlying measured photograph must retain its full contrast.
        native.fill(0)
        bands[:, w//2:w//2+2, 3] = .18
        np.testing.assert_array_equal(render(), base)
        bands.fill(0)
        supports[..., 1:3] = .63
        bands[..., 0] = .21
        np.testing.assert_array_equal(render()[127:137, 187:197], base[127:137, 187:197])


def test_project_export_and_angle_report(shots, tmp_path):
    scene = shots[0]
    cfg = p.CameraExportConfig("cloud_immersion", out_dir=tmp_path, output_width=192,
                               fps=8, duration_sec=1, orbit_deg=75., dolly_fraction=.57)
    state = ProjectState(p.VolumeSceneConfig(Path("M42.png")), cfg)
    assert load_project(save_project(tmp_path/"test.ds3d.json", state)) == state
    metrics = p.export_scene_video(scene, cfg)
    assert metrics["planned_orbit_deg"] == 40. and metrics["orbit_deg"] == 75.
    assert metrics["native_detail_size"] is None and metrics["detail_size"] == [192, 132]
    assert metrics["frames"] == 8 and Path(metrics["video_path"]).is_file()


def test_cli_passes_explicit_target_to_the_renderer(monkeypatch, tmp_path):
    monkeypatch.setattr(cli, "prepare_volume_scene", lambda cfg, **kw: cfg)
    captured = []
    def record(scene, camera, **kwargs):
        captured.append((scene.target_type, camera.camera_mode))
        return {}
    monkeypatch.setattr(cli, "export_scene_video", record)
    assert cli.main(["render", "--sample", "M45.jpg", "--no-gaia", "--camera", "cloud_immersion",
                     "--target-type", "dark_dust", "--out-dir", str(tmp_path)]) == 0
    assert captured == [("dark_dust", "cloud_immersion")]


def test_selective_shadows_match_thin_lane_better_than_bilinear():
    from deepskycraft.cloud_lighting import _coordinates, _resolve_shadow, optical_depth_to_source

    h, w, d = 36, 288, 12
    home, aspect = default_camera_z(), 1.5
    sigma = np.zeros((d,h,w), dtype="f")
    sigma[3:8, :, 142:145] = 11.
    lamps = (Emitter((.01, .04, .49), (1., 1., 1.), .1, 2., .5),)*2
    low = _shadow_maps(sigma, lamps, aspect, home, None)
    x,y,z,_ = _coordinates(sigma.shape, aspect, home)
    k = 2
    factor = 1-z[k]/home
    ref = np.exp(-optical_depth_to_source(sigma, x*factor, y*factor, z[k], lamps[0], aspect, home))
    before = cv2.resize(low[k], (w,h))[:,:,0]
    after = _resolve_shadow(sigma, k, low[k], x, y, z[k], lamps, aspect, home)[:,:,0]
    assert np.abs(after-ref).mean() < .7*np.abs(before-ref).mean()


def test_saturated_nucleus_stays_in_galaxy_but_compact_stars_separate():
    from deepskycraft.star_separation import _saturated_cores

    y, x = np.indices((560, 640), dtype="f")
    disk = .06 + .93 * np.exp(-((x-260)/95)**2 - ((y-200)/79)**2)
    # Tight stellar peak on the bulge plus an isolated saturated foreground star.
    disk += .65 * np.exp(-((x-316)**2 + (y-202)**2)/3)
    disk += 1.50 * np.exp(-((x-492)**2 + (y-146)**2)/100)
    rgb = np.repeat(disk.clip(0., 1.)[..., None], 3, axis=2)
    stars = np.array([[316., 202.]], dtype="f")
    widths = np.ones(1, dtype="f")
    old, _ = _saturated_cores(rgb, stars, widths)
    keep, _ = _saturated_cores(rgb, stars, widths, preserve_galaxy_core=True)
    assert np.min(np.linalg.norm(old - (260, 200), axis=1)) < 1.
    assert len(keep) == 2
    assert np.min(np.linalg.norm(keep - (316, 202), axis=1)) < 1.
    assert np.min(np.linalg.norm(keep - (492, 146), axis=1)) < 1.


@pytest.mark.parametrize("scale", [1, 2])
def test_companion_nucleus_does_not_leave_a_hole_beside_foreground_stars(scale):
    from deepskycraft.contracts import SceneImageSet
    from deepskycraft.star_separation import StarSeparationConfig, separate_stars_and_nebula

    y, x = np.indices((420 * scale, 640 * scale), dtype="f") / scale
    r2 = (x-164)**2 + (y-92)**2
    # Tiny saturated centre on a broad satellite, well away from the main bulge.
    base = .12 + .855*np.exp(-((x-356)/80)**2 - ((y-257)/65)**2)
    base += .76*np.exp(-((x-164)/23)**2 - ((y-92)/16)**2) + .12*np.exp(-r2/3)
    photo = base.copy()
    for cx, cy in [(177, 90), (159, 104), (151, 85)]:
        photo += .34*np.exp(-((x-cx)**2 + (y-cy)**2)/1.5)
    photo += 1.25*np.exp(-((x-515)**2 + (y-90)**2)/12)
    rgb = np.repeat(photo.clip(0, 1)[..., None], 3, axis=2)
    result = separate_stars_and_nebula(SceneImageSet("satellite", rgb),
                                       StarSeparationConfig(preserve_galaxy_core=True))
    assert result.starless[r2 < 36].mean() > base[r2 < 36].mean() - .025
    assert result.starless[92*scale, 164*scale].min() > .85
    for cx, cy in [(177, 90), (515, 90)]:
        assert result.stars_rgb[cy*scale, cx*scale].max() > .16
        assert np.min(np.linalg.norm(result.peak_xy - np.array([cx, cy])*scale, axis=1)) < 1.
    np.testing.assert_allclose(result.starless + result.stars_rgb, rgb, atol=1.e-6)


def test_reflection_cluster_and_lights_share_depth_behind_dust():
    scene = _scene()
    photo = np.full_like(scene.starless_working, [.24, .52, .82])
    stars = replace(scene.stars, positions=np.array([[-.34, .10, .12], [.38, -.15, .18]], "f"),
                    radii=np.full(2, .32, "f"), source_codes=np.zeros(2, "uint8"))
    scene = replace(scene, starless_working=photo, resolved_target_type="reflection",
                    stars=stars, _reflection_source=(stars, None))
    fitted = p._scene_for_camera(scene, "cloud_immersion")
    home = default_camera_z()
    grid = fitted.volume.local_volume
    points = fitted.stars.positions
    uv = points[:, :2] / (1 - points[:, 2:] / home)
    np.testing.assert_allclose(uv, stars.positions[:, :2] / (1 - stars.positions[:, 2:] / home), atol=1.e-6)
    h, w = grid.reference.shape[:2]
    x, y = ((uv / [scene.aspect, -1] + 1) * [w/2, h/2]).astype(int).T
    assert np.all(points[:, 2] < grid.reference[y, x, 3])
    lamps = grid.illumination.sources
    assert {lamp.xyz for lamp in lamps} == set(map(tuple, points))


def test_asymmetric_halo_does_not_pull_star_off_its_saturated_center():
    from deepskycraft.star_separation import _saturated_cores

    y, x = np.indices((320, 360))
    photo = np.full((320, 360, 3), .20, 'f')
    photo[(x-139)**2 + (y-168)**2 < 14**2] = .93
    photo[(x-136)**2 + (y-170)**2 < 8**2] = 1.
    peaks, _ = _saturated_cores(photo, np.empty((0, 2), 'f'), np.empty(0, 'f'))
    np.testing.assert_allclose(peaks, [[136, 170]], atol=.1)


def test_reflection_fit_does_not_move_catalogue_stars_or_unrelated_faint_stars():
    from deepskycraft.cloud_drift import reflection_members

    scene = _scene()
    stars = replace(scene.stars, radii=np.array([.001, .35], "f"))
    grid = np.full((32, 48, 4), [.42, .95, 1.65, .12], "f")
    moved, _ = reflection_members(stars, None, scene.volume, grid)
    np.testing.assert_array_equal(moved.positions, stars.positions)
    np.testing.assert_array_equal(moved.radii, stars.radii)
