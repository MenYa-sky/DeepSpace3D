"""Step 4–5 regression coverage for catalogs, sprites, camera and the HD workbench."""

from dataclasses import replace
from pathlib import Path
import sys

from astropy import units as u
from astropy.table import Table
from astropy.wcs import WCS
import numpy as np
from PIL import Image
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from deepskycraft import (
    CameraPose, HdCloudConfig, HdCloudRenderConfig, StarField, WgpuHdCloudRenderer,
    build_hd_nebula_cloud, build_safe_cinematic_path, default_camera_z, extract_star_sprite_atlas,
)
from deepskycraft.astro_catalog import (
    GAIA_DR3_DEPTH_SOURCE, HIPPARCOS_DEPTH_SOURCE, GaiaCone, GaiaSource, HipparcosCatalogCache,
    bailer_jones_distance_pc, match_stars_to_gaia, query_hipparcos_cone,
)
from deepskycraft.camera_paths import pose_stays_within_frustum


def test_bailer_jones_mode_and_hipparcos_fallback() -> None:
    parallaxes = np.array([-1.0, 0.0, 0.1, 0.5, 1.0, 5.0, 10.0])
    distances = np.array([bailer_jones_distance_pc(w, 0.25) for w in parallaxes])
    assert np.all(np.diff(distances) < 0)
    assert np.all(np.isfinite(distances) & (distances >= 5) & (distances <= 12_000))
    assert bailer_jones_distance_pc(10.0, 0.001) == pytest.approx(100.0, rel=1e-4)
    assert bailer_jones_distance_pc(0.0, 1e6) == pytest.approx(2700.0, rel=1e-6)
    assert bailer_jones_distance_pc(1e6, 1.0) == 5.0
    assert bailer_jones_distance_pc(-1e6, 1.0) == 12_000.0
    r = bailer_jones_distance_pc(0.5, 0.25) / 1000
    assert r**3 / 1.35 - 2 * r**2 + (0.5 * r - 1) / 0.25**2 == pytest.approx(0, abs=1e-10)

    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    wcs.wcs.crval, wcs.wcs.crpix, wcs.wcs.cdelt = [315, 44], [40, 30], [-0.001, 0.001]
    peaks = np.array([[25, 23], [40, 30], [60, 42]])
    sky = wcs.pixel_to_world(*peaks.T)

    def source(index, w, s):
        return GaiaSource(index, sky[index].ra.deg, sky[index].dec.deg, w, s, 7.0)

    result = match_stars_to_gaia(
        peaks, np.arange(len(peaks)), wcs, [source(0, 0.9, 0.5), source(1, 1, 1)],
        hipparcos_sources=[source(0, 10, 1), source(1, 20, 1), source(2, 4, 1)],
        camera_z=default_camera_z(), seed=42, nebula_distance_pc=500, min_parallax_snr=1.5, deeper=True,
    )
    np.testing.assert_array_equal(
        result.source_codes, [GAIA_DR3_DEPTH_SOURCE, HIPPARCOS_DEPTH_SOURCE, HIPPARCOS_DEPTH_SOURCE],
    )
    assert (result.gaia_parallax_count, result.hipparcos_parallax_count) == (1, 2)
    assert result.z[1] > result.z[2] > 0 > result.z[0]
    assert result.confidences[1] > result.confidences[2] > result.confidences[0] > 0.25


def test_hipparcos_vizier_cache_and_network_failure(tmp_path, monkeypatch) -> None:
    from astroquery import vizier
    from requests import ConnectionError

    cone = GaiaCone(315, 44, 0.9)
    cache = HipparcosCatalogCache(tmp_path)
    table = Table({"HIP": [42], "RArad": [315] * u.deg, "DErad": [44] * u.deg,
                   "Plx": [8.0], "e_Plx": [0.5], "Hpmag": [6.5]})
    calls = []

    class FakeVizier:
        def __init__(self, **kwargs):
            assert "e_Plx" in kwargs["columns"]
            self.mirror = kwargs.get("vizier_server")

        def query_region(self, center, *, radius, catalog, cache):
            calls.append((center.ra.deg, radius.to_value(u.deg)))
            assert catalog == "I/311/hip2" and cache is False
            if center.ra.deg < 315:
                raise ConnectionError("offline")
            if center.ra.deg > 315 and self.mirror is None:
                raise ConnectionError("primary offline")
            return {catalog: table}

    monkeypatch.setattr(vizier, "Vizier", FakeVizier)
    assert query_hipparcos_cone(cone, cache=cache, allow_network=False) == ()
    records = query_hipparcos_cone(cone, cache=cache)
    assert records == (GaiaSource(42, 315, 44, 8, 0.5, 6.5),)
    assert query_hipparcos_cone(cone, cache=cache, allow_network=False) == records
    assert calls == [(315, 0.9)]
    missed = replace(cone, ra_deg=314)
    assert query_hipparcos_cone(missed, cache=cache) == ()
    assert cache.load(missed) is None
    assert query_hipparcos_cone(replace(cone, ra_deg=316), cache=cache) == records
    assert calls[-4:] == [(314, 0.9), (314, 0.9), (316, 0.9), (316, 0.9)]


def _stars(xy: np.ndarray, z: np.ndarray, width: int, height: int, sigma: float = 1.5) -> StarField:
    pixel = (2.0 / height) * (1.0 - z / default_camera_z())
    return StarField(
        np.column_stack(((xy[:, 0] + 0.5 - width / 2) * pixel,
                         (height / 2 - xy[:, 1] - 0.5) * pixel, z)).astype(np.float32),
        np.ones((len(xy), 3), np.float32), (4 * sigma * pixel).astype(np.float32),
        np.full(len(xy), 0.6, np.float32), np.ones(len(xy), np.float32), np.zeros(len(xy), np.uint8), 42,
    )


def test_sprite_tiles_partition_overlapping_light_and_fade_to_zero() -> None:
    h, w, tile_size = 64, 96, 33
    xy = np.array([[43, 31], [47, 31]])
    y, x = np.ogrid[:h, :w]
    light = sum(0.4 * np.exp(-((x - cx)**2 + (y - cy)**2) / (2 * 1.5**2)) for cx, cy in xy)
    rgb = np.repeat(light[..., None], 3, axis=2).astype(np.float32)
    stars = _stars(xy, np.array([0.6, -0.8]), w, h)
    sprites = extract_star_sprite_atlas(rgb, xy, stars, tile_size=tile_size)
    assert sprites.atlas_rgb.dtype == np.float32 and sprites.star_indices.dtype == np.int32
    np.testing.assert_array_equal(sprites.positions, stars.positions[sprites.star_indices])
    selected_z = stars.positions[sprites.star_indices, 2]
    np.testing.assert_allclose(sprites.half_sizes, tile_size / h * (1 - selected_z / default_camera_z()))
    reconstructed = np.zeros_like(rgb)
    atlas_h, atlas_w = sprites.atlas_rgb.shape[:2]
    for index, rect in zip(sprites.star_indices, sprites.uv_rects, strict=True):
        u0, v0, u1, v1 = np.rint(rect * (atlas_w, atlas_h, atlas_w, atlas_h)).astype(int)
        tile = sprites.atlas_rgb[v0:v1, u0:u1]
        assert np.count_nonzero(tile[[0, -1], :, :]) == np.count_nonzero(tile[:, [0, -1], :]) == 0
        cx, cy = xy[index]
        half = tile_size // 2
        reconstructed[cy-half:cy+half+1, cx-half:cx+half+1] += tile
    assert reconstructed.sum() == pytest.approx(rgb.sum(), rel=1e-4)
    np.testing.assert_allclose(reconstructed, rgb, atol=2e-5)


def test_gpu_sprite_photo_alignment_no_double_draw_and_dust_occlusion() -> None:
    h, w = 64, 96
    xy = np.array([[46.25, 31.65]])
    photo = np.full((h, w, 3), 0.16, dtype=np.float32)
    rgb = np.zeros_like(photo)
    rgb[32, 44:51] = (0.15, 0.10, 0.05)
    rgb[30:35, 46] = (0.36, 0.28, 0.13)
    cloud = build_hd_nebula_cloud(photo, config=HdCloudConfig(mesh_long_edge=24, depth_samples=4))
    cloud = replace(cloud, dust_transmittance=np.full((h, w), 0.20, np.float32))
    home = CameraPose((0, 0, default_camera_z()), (0, 0, 0))
    config = HdCloudRenderConfig(w, h)

    with WgpuHdCloudRenderer() as renderer:
        renderer.upload_scene(cloud)
        base = renderer.render_frame(home, config).astype(float)
        contributions = []
        for z in (cloud.bounds_max[2] + 0.1, cloud.bounds_min[2] - 0.1):
            stars = _stars(xy, np.array([z]), w, h)
            sprites = extract_star_sprite_atlas(rgb, xy, stars)
            renderer.upload_scene(cloud, stars, sprites)
            frame = renderer.render_frame(home, config)
            renderer.upload_scene(cloud, sprites=sprites)
            np.testing.assert_array_equal(renderer.render_frame(home, config), frame)
            contributions.append(frame.astype(float) - base)
        front, back = contributions
        np.testing.assert_allclose(front, rgb * 255, atol=1.25)
        assert 0 < back.sum() < 0.25 * front.sum()


def test_reflection_cluster_anchors_bright_star_without_flattening_field():
    from deepskycraft.pipeline import _reflection_star_depths
    h, w = 64, 96
    cloud = build_hd_nebula_cloud(np.full((h, w, 3), 0.16, np.float32))
    xy = np.array([[35, 24], [53, 37], [60, 20]])
    stars = _stars(xy, np.array([1.8, 1.2, -1.6]), w, h, sigma=4)
    stars = replace(stars, intensities=np.array([0.95, 0.03, 0.02], np.float32))
    adjusted = _reflection_star_depths(cloud, stars, xy)
    z = adjusted.positions[:, 2]
    assert z[0] == pytest.approx(cloud.front_depth[24, 35])
    assert z[1] > z[0] > z[2] and z[2] == pytest.approx(-1.6)
    home = default_camera_z()
    ratios = (home - z) / (home - stars.positions[:, 2])
    np.testing.assert_allclose(adjusted.positions[:, :2], stars.positions[:, :2] * ratios[:, None])
    np.testing.assert_allclose(adjusted.radii, stars.radii * ratios)


@pytest.mark.parametrize("photographic", [True, False])
def test_moving_star_keeps_soft_profile_and_limited_diameter(photographic):
    h, w = 160, 256
    home_z = default_camera_z()
    y, x = np.ogrid[:h, :w]
    # A lateral dolly carries the star from the dark sky across the bright ridge.
    photo = np.ones((h, w, 3), np.float32) * np.where(x < 133, 0.12, 0.68).astype(np.float32)[..., None]
    cloud = build_hd_nebula_cloud(photo, config=HdCloudConfig(mesh_long_edge=80, depth_samples=4))
    xy = np.array([[126, 80]])
    stars = _stars(xy, np.array([1.10]), w, h, sigma=4.0)
    light = 0.60 * np.exp(-((x - 126)**2 + (y - 80)**2) / 32)
    pixels = np.repeat(light[..., None], 3, axis=2).astype(np.float32)
    sprites = extract_star_sprite_atlas(pixels, xy, stars) if photographic else None
    poses = [CameraPose((0, 0, home_z), (0, 0, 0)), CameraPose((-0.17, 0, 1.60), (-0.17, 0, 0), fov_y_deg=40)]
    config = HdCloudRenderConfig(w, h, calibrate_sprite_flux=True)
    with WgpuHdCloudRenderer() as renderer:
        renderer.upload_scene(cloud)
        bases = [renderer.render_frame(pose, config).astype(float) for pose in poses]
        renderer.upload_scene(cloud, stars, sprites)
        frames = [renderer.render_frame(pose, config) for pose in poses]
    profiles = [(frame[..., 0] - base[..., 0]) / np.maximum(255 - base[..., 0], 1)
                for frame, base in zip(frames, bases)]
    np.testing.assert_allclose(frames[0][80, 126], (0.12 + 0.6) * 255, atol=2)
    peak = np.unravel_index(profiles[1].argmax(), (h, w))
    assert bases[1][peak][0] > 150
    assert profiles[1].max() == pytest.approx(profiles[0].max(), abs=0.04)
    areas = [np.count_nonzero(profile > 0.5 * profile.max()) for profile in profiles]
    assert 0.98 < np.sqrt(areas[1] / areas[0]) < 1.21
    assert not np.any(frames[1][peak] >= 254)


def test_lateral_arc_sweeps_at_depth_inside_tapered_photo_bounds() -> None:
    aspect, home_z = 1.5, default_camera_z()
    depth_min, depth_max = -0.68, 0.53
    extent = 1.085 * (1.0 - depth_min / home_z)
    lower, upper = (-extent * aspect, -extent, depth_min), (extent * aspect, extent, depth_max)
    path = build_safe_cinematic_path(
        aspect=aspect, focus_xy=(0.11, -0.26), bounds_min=lower, bounds_max=upper, ray_aligned_bounds=True,
    )
    assert path.poses[0] == path.poses[-1] == CameraPose((0, 0, home_z), (0, 0, 0))
    eyes = np.asarray([pose.eye for pose in path.poses])
    cruise = eyes[72:228]
    assert np.ptp(cruise[:, 0]) > 0.42
    assert cruise[:, 2].max() < 0.58 * home_z
    assert np.abs(np.diff(cruise[70:85, 0])).min() > 0.003
    assert all(pose_stays_within_frustum(
        pose, aspect, lower, upper, 0.02, ray_aligned_home_z=home_z,
    ) for pose in path.poses)


def test_offscreen_workbench_defaults_to_hd_and_shows_sprite_counts(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import QEventLoop, QTimer
    from PySide6.QtWidgets import QApplication
    from deepskycraft.ui.workbench import DeepSkyCraftWorkbench

    photo = tmp_path / "star.png"
    y, x = np.ogrid[:64, :96]
    rgb = np.repeat((40 + 150 * np.exp(-((x - 32)**2 + (y - 24)**2) / 3))[..., None], 3, axis=2)
    rgb = np.rint(rgb).astype(np.uint8)
    Image.fromarray(rgb).save(photo)
    app = QApplication.instance() or QApplication([])
    window = DeepSkyCraftWorkbench()
    assert window._cache_root.is_relative_to(tmp_path)
    try:
        window.show()
        window._source_loaded(photo, rgb)
        window.use_gaia.setChecked(False)
        cfg = window._scene_config()
        assert (cfg.engine, cfg.depth_range, cfg.cloud_thickness, cfg.depth_samples) == ("hd_cloud", 0.85, 0.24, 16)
        assert [window.depth_samples.itemData(i) for i in range(window.depth_samples.count())] == [12, 16, 24]
        window.build_button.click()
        loop = QEventLoop()
        window._job.finished.connect(loop.quit)
        QTimer.singleShot(15_000, loop.quit)
        loop.exec()
        assert window.scene is not None, window.statusBar().currentMessage()
        assert window.scene.engine == "hd_cloud" and window.scene.sprite_count > 0
        assert f"像素精灵 {window.scene.sprite_count}" in window.focus_status.text()
        assert "Gaia 0  ·  Hipparcos 0" in window.focus_status.text()
        assert window.timeline.isEnabled() and window.export_button.isEnabled()
    finally:
        if window._job is not None:
            window._job.wait()
        window.close()
        app.processEvents()
