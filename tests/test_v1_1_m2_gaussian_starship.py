"""Photographic sampling, catalog geometry and on-device EWA compositing."""
from dataclasses import replace
from pathlib import Path
import sys

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from deepskycraft import (
    CameraPose, GaussianCloudConfig, GaussianNebulaCloud, GaussianRenderConfig, StarField,
    WgpuGaussianRenderer, augment_starship_corridor_starfield, build_gaussian_cloud,
)
from deepskycraft import astro_catalog as astro


def _photo(h=180, w=480):
    y, x = np.mgrid[-1:1:complex(h), -1:1:complex(w)]
    body = np.exp(-4*x*x - 7*y*y)
    lanes = 0.75 + 0.25*np.cos(310*x + 10*y)
    return (0.08 + (body * lanes)[..., None] * [0.82, 0.53, 0.46]).astype('f')


def test_high_resolution_geometry_seed_and_external_maps():
    rgb = _photo()
    cfg = GaussianCloudConfig(base_count=5500, detail_count=18000)
    plane = np.full(rgb.shape[:2], 0.5, 'f')
    cloud = build_gaussian_cloud(rgb, cfg, depth_input=plane, thickness_input=plane)
    deeper = build_gaussian_cloud(rgb, cfg, depth_input=plane+0.2, thickness_input=plane)
    assert cloud.count == cfg.base_count + cfg.detail_count
    assert cloud.positions.dtype == cloud.rotations.dtype == cloud.colors.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(cloud.rotations, axis=1), 1, atol=1e-6)
    np.testing.assert_allclose(deeper.positions[:, 2] - cloud.positions[:, 2], 0.14, atol=1e-6)
    assert np.all(cloud.scales > 0) and np.all((cloud.opacities > 0) & (cloud.opacities <= 1))
    detail = cloud.scales[cfg.base_count:]
    assert np.median(detail[:, 0] / detail[:, 1]) > 1.8
    assert (cloud.positions >= cloud.bounds_min).all() and (cloud.positions <= cloud.bounds_max).all()
    assert not build_gaussian_cloud(np.full_like(rgb, 0.19), cfg).count


def test_disk_plane_and_bulge():
    rgb = _photo()
    cloud = build_gaussian_cloud(rgb, GaussianCloudConfig(mode="galaxy_disk", base_count=16000, detail_count=8000))
    x,y,z = cloud.positions[:16000].T
    design = np.column_stack((x,y,np.ones_like(x)))
    plane = design @ np.linalg.lstsq(design, z, rcond=None)[0]
    assert np.corrcoef(z, plane)[0,1] > 0.95
    residual = z - plane
    assert residual[np.hypot(x,y)<0.12].std() > 1.5*residual[np.abs(x)>0.6].std()


def test_catalog_cache_dedup_wraparound_and_offline(tmp_path, monkeypatch):
    gaia = astro.GaiaSource(5, 359.999, 3, 4., 0.1, 7., 0.6)
    hip = astro.GaiaSource(90, 0.001, 3, 4., 0.2, 6.8)
    extra = replace(hip, source_id=91, ra_deg=12.)
    def cached(cone, cache, **kwargs):
        rows = cache.load(cone)
        if rows is None:
            rows = (hip,extra) if isinstance(cache, astro.HipparcosCatalogCache) else (gaia,)
            cache.store(cone, rows)
        return rows
    monkeypatch.setattr(astro, "query_gaia_dr3_cone", cached)
    monkeypatch.setattr(astro, "query_hipparcos_cone", cached)
    def query():
        return astro.query_widefield_catalog_stars(0, 3, inner_fov_deg=(1.,2.), cache_dir=tmp_path)
    assert query() == query() == (gaia, replace(extra,catalog="hipparcos"))
    def unavailable(*args, **kwargs):
        raise TimeoutError()
    monkeypatch.setattr(astro, "query_gaia_dr3_cone", unavailable)
    monkeypatch.setattr(astro, "query_hipparcos_cone", unavailable)
    assert query() == ()


def _stars(xyz):
    pos = np.asarray(xyz, 'f')
    return StarField(pos, np.ones_like(pos), np.full(len(pos), 0.003, 'f'),
                     np.linspace(0.03, 1.3, len(pos), dtype='f'),
                     np.zeros(len(pos),'f'), np.zeros(len(pos),'B'), 42)


def test_photo_distribution_density_and_catalog_depth():
    stars = _stars(np.zeros((2200,3)))
    bright = astro.GaiaSource(10, 358., 0., 30., 0.1, 4., -0.2)
    distant = astro.GaiaSource(11, 2., 0., None, None, 11., 2., "hipparcos")
    field = augment_starship_corridor_starfield(
        stars, aspect=1, widefield_sources=(bright,distant,replace(bright,ra_deg=0.2)),
        field_center_radec=(0.,0.), field_fov_deg=(1.,1.))
    assert field.count == stars.count + 4400 + 7040 + 2
    np.testing.assert_allclose(np.quantile(field.intensities[stars.count:-2], [0.1,0.5,0.95]),
                               np.quantile(stars.intensities,[0.1,0.5,0.95]),atol=0.025)
    np.testing.assert_array_equal(field.source_codes[-2:],[1,2])
    near, far = field.positions[-2:]
    assert near[0] > 0 > far[0] and 0.8 <= near[2] <= 9
    assert 6 <= np.linalg.norm(far) <= 18.001
    assert field.colors[-2,2] > field.colors[-2,0] and field.intensities[-2] > field.intensities[-1]


def test_gpu_occlusion_culling_and_minimum_star_core():
    cloud = GaussianNebulaCloud(
        np.array([[0,0,-0.1],[0,0,0.1]],'f'), np.full((2,3),0.25,'f'),
        np.array([[1,0,0,0]]*2,'f'), np.array([[1,0.5,0.2],[0,0,0]],'f'), np.ones(2,'f'),
        (-1.,)*3,(1.,)*3,1.,45.,"nebula",42)
    cfg = GaussianRenderConfig(192,192)
    pose = CameraPose((0,0,2),(0,0,0))
    with WgpuGaussianRenderer() as renderer:
        renderer.upload_scene(cloud)
        dark = renderer.render_frame(pose,cfg)
        bright = renderer.render_frame(replace(pose,eye=(0,0,-2)),cfg)
        assert bright[96,96,0] > 160 and dark[96,96,0] < 30
        assert not renderer.render_frame(replace(pose,target=(0,0,3)),cfg).any()
        star = _stars([[0,0,-16]])
        star.intensities[:] = 1
        renderer.upload_scene(replace(cloud,positions=cloud.positions + 100),star)
        pixels = renderer.render_frame(pose,cfg)[...,0]
        assert pixels.max() > 145 and 4 <= (pixels>90).sum() <= 35
        assert pixels[0,0] == 0


@pytest.mark.parametrize("eye", [(0,0,5), (0,0,1.75), (1.52,0,0.88)])
def test_resolved_filament_contrast_survives_projection(eye):
    rgb = _photo(192,512)
    cfg = GaussianCloudConfig(base_count=22000, detail_count=67000)
    flat = np.full(rgb.shape[:2],0.5,'f')
    pose = CameraPose(eye,(0,0,0))
    with WgpuGaussianRenderer() as renderer:
        scores = []
        for image in (rgb, cv2.GaussianBlur(rgb,(0,0),4)):
            renderer.upload_scene(build_gaussian_cloud(image,cfg,depth_input=flat))
            frame = renderer.render_frame(pose,GaussianRenderConfig(640,320))
            roi = cv2.cvtColor(frame[140:180,260:380],cv2.COLOR_RGB2GRAY)
            scores.append(cv2.magnitude(cv2.Sobel(roi,cv2.CV_32F,1,0),cv2.Sobel(roi,cv2.CV_32F,0,1)).mean())
        assert scores[0] > 1.25*scores[1]
