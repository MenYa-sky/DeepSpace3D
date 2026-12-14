"""M8 photographic fidelity regressions through the normal HD scene builder."""
from dataclasses import replace
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from deepskycraft.contracts import CameraPose, SceneImageSet, default_camera_z
from deepskycraft.hd_cloud import HdCloudConfig
from deepskycraft.pipeline import _reconstruct_hd_cloud
from deepskycraft.renderers.wgpu_hd_cloud_renderer import HdCloudRenderConfig, WgpuHdCloudRenderer
from deepskycraft.star_separation import _unblended_centers
from verify_m8 import bead_runs, inspect_residual, seam_gradient


def build(rgb, preset="emission"):
    photo = rgb.astype(np.float32)
    scene, _ = _reconstruct_hd_cloud(
        SceneImageSet("m8", photo), np.uint8(photo*255), HdCloudConfig(mesh_long_edge=80),
        use_gaia=False, depth_preset=preset,
    )
    return scene


def test_wide_halo_conserved_outside_sprite_and_sharp_core_moves_once():
    y, x = np.mgrid[:240, :320]
    r2 = (x-160.2)**2 + (y-119.8)**2
    light = .16 + .62*np.exp(-r2/12) + .32*np.exp(-r2/(2*28**2))
    photo = np.clip(light[..., None] * [0.92, 0.98, 1.03], 0, 1)
    scene = build(photo, "reflection")
    assert scene.sprite_count == 1
    annulus = (r2 >= 34**2) & (r2 < 55**2)
    np.testing.assert_allclose(scene.starless_working[annulus], photo[annulus], atol=.025)
    assert inspect_residual(scene.starless_working) == 0
    with WgpuHdCloudRenderer() as renderer:
        renderer.upload_scene(scene.volume, scene.stars, scene.sprites)
        frame = renderer.render_frame(CameraPose((0, 0, default_camera_z()), (0, 0, 0)),
                                      HdCloudRenderConfig(320, 240, calibrate_sprite_flux=True))
    area = np.s_[88:152, 128:192]
    ref = np.uint8(np.rint(255*photo))
    assert cv2.PSNR(frame[area], ref[area]) >= 35
    assert np.abs(frame[area].astype(float) - ref[area]).mean() < 2


def test_soft_stars_leave_no_compact_sources_or_side_view_beads():
    y, x = np.mgrid[:240, :320]
    sky = .19 + .11*np.exp(-((y-83-.2*x)/3)**2)
    light = sky.copy()
    centers = [(69, 65, 3.5), (152, 96, 4.1), (215, 174, 5.0)]
    for cx, cy, sigma in centers:
        light += .62*np.exp(-((x-cx)**2+(y-cy)**2)/(2*sigma**2))
    photo = np.repeat(light[..., None], 3, axis=2)
    scene = build(photo)
    assert len(scene.star_peak_xy) == len(centers)
    for cx, cy, _ in centers:
        assert np.min(np.linalg.norm(scene.star_peak_xy - (cx, cy), axis=1)) < 1.5
        assert abs(scene.starless_working[cy,cx,0] - sky[cy,cx]) < .035
    assert inspect_residual(photo) == 3
    assert inspect_residual(scene.starless_working) == 0
    with WgpuHdCloudRenderer() as renderer:
        renderer.upload_scene(scene.volume, scene.stars, scene.sprites)
        frame = renderer.render_frame(CameraPose((.34,.05,1.85), (0,0,0)),
                                      HdCloudRenderConfig(320,240,calibrate_sprite_flux=True))
    assert not bead_runs(frame)
    beaded = frame.copy()
    for n in range(6):
        cv2.circle(beaded, (25+5*n, 30+2*n), 1, (220,220,220), -1)
    assert bead_runs(beaded)


def test_bright_core_dust_interface_stays_continuous_in_side_view():
    y, x = np.mgrid[:240,:320]
    body = .73*np.exp(-((x-148)/53)**2-((y-124)/65)**2)
    lane = .65*np.exp(-((x-116-.25*(y-120))/6)**2)
    photo = .16 + (body*(1-lane))[...,None] * [1.05,.84,.70]
    scene = build(photo)
    cloud = scene.volume
    np.testing.assert_allclose(cloud.front_depth-cloud.front_thickness/2,
                               cloud.main_depth+cloud.main_thickness/2, atol=1e-6)
    assert np.min(cloud.underlay_rgb - scene.starless_working) >= -1e-6
    control = replace(cloud, underlay_rgb=scene.starless_working,
                      foreground_alpha=np.zeros_like(cloud.foreground_alpha),
                      config=replace(cloud.config, depth_samples=1))
    pose = CameraPose((.38, .05, 1.85), (0,0,0))
    config = HdCloudRenderConfig(320,240)
    with WgpuHdCloudRenderer() as renderer:
        renderer.upload_scene(cloud)
        side = renderer.render_frame(pose, config)
        renderer.upload_scene(control)
        reference = renderer.render_frame(pose, config)
    box = (40,48,230,190)
    assert seam_gradient(side, reference, box) < 3
    torn = side.copy()
    torn[76:160,146:154] //= 2
    assert seam_gradient(torn, reference, box) > 3

def test_halo_knots_share_primary_motion_but_resolved_companion_survives():
    y, x = np.mgrid[:96, :128]
    light = .76 * np.exp(-((x-55)**2 + (y-48)**2)/110)
    light += .52 * np.exp(-((x-78)**2 + (y-46)**2)/8)
    stars = np.repeat(light[...,None], 3, axis=2).astype(np.float32)
    centers = np.array([[55,48], [65,48], [78,46]], np.float32)
    keep = _unblended_centers(stars + .13, stars, centers, np.array([5.5, 2.5, 2.0]))
    np.testing.assert_array_equal(keep, [True, False, True])
