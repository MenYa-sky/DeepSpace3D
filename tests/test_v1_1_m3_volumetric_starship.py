"""Verify the launch starfield and measure the reconstructed emitting volumes."""

import numpy as np

from deepskycraft import GaussianCloudConfig, StarField, augment_starship_corridor_starfield, build_gaussian_cloud
from deepskycraft.astro_catalog import GaiaSource
from deepskycraft.contracts import default_camera_z
from deepskycraft.gaussian_cloud import _disk_surface, _nebula_cavity
from deepskycraft.nebula_depth import estimate_nebula_depth_and_thickness
from deepskycraft.volume_grid import _LUMA, _floating_signal


def test_frame_zero_halo_matches_photo_density_and_accounts_for_catalog_stars():
    rng = np.random.default_rng(3)
    aspect = 1.4
    count = 12_000
    xy = rng.uniform((-aspect, -1), (aspect, 1), (count, 2))
    colors = rng.uniform(0.7, 1, (count, 3)).astype('f')
    intensities = rng.uniform(0.12, 0.95, count).astype('f')
    radii = rng.uniform(0.005, 0.021, count).astype('f')
    positions = np.column_stack((xy, np.zeros(count))).astype('f')
    codes = np.zeros(count, 'B')
    codes[::9] = 1
    photo = StarField(positions, colors, radii, intensities, np.zeros(count, 'f'), codes, 42)
    # Use actual angular coordinates for a catalog population in the inner halo.
    ra, dec = rng.uniform((0.51, -0.5), (0.79, 0.5), (400, 2)).T
    real = tuple(GaiaSource(i, x, y, None, None, 10.0 + (i % 7), None) for i, (x, y) in enumerate(zip(ra, dec)))
    kwargs = dict(aspect=aspect, corridor_count=0, ambient_count=0)
    synthetic = augment_starship_corridor_starfield(photo, **kwargs)
    fused = augment_starship_corridor_starfield(photo, widefield_sources=real,
                                                field_center_radec=(0., 0.), field_fov_deg=(1., 1.), **kwargs)
    assert np.count_nonzero(fused.source_codes[count:]) == len(real)
    assert abs(fused.count - synthetic.count) < 20
    np.testing.assert_array_equal(fused.positions[:count][codes == 1], positions[codes == 1])
    np.testing.assert_array_equal(fused.radii[:count][codes == 1], radii[codes == 1])
    np.testing.assert_array_equal(fused.intensities[:count][intensities >= 0.38], intensities[intensities >= 0.38])
    assert np.count_nonzero(fused.radii[:count] < radii) > 300

    # Recover launch rays and compare both total density and the bright stellar tail.
    distance = 7.2 - fused.positions[:, 2]
    projected = 7.2 * fused.positions[:, :2] / distance[:, None]
    radius = np.max(np.abs(projected / (aspect, 1)), axis=1)
    inside = (radius >= 0.8) & (radius < 1)
    outside = (radius >= 1) & (radius < 1.2)
    for visible in (np.ones(fused.count, bool), fused.intensities > 0.55):
        ratio = (inside & visible).sum() / (outside & visible).sum() * (1.2**2 - 1) / (1 - 0.8**2)
        assert 0.90 < ratio < 1.12
    np.testing.assert_allclose(np.quantile(fused.radii[inside]/distance[inside], [0.2, 0.5, 0.8]),
                               np.quantile(fused.radii[outside]/distance[outside], [0.2, 0.5, 0.8]), rtol=0.13)
    halo_z = fused.positions[count:-len(real), 2]
    assert halo_z.min() >= -3.5 and halo_z.max() <= 0.6
    assert np.ptp(halo_z) > 3.7


def _photo_signal(photo, config):
    linear = np.where(photo <= 0.04045, photo / 12.92, ((photo + 0.055) / 1.055)**2.4)
    return _floating_signal(linear, config.edge_feather)


def _pixel_indices(positions, shape, *, ray_aligned=False):
    h, w = shape
    x, y, z = positions.T
    if ray_aligned:
        x = x / (1 - z / default_camera_z())
        y = y / (1 - z / default_camera_z())
    return (np.floor((1 - y)*h/2).astype(int), np.floor((x*h + w)/2).astype(int))


def test_galaxy_details_fill_a_symmetric_oblate_bulge_and_thick_disk():
    y, x = np.mgrid[-1:1:240j, -1.5:1.5:360j]
    disk = np.exp(-0.5 * ((x / 0.54)**2 + ((y - 0.14*x) / 0.29)**2))
    knots = (0.72 + 0.28*np.cos(23*x + 19*y))
    dust_lane = 1 - 0.68*np.exp(-((y - 0.16*x - 0.10) / 0.021)**2)
    core = np.exp(-0.5*((x / 0.10)**2 + (y / 0.09)**2))
    rgb = (0.045 + 0.58*(disk * knots * dust_lane)[..., None] * [0.88, 0.74, 1.0]
           + 0.34*core[..., None] * [1.0, 0.92, 0.68]).astype('f')
    cfg = GaussianCloudConfig(mode="galaxy_disk", base_count=9500, detail_count=35_000)
    cloud = build_gaussian_cloud(rgb, cfg)
    signal, support = _photo_signal(rgb, cfg)
    depth, thickness, bulge, midplane, dust = _disk_surface(signal @ _LUMA, support, signal)
    detail = cloud.positions[cfg.base_count:]
    row, col = _pixel_indices(detail, depth.shape)
    center = bulge[row, col] > 0.8
    arms = (bulge[row, col] == 0) & (thickness[row, col] > 0.070)
    assert center.sum() > 300 and arms.sum() > 3000
    disk_residual = (detail[:, 2] - depth[row, col])[arms]
    bulge_residual = (detail[:, 2] - midplane[row, col])[center]
    assert disk_residual.std() > 0.015
    assert bulge_residual.std() > 1.45 * disk_residual.std()
    assert abs(np.median(bulge_residual)) < 0.006
    assert 0.43 < np.mean(bulge_residual > 0) < 0.57

    # Absorbing samples stay close to the undulating midplane.
    lanes = cloud.positions[cfg.base_count-cfg.base_count//8:cfg.base_count]
    row, col = _pixel_indices(lanes, depth.shape)
    assert np.min(dust[row, col]) > 0.25
    assert np.std(lanes[:, 2] - midplane[row, col]) < 0.012


def test_nebula_detail_has_local_depth_and_an_open_recessed_core():
    y, x = np.mgrid[-1:1:256j, -1:1:256j]
    radius = np.hypot(x + 0.22, y + 0.07)
    core = 0.69*np.exp(-0.5*(radius/0.105)**2)
    rim = 0.34*np.exp(-0.5*((radius - 0.22)/0.065)**2)
    blue = 0.48*np.exp(-0.5*(((x-0.43)/0.12)**2 + ((y+0.21)/0.10)**2))
    rgb = (0.04 + (core+rim)[...,None]*[1.0, 0.84, 0.76] + blue[...,None]*[0.33, 0.68, 1.0]).astype('f')
    cfg = GaussianCloudConfig(base_count=9500, detail_count=35_000)
    cloud = build_gaussian_cloud(rgb, cfg)
    detail = cloud.positions[cfg.base_count:]
    row, col = _pixel_indices(detail, radius.shape, ray_aligned=True)
    r = radius[row, col]
    z = detail[:, 2]
    ionized = z[r < 0.07]
    front = z[(r > 0.22) & (r < 0.29)]
    reflection = z[np.hypot(x[row, col]-0.43, y[row, col]+0.21) < 0.09]
    assert np.median(front) - np.median(ionized) > 0.04
    assert np.median(reflection) - np.median(ionized) > 0.06

    signal, _ = _photo_signal(rgb, cfg)
    depth, _, _ = _nebula_cavity(signal @ _LUMA, signal, estimate_nebula_depth_and_thickness(rgb).dust_mask)
    residual = z - depth[row, col]
    assert residual.std() > 0.06
    assert (np.quantile(residual, [0.1, 0.9]) * [-1, 1] > 0.065).all()
    assert max(np.abs(np.diff(depth, axis=axis)).max() for axis in (0, 1)) * len(depth)/2 <= 0.45001
