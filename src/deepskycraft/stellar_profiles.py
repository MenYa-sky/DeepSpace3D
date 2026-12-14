"""Resolve bright photographic stars after their neighbours move in parallax."""

from __future__ import annotations

import cv2
import numpy as np

from .cloud_drift import DriftField
from .star_separation import StarSpriteAtlas


def _core_profile(tile, offset, sigma):
    """Measure the azimuthally supported light, excluding isolated lobes and holes."""
    half = len(tile) // 2
    # The centre of the UV rectangle contains the subpixel centroid correction.
    x, y = half + offset
    angle = np.arange(32, dtype=np.float32) * (np.pi / 16)
    r = np.arange(half + 1, dtype=np.float32)[:, None]
    samples = cv2.remap(tile, x + r*np.cos(angle), y + r*np.sin(angle), cv2.INTER_LINEAR)
    luma = cv2.cvtColor(samples, cv2.COLOR_RGB2GRAY)
    rings = np.median(luma, axis=1)
    peak = max(rings[0], rings[1])
    if peak < .012 or peak < .38 * rings.max():
        return None
    # A companion can remove part of an annulus, or leave an entire secondary
    # bump. Smooth the radial measurements, then require a declining envelope.
    rings[0] = peak
    profile = cv2.GaussianBlur(rings[None], (5, 1), .76)[0]
    profile[0] = peak
    profile = np.minimum.accumulate(profile) / peak
    # A monotone fit alone can still leave a flat shelf with a visible rim.
    # Regularise it with a Moffat wing at the measured half-maximum radius.
    half_max = np.interp(.5, profile[::-1], r[::-1, 0])
    width = np.clip(half_max, .65 * sigma, 1.23 * sigma)
    wing = (1 + (2**.4 - 1) * (r[:, 0] / width)**2)**-2.5
    # The fitted wing is an upper bound. A narrow star with little
    # scattered light must not acquire a new halo from the model.
    profile = .30 * profile + .70 * np.minimum(wing, profile)
    end = min(half, max(5., 5.2 * sigma))
    fade = np.clip((end - r[:, 0]) / (.48 * end), 0, 1)
    profile *= fade * fade * (3 - 2 * fade)
    row, col = np.ogrid[:len(tile), :len(tile)]
    alpha = np.interp(np.hypot(col-x, row-y), r[:, 0], profile)
    return alpha, np.maximum(samples[0, 0], np.median(samples[1], axis=0))


def fit_star_profiles(
    atlas: np.ndarray, sprites: StarSpriteAtlas, radii: np.ndarray, field: DriftField, home_z: float,
) -> np.ndarray:
    """Use the spare GPU atlas alpha channel without changing the shared RGB cutouts."""
    atlas_h, atlas_w = atlas.shape[:2]
    h, w = field.far.shape[:2]
    scale = 1 - sprites.positions[:, 2] / home_z
    rects = sprites.uv_rects * np.array((atlas_w, atlas_h, atlas_w, atlas_h), np.float32)
    # The preview may downsample the gas, but never the stellar atlas.
    side = np.rint(rects[:, 2] - rects[:, 0])
    sigma = radii * side / (8 * sprites.half_sizes)
    tint = np.zeros((len(rects), 3), np.float32)
    for i in np.flatnonzero((sigma >= 1.15) & (scale > 0) & (side > 24)):
        u, v, right, bottom = np.rint(rects[i]).astype(int)
        if (u < 0 or v < 0 or right > atlas_w or bottom > atlas_h or
                right-u != bottom-v or (right-u) % 2 != 1):
            continue
        tile = sprites.atlas_rgb[v:bottom, u:right]
        fit = _core_profile(tile, rects[i, :2] - np.array([u, v], np.float32), sigma[i])
        if fit is None:
            continue
        alpha, core = fit
        # Recover colour at the measured core, before moving the star onto
        # another background. Near clipping, a channel has little headroom
        # and its residual is no longer a reliable colour measurement.
        x, y = sprites.positions[i, :2] * (.5 * h / scale[i])
        col = int(np.clip(.5 * w + x, 0, w - 1))
        row = int(np.clip(.5 * h - y, 0, h - 1))
        light = field.far[row, col, :3].astype(np.float32)
        for layer in (field.wall, field.dust, field.mist):
            sample = layer[row, col].astype(np.float32)
            light += (sample[:3] - light) * (-np.expm1(-sample[3]))
        room = np.exp(-light)
        normalized = np.minimum(1., core / np.maximum(.012, room))
        reliable = np.clip((room - .018) / .09, 0, 1)
        common = min(1., float(core.sum() / max(.04, room.sum())))
        tint[i] = common + reliable * (normalized - common)
        atlas[v:bottom, u:right, 3] = alpha
    return tint
