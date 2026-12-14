"""Photo detail for the immersed view, built once in reference coordinates."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from threading import Event

import cv2
import numpy as np
from PIL import Image

from .astro_catalog import check_cancelled
from .cloud_drift import DriftField
from .volumetric_nebula import _smoothstep


@dataclass(frozen=True)
class PhotoSource:
    path: Path
    stamp: tuple[int, int, int]

    @classmethod
    def capture(cls, path: Path) -> PhotoSource:
        info = path.stat()
        return cls(path, (info.st_size, info.st_mtime_ns, info.st_ino))

    def luminance(self, shape: tuple[int, int]) -> np.ndarray | None:
        """A missing or replaced original must not change a prepared scene."""
        h, w = shape
        try:
            if self != PhotoSource.capture(self.path):
                return None
            with Image.open(self.path) as image:
                if (max(image.size) <= max(w, h) * 1.08
                        or abs(image.width * h - image.height * w) > max(image.size)):
                    return None
                # Let JPEG decoders downsample before conversion. Do not
                # decode a large non-JPEG a second time for this optional band.
                if image.format != "JPEG" and image.width * image.height > 48_000_000:
                    return None
                image.thumbnail((6400, 6400), Image.Resampling.LANCZOS)
                data = np.asarray(image.convert("L") if image.mode in ("RGB", "L")
                                  else image.convert("RGB").convert("L"))
            if self != PhotoSource.capture(self.path) or max(data.shape) <= max(w, h):
                return None
            return data
        except OSError:
            return None


@dataclass(frozen=True)
class CloudDetail:
    # Signed contrast, strand confidence, faint wisps and coherent ridge light.
    bands: np.ndarray
    # Signed luminance residual above the working photo's Nyquist limit.
    native: np.ndarray
    target: str


def _luminance(field: DriftField, cancel_event: Event | None):
    """Use the repaired layers actually sent to the GPU, not the composite stars."""
    h, w = field.wall.shape[:2]
    intensity = np.empty((h, w), np.float32)
    for top in range(0, h, 128):
        check_cancelled(cancel_event)
        rows = slice(top, top + 128)
        light = field.far[rows, :, :3].astype('f')
        for layer in (field.wall, field.dust, field.mist):
            m = layer[rows].astype('f')
            light += (m[..., :3] - light) * (-np.expm1(-m[..., 3:]))
        intensity[rows] = cv2.cvtColor(-np.expm1(-light), cv2.COLOR_RGB2GRAY)
    return intensity


def _blur(a, sigma):
    return cv2.GaussianBlur(a, (0, 0), sigma, borderType=cv2.BORDER_REFLECT101)


def _oriented_fibres(y, scale, seed, cancel_event):
    """Integrate band-limited noise along the local structure tensor.

    Eigenvectors have an arbitrary sign. Symmetric taps make the result
    invariant under a 180 degree flip. The field stays in the cloud, with
    no time or screen coordinate in the random sequence.
    """
    soft = _blur(y, 1.38*scale)
    gx = cv2.Sobel(soft, cv2.CV_32F, 1, 0, scale=.125)
    gy = cv2.Sobel(soft, cv2.CV_32F, 0, 1, scale=.125)
    xx, xy, yy = (_blur(m, 4.2*scale) for m in (gx*gx, gx*gy, gy*gy))
    coherence = cv2.magnitude(xx - yy, 2*xy) / (xx + yy + (0.0018/scale)**2)
    angle = .5 * cv2.phase(xx - yy, 2*xy)
    dx, dy = -np.sin(angle) * scale, np.cos(angle) * scale
    del soft, xx, xy, yy, angle, gx, gy
    check_cancelled(cancel_event)
    h, w = y.shape
    noise = np.random.default_rng(seed).standard_normal((h, w), dtype=np.float32)
    # Retain a second, broader band only along measured strands. Filtering
    # along the tangent preserves thin blue lines without amplifying knots.
    broad = _blur(y, 6.2*scale)
    ridge = (_blur(y, 1.02*scale) - broad) / (.095 + broad*(1 - .71*broad))
    source = np.stack((_blur(noise, .83*scale) - _blur(noise, 2.9*scale), ridge), axis=2)
    del noise
    field = np.empty_like(source)
    x = np.arange(w, dtype='f')[None, :]
    for top in range(0, h, 192):
        check_cancelled(cancel_event)
        rows = slice(top, top + 192)
        v = np.arange(top, min(h, top + 192), dtype='f')[:, None]
        acc = source[rows].copy()
        for i in (1, 2, 3, 4, 5, 6):
            for sign in (-1, 1):
                step = i * 1.32 * sign
                acc += (1 - i/7) * cv2.remap(
                    source, x + step*dx[rows], v + step*dy[rows], cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REFLECT101,
                )
        field[rows, :, 0] = np.tanh(acc[..., 0] * (1.12*scale))
        field[rows, :, 1] = np.clip(acc[..., 1] / 7., -.085, .085)
    return np.clip(coherence, 0., 1.), field


def _strand_contrast(y: np.ndarray) -> np.ndarray:
    """Extract narrow, continuous features along the measured tangent, at native resolution."""
    mid = _blur(y, 1.52)
    ridge = _blur(y, .55) - mid
    gx = cv2.Sobel(mid, cv2.CV_32F, 1, 0, scale=.125)
    gy = cv2.Sobel(mid, cv2.CV_32F, 0, 1, scale=.125)
    xx, xy, yy = (_blur(q, 2.) for q in (gx*gx, gx*gy, gy*gy))
    # Suppress isolated speckles and weak, unstructured fluctuations. Sample
    # in both directions so an eigenvector sign change cannot cause a seam.
    angle = .5 * cv2.phase(xx-yy, 2*xy)
    coherence = cv2.magnitude(xx-yy, 2*xy) / (xx + yy + .0018**2)
    del gx, gy, xx, xy, yy, mid
    dx, dy = -np.sin(angle), np.cos(angle)
    h, w = y.shape
    x = np.arange(w, dtype='f')[None, :]
    row = np.arange(h, dtype='f')[:, None]
    response = .34 * ridge
    for step, weight in ((1.4, .22), (2.8, .11)):
        for offset in (-step, step):
            response += weight * cv2.remap(
                ridge, x + offset * dx, row + offset * dy, cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REFLECT101,
            )
    return response * np.minimum(1., coherence)


def _native_band(raw, intensity, confidence, protect, cancel_event):
    """Keep only resolved substructure lost in downsampling. Reject stellar PSFs."""
    if raw is None:
        return np.zeros((1, 1, 1), np.float16)
    h, w = raw.shape
    small = cv2.resize(raw, intensity.shape[::-1], interpolation=cv2.INTER_AREA).astype('f')/255
    # The single-image input still has stars. Exclude both the star residual
    # and compact positive outliers missed by the working-size separation.
    excess = np.maximum(0., small - intensity)
    compact = small - cv2.morphologyEx(small, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    block = cv2.dilate(_smoothstep((np.maximum(excess, compact)-.017)/.045), np.ones((5, 5), np.uint8))
    weight = (1 - _blur(block, .94)) * protect * (.44 + .56*confidence)
    del block, compact, excess
    result = np.empty((h, w, 1), np.float16)
    cols = (np.arange(w, dtype='f')[None, :] + .5) * (small.shape[1]/w) - .5
    # Tile with overlap for the denoising kernel. Use a global pixel origin.
    for top in range(0, h, 160):
        check_cancelled(cancel_event)
        bottom = min(h, top+160)
        # Include both tensor kernels and the outer tangent taps in the halo.
        pad = max(0, top-20)
        slab = raw[pad:bottom+20].astype('f') / 255
        low_noise = (_blur(slab, .50) + 1.18 * _strand_contrast(slab))[top-pad:bottom-pad]
        rows = (np.arange(top, bottom, dtype='f')[:, None] + .5) * (small.shape[0]/h) - .5
        xx, yy = np.broadcast_arrays(cols, rows)
        base = cv2.remap(small, xx, yy, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        mask = cv2.remap(weight, xx, yy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        difference = low_noise - base
        band = difference / (.105 + np.maximum(base, 0.) * (1 - .68*base))
        result[top:bottom, :, 0] = mask * np.clip(band, -.095, .095)
    return result


def build_detail(
    field: DriftField, target: str, seed: int, *,
    source: PhotoSource | None = None, stars_image: np.ndarray | None = None, cancel_event: Event | None = None,
) -> CloudDetail:
    check_cancelled(cancel_event)
    intensity = _luminance(field, cancel_event)
    h, w = intensity.shape
    scale = float(np.clip(max(h, w)/2400, .78, 1.5))
    coherence, fibres = _oriented_fibres(intensity, scale, seed, cancel_event)
    # A single scalar residual preserves the colour of blue threads and
    # avoids amplifying chroma noise or clipped highlights.
    # Form the band *after* decoding the three channels. A clipped blue
    # channel near a reflection star can jump by several optical depths
    # for one code value. That jump must never enter the other channels.
    broad = _blur(intensity, 3.25*scale)
    contrast = (_blur(intensity, .56*scale) - broad) / (.085 + broad * (1 - .73*broad))
    del broad
    protect = _smoothstep((intensity-.032)/.125) * _smoothstep((.995-intensity)/.18)
    if stars_image is not None:
        sky = cv2.cvtColor(stars_image, cv2.COLOR_RGB2GRAY).astype('f')/255
        if sky.shape != intensity.shape:
            sky = cv2.resize(sky, (w, h), interpolation=cv2.INTER_AREA)
        mask = cv2.dilate(_smoothstep((sky-.014)/.078), np.ones((5, 5), np.uint8))
        protect *= 1 - _blur(mask, 1.1*scale)
    confidence = coherence * protect
    strength = {"emission": .89, "reflection": 1.15, "dark_dust": .72, "galaxy": .22, "remnant": 1.08}[target]
    bands = np.empty((h, w, 4), np.float16)
    bands[..., 0] = np.clip(contrast, -.34, .34) * protect
    bands[..., 1] = confidence
    bands[..., 2] = strength * fibres[..., 0] * confidence
    bands[..., 3] = strength * fibres[..., 1] * confidence
    del fibres, coherence, contrast
    check_cancelled(cancel_event)
    raw = source.luminance((h, w)) if source is not None else None
    native = _native_band(raw, intensity, confidence, protect, cancel_event)
    check_cancelled(cancel_event)
    return CloudDetail(bands, native, target)
