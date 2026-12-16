"""Single-view, photo-constrained reconstruction of a local emitting medium.

Coordinates are a projective 3-D lattice, not parallel image planes. Cell
(u, v, z) is at ((2u-1)*aspect, 1-2v)*(1-z/home_z), z. This preserves the
photograph's angular sampling even at the far wall. Units are world length.
The unobserved side is a hypothesis, never an astronomical measurement.
"""

from __future__ import annotations

from dataclasses import dataclass
from threading import Event
from typing import TYPE_CHECKING

import cv2
import numpy as np

from .astro_catalog import check_cancelled
from .cloud_drift import DRIFT_Z, PROFILES, DriftField
from .cloud_structure import fit_form
from .contracts import default_camera_z
from .hd_cloud import HdNebulaCloud, _limit_slice_slope, _to_optical
from .nebula_depth import _smooth
from .volumetric_nebula import _blur_rgb, _pull_glow, _smoothstep

if TYPE_CHECKING:
    from .cloud_lighting import Illumination
    from .cloud_detail import CloudDetail


@dataclass(frozen=True)
class LocalVolume:
    # Increasing Z from back to front, RGB emissivity and grey extinction / unit distance.
    voxels: np.ndarray
    # Band-limited home radiance, plus the surface carrying finer contrast.
    reference: np.ndarray
    # Diagnostic map of the inferred occulted footprint, not an opacity matte.
    occlusion: np.ndarray
    illumination: Illumination | None = None
    supports: np.ndarray | None = None
    detail: CloudDetail | None = None
    # Reduced projection reused only when refining the same planning grid.
    home_photo: np.ndarray | None = None


def _photo(field: DriftField, size: tuple[int, int], cancel_event: Event | None) -> np.ndarray:
    """Resolve before filtering so small opaque features conserve their energy."""
    h, w = field.far.shape[:2]
    horizontal = np.empty((h, size[0], 3), np.float32)
    for top in range(0, h, 128):
        check_cancelled(cancel_event)
        rows = slice(top, min(h, top + 128))
        light = field.far[rows, :, :3].astype(np.float32)
        for layer in (field.wall, field.dust, field.mist):
            m = layer[rows].astype(np.float32)
            light += (m[..., :3] - light) * (-np.expm1(-m[..., 3:]))
        horizontal[rows] = cv2.resize(light, (size[0], len(light)), interpolation=cv2.INTER_AREA)
    return cv2.resize(horizontal, size, interpolation=cv2.INTER_AREA)


def _continue_behind(light: np.ndarray, mask: np.ndarray, radius: int) -> np.ndarray:
    """Continue matching strands across occluders, with a pyramid fallback.

    Along each direction find the first visible samples on BOTH banks.
    Short crossings with similar colour and similar local contrast get
    priority. Never sample a reflected border or the inside of the hole.
    """
    known = mask < 0.24
    if known.all() or not known.any():
        return light.copy()
    filled = _pull_glow(light, known.astype(np.float32))
    y, x = np.nonzero(~known)
    h, w = mask.shape
    contrast = light - _blur_rgb(light, 2.0)
    total = 0.18 * filled[y, x]
    weights = np.full((len(x), 1), 0.18, np.float32)

    def bank(dx: int, dy: int):
        distance = np.full(len(x), radius + 1, np.int32)
        for r in range(1, radius + 1):
            a, b = x + dx * r, y + dy * r
            valid = (a >= 0) & (a < w) & (b >= 0) & (b < h) & (distance > r)
            idx = np.flatnonzero(valid)
            distance[idx[known[b[idx], a[idx]]]] = r
        return distance, (np.clip(y + dy * distance, 0, h - 1), np.clip(x + dx * distance, 0, w - 1))

    for dx, dy in ((1, 0), (0, 1), (1, 1), (1, -1)):
        da, a = bank(dx, dy)
        db, b = bank(-dx, -dy)
        span = (da + db).astype(np.float32)
        mismatch = np.abs(light[a] - light[b]) + 2 * np.abs(contrast[a] - contrast[b])
        error = mismatch.sum(axis=1) / (0.1 + (light[a] + light[b]).sum(axis=1))
        score = np.exp(-5 * error - (dx * dx + dy * dy) * (span / radius)**2)
        score *= (da <= radius) & (db <= radius)
        t = (da / span).astype(np.float32)[:, None]
        total += score[:, None] * (light[a] * (1 - t) + light[b] * t)
        weights += score[:, None]
    filled[y, x] = total / weights
    return np.where(known[..., None], light, filled)


def _hidden_light(light: np.ndarray, dust: np.ndarray, scale: float):
    """Distinguish an absorbing lane from a self-occluding bright fold."""
    value = cv2.cvtColor(-np.expm1(-light), cv2.COLOR_RGB2GRAY)
    local = _smooth(value, 1.15 * scale)
    broad = _smooth(value, 6 * scale)
    gas = _smoothstep((broad - float(np.percentile(broad, 12))) / 0.18)
    contrast = (local - broad) / (broad + 0.12)
    lane = _smoothstep((-contrast - 0.025) / 0.24) * gas
    lane = np.maximum(lane, _smoothstep(dust / 0.58) * _smoothstep(-contrast / 0.11))
    # A fully black strip can have no local gradient at its centre. Require
    # visible banks on opposite sides before classifying it as foreground.
    radius = max(6, round(scale * 26))
    k = 2 * radius + 1
    supported = np.maximum(*(
        cv2.morphologyEx(local, cv2.MORPH_CLOSE, np.ones(shape, np.uint8), borderType=cv2.BORDER_REPLICATE)
        for shape in ((1, k), (k, 1))
    ))
    lane = np.maximum(lane, _smoothstep((supported - 0.10) / 0.18) * _smoothstep((0.045 - value) / 0.04))
    crest = _smoothstep((contrast - 0.04) / 0.26) * gas
    mask = _smooth(np.maximum(lane, crest), 0.65 * scale)
    continuation = _continue_behind(light, mask, radius)
    recovered = light + (continuation - light) * _smoothstep(mask / 0.63)[..., None]
    return _blur_rgb(recovered, 2.4 * scale), mask, lane, crest, gas


def _turbulence(shape: tuple[int, int], slices: int, seed: int):
    """Coherent 3-D deviations, sampled at cell centres without a time axis."""
    rng = np.random.default_rng(seed)
    h, w = shape
    bands = []
    for frequency, power in ((8, 0.72), (23, 0.28)):
        field = rng.standard_normal((frequency + 1, max(2, round(frequency * h / max(h, w))),
                                     max(2, round(frequency * w / max(h, w)))), dtype=np.float32)
        bands.append((field, power))
    for index in range(slices):
        noise = np.zeros(shape, np.float32)
        for field, power in bands:
            t = (index + 0.5) * (len(field) - 1) / slices
            i = int(t)
            f = (t - i)**2 * (3 - 2 * (t - i))
            plane = (1 - f) * field[i] + f * field[i + 1]
            noise += power * cv2.resize(plane, (w, h), interpolation=cv2.INTER_CUBIC)
        yield np.tanh(noise)


def _gaussian(t: np.ndarray) -> np.ndarray:
    return np.exp(-0.5 * t * t)


def _fit_coefficients(
    mass: np.ndarray, step: np.ndarray, light: np.ndarray, rear: np.ndarray,
    optical_depth: np.ndarray, cancel_event: Event | None,
) -> np.ndarray:
    """Solve the home-ray emission integral in the presence of extinction.

    Each RGB component is fitted independently but shares two non-negative
    spatial bases. Normalize extinction by path length, then assign the
    remaining light to the exposed folds. Preserve actual empty cells.
    """
    norm = np.zeros(step.shape, np.float32)
    rear_mass = np.zeros_like(norm)
    for plane in mass:
        norm += plane[..., 2]
        rear_mass += plane[..., 0]
    extinction = optical_depth / np.maximum(norm * step, 1e-8)
    back_weight = np.zeros_like(norm)
    rim_weight = np.zeros_like(norm)
    through = np.ones_like(step)
    for plane in mass[::-1]:
        check_cancelled(cancel_event)
        plane[..., 2] *= extinction
        tau = plane[..., 2] * step
        # (1-exp(-tau))/tau, including a transparent cell.
        factor = np.ones_like(tau)
        np.divide(-np.expm1(-tau), tau, out=factor, where=tau > 0)
        contribution = through * factor * step
        back_weight += plane[..., 0] * contribution
        rim_weight += plane[..., 1] * contribution
        through *= np.exp(-tau)
    # Bound every channel to keep the visible component nonnegative.
    # Permit less than a tenth of one 8-bit code value behind a black
    # (quantised) pixel. A strict zero would erase the entire rear column.
    floor = 0.00032
    # A dust sheet attenuates only emitters behind it. Average visibility
    # over the actual rear distribution, including mixed gas and dust.
    visibility = np.minimum(1., back_weight / np.maximum(rear_mass * step, 1e-8))
    base = np.minimum(rear * visibility[..., None], np.maximum(0.88 * light, floor))
    rear_gain = base / np.maximum(back_weight[..., None], 1e-8)
    rim_gain = np.maximum(light - base, 0.) / np.maximum(rim_weight[..., None], 1e-8)
    voxels = np.empty((*mass.shape[:3], 4), np.float16)
    for out, plane in zip(voxels, mass):
        check_cancelled(cancel_event)
        for c in range(3):
            out[..., c] = plane[..., 0] * rear_gain[..., c] + plane[..., 1] * rim_gain[..., c]
        out[..., 3] = plane[..., 2]
    return voxels


def reconstruct_volume(
    cloud: HdNebulaCloud, target: str, *, cancel_event: Event | None = None,
    long_edge: int = 448, slices: int = 96, complete_hidden: bool = True,
    multiscale: bool = False, home_photo: np.ndarray | None = None,
) -> LocalVolume:
    """Infer a continuous field. The control fit omits only hidden continuations."""
    check_cancelled(cancel_event)
    if cloud.drift is None or slices < 24 or long_edge < 16:
        raise ValueError("A fitted photograph and at least 16 spatial samples and 24 depth samples are required")
    height, width = cloud.main_depth.shape
    k = min(1., long_edge / max(height, width))
    w, h = max(1, round(k * width)), max(1, round(k * height))
    scale = max(0.64, min(w, h) / 384)
    home = default_camera_z(cloud.fov_y_deg)
    lo, hi = DRIFT_Z
    if home <= hi:
        raise ValueError("The reference camera must be in front of the cloud")
    dz = (hi - lo) / slices
    y, x = np.mgrid[:h, :w].astype(np.float32)
    step = dz * np.sqrt(1 + (((x + 0.5) * 2 / w - 1) * cloud.aspect / home)**2 +
                        (((y + 0.5) * 2 / h - 1) / home)**2)

    def reduce_map(a: np.ndarray) -> np.ndarray:
        return cv2.resize(a, (w, h), interpolation=cv2.INTER_AREA)

    profile = PROFILES[target]
    if home_photo is None or home_photo.shape != (h, w, 3):
        home_photo = _photo(cloud.drift, (w, h), cancel_event)
    light = home_photo
    check_cancelled(cancel_event)
    rear, mask, lane, crest, gas = _hidden_light(light, reduce_map(cloud.dust_mask), scale)
    intensity = cv2.cvtColor(light, cv2.COLOR_RGB2GRAY)
    # A bright knot cannot be repeated through the whole column. Separate
    # angular detail below the projected width of a fold before lifting the
    # diffuse field. Filter in photo space so clipped cores do not bloom.
    cutoff = max(0.9, 0.027 * min(w, h))
    observed = -np.expm1(-light)
    light = _to_optical(_blur_rgb(observed, max(.85, .54*cutoff) if multiscale else cutoff))
    behind = cv2.cvtColor(rear, cv2.COLOR_RGB2GRAY)
    # An illuminated pocket cuts a curved opening into the gas. The zero
    # level of the implicit function below continues right round its lip.
    luminosity = _smooth(-np.expm1(-behind), 4 * scale)
    sky = float(np.percentile(luminosity, 15))
    span = max(0.20, float(np.percentile(luminosity, 99.5)) - sky)
    pocket = np.clip((luminosity - sky) / span, 0., 1.2)
    s = min(1.0, cloud.config.depth_range / 0.85) * profile.separation
    width_map = np.clip(reduce_map(cloud.main_thickness) / 0.13, 0., 1.6)
    relief = 0.20 * np.tanh(reduce_map(cloud.main_depth) / 0.25)
    mid = _limit_slice_slope(relief, scale, slope=0.62)
    # Measured ridges and their gradients guide the shape of the hidden
    # return. Sample *different neighbours* at different depths.
    gradient = _smooth(luminosity, 2.0 * scale)
    gx = cv2.Sobel(gradient, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(gradient, cv2.CV_32F, 0, 1)
    norm = np.sqrt(gx * gx + gy * gy + 0.0025)
    gx, gy = gx / norm, gy / norm
    folds = (behind - _smooth(behind, 5 * scale)) / (0.06 + behind)
    ridge = _smoothstep(0.45 + 3.5 * folds)
    contrast = np.log((behind + 0.035) / (intensity + 0.035))
    # Only evidence of obscuration warrants a foreground absorber.
    dust_tau = profile.dust * np.minimum(1.45, lane * (0.24 + np.clip(contrast, 0, 1.35)))
    dust_tau = _smooth(dust_tau, 1.2 * scale)
    # For a clipped shadow, solve the additional foreground depth needed
    # to hide the reconstructed colour. No change on unoccluded sightlines.
    clipped = _smoothstep((0.006 - light.max(axis=2)) / 0.006) * lane
    required = np.log(np.maximum(1., rear.max(axis=2) / np.maximum(light.max(axis=2), 0.00032)))
    dust_tau = np.maximum(dust_tau, clipped * np.minimum(required, 9.0))
    wall_tau = gas * (0.085 + 0.24 * _smooth(crest, scale) * profile.wall)
    depth = dust_tau + wall_tau
    cavity = profile.cavity * gas
    edge = _smoothstep(1.4 * (1 - pocket))
    wall_z = mid + s * (0.045 + 0.11 * _smooth(crest, 3 * scale) + 0.075 * edge * gas
                        - 0.085 * cavity * pocket)
    wall_z = _limit_slice_slope(wall_z, scale, slope=0.72)
    dust_z = mid + s * (0.30 + 0.09 * _smooth(lane, 3 * scale))
    dust_z = _limit_slice_slope(dust_z, scale, slope=0.65)
    reference = np.empty((h, w, 4), np.float16)
    reference[..., :3] = light
    reference[..., 3] = _limit_slice_slope(wall_z + (dust_z - wall_z) * lane, scale, slope=0.72)

    # Two emitting bases plus an independent absorbing medium. Scratch is
    # bounded by the local lattice, never photo resolution times depth.
    mass = np.empty((slices, h, w, 3), np.float32)
    breadth = s * width_map
    form = None
    if multiscale:
        check_cancelled(cancel_event)
        form = fit_form(target, mid, wall_z, dust_z, pocket, gas, lane, crest, ridge, observed, breadth, s, scale)
        reference[..., 3] = form.supports[..., 0]
        if target == "dark_dust":
            dust_tau += .43 * lane * gas
            depth = dust_tau + wall_tau
    half = 0.045 + 0.18 * breadth
    lip = np.maximum(0.95 * dz, 0.012 + 0.019 * breadth)
    noise = _turbulence((h, w), slices, cloud.config.seed)
    for i, flow in enumerate(noise):
        check_cancelled(cancel_event)
        z = lo + (i + 0.5) * dz
        offset = z - mid
        # Curved emissive front, hollow interior, rim, and facing rear wall.
        q = (offset + 0.105 * s) / (0.09 + 0.23 * breadth)
        travel = scale * np.clip(10 * q + 2.8 * flow, -17, 17)
        swept = cv2.remap(ridge, x + travel * gx, y + travel * gy, cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE)
        phi = pocket - 0.30 - q * q + 0.11 * flow + 0.08 * (swept - 0.5)
        hollow = _smoothstep(phi / 0.22) * cavity
        shell = _gaussian(phi / 0.15) * cavity
        far = _gaussian((offset + 0.29 * s + 0.05 * breadth * flow) / half)
        far *= (1 - 0.96 * hollow) * (1 + 0.32 * gas * flow)
        far += 1.55 * shell * _smoothstep(-q / 0.35)
        # Return folds cross the shadow of the occluder obliquely. The
        # control fit keeps identical foreground geometry and extinction.
        back = offset + s * (0.19 + 0.16 * swept) + 0.082 * breadth * flow
        strength = 0.45 * gas + (2.8 * mask if complete_hidden else 0.)
        far += strength * _gaussian(back / (1.55 * lip)) * (1 - hollow)
        seam = (z - wall_z + 0.021 * breadth * flow) / lip
        face = _gaussian(seam) + 0.095 * _gaussian(seam / 3.4) * (1 - hollow)
        face += (0.32 + 0.32 * swept) * shell * _smoothstep(q / 0.35)
        dust = _gaussian((z - dust_z + 0.035 * breadth * flow) / (1.35 * lip))
        if form is not None:
            far, face, dust = form.section(z, flow, swept, far, face, dust)
        mass[i, ..., 0] = far
        mass[i, ..., 1] = face
        mass[i, ..., 2] = dust_tau * dust + wall_tau * face
    # Rear emission can exceed the observed light inside a shadow. Visible
    # ridges stay on the near fold instead of being duplicated on the back.
    rear = _to_optical(_blur_rgb(-np.expm1(-rear), 0.74 * cutoff))
    amount = 0.31 + 0.26 * lane - 0.16 * crest
    if multiscale and target == "remnant":
        amount = .44 + .11 * lane - .06 * crest
    if multiscale and target == "dark_dust":
        amount = .45 + .32 * lane - .14 * crest
    if complete_hidden:
        amount += 0.18 * mask
    else:
        # Do not extrapolate the rear source through the missing footprint.
        # Refit the visible component so both controls match the photograph.
        amount *= 1.0 - _smoothstep(mask / 0.63)
    voxels = _fit_coefficients(mass, step, light, rear * amount[..., None], depth, cancel_event)
    return LocalVolume(voxels, reference, mask, supports=form.supports if form is not None else None,
                       home_photo=home_photo)
