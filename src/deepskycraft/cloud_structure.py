"""Object-specific three-dimensional supports for the immersive camera."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .hd_cloud import _limit_slice_slope
from .nebula_depth import _smooth, _weighted_ellipse
from .volume_grid import _shell_geometry
from .volumetric_nebula import _smoothstep


@dataclass(frozen=True)
class CloudForm:
    target: str
    back: np.ndarray
    face: np.ndarray
    absorber: np.ndarray
    width: np.ndarray
    core: np.ndarray
    ridge: np.ndarray
    # RGB = Z of the broad, fine and near supports. A = strength of
    # the local foreground structure, used for relief and wisp thickness.
    supports: np.ndarray

    def section(self, z, flow, swept, far, face, dust):
        """Evaluate one slice. The photo fit sets the final column energies."""
        def bell(center, width):
            return np.exp(-.5 * ((z - center) / width)**2)

        t = self.target
        ripple = self.width * flow
        back = bell(self.back + .55*ripple, self.width)
        front = bell(self.face - .35*ripple, self.width)
        screen = bell(self.absorber + .44*ripple, self.width * .88)
        if t == "emission":
            # Leave the excavated interior between the ionisation fronts.
            # The illuminated rims curl back into the original hidden folds.
            far = .57*far + back*(.47 + .69*self.core)
            face = .55*face + front*(.58 + .7*swept)
            dust = .6*dust + .4*screen
        elif t == "reflection":
            # Corrugated scattering sheets over a broad, faint molecular veil.
            far = .5*far + .52*bell(self.back + ripple, 2.5*self.width)
            face = .22*face + front*(.84 + .72*self.ridge)
            dust = .23*dust + .77*screen
        elif t == "dark_dust":
            # Luminous banks lie behind a separate opaque, folded screen.
            far = .28*far + bell(self.back, 2.8*self.width)
            face = .18*face + .9*front
            dust = screen + .38*bell(self.absorber - 2.6*self.width - ripple, 1.7*self.width)
        elif t == "galaxy":
            # The arms reside on the inclined disk. The nuclear bulge alone
            # extends far out of the plane. The thinner absorber crosses it.
            bulge = self.core * bell((self.face + self.back)*.5, 4.4*self.width)
            far = back + .85*bulge
            face = front*(.70 + .52*self.ridge) + .92*bulge
            dust = bell(self.absorber + .19*ripple, .67*self.width)
        else:  # Remnant. Two intersections converge at the limb.
            far = back + .14*far
            face = front + .14*face
            dust = .76*screen + .24*back
        return far, face, dust


def _limb(signal: np.ndarray) -> np.ndarray:
    """Fit an observed complete or partial arc, otherwise use its light moments."""
    h, w = signal.shape
    scale = min(1., 124/max(h, w))
    small = cv2.resize(signal, (max(1, round(w*scale)), max(1, round(h*scale))),
                       interpolation=cv2.INTER_AREA)
    arc = _shell_geometry(small) if min(small.shape) >= 16 and np.ptp(small) > .025 else None
    y, x = np.indices((h, w), dtype=np.float32)
    if arc is not None:
        cx, cy, r, sx, sy = arc
        x = (x+.5)*small.shape[1]/w - .5
        y = (y+.5)*small.shape[0]/h - .5
        radius2 = ((x-cx)/(r*sx))**2 + ((y-cy)/(r*sy))**2
    else:
        (cx, cy), var, axes = _weighted_ellipse(signal**2 + 1e-6)
        a, b = (axes.T @ np.stack(((x-cx).ravel(), (y-cy).ravel()))).astype('f').reshape(2, h, w)
        radius2 = .5*(a*a/max(1., var[0]) + b*b/max(1., var[1]))
    return np.sqrt(np.maximum(0., 1 - radius2)).astype(np.float32)


def fit_form(target, mid, wall, dust, pocket, gas, lane, crest, ridge, observed, breadth, s, scale):
    """Infer depths from the extent and colour of each observed component."""
    signal = cv2.cvtColor(observed, cv2.COLOR_RGB2GRAY)
    width = .021 + .013*breadth
    core = pocket
    fraction = _smoothstep(.9*lane + .14*crest)
    if target == "emission":
        # Hollow HII region. The measured bright boundary traces the near rim.
        rim = _smooth(crest + .48*ridge, 2.2*scale)
        arch = np.sqrt(np.clip(pocket - .21, 0, 1)) * gas
        face = wall + s*(.044*rim - .039*arch)
        back = mid - s*(.13 + .27*arch)
        absorber = dust
        core = arch
        fraction = .42*fraction + .23*rim
    elif target == "reflection":
        # Blue excess traces the illuminated side of a tilted dust sheet.
        red, green, blue = cv2.split(observed)
        blue_excess = _smoothstep((blue - .65*red - .35*green) / (.13 + signal))
        folds = _smooth(blue_excess + .44*crest - .29*lane, 2.1*scale)
        face = wall + s*(.135*folds - .047*gas)
        back = mid - s*(.21 + .13*folds)
        absorber = face + s*(.088 + .092*lane)
        width *= .80
        fraction = .13*gas + .42*folds + .20*lane
    elif target == "dark_dust":
        bank = _smooth(lane, 3.5*scale)
        face = mid - .05*s
        back = mid - s*(.28 + .13*bank)
        absorber = dust + s*(.081*bank - .025)
        fraction = _smoothstep(.42*gas + .95*lane)
    elif target == "galaxy":
        sky, peak = np.percentile(signal, (25, 99.8))
        disk = np.clip((signal - sky)/max(.03, peak-sky), 0, 1)
        (cx, cy), var, axes = _weighted_ellipse(disk**2 + 1e-6)
        y, x = np.indices(disk.shape, dtype=np.float32)
        # Retain the inclination and manual relief of the HD galaxy fit.
        a, b = (axes.T @ np.stack(((x-cx).ravel(), (y-cy).ravel()))).astype('f').reshape(2, *disk.shape)
        core = np.exp(-1.45*(a*a/max(1., var[0]) + b*b/max(1., var[1]))) * disk
        width = .016 + .018*breadth + .015*core
        face = mid + s*(.029*ridge + .090*core)
        back = mid - s*(.052 + .090*core)
        # mid already contains the fitted disk inclination plus the bulge.
        # Estimate the plane through the nucleus from opposite sides so the
        # absorber can cross the bulge, instead of sitting on its front shell.
        radius = np.sqrt(max(1., var[0]))
        progress = np.clip(a/radius, -1.5, 1.5)
        if axes[1, 0] < 0:
            progress *= -1
        inclination = np.sqrt(max(0., 1. - var[0]/max(var[1], 1.)))
        # Anchor the disk to the visible shoulders, including the user's
        # depth offset. Weight both sides and reject the central bulge.
        tilt = .125 * inclination * np.tanh(progress)
        sides = disk * (1. - core)**2
        offset = np.average(mid - tilt, weights=sides) if np.any(sides) else mid.mean()
        plane = tilt + offset
        base = mid*(1 - core) + core*plane
        absorber = base + s*(.022 + .018*lane)
        near = .5 + .5*inclination*np.tanh(progress)
        fraction = lane*(.26 + .24*near)*(1 - .30*core)
    elif target == "remnant":
        cap = _limb(np.maximum(0., signal - np.percentile(signal, 15)).astype('f'))
        radius = s*(.018 + .29*cap)
        face, back = mid + radius, mid - radius
        absorber = face + .04*s
        width *= .77
        fraction = .13*lane + .24*crest
    else:
        raise ValueError(f"Unknown cloud target {target!r}")

    def limited(z):
        return _limit_slice_slope(np.clip(z, -.64, .54).astype('f'), scale, slope=.49)

    face, back, absorber = limited(face), limited(back), limited(absorber)
    # Angular bands have finite, distinct supports. Bound their slopes to
    # keep the close-view ray intersections single valued at glancing angles.
    focus = limited(face + (absorber-face)*_smooth(lane, 2.8*scale))
    crease = _smooth(ridge + .36*crest - .5, 1.3*scale)
    strand = limited(focus + s*(.004 + .012*crease + .014*fraction))
    near = limited(strand + s*(.035 + .026*_smooth(gas, 2*scale) + .017*crease))
    support = np.stack((focus, strand, near, np.clip(fraction, 0, .85)), axis=2).astype(np.float16)
    return CloudForm(target, back, face, absorber, width, core, ridge, support)
