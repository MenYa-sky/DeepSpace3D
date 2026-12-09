"""Export an offline ICRS/J2000 sky shared by the gallery targets."""

from __future__ import annotations

from functools import lru_cache
from io import BytesIO
import json
import logging
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import urlencode
from urllib.request import urlopen

import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates


SKY_FILES = ("sky_stars.bin", "constellations.json", "milky_way.webp")
HIPPARCOS_CACHE = Path(__file__).resolve().parents[2] / ".cache/gaia/hipparcos_bright_6p5.json"
STAR_LAYOUT = np.dtype([("xyz_mag", "<f4", (4,)), ("rgbx", "u1", (4,))])
ICRS_TO_GALACTIC = np.array([
    [-0.0548755604162154, -0.8734370902348850, -0.4838350155487132],
    [ 0.4941094278755837, -0.4448296299600112,  0.7469822444972189],
    [-0.8676661490190047, -0.1980763734312015,  0.4559837761750669],
])
_LOG = logging.getLogger(__name__)
_HIP_QUERY = {
    "-source": "I/239/hip_main", "-out.max": "unlimited",
    "-out": "HIP,RAICRS,DEICRS,Vmag,B-V,pmRA,pmDE", "Vmag": "<=6.5",
}
_MIRRORS = ("vizier.cfa.harvard.edu/viz-bin", "vizier.cds.unistra.fr/viz-bin")
_LANDMARKS = [  # RA, Dec, V, B-V
    (101.2872, -16.7161, -1.46, .00),  # Sirius
    (95.9880, -52.6957, -.74, .15),  # Canopus
    (213.9153, 19.1824, -.05, 1.23),  # Arcturus
    (219.9021, -60.8339, -.01, .71),  # Alpha Centauri
    (279.2347, 38.7837, .03, .00),  # Vega
    (79.1723, 45.9980, .08, .80),  # Capella
    (78.6345, -8.2016, .13, -.03),  # Rigel
    (114.8255, 5.2250, .34, .42),  # Procyon
    (24.4286, -57.2368, .46, -.16),  # Achernar
    (88.7929, 7.4071, .50, 1.85),  # Betelgeuse
    (210.9560, -60.3730, .61, -.23),  # Hadar
    (297.6958, 8.8683, .77, .22),  # Altair
    (68.9802, 16.5093, .86, 1.54),  # Aldebaran
    (201.2983, -11.1613, .97, -.23),  # Spica
    (247.3519, -26.4320, 1.06, 1.83),  # Antares
    (310.3580, 45.2803, 1.25, .09),  # Deneb
    (186.6496, -63.0991, 1.33, -.24),  # Acrux
    (344.4128, -29.6222, 1.16, .09),  # Fomalhaut
    (37.9546, 89.2641, 1.98, .60),  # Polaris
    (2.0969, 29.0904, 2.06, -.11),  # Alpheratz
    (17.4330, 35.6206, 2.06, 1.58),  # Mirach
    (30.9750, 42.3297, 2.10, 1.37),  # Almach
    (32.3855, 34.9873, 3.00, .14),  # Beta Trianguli
    (28.2704, 29.5788, 3.41, .48),  # Alpha Trianguli
    (305.5571, 40.2567, 2.23, .67),  # Sadr
    (292.6803, 27.9597, 3.05, 1.09),  # Albireo
]


def parse_hipparcos_tsv(body: str) -> dict[int, list[float]]:
    """Return {HIP: [RA, Dec, V, B-V]}, propagating J1991.25 to J2000."""
    stars = {}
    for line in body.splitlines():
        fields = line.split("\t")
        if len(fields) != 7 or not fields[0].strip().isdigit():
            continue
        hip, ra, dec, mag, bv, pm_ra, pm_dec = (field.strip() for field in fields)
        if not ra or not dec:
            continue
        ra, dec = float(ra), float(dec)
        dt = 8.75 / 3_600_000  # Julian years per mas-to-degree conversion
        ra += float(pm_ra or 0) * dt / max(1e-9, np.cos(np.radians(dec)))
        dec += float(pm_dec or 0) * dt
        stars[int(hip)] = [round(ra % 360, 8), round(dec, 8), float(mag or 7), float(bv or .55)]
    return stars


def _cache_catalog(path: Path, stars: np.ndarray) -> None:
    temporary = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(stars.tolist(), stream, separators=(",", ":"), allow_nan=False)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _validated_catalog(rows) -> np.ndarray:
    stars = np.asarray(rows, dtype=float)
    if (stars.ndim != 2 or stars.shape[1] != 4 or len(stars) < 8500 or not np.isfinite(stars).all()
            or np.any((stars[:, 0] < 0) | (stars[:, 0] >= 360) | (np.abs(stars[:, 1]) > 90)
                      | (stars[:, 2] > 6.5))):
        raise ValueError("Incomplete Hipparcos bright-star catalog")
    return stars


def icrs_vectors(ra, dec) -> np.ndarray:
    ra, dec = np.broadcast_arrays(np.radians(ra), np.radians(dec))
    return np.stack((np.cos(dec)*np.cos(ra), np.cos(dec)*np.sin(ra), np.sin(dec)), axis=-1)


def _fallback_catalog() -> np.ndarray:
    rng = np.random.default_rng(239)
    ra = rng.uniform(0, 360, 15_000)
    dec = np.degrees(np.arcsin(rng.uniform(-1, 1, ra.shape)))
    galactic_z = icrs_vectors(ra, dec) @ ICRS_TO_GALACTIC[2]
    density = .48 + .52*np.exp(-.5*(galactic_z/.24)**2)
    indices = np.flatnonzero(rng.random(ra.shape) < density)[:8870-len(_LANDMARKS)]
    mag = 3.7 + 2.8 * rng.random(len(indices))**.42
    bv = rng.normal(.53, .46, len(indices))
    return np.vstack((_LANDMARKS, np.column_stack((ra[indices], dec[indices], mag, bv))))


def _bright_catalog(path: Path, allow_network: bool) -> tuple[np.ndarray, str]:
    try:
        return _validated_catalog(json.loads(path.read_text("utf-8"))), "hipparcos"
    except (OSError, ValueError, TypeError):
        pass
    if allow_network:
        for mirror in _MIRRORS:
            try:
                url = f"https://{mirror}/asu-tsv?{urlencode(_HIP_QUERY)}"
                with urlopen(url, timeout=10) as response:
                    stars = parse_hipparcos_tsv(response.read().decode("utf-8"))
                rows = _validated_catalog([stars[key] for key in sorted(stars)])
            except (OSError, ValueError) as error:
                _LOG.warning("Hipparcos all-sky query unavailable at %s (%s)", mirror, error)
                continue
            try:
                _cache_catalog(path, rows)
            except OSError as error:
                _LOG.warning("Could not cache the Hipparcos all-sky catalog (%s)", error)
            return rows, "hipparcos"
    return _fallback_catalog(), "offline_fallback"


def _blackbody_rgb(bv: np.ndarray) -> np.ndarray:
    # Ballesteros B-V temperature estimate and Planck spectra integrated
    # against analytic fits to the CIE 1931 color matching functions.
    bv = np.clip(bv, -.35, 2)
    kelvin = 4600 * (1/(.92*bv + 1.7) + 1/(.92*bv + .62))
    wavelength = np.arange(380, 781, 5, dtype=float)

    def g(center, left, right):
        return np.exp(-.5*((wavelength-center) * np.where(wavelength < center, left, right))**2)

    cie = np.stack((
        .362*g(442, .0624, .0374) + 1.056*g(599.8, .0264, .0323) - .065*g(501.1, .0490, .0382),
        .821*g(568.8, .0213, .0247) + .286*g(530.9, .0613, .0322),
        1.217*g(437, .0845, .0278) + .681*g(459, .0385, .0725),
    ), axis=1)
    light = (550/wavelength)**5 / np.expm1(1.438777e7 / (wavelength*kelvin[:, None]))
    srgb = (light @ cie) @ np.array([[3.2406, -1.5372, -.4986],
                                    [-.9689, 1.8758, .0415],
                                    [.0557, -.2040, 1.0570]]).T
    srgb = np.maximum(0, srgb) / srgb.max(axis=1, keepdims=True)
    return np.rint(255*(1.055*srgb**(1/2.4)-.055)).clip(0, 255).astype("u1")


@lru_cache(maxsize=1)
def _milky_way() -> bytes:
    """Build a periodic Galactic dust and glow model, sampled on an ICRS grid."""
    width, height = 1024, 512
    ra = (np.arange(width)+.5) * (360/width)
    dec = 90 - (np.arange(height)+.5) * (180/height)
    gx, gy, gz = np.moveaxis(icrs_vectors(ra[None, :], dec[:, None]) @ ICRS_TO_GALACTIC.T, -1, 0)
    lon = np.arctan2(gy, gx)
    lat = np.arcsin(np.clip(gz, -1, 1))
    rng = np.random.default_rng(2000)

    def clouds(x_cells, y_cells):
        grid = rng.random((y_cells, x_cells))
        x = lon*(x_cells/(2*np.pi))
        y = lat*(y_cells/np.pi) + y_cells/2
        return map_coordinates(grid, (y, x), order=3, mode="grid-wrap")

    def gaussian(value, sigma):
        return np.exp(-.5 * (value/sigma)**2)

    broad, middle, fine, grain = (clouds(x, y) for x, y in ((34, 54), (105, 148), (288, 342), (720, 600)))
    center = gaussian(lon, .47)
    disc = .65*gaussian(lat, .12) + .29*gaussian(lat, .055)
    bulge = .59*center*gaussian(lat, .085)
    rift_extent = gaussian(lon-.63, .48)
    rift_lat = .029*np.sin(6*lon) + .055*(broad-.5)
    rift = rift_extent*(.78*gaussian(lat-rift_lat, .019 + .014*middle)
                        + .18*gaussian(lat-rift_lat-.045, .016))
    dust = np.clip(1 - rift*(.62 + .45*middle), .19, 1)
    structure = np.maximum(.27, .30 + .53*broad + .39*middle + .38*fine + .23*grain)
    glow = (disc*(.47 + .53*center) + bulge)*structure*dust
    color = np.stack((.84+.27*center, .91+.10*center, 1.0-.24*center), axis=-1)
    image = np.rint(np.clip(79*glow[..., None]*color, 0, 255)).astype("u1")
    buffer = BytesIO()
    Image.fromarray(image).save(buffer, format="WEBP", lossless=True, method=4)
    return buffer.getvalue()


def export_celestial_dome(folder: Path, *, allow_network: bool = True,
                          cache_path: Path = HIPPARCOS_CACHE) -> dict[str, object]:
    stars, source = _bright_catalog(cache_path, allow_network)
    rows = np.zeros(len(stars), dtype=STAR_LAYOUT)
    rows["xyz_mag"][:, :3] = icrs_vectors(stars[:, 0], stars[:, 1])
    rows["xyz_mag"][:, 3] = stars[:, 2]
    rows["rgbx"][:, :3] = _blackbody_rgb(stars[:, 3])
    folder.mkdir(parents=True, exist_ok=True)
    rows.tofile(folder / SKY_FILES[0])
    (folder / SKY_FILES[1]).write_bytes(Path(__file__).with_name("constellations_j2000.json").read_bytes())
    (folder / SKY_FILES[2]).write_bytes(_milky_way())
    return {"source": source, "star_count": len(stars),
            "total_bytes": sum((folder / name).stat().st_size for name in SKY_FILES)}
