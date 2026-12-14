"""POC-08 tests for plate solving, Gaia depth assignment and StarNet++."""

from contextlib import nullcontext
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock

from astropy.io import fits
from astropy.table import MaskedColumn, Table
from astropy.wcs import WCS
import cv2
import numpy as np
from PIL import Image
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from deepskycraft import astro_catalog as astro
from deepskycraft import star_separation as separation
from deepskycraft.contracts import SceneImageSet

PROJECT = ROOT
LOCAL_ASTAP = ROOT / "tools/astap/astap_cli.exe"
NGC7000 = PROJECT / "datasets/samples/ngc7000/composite.jpg"


def _test_wcs() -> WCS:
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    wcs.wcs.crpix = [32.5, 32.5]
    wcs.wcs.crval = [314.0, 44.0]
    wcs.wcs.cdelt = [-1 / 360.0, 1 / 360.0]
    return wcs


def _source(wcs: WCS, xy, source_id: int, parallax: float, error: float) -> astro.GaiaSource:
    sky = wcs.pixel_to_world(*xy).icrs
    return astro.GaiaSource(source_id, sky.ra.deg, sky.dec.deg, parallax, error, 13.0)


def test_find_astap_executable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    project_tool = tmp_path / "tools/astap"
    project_tool.mkdir(parents=True)
    local = project_tool / "astap.exe"
    cli = project_tool / "astap_cli.exe"
    explicit = tmp_path / "explicit.exe"
    environment = tmp_path / "env.exe"
    on_path = tmp_path / "astap_cli.exe"
    installed = tmp_path / "astap.exe"
    for exe in (explicit, environment, on_path, installed):
        exe.touch()
    monkeypatch.setenv("DEEPSKYCRAFT_ASTAP_EXE", str(environment))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(astro, "_PROJECT_ASTAP", project_tool)
    monkeypatch.setattr(astro.shutil, "which", lambda name: str(on_path) if name == "astap_cli" else None)
    monkeypatch.setattr(astro, "_ASTAP_LOCATIONS", (str(installed),))
    assert astro.find_astap_executable(explicit) == explicit
    assert astro.find_astap_executable(tmp_path / "missing.exe") == environment
    local.touch()
    assert astro.find_astap_executable() == local
    cli.touch()
    assert astro.find_astap_executable() == cli
    monkeypatch.chdir(tmp_path.parent)
    monkeypatch.setattr(astro, "_PROJECT_ASTAP", tmp_path / "missing")
    monkeypatch.delenv("DEEPSKYCRAFT_ASTAP_EXE")
    assert astro.find_astap_executable() == on_path
    monkeypatch.setattr(astro.shutil, "which", lambda name: None)
    assert astro.find_astap_executable() == installed


def test_fits_header_solution(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "image.fits"
    fits.PrimaryHDU(np.zeros((64, 64), np.uint16), header=_test_wcs().to_header()).writeto(path)
    monkeypatch.setattr(astro, "find_astap_executable", lambda _: pytest.fail("FITS must solve directly"))
    solved = astro.solve_image_wcs(path, cache_dir=tmp_path / "cache")
    assert solved is not None and solved.solver == "fits_header"
    assert solved.ra_center_deg == pytest.approx(314.0)
    assert solved.dec_center_deg == pytest.approx(44.0)
    assert solved.pixel_scale_arcsec == pytest.approx(10.0)
    assert solved.fov_radius_deg == pytest.approx(np.hypot(32, 32) / 360, rel=1e-5)


def test_astap_subprocess_and_content_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "image.jpg"
    cv2.imencode(".jpg", np.full((64, 64, 3), 90, np.uint8))[1].tofile(path)
    binary = tmp_path / "astap.exe"
    binary.touch()
    database = tmp_path / "D80"
    database.mkdir()
    (database / "d80_0101.1476").touch()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(astro, "_PROJECT_ASTAP", tmp_path / "missing")
    calls = []

    def fake_astap(command, *, cwd, **kwargs):
        calls.append(command)
        assert command[0] == str(binary)
        assert command[3:] == [
            "-r", "15", "-fov", "2.0", "-wcs", "-ra", "21.0", "-spd", "134.0", "-d", str(database), "-z", "0",
        ]
        assert kwargs["stdout"] == subprocess.PIPE and kwargs["stderr"] == subprocess.STDOUT
        image = Path(cwd) / command[2]
        assert image.name == "image.jpg" and image.read_bytes() == path.read_bytes()
        header = _test_wcs().to_header()
        header["OBJECT"] = "Nebula"
        image.with_suffix(".wcs").write_bytes(
            header.tostring().encode("ascii").replace(b"Nebula", b"Nebul\xe9")
        )
        return nullcontext(process)

    process = Mock(returncode=0)
    process.communicate.return_value = (b"", None)
    process.poll.return_value = 0
    monkeypatch.setattr(astro.subprocess, "Popen", fake_astap)
    cache_dir = tmp_path / "solutions"
    solved = astro.solve_image_wcs(
        path, astap_exe=binary, cache_dir=cache_dir,
        fov_hint_deg=2.0, ra_hint_deg=315.0, dec_hint_deg=44.0,
    )
    assert solved is not None and solved.solver == "astap"
    process.communicate.assert_called_once()
    assert 0 < process.communicate.call_args.kwargs["timeout"] <= 18.0
    assert solved.wcs.pixel_shape == (64, 64)
    cache_files = list(cache_dir.iterdir())
    assert len(cache_files) == 1 and cache_files[0].suffix == ".wcs"

    copy = tmp_path / "same-bytes.jpg"
    copy.write_bytes(path.read_bytes())
    monkeypatch.setattr(astro, "find_astap_executable", lambda _: None)
    cached = astro.solve_image_wcs(copy, cache_dir=cache_dir)
    assert cached is not None and len(calls) == 1
    assert cached.ra_center_deg == solved.ra_center_deg
    assert cached.wcs.pixel_shape == solved.wcs.pixel_shape

    cv2.imencode(".jpg", np.full((64, 64, 3), 91, np.uint8))[1].tofile(copy)
    assert copy.stat().st_size == path.stat().st_size
    assert astro.solve_image_wcs(copy, cache_dir=cache_dir) is None


def test_gaia_cone_cache_and_query(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    table = Table(
        {
            "source_id": [9007199254740993, 9007199254740995],
            "ra": [314.0, 313.9],
            "dec": [44.0, 43.9],
            "parallax": MaskedColumn([2.0, 0.0], mask=[False, True]),
            "parallax_error": [0.1, np.nan],
            "phot_g_mean_mag": [12.0, 13.0],
        }
    )
    calls = []

    def launch(query, *, dump_to_file):
        assert not dump_to_file
        calls.append(" ".join(query.split()))
        return SimpleNamespace(get_results=lambda: table if len(calls) == 1 else table[:0])

    monkeypatch.delenv("DEEPSKYCRAFT_GAIA_TAP_URL", raising=False)
    monkeypatch.setitem(sys.modules, "astroquery.gaia", SimpleNamespace(Gaia=SimpleNamespace(launch_job_async=launch)))
    cone = astro.GaiaCone(314.0, 44.0, 0.5)
    cache = astro.GaiaCatalogCache(tmp_path / "gaia")
    assert astro.query_gaia_dr3_cone(cone, cache=cache, allow_network=False) == ()
    assert calls == [] and cache.load(cone) is None
    result = astro.query_gaia_dr3_cone(cone, cache=cache)
    assert result[0] == astro.GaiaSource(9007199254740993, 314.0, 44.0, 2.0, 0.1, 12.0)
    assert result[1].parallax_mas is None and result[1].parallax_error_mas is None
    assert result == cache.load(cone) == astro.query_gaia_dr3_cone(cone, cache=cache, allow_network=False)
    assert "SELECT TOP 8000" in calls[0] and "FROM gaiadr3.gaia_source" in calls[0]
    assert "CIRCLE('ICRS', 314.0, 44.0, 0.5)" in calls[0]
    assert "phot_g_mean_mag <= 16.5 ORDER BY phot_g_mean_mag" in calls[0]

    for _ in range(2):
        assert astro.query_gaia_dr3_cone(cone, cache=cache, row_limit=5, max_g_mag=12) == ()
    assert len(calls) == 2
    assert "SELECT TOP 5" in calls[1] and "phot_g_mean_mag <= 12.0" in calls[1]


def test_match_stars_to_gaia() -> None:
    wcs = _test_wcs()
    peaks = np.array([[8, 9], [20, 21], [30, 31], [40, 41], [50, 51], [60, 61]])
    magnitudes = np.arange(len(peaks), dtype=np.float32)
    sources = [
        _source(wcs, peaks[0], 1, 5.0, 0.25),
        _source(wcs, peaks[1], 2, 0.5, 0.1),
        _source(wcs, peaks[2], 3, 1.0, 0.5),
        _source(wcs, peaks[4], 4, -5.0, 0.1),
        _source(wcs, peaks[5], 5, 1.0, 0.0),
    ]
    result = astro.match_stars_to_gaia(
        peaks, magnitudes, wcs, sources, camera_z=2.4, seed=42, nebula_distance_pc=500,
    )
    assert result.matched_count == 5 and result.gaia_parallax_count == 2
    assert result.z.dtype == np.float32 and result.confidences.dtype == np.float32
    assert result.source_codes.dtype == np.uint8
    assert 0 < result.z[0] < 2.4 * 0.72
    assert -2.60 < result.z[1] < 0
    np.testing.assert_array_equal(result.source_codes, [1, 1, 0, 0, 0, 0])
    np.testing.assert_allclose(result.confidences, [0.99, 0.35, 0.25, 0.25, 0.25, 0.25])
    estimated = astro.assign_star_depths(magnitudes, camera_z=2.4, seed=42)
    np.testing.assert_array_equal(result.z[2:], estimated[2:])


def _composite() -> np.ndarray:
    y, x = np.ogrid[:64, :64]
    star = np.exp(-((x - 16.0) ** 2 + (y - 25.0) ** 2) / 2.0)
    return np.asarray([0.12, 0.09, 0.18] + star[:, :, None] * [0.65, 0.3, 0.4], dtype=np.float32)


def test_starnet_cli_round_trip_and_separation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    executable = tmp_path / "fake_starnet.py"
    executable.write_text(
        "import cv2, numpy as np, sys\n"
        "image = cv2.imdecode(np.fromfile(sys.argv[1], np.uint8), cv2.IMREAD_UNCHANGED)\n"
        "assert image.dtype == np.uint16 and image.shape == (64, 64, 3)\n"
        "image[:] = image[0, 0]\n"
        "cv2.imencode('.tif', image)[1].tofile(sys.argv[2])\n",
        encoding="utf-8",
    )
    run_process = subprocess.run

    def launch_script(command, **kwargs):
        assert command[0] == str(executable)
        assert kwargs["cwd"] == executable.parent
        return run_process([sys.executable, "-B", *command], **kwargs)

    monkeypatch.setattr(separation.subprocess, "run", launch_script)
    run_cli = separation.run_starnet_cli
    cache = tmp_path / "starnet"
    composite = _composite()
    starless = run_cli(composite, executable, cache_dir=cache)
    assert starless.dtype == np.float32 and starless.shape == composite.shape
    np.testing.assert_allclose(starless[25, 16], [0.12, 0.09, 0.18], atol=1 / 65535)
    monkeypatch.setenv("DEEPSKYCRAFT_STARNET_CLI", str(executable))
    assert separation.find_starnet_cli() == executable
    monkeypatch.setattr(separation, "run_starnet_cli", lambda image, cli: run_cli(image, cli, cache_dir=cache))
    wcs = _test_wcs()
    scene = separation.separate_stars_and_nebula(
        SceneImageSet("synthetic", composite),
        separation.StarSeparationConfig(
            prefer_starnet=True, gaia_wcs=wcs, gaia_sources=[_source(wcs, (16, 25), 1, 5.0, 0.1)],
            nebula_distance_pc=500,
        ),
    )
    np.testing.assert_array_equal(scene.starless, starless)
    np.testing.assert_array_equal(scene.stars_rgb, np.maximum(composite - starless, 0.0))
    np.testing.assert_array_equal(scene.stars.source_codes, [astro.GAIA_DR3_DEPTH_SOURCE])
    assert scene.stars.positions[0, 2] > 0
    assert list(cache.iterdir()) == []


@pytest.mark.parametrize("available", [False, True])
def test_starnet_falls_back(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, available: bool) -> None:
    executable = tmp_path / "starnet++.exe"
    if available:
        executable.touch()
    monkeypatch.delenv("DEEPSKYCRAFT_STARNET_CLI", raising=False)
    monkeypatch.setattr(separation.shutil, "which", lambda name: None)
    assert separation.find_starnet_cli(executable) == (executable if available else None)
    launches = []

    def fail(image, cli):
        launches.append(cli)
        raise subprocess.TimeoutExpired(cli, 1.0)

    monkeypatch.setattr(separation, "run_starnet_cli", fail)
    image = SceneImageSet("synthetic", _composite())
    baseline = separation.separate_stars_and_nebula(image)
    result = separation.separate_stars_and_nebula(
        image, separation.StarSeparationConfig(prefer_starnet=True, starnet_cli=executable),
    )
    assert launches == ([executable] if available else [])
    np.testing.assert_array_equal(result.starless, baseline.starless)
    np.testing.assert_array_equal(result.stars.positions, baseline.stars.positions)


@pytest.fixture(scope="module")
def ngc7000_solution(tmp_path_factory: pytest.TempPathFactory):
    database = LOCAL_ASTAP.parent / "D80"
    if not LOCAL_ASTAP.is_file() or not any(database.glob("d80_*.1476")) or not NGC7000.is_file():
        pytest.skip("Project-local ASTAP CLI, D80 tiles, or NGC 7000 sample is unavailable")
    assert astro.find_astap_executable() == LOCAL_ASTAP
    assert astro.find_astap_database_dir(LOCAL_ASTAP) == database
    solved = astro.solve_image_wcs(
        NGC7000, cache_dir=tmp_path_factory.mktemp("astap-d80"),
        fov_hint_deg=1.88, ra_hint_deg=314.7, dec_hint_deg=44.3,
    )
    assert solved is not None, "ASTAP could not solve NGC 7000 with the verified 1.88 degree FOV hint"
    return solved


def test_live_astap_ngc7000(ngc7000_solution) -> None:
    solved = ngc7000_solution
    assert solved.solver == "astap"
    assert solved.ra_center_deg == pytest.approx(314.7, abs=3.0)
    assert solved.dec_center_deg == pytest.approx(44.3, abs=3.0)
    assert solved.fov_radius_deg > 0.0 and solved.pixel_scale_arcsec > 0.0


@pytest.mark.parametrize("ext", ["jpg", "png"])
def test_live_ngc7000_gaia_pixel_orientation(tmp_path, ngc7000_solution, ext):
    solved = ngc7000_solution
    with Image.open(NGC7000) as image:
        if ext == "png":
            png = tmp_path / "北美洲.png"
            image.save(png)
            solved = astro.solve_image_wcs(png, cache_dir=tmp_path / "astap", fov_hint_deg=1.88,
                                           ra_hint_deg=314.7, dec_hint_deg=44.3)
        assert solved is not None and solved.wcs.pixel_shape == image.size
        working = image.resize((2400, round(image.height * 2400 / image.width)), Image.Resampling.BOX)
    # Bright Gaia DR3 reference positions from the project's NGC 7000 cone.
    refs = [(2163035449703587840, 314.4714960, 44.7881152),
            (2162100010124281984, 313.8602607, 43.3671494),
            (2162224461108306560, 314.7319562, 44.0605246),
            (2162198893161238784, 315.4479151, 44.1865274),
            (2162139936140541952, 314.1018420, 43.9005606),
            (2162917943694399488, 313.9958906, 44.3739535)]
    rgb = np.asarray(working, dtype=np.float32) / 255
    peaks, widths = separation._detect_peaks(rgb)
    peaks, _ = separation._saturated_cores(rgb, peaks, widths)
    wcs = astro._scale_wcs(solved.wcs, solved.wcs.pixel_shape, working.size)
    for row in refs:
        match = astro.match_stars_to_gaia(peaks, np.zeros(len(peaks)), wcs,
                                          [astro.GaiaSource(*row, None, None, None)], camera_z=2.4, seed=42)
        assert match.matched_count >= 1, row[0]


@pytest.mark.parametrize(("filename", "scale"), [("M45.jpg", 2.21), ("m33.jpg", 1.37), ("ic410.jpg", 0.96)])
def test_live_astap_original_photo(tmp_path, filename, scale):
    path = Path(r"E:\photo_out\0-深空天体") / filename
    if not path.is_file() or not LOCAL_ASTAP.is_file() or not astro.find_astap_database_dir(LOCAL_ASTAP):
        pytest.skip("Local photo, ASTAP CLI or D80 tiles unavailable")
    ra, dec = astro.resolve_target_hint(path.stem)
    solved = astro.solve_image_wcs(path, cache_dir=tmp_path, ra_hint_deg=ra, dec_hint_deg=dec)
    assert solved is not None and solved.solver == "astap"
    assert solved.pixel_scale_arcsec == pytest.approx(scale, abs=0.02)
    with Image.open(path) as image:
        assert solved.wcs.pixel_shape == image.size
        if filename != "M45.jpg":
            return
        # Independently centroid the saturated cores in original top-down pixels.
        mask = np.asarray(image.convert("L")) >= 250
    _, _, stats, centers = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    peaks = centers[(stats[:, cv2.CC_STAT_AREA] > 60) & (stats[:, cv2.CC_STAT_AREA] < 5000)]
    # VizieR I/311/hip2, the seven brightest Hipparcos sources in this cluster.
    refs = [(17702, 56.87110081, 24.10524179), (17847, 57.29054699, 24.05352413),
            (17499, 56.21884818, 24.11344840), (17573, 56.45663811, 24.36785797),
            (17608, 56.58150148, 23.94846199), (17531, 56.30200903, 24.46737906),
            (17851, 57.29668416, 24.13682556)]
    for row in refs:
        match = astro.match_stars_to_gaia(peaks, np.zeros(len(peaks)), solved.wcs, [],
                                          hipparcos_sources=[astro.GaiaSource(*row, None, None, None)],
                                          camera_z=2.4, seed=42)
        assert match.matched_count == 1, row[0]


def test_live_gaia_ngc7000(ngc7000_solution) -> None:
    if os.environ.get("DEEPSKYCRAFT_TEST_GAIA_LIVE") != "1":
        pytest.skip("Set DEEPSKYCRAFT_TEST_GAIA_LIVE=1 to query the real Gaia DR3 archive")
    solved = ngc7000_solution
    cone = astro.GaiaCone(solved.ra_center_deg, solved.dec_center_deg, solved.fov_radius_deg)
    cache = astro.GaiaCatalogCache(PROJECT / ".cache/gaia")
    sources = astro.query_gaia_dr3_cone(cone, cache=cache)
    assert sources and sources == astro.query_gaia_dr3_cone(cone, cache=cache, allow_network=False)
