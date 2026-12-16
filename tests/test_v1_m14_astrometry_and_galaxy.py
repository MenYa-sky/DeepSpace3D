"""M14 solver coordinates, bounded waits, cancellable builds and galaxy relief."""

from concurrent.futures import CancelledError, ThreadPoolExecutor
from pathlib import Path
from threading import Event
import json
import hashlib
import subprocess
import sys
import time

from astropy.io import fits
from astropy.wcs import WCS
import numpy as np
from PIL import Image
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from deepskycraft import astro_catalog as astro, pipeline
from deepskycraft.cache_manager import clean_reproducible_cache
from deepskycraft.contracts import SceneImageSet
from deepskycraft.hd_cloud import HdCloudConfig, build_hd_nebula_cloud
from deepskycraft.nebula_depth import NebulaDepthConfig, estimate_nebula_depth_and_thickness
from deepskycraft.presets import TARGET_PROFILES


def tangent_wcs():
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    wcs.wcs.crpix = [431.75, 712.25]
    wcs.wcs.crval = [13.2, 56.6]
    wcs.wcs.cd = [[-0.00059, 0.00032], [0.00031, 0.00061]]
    return wcs


@pytest.fixture
def solver(tmp_path, monkeypatch):
    monkeypatch.setattr(astro, "find_astap_executable", lambda _: Path(sys.executable))
    monkeypatch.setattr(astro, "find_astap_database_dir", lambda _: None)
    monkeypatch.setattr(pipeline, "_HD_CACHE", tmp_path / "hd-cloud")
    monkeypatch.setattr(pipeline, "_CACHE", tmp_path / "poc13")
    monkeypatch.setattr(pipeline, "_ROOT", tmp_path)
    return tmp_path / "hd-cloud" / "astap"


@pytest.mark.parametrize("ext", ["jpg", "jpeg", "png", "tif", "tiff", "fits", "fit", "fts", "webp"])
def test_astap_original_grid_and_cached_header(tmp_path, monkeypatch, solver, ext):
    pixels = np.zeros((213, 2024), np.uint16)
    pixels[:, 1000:] = 32768
    path = tmp_path / f"星野.{ext}"
    if ext in {"fits", "fit", "fts"}:
        fits.PrimaryHDU(pixels).writeto(path)
    else:
        Image.fromarray((pixels // 256).astype(np.uint8)).save(path)
    native_wcs = tangent_wcs()
    attempts = []

    def solve(command, cwd, timeout, cancel_event):
        image = cwd / command[2]
        attempts.append(command[command.index("-z") + 1])
        if ext == "webp":
            assert image.name == "image.fits"
            mono = fits.getdata(image)
            assert mono.shape == pixels.shape and mono.dtype == np.uint16
            assert mono[100, -1] > 32000
            if len(attempts) == 1:
                image.with_suffix(".ini").write_bytes(b"ERROR=No solution found!")
                return 1, b""
        else:
            assert image.name == f"image.{ext}" and image.read_bytes() == path.read_bytes()
        assert command[command.index("-r") + 1] == "180" and 0 < timeout <= 20
        native_wcs.to_header().tofile(image.with_suffix(".wcs"))
        return 0, b""

    monkeypatch.setattr(astro, "_run_astap", solve)
    result = astro.solve_image_wcs(path, cache_dir=solver)
    monkeypatch.setattr(astro, "_run_astap", lambda *args: pytest.fail("expected a positive cache hit"))
    cached = astro.solve_image_wcs(path, cache_dir=solver)
    assert attempts == (["0", "2"] if ext == "webp" else ["0"])
    xy = np.array([[0, 0], [2023, 212], [1801.5, 120.5], [1111.25, 190.75]])
    x, y = xy.T
    if ext in {"jpg", "jpeg", "png", "tif", "tiff"}:
        y = pixels.shape[0] - 1 - y
    expected = native_wcs.pixel_to_world(x, y)
    for solution in (result, cached):
        assert solution.wcs.pixel_shape == pixels.shape[::-1]
        assert expected.separation(solution.wcs.pixel_to_world(*xy.T)).arcsec.max() < 1e-8


@pytest.mark.parametrize("relative", ["NGC281.jpg", "NGC281/composite.jpg"])
def test_name_hint_radius_and_failure_cache(tmp_path, monkeypatch, solver, relative):
    path = tmp_path / relative
    path.parent.mkdir(exist_ok=True)
    Image.new("RGB", (64, 48)).save(path)
    image = SceneImageSet("field", np.zeros((48, 64, 3), np.float32), source_path=str(path))
    centers = []
    attempts = []

    def no_solution(command, cwd, timeout, cancel_event):
        assert command[command.index("-r") + 1] == "15" and 0 < timeout <= 18
        attempts.append(command[command.index("-z") + 1])
        centers.append((float(command[command.index("-ra") + 1]) * 15,
                        float(command[command.index("-spd") + 1]) - 90))
        return 1, b"No solution found."

    monkeypatch.setattr(astro, "_run_astap", no_solution)
    for hint in (None, None, "M42", "M42"):
        pipeline._volume_star_config(image, HdCloudConfig(), True, False, hint)
    assert attempts == ["0", "2", "0", "2"]
    np.testing.assert_allclose(centers, [astro.resolve_target_hint("NGC281")]*2 + [astro.resolve_target_hint("M42")]*2)
    markers = list(solver.glob("*.wcs.failed"))
    assert len(markers) == 2 and all(json.loads(m.read_text())["reason"] == "no_solution" for m in markers)
    clean_reproducible_cache(tmp_path)
    assert not any(m.exists() for m in markers)


@pytest.mark.parametrize("cancel", [False, True])
def test_no_solution_retry_respects_deadline_and_cancel(tmp_path, monkeypatch, solver, cancel):
    path = tmp_path / "field.png"
    Image.new("RGB", (64, 48)).save(path)
    event = Event()
    now = [100.0]
    monkeypatch.setattr(astro, "monotonic", lambda: now[0])
    # Seed the exact M14 negative key, which must allow a fresh z=0 solve.
    key = hashlib.sha256(json.dumps([1, None, None, 0.0, 20.0, False]).encode()).hexdigest()[:16]
    solver.mkdir(parents=True)
    marker = solver / f"{hashlib.sha256(path.read_bytes()).hexdigest()}-{path.stat().st_size}-{key}.wcs.failed"
    marker.touch()
    attempts = []

    def no_solution(command, cwd, timeout, cancel_event):
        attempts.append(command[-1])
        if cancel:
            event.set()
        else:
            now[0] += timeout - 0.1
        return 1, b"No solution found"

    monkeypatch.setattr(astro, "_run_astap", no_solution)
    if cancel:
        with pytest.raises(CancelledError):
            astro.solve_image_wcs(path, cache_dir=solver, cancel_event=event)
        assert list(solver.iterdir()) == [marker]
    else:
        assert astro.solve_image_wcs(path, cache_dir=solver) is None
        assert len(list(solver.glob("*.failed"))) == 2
    assert attempts == ["0"]


def test_timeout_cached_but_setup_error_retried(tmp_path, monkeypatch, solver):
    path = tmp_path / "field.png"
    Image.new("RGB", (64, 48)).save(path)
    monkeypatch.setattr(astro, "_run_astap", lambda *args: (2, b"database not found"))
    assert astro.solve_image_wcs(path, cache_dir=solver) is None
    assert not list(solver.iterdir())

    def timeout(*args):
        raise subprocess.TimeoutExpired(args[0], 0.5)

    monkeypatch.setattr(astro, "_run_astap", timeout)
    assert astro.solve_image_wcs(path, cache_dir=solver) is None
    assert json.loads(next(solver.glob("*.wcs.failed")).read_text())["reason"] == "timeout"
    monkeypatch.setattr(astro, "_run_astap", lambda *args: pytest.fail("expected a timeout cache hit"))
    assert astro.solve_image_wcs(path, cache_dir=solver) is None

    marker = next(solver.glob("*.wcs.failed"))
    after_cooldown = marker.stat().st_mtime + astro._ASTAP_TIMEOUT_TTL_SEC
    monkeypatch.setattr(astro, "time", lambda: after_cooldown)
    calls = []

    def recovered(command, cwd, timeout, cancel_event):
        calls.append(command)
        tangent_wcs().to_header().tofile(cwd / "image.wcs")
        return 0, b""

    monkeypatch.setattr(astro, "_run_astap", recovered)
    result = astro.solve_image_wcs(path, cache_dir=tmp_path / "fresh", read_cache_dirs=(solver,))
    assert result is not None and len(calls) == 1
    assert marker.is_file()  # A read-only cache is never modified.


def test_cancel_reaps_child_and_stops_build_before_separation(tmp_path, solver, monkeypatch):
    path = tmp_path / "ic410.jpg"
    Image.new("RGB", (96, 64)).save(path)
    cancel, launched = Event(), Event()
    spawn = subprocess.Popen
    children, stages = [], []

    def sleeping_astap(command, **options):
        if "-wcs" not in command:
            return spawn(command, **options)
        child = spawn([sys.executable, "-c", "import time; time.sleep(60)"], **options)
        children.append(child)
        launched.set()
        return child

    monkeypatch.setattr(astro.subprocess, "Popen", sleeping_astap)
    with ThreadPoolExecutor(max_workers=1) as pool:
        result = pool.submit(pipeline.prepare_volume_scene, pipeline.VolumeSceneConfig(path),
                             lambda done, total, stage: stages.append(stage), cancel)
        try:
            assert launched.wait(4)
        finally:
            cancel.set()
        with pytest.raises(CancelledError):
            result.result(timeout=4)
    assert children[0].poll() is not None and stages == ["load", "astap"]
    assert not list(solver.iterdir())


def test_cancel_during_gaia_request_skips_mirrors_and_cache(tmp_path, monkeypatch):
    entered, release, cancel = Event(), Event(), Event()
    calls = []

    def pending(endpoint, *args):
        calls.append(endpoint)
        entered.set()
        release.wait(4)
        raise TimeoutError

    monkeypatch.setattr(astro, "_query_gaia_tap", pending)
    cache = astro.GaiaCatalogCache(tmp_path)
    cone = astro.GaiaCone(80, 33, 2)
    with ThreadPoolExecutor(max_workers=1) as pool:
        request = pool.submit(astro.query_gaia_dr3_cone, cone, cache=cache, cancel_event=cancel)
        try:
            assert entered.wait(4)
            cancel.set()
            with pytest.raises(CancelledError):
                request.result(timeout=1)
        finally:
            release.set()
    assert len(calls) == 1 and cache.load(cone) is None


def test_galaxy_dust_ridge_and_hii_relief():
    y, x = np.mgrid[-100:101, -160:161]
    disk = 0.025 + 0.70 * np.exp(-0.5 * ((x / 50)**2 + (y / 24)**2))
    lane = np.exp(-0.5 * (((x + 54) / 10)**2 + (y / 2.1)**2))
    knot = np.exp(-0.5 * (((x - 54) / 4)**2 + (y / 3)**2))
    rgb = np.repeat(disk[..., None], 3, axis=2)
    arms = rgb - lane[..., None] * (0.22, 0.28, 0.30) + knot[..., None] * (0.49, 0.12, 0.39)
    profile = TARGET_PROFILES["galaxy"]
    config = NebulaDepthConfig(preset="galaxy", depth_range=profile.depth_range)
    smooth = estimate_nebula_depth_and_thickness(rgb.astype(np.float32), config)
    cloud = build_hd_nebula_cloud(arms.astype(np.float32), depth_config=config,
                                  config=HdCloudConfig(cloud_thickness=profile.cloud_thickness))
    depth, thickness = cloud.edited_depth, cloud.edited_thickness
    for col in (106, 214):
        assert depth[100, col] > smooth.depth[100, col] + 0.025
        assert thickness[100, col] > smooth.thickness[100, col] + 0.01
    assert np.ptp(thickness[100, 203:226]) > np.ptp(smooth.thickness[100, 203:226]) + 0.015
    assert np.max(np.abs(depth[:8])) == 0
    np.testing.assert_allclose(cloud.front_depth - cloud.front_thickness / 2,
                               cloud.main_depth + cloud.main_thickness / 2, atol=1e-7)


def test_offscreen_build_stages_and_immediate_cancel(tmp_path, monkeypatch, solver):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from deepskycraft.ui.workbench import DeepSkyCraftWorkbench

    app = QApplication.instance() or QApplication([])
    window = DeepSkyCraftWorkbench(cache_root=tmp_path)
    path = tmp_path / "NGC281.png"
    Image.new("RGB", (96, 64), (32, 43, 53)).save(path)
    wcs = tangent_wcs()
    wcs.pixel_shape = (96, 64)
    monkeypatch.setattr(pipeline, "solve_image_wcs", lambda *a, **kw: astro.WcsSolveResult(wcs, "astap", 13, 56, 1, 2))
    monkeypatch.setattr(pipeline, "query_gaia_dr3_cone", lambda *a, **kw: ())
    monkeypatch.setattr(pipeline, "query_hipparcos_cone", lambda *a, **kw: ())
    messages = []
    update_phase = window.progress_card.update_phase

    def capture_phase(message, *args):
        messages.append(message)
        update_phase(message, *args)

    monkeypatch.setattr(window.progress_card, "update_phase", capture_phase)

    def wait_until(predicate):
        deadline = time.monotonic() + 5
        while not predicate() and time.monotonic() < deadline:
            app.processEvents()
            time.sleep(0.005)
        assert predicate()

    release = Event()
    try:
        window.show()
        window._load_source(path)
        wait_until(lambda: window._job is None)
        window.build_button.click()
        wait_until(lambda: window._job is None)
        scene = window.scene
        assert scene is not None
        labels = ("ASTAP 离线星野解算", "查询 Gaia / Hipparcos 星表", "分离恒星与星云", "构建高清云层")
        stages = [next(i for i, msg in enumerate(messages) if msg.startswith(label)) for label in labels]
        assert stages == sorted(stages)
        entered = Event()

        def hanging_catalog(*args, **kwargs):
            entered.set()
            release.wait(4)
            return ()

        monkeypatch.setattr(pipeline, "query_gaia_dr3_cone", hanging_catalog)
        assert window.next_step.isVisible() and window.rebuild_button.isVisible()
        window.rebuild_button.click()
        wait_until(entered.is_set)
        assert window.cancel_build_button.isVisible() and window.cancel_build_button.isEnabled()
        window.cancel_build_button.click()
        assert window.statusBar().currentMessage() == "已取消构建"
        assert window.build_button.isEnabled() and window.input_group.isEnabled()
        assert not window.cancel_build_button.isVisible()
        release.set()
        wait_until(lambda: not window._retiring_jobs)
        assert window.scene is scene and window.statusBar().currentMessage() == "已取消构建"
        window.rebuild_button.click()
        wait_until(lambda: window._job is None)
        assert window.scene is not scene
    finally:
        release.set()
        if window._job:
            window._job.wait()
        for job in window._retiring_jobs:
            job.wait()
        app.processEvents()
        window.close()
