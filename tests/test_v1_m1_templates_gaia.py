"""V1.0-M1 camera templates, Gaia failover, and dual-focus workbench."""

from io import BytesIO
import math
from pathlib import Path
import sys

from astropy.table import Table
import numpy as np
from PIL import Image
import pytest
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from deepspace3d import (
    CAMERA_TEMPLATES, CameraPose, build_camera_template, build_safe_cinematic_path, default_camera_z,
    estimate_salient_focus, estimate_secondary_focus,
)
from deepspace3d import astro_catalog as astro
from deepspace3d.camera_paths import pose_stays_within_frustum


@pytest.mark.parametrize("ray_aligned", [False, True])
def test_cinematic_templates_close_exactly_and_keep_all_four_corners(ray_aligned: bool) -> None:
    aspect, margin = 1.52, 0.02
    camera_z = default_camera_z()
    extent = 1.40
    lower, upper = (-extent * aspect, -extent, -0.72), (extent * aspect, extent, 0.50)
    a, b = (-0.52, -0.29), (0.65, 0.36)
    opts = dict(
        num_frames=101, aspect=aspect, bounds_min=lower, bounds_max=upper, margin=margin,
        ray_aligned_bounds=ray_aligned, focus_xy=a,
    )
    paths = {
        name: build_camera_template(
            name, focus_b_xy=b, photo_aspect=aspect if ray_aligned and name != "elliptical" else None, **opts,
        )
        for name in CAMERA_TEMPLATES if name not in ("turntable", "starship_voyage")
    }
    home = CameraPose((0.0, 0.0, camera_z), (0.0, 0.0, 0.0))
    for path in paths.values():
        assert path.poses[0] == path.poses[-1] == home
        assert path.poses[50] != home
        assert all(pose_stays_within_frustum(
            pose, aspect, lower, upper, margin, ray_aligned_home_z=camera_z if ray_aligned else None,
        ) for pose in path.poses)
    trajectories = {tuple(pose.eye for pose in path.poses) for path in paths.values()}
    assert len(trajectories) == 5
    assert min(p.eye[2] for p in paths["breathe"].poses) > min(p.eye[2] for p in paths["push_in"].poses)
    assert paths["elliptical"].poses == build_safe_cinematic_path(**opts).poses
    assert paths["elliptical"].poses == build_camera_template("cinematic", **opts).poses
    dual = paths["dual_focus"]
    assert np.dot(dual.poses[26].target[:2], a) > 0
    assert np.dot(dual.poses[74].target[:2], b) > 0


def _two_ridges(height: int = 120, width: int = 180) -> np.ndarray:
    aspect = width / height
    y, x = np.mgrid[1:-1:complex(0, height), -aspect:aspect:complex(0, width)]
    warm = np.exp(-((x + 0.47) / 0.13)**2 - ((y + 0.22) / 0.09)**2)
    cool = np.exp(-((x - 0.50) / 0.14)**2 - ((y - 0.17) / 0.10)**2)
    return (0.10 + warm[..., None] * (0.86, 0.40, 0.05)
            + cool[..., None] * (0.04, 0.49, 0.76)).astype(np.float32)


def test_secondary_focus_finds_the_other_colorful_feature() -> None:
    photo = _two_ridges()
    primary = estimate_salient_focus(photo)
    secondary = estimate_secondary_focus(photo, primary, min_separation=0.45)
    assert primary[0] * secondary[0] < 0.0
    assert math.dist(primary, secondary) >= 0.45
    expected = (0.50, 0.17) if primary[0] < 0 else (-0.47, -0.22)
    assert secondary == pytest.approx(expected, abs=0.08)
    assert math.dist((0.0, 0.0), estimate_secondary_focus(np.zeros((1, 1, 3)), (0.0, 0.0))) >= 0.35


@pytest.mark.parametrize("primary_error", ["http", "html", "xml"])
def test_gaia_tap_falls_back_and_caches(tmp_path, monkeypatch, capsys, primary_error) -> None:
    esa, aip, _ = astro._GAIA_TAP_ENDPOINTS
    monkeypatch.setenv("DEEPSPACE3D_GAIA_TAP_URL", esa + "/")
    source_id = 9007199254740993
    payload = BytesIO()
    Table({
        "source_id": [source_id], "ra": [85.2], "dec": [-2.1], "parallax": [2.1],
        "parallax_error": [0.1], "phot_g_mean_mag": [12.1],
    }).write(payload, format="votable")
    calls = []

    def request(url, *, params, timeout):
        calls.append(url)
        assert timeout == (3.0, 8.0)
        assert params["MAXREC"] == 8000 and "gaiadr3.gaia_source" in params["QUERY"]
        response = requests.Response()
        response.url = url
        response.status_code = 200
        response.headers["Content-Type"] = "application/x-votable+xml"
        response._content_consumed = True
        if url == esa + "/sync":
            assert params["LANG"] == "ADQL"
            response._content = b"<html>Maintenance</html>" * 8192
            if primary_error == "http":
                response.status_code = 503
            elif primary_error == "html":
                response.headers["Content-Type"] = "text/html"
        else:
            assert url == aip + "/sync"
            assert params["LANG"] == "PostgreSQL" and "pos @ scircle" in params["QUERY"]
            response._content = payload.getvalue()
        return response

    monkeypatch.setattr(requests, "get", request)
    cone = astro.GaiaCone(85.2, -2.1, 1.0)
    cache = astro.GaiaCatalogCache(tmp_path / "gaia")
    expected = (astro.GaiaSource(source_id, 85.2, -2.1, 2.1, 0.1, 12.1),)
    assert astro.query_gaia_dr3_cone(cone, cache=cache) == expected
    assert cache.load(cone) == astro.query_gaia_dr3_cone(cone, cache=cache) == expected
    assert calls == [esa + "/sync", aip + "/sync"]
    assert not any(capsys.readouterr())


def test_offscreen_workbench_picks_both_foci_and_renders(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import QEventLoop, QPoint, Qt, QTimer
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication
    from deepspace3d.pipeline import prepare_volume_scene
    from deepspace3d.ui.workbench import DeepSpaceWorkbench

    app = QApplication.instance() or QApplication([])
    window = DeepSpaceWorkbench()
    window.show()
    try:
        photo = np.rint(_two_ridges() * 255).astype(np.uint8)
        path = tmp_path / "nebula.png"
        Image.fromarray(photo).save(path)
        window._source_loaded(path, photo)
        window.use_gaia.setChecked(False)
        cfg = window._scene_config()
        window._scene_built(cfg, prepare_volume_scene(cfg))
        window._sync_actions()
        assert {window.camera_mode.itemData(i) for i in range(window.camera_mode.count())} == set(CAMERA_TEMPLATES)
        window.camera_mode.setCurrentIndex(window.camera_mode.findData("dual_focus"))
        app.processEvents()
        assert window.preview.focus_b_xy == window.scene.auto_focus_b_xy
        rect = window.preview.image_rect()

        def click(x, y, button):
            pos = QPoint(round(rect.left() + rect.width() * x), round(rect.top() + rect.height() * y))
            QTest.mouseClick(window.preview, button, pos=pos)

        click(0.34, 0.61, Qt.MouseButton.LeftButton)
        click(0.68, 0.41, Qt.MouseButton.RightButton)
        assert window._camera_config().focus_xy == pytest.approx((-0.48, -0.22), abs=0.01)
        assert window._camera_config().focus_b_xy == pytest.approx((0.54, 0.18), abs=0.01)
        window.pick_focus_button.click()
        click(0.66, 0.42, Qt.MouseButton.LeftButton)
        cfg = window._camera_config()
        assert cfg.focus_b_xy == pytest.approx((0.48, 0.16), abs=0.01)
        assert window.preview.focus_xy == cfg.focus_xy
        assert window.preview.focus_b_xy == cfg.focus_b_xy
        assert not window.preview.grab().isNull()

        window.timeline.setValue(window.timeline.maximum() // 2)
        window.preview_button.click()
        assert window._job is not None
        loop = QEventLoop()
        timer = QTimer()
        timer.setSingleShot(True)
        timer.timeout.connect(loop.quit)
        window._job.finished.connect(loop.quit)
        timer.start(20_000)
        loop.exec()
        assert window._job is None and window.statusBar().currentMessage().startswith("已预览")
        assert window.preview._pose is not None
        assert not window.preview.grab().isNull()
        window.reset_focus_button.click()
        assert window._camera_config().focus_xy is None and window._camera_config().focus_b_xy is None
        assert window.preview.focus_xy == window.scene.auto_focus_xy
        assert window.preview.focus_b_xy == window.scene.auto_focus_b_xy
    finally:
        if window._job is not None:
            window._job.wait()
        app.processEvents()
        window.close()
