import math
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from deepspace3d.camera_paths import build_isolated_orbit_path, pose_stays_within_frustum
from deepspace3d.contracts import CameraPose, default_camera_z
from deepspace3d import pipeline


@pytest.mark.parametrize("angle", [4, 22, 360])
def test_isolated_arc_standoff_dwell_and_safe_viewport(angle):
    z = default_camera_z()
    aspect = 1.7
    rear, front = -0.133, 0.276
    footprint = 1 - rear / z
    extent = footprint * 1.085
    lower, upper = (-extent * aspect, -extent, rear), (extent * aspect, extent, front)
    path = build_isolated_orbit_path(
        num_frames=101, aspect=aspect, photo_aspect=aspect, bounds_min=lower, bounds_max=upper,
        orbit_deg=angle, dolly_fraction=0.58,
    )
    assert path.poses[0] == path.poses[-1] == CameraPose((0, 0, z), (0, 0, 0))
    eyes = np.array([pose.eye for pose in path.poses])
    assert eyes[:, 2].min() > front
    assert np.linalg.norm(eyes, axis=1).min() == pytest.approx(z - 0.22 * (z - front))
    yaw = np.degrees(np.arctan2(eyes[:, 0], eyes[:, 2]))
    assert min(angle, 14) <= max(yaw) <= min(angle, 26) + 1e-8
    assert yaw[25] == pytest.approx(-max(yaw))
    assert yaw[75] == pytest.approx(max(yaw))
    assert np.max(np.abs(np.diff(yaw[24:32]))) < 0.05
    assert np.max(np.abs(np.diff(yaw[69:77]))) < 0.05
    assert math.degrees(math.atan2(eyes[50, 1], eyes[50, 2])) == pytest.approx(9.0)
    for pose in path.poses:
        assert 41 < pose.fov_y_deg <= 45.0
        assert pose_stays_within_frustum(pose, aspect, lower, upper, 0.02, ray_aligned_home_z=z)
        edge = footprint * (1 + 1e-7)  # Same subpixel rounding allowance as the photo footprint.
        assert pose_stays_within_frustum(pose, aspect, (-edge * aspect, -edge, rear),
                                         (edge * aspect, edge, front), 0.0, ray_aligned_home_z=z)


def test_isolated_orbit_locks_off_axis_luminous_center_in_3d(tmp_path):
    from deepspace3d.contracts import look_at
    y, x = np.ogrid[:160, :240]
    bulge = 0.65 * np.exp(-0.5 * (((x - 133) / 24)**2 + ((y - 72) / 14)**2))
    knot = 0.9 * np.exp(-0.5 * (((x - 168) / 2)**2 + ((y - 82) / 2)**2))
    image = Image.fromarray(np.uint8(255 * (0.03 + bulge + knot).clip(0, 1))).convert("RGB")
    photo = tmp_path / "m33.png"
    image.save(photo)
    scene = pipeline.prepare_volume_scene(pipeline.VolumeSceneConfig(photo, use_gaia=False))
    path, focus = pipeline.build_camera_path_for_scene(scene, pipeline.CameraExportConfig(
        camera_mode="turntable", orbit_deg=22, duration_sec=2, output_width=240,
    ))
    cx = (1 + focus[0] / scene.aspect) * 120
    cy = (1 - focus[1]) * 80
    assert math.hypot(cx - 133.5, cy - 72.5) < 2.5
    z = float(scene.volume.main_depth[int(cy), int(cx)])
    scale = 1 - z / default_camera_z()
    world = (focus[0] * scale, focus[1] * scale, z, 1)
    for pose in path.poses:
        px, py, pz, _ = look_at(pose.eye, pose.target, pose.up) @ world
        np.testing.assert_allclose(np.array([px, py]) * default_camera_z(pose.fov_y_deg) / -pz, focus, atol=1e-6)


@pytest.mark.parametrize("engine", ["hd_cloud", "volume_r5"])
def test_saved_full_turn_dispatches_by_scene_engine(tmp_path, engine):
    photo = tmp_path / "m33.jpg"
    Image.new("RGB", (144, 96), (18, 20, 22)).save(photo)
    scene = pipeline.prepare_volume_scene(pipeline.VolumeSceneConfig(
        photo, engine=engine, grid_long_edge=48, depth_slices=12, use_gaia=False,
    ))
    cfg = pipeline.CameraExportConfig(camera_mode="turntable", orbit_deg=360, duration_sec=5,
                                      focus_xy=(-0.24, -0.29), output_width=144)
    path, _ = pipeline.build_camera_path_for_scene(scene, cfg)
    assert path.poses[0] == path.poses[-1]
    if engine == "volume_r5":
        assert min(p.eye[2] for p in path.poses) < 0
    else:
        assert min(p.eye[2] for p in path.poses) > scene.volume.bounds_max[2]
        assert all(pose_stays_within_frustum(p, scene.aspect, scene.volume.bounds_min,
                                             scene.volume.bounds_max, 0.02,
                                             ray_aligned_home_z=default_camera_z()) for p in path.poses)
        assert min(p.eye[0] for p in path.poses) < -0.2 < 0.2 < max(p.eye[0] for p in path.poses)


def test_workbench_target_default_and_engine_specific_orbit(tmp_path, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import QEventLoop, QTimer
    from PySide6.QtWidgets import QApplication
    from deepspace3d.ui.workbench import DeepSpaceWorkbench

    photo = Path(r"E:\photo_out\0-深空天体\m33.jpg")
    if not photo.is_file():
        photo = tmp_path / "m33.jpg"
        Image.new("RGB", (144, 96), (18, 20, 22)).save(photo)
    app = QApplication.instance() or QApplication([])
    window = DeepSpaceWorkbench()
    try:
        assert window.target_type.currentText() == "自动识别"
        assert window.preset_combo.currentText() == "当前天体默认"
        window._load_source(photo)
        loop = QEventLoop()
        timeout = QTimer()
        timeout.setSingleShot(True)
        timeout.timeout.connect(loop.quit)
        window._job.finished.connect(loop.quit)
        timeout.start(20_000)
        loop.exec()
        assert window.sample_path == photo and window.target_type.currentData() == "auto"
        assert window.target_type.currentText() == "自动识别（星系）"
        assert window.preset_combo.currentText() == "星系默认"
        assert window.preset_combo.currentData() == "target_default"
        window.depth_range.setValue(88)
        window.apply_preset_button.click()
        assert (window.depth_range.value(), window.cloud_thickness.value()) == (95, 20)

        window.camera_mode.setCurrentIndex(window.camera_mode.findData("turntable"))
        assert window.camera_mode.currentText() == "孤立天体弧绕 (turntable)"
        assert (window.orbit.minimum(), window.orbit.maximum(), window._camera_config().orbit_deg) == (4, 28, 22)
        window.orbit.setValue(17)
        window.engine.setCurrentIndex(window.engine.findData("volume_r5"))
        assert window.orbit.value() == 360
        window.engine.setCurrentIndex(window.engine.findData("hd_cloud"))
        assert window.orbit.value() == 17

        window.preset_combo.setCurrentIndex(window.preset_combo.findData("emission_wide"))
        window.target_type.setCurrentIndex(window.target_type.findData("reflection"))
        assert window.preset_combo.currentText() == "反射星云默认"
        assert window.camera_mode.currentData() == "breathe"
    finally:
        if window._job is not None:
            window._job.wait()
        app.processEvents()
        window.close()
