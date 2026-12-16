"""Studio handoff, GPU reuse and recorded shots, using isolated source files."""

from contextlib import contextmanager
from dataclasses import replace
from threading import Event, get_ident

import numpy as np
from PIL import Image
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QMessageBox
import pytest

from deepskycraft import pipeline as p
from deepskycraft.camera_track import ViewKey, compile_track, key_frames
from deepskycraft.contracts import default_camera_z
from deepskycraft.preview_session import PreviewSession
from deepskycraft.project_io import ProjectState, load_project, save_project
from deepskycraft.ui import workbench as ui, workflow


@pytest.fixture
def photo(tmp_path):
    path = tmp_path / "M45.png"
    Image.new("RGB", (120, 80), "#384585").save(path)
    return path


@pytest.fixture
def studio(tmp_path, photo):
    app = QApplication.instance() or QApplication([])
    w = ui.DeepSkyCraftWorkbench(cache_root=tmp_path / "local")
    w.show()
    w._source_loaded(photo, w._read_source_preview(photo)[0])
    w.use_gaia.setChecked(False)
    app.processEvents()
    yield w
    w.close()
    app.processEvents()


def finish(w):
    assert w._job.wait(5000)
    QApplication.processEvents()
    assert not w._job


def test_handoff_and_unsaved(studio, monkeypatch, tmp_path):
    w = studio
    dest = tmp_path / "移动.dscraft"
    monkeypatch.setattr(ui.QFileDialog, "getSaveFileName", lambda *_: (str(dest), ""))
    assert w._save_project()
    assert not w._is_dirty()
    w._record_edit()
    w.temperature.setValue(16)
    w._record_edit()
    w._autosave()
    assert w._is_dirty()
    monkeypatch.setattr(workflow, "ask_unsaved", lambda *_: QMessageBox.StandardButton.Cancel)
    assert not w.close() and not w._closing
    w._clear_source()
    w._load_source(tmp_path / "another.png")
    assert w.sample_path.name == "M45.png" and not w._job
    w._history_move(-1)
    assert not w._is_dirty()
    w._history_move(1)
    monkeypatch.setattr(workflow, "ask_unsaved", lambda *_: QMessageBox.StandardButton.Save)
    monkeypatch.setattr(ui.QFileDialog, "getSaveFileName", lambda *_: ("", ""))
    assert not w._confirm_replace()
    monkeypatch.setattr(ui.QFileDialog, "getSaveFileName", lambda *_: (str(dest), ""))
    assert w._confirm_replace() and not w._is_dirty()
    assert load_project(dest).camera_config.post_process.temperature == .16
    assert dest in workflow.read_recent(w._recent_path)
    second = ui.DeepSkyCraftWorkbench(cache_root=w._cache_root)
    assert dest in second._recent
    second._forget_recent(dest)
    assert not workflow.read_recent(second._recent_path)
    assert dest.is_file()
    second.close()


def test_missing_siblings_and_cancel(studio, monkeypatch, tmp_path, photo):
    lost = tmp_path / "old"
    depth = tmp_path / "depth.png"
    Image.new("L", (120, 80), 127).save(depth)
    scene = p.VolumeSceneConfig(lost / photo.name, depth_map_path=lost / depth.name, use_gaia=False)
    project = save_project(tmp_path / "relink", ProjectState(scene, p.CameraExportConfig()))
    old = project.read_bytes()
    w = studio
    monkeypatch.setattr(w, "_locate_asset", lambda *_: None)
    w._open_project_path(project)
    assert w._project_path is None and w.sample_path == photo
    calls = []
    monkeypatch.setattr(w, "_locate_asset", lambda *a: calls.append(a) or photo)
    w._open_project_path(project)
    finish(w)
    assert len(calls) == 1 and w._scene_config().depth_map_path == depth
    assert w._is_dirty() and project.read_bytes() == old


def test_progress_is_bound_to_configuration(studio):
    w = studio
    scene = p.prepare_volume_scene(w._scene_config())
    w._scene_built(w._scene_config(), scene)
    w._sync_actions()
    w._advance_step()
    w._advance_step()
    w._advance_step()
    assert w.control_tabs.currentIndex() == 3
    w._export_ready({"video_path": "ok.mp4"})
    assert all(not b.pixmap().isNull() for b in w.step_numbers)
    w.temperature.setValue(20)
    w._record_edit()
    assert [b.text() for b in w.step_numbers] == ["", "", "03", "04"]
    w.dolly.setValue(33)
    w._record_edit()
    assert w.step_numbers[1].text() == "02"
    w.depth_range.setValue(103)
    assert w.step_numbers[0].text() == "01"


def test_session_reuses_upload_and_expires_frames():
    thread, events = get_ident(), []
    pool = PreviewSession(max_bytes=12)
    scene = object()

    @contextmanager
    def upload():
        events.append(("upload", get_ident()))
        yield ()
        events.append(("close", get_ident()))
        closed.set()

    def draw():
        events.append(("draw", get_ident()))
        return np.zeros((2, 2, 3), np.uint8), None, None

    closed = Event()
    for key in [0, 0, 1, 0]:
        pool.sample(scene, 2, key, upload, draw, None)
    pool.release()
    assert closed.wait(5)
    assert [e for e, _ in events] == ["upload", "draw", "draw", "draw", "close"]
    assert len({t for _, t in events}) == 1 and events[0][1] != thread


@pytest.mark.parametrize("aspect", [1.5, 16/9, 9/16])
def test_track_timing_orientation_and_limits(photo, tmp_path, aspect):
    cfg = p.VolumeSceneConfig(photo, use_gaia=False)
    scene = p.prepare_volume_scene(cfg)
    z = default_camera_z(scene.volume.fov_y_deg)
    keys = (ViewKey((0., 0., z), seconds=1, hold=.2, roll=3, push=.15),
            ViewKey((.1, .05, z-.6), yaw=-2, hold=.3, seconds=.5, curve="linear"),
            ViewKey((0., .08, z-.8), pitch=-2, hold=.5))
    camera = p.CameraExportConfig(view_keys=keys, fps=20)
    assert camera.duration_sec == 2.5 and key_frames(keys, 20) == (0, 24, 40)
    file = save_project(tmp_path / "keys", ProjectState(cfg, camera))
    assert load_project(file).camera_config == camera
    path = compile_track(keys, 20, scene.volume, aspect)
    assert path.num_frames == 50
    poses = path.poses
    assert poses[:5] == [poses[0]] * 5 and poses[24:31] == [poses[24]] * 7
    assert poses[40:] == [poses[-1]] * 10
    assert poses[24].eye == pytest.approx(keys[1].eye)
    assert poses[14].up[0] < 0 and poses[14].eye[2] < z - .3
    assert len({v.fov_y_deg for v in poses}) == 1
    with pytest.raises(ValueError, match="机位"):
        compile_track((keys[0], ViewKey((10., 1., z))), 20, scene.volume, aspect)


def test_keyboard_track_and_history(studio, tmp_path):
    w = studio
    w._scene_built(w._scene_config(), p.prepare_volume_scene(w._scene_config()))
    w._show_step(1)
    w._sync_actions()
    w._select_camera_mode("elliptical")
    w._set_duration(6)
    w.explore_button.click()
    for i in range(3):
        w._explore_camera.step(.3, {"W"})
        QTest.keyClick(w.preview, Qt.Key.Key_K)
    w.explore_exit_button.click()
    assert w.track.enabled_track and len(w.track.keys) == 3
    assert w.timeline.maximum() == 119
    w.track.retime(1, 39)
    assert w.timeline.markers == (0, 39, 119)
    w.track.positions.setCurrentIndex(0)
    w.track.values["roll"].setValue(4)
    w.track.values["hold"].setValue(.5)
    assert w.timeline.maximum() == 134
    state = w._project_state()
    w.track.remove()
    assert len(w.track.keys) == 2
    w._history_move(-1)
    assert w._camera_config() == state.camera_config
    cam = state.camera_config
    path, _ = p.build_camera_path_for_scene(w.scene, cam)
    assert path.num_frames == 135
    assert not w.web_export_button.isEnabled()
    w._restore_camera_settings(cam)
    w.track.active.setChecked(False)
    assert w._camera_config().duration_sec == 6
    assert not w._camera_config().authored and not w.timeline.markers
    w._clear_source()
    assert not w.track.keys


def test_authored_preview_hits_short_segment_and_dwell():
    keys = [ViewKey((0., 0., 2.), seconds=.25), ViewKey((.1, 0., 1.), seconds=.25, hold=.1)]
    keys.extend([ViewKey((0., 0., 2.), seconds=30.)] * 9)
    camera = p.CameraExportConfig(view_keys=tuple(keys), fps=30)
    indices = p.preview_indices(camera, 360)
    assert len(indices) == len(set(indices)) == 360
    assert {0, 8, 11, 18, round(camera.duration_sec*30)-1} <= set(indices)
    assert np.all(np.diff(indices) > 0)


def test_progressive_first_sample_and_pairs(monkeypatch, photo):
    scene = p.prepare_volume_scene(p.VolumeSceneConfig(photo, use_gaia=False))
    camera = p.CameraExportConfig("elliptical", fps=24, duration_sec=1)
    seen = []
    frames, fps = p.render_preview_sequence(
        scene, camera, preview_width=96, max_frames=12, sources=(pairs := p.PreviewSources()),
        start_fraction=.8, on_sample=lambda i, n, f: seen.append((i, f)))
    assert seen[0][0] == 9 and fps == 12
    assert all(frames[i] is f for i, f in seen)
    assert len(pairs.before) == len(pairs.focus_uv) == 12
    assert all(np.array_equal(frames[i], pairs.before[i]) for i in range(12))


def test_retake_cloud_key_keeps_its_place(studio):
    w = studio
    w._scene_built(w._scene_config(), p.prepare_volume_scene(w._scene_config()))
    w._show_step(1)
    w._select_camera_mode("cloud_drift")
    w._sync_actions()
    first = ViewKey((0., 0., 1.9), hold=.2)
    last = ViewKey((0., 0., 1.8))
    w.track.set_keys((first, last), 30)
    w._sync_track()
    w._edit_key(0)
    finish(w)
    assert w._explore_camera.eye == first.eye
    w._explore_camera.step(.1, {"W"})
    w._record_key()
    assert len(w.track.keys) == 2 and w.track.keys[1] == last
    assert w.track.keys[0].eye != first.eye and w.track.keys[0].hold == first.hold
    w.explore_exit_button.click()


def test_recover_missing_source_and_dotted_sample_folder(tmp_path):
    from deepskycraft.project_io import autosave_path, recovery_path
    lost = tmp_path / "old" / "M45.v2"
    new = tmp_path / "moved" / lost.name
    new.mkdir(parents=True)
    state = ProjectState(p.VolumeSceneConfig(lost), p.CameraExportConfig())
    saved = save_project(autosave_path(tmp_path), state)
    assert recovery_path(tmp_path) == saved
    original = saved.read_bytes()
    actual = workflow.relink(load_project(saved), lambda title, old, directory: new if directory else None)
    assert actual.scene_config.sample_path == new and saved.read_bytes() == original


def test_pass_through_velocity_hold_heading_and_roundtrip(tmp_path, photo):
    from deepskycraft.camera_track import _sample
    keys = (ViewKey((0., 0., 2.3), yaw=175, seconds=1, curve="pass"),
            ViewKey((.12, .04, 1.9), yaw=-179, seconds=2, curve="pass"),
            ViewKey((.3, .15, 1.7), yaw=-170, hold=.2))
    cam = p.CameraExportConfig(view_keys=keys)
    state = ProjectState(p.VolumeSceneConfig(photo), cam)
    assert load_project(save_project(tmp_path / "through", state)) == state
    views = _sample(keys, 30, 45.)[::2]
    xyz = np.array([v.eye for v in views])
    assert np.all(np.diff(xyz[:, 0]) >= -1e-9)
    assert min(v.target[2]-v.eye[2] for v in views) > 2
    assert xyz[30] == pytest.approx(keys[1].eye)
    assert xyz[31, 0] - xyz[30, 0] > .002
    assert np.linalg.norm(xyz[31] - 2*xyz[30] + xyz[29]) < .0015
    pause = _sample((keys[0], replace(keys[1], hold=.3), keys[2]), 30, 45.)[::2]
    assert pause[30:40] == [pause[30]] * 10


def test_exact_authored_frame_and_dense_marker_selection(studio):
    from PySide6.QtCore import QPoint
    from deepskycraft.ui.studio_widgets import Filmstrip
    keys = (ViewKey((0., 0., 2.3), seconds=8), ViewKey((.1, 0., 2.)), ViewKey((.2, 0., 1.8)))
    cam = p.CameraExportConfig(view_keys=keys)
    cache = ui._LivePreview(None, cam, [None]*240, 24)
    assert cache.timeline_tick(cache.slot(8.), 299) == 240
    bar = Filmstrip()
    bar.resize(900, 70)
    bar.setMaximum(1807)
    bar.markers = (0, 8, 908, 1807)
    selected = []
    bar.selected.connect(selected.append)
    QTest.mouseClick(bar, Qt.MouseButton.LeftButton, pos=QPoint(9, 29))
    assert selected == [1]


def test_release_failure_does_not_strand_next_preview():
    session = PreviewSession()
    closing, finish_close = Event(), Event()

    @contextmanager
    def broken():
        yield ()
        closing.set()
        finish_close.wait(2)
        raise RuntimeError("release failed")

    @contextmanager
    def ok():
        yield ()

    def draw():
        return np.ones((1, 1), dtype=np.uint8), None, None

    session.sample(1, 0, 0, broken, draw, None)
    session.release()
    assert closing.wait(2)
    finish_close.set()
    from threading import Timer
    abort = Event()
    timer = Timer(3, abort.set)
    timer.start()
    try:
        assert session.sample(2, 0, 0, ok, draw, abort)[0][0, 0] == 1
    finally:
        timer.cancel()
        session.release()


def test_explore_drops_obsolete_requests_and_closes_on_own_thread():
    from deepskycraft.preview_session import ExploreSession
    entered, waiting, done, closed = Event(), Event(), Event(), Event()
    calls, workers = [], []

    @contextmanager
    def upload(cancel):
        workers.append(get_ident())
        yield ()
        workers.append(get_ident())
        closed.set()

    def draw(pose, size):
        workers.append(get_ident())
        entered.set()
        waiting.wait(3)
        return pose

    def result(session, pose, frame):
        calls.append((pose, frame))
        if pose == 20:
            done.set()

    flight = ExploreSession(upload, draw, result)
    try:
        flight.request(0, None)
        assert entered.wait(3)
        for i in range(1, 21):
            flight.request(i, None)
        waiting.set()
        assert done.wait(3)
    finally:
        waiting.set()
        flight.close()
    assert closed.wait(3)
    assert calls == [(0, 0), (20, 20)]
    assert len(set(workers)) == 1 and workers[0] != get_ident()


def test_scene_build_does_not_rescale_saved_focus(studio):
    w = studio
    w._manual_focus = (.27, .105)
    w._set_focus_points(((.15, .16), (.3, .2)))
    saved = w._saved_project = w._project_state()
    scene = p.prepare_volume_scene(saved.scene_config)
    w._input_aspect = scene.aspect * 1.0005
    w._scene_built(saved.scene_config, scene)
    assert w._project_state() == saved
    assert not w._is_dirty()
    w._show_step(1)
    w.timeline.setValue(45)
    assert w.route_plot.seconds * w.route_plot.fraction == pytest.approx(45 / w._fps)
