"""Native studio interactions. No writes to the desktop session or source media."""

from threading import Event
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from PIL import Image
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from deepskycraft.ui import workbench as ui
from deepskycraft.ui.startup import ICON, INTRO, Opening
from deepskycraft.ui.studio_widgets import RoutePlot


@pytest.fixture
def studio(monkeypatch, tmp_path):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])
    w = ui.DeepSkyCraftWorkbench(cache_root=tmp_path / "recovery", preset_path=tmp_path / "presets.json")
    w.show()
    app.processEvents()
    try:
        yield w
    finally:
        w.close()
        app.processEvents()


def load_photo(w, tmp_path):
    photo = tmp_path / "M45.png"
    rgb = np.full((120, 180, 3), (42, 70, 120), dtype=np.uint8)
    Image.fromarray(rgb).save(photo)
    w._source_loaded(photo, rgb)
    return rgb


def test_opening_and_home(studio, tmp_path):
    w = studio
    assert ICON.is_file() and not w.windowIcon().pixmap(64).isNull()
    cap = cv2.VideoCapture(str(INTRO))
    try:
        assert cap.get(cv2.CAP_PROP_FRAME_COUNT) / cap.get(cv2.CAP_PROP_FPS) == pytest.approx(1.8)
    finally:
        cap.release()
    w._show_home()
    intro = w.opening
    intro.start()
    assert intro.isVisible() and not intro.pixmap().isNull() and not intro.isWindow()
    assert intro.window() is w and w.new_card.isVisible() and w.open_card.isVisible()
    assert w.windowFlags() & Qt.WindowType.FramelessWindowHint
    assert intro.capture is not None
    assert intro.mark.isVisible() and intro.mark.window() is w
    assert intro.mark.geometry() == intro.geometry()
    assert intro.content.graphicsEffect().opacity() == 0
    QTest.keyClick(intro, Qt.Key.Key_Escape)
    QApplication.processEvents()
    assert w.isVisible() and w.home.isVisible()
    assert w.new_card.height() >= 130 and w.open_card.height() >= 130
    assert intro.capture is None and not intro.pixmap().isNull()
    assert intro.mark.isHidden() and intro.content.graphicsEffect() is None
    fallback = Opening(w.home, tmp_path / "missing.mp4")
    fallback.start()
    assert fallback.capture is None and not fallback.pixmap().isNull() and w.isVisible()
    intro.start()
    assert not w.return_button.isVisible() and w.home_hint.isVisible()
    w.enter_action.trigger()
    assert w.editor.isVisible() and intro.capture is None
    load_photo(w, tmp_path)
    w._show_step(1)
    w.orbit.setValue(27)
    w.home_button.click()
    assert w.home.isVisible()
    assert w.return_button.isVisible() and w.home_hint.isHidden()
    w.return_button.click()
    assert w.orbit.value() == 27 and w.control_tabs.currentIndex() == 1


def test_home_return_motion_and_secondary_actions(studio, monkeypatch, tmp_path):
    from deepskycraft.ui import startup

    w = studio
    w._show_home()
    intro = w.opening
    clock = [0.]
    monkeypatch.setattr(startup, "monotonic", lambda: clock[0])
    intro.start()
    w.resize(1200, 800)
    QApplication.processEvents()
    assert intro.mark.geometry() == intro.geometry()
    clock[0] = intro.EXPAND / 2
    intro._tick()
    assert intro.width() < intro.mark.width() < min(w.home.width(), w.home.height()) / 2
    assert intro.geometry().center().y() < intro.mark.geometry().center().y() < w.home.rect().center().y()
    assert intro.frame_index > 0 and intro.content.graphicsEffect().opacity() == 0
    w.resize(1024, 660)
    QApplication.processEvents()
    clock[0] = intro.EXPAND
    intro._tick()
    centered = intro.mark.geometry()
    assert centered.width() == round(.50 * min(w.home.width(), w.home.height()))
    clock[0] = intro.PLAY - .05
    intro._tick()
    anchor = intro.geometry()
    assert intro.mark.geometry() == centered
    assert centered.center() == w.home.rect().center()
    clock[0] = intro.PLAY + intro.RETURN / 2
    intro._tick()
    assert anchor.width() < intro.mark.width() < centered.width()
    assert anchor.center().y() < intro.mark.geometry().center().y() < centered.center().y()
    clock[0] = intro.PLAY + intro.RETURN - .001
    intro._tick()
    assert intro.mark.geometry() == anchor
    assert intro.content.graphicsEffect().opacity() > .99
    clock[0] = intro.PLAY + intro.RETURN + .01
    intro._tick()
    assert intro.geometry() == anchor and intro.mark.isHidden()
    assert not intro.timer.isActive() and intro.content.graphicsEffect() is None
    intro.start()
    QTest.mouseClick(intro.mark, Qt.MouseButton.LeftButton)
    assert intro.capture is None and not intro.mark.isVisible()
    menu = w.home_more.menu()
    assert [a.text() for a in menu.actions() if a.isVisible()] == [
        "选择样本目录…", "多通道合成…", "进入工作台"]
    project = tmp_path / "A&B.dscraft"
    w._recent[project] = (w.windowIcon().pixmap(32), "test", "test")
    w._display_recents()
    assert w.recent_menu.menuAction().isVisible()
    resumed = []
    monkeypatch.setattr(w, "_resume_project", resumed.append)
    w.recent_menu.actions()[0].trigger()
    assert resumed == [project]
    w._forget_recent(project)
    assert not w.recent_menu.menuAction().isVisible()


def test_edit_history_focus_and_zoom(studio, tmp_path):
    w = studio
    load_photo(w, tmp_path)
    w._show_step(1)
    w._select_camera_mode("cloud_immersion")
    w.duration_options.group.button(1).click()
    w.orbit_value.selectAll()
    QTest.keyClicks(w.orbit_value, "29")
    QTest.keyClick(w.orbit_value, Qt.Key.Key_Return)
    w.dolly_value.selectAll()
    QTest.keyClicks(w.dolly_value, "64")
    QTest.keyClick(w.dolly_value, Qt.Key.Key_Return)
    assert w._camera_config().dolly_fraction == .64 and w.dolly_value.text() == "64%"
    w.dolly_value.selectAll()
    QTest.keyClicks(w.dolly_value, "200")
    QTest.keyClick(w.dolly_value, Qt.Key.Key_Return)
    assert w._camera_config().dolly_fraction == .64 and w.dolly_value.text() == "64%"
    w._record_edit()
    config = w._camera_config()
    assert config.duration_sec == 8 and config.orbit_deg == 29
    w._show_step(0)
    w.depth_range.setValue(55)
    w.reset_section.click()
    assert w._camera_config() == config
    w._show_step(2)
    w.exposure.setValue(128)
    w._record_edit()
    w.undo_button.click()
    assert w.exposure.value() == 100 and w._camera_config() == config
    w.redo_button.click()
    assert w.exposure.value() == 128
    QApplication.processEvents()
    before = w.preview.image_rect()
    w.grade_zoom.click()
    assert w.preview.image_rect().width() == pytest.approx(before.width() * 2)
    w.full_button.click()
    assert not w.drawer.isVisible() and not w.rail.isVisible()
    QTest.keyClick(w, Qt.Key.Key_Escape)
    assert w.drawer.isVisible()
    w._show_step(3)
    assert w.specs["时长"].text() == "8 秒 · 240 帧"
    w.export_modes.group.button(1).click()
    assert not w.web_export_button.isEnabled() and "只支持视频" in w.web_message.text()
    w.export_modes.group.button(2).click()
    assert w.batch_list.isVisible() and not w.build_footer.isVisible()


def test_grading_scoped_to_step_and_same_frame(studio, tmp_path):
    w = studio
    load_photo(w, tmp_path)
    w._show_step(1)
    assert w.motion_views.isVisible() and len(w.motion_views.group.buttons()) == 2
    QTest.keyClick(w, Qt.Key.Key_C)
    assert w.preview.comparison is None and not w.compare_button.isVisible()
    camera = w._camera_config()
    w._show_step(2)
    assert w.grade_views.isVisible() and not w.explore_button.isVisible()
    assert not w.motion_views.isVisible() and w.grade_note.isVisible()
    left = w.preview.comparison.toImage()
    w.exposure.setValue(142)
    assert w.preview.comparison.toImage() == left
    assert w.preview._image.toImage().pixelColor(30, 40) != left.pixelColor(30, 40)
    QTest.mouseClick(w.preview, Qt.MouseButton.LeftButton, pos=w.preview.image_rect().center().toPoint() + QPoint(75, 0))
    assert .5 < w.preview.split < 1 and w._manual_focus is None
    QTest.keyClick(w, Qt.Key.Key_C)
    assert w.preview.comparison is None and not w.grade_note.isVisible()
    QTest.mouseClick(w.preview, Qt.MouseButton.LeftButton, pos=w.preview.image_rect().center().toPoint())
    assert w._camera_config().focus_xy == camera.focus_xy
    w.compare_button.click()
    w._show_step(3)
    assert w.preview.comparison is None and not w.grade_views.isVisible() and not w.motion_views.isVisible()
    QTest.keyClick(w, Qt.Key.Key_C)
    assert w.preview.comparison is None


def test_playback_grades_without_rerender_or_time_reset(studio, tmp_path):
    w = studio
    rgb = load_photo(w, tmp_path)
    w._show_step(2)
    w._detail_timer.stop()
    sources = ui.PreviewSources([rgb] * 3, [(0.4, 0.5)] * 3)
    cache = ui._LivePreview(None, w._live_camera_config(), [rgb] * 3, 1., sources)
    w._play_live_preview(cache)
    left = w.preview.comparison.toImage()
    for slider, value in [(w.exposure, 135), (w.contrast, 112), (w.saturation, 78),
                          (w.temperature, -37), (w.dof_strength, 52)]:
        w.speed.setCurrentIndex(w.speed.findData(.5))
        start = w._live_started
        slider.setValue(value)
        assert w._playing is cache and w._live_started == start and w._live_timer.isActive()
        assert w.preview.comparison.toImage() == left
    assert w.preview._image.toImage() != left and w.preview.isEnabled()
    w.grade_views.group.button(0).click()
    assert w._playing is cache and w.preview.comparison is None
    w.compare_button.click()
    assert w.preview.comparison.toImage() == left
    w.play_preview_button.click()
    assert w._playing is None and w.preview.comparison is not None


def test_progress_card_cancel_and_layout(studio, tmp_path, monkeypatch):
    w = studio
    load_photo(w, tmp_path)
    QApplication.processEvents()
    initial = w.preview.geometry()
    release = Event()

    def prepare(cfg, progress, cancel):
        progress(2, 4, "separate")
        release.wait(4)

    monkeypatch.setattr(w, "_prepare_scene", prepare)
    w.build_button.click()
    job = w._job
    try:
        QTest.qWait(280)
        card = w.progress_card
        assert card.isVisible() and not card.isWindow()
        assert card.bar.value() == 2 and "50%" in card.elapsed.text()
        assert "分离" in card.phase.text() and w.preview.geometry() == initial
        center = card.rect().center()
        pos = card.pos()
        QTest.mousePress(card, Qt.MouseButton.LeftButton, pos=center)
        QTest.mouseMove(card, center + QPoint(50, 30))
        QTest.mouseRelease(card, Qt.MouseButton.LeftButton, pos=center)
        assert card.pos() != pos and w.screens.rect().contains(card.geometry())
        card.stop.click()
        assert job.cancel.is_set() and w._job is None and not card.isVisible()
        assert w.build_button.isEnabled()
    finally:
        release.set()
        assert job.wait(5000)
        QApplication.processEvents()


def test_canvas_caption_does_not_change_geometry(studio):
    w = studio
    w._show_step(1)
    for size in ((1400, 860), (1160, 720)):
        w.resize(*size)
        QApplication.processEvents()
        rect = w.preview.geometry()
        w.view_legend.setText("绿点 起点 · 橙环 终点 · 箭头 行进方向 · 十字 焦点")
        w.view_legend.show()
        QApplication.processEvents()
        assert w.preview.geometry() == rect
        assert w.view_legend.parentWidget() is w.preview
        assert w.preview.rect().contains(w.view_legend.geometry())
        w.view_legend.hide()


def test_window_actions_and_home_caption(studio):
    w = studio
    for page in (w.home, w.editor):
        (w._show_home if page is w.home else w._show_editor)()
        QApplication.processEvents()
        button = next(b for b in w._maximize_buttons if b.isVisible())
        assert button.window() is w and button.toolTip() == "最大化"
        button.click()
        QApplication.processEvents()
        assert w.isMaximized() and button.toolTip() == "还原"
        assert all(edge.isHidden() for edge in w._edges)
        button.click()
        QApplication.processEvents()
        assert not w.isMaximized() and all(edge.isVisible() for edge in w._edges)


def test_open_old_save_new_and_drag_both(studio, tmp_path, monkeypatch):
    from PySide6.QtCore import QMimeData, QUrl
    from deepskycraft.project_io import atomic_write_json, load_project

    w = studio
    load_photo(w, tmp_path)
    old = tmp_path / "M45.原版.ds3d.json"
    atomic_write_json(old, {"version": 1, "scene_config": {"sample_path": str(w.sample_path)},
                            "camera_config": {"duration_sec": 8}})
    before = old.read_bytes()
    w._open_project_path(old)
    assert w._job.wait(5000)
    QApplication.processEvents()
    assert w._project_path == old
    path = tmp_path / "M45.原版.dscraft"
    dialogs = []

    def save_dialog(parent, title, suggested, filters):
        dialogs.append((suggested, filters))
        return str(old), ""

    monkeypatch.setattr(ui.QFileDialog, "getSaveFileName", save_dialog)
    w.save_project_button.click()
    assert dialogs[0][0] == str(path) and ".json" not in dialogs[0][1]
    assert old.read_bytes() == before and w._project_path == path
    assert load_project(path).camera_config == w._camera_config()
    for file in (path, old):
        data = QMimeData()
        data.setUrls([QUrl.fromLocalFile(str(file))])
        assert w._drop_path(data) == file
    w._add_batch_projects([old, path, old])
    assert w.batch_list.count() == 2


@pytest.mark.parametrize("stage", ["cavity", "single"])
def test_switch_to_grading_during_render(studio, tmp_path, monkeypatch, stage):
    w = studio
    rgb = load_photo(w, tmp_path)
    w.use_gaia.setChecked(False)
    cfg = w._scene_config()
    scene = ui.prepare_volume_scene(cfg)
    w._scene_built(cfg, scene)
    w._sync_actions()
    release = Event()

    def update(*args, **kwargs):
        release.wait(3)
        return scene

    def render(*args, sources=None, **kwargs):
        if sources is not None:
            sources.before.append(rgb)
            sources.focus_uv.append((.5, .5))
        else:
            release.wait(3)
        return rgb + 8, None

    monkeypatch.setattr(ui, "apply_local_edits_to_scene", update)
    monkeypatch.setattr(ui, "_render_preview_with_pose", render)
    if stage == "cavity":
        w._select_view("depth")
        w.cavity_mode.setChecked(True)
    else:
        w._show_step(1)
        w._request_preview()
    job = w._job
    try:
        assert job is not None
        w._show_step(2)
        w._detail_timer.stop()
        w._refresh_detail_preview()
        assert w._detail_job is None
    finally:
        release.set()
    assert job.wait(5000)
    QApplication.processEvents()
    assert w.view_selector.currentData() == "preview"
    assert w._detail_timer.isActive()
    w._detail_timer.stop()
    w._refresh_detail_preview()
    assert w._detail_job.wait(5000)
    QApplication.processEvents()
    assert w._grade_sources and w.preview.comparison is not None
    assert w.preview._image.toImage() != w.preview.comparison.toImage()
    w._show_step(0)
    w.depth_range.setValue(w.depth_range.value() - 1)
    assert w.build_button.isVisible() and not w.next_step.isVisible()
    w._show_step(3)
    assert w.next_step.isVisible() and not w.export_button.isEnabled()
    w.next_step.click()
    assert w.control_tabs.currentIndex() == 0


def test_repeat_grade_navigation_during_playback_preparation(studio, tmp_path, monkeypatch):
    w = studio
    load_photo(w, tmp_path)
    w._show_step(2)
    release = Event()
    monkeypatch.setattr(w, "_prepare_scene", lambda *args: release.wait(3))
    monkeypatch.setattr(ui, "render_preview_sequence", lambda *args, **kwargs: ([], 0.))
    w.play_preview_button.click()
    job = w._job
    try:
        w.step_buttons.button(2).click()
        assert job and w._job is job and not job.cancel.is_set()
        w.progress_card.stop.click()
        assert w._job is None and job.cancel.is_set()
    finally:
        release.set()
        assert job.wait(5000)
        QApplication.processEvents()


def test_route_and_filmstrip_seek(studio):
    w = studio
    plot = RoutePlot()
    plot.resize(280, 126)
    plot.set_path(SimpleNamespace(poses=[SimpleNamespace(eye=(x, 0, z)) for x, z in ((0, 2), (1, 1), (0, 2))]))
    seek = []
    plot.seek.connect(seek.append)
    for _, box, _ in plot._ends(plot._pixels()):
        QTest.mouseClick(plot, Qt.MouseButton.LeftButton, pos=box.center().toPoint())
    assert seek == [0., 1.]
    w._show_step(1)
    QApplication.processEvents()
    w.timeline.setEnabled(True)
    QTest.mouseClick(w.timeline, Qt.MouseButton.LeftButton, pos=QPoint(w.timeline.width() // 2, 30))
    assert w._timeline_fraction() == pytest.approx(.5, abs=.01)
    w.timeline.setEnabled(False)
