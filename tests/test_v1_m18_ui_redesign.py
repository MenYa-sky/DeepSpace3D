"""Offscreen checks of the four-step workbench with the real NGC 7000 sample."""

from pathlib import Path
import sys

import pytest
from PySide6.QtCore import QEventLoop, QPoint, QTimer
from PySide6.QtGui import QTextLayout
from PySide6.QtTest import QSignalSpy
from PySide6.QtWidgets import QApplication, QFileDialog, QLabel, QScrollArea

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from deepskycraft.ui.workbench import DeepSkyCraftWorkbench

SAMPLE = ROOT / "datasets/samples/ngc7000"


@pytest.fixture
def window(tmp_path, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])
    window = DeepSkyCraftWorkbench(cache_root=tmp_path)
    window.show()
    app.processEvents()
    try:
        yield window
    finally:
        window.close()
        app.processEvents()


@pytest.mark.parametrize("width,height", [(1400, 860), (1280, 760), (1160, 720)])
def test_drawer_navigation_and_pinned_build(window, width, height):
    window.resize(width, height)
    assert "DeepSkyCraft" in window.windowTitle()
    assert window.findChild(QLabel, "wordmark").text() == "DeepSkyCraft"
    for step, title in enumerate(("素材与重建", "运镜设计", "调色与细节", "检查与导出")):
        window.step_buttons.button(step).click()
        if step == 1:
            window.aspect_preset.setCurrentIndex(window.aspect_preset.findData("custom"))
            window.camera_mode.setCurrentIndex(window.camera_mode.findData("multi_focus"))
        QApplication.processEvents()
        # QScrollArea queues a second layout after its vertical scrollbar changes.
        QApplication.processEvents()
        assert window.step_title.text() == title
        assert window.control_tabs.currentIndex() == step
        assert window.build_button.isVisible() == (step == 0)
        assert window.width() == width
        for scroll in window.findChildren(QScrollArea):
            if scroll.isVisible():
                assert not scroll.horizontalScrollBar().isVisible()
                assert scroll.widget().width() <= scroll.viewport().width()
                if step == 0:
                    pos = window.build_button.mapTo(window, QPoint())
                    scroll.verticalScrollBar().setValue(scroll.verticalScrollBar().maximum())
                    assert window.build_button.mapTo(window, QPoint()) == pos
                    assert pos.y() >= scroll.mapTo(window, scroll.rect().bottomLeft()).y()
    assert window.drawer.x() > window.workspace.x()
    assert window.timeline.height() >= 64 and window.timeline.isVisible()
    window.settings_button.click()
    QApplication.processEvents()
    assert window.settings_dialog.isVisible()
    assert window.hardware_group.isVisible() and window.cache_group.isVisible()
    window.settings_dialog.close()
    window.control_tabs.setCurrentIndex(1)
    assert window.step_buttons.checkedId() == 1


def test_toolbar_actions_and_real_workbench_captures(window, tmp_path, monkeypatch):
    assert window.open_project_button.isEnabled()
    assert not any(b.isEnabled() for b in (window.save_project_button, window.web_export_button, window.export_button))
    window._source_loaded(SAMPLE, *window._read_source_preview(SAMPLE))
    window.use_gaia.setChecked(False)  # Offline fixture, real local star extraction and reconstruction.
    window.build_button.click()
    assert window.cancel_build_button.isVisible() and not window.build_button.isVisible()
    job = window._job
    finished = QSignalSpy(job.finished)
    loop = QEventLoop()
    deadline = QTimer(window)
    deadline.setSingleShot(True)
    deadline.timeout.connect(loop.quit)
    job.finished.connect(loop.quit)
    deadline.start(120_000)
    if not finished.count():
        loop.exec()
    assert window._job is None and window.scene is not None, window.statusBar().currentMessage()
    assert window.focus_mode_button.isChecked() and window.explore_button.isEnabled()
    window.source_views.group.button(1).click()
    assert window.view_selector.currentData() == "depth"
    window.view_selector.setCurrentIndex(0)
    assert window.source_views.group.checkedId() == 0
    window.aspect_preset.setCurrentIndex(window.aspect_preset.findData("16:9"))
    assert window.preview.crop_rect() is not None
    window.safe_frame.click()
    assert window.preview.crop_rect() is None
    window.safe_frame.click()
    window.aspect_preset.setCurrentIndex(window.aspect_preset.findData("original"))
    window.camera_mode.setCurrentIndex(window.camera_mode.findData("multi_focus"))
    for x, y in ((-.71, -.39), (.10, .28), (.76, -.06)):
        window._pick_focus(x, y)
    window._set_arc_bows((.18, -.14))
    assert window.preview.multi_focus and len(window.preview.focus_points) == 3
    for step, filename in ((0, "workbench_step1_material.png"), (1, "workbench_step2_camera.png")):
        window.step_buttons.button(step).click()
        QApplication.processEvents()
        assert window.preview.image_rect().width() > 600
        title = QTextLayout(window.step_title.text(), window.step_title.font())
        title.beginLayout()
        title.createLine().setLineWidth(window.step_title.width())
        title.endLayout()
        glyphs = [glyph for run in title.glyphRuns() for glyph in run.glyphIndexes()]
        assert glyphs and all(glyphs)
        assert window.grab().save(str(tmp_path / filename))

    project = tmp_path / "capture.dscraft"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *_: (str(project), ""))
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *_: (str(project), ""))
    window.save_project_button.click()
    assert project.is_file()
    requests = []
    monkeypatch.setattr(window, "_start_job", lambda operation, receive, label, **kwargs: requests.append(label))
    window.open_project_button.click()
    window._show_step(3)
    window.export_modes.group.button(1).click()
    assert window.web_export_button.isVisible()
    window.web_export_button.click()
    window.export_modes.group.button(0).click()
    assert window.export_button.isVisible()
    window.export_button.click()
    assert requests[:2] == ["读取工程", "导出网页 3D 互动包"]
    assert requests[2].startswith("导出 MP4")
