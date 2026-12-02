"""Darkroom palette, scalable line icons and native window chrome."""

import ctypes
import os
import sys
from functools import lru_cache
from pathlib import Path
from string import Template

from PySide6.QtCore import QByteArray, QRect, Qt
from PySide6.QtGui import QFontDatabase, QIcon, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import QApplication, QComboBox, QWidget


CANVAS = "#070A0F"
PANEL = "#0C1118"
CARD = "#121822"
LINE = "#1E2736"
INPUT = "#0B1017"
HOVER_LINE = "#2A3B52"
CYAN = "#22D3EE"
TEAL = "#2DD4BF"
HOVER = "#38BDF8"
PRESSED = "#0891B2"
INK = "#041318"
GOLD = "#F5B971"
TEXT = "#E6EDF3"
MUTED = "#8B949E"
QUIET = "#5C6773"
SUCCESS = "#34D399"
WARNING = "#FBBF24"
UI_FONT = '"Microsoft YaHei UI", "Segoe UI", sans-serif'
MONO_FONT = '"Consolas", monospace'

_GLYPHS = {
    "brand": '<path d="M3 13 8 4l9 3 4 10-10 4z M8 4l3 17M3 13l14-6"/><g fill="currentColor"><circle cx="3" cy="13" r="1.5"/><circle cx="8" cy="4" r="1.8"/><circle cx="17" cy="7" r="1.5"/><circle cx="21" cy="17" r="1.7"/><circle cx="11" cy="21" r="1.5"/></g>',
    "material": '<rect x="3" y="4" width="18" height="16" rx="3"/><circle cx="8.5" cy="9" r="1.5"/><path d="m4 17 5-4 3 2 4-5 5 5"/>',
    "sculpt": '<path d="M9 13 18.2 3.8a1.8 1.8 0 0 1 2.6 2.5L12 16z M9 14c-4-1-3 5-6 6 5 1 9-1 8-5"/>',
    "camera": '<path d="M4 17C5 3 18 22 20 6m-4 0 4-1 1 4"/><circle cx="4" cy="18" r="2"/>',
    "export": '<path d="M12 15V3m-5 5 5-5 5 5M4 14v5a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-5"/>',
    "hardware": '<rect x="5" y="5" width="14" height="14" rx="3"/><rect x="9" y="9" width="6" height="6" rx="1"/><path d="M9 2v3m6-3v3M9 19v3m6-3v3M2 9h3m-3 6h3m14-6h3m-3 6h3"/>',
    "cache": '<ellipse cx="12" cy="5" rx="8" ry="3"/><path d="M4 5v13c0 4 16 4 16 0V5M4 12c0 4 16 4 16 0"/>',
    "focus": '<circle cx="12" cy="12" r="6"/><path d="M12 2v5m0 10v5M2 12h5m10 0h5"/>',
    "frame": '<path d="M3 9V5h6m6 0h6v4M3 15v4h6m6 0h6v-4"/>',
    "cube": '<path d="m12 2 9 5v10l-9 5-9-5V7z M3 7l9 5 9-5m-9 5v10"/>',
    "play": '<path fill="currentColor" d="m7 4 13 8-13 8z"/>',
    "stop": '<rect fill="currentColor" x="5" y="5" width="14" height="14" rx="2"/>',
    "explore": '<circle cx="12" cy="12" r="9"/><path d="m16 7-2.5 7-6 3 2.5-7z"/>',
    "web": '<circle cx="12" cy="12" r="9"/><ellipse cx="12" cy="12" rx="4" ry="9"/><path d="M3 12h18"/>',
    "right": '<path d="m9 5 7 7-7 7"/>',
    "down": '<path d="m5 9 7 7 7-7"/>',
}


@lru_cache(maxsize=64)
def icon(name: str, color: str = MUTED, size: int = 20) -> QIcon:
    def pixmap(stroke: str) -> QPixmap:
        svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" '
               f'stroke="{stroke}" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">'
               + _GLYPHS[name].replace("currentColor", stroke) + "</svg>")
        pm = QPixmap(size * 2, size * 2)
        pm.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pm)
        QSvgRenderer(QByteArray(svg.encode())).render(painter)
        painter.end()
        pm.setDevicePixelRatio(2)
        return pm

    result = QIcon(pixmap(color))
    result.addPixmap(pixmap(CYAN), QIcon.Mode.Normal, QIcon.State.On)
    return result


def load_offscreen_fonts() -> None:
    # Windows' offscreen platform does not enumerate DirectWrite system fonts.
    if sys.platform == "win32" and QApplication.platformName() == "offscreen":
        if "Microsoft YaHei UI" not in QFontDatabase.families():
            fonts = Path(os.environ.get("SystemRoot", "C:/Windows")) / "Fonts"
            for name in ("msyh.ttc", "msyhbd.ttc", "segoeui.ttf", "seguisb.ttf", "consola.ttf"):
                QFontDatabase.addApplicationFont(str(fonts / name))


class DarkComboBox(QComboBox):
    """Draw the dropdown affordance consistently across Windows and offscreen."""

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        painter = QPainter(self)
        indicator = QRect(self.width() - 18, (self.height() - 12) // 2, 12, 12)
        icon("down", MUTED if self.isEnabled() else QUIET, 12).paint(painter, indicator)


def dark_title_bar(window: QWidget) -> None:
    if sys.platform != "win32" or QApplication.platformName() != "windows":
        return
    try:
        hwnd = ctypes.c_void_p(int(window.winId()))
        enabled = ctypes.c_int(1)
        for attr in (20, 19):
            if ctypes.windll.dwmapi.DwmSetWindowAttribute(
                hwnd, attr, ctypes.byref(enabled), ctypes.sizeof(enabled)
            ) == 0:
                break
    except (AttributeError, OSError, ValueError):
        pass


STYLE = Template("""
QWidget { color: $TEXT; font: 13px $UI_FONT; }
QMainWindow, QWidget#workspace, QLabel#canvas { background-color: $CANVAS; }
QWidget#rail, QWidget#drawer, QWidget#drawerPage, QScrollArea, QWidget#topbar,
QWidget#transport, QStatusBar, QDialog { background-color: $PANEL; }
QWidget#rail { border-right: 1px solid $LINE; }
QLabel#wordmark { font: 600 17px "Segoe UI"; padding-left: 15px; border-bottom: 1px solid $LINE; }
QWidget#topbar { border-bottom: 1px solid $LINE; }
QLabel#stepTitle { font-size: 19px; font-weight: 600; }
QLabel#stepCount { font: 12px $MONO_FONT; color: $TEAL; }
QLabel#filename { font-weight: 600; }
QLabel#muted { color: $MUTED; }
QLabel#badge { background: #103039; color: $CYAN; border: 1px solid #17515B; border-radius: 10px; padding: 2px 8px; font-size: 12px; }
QLabel#summary, QLabel#legend { color: $MUTED; font-size: 12px; }
QLabel#statusDot { color: $SUCCESS; font-size: 11px; }
QLabel#warning { color: $WARNING; }
QLabel#number { background: $INPUT; border: 1px solid $LINE; border-radius: 4px; padding: 2px 5px; font: 13px $MONO_FONT; }
QLabel#timecode { color: $TEXT; font: 13px $MONO_FONT; }
QGroupBox { background: $CARD; border: 1px solid $LINE; border-radius: 10px; margin: 0; padding: 31px 4px 5px; font-weight: 600; }
QGroupBox::title { subcontrol-origin: margin; subcontrol-position: top left; left: 13px; top: 8px; color: $TEXT; }
QScrollArea, QTabWidget::pane { border: 0; }
QSplitter::handle { background: $LINE; }
QSplitter::handle:hover { background: $TEAL; }
QPushButton, QComboBox, QDoubleSpinBox, QLineEdit {
    background: $INPUT; border: 1px solid $HOVER_LINE; border-radius: 5px; padding: 3px 7px; min-height: 19px;
}
QPushButton:hover, QComboBox:hover, QDoubleSpinBox:hover, QLineEdit:hover { border-color: $TEAL; }
QPushButton:focus, QToolButton:focus, QComboBox:focus, QLineEdit:focus { border-color: $CYAN; }
QPushButton:pressed, QPushButton:checked { background: #12323C; color: $CYAN; }
QPushButton:disabled, QComboBox:disabled, QCheckBox:disabled { color: $QUIET; }
QPushButton#primary { background: $CYAN; color: $INK; border-color: $CYAN; font-weight: 600; }
QPushButton#primary:hover { background: $HOVER; }
QPushButton#primary:pressed { background: $PRESSED; }
QPushButton#primary:disabled { background: #18343F; color: #859FA9; border-color: #21414C; }
QWidget#buildFooter QPushButton { min-height: 28px; }
QPushButton#fold { text-align: left; color: $MUTED; background: transparent; border: 0; }
QPushButton#fold:hover { color: $CYAN; }
QToolButton#nav, QToolButton#system { background: transparent; border: 0; border-left: 3px solid transparent; color: $MUTED; padding-right: 3px; }
QToolButton#nav:hover, QToolButton#system:hover { background: $CARD; color: $TEXT; }
QToolButton#nav:checked { background: #102730; color: $CYAN; border-left-color: $CYAN; }
QWidget#floating { background-color: rgba(12,17,24,228); border: 1px solid $HOVER_LINE; border-radius: 16px; }
QWidget#floating QPushButton { border: 1px solid transparent; background: transparent; border-radius: 10px; padding: 1px 7px; }
QWidget#floating QPushButton:checked { color: $CYAN; background: #13323C; }
QWidget#floating QPushButton:hover { border-color: $HOVER_LINE; }
QWidget#floating QComboBox { background: $PANEL; border: 0; padding: 1px 5px; }
QComboBox::drop-down { border: 0; width: 19px; }
QComboBox::down-arrow { width: 0; height: 0; }
QWidget#transport { border: 1px solid $LINE; border-radius: 8px; }
QListWidget, QComboBox QAbstractItemView, QMenu { background: $INPUT; border: 1px solid $HOVER_LINE; selection-background-color: #154052; selection-color: $TEXT; }
QListWidget { border-radius: 5px; }
QListWidget::item { padding: 2px 5px; }
QMenu::item { padding: 5px 16px; }
QMenu::item:selected { background: #154052; }
QSlider { min-height: 18px; }
QSlider::groove:horizontal { background: $HOVER_LINE; height: 4px; border-radius: 2px; }
QSlider::sub-page:horizontal { background: $TEAL; height: 4px; border-radius: 2px; }
QSlider::handle:horizontal { background: $CYAN; border: 2px solid #286271; width: 10px; margin: -5px 0; border-radius: 7px; }
QSlider::handle:horizontal:hover { border-color: $HOVER; }
QScrollBar:vertical { background: transparent; width: 6px; margin: 0; }
QScrollBar::handle:vertical { background: rgba(91,108,128,125); border-radius: 3px; min-height: 24px; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical { background: transparent; }
QProgressBar { background: $LINE; border: 0; }
QProgressBar::chunk { background: $TEAL; }
QStatusBar { color: $MUTED; border-top: 1px solid $LINE; font-size: 12px; }
QStatusBar::item { border: 0; }
QToolTip { color: $TEXT; background: $CARD; border: 1px solid $HOVER_LINE; padding: 4px; }
""").substitute(globals())
