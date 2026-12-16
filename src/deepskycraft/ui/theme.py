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


CANVAS = "#090909"
PANEL = "#212121"
CARD = "#2B2B2B"
LINE = "#373737"
INPUT = "#121212"
INK = "#261B0D"
GOLD = "#F2B55D"
TEXT = "#F2F2F2"
MUTED = "#BBBBBB"
QUIET = "#818181"
UI_FONT = '"Microsoft YaHei UI", "Segoe UI", sans-serif'
MONO_FONT = '"Consolas", monospace'

_GLYPHS = {
    "minimize": '<path d="M5 12h14"/>',
    "maximize": '<path d="M5 5h14v14H5z"/>',
    "restore": '<path d="M8 8V4h12v12h-4 M4 8h12v12H4z"/>',
    "close": '<path d="M5 5l14 14M19 5 5 19"/>',
    "web": '<circle cx="12" cy="12" r="9"/><ellipse cx="12" cy="12" rx="4" ry="9"/><path d="M3 12h18"/>',
    "photo": '<path d="M3 5h18v14H3z M3 16l5-5 4 4 3-3 6 5 M16 9h.01"/>',
    "cube": '<path d="M12 2l9 5v10l-9 5-9-5V7z M3 7l9 5 9-5M12 12v10M7.5 4.5l9 5"/>',
    "path": '<path d="M5 18C4 3 19 22 19 6 M8 18a3 3 0 1 1-6 0 3 3 0 1 1 6 0 M22 5a3 3 0 1 1-6 0 3 3 0 1 1 6 0"/>',
    "sliders": '<path d="M3 5h3m4 0h11M3 12h11m4 0h3M3 19h5m4 0h9M10 5a2 2 0 1 1-4 0 2 2 0 1 1 4 0M18 12a2 2 0 1 1-4 0 2 2 0 1 1 4 0M12 19a2 2 0 1 1-4 0 2 2 0 1 1 4 0"/>',
    "export": '<path d="M12 3v12m-5-5 5 5 5-5M3 15v5h18v-5"/>',
    "home": '<path d="M2 11 12 3l10 8M5 10v11h5v-7h4v7h5V10"/>',
    "gear": '<path d="M9 3l1-1h4l1 3 3 1 2 0 2 4-2 2 1 4-3 4-3-1-1 3h-4l-1-3-3 1-3-4 1-4-2-2 2-4h3l2-1z M16 12a4 4 0 1 1-8 0 4 4 0 1 1 8 0"/>',
    "arrow": '<path d="M4 12h16m-6-6 6 6-6 6"/>',
    "down": '<path d="M6 9l6 6 6-6"/>',
    "right": '<path d="M9 6l6 6-6 6"/>',
    "check": '<path d="M4 12l5 5L20 6"/>',
    "plus": '<path d="M12 4v16M4 12h16"/>',
    "panel": '<path d="M3 4h18v16H3z M9 4v16"/>',
    "folder": '<path d="M2 6q0-2 2-2h5l2 3h9q2 0 2 2v9q0 2-2 2H4q-2 0-2-2z"/>',
    "save": '<path d="M4 3h13l4 4v13H3V3zM8 3v6h8V3M8 20v-7h8v7"/>',
    "undo": '<path d="M4 11h10a6 6 0 0 1 6 6v1M10 5l-6 6 6 6"/>',
    "redo": '<path d="M20 11H10a6 6 0 0 0-6 6v1M14 5l6 6-6 6"/>',
    "reset": '<path d="M4 10a8.5 8.5 0 1 1 1.2 7 M4 4v6h6"/>',
    "compare": '<path d="M9 4H4v16h5M15 4h5v16h-5M12 2v20"/>',
    "both": '<path d="M8 6l-6 6 6 6M16 6l6 6-6 6"/>',
    "compass": '<path d="M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0M17 7l-3 7-7 3 3-7z"/>',
    "crop": '<path d="M3 9V4h5m8 0h5v5M3 15v5h5m8 0h5v-5M7 8h10v8H7z"/>',
    "expand": '<path d="M3 9V3h6M15 3h6v6M21 15v6h-6M9 21H3v-6"/>',
    "shrink": '<path d="M3 9h6V3m6 0v6h6M21 15h-6v6M9 21v-6H3"/>',
    "prev": '<path d="M5 5v14 M19 5 8 12l11 7z"/>',
    "next": '<path d="M19 5v14 M5 5l11 7-11 7z"/>',
    "play": '<path fill="currentColor" d="M6 3 20 12 6 21z"/>',
    "pause": '<path fill="currentColor" d="M6 4h4v16H6zM14 4h4v16h-4z"/>',
    "repeat": '<path d="M3 12V9q0-3 3-3h14l-3-3m3 3-3 3M21 12v3q0 3-3 3H4l3 3m-3-3 3-3"/>',
    "target": '<path d="M20 12a8 8 0 1 1-16 0 8 8 0 1 1 16 0M12 1v6m0 10v6M1 12h6m10 0h6M12 12h.01"/>',
    "stack": '<path d="M2 7l10-5 10 5-10 5zM2 12l10 5 10-5M2 17l10 5 10-5"/>',
    "eye": '<path d="M2 12Q12 -2 22 12Q12 26 2 12M15.5 12a3.5 3.5 0 1 1-7 0 3.5 3.5 0 1 1 7 0"/>',
    "stop": '<rect fill="currentColor" x="5" y="5" width="14" height="14" rx="2"/>',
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
    result.addPixmap(pixmap(GOLD), QIcon.Mode.Normal, QIcon.State.On)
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
QMainWindow, QWidget#workspace, QStatusBar, QWidget#topbar { background: #141414; }
QWidget#rail { background: #181818; }
QWidget#drawer, QWidget#drawerPage, QScrollArea, QDialog { background: $PANEL; }
QWidget#drawer { border-radius: 12px; border: 1px solid #282828; }
QLabel#canvas { background: $CANVAS; border-radius: 10px; color: $MUTED; }
QWidget#home { background: qradialgradient(cx:.5,cy:.5,radius:.66,fx:.5,fy:.5,stop:0 #202020,stop:1 #141414); }
QLabel#brandTitle { font: 700 35px "Segoe UI"; }
QLabel#wordmark { font: 600 16px "Segoe UI"; }
QLabel#stepTitle { font-size: 18px; font-weight: 600; }
QLabel#filename { font-size: 15px; font-weight: 600; }
QLabel#muted, QLabel#legend, QLabel#summary { color: $MUTED; font-size: 12px; }
QLabel#legend { background: rgba(15,15,15,201); border-radius: 6px; padding: 6px 10px; color: $TEXT; }
QFrame#taskProgress { background: #252525; border: 1px solid #454545; border-radius: 12px; }
QFrame#taskProgress QProgressBar, QFrame#taskProgress QProgressBar::chunk { border-radius: 3px; }
QLabel#badge, QLabel#statusDot, QLabel#warning, QLabel#active { color: $GOLD; font-size: 12px; }
QLabel#stepNumber { color: #909090; font: 600 12px "Segoe UI"; }
QToolButton#nav:checked QLabel#stepNumber { color: $GOLD; }
QLabel#timecode { font: 600 13px "Segoe UI"; }
QLabel#section { font-weight: 600; font-size: 14px; color: $TEXT; }
QLineEdit#number { background: $INPUT; color: $TEXT; border-radius: 5px; padding: 4px 6px; font: 600 13px "Segoe UI"; }
QGroupBox { border: 0; border-top: 1px solid $LINE; padding: 32px 0 2px; margin-top: 5px; font-weight: 600; }
QGroupBox::title { subcontrol-origin: margin; subcontrol-position: top left; top: 14px; color: $TEXT; }
QGroupBox#plain { border: 0; padding: 0; margin: 0; }
QGroupBox QLabel { color: $MUTED; }
QLabel#data { color: $TEXT; }
QWidget#footer { border-top: 1px solid $LINE; }
QScrollArea, QTabWidget::pane { border: 0; }
QPushButton, QToolButton, QComboBox, QDoubleSpinBox, QLineEdit {
    background: #313131; border: 1px solid #393939; border-radius: 6px; padding: 4px 7px; min-height: 21px;
}
QLineEdit, QComboBox, QDoubleSpinBox { background: $INPUT; border-color: transparent; }
QComboBox { padding-right: 17px; }
QComboBox#motion { background: #303030; border: 1px solid #393939; font-weight: 600; min-height: 28px; }
QComboBox#speed { background: transparent; }
QComboBox::drop-down { border: 0; width: 18px; }
QComboBox::down-arrow, QPushButton::menu-indicator { width: 0; height: 0; }
QPushButton:hover, QToolButton:hover, QComboBox:hover, QDoubleSpinBox:hover, QLineEdit:hover { border-color: #656565; }
QPushButton:pressed, QPushButton:checked { color: $GOLD; background: #403427; }
QPushButton:disabled, QComboBox:disabled, QCheckBox:disabled, QToolButton:disabled { color: $QUIET; }
QPushButton#primary, QToolButton#play { background: $GOLD; color: $INK; border: 0; font-weight: 600; font-size: 14px; }
QToolButton#play { border-radius: 16px; padding: 0; min-height: 32px; }
QWidget#footer QPushButton { min-height: 29px; }
QPushButton#primary:hover, QToolButton#play:hover { background: #FFC777; }
QPushButton#primary:pressed, QToolButton#play:pressed { background: #D89B4C; }
QPushButton#primary:disabled, QToolButton#play:disabled { background: #443C30; color: #C9B497; }
QPushButton#ghost, QToolButton#ghost, QPushButton#fold, QToolButton#nav {
    background: transparent; color: $MUTED; border: 1px solid transparent; padding: 3px 6px;
}
QPushButton#fold, QToolButton#nav { text-align: left; }
QToolButton#nav { border-left: 3px solid transparent; padding-left: 9px; min-height: 32px; }
QToolButton#nav:checked { border-left-color: $GOLD; background: #292929; color: $TEXT; }
QPushButton#ghost:hover, QToolButton#ghost:hover, QToolButton#nav:hover, QPushButton#fold:hover {
    background: $CARD; color: $TEXT;
}
QPushButton#ghost:checked, QToolButton#ghost:checked, QPushButton#fold:checked { color: $GOLD; }
QPushButton#ghost:disabled, QToolButton#ghost:disabled { color: $QUIET; }
QToolButton#caption, QToolButton#windowClose { padding: 0; background: transparent; border: none; border-radius: 4px; }
QToolButton#caption:hover { background: #383838; }
QToolButton#windowClose:hover { background: #C42B1C; }
QToolButton#caption:pressed, QToolButton#windowClose:pressed { background: #555555; }
QFrame#segments { background: $INPUT; border-radius: 7px; }
QPushButton#segment { background: transparent; border: 1px solid transparent; color: $MUTED; padding: 2px 6px; min-height: 20px; font-size: 12px; }
QPushButton#segment:hover { color: white; background: #242424; }
QPushButton#segment:checked { color: white; background: #343434; }
QPushButton#segment:disabled { color: #858585; }
QPushButton#recentSmall, QPushButton#recent { min-height: 48px; padding: 0; background: transparent; border: 1px solid transparent; }
QPushButton#recent { min-height: 74px; background: #1E1E1E; border-radius: 10px; }
QPushButton#recent:hover, QPushButton#recentSmall:hover { border-color: #82633D; background: #292621; }
QPushButton#homeCard, QPushButton#newCard { min-height: 128px; text-align: left; background: #191919; border: 1px solid #282828; border-radius: 13px; }
QPushButton#newCard { background: qlineargradient(x1:0,y1:0,x2:1,y2:1,stop:0 #2B241D,stop:1 #1D1C1B); border-color: #483826; }
QPushButton#homeCard:hover, QPushButton#newCard:hover { border-color: #B88A52; }
QPushButton:focus, QToolButton:focus, QLineEdit:focus, QComboBox:focus, QDoubleSpinBox:focus,
QPushButton#segment:focus, QPushButton#ghost:focus, QToolButton#ghost:focus, QPushButton#homeCard:focus, QPushButton#newCard:focus { border-color: $GOLD; }
QListWidget, QComboBox QAbstractItemView, QMenu {
    background: $CARD; border: 1px solid #484848; selection-background-color: #494035; selection-color: $TEXT;
}
QListWidget { border-radius: 5px; }
QListWidget::item { padding: 3px 6px; }
QMenu::item { padding: 7px 16px; }
QMenu::item:selected { background: #494035; }
QMenu::item:disabled { color: $QUIET; }
QCheckBox { spacing: 7px; color: #D5D5D5; min-height: 24px; }
QCheckBox::indicator { width: 14px; height: 14px; border: 1px solid #898989; background: #383838; border-radius: 3px; }
QCheckBox::indicator:checked { background: $GOLD; border-color: $GOLD; }
QCheckBox::indicator:disabled { border-color: #555555; }
QSlider#parameter { min-height: 21px; }
QSlider::groove:horizontal { background: #515151; height: 3px; border-radius: 1px; }
QSlider::sub-page:horizontal { background: $GOLD; height: 3px; border-radius: 1px; }
QSlider::handle:horizontal { background: $GOLD; width: 13px; margin: -5px 0; border-radius: 6px; }
QSlider::handle:horizontal:hover { background: #FFCC87; }
QSlider::sub-page:horizontal:disabled, QSlider::handle:horizontal:disabled { background: #82725A; }
QScrollBar:vertical { background: transparent; width: 6px; margin: 0; }
QScrollBar::handle:vertical { background: #515151; border-radius: 3px; min-height: 24px; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical { background: transparent; }
QProgressBar { background: $LINE; border: 0; }
QProgressBar::chunk { background: $GOLD; }
QStatusBar { color: $MUTED; font-size: 12px; }
QStatusBar::item { border: 0; }
QToolTip { color: $TEXT; background: $CARD; border: 1px solid #545454; padding: 5px; }
""").substitute(globals())
