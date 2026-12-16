"""Silent, skippable logo animation embedded in the home page."""

from pathlib import Path
from time import monotonic

import cv2
from PySide6.QtCore import QEvent, Qt, QTimer
from PySide6.QtGui import QColor, QIcon, QImage, QPainter, QPixmap, QRadialGradient
from PySide6.QtWidgets import QApplication, QGraphicsOpacityEffect, QLabel

ASSETS = Path(__file__).resolve().parent / "assets"
INTRO = ASSETS / "DeepSkyCraft-1.8s.mp4"
ICON = ASSETS / "DeepSkyCraft.ico"


def application_icon() -> QIcon:
    return QIcon(str(ICON))


class Opening(QLabel):
    """Animate the home mark out of its layout slot and back without moving the page."""

    EXPAND = .46
    PLAY = 1.8
    RETURN = .40

    def __init__(self, parent, video: Path = INTRO, *, content=None):
        super().__init__(parent)
        self.setFixedSize(128, 128)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.content = content
        self.mark = QLabel(parent)
        self.mark.setScaledContents(True)
        self.mark.hide()
        self.icon = application_icon()
        self.video = video
        self.capture = None
        self.frame_index = -1
        self.timer = QTimer(self)
        self.timer.setTimerType(Qt.TimerType.PreciseTimer)
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(self._tick)
        self.finish()

    def start(self):
        if not self.video.is_file() or self.capture is not None:
            return
        try:
            self.capture = cv2.VideoCapture(str(self.video))
            self.fps = self.capture.get(cv2.CAP_PROP_FPS)
            if not self.capture.isOpened() or not 1 <= self.fps <= 120:
                self.finish()
                return
            self.setAccessibleName("开场动画，单击或按 Esc 跳过")
            if self.content is not None:
                effect = QGraphicsOpacityEffect(self.content)
                effect.setOpacity(0.)
                self.content.setGraphicsEffect(effect)
            QApplication.instance().installEventFilter(self)
            self.mark.raise_()
            self.mark.show()
            self.update()
            self.frame_index = -1
            self.started = monotonic()
            self._tick()
        except (cv2.error, OSError):
            self.finish()

    def eventFilter(self, watched, event):
        if self.capture is not None and event.type() in (QEvent.Type.MouseButtonPress, QEvent.Type.KeyPress):
            if watched.isWidgetType() and (watched is self.parentWidget() or self.parentWidget().isAncestorOf(watched)):
                if event.type() == QEvent.Type.KeyPress:
                    skip = event.key() in (Qt.Key.Key_Escape, Qt.Key.Key_Space)
                else:
                    over_content = self.content is not None and (
                        watched is self.content or self.content.isAncestorOf(watched)
                    )
                    skip = watched is self.mark or over_content
                self.finish()
                return skip
        return False

    def paintEvent(self, event):
        if self.capture is None:
            super().paintEvent(event)

    def moveEvent(self, event):
        super().moveEvent(event)
        # A resize can move the layout slot before the second video frame.
        if self.capture is not None and self.frame_index == 0:
            self.mark.setGeometry(self.geometry())

    def _tick(self):
        elapsed = monotonic() - self.started
        if elapsed >= self.PLAY + self.RETURN or self.capture is None:
            self.finish()
            return
        # Recompute both endpoints on every tick, including after maximize.
        host = self.parentWidget()
        large = min(512, max(self.width(), round(.50 * min(host.width(), host.height()))))
        # The outward motion overlaps the light sweep, so launch time stays fixed.
        t = min(1., elapsed / self.EXPAND, (self.PLAY + self.RETURN - elapsed) / self.RETURN)
        zoom = t*t*(3 - 2*t)
        anchor = self.geometry().center()
        center = anchor + (host.rect().center() - anchor) * zoom
        size = round(self.width() + (large - self.width()) * zoom)
        self.mark.setGeometry(center.x() - (size-1)//2, center.y() - (size-1)//2, size, size)
        if elapsed >= self.PLAY:
            if self.content is not None:
                self.content.graphicsEffect().setOpacity(max(0., 1. - zoom / .35))
            self.timer.start(16)
            return
        target = int(elapsed * self.fps)
        try:
            while self.frame_index < target:
                if not self.capture.grab():
                    # A short or damaged video must not leave the page hidden.
                    self.finish()
                    return
                self.frame_index += 1
            ok, frame = self.capture.retrieve()
            if not ok:
                self.finish()
                return
            # The 1920x1080 master places the D above a baked-in wordmark.
            # Keep just the light sweep and the D. Home draws its own live text.
            h, w = frame.shape[:2]
            cx, cy, r = w // 2, round(h * 407 / 1080), round(h * 232 / 1080)
            ratio = self.devicePixelRatioF()
            edge = round(large * ratio)
            mark = cv2.resize(frame[cy-r:cy+r, cx-r:cx+r], (edge, edge), interpolation=cv2.INTER_AREA)
            image = QImage(mark.data, edge, edge, mark.strides[0], QImage.Format.Format_BGR888)
            pixmap = QPixmap(edge, edge)
            pixmap.fill(Qt.GlobalColor.transparent)
            painter = QPainter(pixmap)
            painter.drawImage(0, 0, image)
            mask = QRadialGradient(edge / 2, edge / 2, edge / 2)
            mask.setColorAt(.82, QColor("black"))
            mask.setColorAt(1, QColor(0, 0, 0, 0))
            painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_DestinationIn)
            painter.fillRect(pixmap.rect(), mask)
            # Match the static icon at both ends, including the very first frame.
            fade = min(1., max(1. - elapsed / .18, (elapsed - self.PLAY + .2) / .16))
            if fade > 0:
                painter.fillRect(pixmap.rect(), QColor(0, 0, 0, round(255 * (1 - fade))))
                painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_Plus)
                painter.setOpacity(fade)
                side = round(.76 * edge)
                icon = self.icon.pixmap(side, side)
                painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
                painter.drawPixmap((edge - side) // 2, (edge - side) // 2, side, side, icon)
            painter.end()
            pixmap.setDevicePixelRatio(ratio)
            self.mark.setPixmap(pixmap)
        except (cv2.error, OSError):
            self.finish()
            return
        delay = (self.frame_index + 1) / self.fps - (monotonic() - self.started)
        self.timer.start(max(1, round(delay * 1000)))

    def finish(self):
        self.timer.stop()
        if self.capture is not None:
            QApplication.instance().removeEventFilter(self)
            self.capture.release()
            self.capture = None
            if self.content is not None:
                self.content.setGraphicsEffect(None)
        self.mark.hide()
        self.mark.clear()
        self.setAccessibleName("DeepSkyCraft")
        self.setPixmap(self.icon.pixmap(self.size() * .76, self.devicePixelRatioF()))
        self.update()

    def mousePressEvent(self, event):
        self.finish()

    def hideEvent(self, event):
        self.finish()
        super().hideEvent(event)
