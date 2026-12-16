"""Reusable controls for the native DeepSkyCraft editor."""

from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import (
    QButtonGroup, QFrame, QHBoxLayout, QLabel, QLineEdit, QPushButton, QSizePolicy, QSlider, QToolButton, QVBoxLayout, QWidget,
)

from . import theme


def button_icon(glyph: str, caption: str, *, text: str = "", checkable: bool = False) -> QToolButton:
    button = QToolButton()
    button.setObjectName("ghost")
    button.setCheckable(checkable)
    button.setAccessibleName(caption)
    button.setToolTip(caption)
    button.setText(text or caption)
    button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon if text
                              else Qt.ToolButtonStyle.ToolButtonIconOnly)
    button.setIcon(theme.icon(glyph))
    button.setIconSize(QSize(16, 16))
    button.setCursor(Qt.CursorShape.PointingHandCursor)
    return button


def label(text: str, name: str = "muted", *, wrap: bool = False) -> QLabel:
    result = QLabel(text)
    result.setObjectName(name)
    result.setTextFormat(Qt.TextFormat.PlainText)
    result.setWordWrap(wrap)
    return result


def photo_thumb(rgb, width: int, height: int) -> QPixmap:
    """Make a small center crop while the borrowed array is still alive."""
    h, w = rgb.shape[:2]
    image = QImage(rgb.data, w, h, rgb.strides[0], QImage.Format.Format_RGB888)
    scaled = image.scaled(width, height, Qt.AspectRatioMode.KeepAspectRatioByExpanding,
                          Qt.TransformationMode.SmoothTransformation)
    return QPixmap.fromImage(scaled.copy((scaled.width()-width)//2, (scaled.height()-height)//2, width, height))


class Segments(QFrame):
    selected = Signal(int)

    def __init__(self, captions, icons=()):
        super().__init__()
        self.setObjectName("segments")
        self.row = QHBoxLayout(self)
        self.row.setContentsMargins(3, 3, 3, 3)
        self.row.setSpacing(2)
        self.group = QButtonGroup(self)
        self.group.idClicked.connect(self.selected)
        self.set_options(captions, icons)

    def set_options(self, captions, icons=()):
        for button in self.group.buttons():
            self.group.removeButton(button)
            self.row.removeWidget(button)
            button.hide()
            button.deleteLater()
        for i, caption in enumerate(captions):
            button = QPushButton(caption)
            button.setObjectName("segment")
            button.setCheckable(True)
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            if icons:
                button.setIcon(theme.icon(icons[i], size=15))
                button.setIconSize(QSize(14, 14))
            self.group.addButton(button, i)
            self.row.addWidget(button, 1)
        self.select(0)

    def select(self, index: int):
        self.group.button(index).setChecked(True)


class ParameterValue(QLineEdit):
    """Edit at the slider's precision, preserving untouched project values."""

    def __init__(self, slider: QSlider, unit: str = ""):
        super().__init__()
        self.slider = slider
        self.unit = unit
        self.setObjectName("number")
        self.setFixedWidth(61)
        self.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.setAccessibleName(slider.accessibleName() + "数值")
        self.setToolTip("输入数值，按回车确认")
        self.editingFinished.connect(self._accept)
        if not unit:
            slider.valueChanged.connect(self._sync_decimal)
            self._sync_decimal(slider.value())

    def _sync_decimal(self, value):
        self.set_display(f"{value / 100:.2f}")

    def set_display(self, text):
        self._display = text
        self.setText(text)

    def _accept(self):
        if self.isModified() and self.slider.isEnabled():
            try:
                value = float(self.text().strip().removesuffix(self.unit).strip())
                ticks = round(value if self.unit else value * 100)
                if self.slider.minimum() <= ticks <= self.slider.maximum():
                    self.slider.setValue(ticks)
            except (ValueError, OverflowError):
                pass
        self.setText(self._display)

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Escape:
            self.setText(self._display)
            self.clearFocus()
            return
        super().keyPressEvent(event)


class RecentProject(QPushButton):
    def __init__(self, title, pixmap, detail, *, compact):
        super().__init__()
        self.setAccessibleName(title)
        self.setObjectName("recentSmall" if compact else "recent")
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        row = QHBoxLayout(self)
        row.setContentsMargins(*((6, 4, 6, 4) if compact else (10, 9, 10, 9)))
        row.setSpacing(9 if compact else 13)
        width, height = (48, 36) if compact else (80, 54)
        image = QLabel()
        image.setFixedSize(width, height)
        image.setPixmap(pixmap.scaled(width, height, Qt.AspectRatioMode.KeepAspectRatioByExpanding,
                                       Qt.TransformationMode.SmoothTransformation))
        image.setAlignment(Qt.AlignmentFlag.AlignCenter)
        row.addWidget(image)
        lines = QVBoxLayout()
        lines.setSpacing(2)
        for text, style in ((title, "section"), (detail, "muted")):
            result = label(text, style)
            result.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
            result.setText(result.fontMetrics().elidedText(text, Qt.TextElideMode.ElideMiddle, 76 if compact else 155))
            lines.addWidget(result)
        row.addLayout(lines, 1)
        for item in self.findChildren(QLabel):
            item.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)


class HomeCard(QPushButton):
    def __init__(self, heading, detail, new=False):
        super().__init__()
        self.setObjectName("newCard" if new else "homeCard")
        self.setAccessibleName(heading)
        self.setAccessibleDescription(detail)
        self.setFixedSize(320, 138)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(22, 21, 22, 20)
        layout.setSpacing(4)
        top = QHBoxLayout()
        glyph = QLabel()
        glyph.setFixedSize(36, 36)
        glyph.setAlignment(Qt.AlignmentFlag.AlignCenter)
        glyph.setStyleSheet(f"background:{theme.GOLD if new else '#292929'}; border-radius:8px;")
        glyph.setPixmap(theme.icon("plus" if new else "folder", theme.INK if new else theme.TEXT).pixmap(20))
        arrow = QLabel()
        arrow.setPixmap(theme.icon("arrow").pixmap(17))
        top.addWidget(glyph)
        top.addStretch()
        top.addWidget(arrow)
        layout.addLayout(top)
        layout.addStretch()
        layout.addWidget(label(heading, "filename"))
        layout.addWidget(label(detail))
        for child in self.findChildren(QLabel):
            child.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)


class Filmstrip(QSlider):
    """Seek in export frames, using only downscaled real frames in the strip."""

    selected = Signal(int)
    retimed = Signal(int, int)

    def __init__(self):
        super().__init__(Qt.Orientation.Horizontal)
        self.setObjectName("filmstrip")
        self.setFixedHeight(66)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.seconds = 10
        self.markers = ()
        self.drag = None
        self.thumbs = []
        self.source = QPixmap()

    def set_frames(self, frames=()):
        count = min(32, len(frames))
        self.thumbs = [photo_thumb(frames[round(i * (len(frames) - 1) / max(1, count - 1))], 112, 88)
                       for i in range(count)]
        self.update()

    def _seek(self, pos):
        fraction = (pos.x() - 5) / max(self.width() - 10, 1)
        self.setValue(round(max(0, min(1, fraction)) * self.maximum()))

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            pos = event.position()
            if self.markers and abs(pos.y() - 29) <= 9:
                scale = (self.width() - 10) / max(self.maximum(), 1)
                distance, i = min((abs(pos.x() - 5 - tick * scale), i)
                                  for i, tick in enumerate(self.markers))
                if distance <= 7:
                    self.drag = i
                    self.update()
                    event.accept()
                    return
            self.setSliderDown(True)
            self._seek(pos)
            event.accept()

    def mouseMoveEvent(self, event):
        if self.drag is not None:
            self.drag_x = min(self.width()-5, max(5, event.position().x()))
            self.update()
            event.accept()
        elif self.isSliderDown():
            self._seek(event.position())

    def mouseReleaseEvent(self, event):
        if self.drag is not None and event.button() == Qt.MouseButton.LeftButton:
            index, self.drag = self.drag, None
            if hasattr(self, "drag_x"):
                tick = round((self.drag_x - 5) / max(self.width()-10, 1) * self.maximum())
                del self.drag_x
                self.retimed.emit(index, tick)
            self.selected.emit(index)
            self.update()
            event.accept()
        elif self.isSliderDown() and event.button() == Qt.MouseButton.LeftButton:
            self._seek(event.position())
            self.setSliderDown(False)
            event.accept()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        painter.setPen(QColor(theme.MUTED))
        font = painter.font()
        font.setPixelSize(11)
        painter.setFont(font)
        width = self.width() - 10
        for i in range(5):
            box = QRectF(5 + width * i / 4, 0, 64, 18)
            box.translate(-32 if 0 < i < 4 else (-64 if i else 0), 0)
            align = Qt.AlignmentFlag.AlignHCenter if 0 < i < 4 else (
                Qt.AlignmentFlag.AlignRight if i else Qt.AlignmentFlag.AlignLeft)
            stamp = f"{self.seconds * i / 4:.2f}".rstrip("0").rstrip(".")
            painter.drawText(box, align, stamp + "s")
        track = QRectF(5, 20, width, 43)
        mask = QPainterPath()
        mask.addRoundedRect(track, 6, 6)
        painter.setClipPath(mask)
        painter.fillRect(track, QColor("#252525"))
        count = max(2, round(width / 56))
        for i in range(count):
            cell = QRectF(5 + width*i/count, 20, width/count, 43)
            if self.thumbs:
                thumb = self.thumbs[round(i * (len(self.thumbs) - 1) / (count - 1))]
                painter.drawPixmap(cell, thumb, QRectF(thumb.rect()))
            elif not self.source.isNull():
                painter.setOpacity(.52)
                painter.drawPixmap(cell, self.source, QRectF(self.source.rect()))
                painter.setOpacity(1)
            painter.fillRect(QRectF(cell.left(), 20, 1, 43), QColor(0, 0, 0, 125))
        painter.setClipping(False)
        painter.setPen(QPen(QColor(theme.GOLD if self.hasFocus() else "#494949"), .8))
        painter.drawPath(mask)
        x = 5 + width * self.value() / max(self.maximum(), 1)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(theme.GOLD))
        painter.drawRoundedRect(QRectF(x - 5, 15, 10, 8), 2, 2)
        painter.fillRect(QRectF(x - 1, 21, 2, 45), QColor(theme.GOLD))
        painter.setPen(QPen(QColor(theme.INK), 1.5))
        for i, tick in enumerate(self.markers):
            x = 5 + width * tick / max(self.maximum(), 1)
            if i == self.drag:
                x = getattr(self, "drag_x", x)
            painter.save()
            painter.translate(x, 29)
            painter.rotate(45)
            painter.drawRect(QRectF(-4, -4, 8, 8))
            painter.restore()


class RoutePlot(QWidget):
    """Plan view of the actual camera eye path, never an illustrative trajectory."""

    seek = Signal(float)

    def __init__(self):
        super().__init__()
        self.setAccessibleName("镜头轨迹俯视图，点击路径定位时间")
        self.setFixedHeight(126)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.points = []
        self.fraction = 0.
        self.seconds = 0.
        self.message = "构建场景后显示镜头轨迹"

    def set_path(self, path=None, message="构建场景后显示镜头轨迹"):
        self.message = message
        self.points = []
        if path is not None and len(path.poses):
            xs, zs = zip(*((p.eye[0], p.eye[2]) for p in path.poses))
            x0, z0 = min(xs), min(zs)
            dx, dz = max(max(xs) - x0, .001), max(max(zs) - z0, .001)
            self.points = [((x-x0)/dx, (z-z0)/dz) for x, z in zip(xs, zs)]
        self.setCursor(Qt.CursorShape.PointingHandCursor if self.points else Qt.CursorShape.ArrowCursor)
        self.update()

    def _pixels(self):
        return [QPointF(38 + x*(self.width() - 82), 26 + z*(self.height() - 48)) for x, z in self.points]

    @staticmethod
    def _ends(points):
        # A loop returns to its start. Keep both labels distinct and selectable.
        overlap = (points[0] - points[-1]).manhattanLength() < 32
        for i, name in enumerate(("起点", "终点")):
            pos = points[-1 if i else 0]
            dx = -34 if overlap and not i else 7
            yield pos, QRectF(pos.x() + dx, pos.y() - 10, 28, 20), name

    def mousePressEvent(self, event):
        if self.points and event.button() == Qt.MouseButton.LeftButton:
            points = self._pixels()
            for index, (_, hit, _) in enumerate(self._ends(points)):
                if hit.contains(event.position()):
                    self.seek.emit(float(index))
                    return
            distances = [(p - event.position()).manhattanLength() for p in points]
            threshold = min(distances) + 1.5
            nearby = (i for i, d in enumerate(distances) if d <= threshold)
            current = self.fraction * (len(points)-1)
            nearest = min(nearby, key=lambda i: abs(current - i))
            self.seek.emit(nearest / max(1, len(points)-1))

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        shape = QPainterPath()
        shape.addRoundedRect(QRectF(self.rect()), 8, 8)
        p.setClipPath(shape)
        p.fillPath(shape, QColor(theme.INPUT))
        p.setPen(QColor("#1D1D1D"))
        for x in range(0, self.width(), 28):
            p.drawLine(x, 0, x, self.height())
        for y in range(0, self.height(), 25):
            p.drawLine(0, y, self.width(), y)
        font = p.font()
        font.setPixelSize(11)
        p.setFont(font)
        p.setPen(QColor(theme.MUTED))
        p.drawText(10, 19, "轨迹俯视")
        p.drawText(self.width() - 50, self.height() - 10, f"{self.seconds * self.fraction:.2f} s")
        if not self.points:
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, self.message)
            return
        points = self._pixels()
        curr = round(self.fraction * (len(points) - 1))
        p.setPen(QPen(QColor("#B8935B"), 1.3, Qt.PenStyle.DotLine))
        p.drawPolyline(points)
        p.setPen(QPen(QColor(theme.GOLD), 2))
        p.drawPolyline(points[:curr+1])
        for pos, box, name in self._ends(points):
            p.setBrush(QColor(theme.INPUT))
            p.drawEllipse(pos, 3., 3.)
            p.drawText(box, Qt.AlignmentFlag.AlignCenter, name)
        pos = points[curr]
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(242, 181, 93, 50))
        p.drawEllipse(pos, 10., 10.)
        p.setBrush(QColor(theme.GOLD))
        p.setPen(QColor("#FFDBA5"))
        p.drawEllipse(pos, 4.5, 4.5)
