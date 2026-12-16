"""Window controls and in-window task feedback for the desktop studio."""

from PySide6.QtCore import QElapsedTimer, QEvent, QPoint, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QFrame, QGraphicsDropShadowEffect, QHBoxLayout, QMainWindow, QProgressBar, QVBoxLayout, QWidget,
)

from . import theme
from .studio_widgets import button_icon, label


class TitleBar(QWidget):
    """Qt delegates the drag to the OS, including drag-to-snap on Windows."""

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.window().windowHandle().startSystemMove()
        else:
            super().mousePressEvent(event)

    def mouseDoubleClickEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.window().toggle_maximized()
        else:
            super().mouseDoubleClickEvent(event)


class _ResizeEdge(QWidget):
    def __init__(self, window, edges, cursor):
        super().__init__(window)
        self.edges = edges
        self.setCursor(cursor)

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.window().windowHandle().startSystemResize(self.edges)


class StudioWindow(QMainWindow):
    """A single client title row for both the welcome page and the editor."""

    def __init__(self):
        super().__init__()
        self.setWindowFlag(Qt.WindowType.FramelessWindowHint)
        self._maximize_buttons = []
        self._edges = []
        left, right, top, bottom = Qt.Edge.LeftEdge, Qt.Edge.RightEdge, Qt.Edge.TopEdge, Qt.Edge.BottomEdge
        for edges, cursor in (
            (left, Qt.CursorShape.SizeHorCursor), (right, Qt.CursorShape.SizeHorCursor),
            (top, Qt.CursorShape.SizeVerCursor), (bottom, Qt.CursorShape.SizeVerCursor),
            (left | top, Qt.CursorShape.SizeFDiagCursor), (right | bottom, Qt.CursorShape.SizeFDiagCursor),
            (left | bottom, Qt.CursorShape.SizeBDiagCursor), (right | top, Qt.CursorShape.SizeBDiagCursor),
        ):
            self._edges.append(_ResizeEdge(self, edges, cursor))

    def add_window_controls(self, row):
        controls = QHBoxLayout()
        controls.setSpacing(0)
        for glyph, caption, action in (
            ("minimize", "最小化", self.showMinimized),
            ("maximize", "最大化", self.toggle_maximized),
            ("close", "关闭", self.close),
        ):
            button = button_icon(glyph, caption)
            button.setObjectName("windowClose" if glyph == "close" else "caption")
            button.setFixedSize(46, 38)
            button.setIconSize(QSize(17, 17))
            button.setCursor(Qt.CursorShape.ArrowCursor)
            button.clicked.connect(action)
            controls.addWidget(button)
            if glyph == "maximize":
                self._maximize_buttons.append(button)
        row.addLayout(controls)

    def toggle_maximized(self):
        if self.isMaximized():
            self.showNormal()
        else:
            self.showMaximized()

    def changeEvent(self, event):
        super().changeEvent(event)
        if event.type() == QEvent.Type.WindowStateChange:
            maximized = self.isMaximized()
            for button in self._maximize_buttons:
                button.setIcon(theme.icon("restore" if maximized else "maximize"))
                button.setToolTip("还原" if maximized else "最大化")
                button.setAccessibleName(button.toolTip())
            self._position_edges()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._position_edges()

    def _position_edges(self):
        grip = 5
        w, h = self.width(), self.height()
        for edge in self._edges:
            edge.setVisible(not (self.isMaximized() or self.isFullScreen()))
            flags = edge.edges
            edge.setGeometry(w - grip if flags & Qt.Edge.RightEdge else 0,
                             h - grip if flags & Qt.Edge.BottomEdge else 0,
                             grip if flags & (Qt.Edge.LeftEdge | Qt.Edge.RightEdge) else w,
                             grip if flags & (Qt.Edge.TopEdge | Qt.Edge.BottomEdge) else h)
            edge.raise_()


class CanvasLegend(QWidget):
    """A mouse-transparent caption over the lower edge of the image area."""

    def __init__(self, canvas):
        super().__init__(canvas)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.caption = label("", "legend", wrap=True)
        self.caption.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.caption)
        canvas.installEventFilter(self)
        self.hide()

    def setText(self, text):
        self.caption.setText(text)
        self._place()

    def text(self):
        return self.caption.text()

    def _place(self):
        canvas = self.parentWidget()
        width = min(max(1, canvas.width() - 28), self.caption.fontMetrics().horizontalAdvance(self.text()) + 30)
        self.setFixedWidth(width)
        self.adjustSize()
        self.move((canvas.width() - width) // 2, canvas.height() - self.height() - 14)

    def eventFilter(self, watched, event):
        if event.type() == QEvent.Type.Resize:
            self._place()
        return super().eventFilter(watched, event)


class TaskProgress(QFrame):
    """One movable card, independent of the canvas and transport layouts."""

    stopped = Signal()

    def __init__(self, parent, canvas, home):
        super().__init__(parent)
        self.setObjectName("taskProgress")
        self.setFixedHeight(100)
        self.canvas, self.home = canvas, home
        self.offset = QPoint()
        self._drag = None
        self._clock = QElapsedTimer()
        self._tick = QTimer(self, interval=200)
        self._tick.timeout.connect(self._update_time)
        self._delay = QTimer(self, singleShot=True, interval=160)
        self._delay.timeout.connect(self._present)
        self._dismiss = QTimer(self, singleShot=True, interval=550)
        self._dismiss.timeout.connect(self.hide)
        shadow = QGraphicsDropShadowEffect(self)
        shadow.setOffset(0, 4)
        shadow.setBlurRadius(18)
        shadow.setColor(QColor(0, 0, 0, 155))
        self.setGraphicsEffect(shadow)
        self.setCursor(Qt.CursorShape.OpenHandCursor)
        self.setToolTip("按住拖动进度浮窗")
        card = QVBoxLayout(self)
        card.setContentsMargins(18, 13, 18, 16)
        header = QHBoxLayout()
        self.phase = label("", "section")
        self.elapsed = label("", "timecode")
        self.stop = button_icon("close", "停止当前任务")
        self.stop.setFixedWidth(30)
        self.stop.clicked.connect(self.stopped)
        header.addWidget(self.phase, 1)
        header.addWidget(self.elapsed)
        header.addWidget(self.stop)
        card.addLayout(header)
        self.bar = QProgressBar()
        self.bar.setAccessibleName("任务进度")
        self.bar.setTextVisible(False)
        self.bar.setFixedHeight(6)
        card.addWidget(self.bar)
        for child in (self.phase, self.elapsed, self.bar):
            child.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        for widget in (canvas, home, parent):
            widget.installEventFilter(self)
        self.hide()

    def begin(self, message, cancellable):
        self._dismiss.stop()
        self.stop.setVisible(cancellable)
        self.stop.setEnabled(True)
        self.bar.setRange(0, 0)
        self.bar.reset()
        self._clock.start()
        self.update_phase(message)
        self._tick.start()
        if self.isHidden():
            self._delay.start()
        else:
            self._place()

    def update_phase(self, message, remaining=None):
        self._message = message
        self._remaining = remaining
        self._update_time()

    def _update_time(self):
        seconds = self._clock.elapsed() // 1000
        total = self.bar.maximum()
        percent = f"{max(0, self.bar.value()) / total:.0%}   " if total else ""
        eta = f"约剩 {self._remaining} 秒   " if self._remaining else ""
        self.elapsed.setText(f"{eta}{percent}{seconds//60:02d}:{seconds%60:02d}")
        width = self.width() - 60 - self.elapsed.sizeHint().width() - (0 if self.stop.isHidden() else 36)
        self.phase.setText(self.phase.fontMetrics().elidedText(self._message, Qt.TextElideMode.ElideRight, max(1, width)))
        self._place()

    def _present(self):
        self.show()
        self.raise_()
        self._place()

    def end(self, complete=False):
        self._delay.stop()
        self._tick.stop()
        self._dismiss.stop()
        self._drag = None
        self.setCursor(Qt.CursorShape.OpenHandCursor)
        if complete and not self.isHidden():
            self.stop.hide()
            self.update_phase("已完成")
            self._dismiss.start()
        else:
            self.hide()

    def _place(self):
        anchor = self.home if self.home.isVisible() else self.canvas
        host = self.parentWidget()
        self.setFixedWidth(max(1, min(560, anchor.width() - 32)))
        self._origin = anchor.mapTo(host, anchor.rect().center()) - self.rect().center()
        pos = self._origin + self.offset
        self.move(max(0, min(pos.x(), host.width() - self.width())),
                  max(0, min(pos.y(), host.height() - self.height())))

    def eventFilter(self, watched, event):
        if not self.isHidden() and event.type() in (QEvent.Type.Resize, QEvent.Type.Move, QEvent.Type.Show):
            self._place()
            self.raise_()
        return super().eventFilter(watched, event)

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag = event.globalPosition().toPoint() - self.pos()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)

    def mouseMoveEvent(self, event):
        if self._drag is not None:
            self.offset = event.globalPosition().toPoint() - self._drag - self._origin
            self._place()
            self.offset = self.pos() - self._origin

    def mouseReleaseEvent(self, event):
        self._drag = None
        self.setCursor(Qt.CursorShape.OpenHandCursor)
