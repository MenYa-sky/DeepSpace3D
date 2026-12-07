"""Small desktop workbench for testing nebula reconstruction and camera motion."""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import CancelledError
from contextlib import ExitStack
from dataclasses import dataclass, replace
from functools import partial
import math
import os
from time import monotonic
from pathlib import Path
from threading import Event, Lock
from uuid import uuid4

import numpy as np
from PySide6.QtCore import QEvent, QPointF, QRectF, QSize, QSaveFile, QIODevice, QSignalBlocker, Qt, QThread, QTimer, QUrl, Signal, Slot
from PySide6.QtGui import QColor, QDesktopServices, QImage, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QInputDialog, QLineEdit, QMenu, QFileDialog, QFormLayout, QGroupBox,
    QHBoxLayout, QLabel, QListWidget, QListWidgetItem, QMainWindow, QProgressBar, QPushButton, QScrollArea,
    QButtonGroup, QDialog, QDialogButtonBox, QFrame, QSizePolicy, QSlider, QSplitter, QStackedWidget,
    QTabWidget, QToolButton, QVBoxLayout, QWidget,
)

from . import theme
from ..astro_catalog import resolve_target_hint
from ..cache_manager import CACHE_ROOT, cache_usage, clean_reproducible_cache
from ..user_presets import UserPresets
from ..batch_queue import BatchJobResult, load_batch_state, run_batch_projects
from ..camera_paths import (
    MAX_FOCUS_BOW, STARSHIP_ORBIT_RANGE, STARSHIP_SWEEP_DEG, default_focus_bows, resolve_focus_points, sample_focus_arc,
)
from ..channel_compose import CHANNELS, CHANNEL_EXTENSIONS, compose_channels, save_composite
from ..hardware import detect_hardware_profile, recommend_settings
from ..contracts import CameraPose, default_camera_z, look_at
from ..free_explore import FreeExploreCamera
from ..io_loader import _SUPPORTED_EXTS, load_image_rgb_float32
from ..nebula_depth import LocalEdit
from ..pipeline import (
    CameraExportConfig, PreparedVolumeScene, Progress, VolumeSceneConfig,
    _DEFAULT_PREVIEW_EDGE, _MAX_VOLUME_WORKING_EDGE, _camera_stars, _check_video_output_dir, _render_preview_with_pose, _rgb8,
    _volume_source_paths, apply_local_edits_to_scene, preview_renderer,
    export_intermediate_maps, export_scene_video, inspect_scene_quality, prepare_volume_scene, render_camera_route, render_auxiliary_view, render_preview_sequence,
)
from ..project_io import ProjectState, autosave_path, load_project, load_recoverable_session, save_project
from ..presets import (
    BUILTIN_PRESETS, TARGET_PROFILES, NebulaPreset, PostProcessConfig, TargetProfile,
    _project_focus_uv, apply_post_process, detect_target_type,
)
from ..video_export import ASPECT_PRESETS, _crop_fractions, resolve_output_dimensions
from ..volume_grid import VOLUME_MODES
from ..web_export import export_web_bundle

_ROOT = Path(__file__).resolve().parents[3]
_SAMPLES = _ROOT / "datasets" / "samples"
_DURATIONS = (6, 10, 12, 14, 18)
_FPS = CameraExportConfig().fps
_WORKBENCH_GRADE = PostProcessConfig(closeup_sharpen=0.35, micro_filament=0.28)
_EXPLORE_KEYS = {ord(k): k for k in "WASDQER"} | {Qt.Key.Key_Shift: "SHIFT"}
_IMAGE_FILTER = "图像 (" + " ".join(f"*{ext}" for ext in _SUPPORTED_EXTS) + ");;所有文件 (*.*)"
_PROJECT_FILTER = "DeepSpace3D 工程 (*.ds3d.json)"
_BATCH_STATUS = {"completed": "已完成", "failed": "失败", "cancelled": "已取消"}
_PROGRESS_LABELS = {
    "load": "读取素材", "astap": "ASTAP 离线星野解算…", "gaia": "查询 Gaia / Hipparcos 星表…",
    "separate": "分离恒星与星云…", "reconstruct": "构建高清云层…",
    "detail": "恢复照片细节", "ready": "场景已就绪", "upload": "上传场景到 GPU",
    "encode": "完成 MP4 编码", "transcode": "转码 1080p 分享版", "done": "导出完成",
}

_STEPS = (("素材", "素材与重建", "material"), ("雕刻", "深度雕刻", "sculpt"),
          ("运镜", "运镜与调色", "camera"), ("导出", "导出与批量", "export"))


class _FileLabel(QLabel):
    """Keep long path components from forcing the window wider than the screen."""

    def minimumSizeHint(self) -> QSize:
        return QSize(24, super().minimumSizeHint().height())

    def paintEvent(self, event) -> None:
        bounds = self.contentsRect()
        metrics = self.fontMetrics()
        if metrics.horizontalAdvance(self.text()) <= bounds.width():
            super().paintEvent(event)
            return
        painter = QPainter(self)
        painter.setPen(self.palette().windowText().color())
        text = metrics.elidedText(self.text(), Qt.TextElideMode.ElideMiddle, bounds.width())
        painter.drawText(bounds, self.alignment(), text)


class FocusPreviewWidget(QLabel):
    """Aspect-fit photo or frame with focus markers projected from the nominal plane."""

    focus_picked = Signal(float, float)
    focus_b_picked = Signal(float, float)
    marker_dragged = Signal(int, float, float)
    bows_edited = Signal(tuple)
    brush_pressed = Signal(float, float)
    brush_moved = Signal(float, float)
    brush_released = Signal()

    def __init__(self) -> None:
        super().__init__("选择深空照片或样本目录")
        self.setObjectName("canvas")
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(360, 260)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMouseTracking(True)
        self._image = QPixmap()
        self._aspect = 1.0
        self._view: np.ndarray | None = None
        self._pose: CameraPose | None = None
        self._crop_aspect: float | None = None
        self.show_safe_frame = True
        self.focus_xy: tuple[float, float] | None = None
        self.focus_b_xy: tuple[float, float] | None = None
        self.dual_focus = False
        self.multi_focus = False
        self.focus_points: tuple[tuple[float, float], ...] = ()
        self.selected_point = -1
        self.focus_arc_bows: tuple[float, ...] = ()
        self._drag = None
        self._hover = None
        self.pick_focus_b = False
        self.brush_mode = False
        self.brush_radius = 0.09
        self.brush_edits: tuple[LocalEdit, ...] = ()
        self._brush_hover: QPointF | None = None
        self._painting = False
        self.show_guides = True

    def set_image(self, rgb: np.ndarray, *, aspect: float | None = None, pose: CameraPose | None = None) -> None:
        rgb = np.ascontiguousarray(rgb)
        height, width = rgb.shape[:2]
        image = QImage(rgb.data, width, height, rgb.strides[0], QImage.Format.Format_RGB888)
        self._image = QPixmap.fromImage(image)
        self._aspect = width / height if aspect is None else aspect
        self._pose = pose
        self._view = look_at(pose.eye, pose.target, pose.up) if pose else None
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.update()

    def clear_image(self) -> None:
        self._image = QPixmap()
        self._view = self._pose = None
        self._brush_hover = None
        self.unsetCursor()
        self.update()

    def set_focus(self, xy: tuple[float, float] | None) -> None:
        self.focus_xy = xy
        self.update()

    def set_focus_b(self, xy: tuple[float, float] | None) -> None:
        self.focus_b_xy = xy
        self.update()

    def image_rect(self) -> QRectF:
        if self._image.isNull():
            return QRectF()
        box = QRectF(self.contentsRect())
        scale = min(box.width() / self._image.width(), box.height() / self._image.height())
        width, height = self._image.width() * scale, self._image.height() * scale
        return QRectF(box.center().x() - width / 2, box.center().y() - height / 2, width, height)

    def set_crop_aspect(self, aspect: float | None) -> None:
        self._crop_aspect = aspect
        self.update()

    def crop_rect(self) -> QRectF | None:
        rect = self.image_rect()
        if self._crop_aspect is None or rect.isEmpty():
            return None
        if self._pose is not None:
            return rect  # A GPU preview already shows the selected crop.
        x, y = _crop_fractions(self._aspect, self._crop_aspect)
        return rect.adjusted(
            rect.width() * (1 - x) / 2, rect.height() * (1 - y) / 2,
            -rect.width() * (1 - x) / 2, -rect.height() * (1 - y) / 2,
        )

    def mousePressEvent(self, event) -> None:
        rect = self.image_rect()
        button = event.button()
        left = button == Qt.MouseButton.LeftButton
        right = button == Qt.MouseButton.RightButton
        if self.brush_mode:
            pos = event.position()
            if left and rect.contains(pos):
                self._painting = True
                self._brush_hover = pos
                self.brush_pressed.emit(*self._brush_coordinates(rect, pos))
                event.accept()
            return
        if not (left or (right and self.dual_focus)) or not rect.contains(event.position()):
            super().mousePressEvent(event)
            return
        focus = self._plane_position(rect, event.position(), allow_outside=False)
        if focus is None:
            return
        hit = self._hit_test(rect, event.position()) if left else None
        if hit is not None:
            self._drag = hit
            self._drag_start = event.position()
            self._drag_moved = False
            # Keep the same grab point in screen pixels through projection and rounding.
            center = self._marker_position(rect, hit[2]).toPoint()
            self._drag_offset = QPointF(center) - event.position()
            event.accept()
            return
        if self.dual_focus and (right or self.pick_focus_b):
            self.set_focus_b(focus)
            self.focus_b_picked.emit(*focus)
        else:
            self.set_focus(focus)
            self.focus_picked.emit(*focus)
        event.accept()

    def _plane_position(self, rect, pos, *, allow_outside):
        x = 2.0 * (pos.x() - rect.left()) / rect.width() - 1.0
        y = 1.0 - 2.0 * (pos.y() - rect.top()) / rect.height()
        if self._pose is None:
            xy = (x * self._aspect, y)
        else:
            z = default_camera_z(self._pose.fov_y_deg)
            ray = np.array((x * self._image.width() / self._image.height() / z, y / z, -1.0))
            direction = ray @ self._view[:3, :3]
            if abs(direction[2]) < 1e-8:
                return
            distance = -self._pose.eye[2] / direction[2]
            if distance <= 0.0:
                return
            xy = np.asarray(self._pose.eye[:2]) + distance * direction[:2]
        if not allow_outside and (abs(xy[0]) > self._aspect or abs(xy[1]) > 1.0):
            return None
        return tuple(map(float, xy))

    def _foci(self):
        return self.focus_points if self.multi_focus else (self.focus_xy, self.focus_b_xy if self.dual_focus else None)

    def _guide(self, points, intervals):
        return sample_focus_arc(points, intervals, aspect=self._aspect, focus_arc_bows=self.focus_arc_bows)

    def _hit_test(self, rect, pos):
        if not (self.dual_focus or self.multi_focus) or not rect.contains(pos):
            return None
        points = self._foci()
        candidates = [("focus", i, xy) for i, xy in enumerate(points)]
        if len(points) >= 2 and all(p is not None for p in points):
            candidates.extend(("bow", i, xy) for i, xy in enumerate(self._guide(points, 2)[1::2]))
        for kind, index, xy in candidates:
            marker = self._marker_position(rect, xy)
            if marker is not None and math.hypot(marker.x() - pos.x(), marker.y() - pos.y()) <= 11:
                return kind, index, xy
        return None

    def _move_handle(self, pos):
        xy = self._plane_position(self.image_rect(), pos + self._drag_offset, allow_outside=True)
        if xy is None:
            return
        kind, index, _ = self._drag
        points = self._foci()
        if kind == "focus":
            xy = tuple(np.clip(xy, (-self._aspect, -1), (self._aspect, 1)).tolist())
            if self.multi_focus:
                self.focus_points = (*points[:index], xy, *points[index + 1:])
            elif index == 0:
                self.focus_xy = xy
            else:
                self.focus_b_xy = xy
        else:
            knots = np.clip(points, (-self._aspect, -1), (self._aspect, 1))
            a, b = knots[index:index+2]
            normal = (b - a)[::-1] * (-1, 1)
            norm_sq = normal @ normal
            if norm_sq == 0:
                return
            bow = float(np.clip((np.asarray(xy) - (a + b) / 2) @ normal / norm_sq, -MAX_FOCUS_BOW, MAX_FOCUS_BOW))
            bows = list(self.focus_arc_bows)
            bows.extend(default_focus_bows(knots)[len(bows):index])
            bows[index:index+1] = [bow]
            self.focus_arc_bows = tuple(bows)
        self.update()

    @staticmethod
    def _brush_coordinates(rect: QRectF, pos: QPointF) -> tuple[float, float]:
        return (
            min(1.0, max(0.0, (pos.x() - rect.left()) / rect.width())),
            min(1.0, max(0.0, (pos.y() - rect.top()) / rect.height())),
        )

    def mouseMoveEvent(self, event) -> None:
        if not self.brush_mode:
            if self._drag is not None:
                if self._drag_moved or event.position() != self._drag_start:
                    self._drag_moved = True
                    self._move_handle(event.position())
                return
            hit = self._hit_test(self.image_rect(), event.position())
            hover = hit[:2] if hit else None
            if hover != self._hover:
                self._hover = hover
                self.setCursor(Qt.CursorShape.OpenHandCursor if hover else Qt.CursorShape.CrossCursor)
                self.update()
            super().mouseMoveEvent(event)
            return
        rect, pos = self.image_rect(), event.position()
        self._brush_hover = pos if rect.contains(pos) else None
        if self._painting and self._brush_hover is not None:
            self.brush_moved.emit(*self._brush_coordinates(rect, pos))
        self.update()

    def mouseReleaseEvent(self, event) -> None:
        if self._drag is not None and event.button() == Qt.MouseButton.LeftButton:
            kind, index, _ = self._drag
            if self._drag_start != event.position() or self._drag_moved:
                self._move_handle(event.position())
                if kind == "focus":
                    self.marker_dragged.emit(index, *self._foci()[index])
                else:
                    self.bows_edited.emit(self.focus_arc_bows)
            self._drag = None
            event.accept()
            return
        if self._painting and event.button() == Qt.MouseButton.LeftButton:
            self.mouseMoveEvent(event)
            self._painting = False
            self.brush_released.emit()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def leaveEvent(self, event) -> None:
        self._brush_hover = None
        self._hover = None
        self.update()
        super().leaveEvent(event)

    def _marker_position(self, rect: QRectF, focus: tuple[float, float] | None) -> QPointF | None:
        if focus is None:
            return None
        x, y = focus
        if self._pose is None:
            x /= self._aspect
        else:
            u, v, depth, _ = self._view @ np.array((x, y, 0.0, 1.0))
            if depth >= -self._pose.near:
                return None
            z = default_camera_z(self._pose.fov_y_deg)
            x = u / -depth * z * self._image.height() / self._image.width()
            y = v / -depth * z
        return QPointF(rect.left() + (1 + x) * rect.width() / 2, rect.top() + (1 - y) * rect.height() / 2)

    def paintEvent(self, event) -> None:
        if self._image.isNull():
            super().paintEvent(event)
            return
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(theme.CANVAS))
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        rect = self.image_rect()
        painter.drawPixmap(rect, self._image, QRectF(self._image.rect()))
        if not self.show_guides:
            return
        painter.setClipRect(rect)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        crop = self.crop_rect()
        if crop is not None:
            shade = QColor(8, 12, 18, 145)
            for strip in (
                QRectF(rect.left(), rect.top(), rect.width(), crop.top() - rect.top()),
                QRectF(rect.left(), crop.bottom(), rect.width(), rect.bottom() - crop.bottom()),
                QRectF(rect.left(), crop.top(), crop.left() - rect.left(), crop.height()),
                QRectF(crop.right(), crop.top(), rect.right() - crop.right(), crop.height()),
            ):
                painter.fillRect(strip, shade)
            painter.setPen(QPen(QColor(156, 222, 236, 190), 1.5))
            painter.drawRect(crop.adjusted(1, 1, -1, -1))
        elif self.show_safe_frame:
            bounds = rect.adjusted(6, 6, -6, -6)
            painter.setPen(QPen(QColor(230, 237, 243, 155), 1))
            for corner, dx, dy in ((bounds.topLeft(), 1, 1), (bounds.topRight(), -1, 1),
                                   (bounds.bottomLeft(), 1, -1), (bounds.bottomRight(), -1, -1)):
                painter.drawLine(corner, corner + QPointF(14 * dx, 0))
                painter.drawLine(corner, corner + QPointF(0, 14 * dy))
        if self.brush_mode:
            painter.setPen(QPen(QColor(225, 240, 250, 105), 1.0))
            for edit in self.brush_edits:
                pos = QPointF(rect.left() + rect.width() * edit.cx, rect.top() + rect.height() * edit.cy)
                painter.drawEllipse(pos, 2, 2)
            if self._brush_hover is not None:
                radius = min(rect.width(), rect.height()) * self.brush_radius
                painter.setPen(QPen(QColor(14, 20, 27, 180), 3.0))
                painter.drawEllipse(self._brush_hover, radius, radius)
                painter.setPen(QPen(QColor(218, 245, 250, 205), 1.0))
                painter.drawEllipse(self._brush_hover, radius, radius)
            return
        foci = self._foci()
        markers = [self._marker_position(rect, xy) for xy in foci]
        painter.setPen(QPen(QColor(theme.GOLD), 1.4, Qt.PenStyle.DashLine))
        if len(foci) >= 2 and all(point is not None for point in foci):
            path = QPainterPath()
            connect = False
            guide = self._guide(foci, 24)
            for xy in guide:
                pos = self._marker_position(rect, xy)
                if pos is not None:
                    if connect:
                        path.lineTo(pos)
                    else:
                        path.moveTo(pos)
                connect = pos is not None
            painter.drawPath(path)
            for index, xy in enumerate(guide[12::24]):
                pos = self._marker_position(rect, xy)
                if pos is not None:
                    hover = self._hover == ("bow", index)
                    painter.setPen(QPen(QColor(theme.INK), 1.5))
                    painter.setBrush(QColor(theme.TEXT if hover else theme.CYAN))
                    painter.drawEllipse(pos, 7 if hover else 5, 7 if hover else 5)
            painter.setBrush(Qt.BrushStyle.NoBrush)
        for index, marker in enumerate(markers):
            if marker is None or not rect.contains(marker):
                continue
            selected = self.multi_focus and index == self.selected_point
            color = QColor(theme.CYAN if self._hover == ("focus", index) else theme.GOLD)
            painter.setPen(QPen(color, 1.5))
            painter.setBrush(color if selected else QColor(theme.INK))
            painter.drawEllipse(marker, 10, 10)
            if self.dual_focus or self.multi_focus:
                if selected:
                    painter.setPen(QColor(theme.INK))
                label = str(index + 1) if self.multi_focus else ("A", "B")[index]
                painter.drawText(QRectF(marker.x()-10, marker.y()-10, 20, 20), Qt.AlignmentFlag.AlignCenter, label)
            else:
                painter.setBrush(color)
                painter.drawEllipse(marker, 3, 3)


class _Job(QThread):
    progress = Signal(int, int, str)
    result = Signal(object)
    error = Signal(str)

    def __init__(self, operation: Callable[[Progress], object], parent: QWidget) -> None:
        super().__init__(parent)
        self.operation = operation

    def run(self) -> None:
        try:
            result = self.operation(self.progress.emit)
        except Exception as exc:
            self.error.emit(str(exc) or type(exc).__name__)
        else:
            self.result.emit(result)


def _combo(items: list[tuple[str, object]], selected: int = 0) -> QComboBox:
    combo = theme.DarkComboBox()
    for label, value in items:
        combo.addItem(label, value)
    combo.setCurrentIndex(selected)
    return combo


def _slider(low: int, high: int, value: int) -> QSlider:
    slider = QSlider(Qt.Orientation.Horizontal)
    slider.setRange(low, high)
    slider.setValue(value)
    return slider


def _slider_row(slider: QSlider, label: QLabel) -> QWidget:
    row = QWidget()
    layout = QHBoxLayout(row)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.addWidget(slider, 1)
    label.setObjectName("number")
    label.setFixedWidth(49)
    label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
    layout.addWidget(label)
    return row


def _select_data(combo: QComboBox, value: object, label: str | None = None) -> None:
    index = combo.findData(value)
    if index < 0:
        combo.addItem(label or str(value), value)
        index = combo.count() - 1
    combo.setCurrentIndex(index)


@dataclass
class _TuningSnapshot:
    scene_config: VolumeSceneConfig
    camera_config: CameraExportConfig
    brush_history: tuple[tuple[LocalEdit, ...], ...]
    brush_index: int
    applied_edits: tuple[LocalEdit, ...]
    brush_controls: tuple[int, int, int]
    interaction: int
    view: int
    pick_focus_b: bool
    timeline_fraction: float
    angles: dict[str, int]
    preset: str
    scene: PreparedVolumeScene | None = None
    preview: tuple[np.ndarray, CameraPose | None] | None = None


@dataclass(frozen=True)
class _LivePreview:
    scene: PreparedVolumeScene
    camera: CameraExportConfig
    frames: list[np.ndarray]
    fps: float


class DeepSpaceWorkbench(QMainWindow):
    _batch_update = Signal(int, int, object, str, str)

    def __init__(self, *, cache_root: Path | None = None, preset_path: Path | None = None) -> None:
        super().__init__()
        self._cache_root = cache_root or Path(os.environ.get("DEEPSPACE3D_WORKBENCH_CACHE", CACHE_ROOT))
        self._presets = UserPresets(preset_path)
        self._autosave_timer = QTimer(self)
        self._autosave_timer.setSingleShot(True)
        self._autosave_timer.setInterval(650)
        self._autosave_timer.timeout.connect(self._autosave)
        self._detail_timer = QTimer(self)
        self._detail_timer.setSingleShot(True)
        self._detail_timer.setInterval(180)
        self._detail_timer.timeout.connect(self._refresh_detail_preview)
        self._last_saved_state = None
        self._progress_start = monotonic()
        self._seconds_per_unit = None
        self._previous_progress = None
        self.setWindowTitle("DeepSpace3D · 工作台")
        self.resize(1400, 860)
        self.setMinimumSize(1160, 720)
        theme.load_offscreen_fonts()
        self.setStyleSheet(theme.STYLE)
        self.setWindowIcon(theme.icon("brand", theme.CYAN, 32))
        self.setAcceptDrops(True)
        self.sample_path: Path | None = None
        self.starless_path: Path | None = None
        self.stars_path: Path | None = None
        self.depth_map_path: Path | None = None
        self.thickness_map_path: Path | None = None
        self.scene: PreparedVolumeScene | None = None
        self._built_cfg: VolumeSceneConfig | None = None
        self._camera_preview: tuple[np.ndarray, CameraPose | None] | None = None
        self._preview_settings: tuple[CameraExportConfig, float] | None = None
        self._source_preview: np.ndarray | None = None
        self._detected_target: str | None = None
        self._live_cache: _LivePreview | None = None
        self._live_cancel: Event | None = None
        self._build_cancel: Event | None = None
        self._retiring_builds: set[_Job] = set()
        self._build_lock = Lock()
        self._live_started = 0.0
        self._live_start_timeline = 0
        self._live_timer = QTimer(self)
        self._live_timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._live_timer.timeout.connect(self._show_live_frame)
        self._explore_camera: FreeExploreCamera | None = None
        self._explore_resources = ExitStack()
        self._explore_renderer = self._explore_config = None
        self._explore_keys: set[str] = set()
        self._explore_cursor: QPointF | None = None
        self._explore_delta = QPointF()
        self._explore_timer = QTimer(self)
        self._explore_timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._explore_timer.setInterval(22)
        self._explore_timer.timeout.connect(self._explore_tick)
        self._explore_settle_timer = QTimer(self)
        self._explore_settle_timer.setSingleShot(True)
        self._explore_settle_timer.setInterval(210)
        self._explore_settle_timer.timeout.connect(self._render_settled_explore)
        self._explore_last_tick = 0.0
        self._explore_display_pose = None
        self._snapshots: dict[str, _TuningSnapshot] = {}
        self._active_snapshot: str | None = None
        self._restoring_snapshot = False
        self._batch_cancel_event: Event | None = None
        self._batch_pause_event: Event | None = None
        self._batch_state_path = self._cache_root / "batch" / "queue_state.json"
        self._focus_points: tuple[tuple[float, float], ...] = ()
        self._focus_arc_bows: tuple[float, ...] = ()
        self._hardware_recommendation = None
        self._gpu_name = ""
        self._batch_update.connect(self._batch_progress)
        self._edit_history: list[tuple[LocalEdit, ...]] = [()]
        self._edit_index = 0
        self._applied_edits: tuple[LocalEdit, ...] = ()
        self._stroke: list[LocalEdit] = []
        self._manual_focus: tuple[float, float] | None = None
        self._manual_focus_b: tuple[float, float] | None = None
        self._input_aspect = 1.0
        self._output_dir = _ROOT / CameraExportConfig().out_dir
        self._project_path: Path | None = None
        self._scene_defaults = VolumeSceneConfig(Path(), discover_sample_layers=False)
        self._durations = _DURATIONS
        self._fps = _FPS
        self._job: _Job | None = None
        self._receive_result: Callable[[object], None] | None = None
        self._close_when_idle = False
        self._angle_mode = "arc"
        self._angles = {
            "arc": round(TARGET_PROFILES["emission"].orbit_deg), "hd_cloud": 22, "volume_r5": 360,
            "starship_voyage": STARSHIP_SWEEP_DEG,
        }

        central = QWidget()
        layout = QHBoxLayout(central)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self.setCentralWidget(central)
        workspace = self._preview_panel()
        drawer = self._control_panel()
        layout.addWidget(self._navigation_rail())
        self.splitter = QSplitter(Qt.Orientation.Horizontal)
        self.splitter.setChildrenCollapsible(False)
        self.splitter.setHandleWidth(2)
        self.splitter.addWidget(drawer)
        self.splitter.addWidget(workspace)
        self.splitter.setStretchFactor(1, 1)
        self.splitter.setSizes([360, 970])
        layout.addWidget(self.splitter, 1)
        self.statusBar().setSizeGripEnabled(False)
        self.quality_label = QLabel()
        self.quality_label.setWordWrap(True)
        self.quality_label.setObjectName("warning")
        self.quality_label.hide()
        self.statusBar().addPermanentWidget(self.quality_label)
        self.restore_session_button = QPushButton("恢复上次会话")
        self.restore_session_button.clicked.connect(self._recover_session)
        self.statusBar().addPermanentWidget(self.restore_session_button)
        self._refresh_recovery()
        self._reload_presets()
        self._sync_actions()
        self._update_focus_status()
        self.statusBar().showMessage("请选择素材")
        for widget in (*self._grade_sliders, self.dolly, self.orbit, self.duration,
                       self.custom_width, self.custom_height):
            widget.valueChanged.connect(self._schedule_autosave)
        for widget in (self.aspect_preset, self.output_width, self.camera_mode):
            widget.currentIndexChanged.connect(self._schedule_autosave)
        self.also_export_1080p.toggled.connect(self._schedule_autosave)
        for widget in (self.dolly, self.orbit, self.duration):
            widget.valueChanged.connect(self._refresh_route)
        self.camera_mode.currentIndexChanged.connect(self._refresh_route)
        self.control_tabs.currentChanged.connect(self._tab_changed)
        self._update_crop_overlay()
        self._show_step(0)
        theme.dark_title_bar(self)

    def _schedule_autosave(self) -> None:
        if self.sample_path is not None:
            self._autosave_timer.start()

    def _autosave(self) -> None:
        if self.sample_path is None or not self.sample_path.exists():
            return
        state = ProjectState(replace(self._scene_settings(), local_edits=self.local_edits), self._camera_config())
        try:
            path = autosave_path(self._cache_root)
            if state != self._last_saved_state or not path.is_file():
                save_project(path, state)
                self._last_saved_state = state
        except (ValueError, OSError) as exc:
            self.statusBar().showMessage(f"自动保存失败 · {exc}")

    def _refresh_recovery(self) -> None:
        try:
            recoverable = self.sample_path is None and load_recoverable_session(autosave_path(self._cache_root))
            self.restore_session_button.setVisible(bool(recoverable))
        except (ValueError, OSError):
            self.restore_session_button.hide()

    def _recover_session(self) -> None:
        self._open_project_path(autosave_path(self._cache_root))

    def _check_hint(self) -> None:
        hint = self.astrometry_hint.text().strip()
        if hint and resolve_target_hint(hint) is None:
            self.statusBar().showMessage("无法识别提示，请输入天体名或赤经、赤纬，如 M42 或 83.82,-5.39")

    def _refresh_route(self) -> None:
        if self.view_selector.currentData() == "camera_route":
            self._refresh_canvas()

    def _show_quality(self, metrics: dict | None = None) -> None:
        warnings = inspect_scene_quality(self.scene, metrics) if self.scene is not None else []
        self.quality_label.setVisible(bool(warnings))
        if warnings:
            more = f"（共 {len(warnings)} 项）" if len(warnings) > 1 else ""
            self.quality_label.setText(warnings[0] + more)
            self.quality_label.setToolTip("\n".join(warnings))

    def _reload_presets(self) -> None:
        try:
            names = self._presets.names("reconstruction")
            templates = self._presets.names("camera")
        except (ValueError, OSError) as exc:
            self.statusBar().showMessage(f"读取用户预设失败 · {exc}")
            names, templates = [], []
        selected = self.preset_combo.currentData()
        selected_template = self.template_combo.currentData()
        for i in reversed(range(self.preset_combo.count())):
            if self.preset_combo.itemData(i).startswith("user:"):
                self.preset_combo.removeItem(i)
        for name in names:
            self.preset_combo.addItem(name, "user:" + name)
        self.template_combo.clear()
        for name in templates:
            self.template_combo.addItem(name, name)
        if self.preset_combo.findData(selected) >= 0:
            self.preset_combo.setCurrentIndex(self.preset_combo.findData(selected))
        else:
            self.preset_combo.setCurrentIndex(0)
        if templates:
            self.template_combo.setCurrentIndex(max(0, self.template_combo.findData(selected_template)))
        self._sync_named_actions()

    def _sync_named_actions(self) -> None:
        self.delete_preset_action.setEnabled((self.preset_combo.currentData() or "").startswith("user:"))
        self.apply_template_action.setEnabled(self.template_combo.currentIndex() >= 0)
        self.delete_template_action.setEnabled(self.template_combo.currentIndex() >= 0)

    def _save_named(self, kind: str) -> None:
        title = "存为预设" if kind == "reconstruction" else "保存镜头模板"
        name, ok = QInputDialog.getText(self, title, "名称")
        name = name.strip()
        if not ok or not name:
            return
        try:
            self._presets.save(kind, name, ProjectState(self._scene_settings(), self._camera_config()))
            self._reload_presets()
            if kind == "camera":
                _select_data(self.template_combo, name)
            else:
                _select_data(self.preset_combo, "user:" + name, name)
            self.statusBar().showMessage(f"已保存 · {name}")
        except (ValueError, OSError) as exc:
            self._job_error(str(exc))

    def _selected_name(self, kind: str) -> str | None:
        if kind == "camera":
            return self.template_combo.currentData()
        key = self.preset_combo.currentData()
        return key[5:] if key and key.startswith("user:") else None

    def _delete_named(self, kind: str) -> None:
        name = self._selected_name(kind)
        if name is None:
            return
        try:
            self._presets.delete(kind, name)
            self._reload_presets()
            self.statusBar().showMessage(f"已删除 · {name}")
        except (ValueError, OSError, KeyError) as exc:
            self._job_error(str(exc))

    def _apply_named(self, kind: str) -> None:
        name = self._selected_name(kind)
        if name is None:
            return
        try:
            state = self._presets.apply(kind, name, ProjectState(self._scene_settings(), self._camera_config()))
            if kind == "reconstruction":
                self._restore_scene_settings(state.scene_config)
                _select_data(self.preset_combo, "user:" + name, name)
            self._restore_camera_settings(state.camera_config)
            self._camera_preview = None
            self._refresh_canvas()
            self._update_focus_status()
            self.statusBar().showMessage(f"已套用 · {name}")
        except (ValueError, KeyError, TypeError, OSError) as exc:
            self._job_error(str(exc))

    def _export_maps(self) -> None:
        directory = QFileDialog.getExistingDirectory(self, "导出中间图", str(self._output_dir))
        scene = self.scene
        if directory and scene is not None:
            self._start_job(lambda _: export_intermediate_maps(scene, directory),
                            lambda result: self.statusBar().showMessage(f"已导出 {len(result)} 张中间图"),
                            "导出中间图")

    def _tab_changed(self, index: int) -> None:
        step = self.scene_pages.currentIndex() if index == 0 else index + 1
        self._update_step_heading(step)
        if index == 2:
            self._load_hardware()
            self._update_cache_label()

    def _load_hardware(self) -> None:
        if self._hardware_recommendation is not None:
            return
        profile = detect_hardware_profile()
        rec = self._hardware_recommendation = recommend_settings(profile)
        vram = f"{profile.vram_gb:.1f} GB" if profile.vram_gb is not None else "显存未知"
        ram = f"{profile.ram_gb:.0f} GB" if profile.ram_gb is not None else "未知"
        size = {3840: "4K", 2560: "1440p", 1920: "1080p"}[rec.output_width]
        self._gpu_name = (profile.gpu_name or "").removeprefix("NVIDIA GeForce ")
        self._update_scene_summary()
        self.hardware_summary.setText(f"{profile.gpu_name or 'GPU 未识别'} · {vram} / 内存 {ram}\n"
                                      f"推荐高清云层 {size} · {rec.depth_samples} 层 · 预览 {rec.preview_width}px")
        self.hardware_summary.setToolTip(f"CPU 逻辑核心数 {profile.cpu_cores}")
        self._update_export_hint()

    def _apply_hardware(self) -> None:
        self._load_hardware()
        rec = self._hardware_recommendation
        _select_data(self.engine, rec.engine)
        _select_data(self.depth_samples, rec.depth_samples)
        _select_data(self.output_width, rec.output_width)
        _select_data(self.preview_width, rec.preview_width)
        self.statusBar().showMessage("已应用硬件推荐设置")

    def _update_export_hint(self) -> None:
        rec = self._hardware_recommendation
        self.export_hint.setVisible(rec is not None and self.output_width.currentData() > rec.output_width)

    def _update_cache_label(self) -> None:
        usage = cache_usage(self._cache_root)
        self.cache_label.setText(f"缓存占用：{usage.total_bytes / 1e6:.1f} MB / 5.0 GB")
        self.cache_label.setToolTip(f"占比 {usage.fraction:.1%} · 已识别可再生缓存 {usage.reproducible_bytes / 1e6:.1f} MB")

    def _clean_cache(self) -> None:
        def finished(result):
            self._update_cache_label()
            self._refresh_recovery()
            self.statusBar().showMessage(f"已释放 {result.freed_bytes / 1e6:.2f} MB")
            self.cache_label.setToolTip(self.cache_label.toolTip() + "\n" + "、".join(result.retained))

        active = (self._cache_root / "autosave",) if self.sample_path else ()
        self._start_job(lambda _: clean_reproducible_cache(self._cache_root, active_paths=active),
                        finished, "清理可再生缓存")

    def _project_toolbar(self) -> QWidget:
        bar = QWidget()
        bar.setObjectName("topbar")
        bar.setFixedHeight(44)
        row = QHBoxLayout(bar)
        row.setContentsMargins(12, 0, 12, 0)
        row.setSpacing(6)
        self.filename_label = _FileLabel("未载入素材")
        self.filename_label.setObjectName("filename")
        self.target_badge = QLabel()
        self.target_badge.setObjectName("badge")
        self.target_badge.hide()
        self.scene_summary = QLabel("等待素材")
        self.scene_summary.setObjectName("summary")
        self.status_dot = QLabel("●")
        self.status_dot.setObjectName("statusDot")
        row.addWidget(self.filename_label)
        row.addWidget(self.target_badge, 0, Qt.AlignmentFlag.AlignVCenter)
        row.addStretch()
        row.addWidget(self.status_dot)
        row.addWidget(self.scene_summary)
        row.addSpacing(4)
        self.quick_open = QPushButton("打开工程")
        self.quick_save = QPushButton("保存工程")
        self.quick_web = QPushButton("导出网页 3D")
        self.quick_mp4 = QPushButton("导出 MP4")
        self.quick_mp4.setObjectName("primary")
        for button in (self.quick_open, self.quick_save, self.quick_web, self.quick_mp4):
            row.addWidget(button)
        return bar

    def _preview_panel(self) -> QWidget:
        panel = QWidget()
        panel.setObjectName("workspace")
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self._project_toolbar())
        body = QVBoxLayout()
        body.setContentsMargins(10, 8, 10, 8)
        body.setSpacing(8)
        layout.addLayout(body, 1)
        self.interaction_mode = _combo([("选焦点", "focus"), ("深度笔刷", "brush")])
        self.interaction_mode.setAccessibleName("画布操作")
        self.interaction_mode.currentIndexChanged.connect(self._interaction_changed)
        self.view_selector = _combo([("星云预览", "preview"), ("深度图", "depth"), ("暗尘埃掩膜", "dust"),
                                     ("厚度图", "thickness"), ("恒星距离分布", "star_distance"),
                                     ("镜头路线预览", "camera_route")])
        self.view_selector.setAccessibleName("画布视图")
        self.view_selector.currentIndexChanged.connect(self._refresh_canvas)
        self.preview = FocusPreviewWidget()
        self.preview.focus_picked.connect(self._pick_focus)
        self.preview.focus_b_picked.connect(self._pick_focus_b)
        self.preview.marker_dragged.connect(self._move_focus)
        self.preview.bows_edited.connect(self._set_arc_bows)
        self.preview.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self.preview.brush_pressed.connect(self._start_stroke)
        self.preview.brush_moved.connect(self._extend_stroke)
        self.preview.brush_released.connect(self._finish_stroke)
        body.addWidget(self.preview, 1)
        overlay = QVBoxLayout(self.preview)
        overlay.setContentsMargins(0, 8, 0, 0)
        self.canvas_tools = QFrame()
        self.canvas_tools.setObjectName("floating")
        tools = QHBoxLayout(self.canvas_tools)
        tools.setContentsMargins(6, 4, 6, 4)
        tools.setSpacing(2)
        self.mode_buttons = QButtonGroup(self)
        for index, glyph in enumerate(("focus", "sculpt")):
            button = QPushButton(self.interaction_mode.itemText(index))
            button.setIcon(theme.icon(glyph))
            button.setCheckable(True)
            self.mode_buttons.addButton(button, index)
            tools.addWidget(button)
        self.mode_buttons.button(0).setChecked(True)
        self.mode_buttons.idClicked.connect(self.interaction_mode.setCurrentIndex)
        self.interaction_mode.currentIndexChanged.connect(lambda i: self.mode_buttons.button(i).setChecked(True))
        self.quick_view = theme.DarkComboBox()
        self.quick_view.setAccessibleName("辅助视图")
        self.quick_view.setModel(self.view_selector.model())
        self.quick_view.currentIndexChanged.connect(self.view_selector.setCurrentIndex)
        self.view_selector.currentIndexChanged.connect(self.quick_view.setCurrentIndex)
        tools.addWidget(self.quick_view)
        self.safe_frame = QPushButton("安全框")
        self.safe_frame.setIcon(theme.icon("frame"))
        self.safe_frame.setCheckable(True)
        self.safe_frame.setChecked(True)
        self.safe_frame.setToolTip("显示所选画幅的安全框")
        self.safe_frame.toggled.connect(self._update_crop_overlay)
        tools.addWidget(self.safe_frame)
        overlay.addWidget(self.canvas_tools, 0, Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop)
        overlay.addStretch()
        self.view_legend = QLabel()
        self.view_legend.setObjectName("legend")
        self.view_legend.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.view_legend.hide()
        body.addWidget(self.view_legend)
        self.transport = QWidget()
        self.transport.setObjectName("transport")
        self.transport.setFixedHeight(46)
        actions = QHBoxLayout(self.transport)
        actions.setContentsMargins(8, 0, 10, 0)
        self.timeline = _slider(0, _DURATIONS[1] * _FPS - 1, 0)
        self.timeline.setAccessibleName("预览时间轴")
        # Keep the original percentage and camera phase available as tooltips.
        self.timeline_value = QLabel("0%", self.transport)
        self.timeline_middle = QLabel("镜头中段", self.transport)
        self.timeline_value.hide()
        self.timeline_middle.hide()
        self.timecode = QLabel("00:00.0 / 00:10.0")
        self.timecode.setObjectName("timecode")
        self.timeline.valueChanged.connect(self._timeline_changed)
        self.timeline.sliderReleased.connect(self._request_preview)
        self.focus_status = QLabel()
        self.focus_status.setObjectName("muted")
        self.focus_status.setWordWrap(True)
        self.preview_button = QPushButton("预览当前帧")
        self.preview_button.clicked.connect(self._request_preview)
        self.play_preview_button = QPushButton("动态预览")
        self.play_preview_button.setObjectName("primary")
        self.play_preview_button.clicked.connect(self._toggle_live_preview)
        actions.addWidget(self.play_preview_button)
        actions.addWidget(self.preview_button)
        self.explore_button = QPushButton("WASD 自由探索")
        self.explore_button.setIcon(theme.icon("explore", theme.TEAL))
        self.explore_button.setCheckable(True)
        self.explore_button.toggled.connect(self._toggle_explore)
        actions.addWidget(self.explore_button)
        actions.addSpacing(4)
        timeline_column = QVBoxLayout()
        timeline_column.setContentsMargins(0, 0, 0, 2)
        timeline_column.setSpacing(0)
        timeline_column.addWidget(self.timeline, 1)
        timeline_column.addWidget(self.timeline_middle, alignment=Qt.AlignmentFlag.AlignHCenter)
        actions.addLayout(timeline_column, 1)
        actions.addWidget(self.timecode)
        body.addWidget(self.transport)
        self.explore_bar = QWidget()
        self.explore_bar.setObjectName("transport")
        self.explore_bar.setFixedHeight(46)
        controls = QHBoxLayout(self.explore_bar)
        controls.setContentsMargins(9, 0, 9, 0)
        hint = QLabel("WASD · Q/E · 拖拽 · Shift · R")
        hint.setToolTip("WASD 移动 · Q/E 升降 · 拖拽转视角 · Shift 加速 · R 回原位")
        controls.addWidget(hint, 1)
        self.explore_safe = QCheckBox("安全边界保护")
        self.explore_safe.setChecked(True)
        self.explore_safe.toggled.connect(self._explore_set_safe)
        controls.addWidget(self.explore_safe)
        self.explore_reset = QPushButton("重置视角")
        self.explore_reset.clicked.connect(self._explore_home)
        controls.addWidget(self.explore_reset)
        self.explore_save = QPushButton("保存当前截图")
        self.explore_save.clicked.connect(self._explore_screenshot)
        controls.addWidget(self.explore_save)
        exit_explore = QPushButton("退出探索")
        exit_explore.setObjectName("primary")
        exit_explore.clicked.connect(self.explore_button.click)
        controls.addWidget(exit_explore)
        self.explore_bar.hide()
        body.addWidget(self.explore_bar)
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 1)
        self.progress_bar.setValue(0)
        self.progress_bar.setFixedHeight(3)
        self.progress_bar.setTextVisible(False)
        layout.addWidget(self.progress_bar)
        return panel

    def _navigation_rail(self) -> QWidget:
        rail = QWidget()
        rail.setObjectName("rail")
        rail.setFixedWidth(68)
        layout = QVBoxLayout(rail)
        layout.setContentsMargins(0, 0, 0, 8)
        layout.setSpacing(3)
        brand = QLabel()
        brand.setAlignment(Qt.AlignmentFlag.AlignCenter)
        brand.setFixedHeight(44)
        brand.setPixmap(theme.icon("brand", theme.CYAN, 28).pixmap(28, 28))
        layout.addWidget(brand)
        layout.addSpacing(12)
        self.step_buttons = QButtonGroup(self)
        for index, (label, title, glyph) in enumerate(_STEPS):
            button = QToolButton()
            button.setObjectName("nav")
            button.setText(label)
            button.setToolTip(title)
            button.setCheckable(True)
            button.setIcon(theme.icon(glyph, size=24))
            button.setIconSize(QSize(24, 24))
            button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextUnderIcon)
            button.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            button.setFixedHeight(64)
            self.step_buttons.addButton(button, index)
            layout.addWidget(button)
        self.step_buttons.idClicked.connect(self._show_step)
        layout.addStretch()
        for label, glyph, target in (("硬件", "hardware", self.hardware_group), ("缓存", "cache", self.cache_group)):
            button = QToolButton()
            button.setObjectName("system")
            button.setText(label)
            button.setToolTip(label)
            button.setIcon(theme.icon(glyph))
            button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextUnderIcon)
            button.setFixedHeight(49)
            button.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            button.clicked.connect(lambda checked=False, target=target: self._show_system_group(target))
            layout.addWidget(button)
        return rail

    def _show_system_group(self, group: QWidget) -> None:
        self._show_step(3)
        self.export_scroll.ensureWidgetVisible(group, 0, 8)
        group.setFocus(Qt.FocusReason.ShortcutFocusReason)

    @staticmethod
    def _drawer_scroll() -> tuple[QScrollArea, QVBoxLayout]:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        panel = QWidget()
        panel.setObjectName("drawerPage")
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(10, 0, 10, 10)
        layout.setSpacing(9)
        scroll.setWidget(panel)
        return scroll, layout

    def _control_panel(self) -> QWidget:
        panel = QWidget()
        panel.setObjectName("drawer")
        panel.setMinimumWidth(340)
        panel.setMaximumWidth(440)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        brand = QLabel("DeepSpace3D")
        brand.setObjectName("wordmark")
        brand.setFixedHeight(44)
        layout.addWidget(brand)
        heading = QHBoxLayout()
        heading.setContentsMargins(14, 12, 16, 11)
        self.step_title = QLabel()
        self.step_title.setObjectName("stepTitle")
        self.step_count = QLabel()
        self.step_count.setObjectName("stepCount")
        heading.addWidget(self.step_title, 1)
        heading.addWidget(self.step_count)
        layout.addLayout(heading)
        # Existing integrations address camera/export as tabs 1/2.
        self.control_tabs = QTabWidget()
        self.control_tabs.tabBar().hide()
        self.scene_pages = QStackedWidget()
        material, material_layout = self._drawer_scroll()
        sculpt, sculpt_layout = self._drawer_scroll()
        camera, camera_layout = self._drawer_scroll()
        self.export_scroll, export_layout = self._drawer_scroll()
        self.scene_pages.addWidget(material)
        self.scene_pages.addWidget(sculpt)
        self.control_tabs.addTab(self.scene_pages, "场景与深度")
        self.control_tabs.addTab(camera, "运镜与调色")
        self.control_tabs.addTab(self.export_scroll, "导出与批量")
        layout.addWidget(self.control_tabs, 1)
        self._scene_controls(material_layout)
        sculpt_layout.addWidget(self._sculpt_controls())
        self.maps_button = QPushButton("导出中间图…")
        self.maps_button.setToolTip("导出高清云层场景的无星图、恒星图、深度、厚度与尘埃掩膜")
        self.maps_button.clicked.connect(self._export_maps)
        sculpt_layout.addWidget(self.maps_button)
        sculpt_layout.addStretch()
        self._camera_controls(camera_layout)
        self._export_controls(export_layout)
        self.quick_open.clicked.connect(self.open_project_button.click)
        self.quick_save.clicked.connect(self.save_project_button.click)
        self.quick_mp4.clicked.connect(self.export_button.click)
        self.quick_web.clicked.connect(self.web_export_button.click)
        self.build_footer = QWidget()
        self.build_footer.setObjectName("buildFooter")
        footer = QVBoxLayout(self.build_footer)
        footer.setContentsMargins(10, 8, 10, 10)
        self.cancel_build_button = QPushButton("取消构建")
        self.cancel_build_button.setObjectName("primary")
        self.cancel_build_button.clicked.connect(self._cancel_build)
        for button in (self.build_button, self.cancel_build_button):
            button.setFixedHeight(36)
            footer.addWidget(button)
        layout.addWidget(self.build_footer)
        return panel

    def _show_step(self, step: int) -> None:
        if step < 2:
            self.scene_pages.setCurrentIndex(step)
        self.control_tabs.setCurrentIndex((0, 0, 1, 2)[step])
        if step == 2:
            self._control_tab_clicked(1)
        self._update_step_heading(step)

    def _update_step_heading(self, step: int) -> None:
        self.step_buttons.button(step).setChecked(True)
        self.step_title.setText(_STEPS[step][1])
        self.step_count.setText(f"{step + 1:02} / 04")
        self.build_footer.setVisible(step == 0 or self._build_cancel is not None)

    def _control_tab_clicked(self, index: int) -> None:
        if index == 1 and self._job is None and self._explore_camera is None:
            self.interaction_mode.setCurrentIndex(0)

    def _scene_controls(self, layout: QVBoxLayout) -> None:
        self.input_group = QGroupBox("素材输入")
        source = QVBoxLayout(self.input_group)
        self.source_label = QLabel("尚未选择")
        self.source_label.setObjectName("muted")
        self.source_label.setWordWrap(True)
        main_input = QHBoxLayout()
        for label, is_dir in (("选择单张深空照片", False), ("选择样本目录", True)):
            button = QPushButton(label)
            button.clicked.connect(lambda checked=False, is_dir=is_dir: self._choose_source(is_dir))
            main_input.addWidget(button)
        source.addLayout(main_input)
        self.compose_button = QPushButton("多通道合成 (LRGB/SHO)…")
        self.compose_button.clicked.connect(self._choose_channels)
        source.addWidget(self.compose_button)
        source_summary = QHBoxLayout()
        source_summary.addWidget(self.source_label, 1)
        self.clear_source_button = QPushButton("清除素材")
        self.clear_source_button.clicked.connect(lambda: self._source_loaded(None, None))
        source_summary.addWidget(self.clear_source_button)
        source.addLayout(source_summary)
        self._layer_labels: dict[str, QLabel] = {}
        self._layer_clear_buttons: dict[str, QPushButton] = {}
        advanced = QPushButton("可选图层")
        advanced.setIcon(theme.icon("right", size=12))
        advanced.setIconSize(QSize(12, 12))
        advanced.setObjectName("fold")
        advanced.setCheckable(True)
        source.addWidget(advanced)
        layers_panel = QWidget()
        layers_layout = QVBoxLayout(layers_panel)
        layers_layout.setContentsMargins(0, 0, 0, 0)
        layers_panel.hide()
        advanced.toggled.connect(layers_panel.setVisible)
        advanced.toggled.connect(lambda on: advanced.setIcon(theme.icon("down" if on else "right", size=12)))
        source.addWidget(layers_panel)
        for kind, caption in (("starless", "无星图"), ("stars", "恒星图"),
                              ("depth_map", "深度图"), ("thickness_map", "厚度图")):
            row = QHBoxLayout()
            choose = QPushButton(f"{caption}…")
            label = QLabel("未选择")
            label.setTextFormat(Qt.TextFormat.PlainText)
            label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
            clear = QPushButton("清除")
            clear.setAccessibleName(f"清除{caption}")
            choose.clicked.connect(partial(self._choose_layer, kind, caption))
            clear.clicked.connect(partial(self._set_layer_path, kind, None))
            row.addWidget(choose)
            row.addWidget(label, 1)
            row.addWidget(clear)
            self._layer_labels[kind], self._layer_clear_buttons[kind] = label, clear
            layers_layout.addLayout(row)
        layout.addWidget(self.input_group)

        self.build_group = QGroupBox("3D 体积重建")
        build = self.build_form = QFormLayout(self.build_group)
        self.target_type = _combo([("自动识别", "auto"), *[
            ("孤立遗迹" if key == "remnant" else profile.label, key) for key, profile in TARGET_PROFILES.items()
        ]])
        self.target_type.setAccessibleName("天体类型")
        self.target_type.currentIndexChanged.connect(self._target_type_changed)
        build.addRow("天体类型", self.target_type)
        self.engine = _combo([("高清云层", "hd_cloud"), ("体素体积", "volume_r5")])
        self.depth_range = _slider(0, 150, 85)
        self.cloud_thickness = _slider(0, 60, 24)
        self.depth_samples = _combo([(str(count), count) for count in (12, 16, 24)], selected=1)
        self.depth_range.setAccessibleName("深度强度")
        self.cloud_thickness.setAccessibleName("云层厚度")
        self.volume_mode = _combo([(mode, mode) for mode in VOLUME_MODES])
        self.grid_quality = _combo([
            ("快速预览 (224×80)", (224, 80)), ("标准 (320×88)", (320, 88)), ("高清 (384×96)", (384, 96)),
        ], selected=1)
        self.use_gaia = QCheckBox("启用 ASTAP、Gaia DR3 与 Hipparcos")
        self.use_gaia.setChecked(True)
        for widget in (self.volume_mode, self.grid_quality, self.depth_samples):
            widget.currentIndexChanged.connect(self._build_settings_changed)
        self.engine.currentIndexChanged.connect(self._engine_changed)
        depth_value, thickness_value = QLabel("0.85"), QLabel("0.24")
        self.depth_range.valueChanged.connect(lambda value: depth_value.setText(f"{value / 100:.2f}"))
        self.cloud_thickness.valueChanged.connect(lambda value: thickness_value.setText(f"{value / 100:.2f}"))
        self.depth_range.valueChanged.connect(self._build_settings_changed)
        self.cloud_thickness.valueChanged.connect(self._build_settings_changed)
        self.use_gaia.toggled.connect(self._build_settings_changed)
        self.build_button = QPushButton("构建 3D 场景")
        self.build_button.setObjectName("primary")
        self.build_button.clicked.connect(self._request_build)
        preset_row = QHBoxLayout()
        self.preset_combo = _combo([("当前天体默认", "target_default"), *[
            (preset.name, key) for key, preset in BUILTIN_PRESETS.items()
        ]])
        self.apply_preset_button = QPushButton("套用预设")
        self.apply_preset_button.clicked.connect(self._apply_preset)
        build.addRow("风格预设", self.preset_combo)
        self.build_button.setIcon(theme.icon("cube", theme.INK))
        preset_row.addWidget(self.apply_preset_button)
        manage = QPushButton("管理")
        menu = QMenu(manage)
        self.save_preset_action = menu.addAction("存为预设", partial(self._save_named, "reconstruction"))
        self.delete_preset_action = menu.addAction("删除预设", partial(self._delete_named, "reconstruction"))
        manage.setMenu(menu)
        preset_row.addWidget(manage)
        self.preset_combo.currentIndexChanged.connect(self._sync_named_actions)
        build.addRow("", preset_row)
        build.addRow("引擎", self.engine)
        self.depth_range_row = _slider_row(self.depth_range, depth_value)
        self.cloud_thickness_row = _slider_row(self.cloud_thickness, thickness_value)
        build.addRow("深度强度", self.depth_range_row)
        build.addRow("云层厚度", self.cloud_thickness_row)
        build.addRow("采样层数", self.depth_samples)
        build.addRow("模式", self.volume_mode)
        build.addRow("网格精度", self.grid_quality)
        build.setRowVisible(self.volume_mode, False)
        build.setRowVisible(self.grid_quality, False)
        build.addRow(self.use_gaia)
        self.astrometry_hint = QLineEdit()
        self.astrometry_hint.setAccessibleName("天体名/坐标提示（可选）")
        self.astrometry_hint.setToolTip("可选 · 输入天体名、十进制度或时分秒坐标，辅助 ASTAP 定位")
        self.astrometry_hint.setPlaceholderText("如 M42 / NGC7000 / 83.82,-5.39")
        self.astrometry_hint.textChanged.connect(self._build_settings_changed)
        self.astrometry_hint.editingFinished.connect(self._check_hint)
        build.addRow("天体名/坐标", self.astrometry_hint)
        layout.addWidget(self.build_group)
        layout.addStretch()

    def _camera_controls(self, layout: QVBoxLayout) -> None:
        self.camera_group = QGroupBox("镜头与焦点")
        camera = QFormLayout(self.camera_group)
        self.camera_mode = _combo([
            ("椭圆横掠 (elliptical)", "elliptical"),
            ("深邃直推 (push_in)", "push_in"),
            ("孤立天体弧绕 (turntable)", "turntable"),
            ("S 形滑翔 (s_glide)", "s_glide"),
            ("双焦点巡航 (dual_focus)", "dual_focus"),
            ("多焦点巡航 (multi_focus)", "multi_focus"),
            ("轻柔呼吸视差 (breathe)", "breathe"),
            ("星际飞船穿越 (starship_voyage)", "starship_voyage"),
        ])
        default = TARGET_PROFILES["emission"]
        self.dolly = _slider(15, 60, round(default.dolly_fraction * 100))
        self.orbit = _slider(0, 30, round(default.orbit_deg))
        self.duration = _slider(0, len(_DURATIONS) - 1, 1)
        self.dolly.setAccessibleName("推进深度")
        self.orbit.setAccessibleName("弧线角度")
        self.duration.setAccessibleName("时长")
        dolly_value = QLabel(f"{self.dolly.value() / 100:.2f}")
        orbit_value, self.duration_value = QLabel(f"{self.orbit.value()}°"), QLabel("10s")
        self.dolly.valueChanged.connect(lambda value: dolly_value.setText(f"{value / 100:.2f}"))
        self.orbit.valueChanged.connect(lambda value: orbit_value.setText(f"{value}°"))
        self.dolly.valueChanged.connect(lambda _: self._stop_live_preview())
        self.orbit.valueChanged.connect(lambda _: self._stop_live_preview())
        self.duration.valueChanged.connect(self._update_timeline_duration)
        self.camera_mode.currentIndexChanged.connect(self._camera_mode_changed)
        self.reset_focus_button = QPushButton("重置自动焦点")
        self.reset_focus_button.clicked.connect(self._reset_focus)
        self.pick_focus_button = QPushButton("选焦点 A")
        self.pick_focus_button.setCheckable(True)
        self.pick_focus_button.toggled.connect(self._focus_picker_changed)
        self.pick_focus_button.hide()
        self.focus_hint = QLabel("点击预览图设置焦点")
        self.focus_hint.setObjectName("muted")
        camera.addRow("运镜", self.camera_mode)
        camera.addRow("推进深度", _slider_row(self.dolly, dolly_value))
        camera.addRow("弧线角度", _slider_row(self.orbit, orbit_value))
        camera.addRow("时长", _slider_row(self.duration, self.duration_value))
        self.aspect_preset = _combo(list(zip(
            ("原图比例", "16:9 横屏", "9:16 竖屏", "1:1 方形", "21:9 (超宽银幕)"), ASPECT_PRESETS, strict=True,
        )))
        self.aspect_preset.addItem("自定义比例", "custom")
        self.aspect_preset.currentIndexChanged.connect(self._aspect_changed)
        camera.addRow("画幅比例", self.aspect_preset)
        self.custom_ratio_row = QWidget()
        ratio = QHBoxLayout(self.custom_ratio_row)
        ratio.setContentsMargins(0, 0, 0, 0)
        self.custom_width, self.custom_height = QDoubleSpinBox(), QDoubleSpinBox()
        for box, label, initial in ((self.custom_width, "宽", 2.39), (self.custom_height, "高", 1)):
            box.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
            box.setMinimumWidth(112)
            box.setDecimals(6)
            box.setRange(0.000001, 1_000_000)
            box.setValue(initial)
            box.setAccessibleName("自定义画幅" + label)
            box.valueChanged.connect(self._aspect_changed)
            ratio.addWidget(box)
            if label == "宽":
                ratio.addWidget(QLabel("∶"))
        camera.addRow(self.custom_ratio_row)
        self.custom_ratio_row.hide()
        template_row = QHBoxLayout()
        self.template_combo = theme.DarkComboBox()
        self.template_combo.setPlaceholderText("选择已存模板")
        self.template_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        template_row.addWidget(self.template_combo, 1)
        templates = QPushButton("模板操作")
        template_menu = QMenu(templates)
        self.apply_template_action = template_menu.addAction("套用模板", partial(self._apply_named, "camera"))
        self.save_template_action = template_menu.addAction("保存镜头模板", partial(self._save_named, "camera"))
        self.delete_template_action = template_menu.addAction("删除模板", partial(self._delete_named, "camera"))
        templates.setMenu(template_menu)
        template_row.addWidget(templates)
        camera.addRow("镜头模板", template_row)
        focus_actions = QHBoxLayout()
        focus_actions.addWidget(self.reset_focus_button)
        focus_actions.addWidget(self.pick_focus_button)
        camera.addRow(focus_actions)
        self.focus_hint.setWordWrap(True)
        camera.addRow(self.focus_hint)
        self.point_panel = QWidget()
        point_layout = QVBoxLayout(self.point_panel)
        point_layout.setContentsMargins(0, 0, 0, 0)
        self.point_list = QListWidget()
        self.point_list.setAccessibleName("巡航兴趣点")
        self.point_list.currentRowChanged.connect(self._highlight_point)
        self.point_list.setFixedHeight(70)
        self.point_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        point_layout.addWidget(self.point_list)
        actions = QHBoxLayout()
        for label, action in (("删除选中", "remove"), ("上移", "up"), ("下移", "down"), ("清空", "clear")):
            button = QPushButton(label)
            button.clicked.connect(partial(self._edit_points, action))
            actions.addWidget(button)
        point_layout.addLayout(actions)
        camera.addRow(self.point_panel)
        self.reset_arc_button = QPushButton("重置弧度")
        self.reset_arc_button.clicked.connect(lambda: self._set_arc_bows(()))
        camera.addRow(self.reset_arc_button)
        self.reset_arc_button.hide()
        self.point_panel.hide()
        layout.addWidget(self.camera_group)

        self.snapshot_group = QGroupBox("方案快照 A/B")
        snapshots = QVBoxLayout(self.snapshot_group)
        row = QHBoxLayout()
        self.save_snapshot_a_button = QPushButton("存为方案 A")
        self.save_snapshot_b_button = QPushButton("存为方案 B")
        self.toggle_snapshot_button = QPushButton("切换 A↔B")
        self.save_snapshot_a_button.clicked.connect(partial(self._save_snapshot, "A"))
        self.save_snapshot_b_button.clicked.connect(partial(self._save_snapshot, "B"))
        self.toggle_snapshot_button.clicked.connect(self._toggle_snapshot)
        for button in (self.save_snapshot_a_button, self.save_snapshot_b_button, self.toggle_snapshot_button):
            row.addWidget(button)
        snapshots.addLayout(row)
        self.snapshot_status = QLabel("比较前请保存方案 A 和 B")
        self.snapshot_status.setObjectName("muted")
        snapshots.addWidget(self.snapshot_status)

        self.grade_group = QGroupBox("调色与景深")
        grade = QFormLayout(self.grade_group)
        self.exposure = _slider(50, 180, 100)
        self.contrast = _slider(60, 160, 100)
        self.saturation = _slider(0, 180, 100)
        self.dof_strength = _slider(0, 100, 0)
        self.dof_strength.setToolTip("0 保持全画幅清晰。增大时柔化远离焦点的区域。")
        self.temperature = _slider(-100, 100, 0)
        self.closeup_sharpen = _slider(0, 100, round(_WORKBENCH_GRADE.closeup_sharpen * 100))
        self.micro_filament = _slider(0, 100, round(_WORKBENCH_GRADE.micro_filament * 100))
        self._grade_sliders = (self.exposure, self.contrast, self.saturation, self.dof_strength, self.temperature,
                              self.closeup_sharpen, self.micro_filament)
        captions = ("亮度", "对比度", "饱和度", "景深强度", "色温", "近景锐化", "近景微丝")
        for caption, slider in zip(captions, self._grade_sliders, strict=True):
            slider.setAccessibleName(caption)
            value = QLabel(f"{slider.value() / 100:.2f}")
            slider.valueChanged.connect(lambda level, value=value: value.setText(f"{level / 100:.2f}"))
            slider.valueChanged.connect(self._refresh_canvas)
            grade.addRow(caption, _slider_row(slider, value))
        for slider in (self.closeup_sharpen, self.micro_filament):
            slider.valueChanged.connect(lambda: self._detail_timer.start())
        self.reset_grade_button = QPushButton("重置调色")
        self.reset_grade_button.clicked.connect(lambda: self._set_post_process(_WORKBENCH_GRADE))
        grade.addRow(self.reset_grade_button)
        layout.addWidget(self.grade_group)
        layout.addWidget(self.snapshot_group)
        layout.addWidget(self.focus_status)
        layout.addStretch()

    def _export_controls(self, layout: QVBoxLayout) -> None:
        self.export_group = QGroupBox("工程与视频")
        group = QVBoxLayout(self.export_group)
        self.export_settings = QWidget()
        export = QFormLayout(self.export_settings)
        export.setContentsMargins(0, 0, 0, 0)
        group.addWidget(self.export_settings)
        self.output_width = _combo([("1080p (1920)", 1920), ("1440p (2560)", 2560), ("4K (3840)", 3840)])
        self.output_width.currentIndexChanged.connect(self._aspect_changed)
        self.also_export_1080p = QCheckBox("同时转码 1080p 分享版（免重渲）")
        self.output_label = QLabel("outputs/ui_exports")
        self.output_label.setObjectName("muted")
        self.output_label.setWordWrap(True)
        self.output_label.setToolTip(str(self._output_dir))
        directory = QPushButton("选择输出目录")
        directory.clicked.connect(self._choose_output)
        open_output = QPushButton("打开输出目录")
        open_output.clicked.connect(self._open_output)
        self.export_button = QPushButton("导出 MP4")
        self.export_button.setObjectName("primary")
        self.export_button.clicked.connect(self._request_export)
        self.save_project_button = QPushButton("保存工程")
        self.open_project_button = QPushButton("打开工程")
        self.save_project_button.clicked.connect(self._save_project)
        self.open_project_button.clicked.connect(self._open_project)
        project_row = QHBoxLayout()
        project_row.addWidget(self.open_project_button)
        project_row.addWidget(self.save_project_button)
        export.addRow(project_row)
        self.hardware_group = QGroupBox("硬件与预览")
        hardware = QVBoxLayout(self.hardware_group)
        self.hardware_summary = QLabel("检测硬件…")
        self.hardware_summary.setWordWrap(True)
        self.hardware_summary.setAccessibleName("硬件与推荐设置")
        hardware.addWidget(self.hardware_summary)
        preview_sizes = (384, 512, 540, 640, _DEFAULT_PREVIEW_EDGE)
        self.preview_width = _combo([(f"预览 {size}px", size) for size in preview_sizes], selected=len(preview_sizes)-1)
        self.preview_width.currentIndexChanged.connect(self._preview_width_changed)
        self.apply_hardware_button = QPushButton("应用推荐设置")
        self.apply_hardware_button.clicked.connect(self._apply_hardware)
        hardware_row = QHBoxLayout()
        hardware_row.addWidget(self.apply_hardware_button)
        hardware_row.addWidget(self.preview_width)
        hardware.addLayout(hardware_row)
        export.addRow("分辨率", self.output_width)
        self.export_hint = QLabel("所选分辨率超过硬件推荐档位，将按所选画质导出")
        self.export_hint.setWordWrap(True)
        self.export_hint.hide()
        export.addRow(self.export_hint)
        self.output_width.currentIndexChanged.connect(self._update_export_hint)
        export.addRow(self.also_export_1080p)
        directory_row = QHBoxLayout()
        directory_row.addWidget(directory)
        directory_row.addWidget(open_output)
        export.addRow(directory_row)
        export.addRow(self.output_label)
        self.export_preview_button = QPushButton("预演动态效果")
        self.export_preview_button.clicked.connect(self._toggle_live_preview)
        group.addWidget(self.export_preview_button)
        group.addWidget(self.export_button)
        self.web_export_button = QPushButton("导出网页 3D 互动包")
        self.web_export_button.setToolTip("保存到所选输出目录下的 <样本名>_web 文件夹")
        self.web_export_button.clicked.connect(self._request_web_export)
        group.addWidget(self.web_export_button)
        layout.addWidget(self.export_group)
        layout.addWidget(self._batch_controls())
        layout.addWidget(self.hardware_group)
        self.cache_group = QGroupBox("项目缓存")
        cache_row = QHBoxLayout(self.cache_group)
        self.cache_label = QLabel("缓存占用")
        self.clean_cache_button = QPushButton("清理缓存")
        self.clean_cache_button.clicked.connect(self._clean_cache)
        cache_row.addWidget(self.cache_label, 1)
        cache_row.addWidget(self.clean_cache_button)
        layout.addWidget(self.cache_group)
        layout.addStretch()

    def _batch_controls(self) -> QGroupBox:
        group = QGroupBox("批量工程队列")
        layout = QVBoxLayout(group)
        row = QHBoxLayout()
        self.add_batch_button = QPushButton("添加工程")
        self.remove_batch_button = QPushButton("移除选中")
        self.clear_batch_button = QPushButton("清空队列")
        for button, callback in (
            (self.add_batch_button, self._choose_batch_projects),
            (self.remove_batch_button, self._remove_batch_projects),
            (self.clear_batch_button, self._clear_batch_projects),
        ):
            row.addWidget(button)
            button.clicked.connect(callback)
        layout.addLayout(row)
        self.batch_list = QListWidget()
        self.batch_list.setMinimumHeight(110)
        self.batch_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.batch_list.setWordWrap(True)
        self.batch_list.setSelectionMode(QListWidget.SelectionMode.ExtendedSelection)
        self.batch_list.itemSelectionChanged.connect(self._sync_batch_actions)
        layout.addWidget(self.batch_list)
        row = QHBoxLayout()
        self.start_batch_button = QPushButton("开始批量渲染")
        self.start_batch_button.setObjectName("primary")
        self.cancel_batch_button = QPushButton("取消队列")
        self.start_batch_button.clicked.connect(self._request_batch)
        self.cancel_batch_button.clicked.connect(self._cancel_batch)
        row.addWidget(self.start_batch_button, 1)
        row.addWidget(self.cancel_batch_button)
        layout.addLayout(row)
        control = QHBoxLayout()
        self.pause_batch_button = QPushButton("暂停")
        self.retry_batch_button = QPushButton("重试失败")
        self.resume_batch_button = QPushButton("恢复队列")
        self.pause_batch_button.clicked.connect(self._toggle_batch_pause)
        self.retry_batch_button.clicked.connect(lambda: self._request_batch(retry_failed=True))
        self.resume_batch_button.clicked.connect(self._resume_batch)
        for button in (self.pause_batch_button, self.retry_batch_button, self.resume_batch_button):
            control.addWidget(button)
        layout.addLayout(control)
        return group

    def _sculpt_controls(self) -> QGroupBox:
        self.sculpt_group = QGroupBox("深度与厚度雕刻")
        sculpt = QFormLayout(self.sculpt_group)
        sculpt.addRow("画布操作", self.interaction_mode)
        sculpt.addRow("辅助视图", self.view_selector)
        self.cavity_mode = QCheckBox("电离空腔深度 (Cavity)")
        self.cavity_mode.setToolTip("将明亮的电离核心向后凹入，并抬升周围气体亮边")
        self.cavity_mode.toggled.connect(self._cavity_changed)
        sculpt.addRow(self.cavity_mode)
        self.brush_action = _combo([
            ("前推拉近 (+深度)", (1, 0)), ("后推拉远 (-深度)", (-1, 0)),
            ("增厚云层 (+厚度)", (0, 1)), ("减薄云层 (-厚度)", (0, -1)),
        ])
        self.brush_radius = _slider(3, 25, 9)
        self.brush_strength = _slider(5, 40, 16)
        sculpt.addRow("操作", self.brush_action)
        for caption, slider in (("笔刷半径", self.brush_radius), ("笔刷强度", self.brush_strength)):
            label = QLabel(f"{slider.value() / 100:.2f}")
            slider.setAccessibleName(caption)
            slider.valueChanged.connect(lambda value, label=label: label.setText(f"{value / 100:.2f}"))
            sculpt.addRow(caption, _slider_row(slider, label))
        self.brush_radius.valueChanged.connect(self._brush_radius_changed)
        history = QHBoxLayout()
        self.undo_button = QPushButton("撤销")
        self.redo_button = QPushButton("重做")
        self.clear_brush_button = QPushButton("清空笔刷")
        self.undo_button.clicked.connect(lambda: self._move_brush_history(-1))
        self.redo_button.clicked.connect(lambda: self._move_brush_history(1))
        self.clear_brush_button.clicked.connect(lambda: self._record_brush_state(()))
        for button in (self.undo_button, self.redo_button, self.clear_brush_button):
            history.addWidget(button)
        sculpt.addRow(history)
        self.apply_sculpt_button = QPushButton("应用雕刻")
        self.apply_sculpt_button.setObjectName("primary")
        self.apply_sculpt_button.clicked.connect(self._request_sculpt)
        sculpt.addRow(self.apply_sculpt_button)
        return self.sculpt_group

    def _scene_config(self) -> VolumeSceneConfig | None:
        if self.sample_path is None:
            return None
        return self._scene_settings()

    def _scene_settings(self) -> VolumeSceneConfig:
        edge, depth = self.grid_quality.currentData()
        return replace(
            self._scene_defaults, sample_path=self.sample_path or self._scene_defaults.sample_path,
            starless_path=self.starless_path, astrometry_hint=self.astrometry_hint.text().strip() or None,
            depth_map_path=self.depth_map_path if self.engine.currentData() == "hd_cloud" else None,
            thickness_map_path=self.thickness_map_path if self.engine.currentData() == "hd_cloud" else None,
            stars_path=self.stars_path, engine=self.engine.currentData(), volume_mode=self.volume_mode.currentData(),
            grid_long_edge=edge, depth_slices=depth, use_gaia=self.use_gaia.isChecked(),
            depth_range=self.depth_range.value() / 100, cloud_thickness=self.cloud_thickness.value() / 100,
            depth_samples=self.depth_samples.currentData(), target_type=self.target_type.currentData(),
            cavity_mode=self.cavity_mode.isChecked(),
        )

    def _engine_changed(self) -> None:
        hd = self.engine.currentData() == "hd_cloud"
        for widget in (self.depth_range_row, self.cloud_thickness_row, self.depth_samples):
            self.build_form.setRowVisible(widget, hd)
        for widget in (self.volume_mode, self.grid_quality):
            self.build_form.setRowVisible(widget, not hd)
        self.use_gaia.setText("启用 ASTAP、Gaia DR3 与 Hipparcos" if hd else "启用 ASTAP 与 Gaia DR3")
        self._sync_orbit_slider()
        self._build_settings_changed()

    def _camera_config(self) -> CameraExportConfig:
        return CameraExportConfig(
            camera_mode=self.camera_mode.currentData(), dolly_fraction=self.dolly.value() / 100,
            orbit_deg=self.orbit.value(), focus_xy=self._manual_focus, duration_sec=self._durations[self.duration.value()],
            fps=self._fps, output_width=self.output_width.currentData(), out_dir=self._output_dir,
            focus_b_xy=self._manual_focus_b, aspect_preset=self._aspect_value(), focus_points=self._focus_points,
            focus_arc_bows=self._focus_arc_bows,
            also_export_1080p=self.also_export_1080p.isChecked(),
            post_process=self._post_process(),
        )

    def _post_process(self) -> PostProcessConfig:
        return PostProcessConfig(*(slider.value() / 100 for slider in self._grade_sliders))

    def _set_post_process(self, config: PostProcessConfig) -> None:
        for slider, value in zip(
            self._grade_sliders, (config.exposure, config.contrast, config.saturation, config.dof_strength,
                                 config.temperature, config.closeup_sharpen, config.micro_filament), strict=True,
        ):
            slider.setValue(round(value * 100))

    def _set_duration(self, seconds: float) -> None:
        self._durations = tuple(sorted({*_DURATIONS, *self._durations, seconds}))
        self.duration.setMaximum(len(self._durations) - 1)
        self.duration.setValue(self._durations.index(seconds))
        self._update_timeline_duration(self.duration.value())

    def _apply_preset(self) -> None:
        key = self.preset_combo.currentData()
        if key.startswith("user:"):
            self._apply_named("reconstruction")
            return
        if key == "target_default":
            target = self._update_target_labels()
            if target is None:
                self.statusBar().showMessage("请先选择素材或天体类型")
                return
            profile = TARGET_PROFILES[target]
            self._apply_profile_controls(profile, profile.engine)
        else:
            self._apply_profile_controls(BUILTIN_PRESETS[key], "hd_cloud")
        suffix = " · 请重新构建场景" if self.scene is not None and self._built_cfg != self._scene_config() else ""
        self.statusBar().showMessage(f"已套用 {self.preset_combo.currentText()}{suffix}")

    def _apply_profile_controls(self, preset: NebulaPreset | TargetProfile, engine: str) -> None:
        _select_data(self.engine, engine)
        self.depth_range.setValue(round(preset.depth_range * 100))
        self.cloud_thickness.setValue(round(preset.cloud_thickness * 100))
        _select_data(self.depth_samples, preset.depth_samples)
        _select_data(self.camera_mode, preset.camera_mode)
        self.dolly.setValue(round(preset.dolly_fraction * 100))
        self.orbit.setValue(round(preset.orbit_deg))
        self._set_duration(preset.duration_sec)
        self._camera_preview = None
        self._refresh_canvas()

    def _update_target_labels(self) -> str | None:
        target = self.target_type.currentData()
        if target == "auto" and self._detected_target is None and self._source_preview is not None:
            source, _, _ = _volume_source_paths(self.sample_path)
            name = f"{source.name} {self.sample_path.name}" if source != self.sample_path else source.name
            self._detected_target = detect_target_type(self._source_preview, name)
        detected = self._detected_target
        auto_text = f"自动识别（{TARGET_PROFILES[detected].label}）" if detected else "自动识别"
        self.target_type.setItemText(self.target_type.findData("auto"), auto_text)
        self.target_badge.setVisible(self.sample_path is not None)
        self.target_badge.setText(auto_text.replace("（", "：").rstrip("）") if target == "auto"
                                  else f"手动：{TARGET_PROFILES[target].label}")
        effective = detected if target == "auto" else target
        default_text = f"{TARGET_PROFILES[effective].label}默认" if effective else "当前天体默认"
        self.preset_combo.setItemText(self.preset_combo.findData("target_default"), default_text)
        return effective

    def _target_type_changed(self) -> None:
        target = self._update_target_labels()
        _select_data(self.preset_combo, "target_default")
        if target is not None:
            profile = TARGET_PROFILES[target]
            self._apply_profile_controls(profile, profile.engine)
        self._build_settings_changed()

    def _preview_config(self) -> CameraExportConfig:
        camera = self._camera_config()
        detail = PostProcessConfig(closeup_sharpen=camera.post_process.closeup_sharpen,
                                   micro_filament=camera.post_process.micro_filament)
        return replace(camera, post_process=detail)

    def _refresh_detail_preview(self) -> None:
        if (self._job is None and self._explore_camera is None and not self._live_timer.isActive()
                and self.scene is not None and self.scene.engine == "hd_cloud"
                and self._camera_preview is not None and self._camera_preview[1] is not None
                and self.view_selector.currentData() in ("preview", "camera_route")
                and self._preview_settings != (self._preview_config(), self._timeline_fraction())):
            self._request_preview()

    def _save_snapshot(self, slot: str) -> None:
        self._finish_stroke()
        cfg = self._scene_settings()
        scene = self.scene if self._built_cfg == cfg else None
        fraction = self._timeline_fraction()
        preview = self._camera_preview if scene and self._preview_settings == (self._preview_config(), fraction) else None
        snapshot = self._snapshots[slot] = _TuningSnapshot(
            cfg, self._camera_config(), tuple(self._edit_history), self._edit_index, self._applied_edits,
            (self.brush_action.currentIndex(), self.brush_radius.value(), self.brush_strength.value()),
            self.interaction_mode.currentIndex(), self.view_selector.currentIndex(), self.pick_focus_button.isChecked(),
            fraction, self._angles.copy(), self.preset_combo.currentData(), scene, preview,
        )
        self._active_snapshot = slot
        self.snapshot_status.setText(f"已保存方案 {slot}")
        self._sync_actions()
        if self.scene is not None:
            self._prepare_snapshot(snapshot, scene)

    def _toggle_snapshot(self) -> None:
        if len(self._snapshots) < 2 or self._job is not None:
            return
        self._stop_explore()
        self._stop_live_preview()
        slot = "B" if self._active_snapshot == "A" else "A"
        snapshot = self._snapshots[slot]
        scene = snapshot.scene
        if scene is None and self._built_cfg == snapshot.scene_config and self._applied_edits == snapshot.applied_edits:
            scene = self.scene
        needs_build = self.scene is not None and scene is None
        self._finish_stroke()
        self._restoring_snapshot = True
        try:
            self._restore_scene_settings(snapshot.scene_config)
            self._restore_camera_settings(snapshot.camera_config)
            self._angles = snapshot.angles.copy()
            preset = snapshot.preset if self.preset_combo.findData(snapshot.preset) >= 0 else "target_default"
            _select_data(self.preset_combo, preset)
            self._edit_history, self._edit_index = list(snapshot.brush_history), snapshot.brush_index
            self._applied_edits = snapshot.applied_edits
            action, radius, strength = snapshot.brush_controls
            self.brush_action.setCurrentIndex(action)
            self.brush_radius.setValue(radius)
            self.brush_strength.setValue(strength)
            self.pick_focus_button.setChecked(snapshot.pick_focus_b)
            self.timeline.setValue(round(snapshot.timeline_fraction * self.timeline.maximum()))
            if self.scene is not scene:
                self._live_cache = None
            self.scene = scene
            self._built_cfg = snapshot.scene_config if scene is not None else None
            self._camera_preview = snapshot.preview
            self._preview_settings = (self._preview_config(), self._timeline_fraction()) if snapshot.preview else None
            self._restore_canvas_mode(snapshot)
        finally:
            self._restoring_snapshot = False
        self._active_snapshot = slot
        self.snapshot_status.setText(f"当前方案 {slot}")
        self._sync_brush_overlay()
        self._sync_actions()
        self._update_focus_status()
        self._refresh_canvas()
        if needs_build or scene is not None:
            self._prepare_snapshot(snapshot, scene)

    def _prepare_snapshot(self, snapshot: _TuningSnapshot, scene: PreparedVolumeScene | None) -> None:
        needs_preview = (
            snapshot.timeline_fraction > 0 and snapshot.preview is None and snapshot.interaction == snapshot.view == 0
        )
        if scene is not None and not needs_preview:
            return
        camera = self._preview_config()

        def compare(progress: Progress) -> tuple[PreparedVolumeScene, tuple[np.ndarray, CameraPose] | None]:
            prepared = scene
            if prepared is None:
                edits = snapshot.applied_edits if snapshot.scene_config.engine == "hd_cloud" else ()
                prepared = prepare_volume_scene(replace(snapshot.scene_config, local_edits=edits), on_progress=progress)
            preview = _render_preview_with_pose(prepared, camera, snapshot.timeline_fraction) if needs_preview else None
            return prepared, preview

        self._start_job(compare, partial(self._snapshot_ready, snapshot), f"准备方案 {self._active_snapshot} 预览")

    def _restore_canvas_mode(self, snapshot: _TuningSnapshot) -> None:
        hd = self.scene is not None and self.scene.engine == "hd_cloud"
        self.interaction_mode.setCurrentIndex(snapshot.interaction if hd else 0)
        self.view_selector.setCurrentIndex(snapshot.view if hd else 0)

    def _snapshot_ready(
        self, snapshot: _TuningSnapshot, result: tuple[PreparedVolumeScene, tuple[np.ndarray, CameraPose] | None],
    ) -> None:
        snapshot.scene, snapshot.preview = result
        if self.scene is not snapshot.scene:
            self._live_cache = None
        self.scene, self._camera_preview = result
        self._built_cfg = snapshot.scene_config
        self._preview_settings = (self._preview_config(), self._timeline_fraction()) if snapshot.preview else None
        self._restore_canvas_mode(snapshot)
        self._update_focus_status()
        self._refresh_canvas()
        self.statusBar().showMessage(f"方案 {self._active_snapshot} 已就绪")

    def _timeline_fraction(self) -> float:
        return self.timeline.value() / self.timeline.maximum()

    def _update_timeline_label(self) -> None:
        self.timeline_value.setText(f"{self._timeline_fraction():.0%}")
        frame = f"第 {self.timeline.value() + 1} / {self.timeline.maximum() + 1} 帧"
        self.timeline_value.setToolTip(frame)
        self.timeline.setToolTip(f"{self.timeline_value.text()} · {frame} · {self.timeline_middle.text()}")
        duration = self._durations[self.duration.value()]
        def timecode(seconds: float) -> str:
            minutes, tenths = divmod(round(seconds * 10), 600)
            return f"{minutes:02}:{tenths // 10:02}.{tenths % 10}"
        self.timecode.setText(f"{timecode(duration * self._timeline_fraction())} / {timecode(duration)}")

    def _timeline_changed(self) -> None:
        self._stop_live_preview(restore_timeline=False)
        self._update_timeline_label()

    def _update_timeline_duration(self, choice: int) -> None:
        self._stop_live_preview()
        fraction = self._timeline_fraction()
        duration = self._durations[choice]
        self.duration_value.setText(f"{duration:g}s")
        last = round(duration * self._fps) - 1
        self.timeline.setMaximum(last)
        self.timeline.setValue(round(fraction * last))
        self._update_timeline_label()

    def _aspect_value(self) -> str:
        preset = self.aspect_preset.currentData()
        if preset == "custom":
            return f"custom:{self.custom_width.value():.12g}:{self.custom_height.value():.12g}"
        return preset

    def _aspect_changed(self) -> None:
        self.custom_ratio_row.setVisible(self.aspect_preset.currentData() == "custom")
        self._camera_preview = None
        self._refresh_canvas()
        self._update_crop_overlay()

    def _update_crop_overlay(self) -> None:
        preset = self._aspect_value()
        aspect = None
        if preset != "original":
            w, h = resolve_output_dimensions(self._input_aspect, preset, self.output_width.currentData())
            aspect = w / h
        ratio = "自定义" if preset.startswith("custom:") else preset
        self.safe_frame.setText("原图安全框" if preset == "original" else f"{ratio} 安全框")
        self.preview.show_safe_frame = self.safe_frame.isChecked()
        self.preview.set_crop_aspect(aspect if self.safe_frame.isChecked() else None)

    def _sync_actions(self) -> None:
        idle = self._job is None
        exploring = self._explore_camera is not None
        for group in (self.input_group, self.build_group, self.export_settings):
            group.setEnabled(idle)
        for group in (self.camera_group, self.snapshot_group, self.grade_group):
            group.setEnabled(idle and not exploring)
        cfg = self._scene_config()
        ready = self.scene is not None and self._built_cfg == cfg
        hd_ready = ready and self.scene.engine == "hd_cloud"
        self.interaction_mode.model().item(1).setEnabled(hd_ready)
        if not hd_ready:
            self.interaction_mode.setCurrentIndex(0)
            self.view_selector.setCurrentIndex(0)
        self.interaction_mode.setEnabled(idle and hd_ready and not exploring)
        self.view_selector.setEnabled(idle and hd_ready and not exploring)
        sculpt_ready = self.scene is not None and self._built_cfg is not None and cfg is not None and (
            self.scene.engine == "hd_cloud" and self._built_cfg == replace(cfg, cavity_mode=self._built_cfg.cavity_mode)
        )
        self.sculpt_group.setEnabled(idle and sculpt_ready and not exploring)
        self.cavity_mode.setEnabled(sculpt_ready and self.scene.depth_input is None
                                   and self.scene.depth_config.preset in ("emission", "reflection"))
        self.mode_buttons.button(0).setEnabled(idle and not exploring)
        self.mode_buttons.button(1).setEnabled(self.interaction_mode.isEnabled())
        self.quick_view.setEnabled(self.view_selector.isEnabled())
        self.hardware_group.setEnabled(idle)
        self.maps_button.setEnabled(idle and hd_ready)
        self.clean_cache_button.setEnabled(idle and not self._retiring_builds)
        self.restore_session_button.setEnabled(idle)
        for kind, button in self._layer_clear_buttons.items():
            button.setEnabled(getattr(self, f"{kind}_path") is not None)
        self._sync_brush_actions()
        self._sync_live_actions()
        self.build_button.setEnabled(idle and self.sample_path is not None)
        self.build_button.setVisible(self._build_cancel is None)
        self.build_footer.setVisible(self.step_buttons.checkedId() == 0 or self._build_cancel is not None)
        self.cancel_build_button.setVisible(self._build_cancel is not None)
        self.cancel_build_button.setEnabled(self._build_cancel is not None and not self._build_cancel.is_set())
        self.clear_source_button.setEnabled(idle and self.sample_path is not None)
        self.save_project_button.setEnabled(idle and self.sample_path is not None)
        self.reset_focus_button.setEnabled(idle and self.sample_path is not None)
        self.pick_focus_button.setEnabled(idle and self.sample_path is not None)
        self.export_button.setEnabled(idle and ready)
        self.web_export_button.setEnabled(idle and hd_ready and self.camera_mode.currentData() != "starship_voyage")
        for quick, action in ((self.quick_save, self.save_project_button), (self.quick_open, self.open_project_button),
                              (self.quick_mp4, self.export_button), (self.quick_web, self.web_export_button)):
            quick.setEnabled(action.isEnabled())
        self.explore_button.setEnabled(idle and ready)
        for widget in (self.preview_button, self.timeline):
            widget.setEnabled(idle and ready and not exploring)
        self.toggle_snapshot_button.setEnabled(idle and len(self._snapshots) == 2)
        self._sync_batch_actions()

    def _build_settings_changed(self) -> None:
        self._schedule_autosave()
        if self._restoring_snapshot:
            return
        self._stop_explore()
        self._stop_live_preview()
        self._sync_actions()
        self._update_focus_status()
        if self.scene is not None and self._built_cfg != self._scene_config():
            self.statusBar().showMessage("重建设置已修改，请重新构建场景")
        elif self.scene is not None:
            self.statusBar().showMessage("场景已就绪")

    def _sync_orbit_slider(self) -> None:
        camera_mode = self.camera_mode.currentData()
        mode = self.engine.currentData() if camera_mode == "turntable" else "arc"
        if camera_mode == "starship_voyage":
            mode = camera_mode
        if mode != self._angle_mode:
            self._angles[self._angle_mode] = self.orbit.value()
            self._angle_mode = mode
            ranges = {"arc": (0, 30), "hd_cloud": (4, 28), "volume_r5": (180, 360),
                      "starship_voyage": STARSHIP_ORBIT_RANGE}
            self.orbit.setRange(*ranges[mode])
            self.orbit.setValue(self._angles[mode])

    def _camera_mode_changed(self) -> None:
        self._stop_live_preview()
        mode = self.camera_mode.currentData()
        self._sync_orbit_slider()
        dual = mode == "dual_focus"
        multi = mode == "multi_focus"
        starship = mode == "starship_voyage"
        self.dolly.setEnabled(not starship)
        self.preview.multi_focus = multi
        self.point_panel.setVisible(multi)
        self.reset_arc_button.setVisible(dual or multi)
        self.reset_focus_button.setVisible(not multi)
        self.preview.dual_focus = dual
        self.pick_focus_button.setVisible(dual)
        self.pick_focus_button.setChecked(False)
        self.focus_hint.setText("左键选 A，右键选 B；拖动焦点或圆柄调节路径" if dual else "点击预览图设置焦点")
        if multi:
            self.focus_hint.setText("点击添加焦点，拖动焦点或圆柄调节路径")
            self.point_list.setToolTip("最多 6 个焦点，不足 2 个时自动补齐")
        phases = {"starship_voyage": "逼近 → 掠飞 → 滑出", "multi_focus": "依次巡航", "dual_focus": "A → B"}
        self.timeline_middle.setText(phases.get(mode, "镜头中段"))
        self.timeline_middle.setVisible(starship)
        self._update_timeline_label()
        self._sync_actions()
        self._update_focus_status()

    def _focus_picker_changed(self, pick_b: bool) -> None:
        self.preview.pick_focus_b = pick_b
        self.pick_focus_button.setText("选焦点 B" if pick_b else "选焦点 A")

    def _save_project(self) -> None:
        cfg = self._scene_config()
        if cfg is None:
            return
        selected, _ = QFileDialog.getSaveFileName(
            self, "保存工程", str(self._project_path or _ROOT / f"{cfg.sample_path.stem}.ds3d.json"),
            _PROJECT_FILTER,
        )
        if not selected:
            return
        if not selected.lower().endswith(".ds3d.json"):
            selected += ".ds3d.json"
        self._finish_stroke()
        state = ProjectState(replace(cfg, local_edits=self.local_edits), self._camera_config())
        try:
            self._project_path = save_project(selected, state)
        except (OSError, ValueError) as exc:
            self._job_error(str(exc))
            return
        self.statusBar().showMessage(f"已保存工程 · {self._project_path.name}")

    def _open_project(self) -> None:
        selected, _ = QFileDialog.getOpenFileName(
            self, "打开工程", str(self._project_path or _ROOT), _PROJECT_FILTER,
        )
        if not selected:
            return
        self._open_project_path(Path(selected))

    def _open_project_path(self, path: Path) -> None:
        def read(_: Progress) -> tuple[ProjectState, np.ndarray]:
            state = load_project(path)
            rgb, _, _ = self._read_source_preview(state.scene_config.sample_path)
            return state, rgb

        self._start_job(read, partial(self._project_loaded, path), "读取工程")

    def _project_loaded(self, path: Path, result: tuple[ProjectState, np.ndarray]) -> None:
        state, rgb = result
        scene, camera = state.scene_config, state.camera_config
        self._source_loaded(scene.sample_path, rgb, apply_profile=False)
        self._restore_scene_settings(scene)
        self._edit_history, self._edit_index = [scene.local_edits], 0
        self._applied_edits = scene.local_edits
        self._sync_brush_overlay()
        self._durations = _DURATIONS
        self._restore_camera_settings(camera)
        if path.parent == self._cache_root / "autosave":
            self._project_path = None
        else:
            self._project_path = path
        self._update_focus_status()
        self._refresh_canvas()
        self.statusBar().showMessage(f"已打开工程 · {path.name}")

    def _restore_scene_settings(self, scene: VolumeSceneConfig) -> None:
        self._scene_defaults = replace(scene, local_edits=())
        with QSignalBlocker(self.cavity_mode):
            self.cavity_mode.setChecked(scene.cavity_mode)
        with QSignalBlocker(self.target_type):
            _select_data(self.target_type, scene.target_type)
        self._update_target_labels()
        _select_data(self.preset_combo, "target_default")
        self._set_layer_path("starless", scene.starless_path)
        self._set_layer_path("stars", scene.stars_path)
        self._set_layer_path("depth_map", scene.depth_map_path)
        self._set_layer_path("thickness_map", scene.thickness_map_path)
        self.astrometry_hint.setText(scene.astrometry_hint or "")
        _select_data(self.engine, scene.engine)
        _select_data(self.volume_mode, scene.volume_mode)
        _select_data(self.grid_quality, (scene.grid_long_edge, scene.depth_slices),
                     f"{scene.grid_long_edge}×{scene.depth_slices}")
        _select_data(self.depth_samples, scene.depth_samples)
        self.depth_range.setValue(round(scene.depth_range * 100))
        self.cloud_thickness.setValue(round(scene.cloud_thickness * 100))
        self.use_gaia.setChecked(scene.use_gaia)

    def _restore_camera_settings(self, camera: CameraExportConfig) -> None:
        _select_data(self.camera_mode, camera.camera_mode)
        self.dolly.setValue(round(camera.dolly_fraction * 100))
        angle = round(STARSHIP_SWEEP_DEG if camera.orbit_deg is None else camera.orbit_deg)
        self.orbit.setValue(22 if self._angle_mode == "hd_cloud" and angle > 28 else angle)
        self._manual_focus, self._manual_focus_b = camera.focus_xy, camera.focus_b_xy
        self._focus_arc_bows = camera.focus_arc_bows
        self._set_focus_points(camera.focus_points)
        self._fps = camera.fps
        self._set_duration(camera.duration_sec)
        if camera.aspect_preset in ASPECT_PRESETS:
            _select_data(self.aspect_preset, camera.aspect_preset)
        else:
            w, h = map(float, camera.aspect_preset.removeprefix("custom:").split(":"))
            self.custom_width.setValue(w)
            self.custom_height.setValue(h)
            _select_data(self.aspect_preset, "custom")
        _select_data(self.output_width, camera.output_width)
        self.also_export_1080p.setChecked(camera.also_export_1080p)
        self._set_output_dir(camera.out_dir)
        self._set_post_process(camera.post_process)

    def _choose_channels(self) -> None:
        dialog = QDialog(self)
        dialog.setWindowTitle("多通道合成")
        form = QFormLayout(dialog)
        mode = _combo([(key, key) for key in CHANNELS])
        form.addRow("模式", mode)
        selected = {}
        inputs = {}
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        submit = buttons.button(QDialogButtonBox.StandardButton.Ok)
        submit.setText("合成并载入")

        def update():
            keys = CHANNELS[mode.currentData()]
            for key, button in inputs.items():
                form.setRowVisible(button, key == "L" or key in keys)
            submit.setEnabled(all(key in selected for key in keys))

        def choose(key):
            filters = "灰度图像 (" + " ".join("*" + ext for ext in CHANNEL_EXTENSIONS) + ")"
            filename, _ = QFileDialog.getOpenFileName(dialog, f"选择 {key} 通道", str(selected.get(key, _SAMPLES)), filters)
            if filename:
                selected[key] = Path(filename)
                inputs[key].setText(selected[key].name)
                inputs[key].setToolTip(filename)
                update()

        for key in (*CHANNELS["LRGB"], *CHANNELS["SHO"], "L"):
            button = inputs[key] = QPushButton("选择文件…")
            button.clicked.connect(partial(choose, key))
            form.addRow("L（可选）" if key == "L" else key, button)
        form.addRow(buttons)
        mode.currentIndexChanged.connect(update)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        update()
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self._compose_source(mode.currentData(), selected)

    def _compose_source(self, mode: str, channels: dict[str, Path]) -> None:
        output = self._output_dir / "channel_composites" / f"{mode}-{uuid4().hex}.png"

        def compose(_):
            path = save_composite(output, compose_channels(mode, channels))
            rgb, _, _ = self._read_source_preview(path)
            return path, rgb

        self._start_job(compose, lambda result: self._source_loaded(*result), "合成通道")

    def _choose_source(self, directory: bool) -> None:
        start = self.sample_path or _SAMPLES
        if start.is_file():
            start = start.parent
        if directory:
            selected = QFileDialog.getExistingDirectory(self, "选择样本目录", str(start))
        else:
            selected, _ = QFileDialog.getOpenFileName(
                self, "选择深空照片", str(start), _IMAGE_FILTER,
            )
        if selected:
            self._load_source(Path(selected))

    def _drop_path(self, mime) -> Path | None:
        urls = mime.urls()
        if self._job is not None or len(urls) != 1 or not urls[0].isLocalFile():
            return None
        path = Path(urls[0].toLocalFile())
        if path.is_dir() or (path.is_file() and path.suffix.lower() in _SUPPORTED_EXTS):
            return path
        return None

    def dragEnterEvent(self, event) -> None:
        if self._drop_path(event.mimeData()) is not None:
            event.acceptProposedAction()
        else:
            super().dragEnterEvent(event)

    def dropEvent(self, event) -> None:
        path = self._drop_path(event.mimeData())
        if path is None:
            super().dropEvent(event)
            return
        event.acceptProposedAction()
        self._load_source(path)

    def _load_source(self, path: Path) -> None:
        def receive(result: tuple[np.ndarray, Path | None, Path | None]) -> None:
            self._source_loaded(path, *result)

        self._start_job(lambda _: self._read_source_preview(path), receive, "读取素材")

    @staticmethod
    def _read_source_preview(path: Path) -> tuple[np.ndarray, Path | None, Path | None]:
        source, starless, stars = _volume_source_paths(path)
        rgb = _rgb8(load_image_rgb_float32(source, max_dim=_MAX_VOLUME_WORKING_EDGE))
        return rgb, starless, stars

    def _choose_layer(self, kind: str, caption: str) -> None:
        start = getattr(self, f"{kind}_path") or self.sample_path or _SAMPLES
        if start.is_file():
            start = start.parent
        selected, _ = QFileDialog.getOpenFileName(self, f"选择{caption}", str(start), _IMAGE_FILTER)
        if selected:
            if kind in ("depth_map", "thickness_map"):
                _select_data(self.engine, "hd_cloud")
            self._set_layer_path(kind, Path(selected))

    def _set_layer_path(self, kind: str, path: Path | None) -> None:
        setattr(self, f"{kind}_path", path)
        label = self._layer_labels[kind]
        label.setText(path.name if path else "未选择")
        label.setToolTip(str(path) if path else "")
        self._build_settings_changed()

    def _source_loaded(
        self, path: Path | None, rgb: np.ndarray | None, starless: Path | None = None, stars: Path | None = None,
        *, apply_profile: bool = True,
    ) -> None:
        self._stop_explore()
        self._stop_live_preview()
        self._live_cache = None
        self._detected_target = None
        if self.sample_path is None and path is not None and not path.is_dir():
            starless, stars = self.starless_path, self.stars_path
        if self.sample_path is not None:
            self._autosave()
        if self.sample_path is not None or path is None:
            self._set_layer_path("depth_map", None)
            self._set_layer_path("thickness_map", None)
            self.astrometry_hint.clear()
        self.sample_path = path
        self._refresh_recovery()
        self.quality_label.hide()
        self._project_path = None
        self._snapshots.clear()
        self._active_snapshot = None
        self.snapshot_status.setText("比较前请保存方案 A 和 B")
        self._scene_defaults = VolumeSceneConfig(path or Path(), discover_sample_layers=False)
        with QSignalBlocker(self.cavity_mode):
            self.cavity_mode.setChecked(False)
        self.scene = self._built_cfg = self._manual_focus = self._manual_focus_b = None
        self._focus_arc_bows = ()
        self._set_focus_points(())
        self._camera_preview = None
        self._source_preview = rgb
        self._edit_history, self._edit_index, self._applied_edits = [()], 0, ()
        self._stroke.clear()
        self._set_layer_path("starless", starless)
        self._set_layer_path("stars", stars)
        self._sync_brush_overlay()
        self.pick_focus_button.setChecked(False)
        self._input_aspect = rgb.shape[1] / rgb.shape[0] if rgb is not None else 1.0
        if apply_profile and path is not None:
            self._target_type_changed()
        else:
            self._update_target_labels()
        self.source_label.setText(path.name if path else "尚未选择")
        filename = _volume_source_paths(path)[0].name if path and path.is_dir() else (path.name if path else "未载入素材")
        self.filename_label.setText(filename)
        self.filename_label.setToolTip(str(path) if path else "")
        self.source_label.setToolTip(str(path) if path else "")
        if rgb is None:
            self.preview.clear_image()
        else:
            self._refresh_canvas()
        self._update_crop_overlay()
        self.timeline.setValue(0)
        self._update_focus_status()
        self.statusBar().showMessage("素材已载入" if path else "请选择素材")

    @property
    def local_edits(self) -> tuple[LocalEdit, ...]:
        return self._edit_history[self._edit_index]

    def _interaction_changed(self) -> None:
        self._finish_stroke()
        self.preview.brush_mode = self.interaction_mode.currentData() == "brush"
        self.preview._brush_hover = None
        self._refresh_canvas()

    def _brush_radius_changed(self, value: int) -> None:
        self.preview.brush_radius = value / 100
        self.preview.update()

    def _start_stroke(self, x: float, y: float) -> None:
        depth, thickness = self.brush_action.currentData()
        strength = self.brush_strength.value() / 100
        self._stroke = [LocalEdit(x, y, self.preview.brush_radius, strength * depth, strength * thickness)]
        self._sync_brush_overlay()

    def _extend_stroke(self, x: float, y: float) -> None:
        if not self._stroke:
            return
        last = self._stroke[-1]
        rect = self.preview.image_rect()
        dx, dy = x - last.cx, y - last.cy
        distance = math.hypot(dx * rect.width(), dy * rect.height())
        step = 0.35 * last.radius * min(rect.width(), rect.height())
        if distance < step:
            return
        for index in range(1, int(distance / step) + 1):
            fraction = index * step / distance
            self._stroke.append(replace(last, cx=last.cx + dx * fraction, cy=last.cy + dy * fraction))
        self._sync_brush_overlay()

    def _finish_stroke(self) -> None:
        if self._stroke:
            edits = self.local_edits + tuple(self._stroke)
            self._stroke.clear()
            self._record_brush_state(edits)

    def _move_brush_history(self, direction: int) -> None:
        self._edit_index += direction
        self._schedule_autosave()
        self._sync_brush_overlay()

    def _record_brush_state(self, edits: tuple[LocalEdit, ...]) -> None:
        self._edit_history[self._edit_index + 1:] = [edits]
        self._move_brush_history(1)

    def _sync_brush_overlay(self) -> None:
        self._stop_live_preview()
        self.preview.brush_edits = self.local_edits + tuple(self._stroke)
        self.preview.update()
        self._sync_brush_actions()

    def _sync_brush_actions(self) -> None:
        idle = not self._stroke
        self.undo_button.setEnabled(idle and self._edit_index > 0)
        self.redo_button.setEnabled(idle and self._edit_index < len(self._edit_history) - 1)
        self.clear_brush_button.setEnabled(idle and bool(self.local_edits))
        self.apply_sculpt_button.setEnabled(idle and self.local_edits != self._applied_edits)

    def _set_focus_points(self, points, selected: int = -1) -> None:
        self._focus_points = tuple(points)
        self.point_list.clear()
        for index, (x, y) in enumerate(points, 1):
            self.point_list.addItem(f"点 {index}  ({x:.3f}, {y:.3f})")
        self.point_list.setCurrentRow(selected)

    def _highlight_point(self, index: int) -> None:
        self.preview.selected_point = index
        self.preview.update()

    def _edit_points(self, action: str) -> None:
        points = list(self._focus_points)
        row = self.point_list.currentRow()
        if action == "clear":
            points.clear()
        elif row < 0:
            return
        elif action == "remove":
            points.pop(row)
        else:
            other = row + (-1 if action == "up" else 1)
            if not 0 <= other < len(points):
                return
            points[row], points[other] = points[other], points[row]
            row = other
        self._stop_live_preview()
        self._focus_arc_bows = ()
        self._set_focus_points(points, min(row, len(points) - 1))
        self._camera_preview = None
        self._refresh_canvas()
        self._update_focus_status()

    def _move_focus(self, index: int, x: float, y: float) -> None:
        if self.preview.multi_focus:
            # Dragging an automatically supplied stop makes the displayed itinerary explicit.
            self._set_focus_points(self.preview.focus_points, index)
            self._update_focus_status()
        elif index == 0:
            self._pick_focus(x, y)
        else:
            self._pick_focus_b(x, y)

    def _set_arc_bows(self, bows: tuple[float, ...]) -> None:
        self._stop_live_preview()
        self._focus_arc_bows = bows
        self._update_focus_status()

    def _pick_focus(self, x: float, y: float) -> None:
        self._stop_live_preview()
        if self.preview.multi_focus:
            if len(self._focus_points) == 6:
                self.statusBar().showMessage("最多可添加 6 个兴趣点")
                return
            self._set_focus_points((*self._focus_points, (x, y)), len(self._focus_points))
            self._update_focus_status()
            return
        self._manual_focus = (x, y)
        self._update_focus_status()
        if self.dof_strength.value():
            self._refresh_canvas()

    def _pick_focus_b(self, x: float, y: float) -> None:
        self._stop_live_preview()
        self._manual_focus_b = (x, y)
        self._update_focus_status()

    def _reset_focus(self) -> None:
        self._stop_live_preview()
        self._manual_focus = self._manual_focus_b = None
        self.pick_focus_button.setChecked(False)
        if self.scene is not None:
            self._camera_preview = None
            self._refresh_canvas()
            self.timeline.setValue(0)
        self._update_focus_status()

    def _update_focus_status(self) -> None:
        self._schedule_autosave()
        self.preview.focus_arc_bows = self._focus_arc_bows
        self._refresh_route()
        focus = self._manual_focus
        focus_b = self._manual_focus_b
        if focus is None and self.scene is not None:
            focus = self.scene.default_camera_focus(self.camera_mode.currentData())
        if focus_b is None and self.scene is not None:
            focus_b = self.scene.auto_focus_b_xy
        self.preview.set_focus(focus)
        self.preview.set_focus_b(focus_b if self.preview.dual_focus else None)
        coords = "—" if focus is None else f"({focus[0]:.3f}, {focus[1]:.3f})"
        if self.preview.dual_focus:
            coords_b = "—" if focus_b is None else f"({focus_b[0]:.3f}, {focus_b[1]:.3f})"
            coords = f"A {coords}  ·  B {coords_b}"
        if self.preview.multi_focus:
            points = self._focus_points
            if self.scene is not None:
                points = resolve_focus_points(points, self.scene.auto_focus_xy, self.scene.auto_focus_b_xy, self.scene.aspect)
            self.preview.focus_points = points
            coords = f"{len(points)} 个巡航点"
        mode = "—"
        counts = "Gaia —  ·  Hipparcos —  ·  像素精灵 —"
        if self.scene:
            mode = "高清云层" if self.scene.engine == "hd_cloud" else self.scene.volume.mode
            counts = (
                f"Gaia {self.scene.gaia_matched_stars}  ·  Hipparcos {self.scene.hipparcos_matched_stars}"
                f"  ·  像素精灵 {self.scene.sprite_count}"
            )
        if self.scene and self._built_cfg != self._scene_config():
            mode += "（待重建）"
        self.focus_status.setText(f"焦点 {coords}  ·  {mode}  ·  {counts}")

        self._update_scene_summary()
        self.scene_summary.setToolTip(self.focus_status.text())

    def _update_scene_summary(self) -> None:
        if self.scene is not None:
            if self.scene.gaia_requested or self.scene.gaia_matched_stars:
                stars = f"Gaia {self.scene.gaia_matched_stars:,} 星"
            else:
                stars = f"{self.scene.sprite_count:,} 颗星点"
            self.scene_summary.setText(" · ".join(filter(None, (stars, self._gpu_name))))
        else:
            self.scene_summary.setText("待构建" if self.sample_path else "等待素材")
        self.status_dot.setVisible(self.scene is not None)

    def _request_build(self) -> None:
        cfg = self._scene_config()
        if cfg is not None and self._job is None:
            cancel = self._build_cancel = Event()
            edits = self._applied_edits if cfg.engine == "hd_cloud" else ()

            def build(progress: Progress) -> PreparedVolumeScene:
                # A cancelled native image operation can still be unwinding.
                # Serialize builds so rapid retries do not duplicate its memory.
                while not cancel.is_set():
                    if self._build_lock.acquire(timeout=0.1):
                        try:
                            return prepare_volume_scene(replace(cfg, local_edits=edits), progress, cancel)
                        finally:
                            self._build_lock.release()
                raise CancelledError

            self._start_job(build, partial(self._scene_built, cfg), "构建 3D 场景")

    def _cancel_build(self) -> None:
        if self._build_cancel is not None and self._job is not None:
            self._build_cancel.set()
            self._retiring_builds.add(self._job)
            self._build_cancel = None
            self._receive_result = None
            self._job = None
            self.progress_bar.setRange(0, 1)
            self.progress_bar.setValue(0)
            self.statusBar().showMessage("已取消构建")
            self._sync_actions()

    def _scene_built(self, cfg: VolumeSceneConfig, scene: PreparedVolumeScene) -> None:
        self._stop_explore()
        scale = scene.aspect / self._input_aspect
        if self._manual_focus is not None:
            x, y = self._manual_focus
            self._manual_focus = (x * scale, y)
        if self._manual_focus_b is not None:
            x, y = self._manual_focus_b
            self._manual_focus_b = (x * scale, y)
        self._set_focus_points(tuple((x * scale, y) for x, y in self._focus_points))
        self._input_aspect = scene.aspect
        self._update_crop_overlay()
        self.scene, self._built_cfg = scene, cfg
        self._load_hardware()
        self._live_cache = None
        if cfg.target_type == "auto":
            self._detected_target = scene.resolved_target_type
            self._update_target_labels()
        self._camera_preview = None
        self._refresh_canvas()
        self.timeline.setValue(0)
        self._update_focus_status()
        self.statusBar().showMessage(f"场景已就绪 · {scene.build_volume_sec:.1f}s")
        self._show_quality()

    def _request_preview(self) -> None:
        self._stop_live_preview()
        scene, cfg, t = self.scene, self._preview_config(), self._timeline_fraction()
        if scene is not None:
            self._start_job(
                lambda _: _render_preview_with_pose(scene, cfg, t),
                partial(self._preview_ready, t), "渲染预览帧",
            )

    def _preview_ready(self, t: float, result: tuple[np.ndarray, CameraPose]) -> None:
        self._camera_preview = result
        self._preview_settings = (self._preview_config(), t)
        self.interaction_mode.setCurrentIndex(0)
        if self.view_selector.currentData() != "camera_route":
            self.view_selector.setCurrentIndex(0)
        self._refresh_canvas()
        self._update_focus_status()
        self.statusBar().showMessage(f"已预览 {t:.0%}")

    def _refresh_canvas(self) -> None:
        if self._restoring_snapshot or self._explore_camera is not None:
            return
        self._stop_live_preview(restore_canvas=False)
        scene = self.scene
        view = self.view_selector.currentData()
        legends = {"star_distance": "暖橙 近 · 白 中 · 冷蓝 远　○ Gaia / Hipparcos　● 估算",
                   "camera_route": "绿点 起点 · 橙环 终点 · 箭头 行进方向 · 十字 焦点"}
        self.view_legend.setText(legends.get(view, ""))
        self.view_legend.setVisible(scene is not None and view in legends)
        if scene is None and self._source_preview is None:
            return
        pose = None
        if scene is not None and view not in ("preview", "camera_route") and scene.engine == "hd_cloud":
            frame = render_auxiliary_view(scene, view)
        else:
            if self._camera_preview is not None and (not self.preview.brush_mode or self._camera_preview[1] is None):
                frame, pose = self._camera_preview
            else:
                frame = scene.reference_preview if scene is not None else self._source_preview
            grade = self._post_process()
            if grade.dof_strength:
                mode = self.camera_mode.currentData()
                focus = self._manual_focus or (scene.default_camera_focus(mode) if scene is not None else (0.0, 0.0))
                if pose is not None and (self.preview.dual_focus or self.preview.multi_focus):
                    focus = pose.target[:2]
                frame = apply_post_process(frame, grade, focus_uv=_project_focus_uv(
                    focus, frame.shape[1] / frame.shape[0], pose,
                ))
            else:
                frame = apply_post_process(frame, grade)
        if scene is not None and view == "camera_route":
            frame = render_camera_route(scene, self._camera_config(), frame, pose)
        self.preview.set_image(frame, aspect=self._input_aspect, pose=pose)

    def _explore_size(self, edge: int) -> tuple[int, int]:
        aspect = self.scene.aspect
        return max(1, math.floor(edge * min(1, aspect))), max(1, math.ceil(edge * min(1, 1 / aspect)))

    def _toggle_explore(self, enabled: bool) -> None:
        if not enabled:
            self._stop_explore()
            return
        self._stop_live_preview()
        self._finish_stroke()
        scene = self.scene
        try:
            if self._job is not None or scene is None or self._built_cfg != self._scene_config():
                raise ValueError("请先构建场景")
            self._explore_camera = FreeExploreCamera.for_volume(scene.volume)
            self._explore_stars = _camera_stars(scene, "turntable")
            self._explore_renderer, self._explore_config = self._explore_resources.enter_context(
                preview_renderer(scene, self._explore_stars, *self._explore_size(_DEFAULT_PREVIEW_EDGE),
                                 native_textures=True, post_process=self._post_process())
            )
            if scene.engine == "hd_cloud":
                self._explore_config = replace(self._explore_config, supersample=False)
            with QSignalBlocker(self.explore_safe):
                self.explore_safe.setChecked(True)
            self.preview.show_guides = False
            self.view_legend.hide()
            self.transport.hide()
            self.canvas_tools.hide()
            self.explore_bar.show()
            self.explore_button.setText("退出探索")
            self.preview.installEventFilter(self)
            self._sync_actions()
            self.preview.setFocus()
            self._render_explore_pose()
            self._explore_settle_timer.start()
            self.statusBar().showMessage("自由探索中")
        except Exception as exc:
            self._stop_explore()
            self._job_error(str(exc))

    def _stop_explore(self) -> None:
        if self._explore_camera is None and not self.explore_button.isChecked():
            return
        self._clear_explore_input()
        self.preview.removeEventFilter(self)
        self._explore_resources.close()
        self._explore_camera = self._explore_display_pose = None
        self._explore_renderer = self._explore_config = self._explore_stars = None
        self.preview.show_guides = True
        self.explore_bar.hide()
        with QSignalBlocker(self.explore_button):
            self.explore_button.setChecked(False)
        self.explore_button.setText("WASD 自由探索")
        self.transport.show()
        self.canvas_tools.show()
        self._sync_actions()
        self._refresh_canvas()
        self.statusBar().showMessage("已退出自由探索")

    def _clear_explore_input(self) -> None:
        self._explore_timer.stop()
        self._explore_settle_timer.stop()
        self._explore_keys.clear()
        self._explore_cursor = None
        self._explore_delta = QPointF()

    def _wake_explore(self) -> None:
        self._explore_settle_timer.stop()
        if not self._explore_timer.isActive():
            # A quick tap at a safety boundary can leave the pose unchanged.
            # The next interactive frame must still replace the settled frame.
            self._explore_display_pose = None
            self._explore_last_tick = monotonic()
            self._explore_timer.start()

    def _render_explore_pose(self, *, settled: bool = False) -> None:
        pose = self._explore_camera.to_pose()
        if settled or pose != self._explore_display_pose:
            config = self._explore_config
            if settled:
                width, height = self._explore_size(1280)
                config = replace(config, width=width, height=height)
                if self.scene.engine == "hd_cloud":
                    config = replace(config, supersample=True)
            frame = self._explore_renderer.render_frame(pose, config)
            self.preview.set_image(apply_post_process(frame, self._post_process()))
            self._explore_display_pose = pose

    def _render_settled_explore(self) -> None:
        if self._explore_camera is None or self._explore_timer.isActive():
            return
        try:
            self._render_explore_pose(settled=True)
        except Exception as exc:
            self._stop_explore()
            self._job_error(str(exc))

    def _explore_tick(self) -> None:
        camera = self._explore_camera
        if camera is None:
            return
        now = monotonic()
        dt = min(0.1, now - self._explore_last_tick)
        self._explore_last_tick = now
        if not self._explore_delta.isNull():
            camera.rotate(self._explore_delta.x(), self._explore_delta.y())
            self._explore_delta = QPointF()
        camera.step(dt, self._explore_keys)
        try:
            self._render_explore_pose()
        except Exception as exc:
            self._stop_explore()
            self._job_error(str(exc))
            return
        if not self._explore_keys.difference({"SHIFT"}):
            self._explore_timer.stop()
            self._explore_settle_timer.start()

    def _explore_home(self) -> None:
        if self._explore_camera is not None:
            self._clear_explore_input()
            self._explore_camera.reset()
            self._explore_tick()
            self.preview.setFocus()

    def _explore_set_safe(self, enabled: bool) -> None:
        if self._explore_camera is not None:
            self._explore_camera.safe_bounds = enabled
            self._explore_tick()
            self.preview.setFocus()

    def eventFilter(self, watched, event) -> bool:
        if watched is not self.preview or self._explore_camera is None:
            return super().eventFilter(watched, event)
        kind = event.type()
        if kind in (QEvent.Type.FocusOut, QEvent.Type.Hide, QEvent.Type.WindowDeactivate):
            self._clear_explore_input()
            if kind != QEvent.Type.Hide:
                self._explore_settle_timer.start()
        elif kind in (QEvent.Type.KeyPress, QEvent.Type.KeyRelease):
            key = _EXPLORE_KEYS.get(event.key())
            if key is not None:
                if not event.isAutoRepeat():
                    if kind == QEvent.Type.KeyPress:
                        if key == "R":
                            self._explore_home()
                        else:
                            self._explore_keys.add(key)
                            if key != "SHIFT":
                                self._wake_explore()
                    else:
                        if self._explore_timer.isActive():
                            self._explore_tick()
                        self._explore_keys.discard(key)
                        if self._explore_camera is not None and not self._explore_keys.difference({"SHIFT"}):
                            self._explore_timer.stop()
                            self._explore_settle_timer.start()
                return True
        elif kind == QEvent.Type.MouseButtonPress:
            if event.button() == Qt.MouseButton.LeftButton:
                self.preview.setFocus()
                self._explore_settle_timer.stop()
                self._explore_cursor = event.position()
            return True
        elif kind in (QEvent.Type.MouseMove, QEvent.Type.MouseButtonRelease):
            if self._explore_cursor is not None:
                self._explore_delta += event.position() - self._explore_cursor
                self._explore_cursor = event.position() if kind == QEvent.Type.MouseMove else None
                self._wake_explore()
            return True
        return super().eventFilter(watched, event)

    def _explore_screenshot(self) -> None:
        if self._explore_camera is None:
            return
        selected, _ = QFileDialog.getSaveFileName(
            self, "保存当前截图", str(self._output_dir / f"{self.scene.sample_name}_探索.png"), "PNG (*.png)",
        )
        if not selected or self._explore_camera is None:
            return
        path = Path(selected if selected.lower().endswith(".png") else selected + ".png").resolve()
        try:
            _check_video_output_dir(self.scene, path.parent)
            if path in self.scene._input_paths or (path.exists() and path.stat().st_nlink > 1):
                raise ValueError("截图不能覆盖输入素材或链接文件")
            size = self._explore_size(max(1920, self.output_width.currentData()))
            with preview_renderer(self.scene, self._explore_stars, *size, lightweight=False,
                                  post_process=self._post_process()) as (renderer, config):
                frame = renderer.render_frame(self._explore_camera.to_pose(), config)
            frame = np.ascontiguousarray(apply_post_process(frame, self._post_process()))
            image = QImage(frame.data, *size, frame.strides[0], QImage.Format.Format_RGB888)
            path.parent.mkdir(parents=True, exist_ok=True)
            file = QSaveFile(str(path))
            if not file.open(QIODevice.OpenModeFlag.WriteOnly) or not image.save(file, "PNG") or not file.commit():
                raise OSError(file.errorString())
            self.statusBar().showMessage(f"已保存探索截图 · {path}")
        except Exception as exc:
            self._job_error(str(exc))
        self.preview.setFocus()

    def _live_camera_config(self) -> CameraExportConfig:
        return replace(self._camera_config(), out_dir=CameraExportConfig.out_dir, also_export_1080p=False)

    def _sync_live_actions(self) -> None:
        idle = self._job is None
        rendering = self._live_cancel is not None and not self._live_cancel.is_set()
        playing = self._live_timer.isActive()
        for button, label in ((self.play_preview_button, "动态预览"), (self.export_preview_button, "预演动态效果")):
            button.setText("停止预览" if rendering or playing else label)
            button.setEnabled(self._explore_camera is None and (rendering or playing or (idle and self.sample_path is not None)))
        self.play_preview_button.setIcon(theme.icon("stop" if rendering or playing else "play", theme.INK, 14))
        self.preview.setEnabled(idle and not playing)

    def _preview_width_changed(self) -> None:
        self._stop_live_preview()
        self._live_cache = None

    def _toggle_live_preview(self) -> None:
        if self._live_timer.isActive() or self._live_cancel is not None:
            self._stop_live_preview()
            return
        cfg = self._scene_config()
        if self._job is not None or cfg is None:
            return
        scene = self.scene if self._built_cfg == cfg else None
        camera = self._live_camera_config()
        cache = self._live_cache
        if cache is not None and cache.scene is scene and cache.camera == camera:
            self._play_live_preview(cache)
            return
        cancel = self._live_cancel = Event()
        input_aspect = self._input_aspect
        preview_width = self.preview_width.currentData()
        edits = self._applied_edits if cfg.engine == "hd_cloud" else ()

        def render(progress: Progress) -> _LivePreview | None:
            prepared, view = scene, camera
            if cancel.is_set():
                return None
            if prepared is None:
                try:
                    prepared = prepare_volume_scene(replace(cfg, local_edits=edits), on_progress=progress,
                                                    cancel_event=cancel)
                except CancelledError:
                    return None
                scale = prepared.aspect / input_aspect
                a, b = camera.focus_xy, camera.focus_b_xy
                view = replace(
                    camera, focus_xy=(a[0] * scale, a[1]) if a is not None else None,
                    focus_b_xy=(b[0] * scale, b[1]) if b is not None else None,
                    focus_points=tuple((x * scale, y) for x, y in camera.focus_points),
                )
            frames, fps = render_preview_sequence(prepared, view, preview_width=preview_width,
                                                on_progress=progress, cancel_event=cancel)
            return _LivePreview(prepared, view, frames, fps) if frames else None

        self._start_job(render, partial(self._live_preview_ready, cfg, cancel), "准备动态预览")

    def _live_preview_ready(self, cfg: VolumeSceneConfig, cancel: Event, result: _LivePreview | None) -> None:
        if result is None or cancel.is_set():
            return
        self._live_cancel = None
        if self.scene is not result.scene:
            self._scene_built(cfg, result.scene)
        self._live_cache = result
        self._play_live_preview(result)

    def _play_live_preview(self, cache: _LivePreview) -> None:
        self.interaction_mode.setCurrentIndex(0)
        self.view_selector.setCurrentIndex(0)
        self.preview.show_guides = False
        self._live_start_timeline = self.timeline.value()
        self._live_started = monotonic()
        self._show_live_frame()
        self._sync_live_actions()
        self.statusBar().showMessage(f"正在动态预览（1:1 实时节奏 · {cache.camera.duration_sec:g}s）")

    def _show_live_frame(self) -> None:
        cache = self._live_cache
        elapsed = monotonic() - self._live_started
        tick = math.floor(elapsed * cache.fps)
        self.preview.set_image(cache.frames[tick % len(cache.frames)])
        fraction = (elapsed % cache.camera.duration_sec) / cache.camera.duration_sec
        with QSignalBlocker(self.timeline):
            self.timeline.setValue(round(fraction * self.timeline.maximum()))
        self._update_timeline_label()
        # Schedule from the original start so rounding and late GUI events
        # cannot accumulate across a loop (including sub-1 fps previews).
        deadline = self._live_started + (tick + 1) / cache.fps
        self._live_timer.start(max(1, math.ceil(1000 * (deadline - monotonic()))))

    def _stop_live_preview(self, *, restore_canvas: bool = True, restore_timeline: bool = True) -> None:
        if self._live_cancel is not None and not self._live_cancel.is_set():
            self._live_cancel.set()
            self._sync_live_actions()
            self.statusBar().showMessage("正在停止动态预览")
        if self._live_timer.isActive():
            self._live_timer.stop()
            self.preview.show_guides = True
            if restore_timeline:
                with QSignalBlocker(self.timeline):
                    self.timeline.setValue(self._live_start_timeline)
                self._update_timeline_label()
            if restore_canvas:
                self._refresh_canvas()
            self._sync_live_actions()
            self.statusBar().showMessage("已停止动态预览")

    def _cavity_changed(self) -> None:
        self._request_sculpt()
        self._schedule_autosave()

    def _request_sculpt(self) -> None:
        scene = self.scene
        edits = self.local_edits
        cfg = self._scene_config()
        if scene is None or cfg is None or self._built_cfg is None:
            return
        cavity_changed = cfg.cavity_mode != self._built_cfg.cavity_mode
        if (self._built_cfg != replace(cfg, cavity_mode=self._built_cfg.cavity_mode)
                or (edits == self._applied_edits and not cavity_changed)):
            return
        camera = self._preview_config()
        image_aligned = self.preview.brush_mode or self._camera_preview is None or self._camera_preview[1] is None
        t = 0.0 if image_aligned else self._timeline_fraction()
        if image_aligned:
            camera = replace(camera, aspect_preset="original")

        def sculpt(_: Progress):
            updated = apply_local_edits_to_scene(scene, edits, cavity_mode=cfg.cavity_mode)
            try:
                frame, pose = _render_preview_with_pose(updated, camera, t)
            except Exception as exc:
                return updated, None, str(exc) or type(exc).__name__
            return updated, (frame, None if image_aligned else pose), ""

        self._start_job(sculpt, partial(self._sculpt_ready, cfg, edits), "应用雕刻")

    def _sculpt_ready(
        self, cfg: VolumeSceneConfig, edits: tuple[LocalEdit, ...],
        result: tuple[PreparedVolumeScene, tuple[np.ndarray, CameraPose | None] | None, str],
    ) -> None:
        self._live_cache = None
        self.scene, self._camera_preview, error = result
        self._built_cfg = cfg
        self._preview_settings = None
        self._applied_edits = edits
        self._refresh_canvas()
        if error:
            self.statusBar().showMessage(f"雕刻已应用，预览渲染失败 · {error.splitlines()[0]}")
            self.statusBar().setToolTip(error)
        else:
            self.statusBar().showMessage(f"雕刻已应用 · {self.scene.build_volume_sec:.1f}s")

    def _choose_output(self) -> None:
        start = self._output_dir if self._output_dir.is_dir() else _ROOT
        selected = QFileDialog.getExistingDirectory(self, "选择输出目录", str(start))
        if selected:
            self._set_output_dir(Path(selected))

    def _set_output_dir(self, path: Path) -> None:
        self._output_dir = path
        self._schedule_autosave()
        self.output_label.setText(str(path))
        self.output_label.setToolTip(str(path))

    def _open_output(self) -> None:
        if not self._output_dir.is_dir():
            self.statusBar().showMessage("输出目录将在首次导出时创建")
        elif not QDesktopServices.openUrl(QUrl.fromLocalFile(str(self._output_dir))):
            self.statusBar().showMessage("无法打开输出目录")

    def _request_web_export(self) -> None:
        scene = self.scene
        if scene is None or not self.web_export_button.isEnabled():
            return
        camera = self._camera_config()
        dest = camera.out_dir / f"{scene.sample_name}_web"
        self._start_job(
            lambda progress: export_web_bundle(scene, camera, dest, on_progress=progress),
            lambda result: self.statusBar().showMessage(f"已导出网页 3D 包（{result['total_bytes'] / 1e6:.1f} MB）"),
            "导出网页 3D 互动包",
        )

    def _request_export(self) -> None:
        if self.scene is not None:
            self._load_hardware()
            camera = self._camera_config()
            label = "导出 MP4"
            if camera.output_width > self._hardware_recommendation.output_width:
                label += " · " + self.export_hint.text()
            self._start_job(
                partial(export_scene_video, self.scene, camera), self._export_ready, label,
            )

    def _choose_batch_projects(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(self, "添加批量工程", str(self._project_path or _ROOT), _PROJECT_FILTER)
        self._add_batch_projects(paths)

    def _add_batch_projects(self, paths: list[str | Path]) -> None:
        if self._job is not None:
            return
        existing = {self.batch_list.item(i).data(Qt.ItemDataRole.UserRole) for i in range(self.batch_list.count())}
        for selected in paths:
            path = Path(selected).expanduser().resolve()
            if not path.name.lower().endswith(".ds3d.json") or str(path) in existing:
                continue
            item = QListWidgetItem(f"等待 · {path.name}", self.batch_list)
            item.setData(Qt.ItemDataRole.UserRole, str(path))
            item.setData(Qt.ItemDataRole.UserRole + 1, "pending")
            item.setToolTip(str(path))
            existing.add(str(path))
        self._sync_batch_actions()

    def _remove_batch_projects(self) -> None:
        for item in self.batch_list.selectedItems():
            self.batch_list.takeItem(self.batch_list.row(item))
        self._sync_batch_actions()

    def _clear_batch_projects(self) -> None:
        self.batch_list.clear()
        self._sync_batch_actions()

    def _sync_batch_actions(self) -> None:
        idle = self._job is None
        queued = self.batch_list.count() > 0
        self.add_batch_button.setEnabled(idle)
        self.remove_batch_button.setEnabled(idle and bool(self.batch_list.selectedItems()))
        self.clear_batch_button.setEnabled(idle and queued)
        self.start_batch_button.setEnabled(idle and queued)
        cancel = self._batch_cancel_event
        self.cancel_batch_button.setEnabled(cancel is not None and not cancel.is_set())

        active = cancel is not None and not cancel.is_set()
        self.pause_batch_button.setEnabled(active)
        self.pause_batch_button.setText("继续" if self._batch_pause_event and self._batch_pause_event.is_set() else "暂停")
        retryable = any(self.batch_list.item(i).data(Qt.ItemDataRole.UserRole + 1) in ("failed", "cancelled")
                        for i in range(self.batch_list.count()))
        self.retry_batch_button.setEnabled(idle and retryable)
        self.resume_batch_button.setEnabled(idle and self._batch_state_path.is_file())

    def _toggle_batch_pause(self) -> None:
        pause = self._batch_pause_event
        if pause is None:
            return
        if pause.is_set():
            pause.clear()
            self.statusBar().showMessage("继续批量队列")
        else:
            pause.set()
            self.statusBar().showMessage("暂停队列 · 在下个任务或帧边界等待")
        self._sync_batch_actions()

    def _resume_batch(self) -> None:
        try:
            jobs = load_batch_state(self._batch_state_path)
        except (ValueError, OSError) as exc:
            self._job_error(str(exc))
            return
        self.batch_list.clear()
        for job in jobs:
            item = QListWidgetItem(self.batch_list)
            item.setData(Qt.ItemDataRole.UserRole, str(job.project_path))
            self._show_batch_item(item, job.project_path, job.status, job.error or str(job.video_path or ""))
        if any(job.status != "completed" for job in jobs):
            self._request_batch(skip_completed=True)
        else:
            self._batch_ready(jobs)
            self._sync_batch_actions()

    def _request_batch(self, *, skip_completed: bool = False, retry_failed: bool = False) -> None:
        if self._job is not None or not self.batch_list.count():
            return
        paths = []
        for index in range(self.batch_list.count()):
            item = self.batch_list.item(index)
            path = Path(item.data(Qt.ItemDataRole.UserRole))
            if not (skip_completed or retry_failed):
                self._show_batch_item(item, path, "pending", "")
            paths.append(path)
        cancel = self._batch_cancel_event = Event()
        pause = self._batch_pause_event = Event()
        self._start_job(
            lambda _: run_batch_projects(paths, on_progress=self._batch_update.emit, cancel_event=cancel,
                                         pause_event=pause, state_path=self._batch_state_path,
                                         skip_completed=skip_completed, retry_failed=retry_failed),
            self._batch_ready, "开始批量渲染",
        )

    def _cancel_batch(self) -> None:
        cancel = self._batch_cancel_event
        if cancel is not None:
            cancel.set()
            self._sync_batch_actions()
            self.statusBar().showMessage("正在取消队列")

    @staticmethod
    def _show_batch_item(item: QListWidgetItem, path: Path, stage: str, message: str) -> None:
        item.setData(Qt.ItemDataRole.UserRole + 1, stage)
        item.setText(f"{_BATCH_STATUS.get(stage, '等待')} · {path.name}")
        item.setToolTip(f"{path}\n{message}" if message else str(path))

    @Slot(int, int, object, str, str)
    def _batch_progress(self, index: int, total: int, path: Path, stage: str, message: str) -> None:
        item = self.batch_list.item(index - 1)
        if stage in _BATCH_STATUS or stage == "pending":
            label = _BATCH_STATUS.get(stage, "等待")
            self._show_batch_item(item, path, stage, message)
            percent = 100
        elif stage == "project":
            label, percent = "读取工程", 0
            item.setText(f"处理中 · {path.name}")
        else:
            label = _PROGRESS_LABELS.get(stage, stage)
            done, steps = map(int, message.split("/"))
            if stage == "render":
                label = f"渲染帧 {message}"
                percent = 20 + round(75 * done / steps)
            elif stage in ("upload", "encode", "transcode", "done"):
                percent = {"upload": 20, "encode": 95, "transcode": 98, "done": 100}[stage]
            else:
                percent = round(20 * done / steps)
        self.progress_bar.setRange(0, total * 100)
        self.progress_bar.setValue((index - 1) * 100 + percent)
        if (self._batch_cancel_event is not None and not self._batch_cancel_event.is_set()
                and not (self._batch_pause_event and self._batch_pause_event.is_set())):
            self.statusBar().showMessage(f"{index}/{total} · {path.name} · {label}")

    def _batch_ready(self, results: list[BatchJobResult]) -> None:
        summary = " · ".join(f"{label} {sum(result.status == stage for result in results)}"
                             for stage, label in _BATCH_STATUS.items())
        self.statusBar().showMessage(f"批量渲染 · {summary}")

    def _export_ready(self, metrics: dict[str, object]) -> None:
        self._show_quality(metrics)
        path = Path(str(metrics["video_path"]))
        share = metrics.get("share_video_path")
        if share:
            self.statusBar().showMessage(f"已导出 {path.name} 和 1080p 分享版")
            self.statusBar().setToolTip(f"{path}\n{share}")
        else:
            self.statusBar().showMessage(f"已导出 {path.name}")
            self.statusBar().setToolTip(str(path))

    def _start_job(
        self, operation: Callable[[Progress], object], receive: Callable[[object], None], label: str,
    ) -> None:
        if self._job is not None:
            return
        self._stop_explore()
        if self._live_timer.isActive():
            self._stop_live_preview()
        job = self._job = _Job(operation, self)
        job.progress.connect(self._job_progress)
        job.result.connect(self._job_result)
        job.error.connect(self._job_error)
        job.finished.connect(self._job_finished)
        job.finished.connect(job.deleteLater)
        self._progress_start = monotonic()
        self._previous_progress = None
        self._seconds_per_unit = None
        self._receive_result = receive
        self.progress_bar.setRange(0, 0)
        self.statusBar().showMessage(label)
        self._sync_actions()
        job.start()

    @Slot(object)
    def _job_result(self, result: object) -> None:
        if self._receive_result and self.sender() not in self._retiring_builds:
            self._receive_result(result)

    @Slot(int, int, str)
    def _job_progress(self, done: int, total: int, stage: str) -> None:
        if self.sender() in self._retiring_builds or (self._live_cancel and self._live_cancel.is_set()):
            return
        self.progress_bar.setRange(0, total)
        self.progress_bar.setValue(done)
        message = f"渲染帧 {done}/{total}" if stage == "render" else _PROGRESS_LABELS.get(stage, stage)
        now = monotonic()
        previous, timestamp = self._previous_progress or (0, self._progress_start)
        if 0 < done < total:
            if done > previous:
                rate = (now - timestamp) / (done - previous)
                old = self._seconds_per_unit
                self._seconds_per_unit = rate if old is None else 0.75 * old + 0.25 * rate
            if self._seconds_per_unit is not None:
                remaining = math.ceil(self._seconds_per_unit * (total - done))
                message += f" {done / total:.0%} · 预计剩余 ~{remaining}s（估算）"
        if done != previous or self._previous_progress is None:
            self._previous_progress = done, now
        self.statusBar().showMessage(message)

    @Slot(str)
    def _job_error(self, message: str) -> None:
        if self.sender() in self._retiring_builds or (self._live_cancel and self._live_cancel.is_set()):
            return
        self.progress_bar.setRange(0, 1)
        self.progress_bar.setValue(0)
        self.statusBar().showMessage(f"操作失败 · {message.splitlines()[0]}")
        self.statusBar().setToolTip(message)

    @Slot()
    def _job_finished(self) -> None:
        finished = self.sender()
        if finished in self._retiring_builds:
            self._retiring_builds.remove(finished)
            self.clean_cache_button.setEnabled(self._job is None and not self._retiring_builds)
            if self._close_when_idle and not self._retiring_builds and self._job is None:
                self.close()
            return
        self._job = None
        self._receive_result = None
        self._batch_cancel_event = None
        self._batch_pause_event = None
        if self._live_cancel is not None and self._live_cancel.is_set():
            self.progress_bar.setRange(0, 1)
            self.progress_bar.setValue(0)
            self.statusBar().showMessage("已停止动态预览")
        self._live_cancel = None
        self._build_cancel = None
        if self.progress_bar.maximum() == 0:
            self.progress_bar.setRange(0, 1)
            self.progress_bar.setValue(1)
        self._sync_actions()
        if self._close_when_idle:
            self.close()

    def closeEvent(self, event) -> None:
        self._stop_explore()
        self._stop_live_preview(restore_canvas=False)
        if self._job is not None or self._retiring_builds:
            self._close_when_idle = True
            self._cancel_build()
            self._cancel_batch()
            self.statusBar().showMessage("后台任务完成后关闭窗口")
            event.ignore()
            return
        self._finish_stroke()
        self._autosave_timer.stop()
        self._autosave()
        super().closeEvent(event)


def launch_workbench(sample: Path | None = None, out_dir: Path | None = None) -> int:
    app = QApplication([])
    app.setStyle("Fusion")
    window = DeepSpaceWorkbench()
    if out_dir is not None:
        window._set_output_dir(Path(out_dir).resolve())
    if sample is not None:
        window._load_source(Path(sample).resolve())
    window.show()
    return app.exec()
