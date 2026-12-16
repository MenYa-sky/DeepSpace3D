"""Native desktop editor for nebula reconstruction and camera motion."""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import CancelledError
from dataclasses import dataclass, replace
from functools import cached_property, partial
import math
from time import monotonic
from pathlib import Path
from threading import Event, Lock, Thread
from uuid import uuid4

import numpy as np
from PySide6.QtCore import QObject, QEvent, QPointF, QRectF, QSize, QSaveFile, QIODevice, QSignalBlocker, Qt, QTimer, QUrl, Signal, Slot
from PySide6.QtGui import QColor, QDesktopServices, QImage, QImageReader, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QInputDialog, QLineEdit, QMenu, QFileDialog, QFormLayout, QGroupBox,
    QHBoxLayout, QLabel, QListWidget, QListWidgetItem, QMessageBox, QPushButton, QScrollArea,
    QButtonGroup, QDialog, QDialogButtonBox, QFrame, QSizePolicy, QSlider, QStackedWidget,
    QTabWidget, QToolButton, QVBoxLayout, QWidget,
)

from . import theme, workflow
from .._env import setting
from .track_editor import TrackEditor
from ..camera_track import ViewKey, key_frames, duration as track_duration, preview_indices
from .studio_window import CanvasLegend, StudioWindow, TaskProgress, TitleBar
from .startup import Opening, application_icon
from .studio_widgets import (
    Filmstrip, HomeCard, ParameterValue, RecentProject, RoutePlot, Segments, button_icon, label as studio_label, photo_thumb,
)
from ..astro_catalog import check_cancelled, resolve_target_hint
from ..cache_manager import cache_usage, clean_reproducible_cache, workbench_cache_root
from ..user_presets import UserPresets
from ..batch_queue import BatchJobResult, load_batch_state, run_batch_projects
from ..camera_paths import (
    CLOUD_CAMERAS, DESKTOP_CAMERAS, REVEAL_CAMERAS, MAX_FOCUS_BOW, STARSHIP_ORBIT_RANGE, STARSHIP_SWEEP_DEG,
    default_focus_bows, default_starship_orbit_deg,
    resolve_focus_points, sample_focus_arc,
)
from ..channel_compose import CHANNELS, CHANNEL_EXTENSIONS, compose_channels, save_composite
from ..hardware import detect_hardware_profile, recommend_settings
from ..contracts import CameraPose, default_camera_z, look_at
from ..free_explore import FreeExploreCamera
from ..preview_session import ExploreSession, PreviewSession
from ..io_loader import _SUPPORTED_EXTS, load_image_rgb_float32
from ..nebula_depth import LocalEdit
from ..pipeline import (
    CameraExportConfig, PreparedVolumeScene, PreviewSources, Progress, VolumeSceneConfig,
    _DEFAULT_PREVIEW_EDGE, _MAX_VOLUME_WORKING_EDGE, _camera_stars, _check_export_files, _render_preview_with_pose, _rgb8,
    _scene_for_camera, _volume_source_paths, apply_local_edits_to_scene, build_camera_path_for_scene, preview_renderer,
    export_scene_video, inspect_scene_quality, prepare_volume_scene, render_camera_route, render_auxiliary_view, render_preview_sequence,
)
from ..project_io import (
    LEGACY_SUFFIX, PROJECT_SUFFIX, ProjectState, autosave_path, is_project_path, load_project,
    project_name, project_save_path, recovery_path, save_project,
)
from ..presets import (
    BUILTIN_PRESETS, TARGET_PROFILES, NebulaPreset, PostProcessConfig, TargetProfile,
    _project_focus_uv, apply_post_process, detect_target_type,
)
from ..video_export import ASPECT_PRESETS, _crop_fractions, resolve_output_dimensions
from ..volume_grid import VOLUME_MODES
from ..web_export import export_web_bundle

_ROOT = Path(__file__).resolve().parents[3]
_SAMPLES = _ROOT / "datasets" / "samples"
_DURATIONS = (6, 8, 10, 12, 14, 18)
_FPS = CameraExportConfig().fps
_WORKBENCH_GRADE = PostProcessConfig(closeup_sharpen=0.35, micro_filament=0.28)
_EXPLORE_KEYS = {ord(k): k for k in "WASDQER"} | {Qt.Key.Key_Shift: "SHIFT"}
_IMAGE_FILTER = "图像 (" + " ".join(f"*{ext}" for ext in _SUPPORTED_EXTS) + ");;所有文件 (*.*)"
_PROJECT_FILTER = f"DeepSkyCraft 工程 (*{PROJECT_SUFFIX} *{LEGACY_SUFFIX})"
_SAVE_FILTER = f"DeepSkyCraft 工程 (*{PROJECT_SUFFIX})"
_BATCH_STATUS = {"completed": "已完成", "failed": "失败", "cancelled": "已取消"}
_PROGRESS_LABELS = {
    "load": "读取素材", "astap": "ASTAP 离线星野解算…", "gaia": "查询 Gaia / Hipparcos 星表…",
    "separate": "分离恒星与星云…", "reconstruct": "构建高清云层…",
    "detail": "恢复照片细节", "ready": "场景已就绪", "upload": "上传场景到 GPU",
    "plan_reveal": "重建云体并比较遮挡路线…", "lighting": "计算云内光照与散射…",
    "encode": "完成 MP4 编码", "transcode": "转码 1080p 分享版", "done": "导出完成",
}

_STEPS = (("素材与重建", "cube"), ("运镜设计", "path"), ("调色与细节", "sliders"), ("检查与导出", "export"))
_GRADE_LABELS = ("A · 调色前", "B · 当前调色")
_SOURCE_VIEWS = ("preview", "depth", "thickness", "dust", "star_distance")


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
        self.show_guides = True
        self.edit_focus = True
        self.zoom = 1
        self.pan = QPointF()
        self._pan_start = None
        self.split = .5
        self._splitting = False
        self.comparison = None
        self.comparison_labels = ("A", "B")

    def set_zoom(self, zoom):
        self.zoom = zoom
        self.pan = QPointF()
        self._pan_start = None
        self.update()

    def set_comparison(self, rgb=None, labels=("A", "B")):
        self.comparison = None
        self.comparison_labels = labels
        if rgb is None:
            self._splitting = False
        else:
            data = np.ascontiguousarray(rgb)
            h, w = data.shape[:2]
            image = QImage(data.data, w, h, data.strides[0], QImage.Format.Format_RGB888)
            self.comparison = QPixmap.fromImage(image)
        self.update()

    def _split_x(self, rect):
        visible = rect.intersected(QRectF(self.contentsRect()))
        return visible.left() + self.split * visible.width()

    def _move_split(self, position):
        rect = self.image_rect().intersected(QRectF(self.contentsRect()))
        self.split = max(.02, min(.98, (position.x() - rect.left()) / max(1, rect.width())))
        self.update()

    def set_image(self, rgb: np.ndarray, *, aspect: float | None = None, pose: CameraPose | None = None) -> None:
        rgb = np.ascontiguousarray(rgb)
        height, width = rgb.shape[:2]
        image = QImage(rgb.data, width, height, rgb.strides[0], QImage.Format.Format_RGB888)
        self._image = QPixmap.fromImage(image)
        self._aspect = width / height if aspect is None else aspect
        self._pose = pose
        self._view = look_at(pose.eye, pose.target, pose.up) if pose else None
        cursor = Qt.CursorShape.CrossCursor if self.edit_focus else Qt.CursorShape.ArrowCursor
        self.setCursor(Qt.CursorShape.SplitHCursor if self.comparison is not None else cursor)
        self.update()

    def clear_image(self) -> None:
        self._image = QPixmap()
        self._view = self._pose = None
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
        width, height = self._image.width() * scale * self.zoom, self._image.height() * scale * self.zoom
        dx, dy = max(0, (width-box.width())/2), max(0, (height-box.height())/2)
        self.pan = QPointF(max(-dx, min(dx, self.pan.x())), max(-dy, min(dy, self.pan.y())))
        center = box.center() + self.pan
        return QRectF(center.x() - width / 2, center.y() - height / 2, width, height)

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
        if right and self.zoom > 1 and (not self.dual_focus or not self.edit_focus):
            self._pan_start = event.position() - self.pan
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            return
        if self.comparison is not None:
            if left and rect.contains(event.position()):
                self._splitting = True
                self._move_split(event.position())
            return
        if not self.edit_focus or not (left or (right and self.dual_focus)) or not rect.contains(event.position()):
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

    def mouseMoveEvent(self, event) -> None:
        if self._pan_start is not None:
            self.pan = event.position() - self._pan_start
            self.update()
            return
        if self.comparison is not None:
            self.setCursor(Qt.CursorShape.SplitHCursor)
            if self._splitting:
                self._move_split(event.position())
            return
        if not self.edit_focus:
            self.setCursor(Qt.CursorShape.ArrowCursor)
            return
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

    def mouseReleaseEvent(self, event) -> None:
        if self._pan_start is not None and event.button() == Qt.MouseButton.RightButton:
            self._pan_start = None
            self.setCursor(Qt.CursorShape.CrossCursor)
            return
        if self._splitting:
            self._move_split(event.position())
            self._splitting = False
            return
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
        super().mouseReleaseEvent(event)

    def leaveEvent(self, event) -> None:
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
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        outline = QPainterPath()
        outline.addRoundedRect(QRectF(self.rect()), 10, 10)
        painter.setClipPath(outline)
        painter.fillPath(outline, QColor(theme.CANVAS))
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        rect = self.image_rect()
        painter.drawPixmap(rect, self._image, QRectF(self._image.rect()))
        if self.comparison is not None:
            x = self._split_x(rect)
            painter.save()
            painter.setClipRect(QRectF(0, 0, x, self.height()), Qt.ClipOperation.IntersectClip)
            painter.fillRect(self.rect(), QColor(theme.CANVAS))
            ratio = self.comparison.width() / self.comparison.height()
            w = min(rect.width(), rect.height()*ratio)
            target = QRectF(0, 0, w, w / ratio)
            target.moveCenter(rect.center())
            painter.drawPixmap(target, self.comparison, QRectF(self.comparison.rect()))
            painter.restore()
            visible = rect.intersected(QRectF(self.rect()))
            y = visible.center().y()
            painter.setPen(QPen(QColor(theme.TEXT), 1.5))
            painter.drawLine(QPointF(x, visible.top()), QPointF(x, visible.bottom()))
            painter.setBrush(QColor("#222222"))
            painter.drawEllipse(QPointF(x, y), 14, 14)
            theme.icon("both", theme.TEXT).paint(painter, QRectF(x-9, y-9, 18, 18).toRect())
            for i, name in enumerate(self.comparison_labels):
                box = QRectF(visible.right()-112 if i else visible.left()+12, visible.top()+12, 100, 28)
                painter.fillRect(box, QColor(0, 0, 0, 165))
                painter.drawText(box, Qt.AlignmentFlag.AlignCenter, name)
            return
        if not self.show_guides:
            return
        painter.setClipRect(rect, Qt.ClipOperation.IntersectClip)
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
            painter.setPen(QPen(QColor(242, 181, 93, 215), 1.5))
            painter.drawRect(crop.adjusted(1, 1, -1, -1))
        elif self.show_safe_frame:
            bounds = rect.adjusted(6, 6, -6, -6)
            painter.setPen(QPen(QColor(230, 237, 243, 155), 1))
            for corner, dx, dy in ((bounds.topLeft(), 1, 1), (bounds.topRight(), -1, 1),
                                   (bounds.bottomLeft(), 1, -1), (bounds.bottomRight(), -1, -1)):
                painter.drawLine(corner, corner + QPointF(14 * dx, 0))
                painter.drawLine(corner, corner + QPointF(0, 14 * dy))
        if not self.edit_focus:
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
                    painter.setBrush(QColor(theme.TEXT if hover else theme.GOLD))
                    painter.drawEllipse(pos, 7 if hover else 5, 7 if hover else 5)
            painter.setBrush(Qt.BrushStyle.NoBrush)
        for index, marker in enumerate(markers):
            if marker is None or not rect.contains(marker):
                continue
            selected = self.multi_focus and index == self.selected_point
            color = QColor(theme.TEXT if self._hover == ("focus", index) else theme.GOLD)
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


class _Job(QObject):
    progress = Signal(int, int, str)
    result = Signal(object)
    error = Signal(str)

    finished = Signal()

    def __init__(self, operation: Callable[[Progress], object], cancel: Event | None, *, finish_cleanup: bool) -> None:
        super().__init__()
        self.operation = operation
        self.cancel = cancel if cancel is not None else Event()
        # Let the worker finish native cleanup independently of the window.
        self._thread = Thread(target=self.run, name="deepskycraft-workbench", daemon=not finish_cleanup)

    def start(self) -> None:
        self._thread.start()

    def wait(self, timeout: int | None = None) -> bool:
        self._thread.join(None if timeout is None else timeout / 1000)
        return not self._thread.is_alive()

    def _report(self, done: int, total: int, stage: str) -> None:
        check_cancelled(self.cancel)
        self.progress.emit(done, total, stage)

    def run(self) -> None:
        try:
            check_cancelled(self.cancel)
            result = self.operation(self._report)
            check_cancelled(self.cancel)
        except CancelledError:
            pass
        except Exception as exc:
            self.error.emit(str(exc) or type(exc).__name__)
        else:
            self.result.emit(result)
        finally:
            self.finished.emit()


def _combo(items: list[tuple[str, object]], selected: int = 0) -> QComboBox:
    combo = theme.DarkComboBox()
    for label, value in items:
        combo.addItem(label, value)
    combo.setCurrentIndex(selected)
    return combo


def _slider(low: int, high: int, value: int) -> QSlider:
    slider = QSlider(Qt.Orientation.Horizontal)
    slider.setObjectName("parameter")
    slider.setRange(low, high)
    slider.setValue(value)
    return slider


def _slider_row(slider: QSlider, label: ParameterValue) -> QWidget:
    row = QWidget()
    layout = QHBoxLayout(row)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.addWidget(slider, 1)
    layout.addWidget(label)
    return row


def _select_data(combo: QComboBox, value: object, label: str | None = None) -> None:
    index = combo.findData(value)
    if index < 0:
        combo.addItem(label or str(value), value)
        index = combo.count() - 1
    combo.setCurrentIndex(index)


@dataclass(frozen=True)
class _LivePreview:
    scene: PreparedVolumeScene
    camera: CameraExportConfig
    frames: list[np.ndarray]
    fps: float
    sources: PreviewSources | None = None

    @cached_property
    def times(self):
        if self.camera.authored:
            return preview_indices(self.camera, len(self.frames)) / self.camera.fps
        return np.arange(len(self.frames)) / self.fps

    def timeline_tick(self, index, last):
        if self.camera.authored:
            return round(self.times[index] * self.camera.fps)
        return round(index * last / max(1, len(self.frames) - 1))

    def slot(self, seconds):
        return max(0, int(np.searchsorted(self.times, seconds, side="right")) - 1)


class DeepSkyCraftWorkbench(StudioWindow):
    _flight_ready = Signal(object, object, object)
    _sample_ready = Signal(object, object, int, object)
    _batch_update = Signal(int, int, object, str, str)

    def __init__(self, *, cache_root: Path | None = None, preset_path: Path | None = None) -> None:
        super().__init__()
        self._cache_root = cache_root or workbench_cache_root()
        self._presets = UserPresets(preset_path)
        self._autosave_timer = QTimer(self)
        self._autosave_timer.setSingleShot(True)
        self._autosave_timer.setInterval(650)
        self._autosave_timer.timeout.connect(self._autosave)
        self._detail_timer = QTimer(self)
        self._detail_timer.setSingleShot(True)
        self._detail_timer.setInterval(105)
        self._still_session = PreviewSession()
        self._sample_ready.connect(self._buffer_sample)
        self._buffer = None
        self._buffer_timer = QTimer(self)
        self._buffer_timer.timeout.connect(self._play_buffer)
        self._detail_timer.timeout.connect(self._refresh_detail_preview)
        self._warm_job = self._warm_key = None
        self._warm_timer = QTimer(self)
        self._warm_timer.setSingleShot(True)
        self._warm_timer.setInterval(450)
        self._warm_timer.timeout.connect(self._warm_material)
        self._route_timer = QTimer(self)
        self._route_timer.setSingleShot(True)
        self._route_timer.setInterval(140)
        self._route_timer.timeout.connect(self._plan_route)
        self._route_job = self._route_source = self._route_settings = self._route_result = None
        self._last_saved_state = None
        self._progress_start = monotonic()
        self._seconds_per_unit = None
        self._previous_progress = None
        self.setWindowTitle("DeepSkyCraft · 深空工坊")
        self.resize(1400, 860)
        self.setMinimumSize(980, 620)
        theme.load_offscreen_fonts()
        self.setStyleSheet(theme.STYLE)
        self.setWindowIcon(application_icon())
        self.setAcceptDrops(True)
        self.sample_path: Path | None = None
        self.starless_path: Path | None = None
        self.stars_path: Path | None = None
        self.scene: PreparedVolumeScene | None = None
        self._built_cfg: VolumeSceneConfig | None = None
        self._camera_preview: tuple[np.ndarray, CameraPose | None] | None = None
        self._preview_settings: tuple[CameraExportConfig, float] | None = None
        self._source_preview: np.ndarray | None = None
        self._detected_target: str | None = None
        self._live_cache: _LivePreview | None = None
        self._playing: _LivePreview | None = None
        self._live_cancel: Event | None = None
        self._build_cancel: Event | None = None
        self._retiring_jobs: set[_Job] = set()
        self._build_lock = Lock()
        self._live_started = 0.0
        self._live_start_timeline = 0
        self._live_timer = QTimer(self)
        self._live_timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._live_timer.timeout.connect(self._show_live_frame)
        self._explore_camera: FreeExploreCamera | None = None
        self._flight = None
        self._flight_ready.connect(self._receive_flight)
        self._explore_requested = None
        self._capture_job = None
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
        self._replace_key = None
        self._restoring = False
        self._batch_cancel_event: Event | None = None
        self._batch_pause_event: Event | None = None
        self._batch_state_path = self._cache_root / "batch" / "queue_state.json"
        self._focus_points: tuple[tuple[float, float], ...] = ()
        self._focus_arc_bows: tuple[float, ...] = ()
        self._hardware_recommendation = None
        self._gpu_name = ""
        self._batch_update.connect(self._batch_progress)
        self._manual_focus: tuple[float, float] | None = None
        self._input_aspect = 1.0
        self._output_dir = _ROOT / CameraExportConfig().out_dir
        self._project_path: Path | None = None
        self._scene_defaults = VolumeSceneConfig(Path(), discover_sample_layers=False)
        self._durations = _DURATIONS
        self._fps = _FPS
        self._job: _Job | None = None
        self._receive_result: Callable[[object], None] | None = None
        self._closing = False
        # The reveal travels inside the fitted volume. Its 0–100% travel
        # must not leak into the 0–60% controls used by the other shots.
        self._dollies = {"standard": TARGET_PROFILES["emission"].dolly_fraction, "cloud_reveal": .57}
        self._angles: dict[str, float | None] = {
            "arc": TARGET_PROFILES["emission"].orbit_deg,
            "cloud_reveal": CameraExportConfig("cloud_reveal").orbit_deg,
            "starship_voyage": STARSHIP_SWEEP_DEG,
        }

        self._history = []
        self._future = []
        self._history_timer = QTimer(self)
        self._history_timer.setSingleShot(True)
        self._history_timer.setInterval(320)
        self._history_timer.timeout.connect(self._record_edit)
        storage = (self._cache_root if cache_root or setting("WORKBENCH_CACHE")
                   else self._presets.path.parent)
        self._recent_path = storage / "recent_projects.json"
        self._recent = {path: (application_icon().pixmap(80), *info)
                        for path, info in workflow.read_recent(self._recent_path).items()}
        self._saved_project = None
        self._completed = {}
        self._collapsed = False
        self._focused = False
        self._comparing = False
        self._split_preference = True
        self._grade_sources = None
        self._detail_job = None
        self._seeking = QTimer(self)
        self._seeking.setSingleShot(True)
        self._seeking.setInterval(70)
        self._seeking.timeout.connect(self._finish_seek)
        self.screens = QStackedWidget()
        self.setCentralWidget(self.screens)
        self.editor = QWidget()
        self.screens.addWidget(self.editor)
        layout = QHBoxLayout(self.editor)
        layout.setContentsMargins(0, 0, 16, 0)
        layout.setSpacing(16)
        self.topbar = self._project_toolbar()
        self.workspace = self._preview_panel()
        self.drawer = self._control_panel()
        self.rail = self._navigation_rail()
        layout.addWidget(self.rail)
        right = QVBoxLayout()
        right.setSpacing(0)
        right.addWidget(self.topbar)
        body = QHBoxLayout()
        body.setSpacing(16)
        body.addWidget(self.workspace, 1)
        body.addWidget(self.drawer)
        right.addLayout(body, 1)
        layout.addLayout(right, 1)
        self.home = self._home_panel()
        self.screens.addWidget(self.home)
        self._display_recents()
        self.progress_card = TaskProgress(self.screens, self.preview, self.home)
        self.progress_card.stopped.connect(self._cancel_task)
        self.progress_bar = self.progress_card.bar
        self._resize_editor()
        self.statusBar().setSizeGripEnabled(False)
        self.statusBar().setFixedHeight(22)
        self.quality_label = studio_label("", "warning")
        self.quality_label.setWordWrap(True)
        self.quality_label.hide()
        self.statusBar().addPermanentWidget(self.quality_label)
        self._refresh_recovery()
        self._reload_presets()
        self._sync_actions()
        self._update_focus_status()
        self._update_timeline_label()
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

    def _reset_history(self):
        self._history_timer.stop()
        self._history.clear()
        self._future.clear()
        self._record_edit()

    def _record_edit(self):
        self._history_timer.stop()
        if self.sample_path is not None and not self._restoring:
            state = (ProjectState(self._scene_settings(), self._camera_config()),
                     self._angles.copy(), self._dollies.copy(), self.preset_combo.currentData())
            if not self._history or self._history[-1] != state:
                self._history.append(state)
                self._history = self._history[-60:]
                self._future.clear()
        self._sync_history()

    def _sync_history(self):
        idle = self._job is None and self._explore_camera is None
        self.undo_button.setEnabled(idle and len(self._history) > 1)
        self.redo_button.setEnabled(idle and bool(self._future))
        dirty = self._is_dirty()
        self.save_project_button.setText("保存工程 •" if dirty else "保存工程")
        self.save_project_button.setToolTip("有未保存的修改  Ctrl+S" if dirty else "保存工程  Ctrl+S")
        self._sync_steps()

    def _history_move(self, direction):
        if self._job is not None or self._explore_camera is not None:
            return
        self._record_edit()
        if direction < 0 and len(self._history) > 1:
            self._future.append(self._history.pop())
        elif direction > 0 and self._future:
            self._history.append(self._future.pop())
        else:
            return
        state, angles, dollies, preset = self._history[-1]
        self._stop_live_preview()
        self._cancel_detail_preview()
        self._restoring = True
        try:
            self._restore_scene_settings(state.scene_config)
            self._angles, self._dollies = angles.copy(), dollies.copy()
            self._restore_camera_settings(state.camera_config)
            if self.preset_combo.findData(preset) >= 0:
                _select_data(self.preset_combo, preset)
        finally:
            self._restoring = False
        self._camera_preview = self._preview_settings = None
        self._sync_actions()
        self._update_focus_status()
        self._refresh_canvas()
        if self.control_tabs.currentIndex() == 2:
            self._detail_timer.start()
        elif self.scene is not None and self._built_cfg == state.scene_config and self.timeline.value():
            self._seeking.start()
        self.statusBar().showMessage("已撤销" if direction < 0 else "已重做")

    def _reset_section(self):
        step = self.control_tabs.currentIndex()
        self._record_edit()
        if step == 0:
            with QSignalBlocker(self.target_type):
                self.target_type.setCurrentIndex(0)
            target = self._update_target_labels()
            _select_data(self.preset_combo, "target_default")
            defaults = TARGET_PROFILES[target] if target else VolumeSceneConfig(Path())
            self._apply_depth_controls(defaults, defaults.engine)
            self.cavity_mode.setChecked(False)
            self._build_settings_changed()
        elif step == 1:
            current = self._camera_config()
            self._restore_camera_settings(replace(CameraExportConfig(), output_width=current.output_width,
                                                  out_dir=current.out_dir, fps=current.fps,
                                                  also_export_1080p=current.also_export_1080p,
                                                  post_process=current.post_process))
            self._reset_focus()
        elif step == 2:
            self.reset_grade_button.click()
        else:
            _select_data(self.output_width, CameraExportConfig().output_width)
            self.also_export_1080p.setChecked(False)
        self._record_edit()

    def keyPressEvent(self, event):
        key = event.key()
        if self.opening.capture is not None and key in (Qt.Key.Key_Escape, Qt.Key.Key_Space):
            self.opening.finish()
            return
        if event.modifiers() == Qt.KeyboardModifier.ControlModifier:
            shortcuts = {Qt.Key.Key_O: self.open_project_button.click, Qt.Key.Key_S: self.save_project_button.click,
                         Qt.Key.Key_Z: lambda: self._history_move(-1), Qt.Key.Key_Y: lambda: self._history_move(1)}
            if key in shortcuts and self.screens.currentWidget() is self.editor:
                shortcuts[key]()
                return
        if event.modifiers() == Qt.KeyboardModifier.NoModifier and self.screens.currentWidget() is self.editor:
            if key == Qt.Key.Key_Escape:
                if self._explore_camera is not None:
                    self._stop_explore()
                elif self._focused:
                    self._set_focused(False)
                elif self._live_timer.isActive() or self._live_cancel:
                    self._stop_live_preview()
                elif self._comparing:
                    self._select_view("preview")
                elif self.preview.zoom > 1:
                    self._zoom()
                return
            if self._explore_camera is None:
                if key == Qt.Key.Key_F:
                    self._set_focused(not self._focused)
                    return
                if self.control_tabs.currentIndex() > 0:
                    if key == Qt.Key.Key_Space:
                        self.play_preview_button.click()
                        return
                    if key in (Qt.Key.Key_Left, Qt.Key.Key_Right):
                        self._step_frame(-1 if key == Qt.Key.Key_Left else 1)
                        return
                    if key == Qt.Key.Key_C and self.control_tabs.currentIndex() == 2:
                        self._toggle_compare()
                        return
        super().keyPressEvent(event)

    def _zoom(self):
        self.preview.set_zoom(2 if self.preview.zoom == 1 else 1)
        self._sync_zoom()

    def _sync_zoom(self):
        self.zoom_button.setText("适应" if self.preview.zoom == 1 else "2×")
        self.grade_zoom.setText("放大检查" if self.preview.zoom == 1 else "适应画面")

    def _select_view(self, view):
        if self.control_tabs.currentIndex() == 2:
            self._toggle_compare(view == "compare")
            return
        self.view_selector.setCurrentIndex(self.view_selector.findData(view))
        self._sync_views()

    def _view_changed(self):
        self._sync_views()
        self._refresh_canvas()

    def _sync_views(self):
        view = self.view_selector.currentData()
        self.source_views.select(_SOURCE_VIEWS.index(view) if view in _SOURCE_VIEWS else 0)
        self.motion_views.select(int(view == "camera_route"))
        self.grade_views.select(int(self._comparing))

    def _set_compare(self, enabled):
        self._comparing = bool(enabled and self.sample_path is not None and self.control_tabs.currentIndex() == 2)
        self._sync_views()
        self.grade_note.setVisible(self._comparing)
        if not self._comparing:
            self.preview.set_comparison()
        if self._playing is not None:
            self._show_live_frame()
            self._play_status()
        elif self._live_cancel is None:
            self._refresh_canvas()
        self._sync_live_actions()

    def _toggle_compare(self, enabled=None):
        if self.control_tabs.currentIndex() != 2 or self.sample_path is None:
            return
        self._split_preference = not self._comparing if enabled is None else enabled
        self._set_compare(self._split_preference)

    def _schedule_autosave(self) -> None:
        if self.sample_path is not None and not self._closing:
            self._autosave_timer.start()
            if not self._restoring:
                self._history_timer.start()
                self._check_filmstrip()

    def _autosave(self) -> None:
        if self.sample_path is None or not self.sample_path.exists():
            return
        state = ProjectState(self._scene_settings(), self._camera_config())
        try:
            path = autosave_path(self._cache_root)
            if state != self._last_saved_state or not path.is_file():
                save_project(path, state)
                self._last_saved_state = state
        except (ValueError, OSError) as exc:
            self.statusBar().showMessage(f"自动保存失败 · {exc}")

    def _refresh_recovery(self) -> None:
        editing = self.sample_path is not None
        recover = not editing and recovery_path(self._cache_root) is not None
        self.return_button.setVisible(editing)
        self.restore_session_button.setVisible(recover)
        self.home_hint.setVisible(not editing and not recover)
        self.enter_action.setVisible(not editing)

    def _recover_session(self) -> None:
        path = recovery_path(self._cache_root)
        if path is not None:
            self._open_project_path(path)
        else:
            self._refresh_recovery()

    def _check_hint(self) -> None:
        hint = self.astrometry_hint.text().strip()
        if hint and resolve_target_hint(hint) is None:
            self.statusBar().showMessage("无法识别提示，请输入天体名或赤经、赤纬，如 M42 或 83.82,-5.39")

    def _needs_route(self) -> bool:
        return (not self._closing and self.scene is not None and self._explore_camera is None
                and self.screens.currentWidget() is self.editor
                and (self.view_selector.currentData() == "camera_route"
                     or (self.control_tabs.currentIndex() == 1 and self._built_cfg == self._scene_config())))

    def _warm_material(self):
        # Start as soon as a selected cloud scene is ready. Planning and
        # foreground rendering share the same cancellable material cache.
        mode = self.camera_mode.currentData()
        if (self.screens.currentWidget() is not self.editor or not self._scene_ready()
                or mode not in REVEAL_CAMERAS or self._explore_camera is not None
                or self._job or self._warm_job or self._closing):
            return
        scene = self.scene
        self._warm_key = (id(scene), mode)
        cancel = Event()
        job = self._warm_job = _Job(lambda _: _scene_for_camera(scene, mode, cancel_event=cancel),
                                   cancel, finish_cleanup=False)
        job.finished.connect(self._warm_finished)
        job.start()

    def _warm_finished(self):
        self._warm_job = None
        if not self._closing and self._warm_key != (id(self.scene), self.camera_mode.currentData()):
            self._warm_timer.start()

    def _refresh_route(self):
        if self._warm_job is not None:
            changed = self._warm_key != (id(self.scene), self.camera_mode.currentData())
            unused = not self._scene_ready() or self.screens.currentWidget() is not self.editor
            if changed or unused:
                self._warm_job.cancel.set()
        if self._restoring:
            return
        if not self._needs_route():
            self._route_timer.stop()
            if self._route_job is not None:
                self._route_job.cancel.set()
            if self._route_source is not self.scene:
                self._route_source = self._route_result = None
            self.route_plot.set_path()
            return
        if self._route_current() and self._route_result is not None:
            self.route_plot.set_path(self._route_result[0])
            return
        self._route_result = None
        self.route_plot.set_path(message="正在计算镜头路径…")
        if self.view_selector.currentData() == "camera_route":
            self.view_legend.setText("正在计算镜头路径…")
        if self._route_job is None:
            self._route_timer.start()

    def _plan_route(self) -> None:
        """Coalesce edits and keep even the first occlusion solve off the UI thread."""
        if not self._needs_route() or self._route_job is not None:
            return
        if self.camera_mode.currentData() in REVEAL_CAMERAS:
            self._warm_material()
        scene = self._route_source = self.scene
        camera = self._route_settings = self._camera_config()
        cancel = Event()
        job = self._route_job = _Job(
            lambda _: build_camera_path_for_scene(scene, camera, cancel_event=cancel),
            cancel, finish_cleanup=False,
        )
        job.result.connect(self._route_ready)
        job.error.connect(self._route_error)
        job.finished.connect(self._route_finished)
        job.start()

    def _route_current(self) -> bool:
        return (self._needs_route() and self._route_source is self.scene
                and self._route_settings == self._camera_config())

    @Slot(object)
    def _route_ready(self, result) -> None:
        if self._route_current():
            self._route_result = result
            if self.camera_mode.currentData() in REVEAL_CAMERAS:
                self._warm_timer.start()
            self.route_plot.set_path(result[0])
            if (self.view_selector.currentData() == "camera_route" and self._playing is None
                    and self._live_cancel is None):
                self._refresh_canvas()

    @Slot(str)
    def _route_error(self, message: str) -> None:
        if self._route_current():
            self.route_plot.set_path(message="轨迹计算失败")
            self.route_plot.setToolTip(message)
            if self.view_selector.currentData() == "camera_route":
                self.view_legend.setText(message)

    @Slot()
    def _route_finished(self) -> None:
        self._route_job = None
        if not self._route_current():
            self._route_source = self._route_result = None
            if self._needs_route():
                self._route_timer.start()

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

    def _tab_changed(self, index: int) -> None:
        self._update_step_heading(index)
        if index == 3:
            self._load_hardware()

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

        self._start_job(lambda _: clean_reproducible_cache(self._cache_root),
                        finished, "清理可再生缓存")

    def _project_toolbar(self) -> QWidget:
        bar = TitleBar()
        bar.setObjectName("topbar")
        bar.setFixedHeight(58)
        row = QHBoxLayout(bar)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(7)
        self.sidebar_toggle = button_icon("panel", "展开或收起侧栏")
        self.sidebar_toggle.clicked.connect(self._toggle_sidebar)
        self.filename_label = _FileLabel("未载入素材")
        self.filename_label.setTextFormat(Qt.TextFormat.PlainText)
        self.filename_label.setObjectName("filename")
        self.filename_label.setMaximumWidth(275)
        self.target_badge = studio_label("", "badge")
        self.target_badge.hide()
        self.scene_summary = _FileLabel("等待素材")
        self.scene_summary.setObjectName("summary")
        self.status_dot = studio_label("", "statusDot")
        self.status_dot.setPixmap(theme.icon("check", theme.MUTED, 14).pixmap(14))
        self.undo_button = button_icon("undo", "撤销  Ctrl+Z")
        self.redo_button = button_icon("redo", "重做  Ctrl+Y")
        self.undo_button.clicked.connect(lambda: self._history_move(-1))
        self.redo_button.clicked.connect(lambda: self._history_move(1))
        self.open_project_button = button_icon("folder", "打开工程  Ctrl+O", text="打开工程")
        self.save_project_button = button_icon("save", "保存工程  Ctrl+S", text="保存工程")
        self.save_project_button.clicked.connect(self._save_project)
        self.open_project_button.clicked.connect(self._open_project)
        row.addWidget(self.sidebar_toggle)
        row.addWidget(self.filename_label)
        row.addWidget(self.target_badge)
        row.addSpacing(6)
        row.addWidget(self.status_dot)
        row.addWidget(self.scene_summary, 1)
        row.addWidget(self.undo_button)
        row.addWidget(self.redo_button)
        row.addSpacing(8)
        row.addWidget(self.open_project_button)
        row.addWidget(self.save_project_button)
        row.addSpacing(9)
        self.add_window_controls(row)
        return bar

    def _home_panel(self):
        home = QWidget()
        home.setObjectName("home")
        home.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        layout = QVBoxLayout(home)
        layout.setContentsMargins(10, 4, 10, 8)
        layout.setSpacing(0)
        header = TitleBar()
        controls = QHBoxLayout(header)
        controls.setContentsMargins(0, 0, 0, 0)
        controls.addStretch()
        self.home_more = QPushButton("•••")
        self.home_more.setObjectName("ghost")
        self.home_more.setToolTip("更多选项")
        self.home_more.setAccessibleName("更多选项")
        self.home_more.setFixedSize(38, 32)
        self.home_more.setCursor(Qt.CursorShape.PointingHandCursor)
        menu = QMenu(self.home_more)
        self.home_more.setMenu(menu)
        self.recent_menu = menu.addMenu("最近工程")
        menu.addAction("选择样本目录…", lambda: self._choose_source(True))
        menu.addAction("多通道合成…", self._choose_channels)
        self.enter_action = menu.addAction("进入工作台", self._show_editor)
        controls.addWidget(self.home_more)
        self.add_window_controls(controls)
        layout.addWidget(header)
        layout.addStretch()
        content = QWidget(home)
        body = QVBoxLayout(content)
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(0)
        self.opening = Opening(home, content=content)
        center = Qt.AlignmentFlag.AlignHCenter
        layout.addWidget(self.opening, 0, center)
        body.addWidget(studio_label("DeepSkyCraft", "brandTitle"), 0, center)
        body.addSpacing(6)
        body.addWidget(studio_label("深空照片三维重建与运镜创作"), 0, center)
        body.addSpacing(31)
        actions = QHBoxLayout()
        actions.setSpacing(16)
        self.new_card = HomeCard("从照片开始", "导入深空照片，构建三维场景", True)
        self.open_card = HomeCard("打开工程", "继续编辑已保存的作品")
        self.new_card.clicked.connect(lambda: self._choose_source(False))
        self.open_card.clicked.connect(self._open_project)
        actions.addWidget(self.new_card)
        actions.addWidget(self.open_card)
        body.addLayout(actions)
        body.addSpacing(19)
        foot = QWidget()
        foot.setFixedHeight(34)
        row = QHBoxLayout(foot)
        row.setContentsMargins(0, 0, 0, 0)
        self.home_hint = studio_label("可拖入照片或工程文件   ·   原片只读")
        self.restore_session_button = button_icon("reset", "恢复上次会话", text="恢复上次会话")
        self.restore_session_button.clicked.connect(self._recover_session)
        self.return_button = button_icon("arrow", "回到工作台", text="回到工作台")
        self.return_button.clicked.connect(self._show_editor)
        for item in (self.home_hint, self.restore_session_button, self.return_button):
            row.addWidget(item)
        body.addWidget(foot, 0, center)
        layout.addWidget(content, 0, center)
        layout.addStretch()
        layout.addSpacing(42)
        return home

    def _show_home(self):
        if self._job is not None:
            return
        self._stop_explore()
        self._stop_live_preview()
        self._seeking.stop()
        self._set_focused(False)
        self._cancel_detail_preview()
        self._refresh_recovery()
        self.screens.setCurrentWidget(self.home)
        self.home.setFocus(Qt.FocusReason.OtherFocusReason)
        self._refresh_route()
        self.statusBar().clearMessage()
        self.quality_label.hide()

    def _show_editor(self):
        self.screens.setCurrentWidget(self.editor)
        self._show_quality()
        self._refresh_route()
        if self.control_tabs.currentIndex() == 2:
            self._detail_timer.start()

    def _remember_project(self):
        if self._project_path is None or self._source_preview is None:
            return
        path = self._project_path
        self._recent.pop(path, None)
        duration = self._camera_config().duration_sec
        mode = self.camera_mode.currentText()
        size = self.output_width.currentText().partition(" ")[0]
        self._recent[path] = (photo_thumb(self._source_preview, 160, 108), mode, f"{mode}  ·  {duration:g} 秒  ·  {size}")
        if len(self._recent) > 3:
            self._recent.pop(next(iter(self._recent)))
        self._persist_recent()

    def _persist_recent(self):
        self._display_recents()
        try:
            workflow.write_recent(self._recent_path, self._recent)
        except (OSError, ValueError) as exc:
            self.statusBar().setToolTip(f"最近工程未能保存 · {exc}")

    def _forget_recent(self, project):
        self._recent.pop(project, None)
        self._persist_recent()

    def _display_recents(self):
        self.recent_menu.clear()
        self.recent_menu.menuAction().setVisible(bool(self._recent))
        layout = self.rail_recents.layout()
        if layout is None:
            layout = QVBoxLayout(self.rail_recents)
            layout.setContentsMargins(0, 18, 0, 0)
            layout.setSpacing(6)
        while layout.count():
            old = layout.takeAt(0).widget()
            old.hide()
            old.deleteLater()
        if self._recent:
            layout.addWidget(studio_label("  最近工程"))
        for project in reversed(self._recent):
            title = project_name(project)
            image, mode, spec = self._recent[project]
            action = self.recent_menu.addAction(title.replace("&", "&&"))
            action.setToolTip(f"{project}\n{spec}")
            action.triggered.connect(lambda checked=False, p=project: self._resume_project(p))
            button = RecentProject(title, image, mode, compact=True)
            button.setToolTip(f"{project}\n右键可从最近工程中移除")
            button.setContextMenuPolicy(Qt.ContextMenuPolicy.ActionsContextMenu)
            remove = button.addAction("从最近工程移除")
            remove.triggered.connect(lambda checked=False, p=project: self._forget_recent(p))
            button.clicked.connect(lambda checked=False, p=project: self._resume_project(p))
            layout.addWidget(button)

    def _resume_project(self, path):
        if self._job is not None:
            return
        if self._project_path == path:
            self._show_editor()
        elif not path.is_file():
            file, _ = QFileDialog.getOpenFileName(self, f"重新定位工程 · {path.name}", str(path.parent), _PROJECT_FILTER)
            if file:
                self._open_project_path(Path(file), previous=path)
        else:
            self._open_project_path(path)

    def _navigation_rail(self) -> QWidget:
        rail = QWidget()
        rail.setObjectName("rail")
        layout = QVBoxLayout(rail)
        layout.setContentsMargins(10, 10, 10, 5)
        layout.setSpacing(5)
        title = TitleBar()
        brand = QHBoxLayout(title)
        brand.setContentsMargins(4, 0, 0, 0)
        mark = QLabel()
        mark.setPixmap(self.windowIcon().pixmap(34))
        brand.addWidget(mark)
        self.wordmark = studio_label("DeepSkyCraft", "wordmark")
        brand.addWidget(self.wordmark)
        brand.addStretch()
        layout.addWidget(title)
        layout.addSpacing(23)
        self.step_buttons = QButtonGroup(self)
        self.step_numbers = []
        for i, (title, glyph) in enumerate(_STEPS):
            button = button_icon(glyph, title, text=title, checkable=True)
            number = studio_label(f"{i + 1:02d}", "stepNumber")
            number.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
            badge = QHBoxLayout(button)
            badge.setContentsMargins(0, 0, 10, 0)
            badge.addStretch()
            badge.addWidget(number)
            self.step_numbers.append(number)
            button.setToolTip(f"第 {i + 1} 步 · {title}")
            self.step_buttons.addButton(button, i)
            layout.addWidget(button)
        self.step_buttons.idClicked.connect(self._show_step)
        self.rail_recents = QWidget()
        layout.addWidget(self.rail_recents)
        layout.addStretch()
        self.home_button = button_icon("home", "返回首页", text="返回首页")
        self.settings_button = button_icon("gear", "设置与帮助", text="设置与帮助")
        self.home_button.clicked.connect(self._show_home)
        self.settings_button.clicked.connect(self._settings)
        for button in (self.home_button, self.settings_button):
            layout.addWidget(button)
        for button in (*self.step_buttons.buttons(), self.home_button, self.settings_button):
            button.setObjectName("nav")
            button.setFixedHeight(40)
            button.setIconSize(QSize(18, 18))
            button.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        return rail

    def _settings(self):
        self._load_hardware()
        self._update_cache_label()
        theme.dark_title_bar(self.settings_dialog)
        self.settings_dialog.open()

    def _toggle_sidebar(self):
        self._collapsed = not self._collapsed
        self._resize_editor()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, "rail"):
            self._resize_editor()

    def _resize_editor(self):
        small = self.width() < 1250
        compact = small or self._collapsed
        self.rail.setFixedWidth(64 if compact else 164 if self.width() < 1360 else 180)
        self.wordmark.setVisible(not compact)
        self.rail_recents.setVisible(not compact)
        for number in self.step_numbers:
            number.setVisible(not compact)
        for button in (*self.step_buttons.buttons(), self.home_button, self.settings_button):
            button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly if compact
                                      else Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.drawer.setFixedWidth(302 if self.width() < 1120 else 308 if self.width() < 1550 else 334)
        for button in (self.open_project_button, self.save_project_button):
            button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly if self.width() < 1120
                                      else Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.scene_summary.setVisible(self.width() >= 1080)
        self._sync_transport()

    def _set_focused(self, focused):
        self._focused = focused
        for part in (self.rail, self.topbar, self.drawer):
            part.setVisible(not focused)
        self.editor.layout().setContentsMargins(16 if focused else 0, 8 if focused else 0, 16, 0)
        self.full_button.setIcon(theme.icon("shrink" if focused else "expand"))
        self.full_button.setChecked(focused)

    def _preview_panel(self) -> QWidget:
        panel = QWidget()
        panel.setObjectName("workspace")
        body = QVBoxLayout(panel)
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(10)
        self.canvas_tools = QWidget()
        tools = QHBoxLayout(self.canvas_tools)
        tools.setContentsMargins(0, 0, 0, 0)
        tools.setSpacing(4)
        self.view_selector = _combo([("星云预览", "preview"), ("深度图", "depth"), ("暗尘埃掩膜", "dust"),
                                     ("厚度图", "thickness"), ("恒星距离分布", "star_distance"),
                                     ("镜头路线预览", "camera_route")])
        self.view_selector.setParent(panel)
        self.view_selector.hide()
        self.view_selector.currentIndexChanged.connect(self._view_changed)
        self.source_views = Segments(("首帧", "深度", "厚度", "暗尘埃", "恒星距离"))
        self.motion_views = Segments(("画面预览", "镜头路线"), ("photo", "path"))
        self.grade_views = Segments(("画面预览", "A/B 对比"), ("photo", "compare"))
        self.compare_button = self.grade_views.group.button(1)
        self.compare_button.setToolTip("同一帧调色前后 · C")
        self.export_view = studio_label("成片预览", "section")
        self.source_views.setFixedWidth(335)
        self.motion_views.setFixedWidth(216)
        self.grade_views.setFixedWidth(216)
        self.source_views.selected.connect(lambda i: self._select_view(_SOURCE_VIEWS[i]))
        self.motion_views.selected.connect(lambda i: self._select_view(("preview", "camera_route")[i]))
        self.grade_views.selected.connect(lambda i: self._toggle_compare(bool(i)))
        tools.addWidget(self.source_views)
        tools.addWidget(self.motion_views)
        tools.addWidget(self.grade_views)
        tools.addWidget(self.export_view)
        tools.addStretch()
        self.interaction_mode = QButtonGroup(self)
        self.focus_mode_button = button_icon("target", "返回焦点选点", text="退出探索", checkable=True)
        self.focus_mode_button.setChecked(True)
        self.explore_button = button_icon("compass", "自由探索 (WASD)", text="自由探索", checkable=True)
        self.explore_button.toggled.connect(self._toggle_explore)
        for index, button in enumerate((self.focus_mode_button, self.explore_button)):
            self.interaction_mode.addButton(button, index)
        tools.addWidget(self.explore_button)
        self.safe_frame = button_icon("crop", "安全框", checkable=True)
        self.safe_frame.setChecked(False)
        self.safe_frame.toggled.connect(self._update_crop_overlay)
        tools.addWidget(self.safe_frame)
        self.zoom_button = QPushButton("适应")
        self.zoom_button.setObjectName("ghost")
        self.zoom_button.setToolTip("适应画布 / 2 倍放大，按住右键平移")
        self.zoom_button.clicked.connect(self._zoom)
        tools.addWidget(self.zoom_button)
        self.full_button = button_icon("expand", "专注预览  F", checkable=True)
        self.full_button.clicked.connect(self._set_focused)
        tools.addWidget(self.full_button)
        body.addWidget(self.canvas_tools)
        self.preview = FocusPreviewWidget()
        self.preview.focus_picked.connect(self._pick_focus)
        self.preview.marker_dragged.connect(self._move_focus)
        self.preview.bows_edited.connect(self._set_arc_bows)
        self.preview.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        body.addWidget(self.preview, 1)
        self.view_legend = CanvasLegend(self.preview)
        self.transport = QWidget()
        transport = QVBoxLayout(self.transport)
        transport.setContentsMargins(0, 0, 0, 0)
        transport.setSpacing(2)
        actions = QHBoxLayout()
        actions.setSpacing(5)
        self.timeline = Filmstrip()
        self.timeline.setRange(0, 10 * _FPS - 1)
        self.timeline.setAccessibleName("预览时间轴")
        self.timeline_value = QLabel("0%", self.transport)
        self.timeline_value.hide()
        self.timeline_middle = _FileLabel("镜头中段")
        self.timeline_middle.setObjectName("muted")
        self.timeline_middle.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.timeline_middle.hide()
        self.timecode = studio_label("00:00.00 / 00:10.00", "timecode")
        self.timeline.valueChanged.connect(self._timeline_changed)
        self.timeline.sliderReleased.connect(self._finish_seek)
        self.timeline.actionTriggered.connect(self._timeline_action)
        self.focus_status = studio_label("", wrap=True)
        self.prev_frame = button_icon("prev", "上一帧  ←")
        self.next_frame = button_icon("next", "下一帧  →")
        self.prev_frame.clicked.connect(lambda: self._step_frame(-1))
        self.next_frame.clicked.connect(lambda: self._step_frame(1))
        self.preview_button = button_icon("eye", "精细预览当前帧")
        self.preview_button.clicked.connect(self._finish_seek)
        self.play_preview_button = button_icon("play", "动态预览")
        self.play_preview_button.setObjectName("play")
        self.play_preview_button.setFixedSize(32, 32)
        self.play_preview_button.clicked.connect(self._toggle_live_preview)
        self.loop_button = button_icon("repeat", "循环播放", checkable=True)
        self.loop_button.setChecked(True)
        self.speed = _combo([(f"{value:g}×", value) for value in (.25, .5, 1., 1.5, 2.)], 2)
        self.speed.setObjectName("speed")
        self.speed.setFixedWidth(71)
        self.speed.setAccessibleName("预览速度")
        self.speed.currentIndexChanged.connect(self._speed_changed)
        for control in (self.prev_frame, self.play_preview_button, self.next_frame, self.timecode,
                        self.loop_button, self.speed, self.preview_button):
            actions.addWidget(control)
        actions.addStretch()
        actions.addWidget(self.timeline_middle, 1)
        transport.addLayout(actions)
        transport.addWidget(self.timeline)
        body.addWidget(self.transport)
        self.explore_bar = QWidget()
        self.explore_bar.setObjectName("transport")
        self.explore_bar.setFixedHeight(46)
        controls = QHBoxLayout(self.explore_bar)
        controls.setContentsMargins(9, 0, 9, 0)
        hint = QLabel("WASD · Q/E · 拖拽")
        hint.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        hint.setToolTip("WASD 移动 · Q/E 升降 · 拖拽转视角 · Shift 加速 · R 回原位")
        controls.addWidget(hint, 1)
        self.explore_record = QPushButton("记录机位  K")
        self.explore_record.setObjectName("primary")
        self.explore_record.clicked.connect(self._record_key)
        controls.addWidget(self.explore_record)
        self.explore_safe = QCheckBox("防露边")
        self.explore_safe.setChecked(True)
        self.explore_safe.toggled.connect(self._explore_set_safe)
        controls.addWidget(self.explore_safe)
        self.explore_reset = QPushButton("重置视角")
        self.explore_reset.clicked.connect(self._explore_home)
        controls.addWidget(self.explore_reset)
        self.explore_save = QPushButton("截图")
        self.explore_save.clicked.connect(self._explore_screenshot)
        controls.addWidget(self.explore_save)
        self.explore_exit_button = self.focus_mode_button
        controls.addWidget(self.explore_exit_button)
        self.explore_bar.hide()
        body.addWidget(self.explore_bar)
        return panel

    @staticmethod
    def _drawer_scroll() -> tuple[QScrollArea, QVBoxLayout]:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        panel = QWidget()
        panel.setObjectName("drawerPage")
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(16, 0, 16, 12)
        layout.setSpacing(12)
        scroll.setWidget(panel)
        return scroll, layout

    def _control_panel(self) -> QWidget:
        panel = QWidget()
        panel.setObjectName("drawer")
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 0, 4)
        layout.setSpacing(0)
        heading = QHBoxLayout()
        heading.setContentsMargins(17, 12, 12, 10)
        self.step_title = studio_label("", "stepTitle")
        self.reset_section = button_icon("reset", "重置当前页参数")
        self.reset_section.clicked.connect(self._reset_section)
        self.step_count = studio_label("", "badge")
        heading.addWidget(self.step_title, 1)
        heading.addWidget(self.step_count)
        heading.addWidget(self.reset_section)
        layout.addLayout(heading)
        self.control_tabs = QTabWidget()
        self.control_tabs.tabBar().hide()
        pages = []
        for title, _ in _STEPS:
            scroll, page = self._drawer_scroll()
            self.control_tabs.addTab(scroll, title)
            pages.append(page)
        layout.addWidget(self.control_tabs, 1)
        self._scene_controls(pages[0])
        self._camera_controls(pages[1])
        self._grade_controls(pages[2])
        self._export_controls(pages[3])
        for group in panel.findChildren(QGroupBox):
            form = group.layout()
            form.setContentsMargins(0, 0, 0, 0)
            form.setSpacing(11)
            if isinstance(form, QFormLayout):
                form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
                form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
                form.setHorizontalSpacing(14)
        self.build_footer = QWidget()
        self.build_footer.setObjectName("footer")
        footer = QVBoxLayout(self.build_footer)
        footer.setContentsMargins(16, 12, 16, 10)
        self.cancel_build_button = QPushButton("取消构建")
        self.cancel_build_button.setObjectName("primary")
        self.cancel_build_button.clicked.connect(self._cancel_build)
        self.step_hint = studio_label("", wrap=True)
        self.next_step = QPushButton()
        self.next_step.setObjectName("primary")
        self.next_step.setIcon(theme.icon("arrow", theme.INK))
        self.next_step.clicked.connect(self._advance_step)
        footer.addWidget(self.step_hint)
        for button in (self.build_button, self.next_step, self.cancel_build_button, self.export_button, self.web_export_button):
            button.setFixedHeight(37)
            footer.addWidget(button)
        layout.addWidget(self.build_footer)
        return panel

    def _show_step(self, step: int) -> None:
        if self.control_tabs.currentIndex() != step:
            self.control_tabs.setCurrentIndex(step)
        elif step == 0:
            self._update_step_heading(step)

    def _update_step_heading(self, step: int) -> None:
        self.step_buttons.button(step).setChecked(True)
        self.step_title.setText(_STEPS[step][0])
        self.step_count.setText(f"{step + 1:02d} / 04")
        self.reset_section.setToolTip("重置" + _STEPS[step][0] + "参数")
        if step != 1 and self._explore_camera is not None:
            self._stop_explore()
        if step == 2 and self._live_cancel is not None:
            self._stop_live_preview(restore_timeline=False)
        if step == 0:
            self._seeking.stop()
            self._stop_live_preview()
        elif step == 2 and self._playing and self._playing.sources is None:
            self._stop_live_preview(restore_timeline=False)
        self.source_views.setVisible(step == 0)
        self.motion_views.setVisible(step == 1)
        self.grade_views.setVisible(step == 2)
        self.export_view.setVisible(step == 3)
        self.explore_button.setVisible(step == 1)
        self.preview.edit_focus = step < 2
        self.preview.show_guides = self._playing is None and self._explore_camera is None
        if step != 1 or self.view_selector.currentData() not in ("preview", "camera_route"):
            self.view_selector.setCurrentIndex(0)
        self._set_compare(step == 2 and self._split_preference)
        if step == 2:
            self._detail_timer.start()
        else:
            self._cancel_detail_preview()
        self._sync_transport()
        self._update_timeline_label()
        self._sync_footer()
        self._refresh_route()
        self._update_specs()

    def _sync_transport(self):
        step = self.control_tabs.currentIndex()
        self.transport.setVisible(step != 0 and self._explore_camera is None)
        self.timeline_middle.setVisible(step != 2 and not self.track.enabled_track
                                        and self.camera_mode.currentData() in DESKTOP_CAMERAS)

    def _scene_ready(self):
        return self.scene is not None and self._built_cfg == self._scene_config()

    def _advance_step(self):
        if not self._scene_ready():
            self._show_step(0)
            if self.sample_path is None:
                self._choose_source(False)
            return
        step = self.control_tabs.currentIndex()
        if step in (1, 2):
            self._completed[step] = self._step_key(step)
        self._show_step(min(3, step + 1))

    def _step_key(self, step):
        camera = self._camera_config()
        if step == 3:
            return self._built_cfg, camera, self.export_modes.group.checkedId()
        if step == 1:
            camera = replace(camera, post_process=PostProcessConfig())
        return self._built_cfg, replace(camera, also_export_1080p=False, output_width=1920, out_dir=Path())

    def _sync_steps(self):
        ready = self._scene_ready()
        current = self.control_tabs.currentIndex()
        for i, number in enumerate(self.step_numbers):
            done = ready and (i == 0 or (i in self._completed and self._completed[i] == self._step_key(i)))
            title = _STEPS[i][0]
            status = "已完成" if done else "进行中" if current == i else "待完成"
            button = self.step_buttons.button(i)
            button.setAccessibleName(f"{title} · {status}")
            button.setToolTip(f"第 {i + 1} 步 · {title} · {status}")
            if done:
                number.setPixmap(theme.icon("check", theme.GOLD, 16).pixmap(16))
            else:
                number.setText(f"{i + 1:02d}")
                color = theme.GOLD if current == i else theme.QUIET
                number.setStyleSheet(f"color: {color};")

    def _sync_footer(self):
        step = self.control_tabs.currentIndex()
        self._sync_steps()
        kind = self.export_modes.group.checkedId()
        building = self._build_cancel is not None
        ready = self._scene_ready()
        batch = step == 3 and kind == 2
        export = step == 3 and ready and not building
        self.build_footer.setVisible(step == 0 if building else not batch)
        self.cancel_build_button.setVisible(building)
        self.build_button.setVisible(step == 0 and not building and not ready)
        self.build_button.setText("导入照片" if self.sample_path is None else
                                  "重新构建 3D 场景" if self.scene else "构建 3D 场景")
        self.build_button.setIcon(theme.icon("plus" if self.sample_path is None else "cube", theme.INK))
        self.rebuild_button.setVisible(ready and step == 0 and not building)
        self.rebuild_button.setEnabled(self._job is None)
        self.next_step.setVisible(not building and not batch and ((ready and step < 3) or (not ready and step > 0)))
        self.next_step.setEnabled(self._job is None)
        self.export_button.setVisible(export and kind == 0)
        self.web_export_button.setVisible(export and kind == 1)
        self.reset_section.setVisible(step != 3 or kind == 0)
        if ready:
            hints = ("场景已就绪，可以开始设计镜头。", "播放检查镜头节奏，满意后进入调色。",
                     "调色完成后，检查画幅和输出设置。", "确认预览和保存位置后导出。")
            hint = hints[step]
            if step == 3 and self._completed.get(3) == self._step_key(3):
                hint = "已导出，可打开输出目录查看成片。" if kind == 0 else "网页 3D 包已导出。"
            if step < 3:
                self.next_step.setText("下一步 · " + _STEPS[step + 1][0])
            elif kind == 1 and (self.scene.engine != "hd_cloud" or self.camera_mode.currentData() in DESKTOP_CAMERAS or self.track.enabled_track):
                hint = "网页导出需要高清云层和支持网页的镜头。"
        else:
            hint = ("先选择一张深空照片。" if self.sample_path is None else
                    "重建参数有变化，请重新构建。" if self.scene else "先构建场景，再设计镜头。")
            self.next_step.setText("选择照片" if self.sample_path is None else "返回素材与重建")
        self.step_hint.setText(hint)
        self.step_hint.setVisible(not building and not batch)

    def _scene_controls(self, layout: QVBoxLayout) -> None:
        self.input_group = QGroupBox()
        self.input_group.setObjectName("plain")
        source = QVBoxLayout(self.input_group)
        self.thumb = QLabel()
        self.thumb.setFixedSize(62, 46)
        self.thumb.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.thumb.setPixmap(theme.icon("photo", size=28).pixmap(28))
        self.source_label = _FileLabel("尚未选择")
        self.source_label.setTextFormat(Qt.TextFormat.PlainText)
        self.source_label.setObjectName("filename")
        self.source_size = studio_label("选择或拖入照片")
        self.import_button = QPushButton("导入")
        self.import_button.setObjectName("ghost")
        self.import_button.clicked.connect(lambda: self._choose_source(False))
        summary = QHBoxLayout()
        summary.addWidget(self.thumb)
        name = QVBoxLayout()
        name.setSpacing(3)
        name.addWidget(self.source_label)
        name.addWidget(self.source_size)
        summary.addLayout(name, 1)
        summary.addWidget(self.import_button)
        source.addLayout(summary)
        self._layer_labels: dict[str, QLabel] = {}
        self._layer_clear_buttons: dict[str, QPushButton] = {}
        advanced = QPushButton("图层与多通道合成")
        advanced.setIcon(theme.icon("stack"))
        advanced.setCheckable(True)
        source.addWidget(advanced)
        layers_panel = QWidget()
        layers_layout = QVBoxLayout(layers_panel)
        layers_layout.setContentsMargins(0, 0, 0, 0)
        layers_panel.hide()
        advanced.toggled.connect(layers_panel.setVisible)
        source.addWidget(layers_panel)
        self.compose_button = QPushButton("多通道合成 (LRGB/SHO)…")
        self.compose_button.clicked.connect(self._choose_channels)
        layers_layout.addWidget(self.compose_button)
        misc = QHBoxLayout()
        directory = QPushButton("选择样本目录")
        directory.clicked.connect(lambda: self._choose_source(True))
        misc.addWidget(directory)
        self.clear_source_button = QPushButton("清除素材")
        self.clear_source_button.clicked.connect(self._clear_source)
        misc.addWidget(self.clear_source_button)
        layers_layout.addLayout(misc)
        for kind, caption in (("starless", "无星图"), ("stars", "恒星图")):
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

        self.build_group = QGroupBox("场景重建")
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
        depth_value, thickness_value = ParameterValue(self.depth_range), ParameterValue(self.cloud_thickness)
        self.depth_range.valueChanged.connect(self._build_settings_changed)
        self.cloud_thickness.valueChanged.connect(self._build_settings_changed)
        self.use_gaia.toggled.connect(self._build_settings_changed)
        self.build_button = QPushButton("构建 3D 场景")
        self.build_button.setObjectName("primary")
        self.build_button.clicked.connect(lambda: self._request_build() if self.sample_path else self._choose_source(False))
        self.rebuild_button = button_icon("reset", "使用当前设置重新构建", text="重新构建")
        self.rebuild_button.clicked.connect(self._request_build)
        preset_row = QHBoxLayout()
        self.preset_combo = _combo([("当前天体默认", "target_default"), *[
            (preset.name, key) for key, preset in BUILTIN_PRESETS.items()
        ]])
        self.apply_preset_button = QPushButton("套用预设")
        self.apply_preset_button.clicked.connect(self._apply_preset)
        self.build_button.setIcon(theme.icon("cube", theme.INK))
        preset_row.addWidget(self.apply_preset_button)
        manage = QPushButton("管理")
        menu = QMenu(manage)
        self.save_preset_action = menu.addAction("存为预设", partial(self._save_named, "reconstruction"))
        self.delete_preset_action = menu.addAction("删除预设", partial(self._delete_named, "reconstruction"))
        manage.setMenu(menu)
        preset_row.addWidget(manage)
        self.preset_combo.currentIndexChanged.connect(self._sync_named_actions)
        build.addRow("重建引擎", self.engine)
        self.depth_range_row = _slider_row(self.depth_range, depth_value)
        self.cloud_thickness_row = _slider_row(self.cloud_thickness, thickness_value)
        build.addRow("深度强度", self.depth_range_row)
        build.addRow("云层厚度", self.cloud_thickness_row)
        self.cavity_mode = QCheckBox("电离空腔深度 (Cavity)")
        self.cavity_mode.setToolTip("将发射或反射星云的明亮核心向后凹入，并抬升周围气体亮边")
        self.cavity_mode.toggled.connect(self._cavity_changed)
        build.addRow(self.cavity_mode)
        build.addRow("采样层数", self.depth_samples)
        build.addRow("模式", self.volume_mode)
        build.addRow("网格精度", self.grid_quality)
        build.setRowVisible(self.volume_mode, False)
        build.setRowVisible(self.grid_quality, False)
        build.addRow(studio_label("星点与星表", "section"))
        self.star_count = studio_label("构建后统计", "data")
        build.addRow("恒星精灵", self.star_count)
        build.addRow(self.use_gaia)
        more = QPushButton("高级设置")
        more.setObjectName("fold")
        more.setCheckable(True)
        more.setIcon(theme.icon("right", size=12))
        build.addRow(more)
        advanced_panel = QWidget()
        options = QFormLayout(advanced_panel)
        options.setContentsMargins(0, 0, 0, 0)
        options.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        advanced_panel.hide()
        more.toggled.connect(advanced_panel.setVisible)
        more.toggled.connect(lambda on: more.setIcon(theme.icon("down" if on else "right", size=12)))
        self.astrometry_hint = QLineEdit()
        self.astrometry_hint.setAccessibleName("天体名/坐标提示（可选）")
        self.astrometry_hint.setToolTip("可选 · 输入天体名、十进制度或时分秒坐标，辅助 ASTAP 定位")
        self.astrometry_hint.setPlaceholderText("如 M42 / NGC7000 / 83.82,-5.39")
        self.astrometry_hint.textChanged.connect(self._build_settings_changed)
        self.astrometry_hint.editingFinished.connect(self._check_hint)
        options.addRow("定位提示", self.astrometry_hint)
        options.addRow("风格预设", self.preset_combo)
        options.addRow(preset_row)
        options.addRow(self.focus_status)
        build.addRow(advanced_panel)
        layout.addWidget(self.build_group)
        layout.addWidget(self.rebuild_button)
        layout.addStretch()

    def _camera_controls(self, layout: QVBoxLayout) -> None:
        self.camera_group = QGroupBox()
        self.camera_group.setObjectName("plain")
        camera = QFormLayout(self.camera_group)
        self.camera_mode = _combo([
            ("星际飞船穿越", "starship_voyage"),
            ("椭圆横掠", "elliptical"),
            ("云间漫游", "cloud_drift"),
            ("云体穿行", "cloud_volume"),
            ("穿云追光", "cloud_reveal"),
            ("沉浸穿云", "cloud_immersion"),
            ("深邃直推", "push_in"),
            ("轻柔呼吸视差", "breathe"),
            ("多点巡航", "multi_focus"),
        ], selected=1)
        self.camera_mode.setObjectName("motion")
        self.camera_mode.setAccessibleName("镜头类型")
        for i in range(self.camera_mode.count()):
            self.camera_mode.setItemIcon(i, theme.icon("path", theme.GOLD))
        self.route_plot = RoutePlot()
        self.route_plot.seek.connect(self._seek_fraction)
        self.dolly = _slider(0, 60, 0)
        self.orbit = _slider(0, 30, 0)
        self.duration = _slider(0, len(_DURATIONS) - 1, _DURATIONS.index(10))
        self.dolly.setAccessibleName("推进深度")
        self.orbit.setAccessibleName("弧线角度")
        self.duration.setAccessibleName("时长")
        self.dolly_value = ParameterValue(self.dolly, "%")
        self.orbit_value = ParameterValue(self.orbit, "°")
        self.duration_value = QLabel("10s")
        self.dolly.valueChanged.connect(self._dolly_changed)
        self.orbit.valueChanged.connect(self._orbit_changed)
        self.duration.valueChanged.connect(self._update_timeline_duration)
        self.camera_mode.currentIndexChanged.connect(self._camera_mode_changed)
        self.reset_focus_button = QPushButton("自动选择")
        self.reset_focus_button.clicked.connect(self._reset_focus)
        self.focus_hint = QLabel("点击预览图设置焦点")
        self.focus_hint.setObjectName("muted")
        camera.addRow(self.camera_mode)
        camera.addRow(self.route_plot)
        self.track = TrackEditor()
        self.track.changed.connect(self._track_changed)
        self.track.locate.connect(self._locate_key)
        self.track.revisit.connect(self._edit_key)
        self.timeline.selected.connect(self._select_key)
        self.timeline.retimed.connect(self.track.retime)
        camera.addRow(self.track)
        self.track_help = studio_label("自由探索时按 K，记录两个机位即可自定义路线。", "muted")
        self.track_help.setWordWrap(True)
        camera.addRow(self.track_help)
        camera.addRow("推进深度", _slider_row(self.dolly, self.dolly_value))
        camera.addRow("弧线角度", _slider_row(self.orbit, self.orbit_value))
        self._sync_motion_sliders()
        self.duration.setParent(self.camera_group)
        self.duration.hide()
        self.duration_value.setObjectName("muted")
        self.duration_value.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        camera.addRow(studio_label("镜头时长", "section"), self.duration_value)
        self.duration_options = Segments([str(n) for n in _DURATIONS])
        self.duration_options.select(self.duration.value())
        self.duration_options.selected.connect(self.duration.setValue)
        camera.addRow(self.duration_options)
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
            box.setMinimumWidth(98)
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
        camera.addRow(studio_label("镜头焦点", "section"))
        self.focus_coords = studio_label("自动选择")
        focus = QHBoxLayout()
        focus.addWidget(self.reset_focus_button)
        self.pick_button = button_icon("target", "在画面指定镜头焦点", text="画面选点")
        self.pick_button.clicked.connect(self._arm_focus)
        focus.addWidget(self.pick_button)
        camera.addRow(focus)
        camera.addRow(self.focus_coords)
        self.focus_hint.setWordWrap(True)
        camera.addRow(self.focus_hint)
        self.point_panel = QWidget()
        point_layout = QVBoxLayout(self.point_panel)
        point_layout.setContentsMargins(0, 0, 0, 0)
        self.point_list = QListWidget()
        self.point_list.setAccessibleName("巡航兴趣点")
        self.point_list.setToolTip("最多 6 个焦点，不足 2 个时自动补齐")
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
        fold = QPushButton("镜头模板")
        fold.setObjectName("fold")
        fold.setIcon(theme.icon("right", size=12))
        fold.setCheckable(True)
        templates_panel = QWidget()
        template_row.setContentsMargins(0, 0, 0, 0)
        templates_panel.setLayout(template_row)
        templates_panel.hide()
        fold.toggled.connect(templates_panel.setVisible)
        fold.toggled.connect(lambda on: fold.setIcon(theme.icon("down" if on else "right", size=12)))
        camera.addRow(fold)
        camera.addRow(templates_panel)
        layout.addWidget(self.camera_group)
        layout.addStretch()

    def _grade_controls(self, layout: QVBoxLayout) -> None:
        self.grade_note = studio_label(
            "左侧 A 为调色前，右侧 B 显示当前调整。\n拖动分界线检查同一位置。", wrap=True,
        )
        layout.addWidget(self.grade_note)
        self.grade_group = QGroupBox("基础调色")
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
        for i in (0, 1, 2, 4, 3, 5, 6):
            caption, slider = captions[i], self._grade_sliders[i]
            if i == 3:
                grade.addRow(studio_label("景深与近景", "section"))
            slider.setAccessibleName(caption)
            value = ParameterValue(slider)
            slider.valueChanged.connect(self._grade_changed)
            grade.addRow(caption, _slider_row(slider, value))
        for slider in (self.closeup_sharpen, self.micro_filament):
            slider.valueChanged.connect(lambda: self._detail_timer.start())
        self.reset_grade_button = QPushButton("重置调色")
        self.reset_grade_button.clicked.connect(lambda: self._set_post_process(_WORKBENCH_GRADE))
        self.grade_zoom = QPushButton("放大检查")
        self.grade_zoom.clicked.connect(self._zoom)
        self.detail_status = studio_label("近景效果在镜头深入云层时更明显。", wrap=True)
        grade.addRow(self.detail_status)
        checks = QHBoxLayout()
        checks.addWidget(self.grade_zoom)
        checks.addWidget(self.reset_grade_button)
        grade.addRow(checks)
        layout.addWidget(self.grade_group)
        layout.addStretch()

    def _export_controls(self, layout: QVBoxLayout) -> None:
        self.export_modes = Segments(("视频", "网页 3D", "批量"))
        self.export_modes.selected.connect(self._export_mode)
        layout.addWidget(self.export_modes)
        self.export_settings = QWidget()
        group = QVBoxLayout(self.export_settings)
        group.setContentsMargins(0, 0, 0, 0)
        group.setSpacing(12)
        self.export_group = QGroupBox("视频规格")
        export = QFormLayout(self.export_group)
        group.addWidget(self.export_group)
        self.output_width = _combo([("1080p (1920)", 1920), ("1440p (2560)", 2560), ("4K (3840)", 3840)])
        self.output_width.currentIndexChanged.connect(self._aspect_changed)
        self.also_export_1080p = QCheckBox("同时转码 1080p 分享版（免重渲）")
        self.output_label = _FileLabel("outputs/ui_exports")
        self.output_label.setObjectName("muted")
        self.output_label.setTextFormat(Qt.TextFormat.PlainText)
        self.output_label.setToolTip(str(self._output_dir))
        directory = QPushButton("更改目录")
        directory.clicked.connect(self._choose_output)
        open_output = QPushButton("打开目录")
        open_output.clicked.connect(self._open_output)
        self.export_button = QPushButton("导出 MP4")
        self.export_button.setObjectName("primary")
        self.export_button.clicked.connect(self._request_export)
        self.export_button.setIcon(theme.icon("export", theme.INK))
        export.addRow("输出宽度", self.output_width)
        self.specs = {}
        for key in ("分辨率", "画幅", "帧率", "时长", "运镜"):
            value = self.specs[key] = studio_label("", "data")
            value.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            export.addRow(key, value)
        self.export_hint = studio_label("所选分辨率超过硬件推荐档位，将按所选画质导出", "warning", wrap=True)
        self.export_hint.hide()
        export.addRow(self.export_hint)
        self.output_width.currentIndexChanged.connect(self._update_export_hint)
        export.addRow(self.also_export_1080p)
        self.web_group = QGroupBox("网页互动包")
        web = QVBoxLayout(self.web_group)
        self.web_message = studio_label("", wrap=True)
        web.addWidget(self.web_message)
        back = QPushButton("返回运镜设计")
        back.clicked.connect(lambda: self._show_step(1))
        web.addWidget(back)
        group.addWidget(self.web_group)
        self.web_group.hide()
        location = QGroupBox("输出位置")
        destination = QVBoxLayout(location)
        self.output_filename = _FileLabel("请先载入素材")
        self.output_filename.setTextFormat(Qt.TextFormat.PlainText)
        destination.addWidget(self.output_filename)
        destination.addWidget(self.output_label)
        directory_row = QHBoxLayout()
        directory_row.addWidget(directory)
        directory_row.addWidget(open_output)
        destination.addLayout(directory_row)
        group.addWidget(location)
        self.check_group = QGroupBox("导出前检查")
        checks = QVBoxLayout(self.check_group)
        self.check_message = studio_label("", wrap=True)
        checks.addWidget(self.check_message)
        self.export_preview_button = QPushButton("预演动态效果")
        self.export_preview_button.clicked.connect(self._toggle_live_preview)
        self.check_frame = QPushButton("安全框")
        self.check_frame.setIcon(theme.icon("crop"))
        self.check_frame.clicked.connect(self.safe_frame.click)
        tools = QHBoxLayout()
        tools.addWidget(self.check_frame)
        tools.addWidget(self.export_preview_button)
        checks.addLayout(tools)
        self.web_export_button = QPushButton("导出网页 3D 互动包")
        self.web_export_button.setObjectName("primary")
        self.web_export_button.setIcon(theme.icon("web", theme.INK))
        self.web_export_button.clicked.connect(self._request_web_export)
        layout.addWidget(self.export_settings)
        layout.addWidget(self.check_group)
        self.batch_group = self._batch_controls()
        self.batch_group.hide()
        layout.addWidget(self.batch_group)
        layout.addStretch()

        self.settings_dialog = QDialog(self)
        self.settings_dialog.setWindowTitle("设置与帮助")
        self.settings_dialog.setMinimumWidth(390)
        settings = QVBoxLayout(self.settings_dialog)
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
        settings.addWidget(self.hardware_group)
        self.cache_group = QGroupBox("项目缓存")
        cache_row = QHBoxLayout(self.cache_group)
        self.cache_label = QLabel("缓存占用")
        self.clean_cache_button = QPushButton("清理缓存")
        self.clean_cache_button.clicked.connect(self._clean_cache)
        cache_row.addWidget(self.cache_label, 1)
        cache_row.addWidget(self.clean_cache_button)
        settings.addWidget(self.cache_group)
        settings.addWidget(studio_label("快捷键", "section"))
        settings.addWidget(studio_label("空格　播放 / 停止　　 ← →　逐帧查看\nC　调色前后对比　　 F　专注预览　　 Esc　退出当前操作\nCtrl+Z / Ctrl+Y　撤销 / 重做　　 右键拖动　平移放大画面"))
        close = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        close.rejected.connect(self.settings_dialog.reject)
        settings.addWidget(close)

    def _export_mode(self, index):
        self.export_modes.select(index)
        self.export_settings.setVisible(index != 2)
        self.export_group.setVisible(index == 0)
        self.check_group.setVisible(index == 0)
        self.web_group.setVisible(index == 1)
        self.batch_group.setVisible(index == 2)
        self._sync_footer()
        self._update_specs()

    def _update_specs(self):
        camera = self._camera_config()
        width, height = resolve_output_dimensions(self._input_aspect, camera.aspect_preset, camera.output_width)
        frames = round(camera.duration_sec * camera.fps)
        self.specs["分辨率"].setText(f"{width} × {height}" if self.sample_path else "—")
        self.specs["画幅"].setText(self.aspect_preset.currentText())
        self.specs["帧率"].setText(f"{camera.fps:g} fps")
        self.specs["时长"].setText(f"{camera.duration_sec:g} 秒 · {frames} 帧")
        self.specs["运镜"].setText(f"自由运镜 · {len(camera.view_keys)} 个机位" if camera.authored else self.camera_mode.currentText())
        name = self.scene.sample_name if self.scene is not None else None
        suffix = "_web" if self.export_modes.group.checkedId() == 1 else "_flythrough.mp4"
        self.output_filename.setText(name + suffix if name else "构建场景后显示文件名")
        self.output_filename.setToolTip(self.output_filename.text())
        self.check_message.setText("请先在素材页构建场景。" if not self.export_button.isEnabled() else
                                   "保留原图画幅。导出前可预演动态效果。" if camera.aspect_preset == "original" else
                                   "所选画幅会裁切原图。请打开安全框检查边缘。")
        self.web_message.setText(
            "当前镜头或引擎只支持视频。网页 3D 可使用高清云层和椭圆横掠等兼容镜头。"
            if camera.authored or camera.camera_mode in DESKTOP_CAMERAS or self.engine.currentData() != "hd_cloud"
            else "将场景和查看器打包到输出目录。" if name else "请先在素材页构建高清云层场景。"
        )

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

    def _scene_config(self) -> VolumeSceneConfig | None:
        if self.sample_path is None:
            return None
        return self._scene_settings()

    def _scene_settings(self) -> VolumeSceneConfig:
        edge, depth = self.grid_quality.currentData()
        return replace(
            self._scene_defaults, sample_path=self.sample_path or self._scene_defaults.sample_path,
            starless_path=self.starless_path, astrometry_hint=self.astrometry_hint.text().strip() or None,
            depth_map_path=self._scene_defaults.depth_map_path if self.engine.currentData() == "hd_cloud" else None,
            thickness_map_path=self._scene_defaults.thickness_map_path if self.engine.currentData() == "hd_cloud" else None,
            stars_path=self.stars_path, engine=self.engine.currentData(), volume_mode=self.volume_mode.currentData(),
            grid_long_edge=edge, depth_slices=depth, use_gaia=self.use_gaia.isChecked(),
            depth_range=self.depth_range.value() / 100, cloud_thickness=self.cloud_thickness.value() / 100,
            depth_samples=self.depth_samples.currentData(), target_type=self.target_type.currentData(),
            cavity_mode=self.cavity_mode.isChecked(),
        )

    def _engine_changed(self) -> None:
        hd = self.engine.currentData() == "hd_cloud"
        drift = self.camera_mode.model().item(self.camera_mode.findData("cloud_drift"))
        drift.setEnabled(hd)
        drift.setToolTip("沿明暗交界定焦侧移，呈现分层气体与尘埃遮挡" if hd else "云间漫游需要高清云层")
        volume = self.camera_mode.model().item(self.camera_mode.findData("cloud_volume"))
        volume.setEnabled(hd)
        volume.setToolTip("沿同一轨迹穿行三维云气，遮挡后的结构由照片推测" if hd else "云体穿行需要高清云层")
        reveal = self.camera_mode.model().item(self.camera_mode.findData("cloud_reveal"))
        reveal.setEnabled(hd)
        reveal.setToolTip("寻找暗尘后方的亮云，随视角计算吸收和散射" if hd else "穿云追光需要高清云层")
        immersion = self.camera_mode.model().item(self.camera_mode.findData("cloud_immersion"))
        immersion.setEnabled(hd)
        immersion.setToolTip("沿追光路线深入云层，按天体类型重建近景云丝与尘埃" if hd else "沉浸穿云需要高清云层")
        if not hd and self.camera_mode.currentData() in CLOUD_CAMERAS:
            self._select_camera_mode("elliptical")
        for widget in (self.depth_range_row, self.cloud_thickness_row, self.cavity_mode, self.depth_samples):
            self.build_form.setRowVisible(widget, hd)
        for widget in (self.volume_mode, self.grid_quality):
            self.build_form.setRowVisible(widget, not hd)
        self.use_gaia.setText("启用 ASTAP、Gaia DR3 与 Hipparcos" if hd else "启用 ASTAP 与 Gaia DR3")
        self._build_settings_changed()

    def _camera_config(self) -> CameraExportConfig:
        return CameraExportConfig(
            camera_mode=self.camera_mode.currentData(), dolly_fraction=self._dollies[self._dolly_mode],
            orbit_deg=self._angles[self._angle_mode], focus_xy=self._manual_focus,
            duration_sec=self._durations[self.duration.value()],
            fps=self._fps, output_width=self.output_width.currentData(), out_dir=self._output_dir,
            aspect_preset=self._aspect_value(), focus_points=self._focus_points,
            focus_arc_bows=self._focus_arc_bows,
            view_keys=self.track.keys, use_track=self.track.active.isChecked(),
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

    def _apply_depth_controls(self, preset: NebulaPreset | TargetProfile | VolumeSceneConfig, engine: str) -> None:
        _select_data(self.engine, engine)
        self.depth_range.setValue(round(preset.depth_range * 100))
        self.cloud_thickness.setValue(round(preset.cloud_thickness * 100))
        _select_data(self.depth_samples, preset.depth_samples)

    def _apply_profile_controls(self, preset: NebulaPreset | TargetProfile, engine: str) -> None:
        self._apply_depth_controls(preset, engine)
        self._set_camera_motion(preset.camera_mode, preset.dolly_fraction, preset.orbit_deg)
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
        if self._angles[self._angle_mode] is None:
            self._sync_motion_sliders()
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

    def _grade_changed(self):
        if self._restoring:
            return
        if self.control_tabs.currentIndex() == 2:
            if self._playing is not None:
                self._show_live_frame()
                return
            if self._live_cancel is not None:
                return
        self._refresh_canvas()

    def _cancel_detail_preview(self):
        self._detail_timer.stop()
        if self._detail_job is not None:
            self._detail_job.cancel.set()

    def _refresh_detail_preview(self) -> None:
        # Only the two renderer detail controls require a new GPU pass. Coalesce
        # rapid edits and leave the current preview (including playback) usable.
        if (self._closing or self.control_tabs.currentIndex() != 2 or self._job is not None
                or self._explore_camera is not None or not self._scene_ready()
                or self.screens.currentWidget() is not self.editor):
            return
        scene = self.scene
        playing = self._playing
        camera = self._preview_config()
        t = self._timeline_fraction()
        if playing:
            if self._cache_matches(playing):
                return
        elif (self._camera_preview is not None and self._grade_sources is not None
              and self._preview_settings == (camera, t)):
            return
        if self._detail_job is not None:
            self._detail_job.cancel.set()
            self._detail_timer.start()
            return
        width = self.preview_width.currentData()
        cancel = Event()
        live_camera = self._live_camera_config()
        sources = PreviewSources()
        if (playing and playing.sources and playing.scene is scene
                and replace(playing.camera, post_process=live_camera.post_process) == live_camera):
            sources.reference = playing.sources.before

        def render(_):
            if playing is None:
                value = _render_preview_with_pose(scene, camera, t, cancel_event=cancel, sources=sources,
                                                  session=self._still_session)
            else:
                frames, fps = render_preview_sequence(scene, live_camera, preview_width=width,
                                                      cancel_event=cancel, sources=sources)
                value = _LivePreview(scene, live_camera, frames, fps, sources)
            return scene, camera, t, playing, value, sources

        job = self._detail_job = _Job(render, cancel, finish_cleanup=False)
        job.result.connect(self._detail_ready)
        job.error.connect(self._detail_error)
        job.finished.connect(self._detail_finished)
        self.detail_status.setText("正在更新近景细节…" if playing else "正在更新当前帧…")
        job.start()

    @Slot(object)
    def _detail_ready(self, result):
        scene, camera, t, playing, value, sources = result
        if (self._closing or self.sender().cancel.is_set() or scene is not self.scene
                or self._playing is not playing or camera != self._preview_config()
                or self.control_tabs.currentIndex() != 2 or not self._scene_ready()):
            return
        if playing is not None:
            if value.frames:
                self._live_cache = self._playing = value
                self.timeline.set_frames(value.frames)
                self._show_live_frame()
        elif self._timeline_fraction() == t:
            self._camera_preview = value
            self._grade_sources = sources
            self._preview_settings = camera, t
            self._refresh_canvas()

    @Slot(str)
    def _detail_error(self, message):
        if not self._closing and not self.sender().cancel.is_set():
            self.statusBar().showMessage("细节预览失败 · " + message.splitlines()[0])

    @Slot()
    def _detail_finished(self):
        self._detail_job = None
        if not self._closing:
            self.detail_status.setText("近景效果在镜头深入云层时更明显。")

    def _timeline_fraction(self) -> float:
        return self.timeline.value() / max(self.timeline.maximum(), 1)

    def _update_timeline_label(self) -> None:
        self.timeline_value.setText(f"{self._timeline_fraction():.0%}")
        frame = f"第 {self.timeline.value() + 1} / {self.timeline.maximum() + 1} 帧"
        self.timeline_value.setToolTip(frame)
        phase = "" if self.control_tabs.currentIndex() == 2 else " · " + self.timeline_middle.text()
        self.timeline.setToolTip(f"{self.timeline_value.text()} · {frame}{phase}")
        duration = self._camera_config().duration_sec
        self.route_plot.seconds = self.timeline.maximum() / self._fps
        self.timeline.seconds = duration
        self.route_plot.fraction = self._timeline_fraction()
        self.route_plot.update()

        def timecode(seconds: float) -> str:
            minutes, rest = divmod(round(seconds * 100), 6000)
            return f"{minutes:02}:{rest // 100:02}.{rest % 100:02}"
        self.timecode.setText(f"{timecode(self.timeline.value() / self._fps)} / {timecode(duration)}")

    def _timeline_action(self, action):
        if not self.timeline.isSliderDown() and action != QSlider.SliderAction.SliderMove.value:
            self._seeking.start()

    def _seek_fraction(self, fraction):
        if self.timeline.isEnabled():
            self.timeline.setValue(round(fraction * self.timeline.maximum()))
            self._finish_seek()

    def _step_frame(self, step):
        if not self.timeline.isEnabled():
            return
        self.timeline.setValue(self.timeline.value() + step)
        self._seeking.start()

    def _finish_seek(self):
        self._seeking.stop()
        if not self.timeline.isEnabled() or self._job is not None:
            return
        if self.control_tabs.currentIndex() == 2:
            self._refresh_detail_preview()
        else:
            self._request_preview()

    def _speed_changed(self):
        if self._live_timer.isActive():
            now = monotonic()
            elapsed = (now - self._live_started) * self._play_speed
            self._play_speed = self.speed.currentData()
            self._live_started = now - elapsed / self._play_speed
            self._show_live_frame()
            self._play_status()

    def _timeline_changed(self) -> None:
        self._stop_live_preview(restore_timeline=False)
        self._update_timeline_label()
        cache = self._live_cache
        self._check_filmstrip()
        if (self._playing is None and cache and self.timeline.thumbs
                and self.view_selector.currentData() == "preview"):
            index = (int(np.argmin(abs(cache.times - self.timeline.value() / cache.camera.fps)))
                     if cache.camera.authored else round(self._timeline_fraction() * (len(cache.frames)-1)))
            self._display_sample(cache, index)

    def _update_timeline_duration(self, choice: int) -> None:
        self._stop_live_preview()
        fraction = self._timeline_fraction()
        duration = self._durations[choice]
        actual = track_duration(self.track.keys) if self.track.enabled_track else duration
        self.duration_value.setText(f"{actual:g}s")
        options = self.duration_options
        if len(options.group.buttons()) != len(self._durations) or options.group.button(choice).text() != f"{duration:g}":
            options.set_options([f"{n:g}" for n in self._durations])
        options.select(choice)
        last = round(actual * self._fps) - 1
        self.timeline.markers = key_frames(self.track.keys, self._fps) if self.track.enabled_track else ()
        self.timeline.setMaximum(last)
        self.timeline.setValue(round(fraction * last))
        self._update_timeline_label()
        self._update_specs()

    def _aspect_value(self) -> str:
        preset = self.aspect_preset.currentData()
        if preset == "custom":
            return f"custom:{self.custom_width.value():.12g}:{self.custom_height.value():.12g}"
        return preset

    def _aspect_changed(self) -> None:
        self.custom_ratio_row.setVisible(self.aspect_preset.currentData() == "custom")
        self.safe_frame.setChecked(self.aspect_preset.currentData() != "original")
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
        self.safe_frame.setToolTip("原图安全框" if preset == "original" else f"{ratio} 安全框")
        self.check_frame.setText("隐藏安全框" if self.safe_frame.isChecked() else "显示安全框")
        self._update_specs()
        self.preview.show_safe_frame = self.safe_frame.isChecked()
        self.preview.set_crop_aspect(aspect if self.safe_frame.isChecked() else None)

    def _sync_actions(self) -> None:
        idle = self._job is None
        exploring = self._explore_camera is not None
        for group in (self.input_group, self.build_group, self.export_settings):
            group.setEnabled(idle)
        self.camera_group.setEnabled(idle and not exploring)
        self.grade_group.setEnabled((idle or self._live_cancel is not None) and not exploring)
        cfg = self._scene_config()
        ready = self.scene is not None and self._built_cfg == cfg
        hd_ready = ready and self.scene.engine == "hd_cloud"
        if not hd_ready:
            self.view_selector.setCurrentIndex(0)
        self.view_selector.setEnabled(idle and hd_ready and not exploring)
        for i, button in enumerate(self.source_views.group.buttons()):
            button.setEnabled(idle and (not i or hd_ready))
        self.motion_views.group.button(0).setEnabled(idle)
        self.motion_views.group.button(1).setEnabled(idle and ready)
        self.grade_views.setEnabled(self.sample_path is not None and (idle or self._live_cancel is not None))
        self.home_button.setEnabled(idle)
        self.settings_button.setEnabled(idle)
        self.open_project_button.setEnabled(idle)
        self.reset_section.setEnabled(idle and not exploring)
        for button in (self.new_card, self.open_card, self.home_more, self.return_button):
            button.setEnabled(idle)
        self._sync_history()
        self._check_filmstrip()
        target = self.target_type.currentData()
        if target == "auto":
            target = self._detected_target
        self.cavity_mode.setEnabled(
            self.engine.currentData() == "hd_cloud" and self._scene_defaults.depth_map_path is None
            and target in (None, "emission", "reflection")
        )
        self.focus_mode_button.setEnabled(idle)
        self.hardware_group.setEnabled(idle)
        self.clean_cache_button.setEnabled(idle and not self._retiring_jobs)
        self.restore_session_button.setEnabled(idle)
        for kind, button in self._layer_clear_buttons.items():
            button.setEnabled(getattr(self, f"{kind}_path") is not None)
        self._sync_live_actions()
        self.build_button.setEnabled(idle)
        self._sync_footer()
        self.cancel_build_button.setEnabled(self._build_cancel is not None and not self._build_cancel.is_set())
        self.clear_source_button.setEnabled(idle and self.sample_path is not None)
        self.save_project_button.setEnabled(idle and self.sample_path is not None)
        self.reset_focus_button.setEnabled(idle and self.sample_path is not None)
        self.export_button.setEnabled(idle and ready)
        desktop_only = self.track.enabled_track or self.camera_mode.currentData() in DESKTOP_CAMERAS
        self.web_export_button.setEnabled(idle and hd_ready and not desktop_only)
        self.web_export_button.setToolTip("此镜头仅用于桌面预览和视频，请切换运镜后导出网页" if desktop_only else "")
        self._update_specs()
        self._sync_views()
        self.explore_button.setEnabled(idle and ready)
        for widget in (self.preview_button, self.timeline, self.prev_frame, self.next_frame):
            widget.setEnabled(idle and not exploring and ready)
        self._sync_batch_actions()
        self._refresh_route()

    def _build_settings_changed(self) -> None:
        self._schedule_autosave()
        if self._restoring:
            return
        self._stop_explore()
        self._stop_live_preview()
        self._sync_actions()
        self._update_focus_status()
        if self.scene is not None and self._built_cfg != self._scene_config():
            self.statusBar().showMessage("重建设置已修改，请重新构建场景")
        elif self.scene is not None:
            self.statusBar().showMessage("场景已就绪")

    def _select_camera_mode(self, mode: str) -> None:
        if mode == "dual_focus":
            mode = "multi_focus"
        if mode in CLOUD_CAMERAS and self.engine.currentData() != "hd_cloud":
            raise ValueError("云间漫游、云体穿行、穿云追光和沉浸穿云需要高清云层，请切换引擎后再选择此镜头")
        index = self.camera_mode.findData(mode)
        self.camera_mode.setCurrentIndex(index if index >= 0 else self.camera_mode.findData("elliptical"))

    @property
    def _angle_mode(self) -> str:
        mode = self.camera_mode.currentData()
        if mode in REVEAL_CAMERAS:
            return "cloud_reveal"
        return mode if mode == "starship_voyage" else "arc"

    @property
    def _dolly_mode(self) -> str:
        return "cloud_reveal" if self.camera_mode.currentData() in REVEAL_CAMERAS else "standard"

    def _set_camera_motion(self, mode: str, dolly: float, angle: float | None) -> None:
        self._select_camera_mode(mode)
        self._dollies[self._dolly_mode] = dolly
        self._angles[self._angle_mode] = angle
        self._sync_motion_sliders()
        self._schedule_autosave()

    def _dolly_changed(self, value: int) -> None:
        self._dollies[self._dolly_mode] = value / 100
        self._sync_motion_sliders()
        self._stop_live_preview()

    def _orbit_changed(self, value: int) -> None:
        self._angles[self._angle_mode] = value
        self._sync_motion_sliders()
        self._stop_live_preview()

    def _sync_motion_sliders(self) -> None:
        # Integer slider positions approximate the project values until the user edits that control.
        mode = self._angle_mode
        dolly = self._dollies[self._dolly_mode]
        angle = self._angles[mode]
        target = self.target_type.currentData()
        if target == "auto":
            target = self._detected_target or "auto"
        degrees = default_starship_orbit_deg(target) if angle is None else angle
        with QSignalBlocker(self.dolly), QSignalBlocker(self.orbit):
            self.dolly.setMaximum(100 if mode == "cloud_reveal" else 60)
            self.dolly.setValue(round(dolly * 100))
            self.orbit.setRange(*(STARSHIP_ORBIT_RANGE if mode == "starship_voyage" else
                                  (0, 40 if mode == "cloud_reveal" else 30)))
            self.orbit.setValue(round(degrees))
        self.dolly_value.set_display(f"{dolly * 100:g}%")
        self.orbit_value.set_display(("自动 " if angle is None else "") + f"{degrees:g}°")
        for label, value in ((self.dolly_value, dolly), (self.orbit_value, degrees)):
            label.setFixedWidth(max(61, label.fontMetrics().horizontalAdvance(label.text()) + 19))
            label.setToolTip(f"{value:g} · 输入数值，按回车确认")

    def _camera_mode_changed(self) -> None:
        self._stop_live_preview()
        mode = self.camera_mode.currentData()
        self._sync_motion_sliders()
        multi = mode == "multi_focus"
        self._sync_track()
        self.preview.multi_focus = multi
        self.point_panel.setVisible(multi)
        self.reset_arc_button.setVisible(multi)
        self.reset_focus_button.setVisible(not multi)
        self.focus_hint.setText("点击添加焦点，拖动焦点或圆柄调节路径" if multi else "点击预览图设置焦点")
        if mode in CLOUD_CAMERAS:
            self.focus_hint.setText("自动寻找明暗交界，也可点击指定云壁或暗带")
        if mode in REVEAL_CAMERAS:
            self.focus_hint.setText("点选想看到的亮云，镜头会从暗尘一侧绕入")
        phases = {"starship_voyage": "逼近 → 掠飞 → 滑出", "multi_focus": "依次巡航",
                  "cloud_reveal": "接近暗尘 → 绕入云隙 → 亮壁展开",
                  "cloud_immersion": "绕过暗尘 → 掠过云丝 → 进入云层",
                  "cloud_drift": "靠近 → 沿云壁侧移 → 缓停", "cloud_volume": "靠近 → 掠过立体云壁 → 缓停"}
        self.timeline_middle.setText(phases.get(mode, "镜头中段"))
        self.timeline_middle.setVisible(not self.track.enabled_track and self.control_tabs.currentIndex() != 2
                                        and mode in DESKTOP_CAMERAS)
        self._update_timeline_label()
        self._sync_actions()
        self._update_focus_status()

    def _project_state(self):
        if self.sample_path is None:
            return None
        return ProjectState(self._scene_settings(), self._camera_config())

    def _is_dirty(self):
        return self.sample_path is not None and self._project_state() != self._saved_project

    def _confirm_replace(self) -> bool:
        if not self._is_dirty():
            return True
        name = project_name(self._project_path) if self._project_path else self.sample_path.name
        answer = workflow.ask_unsaved(self, name)
        if answer == QMessageBox.StandardButton.Save:
            return self._save_project()
        return answer == QMessageBox.StandardButton.Discard

    def _clear_source(self):
        if self._confirm_replace():
            self._source_loaded(None, None)

    def _save_project(self) -> bool:
        cfg = self._scene_config()
        if cfg is None:
            return False
        suggested = project_save_path(self._project_path or _ROOT / (cfg.sample_path.stem + PROJECT_SUFFIX))
        selected, _ = QFileDialog.getSaveFileName(self, "保存工程", str(suggested), _SAVE_FILTER)
        if not selected:
            return False
        destination = project_save_path(Path(selected))
        # The native overwrite prompt only covers the exact path returned by the dialog.
        if destination != Path(selected) and destination.exists():
            if QMessageBox.question(self, "保存工程", f"覆盖已有工程 {destination.name}？",
                                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                                    QMessageBox.StandardButton.No) != QMessageBox.StandardButton.Yes:
                return False
        state = ProjectState(cfg, self._camera_config())
        try:
            self._project_path = save_project(destination, state)
        except (OSError, ValueError) as exc:
            self._job_error(str(exc))
            return False
        self._saved_project = state
        self._sync_history()
        self._remember_project()
        self.statusBar().showMessage(f"已保存工程 · {self._project_path.name}")
        return True

    def _open_project(self) -> None:
        selected, _ = QFileDialog.getOpenFileName(
            self, "打开工程", str(self._project_path or _ROOT), _PROJECT_FILTER,
        )
        if not selected:
            return
        self._open_project_path(Path(selected))

    def _locate_asset(self, title, old, directory):
        caption = f"重新定位{title} · {old.name}"
        if directory:
            file = QFileDialog.getExistingDirectory(self, caption, str(old.parent))
        else:
            file, _ = QFileDialog.getOpenFileName(self, caption, str(old.parent), _IMAGE_FILTER)
        return Path(file) if file else None

    def _open_project_path(self, path: Path, *, previous=None) -> None:
        if self._job is not None or not self._confirm_replace():
            return
        try:
            original = load_project(path)
            state = workflow.relink(original, self._locate_asset)
        except (ValueError, OSError) as exc:
            self._job_error(str(exc))
            return
        if state is None:
            self.statusBar().showMessage("已取消重新定位，当前工程未变更")
            return

        def read(_: Progress) -> tuple[ProjectState, np.ndarray]:
            rgb, _, _ = self._read_source_preview(state.scene_config.sample_path)
            return state, rgb

        receive = partial(self._project_loaded, path, moved=original != state, previous=previous)
        self._start_job(read, receive, "读取工程")

    def _project_loaded(self, path: Path, result: tuple[ProjectState, np.ndarray], *, moved=False, previous=None) -> None:
        state, rgb = result
        scene, camera = state.scene_config, state.camera_config
        self._source_loaded(scene.sample_path, rgb, apply_profile=False)
        self._restore_scene_settings(scene)
        with QSignalBlocker(self.duration):
            self._durations = _DURATIONS
            self.duration.setMaximum(len(_DURATIONS) - 1)
        self._restore_camera_settings(camera)
        if path.parent == self._cache_root / "autosave":
            self._project_path = None
        else:
            self._project_path = path
        self._update_focus_status()
        self._refresh_canvas()
        if previous:
            self._recent.pop(previous, None)
        self._remember_project()
        self._saved_project = self._project_state() if self._project_path and not moved else None
        self._reset_history()
        self.statusBar().showMessage("素材已重新定位 · 保存工程后生效" if moved else
                                     f"已打开工程 · {path.name}" if self._project_path else "会话已恢复 · 请保存工程")

    def _restore_scene_settings(self, scene: VolumeSceneConfig) -> None:
        self._scene_defaults = scene
        with QSignalBlocker(self.cavity_mode):
            self.cavity_mode.setChecked(scene.cavity_mode)
        with QSignalBlocker(self.target_type):
            _select_data(self.target_type, scene.target_type)
        self._update_target_labels()
        _select_data(self.preset_combo, "target_default")
        self._set_layer_path("starless", scene.starless_path)
        self._set_layer_path("stars", scene.stars_path)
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
        # Preserve an older project's exact path without adding legacy
        # templates to the normal menu for newly imported photographs.
        legacy = {"s_glide": "S 形滑行", "turntable": "环绕主体", "interstellar": "星际穿行"}
        if camera.camera_mode in legacy and self.camera_mode.findData(camera.camera_mode) < 0:
            self.camera_mode.addItem(theme.icon("path", theme.GOLD), legacy[camera.camera_mode] + " · 旧工程",
                                     camera.camera_mode)
        self._set_camera_motion(camera.camera_mode, camera.dolly_fraction, camera.orbit_deg)
        self._manual_focus = camera.focus_xy
        self._focus_arc_bows = camera.focus_arc_bows
        points = camera.focus_points
        if camera.camera_mode == "dual_focus":
            points = tuple(dict.fromkeys(p for p in (camera.focus_xy, camera.focus_b_xy) if p is not None))
        self._set_focus_points(points)
        self._fps = camera.fps
        self.track.set_keys(camera.view_keys, self._fps, camera.use_track)
        self._set_duration(camera.template_duration_sec or camera.duration_sec)
        self._sync_track()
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
        if self._job is not None or not self._confirm_replace():
            return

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
        if path.is_dir() or (path.is_file() and (path.suffix.lower() in _SUPPORTED_EXTS or is_project_path(path))):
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
        if path.is_file() and is_project_path(path):
            self._open_project_path(path)
        else:
            self._load_source(path)

    def _load_source(self, path: Path) -> None:
        if self._job is not None or not self._confirm_replace():
            return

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
        self._cancel_detail_preview()
        self._grade_sources = None
        self._seeking.stop()
        self._still_session.release()
        self._live_cache = None
        self.preview.set_zoom(1)
        self._sync_zoom()
        self.timeline.set_frames()
        self.timeline.source = photo_thumb(rgb, 112, 88) if rgb is not None else QPixmap()
        self._detected_target = None
        if self.sample_path is None and path is not None and not path.is_dir():
            starless, stars = self.starless_path, self.stars_path
        if self.sample_path is not None:
            self._autosave()
        if self.sample_path is not None or path is None:
            self.astrometry_hint.clear()
        self.sample_path = path
        self._refresh_recovery()
        self.quality_label.hide()
        self._project_path = None
        for old_mode in ("s_glide", "turntable", "interstellar"):
            index = self.camera_mode.findData(old_mode)
            if index >= 0:
                if self.camera_mode.currentIndex() == index:
                    self._select_camera_mode("elliptical")
                self.camera_mode.removeItem(index)
        self._completed.clear()
        self.track.set_keys((), self._fps)
        self._sync_track()
        self._scene_defaults = VolumeSceneConfig(path or Path(), discover_sample_layers=False)
        with QSignalBlocker(self.cavity_mode):
            self.cavity_mode.setChecked(False)
        self.scene = self._built_cfg = self._manual_focus = None
        self._route_timer.stop()
        if self._route_job is not None:
            self._route_job.cancel.set()
        self._route_source = self._route_result = None
        self._focus_arc_bows = ()
        self._set_focus_points(())
        self._camera_preview = None
        self._source_preview = rgb
        self._set_layer_path("starless", starless)
        self._set_layer_path("stars", stars)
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
        self.import_button.setText("更换" if path else "导入")
        original = QImageReader(str(_volume_source_paths(path)[0])).size() if path else QSize()
        if original.isValid():
            self.source_size.setText(f"{original.width()} × {original.height()}")
        else:
            self.source_size.setText(f"预览 {rgb.shape[1]} × {rgb.shape[0]}" if rgb is not None else "选择或拖入照片")
        self.thumb.setPixmap(photo_thumb(rgb, 124, 92).scaled(62, 46, Qt.AspectRatioMode.KeepAspectRatio,
                                                            Qt.TransformationMode.SmoothTransformation)
                             if rgb is not None else theme.icon("photo", size=28).pixmap(28))
        self.screens.setCurrentWidget(self.editor)
        self._set_focused(False)
        self._show_step(0)
        if rgb is None:
            self.preview.clear_image()
        else:
            self._refresh_canvas()
        self._update_crop_overlay()
        self.timeline.setValue(0)
        self._update_focus_status()
        self._saved_project = self._project_state()
        self._reset_history()
        self._sync_actions()
        self.statusBar().showMessage("素材已载入" if path else "请选择素材")

    @property
    def local_edits(self) -> tuple[LocalEdit, ...]:
        return self._scene_defaults.local_edits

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
        else:
            self._pick_focus(x, y)

    def _set_arc_bows(self, bows: tuple[float, ...]) -> None:
        self._stop_live_preview()
        self._focus_arc_bows = bows
        self._update_focus_status()

    def _arm_focus(self):
        self._stop_live_preview()
        self._select_view("preview")
        self.preview.setFocus()
        self.statusBar().showMessage(self.focus_hint.text())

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

    def _reset_focus(self) -> None:
        self._stop_live_preview()
        self._manual_focus = None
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
        if focus is None and self.scene is not None:
            focus = self.scene.default_camera_focus(self.camera_mode.currentData())
        self.preview.set_focus(focus)
        coords = "—" if focus is None else f"({focus[0]:.3f}, {focus[1]:.3f})"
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
        self.focus_coords.setText(("自动  " if self._manual_focus is None and not self.preview.multi_focus else "") + coords)
        self.focus_coords.setVisible(not self.preview.multi_focus)
        self.star_count.setText(f"{self.scene.sprite_count:,} 颗" if self.scene is not None else "构建后统计")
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
            self._start_job(partial(self._prepare_scene, cfg, cancel=cancel), partial(self._scene_built, cfg),
                            "构建 3D 场景", cancel_event=cancel)

    def _prepare_scene(self, cfg: VolumeSceneConfig, progress: Progress, cancel: Event) -> PreparedVolumeScene:
        # A native image operation can still be unwinding after the UI
        # returns to idle. Serialize builds to keep retries within budget.
        check_cancelled(cancel)
        while not self._build_lock.acquire(timeout=0.05):
            check_cancelled(cancel)
        try:
            check_cancelled(cancel)
            return prepare_volume_scene(cfg, progress, cancel)
        finally:
            self._build_lock.release()

    def _cancel_build(self) -> None:
        if self._build_cancel is not None:
            self._build_cancel.set()
            self._retire_job()
            self._build_cancel = None
            self.progress_bar.setRange(0, 1)
            self.progress_bar.setValue(0)
            self.statusBar().showMessage("已取消构建")
            self._sync_actions()

    def _scene_built(self, cfg: VolumeSceneConfig, scene: PreparedVolumeScene) -> None:
        self._stop_explore()
        # Focus coordinates are stored in nominal world units. The proxy
        # and the built scene may round the source dimensions differently.
        # Building a project must never rescale saved coordinates.
        self._input_aspect = scene.aspect
        self._update_crop_overlay()
        self._still_session.release()
        self.scene, self._built_cfg = scene, cfg
        if self.camera_mode.currentData() in REVEAL_CAMERAS:
            self._warm_timer.start()
        self._load_hardware()
        self._live_cache = None
        if cfg.target_type == "auto":
            self._detected_target = scene.resolved_target_type
            self._update_target_labels()
        self._camera_preview = self._grade_sources = self._preview_settings = None
        self._refresh_canvas()
        self.timeline.setValue(0)
        self._update_focus_status()
        self.statusBar().showMessage(f"场景已就绪 · {scene.build_volume_sec:.1f}s")
        self._show_quality()

    def _request_preview(self) -> None:
        self._stop_live_preview()
        scene, cfg, t = self.scene, self._preview_config(), self._timeline_fraction()
        if scene is not None:
            cancel = Event()
            self._start_job(
                lambda _: _render_preview_with_pose(scene, cfg, t, cancel_event=cancel, session=self._still_session),
                partial(self._preview_ready, t), "渲染预览帧", cancel_event=cancel,
            )

    def _preview_ready(self, t: float, result: tuple[np.ndarray, CameraPose]) -> None:
        self._camera_preview = result
        self._grade_sources = None
        self._preview_settings = (self._preview_config(), t)
        if self.view_selector.currentData() != "camera_route":
            self.view_selector.setCurrentIndex(0)
        self._refresh_canvas()
        self._update_focus_status()
        self.statusBar().showMessage(f"已预览 {t:.0%}")

    def _refresh_canvas(self) -> None:
        if self._restoring or self._explore_camera is not None:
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
        before = None
        if scene is not None and view not in ("preview", "camera_route") and scene.engine == "hd_cloud":
            self.preview.set_comparison()
            frame = render_auxiliary_view(scene, view)
        else:
            if self._camera_preview is not None:
                frame, pose = self._camera_preview
            else:
                frame = scene.reference_preview if scene is not None else self._source_preview
            sources = self._grade_sources if self._camera_preview is not None else None
            before = sources.before[0] if sources else frame
            grade = self._post_process()
            if sources is not None:
                frame = apply_post_process(frame, grade, focus_uv=sources.focus_uv[0])
            elif grade.dof_strength:
                mode = self.camera_mode.currentData()
                focus = self._manual_focus or (scene.default_camera_focus(mode) if scene is not None else (0.0, 0.0))
                if pose is not None and self.preview.multi_focus:
                    focus = pose.target[:2]
                frame = apply_post_process(frame, grade, focus_uv=_project_focus_uv(
                    focus, frame.shape[1] / frame.shape[0], pose,
                ))
            else:
                frame = apply_post_process(frame, grade)
        if scene is not None and view == "camera_route":
            if self._route_current() and self._route_result is not None:
                frame = render_camera_route(scene, self._camera_config(), frame, pose, prepared=self._route_result)
            elif self.camera_mode.currentData() in REVEAL_CAMERAS or self.control_tabs.currentIndex() == 1:
                self._refresh_route()
            else:
                frame = render_camera_route(scene, self._camera_config(), frame, pose)
        self.preview.set_image(frame, aspect=self._input_aspect, pose=pose)
        if self._comparing and before is not None:
            self.preview.set_comparison(before, _GRADE_LABELS)

    def _sync_track(self):
        active = self.track.enabled_track
        self.track_help.setVisible(not self.track.keys)
        self.duration_options.setVisible(not active)
        self._sync_transport()
        for control in (self.orbit, self.orbit_value, self.dolly, self.dolly_value):
            control.setEnabled(not active and (control in (self.orbit, self.orbit_value)
                                                or self.camera_mode.currentData() != "starship_voyage"))
        self._update_timeline_duration(self.duration.value())

    def _track_changed(self):
        self._stop_live_preview()
        self._cancel_detail_preview()
        self._camera_preview = self._preview_settings = self._grade_sources = None
        self._sync_track()
        self._record_edit()
        self._schedule_autosave()
        self._sync_actions()
        if self._explore_camera is None:
            self._refresh_canvas()
            if self.track.enabled_track and self._scene_ready():
                self._seeking.start()

    def _locate_key(self, index):
        if 0 <= index < len(self.timeline.markers) and self.timeline.isEnabled():
            self.timeline.setValue(self.timeline.markers[index])
            self._seeking.start()

    def _select_key(self, index):
        if self.track.positions.currentIndex() == index:
            self._locate_key(index)
        else:
            self.track.positions.setCurrentIndex(index)

    def _edit_key(self, index):
        if not self._scene_ready():
            self.statusBar().showMessage("请先构建场景")
            return
        self._replace_key = index
        self.explore_button.click()

    def _record_key(self):
        camera = self._explore_camera
        if camera is None:
            return
        try:
            key = ViewKey(tuple(camera.eye), camera.yaw_deg, camera.pitch_deg)
            self.track.record(key, self._replace_key)
        except ValueError as exc:
            self._job_error(str(exc))
            return
        self._replace_key = None
        n = len(self.track.keys)
        self.explore_record.setText(f"记录机位  K · {n}")
        self.statusBar().showMessage("已记录起点 · 移动后再按 K" if n == 1 else
                                     f"已有 {n} 个机位 · 退出探索后可编辑路线和速度")
        self.preview.setFocus()

    def _explore_aspect(self):
        camera = self._camera_config()
        w, h = resolve_output_dimensions(self.scene.aspect, camera.aspect_preset, camera.output_width)
        return w / h

    def _explore_size(self, edge: int) -> tuple[int, int]:
        aspect = self._explore_aspect()
        return max(1, math.floor(edge * min(1, aspect))), max(1, math.ceil(edge * min(1, 1 / aspect)))

    def _toggle_explore(self, enabled: bool) -> None:
        if not enabled:
            self._stop_explore()
            return
        self._stop_live_preview()
        self._cancel_detail_preview()
        self.preview.set_zoom(1)
        self._sync_zoom()
        scene = self.scene
        if self._job is not None or scene is None or self._built_cfg != self._scene_config():
            self._stop_explore()
            self._job_error("请先构建场景")
            return
        mode = self.camera_mode.currentData()
        self._still_session.release()
        if mode in CLOUD_CAMERAS or mode == "starship_voyage":
            # Preparing the material can involve waiting for a retiring preview
            # and fitting millions of samples. Keep that work off the Qt thread.
            cancel = self._build_cancel = Event()
            self._start_job(lambda _: _scene_for_camera(scene, mode, cancel_event=cancel),
                            partial(self._enter_explore, edit=self._replace_key), {"cloud_volume": "重建三维云体",
                                                  "cloud_reveal": "计算云体光照",
                                                  "cloud_immersion": "重建多尺度云丝与光照"}.get(mode, "准备云间漫游"),
                            cancel_event=cancel)
            return
        self._enter_explore(scene, edit=self._replace_key)

    def _enter_explore(self, scene: PreparedVolumeScene, *, edit=None) -> None:
        self._replace_key = edit
        self._explore_scene = scene
        try:
            with QSignalBlocker(self.explore_button):
                self.explore_button.setChecked(True)
            self._explore_camera = FreeExploreCamera.for_volume(scene.volume)
            camera = self._explore_camera
            camera.aspect = self._explore_aspect()
            camera.fov_y_deg = math.degrees(2 * math.atan(
                min(1., scene.aspect / camera.aspect) / default_camera_z(scene.volume.fov_y_deg)))
            if self._replace_key is not None:
                key = self.track.keys[self._replace_key]
                camera.eye, camera.yaw_deg, camera.pitch_deg = key.eye, key.yaw, key.pitch
                if not camera._safe(camera.to_pose()):
                    camera.safe_bounds = False
            self.explore_record.setText("更新机位  K" if self._replace_key is not None else "记录机位  K")
            self._explore_stars = _camera_stars(scene, self.camera_mode.currentData())
            post = self._post_process()
            size = self._explore_size(_DEFAULT_PREVIEW_EDGE)
            stars = self._explore_stars

            def upload(cancel):
                return preview_renderer(scene, stars, *size, native_textures=True, post_process=post,
                                        cancel_event=cancel)

            def draw(renderer, config, pose, settled_size):
                if settled_size:
                    config = replace(config, width=settled_size[0], height=settled_size[1])
                if scene.engine == "hd_cloud":
                    config = replace(config, supersample=bool(settled_size))
                return apply_post_process(renderer.render_frame(pose, config), post), bool(settled_size)

            self._flight = ExploreSession(upload, draw, self._flight_ready.emit)
            with QSignalBlocker(self.explore_safe):
                self.explore_safe.setChecked(camera.safe_bounds)
            self.preview.show_guides = False
            self.view_legend.hide()
            self.transport.hide()
            self.canvas_tools.hide()
            self.explore_bar.show()
            self.preview.installEventFilter(self)
            self._sync_actions()
            self.preview.setFocus()
            self._render_explore_pose()
            self.statusBar().showMessage("正在准备自由探索…")
        except Exception as exc:
            self._stop_explore()
            self._job_error(str(exc))

    def _stop_explore(self) -> None:
        if self._explore_camera is None and not self.explore_button.isChecked():
            return
        self._clear_explore_input()
        self.preview.removeEventFilter(self)
        if self._flight is not None:
            self._flight.close()
            self._flight = None
        self._explore_requested = None
        self._explore_scene = None
        self._explore_camera = self._explore_display_pose = None
        self._replace_key = None
        self._explore_stars = None
        self.preview.show_guides = True
        self.explore_bar.hide()
        with QSignalBlocker(self.explore_button):
            self.focus_mode_button.setChecked(True)
        self._sync_transport()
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
            self._explore_requested = None
            self._explore_last_tick = monotonic()
            self._explore_timer.start()

    def _render_explore_pose(self, *, settled: bool = False) -> None:
        pose = self._explore_camera.to_pose()
        if self._flight and (settled or pose != self._explore_requested):
            self._explore_requested = pose
            self._flight.request(pose, self._explore_size(1280) if settled else None)

    @Slot(object, object, object)
    def _receive_flight(self, flight, pose, result):
        if flight is not self._flight or self._closing:
            return
        if pose is None:
            self._stop_explore()
            self._job_error(result)
            return
        frame, settled = result
        if (not settled and pose == self._explore_requested
                and not self._explore_timer.isActive() and self._explore_cursor is None):
            self._explore_settle_timer.start()
        if self._explore_display_pose is None:
            self.statusBar().showMessage("自由探索中 · WASD 移动，K 记录机位")
        self.preview.set_image(frame)
        self._explore_display_pose = pose

    def _render_settled_explore(self) -> None:
        if self._explore_camera is None or self._explore_timer.isActive():
            return
        if self._explore_display_pose != self._explore_requested:
            return  # Start the idle delay when the interactive frame arrives.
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
            if event.key() == Qt.Key.Key_K:
                if kind == QEvent.Type.KeyPress and not event.isAutoRepeat():
                    self._record_key()
                return True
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
        if self._explore_camera is None or self._capture_job is not None:
            return
        selected, _ = QFileDialog.getSaveFileName(
            self, "保存当前截图", str(self._output_dir / f"{self.scene.sample_name}_探索.png"), "PNG (*.png)",
        )
        if not selected or self._explore_camera is None:
            return
        path = Path(selected if selected.lower().endswith(".png") else selected + ".png")
        try:
            path = path.parent.resolve() / path.name
            _check_export_files(self.scene, path.parent, (path.name,))
            size = self._explore_size(max(1920, self.output_width.currentData()))
        except (OSError, ValueError) as exc:
            self._job_error(str(exc))
            return

        scene, stars = self._explore_scene, self._explore_stars
        post, pose = self._post_process(), self._explore_camera.to_pose()

        def capture(_):
            with preview_renderer(scene, stars, *size, lightweight=False, post_process=post) as (renderer, config):
                frame = renderer.render_frame(pose, config)
            frame = np.ascontiguousarray(apply_post_process(frame, post))
            image = QImage(frame.data, *size, frame.strides[0], QImage.Format.Format_RGB888)
            path.parent.mkdir(parents=True, exist_ok=True)
            file = QSaveFile(str(path))
            if not file.open(QIODevice.OpenModeFlag.WriteOnly) or not image.save(file, "PNG") or not file.commit():
                raise OSError(file.errorString())
            return path

        self.explore_save.setEnabled(False)
        self.statusBar().showMessage("正在保存探索截图…")
        job = self._capture_job = _Job(capture, None, finish_cleanup=True)
        job.result.connect(self._capture_result)
        job.error.connect(self._capture_result)
        job.finished.connect(self._capture_finished)
        job.start()
        self.preview.setFocus()

    def _capture_result(self, result):
        if not self._closing:
            self.statusBar().showMessage(f"已保存探索截图 · {result}" if isinstance(result, Path)
                                         else f"截图保存失败 · {result}")

    def _capture_finished(self):
        self._capture_job = None
        self.explore_save.setEnabled(True)

    def _live_camera_config(self) -> CameraExportConfig:
        return replace(self._camera_config(), out_dir=CameraExportConfig.out_dir, also_export_1080p=False)

    def _sync_live_actions(self) -> None:
        idle = self._job is None
        rendering = self._live_cancel is not None and not self._live_cancel.is_set()
        playing = self._live_timer.isActive()
        for button, label in ((self.play_preview_button, "动态预览"), (self.export_preview_button, "预演动态效果")):
            button.setText("停止预览" if rendering or playing else label)
            button.setEnabled(self._explore_camera is None and (rendering or playing or (idle and self.sample_path is not None)))
        self.play_preview_button.setToolTip(self.play_preview_button.text() + "  空格")
        self.play_preview_button.setAccessibleName(self.play_preview_button.text())
        self.play_preview_button.setIcon(theme.icon("stop" if rendering or playing else "play", theme.INK, 14))
        self.preview.setEnabled(idle and (not playing or self._comparing))

    def _cache_matches(self, cache):
        if cache is None or cache.scene is not self.scene or not self._scene_ready():
            return False
        camera = self._live_camera_config()
        if cache.sources is None:
            return self.control_tabs.currentIndex() != 2 and cache.camera == camera
        # CPU color edits don't change the paired frames or their camera poses.
        a, b = cache.camera.post_process, camera.post_process
        return (a.closeup_sharpen == b.closeup_sharpen and a.micro_filament == b.micro_filament
                and replace(cache.camera, post_process=b) == camera)

    def _check_filmstrip(self):
        if self._playing is None and self.timeline.thumbs and not self._cache_matches(self._live_cache):
            self.timeline.set_frames()

    def _preview_width_changed(self) -> None:
        self._stop_live_preview()
        self._live_cache = None
        self.timeline.set_frames()

    def _toggle_live_preview(self) -> None:
        if self._live_timer.isActive() or self._live_cancel is not None:
            self._stop_live_preview()
            return
        cfg = self._scene_config()
        if self._job is not None or cfg is None:
            return
        self._cancel_detail_preview()
        self._seeking.stop()
        self.view_selector.setCurrentIndex(0)
        if self._cache_matches(self._live_cache):
            self._play_live_preview(self._live_cache)
            return
        self._live_cache = None
        self._still_session.release()
        self.timeline.set_frames()
        scene = self.scene if self._built_cfg == cfg else None
        camera = self._live_camera_config()
        sources = PreviewSources() if self.control_tabs.currentIndex() == 2 else None
        cancel = self._live_cancel = Event()
        start_fraction = self._timeline_fraction()
        preview_width = self.preview_width.currentData()

        def render(progress: Progress) -> _LivePreview | None:
            prepared, view = scene, camera
            if prepared is None:
                prepared = self._prepare_scene(cfg, progress, cancel)
            def sample(index, count, frame):
                if not cancel.is_set():
                    self._sample_ready.emit(cancel, (prepared, view, sources, index), count, frame)

            frames, fps = render_preview_sequence(prepared, view, preview_width=preview_width,
                                                  on_progress=progress, cancel_event=cancel, sources=sources,
                                                  on_sample=sample, start_fraction=start_fraction)
            if frames:
                return _LivePreview(prepared, view, frames, fps, sources)
            return None

        self._start_job(render, partial(self._live_preview_ready, cfg, cancel), "准备动态预览", cancel_event=cancel)

    def _buffer_sample(self, cancel, data, count, frame):
        if cancel is not self._live_cancel or cancel.is_set() or self._closing:
            return
        scene, camera, sources, index = data
        if self._buffer is None:
            self._buffer = _LivePreview(scene, camera, [None]*count, count / camera.duration_sec, sources)
            self._buffer_start = self.timeline.value()
            self._buffer_next = index
            self._buffer_last = None
            self._buffer_timer.setSingleShot(True)
        self._buffer.frames[index] = frame
        if not self._buffer_timer.isActive():
            self._play_buffer()

    def _play_buffer(self):
        sample = self._buffer
        if sample is None:
            return
        index = self._buffer_next
        if index >= len(sample.frames) or sample.frames[index] is None:
            return
        self.preview.show_guides = False
        self._display_sample(sample, index)
        self._buffer_last = index
        self._buffer_next = index + 1
        duration = sample.camera.duration_sec
        seconds = sample.times[index]
        with QSignalBlocker(self.timeline):
            self.timeline.setValue(sample.timeline_tick(index, self.timeline.maximum()))
        self._update_timeline_label()
        until = sample.times[index + 1] if index+1 < len(sample.frames) else duration
        self._buffer_timer.start(max(1, round(1000 * (until-seconds) / self.speed.currentData())))

    def _clear_buffer(self, restore=True):
        self._buffer_timer.stop()
        if self._buffer is not None:
            self._buffer = None
            if restore:
                self.preview.show_guides = True
                with QSignalBlocker(self.timeline):
                    self.timeline.setValue(self._buffer_start)
                self._update_timeline_label()
                if not self._closing:
                    self._refresh_canvas()

    def _live_preview_ready(self, cfg: VolumeSceneConfig, cancel: Event, result: _LivePreview | None) -> None:
        if result is None or cancel is not self._live_cancel or cancel.is_set():
            return
        self._live_cancel = None
        if self.scene is not result.scene:
            self._scene_built(cfg, result.scene)
        self._live_cache = result
        start = self._buffer_start if self._buffer is not None else self.timeline.value()
        slot = self._buffer_last if self._buffer is not None else None
        self._clear_buffer(restore=False)
        self._play_live_preview(result, slot=slot)
        self._live_start_timeline = start
        if result.sources and not self._cache_matches(result):
            self._detail_timer.start()

    def _display_sample(self, cache, index):
        frame = cache.frames[index]
        if cache.sources:
            frame = apply_post_process(frame, self._post_process(), focus_uv=cache.sources.focus_uv[index])
            if self._comparing:
                self.preview.set_comparison(cache.sources.before[index], _GRADE_LABELS)
        self.preview.set_image(frame)

    def _play_live_preview(self, cache: _LivePreview, *, slot=None) -> None:
        self.view_selector.setCurrentIndex(0)
        self.preview.show_guides = False
        self._playing = cache
        self._live_start_timeline = self.timeline.value()
        self.timeline.set_frames(cache.frames)
        self._play_speed = self.speed.currentData()
        start = self.timeline.value() if self.timeline.value() < self.timeline.maximum() else 0
        seconds = start / cache.camera.fps
        if not cache.camera.authored:
            seconds = round(start * (len(cache.frames)-1) / max(1, self.timeline.maximum())) / cache.fps
        if slot is not None:
            seconds = cache.times[slot]
        self._live_started = monotonic() - seconds / self._play_speed
        self._show_live_frame()
        self._sync_live_actions()
        self._play_status()

    def _play_status(self):
        if self._playing is None:
            return
        mode = "A/B 对比" if self._comparing else "动态预览"
        speed = "1:1 实时节奏" if self._play_speed == 1 else f"{self._play_speed:g}×"
        self.statusBar().showMessage(f"正在{mode}（{speed} · {self._playing.camera.duration_sec:g}s）")

    def _show_live_frame(self) -> None:
        cache = self._playing
        if cache is None:
            return
        elapsed = (monotonic() - self._live_started) * self._play_speed
        if elapsed >= cache.camera.duration_sec and not self.loop_button.isChecked():
            self._stop_live_preview(restore_timeline=False)
            self.timeline.setValue(self.timeline.maximum())
            self._finish_seek()
            return
        cycle, seconds = divmod(elapsed, cache.camera.duration_sec)
        index = cache.slot(seconds)
        self._display_sample(cache, index)
        with QSignalBlocker(self.timeline):
            self.timeline.setValue(cache.timeline_tick(index, self.timeline.maximum()))
        self._update_timeline_label()
        # Schedule from the original start so rounding and late GUI events
        # cannot accumulate across a loop (including sub-1 fps previews).
        next_time = cache.times[index+1] if index+1 < len(cache.frames) else cache.camera.duration_sec
        deadline = self._live_started + (cycle * cache.camera.duration_sec + next_time) / self._play_speed
        self._live_timer.start(max(1, math.ceil(1000 * (deadline - monotonic()))))

    def _stop_live_preview(self, *, restore_canvas: bool = True, restore_timeline: bool = True) -> None:
        rendering = self._live_cancel is not None
        playing = self._live_timer.isActive()
        if not (rendering or playing):
            return
        if rendering:
            self._live_cancel.set()
            self._retire_job()
            self._live_cancel = None
            self._clear_buffer()
            self.progress_bar.setRange(0, 1)
            self.progress_bar.setValue(0)
        self._live_timer.stop()
        if playing:
            self._cancel_detail_preview()
            self._playing = None
            self.preview.show_guides = True
            if restore_timeline:
                with QSignalBlocker(self.timeline):
                    self.timeline.setValue(self._live_start_timeline)
                self._update_timeline_label()
            if restore_canvas:
                self._refresh_canvas()
                if self.control_tabs.currentIndex() == 2:
                    self._detail_timer.start()
        if not self._closing:
            self._sync_actions()
            self.statusBar().showMessage("已停止动态预览")

    def _cavity_changed(self) -> None:
        view = self.view_selector.currentIndex()
        step = self.control_tabs.currentIndex()
        self._build_settings_changed()
        scene, cfg, built = self.scene, self._scene_config(), self._built_cfg
        if (self._job is not None or self._restoring or scene is None or scene.engine != "hd_cloud"
                or cfg is None or built is None
                or cfg.cavity_mode == built.cavity_mode or built != replace(cfg, cavity_mode=built.cavity_mode)):
            return

        def update(_: Progress) -> PreparedVolumeScene:
            return apply_local_edits_to_scene(scene, cfg.local_edits, cavity_mode=cfg.cavity_mode)

        def ready(updated: PreparedVolumeScene) -> None:
            self.scene, self._built_cfg = updated, cfg
            self._live_cache = self._camera_preview = self._preview_settings = self._grade_sources = None
            if self.control_tabs.currentIndex() == step and step < 2:
                with QSignalBlocker(self.view_selector):
                    self.view_selector.setCurrentIndex(view)
            self._sync_views()
            self._refresh_canvas()
            self._update_focus_status()
            self.statusBar().showMessage(f"电离空腔深度已更新 · {updated.build_volume_sec:.1f}s")

        self._start_job(update, ready, "更新电离空腔深度")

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
            self._web_ready,
            # Let the exporter release the directory lock and finish its file transaction after close.
            "导出网页 3D 互动包", finish_cleanup=True,
        )

    def _request_export(self) -> None:
        if self.scene is not None:
            self._load_hardware()
            camera = self._camera_config()
            label = "导出 MP4"
            if camera.output_width > self._hardware_recommendation.output_width:
                label += " · " + self.export_hint.text()
            cancel = Event()
            self._start_job(partial(export_scene_video, self.scene, camera, cancel_event=cancel),
                            self._export_ready, label, cancel_event=cancel, finish_cleanup=True)

    def _choose_batch_projects(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(self, "添加批量工程", str(self._project_path or _ROOT), _PROJECT_FILTER)
        self._add_batch_projects(paths)

    def _add_batch_projects(self, paths: list[str | Path]) -> None:
        if self._job is not None:
            return
        existing = {self.batch_list.item(i).data(Qt.ItemDataRole.UserRole) for i in range(self.batch_list.count())}
        for selected in paths:
            path = Path(selected).expanduser().resolve()
            if not is_project_path(path) or str(path) in existing:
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
            self.progress_card.update_phase("继续批量队列")
        else:
            pause.set()
            self.progress_card.update_phase("暂停队列 · 在下个任务或帧边界等待")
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
            self._batch_ready, "开始批量渲染", finish_cleanup=True,
        )

    def _cancel_batch(self) -> None:
        cancel = self._batch_cancel_event
        if cancel is not None:
            cancel.set()
            self._sync_batch_actions()
            self.progress_card.stop.setEnabled(False)
            self.progress_card.update_phase("正在取消队列")
            self.statusBar().showMessage("正在取消队列")

    @staticmethod
    def _show_batch_item(item: QListWidgetItem, path: Path, stage: str, message: str) -> None:
        item.setData(Qt.ItemDataRole.UserRole + 1, stage)
        item.setText(f"{_BATCH_STATUS.get(stage, '等待')} · {path.name}")
        item.setToolTip(f"{path}\n{message}" if message else str(path))

    @Slot(int, int, object, str, str)
    def _batch_progress(self, index: int, total: int, path: Path, stage: str, message: str) -> None:
        if self._closing:
            return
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
            elif stage in ("plan_reveal", "lighting"):
                percent = 20
            elif stage in ("upload", "encode", "transcode", "done"):
                percent = {"upload": 20, "encode": 95, "transcode": 98, "done": 100}[stage]
            else:
                percent = round(20 * done / steps)
        self.progress_bar.setRange(0, total * 100)
        self.progress_bar.setValue((index - 1) * 100 + percent)
        if (self._batch_cancel_event is not None and not self._batch_cancel_event.is_set()
                and not (self._batch_pause_event and self._batch_pause_event.is_set())):
            self.progress_card.update_phase(f"{index}/{total} · {path.name} · {label}")

    def _batch_ready(self, results: list[BatchJobResult]) -> None:
        summary = " · ".join(f"{label} {sum(result.status == stage for result in results)}"
                             for stage, label in _BATCH_STATUS.items())
        self.statusBar().showMessage(f"批量渲染 · {summary}")

    def _web_ready(self, result):
        self._completed[3] = self._step_key(3)
        self._sync_footer()
        self.statusBar().showMessage(f"已导出网页 3D 包（{result['total_bytes'] / 1e6:.1f} MB）")

    def _export_ready(self, metrics: dict[str, object]) -> None:
        self._completed[3] = self._step_key(3)
        self._sync_footer()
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
        *, cancel_event: Event | None = None, finish_cleanup: bool = False,
    ) -> None:
        if self._job is not None or self._closing:
            return
        self._stop_explore()
        if self._live_timer.isActive():
            self._stop_live_preview()
        self._cancel_detail_preview()
        job = self._job = _Job(operation, cancel_event, finish_cleanup=finish_cleanup)
        job.progress.connect(self._job_progress)
        job.result.connect(self._job_result)
        job.error.connect(self._job_error)
        job.finished.connect(self._job_finished)
        self._progress_start = monotonic()
        self._previous_progress = None
        self._seconds_per_unit = None
        self._receive_result = receive
        self._job_succeeded = False
        self.progress_card.begin(label, cancel_event is not None or self._batch_cancel_event is not None)
        self.statusBar().clearMessage()
        self._sync_actions()
        job.start()

    def _cancel_task(self) -> None:
        if self._build_cancel is not None:
            self._cancel_build()
        elif self._live_cancel is not None:
            self._stop_live_preview()
        elif self._batch_cancel_event is not None:
            self._cancel_batch()
        elif self._job is not None:
            self._job.cancel.set()
            self.progress_card.stop.setEnabled(False)
            self.progress_card.update_phase("正在停止…")
            self.statusBar().showMessage("已请求停止任务")

    def _retire_job(self) -> None:
        if self._job is not None:
            self.progress_card.end()
            self._job.cancel.set()
            self._retiring_jobs.add(self._job)
            self._job = None
            self._receive_result = None

    @Slot(object)
    def _job_result(self, result: object) -> None:
        if not self._closing and self._receive_result and self.sender() is self._job:
            self._receive_result(result)
            self._job_succeeded = True

    @Slot(int, int, str)
    def _job_progress(self, done: int, total: int, stage: str) -> None:
        sender = self.sender()
        if self._closing or (isinstance(sender, _Job) and sender is not self._job):
            return
        if self._job and self._job.cancel.is_set():
            return
        if self.progress_bar.maximum() != total:
            self._previous_progress = None
            self._seconds_per_unit = None
        self.progress_bar.setRange(0, total)
        self.progress_bar.setValue(done)
        remaining = None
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
        if done != previous or self._previous_progress is None:
            self._previous_progress = done, now
        self.progress_card.update_phase(message, remaining)

    @Slot(str)
    def _job_error(self, message: str) -> None:
        sender = self.sender()
        if self._closing or (isinstance(sender, _Job) and sender is not self._job):
            return
        self.progress_bar.setRange(0, 1)
        self.progress_bar.setValue(0)
        self.statusBar().showMessage(f"操作失败 · {message.splitlines()[0]}")
        self.statusBar().setToolTip(message)

    @Slot()
    def _job_finished(self) -> None:
        finished = self.sender()
        if finished in self._retiring_jobs:
            self._retiring_jobs.remove(finished)
            if not self._closing:
                self.clean_cache_button.setEnabled(self._job is None and not self._retiring_jobs)
            return
        cancelled = (finished.cancel.is_set() or (self._batch_cancel_event and self._batch_cancel_event.is_set()))
        self.progress_card.end(self._job_succeeded and not cancelled)
        self._job = None
        self._receive_result = None
        self._batch_cancel_event = None
        self._batch_pause_event = None
        self._live_cancel = None
        self._clear_buffer()
        self._build_cancel = None
        if self.progress_bar.maximum() == 0:
            self.progress_bar.setRange(0, 1)
            self.progress_bar.setValue(1)
        self._sync_actions()
        if not self._closing and self.control_tabs.currentIndex() == 2:
            self._detail_timer.start()

    def closeEvent(self, event) -> None:
        if not self._closing and not self._confirm_replace():
            event.ignore()
            return
        self._closing = True
        self._cancel_detail_preview()
        self._still_session.release()
        self._warm_timer.stop()
        if self._warm_job is not None:
            self._warm_job.cancel.set()
        self.opening.finish()
        self.progress_card.end()
        self._history_timer.stop()
        self._seeking.stop()
        self.settings_dialog.close()
        self._route_timer.stop()
        if self._route_job is not None:
            self._route_job.cancel.set()
        self._stop_live_preview(restore_canvas=False)
        if self._build_cancel is not None:
            self._build_cancel.set()
            self._build_cancel = None
        if self._batch_cancel_event is not None:
            self._batch_cancel_event.set()
        self._retire_job()
        self._stop_explore()
        self._detail_timer.stop()
        self._autosave_timer.stop()
        self._autosave()
        super().closeEvent(event)


def launch_workbench(sample: Path | None = None, out_dir: Path | None = None) -> int:
    app = QApplication([])
    app.setApplicationName("DeepSkyCraft")
    app.setStyle("Fusion")
    app.setWindowIcon(application_icon())
    window = DeepSkyCraftWorkbench()
    if app.platformName() == "windows":
        available = window.screen().availableGeometry().size() - QSize(20, 20)
        window.setMinimumSize(window.minimumSize().boundedTo(available))
        window.resize(window.size().boundedTo(available))
    if out_dir is not None:
        window._set_output_dir(Path(out_dir).resolve())
    if sample is None:
        window._show_home()
    elif is_project_path(Path(sample)) and Path(sample).is_file():
        window._open_project_path(Path(sample).resolve())
    else:
        window._load_source(Path(sample).resolve())
    window.show()
    if sample is None:
        window.opening.start()
    return app.exec()
