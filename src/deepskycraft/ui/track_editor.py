"""The camera rail can be switched off without discarding recorded positions."""

from dataclasses import replace

from PySide6.QtCore import QSignalBlocker, Signal
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDoubleSpinBox, QFormLayout, QHBoxLayout, QPushButton, QWidget,
)

from ..camera_track import CURVES, MAX_KEYS, key_frames
from .studio_widgets import label


class TrackEditor(QWidget):
    changed = Signal()
    locate = Signal(int)
    revisit = Signal(int)

    def __init__(self):
        super().__init__()
        self.keys = ()
        self.fps = 30
        form = QFormLayout(self)
        form.setContentsMargins(0, 2, 0, 6)
        self.active = QCheckBox("使用自由运镜")
        self.active.setChecked(True)
        self.active.toggled.connect(lambda *_: self.changed.emit())
        form.addRow(self.active)
        self.positions = QComboBox()
        self.positions.currentIndexChanged.connect(self.select)
        form.addRow(self.positions)
        tools = QHBoxLayout()
        tools.setSpacing(4)
        self.actions = []
        for title, action in (("取景", self.edit_pose), ("上移", lambda: self.move(-1)),
                              ("下移", lambda: self.move(1)), ("移除", self.remove)):
            button = QPushButton(title)
            button.clicked.connect(action)
            self.actions.append(button)
            tools.addWidget(button)
        form.addRow(tools)
        self.values = {}
        for title, name, lo, hi, step, suffix in (
                ("停留", "hold", 0, 10, .1, " 秒"), ("到下一机位", "seconds", .25, 30, .25, " 秒"),
                ("途中侧倾", "roll", -45, 45, 1, "°"), ("途中推进", "push", -.8, .8, .01, "")):
            box = QDoubleSpinBox()
            box.setRange(lo, hi)
            box.setSingleStep(step)
            box.setSuffix(suffix)
            box.setKeyboardTracking(False)
            box.valueChanged.connect(lambda v, field=name: self.update_key(field, v))
            form.addRow(title, box)
            self.values[name] = box
        self.curve = QComboBox()
        for code, title in CURVES.items():
            self.curve.addItem(title, code)
        self.curve.setToolTip("相邻两段都选“连续飞行”时，镜头平滑通过中间机位。设置停留后，镜头会先停稳。")
        self.curve.currentIndexChanged.connect(lambda: self.update_key("curve", self.curve.currentData()))
        form.addRow("速度变化", self.curve)
        self.hint = label("", "muted")
        self.hint.setWordWrap(True)
        form.addRow(self.hint)
        self.hide()

    @property
    def enabled_track(self):
        return len(self.keys) >= 2 and self.active.isChecked()

    def set_keys(self, keys, fps, enabled=True, selected=0):
        self.keys, self.fps = tuple(keys), fps
        self.setVisible(bool(keys))
        with QSignalBlocker(self.active):
            self.active.setChecked(enabled)
            self.active.setEnabled(len(keys) >= 2)
            self.active.setText("使用自由运镜" if len(keys) >= 2 else "再记录一个机位即可生成路线")
        with QSignalBlocker(self.positions):
            self.positions.clear()
            for i, key in enumerate(keys):
                self.positions.addItem(f"机位 {i+1:02}    ·    偏航 {key.yaw:.1f}°    俯仰 {key.pitch:.1f}°")
            self.positions.setCurrentIndex(min(len(keys)-1, selected))
        self.select(self.positions.currentIndex(), seek=False)

    def select(self, i, *, seek=True):
        if not 0 <= i < len(self.keys):
            return
        key = self.keys[i]
        last = i == len(self.keys)-1
        self.actions[1].setEnabled(i > 0)
        self.actions[2].setEnabled(not last)
        for name, box in self.values.items():
            with QSignalBlocker(box):
                box.setValue(getattr(key, name))
            box.setEnabled(not last or name == "hold")
        with QSignalBlocker(self.curve):
            self.curve.setCurrentIndex(self.curve.findData(key.curve))
        self.curve.setEnabled(not last)
        self._update_hint(i)
        if seek and self.enabled_track:
            self.locate.emit(i)

    def _update_hint(self, index):
        if index < len(self.keys)-1 and self.keys[index].curve == "pass":
            self.hint.setText("相邻两段都选连续飞行，镜头会平滑通过中间机位。设置停留可让它停稳。")
        else:
            self.hint.setText("点时间轴菱形定位，拖动中间菱形调整段长。")

    def edit_pose(self):
        self.revisit.emit(self.positions.currentIndex())

    def apply(self, keys, selected, *, enable=None):
        self.set_keys(keys, self.fps, self.active.isChecked() if enable is None else enable, selected)
        self.changed.emit()

    def record(self, key, index=None):
        keys = list(self.keys)
        if index is None:
            if len(keys) >= MAX_KEYS:
                raise ValueError(f"每条路线最多 {MAX_KEYS} 个机位")
            keys.append(key)
            index = len(keys) - 1
        else:
            keys[index] = replace(keys[index], eye=key.eye, yaw=key.yaw, pitch=key.pitch)
        self.apply(keys, index, enable=True)

    def update_key(self, field, value):
        i = self.positions.currentIndex()
        if i >= 0:
            keys = list(self.keys)
            keys[i] = replace(keys[i], **{field: value})
            self.keys = tuple(keys)
            self._update_hint(i)
            self.changed.emit()

    def move(self, offset):
        i = self.positions.currentIndex()
        keys = list(self.keys)
        keys[i], keys[i+offset] = keys[i+offset], keys[i]
        self.apply(keys, i+offset)

    def remove(self):
        i = self.positions.currentIndex()
        self.apply(self.keys[:i] + self.keys[i+1:], i)

    def retime(self, i, frame):
        keys = list(self.keys)
        if not self.enabled_track or not 0 < i < len(keys)-1:
            return
        offset = (frame - key_frames(keys, self.fps)[i]) / self.fps
        a, b = keys[i-1].seconds, keys[i].seconds
        offset = min(30-a, b-.25, max(.25-a, b-30, offset))
        keys[i-1] = replace(keys[i-1], seconds=a+offset)
        keys[i] = replace(keys[i], seconds=b-offset)
        self.apply(keys, i)
