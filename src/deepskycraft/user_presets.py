"""Named reconstruction settings and camera templates shared across photographs."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, replace
import json
from pathlib import Path

from .presets import PostProcessConfig
from .project_io import ProjectState, _validate_settings, atomic_write_json


_SCENE_FIELDS = ("engine", "volume_mode", "grid_long_edge", "depth_slices", "depth_range",
                 "cloud_thickness", "depth_samples", "seed", "use_gaia", "prefer_starnet", "cavity_mode")
_CAMERA_FIELDS = ("camera_mode", "dolly_fraction", "orbit_deg", "duration_sec", "fps", "aspect_preset", "post_process")
_KINDS = ("reconstruction", "camera")


class UserPresets:
    def __init__(self, path: Path | None = None):
        if path is None:
            home = Path.home()
            path = home / ".deepskycraft" / "user_presets.json"
            legacy = home / ".deepspace3d" / "user_presets.json"
            if not path.exists() and legacy.is_file():
                path = legacy
        self.path = path.expanduser().resolve()
        if ".cache" in (part.casefold() for part in self.path.parts):
            raise ValueError("用户预设需要保存在缓存目录之外")

    def _read(self) -> dict:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return {kind: {} for kind in _KINDS}
        if not isinstance(data, dict) or not all(isinstance(data.get(k), dict) for k in _KINDS):
            raise ValueError("用户预设文件格式无效")
        return data

    @contextmanager
    def _update(self):
        # QLockFile handles competing workbenches and stale process locks.
        from PySide6.QtCore import QLockFile
        self.path.parent.mkdir(parents=True, exist_ok=True)
        lock = QLockFile(str(self.path) + ".lock")
        if not lock.tryLock(1000):
            raise OSError("预设文件正被其他工作台使用")
        try:
            data = self._read()
            yield data
            atomic_write_json(self.path, data)
        finally:
            lock.unlock()

    def names(self, kind: str) -> list[str]:
        return sorted(self._read()[kind], key=str.casefold)

    def save(self, kind: str, name: str, state: ProjectState) -> None:
        if kind not in _KINDS or not name.strip():
            raise ValueError("请选择预设类型并填写名称")
        camera = asdict(state.camera_config)
        entry = {"camera": {k: camera[k] for k in _CAMERA_FIELDS}}
        if kind == "reconstruction":
            entry["scene"] = {k: getattr(state.scene_config, k) for k in _SCENE_FIELDS}
        with self._update() as data:
            data[kind][name.strip()] = entry

    def apply(self, kind: str, name: str, state: ProjectState) -> ProjectState:
        entry = self._read()[kind][name]
        scene = state.scene_config
        if kind == "reconstruction":
            # Presets created before cavity support left this choice up to the current scene.
            settings = {"cavity_mode": scene.cavity_mode, **entry["scene"]}
            scene = replace(scene, **{k: settings[k] for k in _SCENE_FIELDS})
        camera = {k: entry["camera"][k] for k in _CAMERA_FIELDS}
        camera["post_process"] = PostProcessConfig(**camera["post_process"])
        result = ProjectState(scene, replace(state.camera_config, **camera))
        _validate_settings(result)
        return result

    def delete(self, kind: str, name: str) -> None:
        with self._update() as data:
            del data[kind][name]
