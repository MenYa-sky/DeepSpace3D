"""Read and atomically write versioned DeepSkyCraft projects."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
import os
import zlib
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TYPE_CHECKING

from .camera_track import ViewKey
from .camera_paths import CAMERA_TEMPLATES, CLOUD_CAMERAS, STARSHIP_ORBIT_RANGE
from .nebula_depth import LocalEdit
from .presets import PostProcessConfig
from .video_export import resolve_output_dimensions
from .volume_grid import VOLUME_MODES

if TYPE_CHECKING:
    from .pipeline import CameraExportConfig, VolumeSceneConfig

PROJECT_SUFFIX = ".dscraft"
LEGACY_SUFFIX = ".ds3d.json"
_HEADER = b"DeepSkyCraft\x00\x01"
_MAX_SETTINGS_BYTES = 16 * 1024 * 1024
_SCHEMA_VERSION = 1
_LAYER_PATHS = ("starless_path", "stars_path", "depth_map_path", "thickness_map_path")


@dataclass(frozen=True)
class ProjectState:
    scene_config: VolumeSceneConfig
    camera_config: CameraExportConfig


def is_project_path(path: Path) -> bool:
    return path.name.lower().endswith((PROJECT_SUFFIX, LEGACY_SUFFIX))


def project_name(path: Path) -> str:
    for suffix in (LEGACY_SUFFIX, PROJECT_SUFFIX):
        if path.name.lower().endswith(suffix):
            return path.name[:-len(suffix)] or "project"
    return path.name


def project_save_path(path: Path) -> Path:
    if path.name.lower().endswith(PROJECT_SUFFIX):
        return path
    name = project_name(path)
    if name.lower().endswith(".json"):
        name = name[:-5]
    return path.with_name((name or "project") + PROJECT_SUFFIX)


def _project_payload(state: ProjectState) -> dict:
    _validate_settings(state)
    scene, camera = asdict(state.scene_config), asdict(state.camera_config)
    for name in ("sample_path", *_LAYER_PATHS):
        if scene[name] is not None:
            scene[name] = os.fspath(scene[name])
    camera["out_dir"] = os.fspath(camera["out_dir"])
    if not camera["view_keys"]:
        del camera["view_keys"]
    if camera["template_duration_sec"] is None:
        del camera["template_duration_sec"]
    if camera["use_track"]:
        del camera["use_track"]
    if not camera["focus_points"]:
        del camera["focus_points"]
    if not camera["focus_arc_bows"]:
        del camera["focus_arc_bows"]
    if state.camera_config.post_process.temperature == 0:
        del camera["post_process"]["temperature"]
    return {"version": _SCHEMA_VERSION, "scene_config": scene, "camera_config": camera}


def save_project(path: str | Path, state: ProjectState) -> Path:
    """Write a versioned, checksummed settings stream. Originals stay external."""
    path = project_save_path(Path(path).expanduser().absolute())
    data = json.dumps(_project_payload(state), ensure_ascii=False, allow_nan=False).encode("utf-8")
    if len(data) > _MAX_SETTINGS_BYTES:
        raise ValueError("工程设置过大")
    return _atomic_write(path, _HEADER + zlib.compress(data))


def _read_payload(path: Path) -> dict:
    with path.open("rb") as stream:
        if path.name.lower().endswith(LEGACY_SUFFIX):
            raw = stream.read(_MAX_SETTINGS_BYTES + 1)
        else:
            if stream.read(len(_HEADER)) != _HEADER:
                raise ValueError("无法识别 DeepSkyCraft 工程或版本")
            decoder = zlib.decompressobj()
            try:
                raw = decoder.decompress(stream.read(_MAX_SETTINGS_BYTES + 65536), _MAX_SETTINGS_BYTES + 1)
            except zlib.error as exc:
                raise ValueError("工程数据校验失败") from exc
            if not decoder.eof or decoder.unused_data or stream.read(1):
                raise ValueError("工程数据不完整或长度异常")
    if len(raw) > _MAX_SETTINGS_BYTES:
        raise ValueError("工程设置过大")
    try:
        return json.loads(raw.decode("utf-8-sig"))
    except (RecursionError, ValueError) as exc:
        raise ValueError("无法读取工程设置") from exc


def autosave_path(cache_root: Path, *, legacy: bool = False) -> Path:
    suffix = LEGACY_SUFFIX if legacy else PROJECT_SUFFIX
    path = cache_root.absolute() / "autosave" / ("last_session" + suffix)
    if path.resolve() != path or any(p.is_junction() or p.is_symlink() for p in (path, *path.parents)):
        raise ValueError("自动保存目录包含链接")
    return path


def load_recoverable_session(path: Path) -> ProjectState | None:
    try:
        # Missing inputs can be relinked when the user selects recovery.
        return load_project(path)
    except (OSError, ValueError, TypeError):
        pass
    return None


def recovery_path(cache_root: Path) -> Path | None:
    for legacy in (False, True):
        try:
            path = autosave_path(cache_root, legacy=legacy)
        except (OSError, ValueError):
            continue
        if load_recoverable_session(path) is not None:
            return path
    return None


def atomic_write_json(path: Path, payload: dict | list) -> Path:
    data = json.dumps(
        payload,
        ensure_ascii=False, indent=2, allow_nan=False,
    )
    return _atomic_write(path, (data + "\n").encode("utf-8"))


def _atomic_write(path: Path, data: bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with NamedTemporaryFile(
            dir=path.parent, prefix=".project-", suffix=".tmp", mode="wb", delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)
            temporary.write(data)
            temporary.flush()
            os.fsync(temporary.fileno())
        return temporary_path.replace(path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def load_project(path: str | Path) -> ProjectState:
    from .pipeline import CameraExportConfig, VolumeSceneConfig

    data = _read_payload(Path(path).expanduser())
    if not isinstance(data, dict) or type(data.get("version")) is not int or data["version"] != _SCHEMA_VERSION:
        raise ValueError("Unsupported DeepSkyCraft project version")
    try:
        scene = dict(data["scene_config"])
        scene.setdefault("target_type", "auto")  # Version 1 projects can predate target selection.
        scene["sample_path"] = Path(scene["sample_path"])
        for name in _LAYER_PATHS:
            if scene.get(name) is not None:
                scene[name] = Path(scene[name])
        scene["local_edits"] = tuple(LocalEdit(**edit) for edit in scene.get("local_edits", ()))
        camera = dict(data["camera_config"])
        angle = camera.get("orbit_deg")
        if camera.get("camera_mode") == "starship_voyage" and isinstance(angle, (int, float)):
            if STARSHIP_ORBIT_RANGE[1] < angle <= 150.0:
                # Older voyage projects allowed sweeps up to 150 degrees.
                camera["orbit_deg"] = STARSHIP_ORBIT_RANGE[1]
        camera["post_process"] = PostProcessConfig(**camera.get("post_process", {}))
        if "out_dir" in camera:
            camera["out_dir"] = Path(camera["out_dir"])
        for name in ("focus_xy", "focus_b_xy"):
            if camera.get(name) is not None:
                focus = tuple(camera[name])
                if len(focus) != 2 or not all(math.isfinite(value) for value in focus):
                    raise ValueError(f"{name} must contain two finite coordinates")
                camera[name] = focus
        camera["view_keys"] = tuple(ViewKey(**{**key, "eye": tuple(key["eye"])})
                                    for key in camera.get("view_keys", ()))
        camera["focus_points"] = tuple(tuple(p) for p in camera.get("focus_points", ()))
        camera["focus_arc_bows"] = tuple(camera.get("focus_arc_bows", ()))
        state = ProjectState(VolumeSceneConfig(**scene), CameraExportConfig(**camera))
        _validate_settings(state)
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"Invalid DeepSkyCraft project settings: {exc}") from exc
    return state


def _validate_settings(state: ProjectState) -> None:
    scene, camera = state.scene_config, state.camera_config
    if scene.engine not in ("hd_cloud", "volume_r5") or scene.volume_mode not in VOLUME_MODES:
        raise ValueError("Unknown reconstruction engine or volume mode")
    if camera.camera_mode not in (*CAMERA_TEMPLATES, "cinematic", "interstellar"):
        raise ValueError("Unknown camera mode")
    if camera.camera_mode in CLOUD_CAMERAS and scene.engine != "hd_cloud":
        raise ValueError("云间漫游、云体穿行、穿云追光和沉浸穿云需要高清云层")
    numbers = (scene.depth_range, scene.cloud_thickness, camera.dolly_fraction, camera.duration_sec)
    if camera.orbit_deg is not None:
        numbers += (camera.orbit_deg,)
    for number in numbers:
        if not math.isfinite(number):
            raise ValueError("Cloud and camera parameters must be finite")
    if type(camera.fps) is not int or camera.fps < 1 or round(camera.duration_sec * camera.fps) < 2:
        raise ValueError("The project must specify at least two frames at a positive integer FPS")
    if type(camera.output_width) is not int:
        raise ValueError("Output long edge must be an integer")
    resolve_output_dimensions(1.0, camera.aspect_preset, camera.output_width)
