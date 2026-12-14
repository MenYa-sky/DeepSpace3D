"""Read and atomically write versioned DeepSkyCraft projects."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TYPE_CHECKING

from .camera_paths import CAMERA_TEMPLATES, CLOUD_CAMERAS, STARSHIP_ORBIT_RANGE
from .nebula_depth import LocalEdit
from .presets import PostProcessConfig
from .video_export import resolve_output_dimensions
from .volume_grid import VOLUME_MODES

if TYPE_CHECKING:
    from .pipeline import CameraExportConfig, VolumeSceneConfig

_SCHEMA_VERSION = 1
_LAYER_PATHS = ("starless_path", "stars_path", "depth_map_path", "thickness_map_path")


@dataclass(frozen=True)
class ProjectState:
    scene_config: VolumeSceneConfig
    camera_config: CameraExportConfig


def save_project(path: str | Path, state: ProjectState) -> Path:
    """Publish the complete settings and edits with a same-directory atomic replace."""
    path = Path(path).expanduser().absolute()
    _validate_settings(state)
    scene, camera = asdict(state.scene_config), asdict(state.camera_config)
    for name in ("sample_path", *_LAYER_PATHS):
        if scene[name] is not None:
            scene[name] = os.fspath(scene[name])
    camera["out_dir"] = os.fspath(camera["out_dir"])
    if not camera["focus_points"]:
        del camera["focus_points"]
    if not camera["focus_arc_bows"]:
        del camera["focus_arc_bows"]
    if state.camera_config.post_process.temperature == 0:
        del camera["post_process"]["temperature"]
    return atomic_write_json(path, {"version": _SCHEMA_VERSION, "scene_config": scene, "camera_config": camera})


def autosave_path(cache_root: Path) -> Path:
    path = cache_root.absolute() / "autosave" / "last_session.ds3d.json"
    if path.resolve() != path or any(p.is_junction() or p.is_symlink() for p in (path, *path.parents)):
        raise ValueError("自动保存目录包含链接")
    return path


def load_recoverable_session(path: Path) -> ProjectState | None:
    try:
        state = load_project(path)
        if state.scene_config.sample_path.exists():
            return state
    except (OSError, ValueError, TypeError):
        pass
    return None


def atomic_write_json(path: Path, payload: dict) -> Path:
    data = json.dumps(
        payload,
        ensure_ascii=False, indent=2, allow_nan=False,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with NamedTemporaryFile(
            dir=path.parent, prefix=".project-", suffix=".tmp", mode="w", encoding="utf-8", delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)
            temporary.write(data + "\n")
            temporary.flush()
            os.fsync(temporary.fileno())
        return temporary_path.replace(path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def load_project(path: str | Path) -> ProjectState:
    from .pipeline import CameraExportConfig, VolumeSceneConfig

    data = json.loads(Path(path).expanduser().read_text(encoding="utf-8-sig"))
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
