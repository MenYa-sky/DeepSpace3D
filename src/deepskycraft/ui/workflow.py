"""Studio session metadata and non-destructive project handoff."""

from dataclasses import replace
import json
from pathlib import Path

from ..io_loader import _SUPPORTED_EXTS
from ..project_io import ProjectState, atomic_write_json, is_project_path

_ASSETS = {"sample_path": "原片或样本目录", "starless_path": "无星图层", "stars_path": "星点图层",
           "depth_map_path": "深度图", "thickness_map_path": "厚度图"}


def read_recent(path: Path) -> dict[Path, tuple[str, str]]:
    """Read labels only. Never touch the recorded drives during startup."""
    entries = {}
    try:
        with path.open("rb") as stream:
            data = json.loads(stream.read(65536))
        if isinstance(data, list):
            for row in data[-3:]:
                if (isinstance(row, list) and len(row) == 3
                        and all(isinstance(v, str) and "\0" not in v for v in row)):
                    file = Path(row[0])
                    if file.is_absolute() and is_project_path(file):
                        entries[file] = row[1][:48], row[2][:96]
    except (OSError, ValueError, RecursionError):
        pass
    return entries


def write_recent(path: Path, projects: dict) -> None:
    atomic_write_json(path, [[str(p), mode, label] for p, (_, mode, label) in projects.items()])


def relink(state: ProjectState, choose) -> ProjectState | None:
    """A selection may also repair sibling layers from that exact directory."""
    cfg = state.scene_config
    moves, updates = {}, {}
    for field, title in _ASSETS.items():
        old = getattr(cfg, field)
        if old is None or (old.is_file() or (field == "sample_path" and old.is_dir())):
            continue
        directory = field == "sample_path" and old.suffix.lower() not in _SUPPORTED_EXTS
        candidate = moves.get(old.parent, old.parent) / old.name
        if not candidate.is_file():
            candidate = choose(title, old, directory)
            if candidate is None:
                return None
            if not candidate.is_file() and not (field == "sample_path" and candidate.is_dir()):
                raise ValueError(f"无法定位{title} · {candidate}")
            if candidate.is_dir():
                moves[old] = candidate
            moves[old.parent] = candidate.parent
        updates[field] = candidate
    return replace(state, scene_config=replace(cfg, **updates)) if updates else state


def ask_unsaved(window, name: str):
    from PySide6.QtWidgets import QMessageBox

    dialog = QMessageBox(window)
    dialog.setWindowTitle("保存工程")
    dialog.setText(f"要保存对「{name}」的修改吗？")
    dialog.setInformativeText("稍后可以从自动保存恢复上次会话。")
    dialog.setIcon(QMessageBox.Icon.Question)
    buttons = QMessageBox.StandardButton
    dialog.setStandardButtons(buttons.Save | buttons.Discard | buttons.Cancel)
    for role, text in ((buttons.Save, "保存"), (buttons.Discard, "不保存"), (buttons.Cancel, "取消")):
        dialog.button(role).setText(text)
    dialog.setDefaultButton(buttons.Save)
    dialog.setEscapeButton(buttons.Cancel)
    return dialog.exec()
