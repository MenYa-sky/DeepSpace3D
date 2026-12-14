"""Measure project cache usage and remove only recognized, idle cache entries."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import os
from pathlib import Path
import re
import stat

from ._env import setting

CACHE_LIMIT = 5_000_000_000
CACHE_ROOT = Path(__file__).resolve().parents[2] / ".cache"


def workbench_cache_root() -> Path:
    return Path(setting("WORKBENCH_CACHE") or CACHE_ROOT)


@dataclass(frozen=True)
class CacheUsage:
    total_bytes: int
    reproducible_bytes: int

    @property
    def fraction(self) -> float:
        return self.total_bytes / CACHE_LIMIT


@dataclass(frozen=True)
class CleanupResult:
    freed_bytes: int
    retained: tuple[str, ...]


def _published(relative: Path) -> bool:
    parts = relative.parts
    if parts[0] in {"hd_cloud", "hd-cloud", "poc13"} and len(parts) > 2:
        parts = parts[1:]
    if len(parts) != 2:
        return False
    group, name = parts
    if group in {"gaia", "hipparcos"}:
        return re.fullmatch(r"[a-f0-9]{64}\.json", name) is not None
    if group == "astap":
        return re.fullmatch(r"[a-f0-9]{64}-[0-9]+(?:\.wcs|-[a-f0-9]{16}\.wcs\.failed)", name) is not None
    if group in {"starnet", "hd_cloud", "hd-cloud"}:
        return re.fullmatch(r"[a-f0-9]{64}\.(?:npz|tif|png)", name) is not None
    # Autosaved sessions may be the only copy of a user's edits.
    return False


def _redirected(info: os.stat_result) -> bool:
    return stat.S_ISLNK(info.st_mode) or bool(getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT)


def _entries(root: Path, retained: Counter):
    if any(p.is_symlink() or p.is_junction() for p in (root, *root.parents)) or ".." in root.parts:
        retained["根目录包含链接或重定向"] += 1
        return
    pending = [root] if root.exists() else []
    while pending:
        directory = pending.pop()
        try:
            if directory.resolve() != directory:
                retained["链接或目录联接"] += 1
                continue
            with os.scandir(directory) as entries:
                for entry in entries:
                    path = Path(entry.path)
                    info = path.lstat() if os.name == "nt" else entry.stat(follow_symlinks=False)
                    if _redirected(info):
                        retained["链接或目录联接"] += 1
                    elif stat.S_ISDIR(info.st_mode):
                        pending.append(path)
                    elif stat.S_ISREG(info.st_mode) and info.st_nlink == 1:
                        yield path, info
                    else:
                        retained["特殊文件或硬链接"] += 1
        except OSError:
            retained["不可访问"] += 1


def cache_usage(cache_root: Path = CACHE_ROOT) -> CacheUsage:
    root = Path(cache_root).absolute()
    total = reproducible = 0
    for path, info in _entries(root, Counter()):
        total += info.st_size
        if _published(path.relative_to(root)):
            reproducible += info.st_size
    return CacheUsage(total, reproducible)


def _remove_idle(path: Path, expected: os.stat_result) -> None:
    if path.resolve(strict=True) != path or not os.path.samestat(path.lstat(), expected):
        raise OSError("缓存文件已改变")
    if os.name == "nt":
        import _winapi
        import ctypes
        import msvcrt
        # Exclusive sharing rejects any open reader/writer. Delete by the
        # same handle, so a renamed/replaced path cannot redirect deletion.
        handle = _winapi.CreateFile(str(path), 0x80010000, 0, 0, 3, 0x00200000, 0)
        with os.fdopen(msvcrt.open_osfhandle(handle, os.O_RDONLY), "rb") as stream:
            info = os.fstat(stream.fileno())
            if not os.path.samestat(info, expected) or _redirected(info) or info.st_nlink != 1 or path.resolve() != path:
                raise OSError("文件已改变")
            disposition = ctypes.c_ubyte(1)
            if not ctypes.windll.kernel32.SetFileInformationByHandle(
                ctypes.c_void_p(handle), 4, ctypes.byref(disposition), ctypes.sizeof(disposition)
            ):
                raise ctypes.WinError()
    else:
        import fcntl
        if not hasattr(fcntl, "F_SETLEASE"):
            raise OSError("无法确认文件未被使用")
        parent = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            fd = os.open(path.name, os.O_RDWR | os.O_NOFOLLOW, dir_fd=parent)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                fcntl.fcntl(fd, fcntl.F_SETLEASE, fcntl.F_WRLCK)
                current = os.stat(path.name, dir_fd=parent, follow_symlinks=False)
                if not os.path.samestat(expected, os.fstat(fd)) or not os.path.samestat(expected, current) or path.resolve() != path:
                    raise OSError("文件已改变")
                os.unlink(path.name, dir_fd=parent)
            finally:
                os.close(fd)
        finally:
            os.close(parent)


def clean_reproducible_cache(cache_root: Path = CACHE_ROOT, *, target_bytes: int | None = None,
                             active_paths: tuple[Path, ...] = ()) -> CleanupResult:
    root = Path(cache_root).absolute()
    active = {p.resolve() for p in active_paths}
    retained = Counter()
    candidates = []
    for path, info in _entries(root, retained):
        relative = path.relative_to(root)
        if relative.parts[0] == "autosave":
            retained["自动保存的工程"] += 1
        elif not _published(relative):
            retained["未识别或临时文件"] += 1
        elif any(path.is_relative_to(p) for p in active):
            retained["正在使用"] += 1
        else:
            candidates.append((info.st_atime_ns, path, info))
    freed = 0
    for _, path, info in sorted(candidates):
        if target_bytes is not None and freed >= target_bytes:
            break
        try:
            _remove_idle(path, info)
            freed += info.st_size
        except OSError:
            retained["占用、已改变或不可访问"] += 1
    return CleanupResult(freed, tuple(f"{reason}（{count}）" for reason, count in retained.items()))
