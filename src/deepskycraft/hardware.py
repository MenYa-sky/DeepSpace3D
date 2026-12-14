"""Read-only hardware discovery and explicit workbench recommendations."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from functools import cache
import os
import subprocess


@dataclass(frozen=True)
class HardwareProfile:
    gpu_name: str | None
    vram_gb: float | None
    ram_gb: float | None
    cpu_cores: int


@dataclass(frozen=True)
class HardwareRecommendation:
    engine: str
    depth_samples: int
    output_width: int
    preview_width: int


def _system_memory() -> float | None:
    try:
        if os.name == "nt":
            class MemoryStatus(ctypes.Structure):
                _fields_ = [("length", ctypes.c_uint32), ("load", ctypes.c_uint32)] + [
                    (name, ctypes.c_uint64) for name in
                    ("physical", "available", "page", "free_page", "virtual", "free_virtual", "extended")
                ]

            status = MemoryStatus()
            status.length = ctypes.sizeof(status)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return status.physical / 2**30
        else:
            size = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
            if size > 0:
                return size / 2**30
    except (AttributeError, OSError, ValueError):
        pass
    return None


def _adapter_info() -> dict:
    try:
        import wgpu
        return dict(wgpu.gpu.request_adapter_sync(power_preference="high-performance").info)
    except Exception:
        # A headless session or missing GPU backend can fail at import or discovery.
        return {}


def _nvidia_memory(name: str | None) -> tuple[str | None, float | None]:
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, errors="replace", timeout=2, check=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        for row in result.stdout.splitlines():
            gpu, memory = row.rsplit(",", 1)
            gpu = gpu.strip()
            if name is None or gpu.casefold() in name.casefold() or name.casefold() in gpu.casefold():
                mib = int(memory.strip())
                if mib > 0:
                    return gpu, mib / 1024
    except (OSError, subprocess.SubprocessError, ValueError):
        pass
    return name, None


def detect_hardware_profile() -> HardwareProfile:
    info = _adapter_info()
    name = info.get("device") or info.get("description") or None
    memory = None
    if not name or "nvidia" in f"{info.get('vendor')} {name}".lower():
        name, memory = _nvidia_memory(name)
    return HardwareProfile(name, memory, _system_memory(), os.cpu_count() or 1)


@cache
def gpu_vram_gb() -> float | None:
    """Reuse the detected adapter capacity across scene builds in this process."""
    return detect_hardware_profile().vram_gb


def recommend_settings(profile: HardwareProfile) -> HardwareRecommendation:
    vram = profile.vram_gb or 0
    ram = profile.ram_gb
    if vram >= 8 and (ram is None or ram >= 15):
        return HardwareRecommendation("hd_cloud", 16, 3840, 640)
    if vram >= 4 and (ram is None or ram >= 7):
        return HardwareRecommendation("hd_cloud", 16, 2560 if vram >= 6 else 1920, 512)
    return HardwareRecommendation("hd_cloud", 12, 1920, 384)
