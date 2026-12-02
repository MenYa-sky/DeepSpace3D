"""Combine registered monochrome exposures into an RGB reconstruction source."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import cv2
import numpy as np
from astropy.io import fits


CHANNELS = {"LRGB": ("R", "G", "B"), "SHO": ("SII", "Ha", "OIII")}
CHANNEL_EXTENSIONS = (".png", ".tif", ".tiff", ".jpg", ".jpeg", ".fits", ".fit", ".fts")


def _read_plane(path: Path) -> np.ndarray:
    suffix = path.suffix.lower()
    if suffix not in CHANNEL_EXTENSIONS:
        raise ValueError(f"不支持的通道格式：{path.name}")
    if suffix in (".fits", ".fit", ".fts"):
        data = fits.getdata(path, memmap=False)
        if data.ndim == 3 and data.shape[0] == 1:
            data = data[0]
    else:
        data = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_UNCHANGED)
        if data is not None and data.ndim == 3 and data.shape[2] in (3, 4):
            if np.array_equal(data[..., 0], data[..., 1]) and np.array_equal(data[..., 1], data[..., 2]):
                data = data[..., 0]
    if data is None or data.ndim != 2 or not data.size:
        raise ValueError(f"需要单通道灰度图像：{path.name}")
    plane = data.astype(np.float32)
    valid = np.isfinite(plane)
    if not valid.any():
        raise ValueError(f"通道没有有效像素：{path.name}")
    if not valid.all():
        plane[~valid] = np.median(plane[valid])
    if data.dtype.kind == "u":
        plane /= np.iinfo(data.dtype).max
    elif plane.min() < 0 or plane.max() > 1:
        low, high = np.percentile(plane, (0.1, 99.9))
        if high <= low:
            low, high = float(plane.min()), float(plane.max())
        plane = np.clip((plane - low) / max(high - low, 1e-12), 0, 1).astype(np.float32)
    return plane


def compose_channels(mode: str, channels: Mapping[str, str | Path]) -> np.ndarray:
    mode = mode.upper()
    if mode not in CHANNELS:
        raise ValueError("请选择 LRGB 或 SHO 合成模式")
    required = CHANNELS[mode]
    missing = [key for key in required if not channels.get(key)]
    if missing:
        raise ValueError("缺少必需通道：" + "、".join(missing))
    keys = (*required, "L") if channels.get("L") else required
    planes = []
    for key in keys:
        plane = _read_plane(Path(channels[key]))
        if planes and plane.shape != planes[0].shape:
            h, w = plane.shape
            rh, rw = planes[0].shape
            raise ValueError(f"{key} 通道尺寸不一致：{w}×{h}，需要 {rw}×{rh}")
        planes.append(plane)

    # Match sky pedestals and robust contrast; a flat sky has no measurable gain.
    medians = [np.median(p) for p in planes[:3]]
    mads = np.array([np.median(np.abs(p - m)) for p, m in zip(planes, medians)])
    sky = np.median(medians)
    measured = mads[mads > 1e-7]
    contrast = np.median(measured) if measured.size else 0
    for plane, median, mad in zip(planes, medians, mads):
        gain = np.clip(contrast / mad, 0.25, 4.0) if mad > 1e-7 else 1.0
        plane -= median
        plane *= gain
        plane += sky
        np.clip(plane, 0, 1, out=plane)
    rgb = np.stack(planes[:3], axis=-1)
    if mode == "SHO":
        red, green, blue = rgb.transpose(2, 0, 1)
        green -= 0.22 * np.maximum(green - np.maximum(red, blue), 0)
    if len(planes) == 4:
        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
        luminance = cv2.cvtColor(cv2.cvtColor(planes[3], cv2.COLOR_GRAY2RGB), cv2.COLOR_RGB2LAB)[..., 0]
        lab[..., 0] = 0.25 * lab[..., 0] + 0.75 * luminance
        rgb = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    return np.clip(rgb, 0, 1)


def save_composite(path: str | Path, rgb: np.ndarray) -> Path:
    """Write a new 16-bit RGB PNG, preserving Unicode paths and existing inputs."""
    path = Path(path).expanduser().resolve()
    for root in (Path("E:/photo_out/0-深空天体"), Path(__file__).resolve().parents[2] / "datasets/samples"):
        if path.is_relative_to(root.resolve()):
            raise ValueError("原始照片目录只读")
    if path.suffix.lower() != ".png":
        raise ValueError("合成图须保存为 PNG")
    bgr = np.rint(np.clip(rgb[..., ::-1], 0, 1) * 65535).astype(np.uint16)
    ok, encoded = cv2.imencode(".png", bgr)
    if not ok:
        raise OSError("合成图编码失败")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as output:
        output.write(encoded)
    return path
