"""Read-only image loader with Windows Unicode-path safety (POC-03)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from .contracts import SceneImageSet

_SUPPORTED_EXTS = (".tif", ".tiff", ".png", ".jpg", ".jpeg")


def load_image_rgb_float32(path: str | Path, max_dim: int | None = None) -> np.ndarray:
    """Load an image as (H, W, 3) float32 RGB in [0.0, 1.0].

    Uses Pillow so Windows paths containing Chinese characters work reliably.
    Original files are opened read-only and never modified.
    """
    img_path = Path(path)
    if not img_path.is_file():
        raise FileNotFoundError(f"Image not found: {img_path}")

    with Image.open(img_path) as img:
        rgb = img.convert("RGB")
        if max_dim is not None and max_dim > 0:
            w, h = rgb.size
            longest = max(w, h)
            if longest > max_dim:
                scale = max_dim / float(longest)
                new_size = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
                rgb = rgb.resize(new_size, Image.Resampling.LANCZOS)
        arr = np.asarray(rgb, dtype=np.float32) / 255.0
    return np.ascontiguousarray(arr, dtype=np.float32)


def _find_layer(sample_dir: Path, stem: str) -> Path | None:
    for ext in _SUPPORTED_EXTS:
        candidate = sample_dir / f"{stem}{ext}"
        if candidate.is_file():
            return candidate
    return None


def load_sample_dir(sample_dir: str | Path, max_dim: int | None = None) -> SceneImageSet:
    """Load a target folder containing composite.* and optional starless.* / stars.*."""
    root = Path(sample_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Sample directory not found: {root}")

    comp_path = _find_layer(root, "composite")
    if comp_path is None:
        raise FileNotFoundError(
            f"No composite image ({', '.join(_SUPPORTED_EXTS)}) found in {root}"
        )

    composite = load_image_rgb_float32(comp_path, max_dim=max_dim)
    starless_path = _find_layer(root, "starless")
    stars_path = _find_layer(root, "stars")

    starless = load_image_rgb_float32(starless_path, max_dim=max_dim) if starless_path else None
    stars = load_image_rgb_float32(stars_path, max_dim=max_dim) if stars_path else None

    return SceneImageSet(
        name=root.name,
        composite=composite,
        starless=starless,
        stars=stars,
        source_path=str(comp_path),
    )
