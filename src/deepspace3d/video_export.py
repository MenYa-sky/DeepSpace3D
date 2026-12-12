"""Stream RGB frames to a Unicode-path-safe H.264 MP4 exporter."""

from __future__ import annotations

import math
import os
from pathlib import Path
import subprocess
from tempfile import NamedTemporaryFile
from types import TracebackType

import numpy as np


ASPECT_PRESETS = ("original", "16:9", "9:16", "1:1", "21:9")


def _even_pixels(pixels: float) -> int:
    return max(2, 2 * round(pixels / 2))


def resolve_output_dimensions(source_aspect: float, aspect_preset: str, long_edge: int) -> tuple[int, int]:
    """Resolve the requested long edge and round both dimensions to even pixels."""
    if not 0.0 < source_aspect < math.inf or long_edge < 2:
        raise ValueError("source_aspect must be finite and positive and long_edge must be at least 2")
    if aspect_preset == "original":
        aspect = source_aspect
    else:
        try:
            w, h = map(float, aspect_preset.removeprefix("custom:").split(":"))
        except (AttributeError, ValueError) as exc:
            raise ValueError(f"Invalid aspect ratio: {aspect_preset!r}") from exc
        if not all(0 < v < math.inf for v in (w, h)) or not 0 < w / h < math.inf:
            raise ValueError("Aspect dimensions must be finite and positive")
        aspect = w / h
    edge = _even_pixels(long_edge)
    if aspect >= 1.0:
        return edge, _even_pixels(long_edge / aspect)
    return _even_pixels(long_edge * aspect), edge


def _crop_fractions(source_aspect: float, output_aspect: float) -> tuple[float, float]:
    """Fraction of source width and height covered by the inscribed center crop."""
    return min(1.0, output_aspect / source_aspect), min(1.0, source_aspect / output_aspect)


def transcode_share_video(
    source_mp4: Path, dest_mp4: Path, *, max_long_edge: int = 1920, crf: int = 20,
) -> Path:
    """Downscale an existing MP4 to an aspect-preserving, web-ready H.264 variant."""
    from imageio_ffmpeg import get_ffmpeg_exe

    source, dest = Path(source_mp4).resolve(strict=True), Path(dest_mp4)
    dest = dest.parent.resolve() / dest.name
    if dest.is_symlink() or dest.is_junction() or (dest.exists() and dest.stat().st_nlink > 1):
        raise ValueError("Share video cannot replace a link")
    if source == dest or (dest.exists() and source.samefile(dest)):
        raise ValueError("share video must use a different path from the master")
    if max_long_edge < 2 or not 0 <= crf <= 51:
        raise ValueError("max_long_edge must be at least 2 and crf must be in [0, 51]")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=dest.parent, prefix=".share-", suffix=".mp4", delete=False) as temp:
        temporary_path = Path(temp.name)
    try:
        result = subprocess.run(
            [
                get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-nostdin", "-xerror",
                "-abort_on", "empty_output", "-y", "-i", str(source),
                "-vf", f"scale=w='min(iw,{max_long_edge})':h='min(ih,{max_long_edge})'"
                ":force_original_aspect_ratio=decrease:force_divisible_by=2",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", str(crf),
                "-c:a", "aac", "-movflags", "+faststart", temporary_path.name,
            ],
            cwd=dest.parent, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        if result.returncode:
            detail = result.stderr.decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"FFmpeg exited with code {result.returncode}: {detail}")
        return temporary_path.replace(dest)
    finally:
        temporary_path.unlink(missing_ok=True)


class VideoWriter:
    """Encode (height, width, 3) uint8 RGB frames and publish atomically."""

    def __init__(self, path: str | Path, width: int, height: int, fps: int = 30) -> None:
        if width <= 0 or height <= 0 or width % 2 or height % 2:
            raise ValueError("H.264 yuv420p requires positive, even width and height")
        if fps <= 0:
            raise ValueError("fps must be positive")
        self.path = Path(path).absolute()
        self.width = width
        self.height = height
        self.fps = fps
        self._process: subprocess.Popen[bytes] | None = None
        self._temporary_path: Path | None = None

    def __enter__(self) -> VideoWriter:
        from imageio_ffmpeg import get_ffmpeg_exe

        if self._process is not None:
            raise RuntimeError("VideoWriter is already open")
        ffmpeg_exe = get_ffmpeg_exe()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=self.path.parent, prefix=".encode-", suffix=".mp4", delete=False) as temp:
            self._temporary_path = Path(temp.name)

        # The child receives a relative ASCII filename. Python handles the Unicode
        # working directory and publishes the completed video under its real name.
        command = [
            ffmpeg_exe, "-hide_banner", "-loglevel", "error", "-xerror",
            "-abort_on", "empty_output", "-y",
            "-f", "rawvideo", "-pixel_format", "rgb24",
            "-video_size", f"{self.width}x{self.height}", "-framerate", str(self.fps),
            "-i", "pipe:0", "-an", "-vf",
            "scale=out_color_matrix=bt709,format=yuv420p,"
            "setparams=colorspace=bt709:color_primaries=bt709:color_trc=bt709",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "medium",
            "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
            "-movflags", "+faststart", self._temporary_path.name,
        ]
        try:
            self._process = subprocess.Popen(
                command,
                cwd=self.path.parent,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            )
        except BaseException:
            self._temporary_path.unlink(missing_ok=True)
            self._temporary_path = None
            raise
        return self

    def write_frame(self, frame: np.ndarray) -> None:
        process = self._process
        if process is None or process.stdin is None:
            raise RuntimeError("Open VideoWriter before writing frames")
        if frame.shape != (self.height, self.width, 3) or frame.dtype != np.uint8:
            raise ValueError(f"Expected a uint8 RGB frame with shape {(self.height, self.width, 3)}")
        process.stdin.write(memoryview(np.ascontiguousarray(frame)).cast("B"))

    @staticmethod
    def _finish(process: subprocess.Popen[bytes]) -> None:
        if process.stdin is not None:
            try:
                process.stdin.close()
            except BrokenPipeError:
                pass
            process.stdin = None
        _, stderr = process.communicate()
        if process.returncode != 0:
            detail = stderr.decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"FFmpeg exited with code {process.returncode}: {detail}")

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        process, temporary_path = self._process, self._temporary_path
        assert process is not None and temporary_path is not None
        try:
            if exc_type is None:
                self._finish(process)
                temporary_path.replace(self.path)
            elif isinstance(exc, BrokenPipeError):
                self._finish(process)
                raise RuntimeError("FFmpeg closed its frame input before encoding finished") from exc
            else:
                if process.poll() is None:
                    process.terminate()
                try:
                    self._finish(process)
                except RuntimeError:
                    pass  # Preserve the exception raised by the context body.
        finally:
            self._process = None
            self._temporary_path = None
            temporary_path.unlink(missing_ok=True)
