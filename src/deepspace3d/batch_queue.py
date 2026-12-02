"""Serial rendering of saved DeepSpace3D projects."""

from __future__ import annotations

from collections import defaultdict, deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
import json
from itertools import count
import os
from pathlib import Path
from threading import Event
import time

from .pipeline import _check_video_output_dir, export_scene_video, prepare_volume_scene
from .cache_manager import CACHE_ROOT
from .project_io import atomic_write_json, load_project

BatchProgress = Callable[[int, int, Path, str, str], None]


@dataclass
class BatchJobResult:
    project_path: Path
    status: str
    video_path: Path | None = None
    share_video_path: Path | None = None
    error: str | None = None
    elapsed_sec: float = 0.0


class _BatchCancelled(Exception):
    pass


def _job_output_dir(root: Path, project: Path) -> Path:
    # Every job writes key frames and metrics with the same filenames.
    name = project.name[:-len(".ds3d.json")] or "project"
    if name in (".", ".."):
        name = "project"
    root.mkdir(parents=True, exist_ok=True)
    for sequence in count(1):
        path = root / (name if sequence == 1 else f"{name}-{sequence}")
        try:
            path.mkdir()
        except FileExistsError:
            continue
        return path


def _state_path(path: str | Path | None) -> Path:
    if path is None:
        root = Path(os.environ.get("DEEPSPACE3D_WORKBENCH_CACHE", CACHE_ROOT))
        path = root / "batch" / "queue_state.json"
    path = Path(path).expanduser().absolute()
    if path.resolve() != path or path.is_relative_to(Path("E:/photo_out/0-深空天体").resolve()):
        raise ValueError("队列状态文件需要可写的本地目录")
    return path


def save_batch_state(results: Sequence[BatchJobResult], state_path: str | Path | None = None) -> Path:
    jobs = []
    for job in results:
        jobs.append(dict(project_path=str(job.project_path.absolute()), status=job.status,
                         video_path=str(job.video_path) if job.video_path else None,
                         share_video_path=str(job.share_video_path) if job.share_video_path else None,
                         error=job.error, elapsed_sec=job.elapsed_sec))
    return atomic_write_json(_state_path(state_path), {"version": 1, "jobs": jobs})


def load_batch_state(state_path: str | Path | None = None) -> list[BatchJobResult]:
    data = json.loads(_state_path(state_path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("version") != 1 or not isinstance(data.get("jobs"), list):
        raise ValueError("无法识别批量队列状态")
    jobs = []
    for row in data["jobs"]:
        try:
            if row["status"] not in ("pending", "completed", "failed", "cancelled"):
                raise ValueError("无法识别批量任务状态")
            jobs.append(BatchJobResult(Path(row["project_path"]), row["status"],
                                       Path(row["video_path"]) if row.get("video_path") else None,
                                       Path(row["share_video_path"]) if row.get("share_video_path") else None,
                                       row.get("error"), float(row.get("elapsed_sec", 0))))
        except (KeyError, TypeError) as exc:
            raise ValueError("批量任务记录无效") from exc
    return jobs


def run_batch_projects(
    project_paths: Sequence[str | Path] | None = None, *, on_progress: BatchProgress | None = None,
    cancel_event: Event | None = None, pause_event: Event | None = None,
    state_path: str | Path | None = None, skip_completed: bool = False, retry_failed: bool = False,
) -> list[BatchJobResult]:
    """Set pause_event to wait at a job/stage/frame boundary, clear it to continue.

    Resume with skip_completed, or select only failed/cancelled jobs with retry_failed.
    Omitting paths restores the persisted queue in its original order.
    """
    from PySide6.QtCore import QLockFile

    checkpoint = _state_path(state_path)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    lock = QLockFile(str(checkpoint) + ".lock")
    lock.setStaleLockTime(0)
    if not lock.tryLock(0):
        raise OSError("该批量队列正在其他工作台中运行")
    try:
        previous = []
        if project_paths is None or ((skip_completed or retry_failed) and checkpoint.is_file()):
            previous = load_batch_state(checkpoint)
        if project_paths is None:
            results = previous
            skip_completed = True
        else:
            saved = defaultdict(deque)
            for job in previous:
                saved[job.project_path.absolute()].append(job)
            results = []
            for selected in project_paths:
                path = Path(selected)
                matches = saved[path.absolute()]
                results.append(matches.popleft() if matches else BatchJobResult(path, "pending"))
        return _run_queue(results, checkpoint, on_progress, cancel_event, pause_event, skip_completed, retry_failed)
    finally:
        lock.unlock()


def _run_queue(
    results: list[BatchJobResult], checkpoint: Path, on_progress: BatchProgress | None,
    cancel_event: Event | None, pause_event: Event | None, skip_completed: bool, retry_failed: bool,
) -> list[BatchJobResult]:
    """Render in order and report progress with one-based job indices.

    Check cancellation between reconstruction stages and rendered frames.
    Once encoding is finalized, complete that job and skip the rest.
    """
    total = len(results)
    save_batch_state(results, checkpoint)

    def check_cancelled() -> None:
        while pause_event is not None and pause_event.is_set():
            if cancel_event is None:
                time.sleep(0.05)
            elif cancel_event.wait(0.05):
                raise _BatchCancelled
        if cancel_event is not None and cancel_event.is_set():
            raise _BatchCancelled

    def run_project(path: Path) -> BatchJobResult:
        def progress(done: int, steps: int, stage: str) -> None:
            notify(stage, f"{done}/{steps}")
            if stage not in ("transcode", "done"):
                check_cancelled()

        check_cancelled()
        notify("project", "")
        check_cancelled()
        if not path.name.lower().endswith(".ds3d.json"):
            raise ValueError("Expected a .ds3d.json project")
        state = load_project(path)
        check_cancelled()
        scene = prepare_volume_scene(state.scene_config, on_progress=progress)
        root = Path(state.camera_config.out_dir).expanduser().resolve()
        # Check a prospective child since only the child receives key frames.
        _check_video_output_dir(scene, root / ".batch-output")
        check_cancelled()
        output = _job_output_dir(root, path)
        try:
            metrics = export_scene_video(scene, replace(state.camera_config, out_dir=output), on_progress=progress)
        except Exception:
            # Remove only an empty directory created by this job. A finalized
            # master may still be available if its share transcode failed.
            try:
                output.rmdir()
            except OSError:
                pass
            raise
        share = metrics.get("share_video_path")
        return BatchJobResult(path, "completed", Path(str(metrics["video_path"])), Path(str(share)) if share else None)

    for index, job in enumerate(results, 1):
        path = job.project_path
        def notify(stage: str, message: str) -> None:
            if on_progress is not None:
                on_progress(index, total, path, stage, message)

        if (skip_completed and job.status == "completed") or (retry_failed and job.status not in ("failed", "cancelled")):
            notify(job.status, job.error or (str(job.video_path) if job.video_path else ""))
            continue
        start = time.perf_counter()
        try:
            result = run_project(path)
        except _BatchCancelled:
            result = BatchJobResult(path, "cancelled")
        except Exception as exc:
            result = BatchJobResult(path, "failed", error=str(exc) or type(exc).__name__)
        result.elapsed_sec = time.perf_counter() - start
        results[index - 1] = result
        save_batch_state(results, checkpoint)
        notify(result.status, result.error or (str(result.video_path) if result.video_path else ""))
    return results
