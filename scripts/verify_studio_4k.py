"""Render a local 4K project and check the decoded file against its actual preview slots."""

import argparse
import json
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from deepskycraft import pipeline as p
from deepskycraft.camera_track import preview_indices
from deepskycraft.project_io import ProjectState, load_project, save_project, is_project_path


def verify(source: Path, out: Path):
    out = out.resolve()
    if is_project_path(source):
        project = load_project(source)
        scene_config = project.scene_config
        camera = replace(project.camera_config, output_width=3840, out_dir=out, also_export_1080p=False)
    else:
        scene_config = p.VolumeSceneConfig(source.resolve(), use_gaia=False, discover_sample_layers=False)
        camera = p.CameraExportConfig("cloud_immersion", .57, 27, duration_sec=8, output_width=3840, out_dir=out)
    out.mkdir(parents=True, exist_ok=False)
    save_project(out / "shot.dscraft", ProjectState(scene_config, camera))
    start = perf_counter()
    scene = p.prepare_volume_scene(scene_config)
    built = perf_counter()
    times = []
    frames, fps = p.render_preview_sequence(
        scene, camera, preview_width=720, on_sample=lambda *_: times.append(perf_counter() - built))
    print(out.name, "preview", len(frames), fps, round(times[0], 2), round(times[-1], 2), flush=True)
    ticks = dict(zip(preview_indices(camera, len(frames)), frames))
    metrics = p.export_scene_video(scene, camera)
    video = cv2.VideoCapture(str(metrics["video_path"]))
    errors, changes, previous = [], [], None
    edge_dark = 0
    count = round(camera.duration_sec * camera.fps)
    try:
        if not video.isOpened() or abs(video.get(cv2.CAP_PROP_FPS) - camera.fps) > .01:
            raise ValueError("Invalid recording or frame rate")
        for i in range(count):
            ok, frame = video.read()
            if not ok or max(frame.shape) != 3840:
                raise ValueError(f"Invalid 4K frame {i}")
            for edge in (frame[0], frame[-1], frame[:, 0], frame[:, -1]):
                edge_dark = max(edge_dark, float(np.mean(edge.max(axis=-1) <= 2)))
            if i in ticks:
                ref = ticks[i]
                sample = cv2.resize(frame, ref.shape[1::-1], interpolation=cv2.INTER_AREA)
                errors.append(float(cv2.absdiff(sample[:, :, ::-1], ref).mean()))
            # A temporal outlier is a review cue, not a flicker classification.
            luma = cv2.cvtColor(cv2.resize(frame, (384, 256), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
            if previous is not None:
                changes.append(float(cv2.absdiff(luma, previous).mean()))
            previous = luma
        if video.read()[0]:
            raise ValueError("Unexpected trailing frames")
    finally:
        video.release()
    report = dict(target=scene.resolved_target_type, frames=count, resolution=metrics["resolution"],
                  scene_seconds=built-start, preview_samples=len(frames), preview_fps=fps,
                  first_seconds=times[0], ready_seconds=times[-1], worst_dark_edge_fraction=edge_dark,
                  mean_rgb_error=float(np.mean(errors)), max_rgb_error=max(errors),
                  highest_change_frame=int(np.argmax(changes))+1 if changes else None,
                  peak_luma_change=max(changes, default=0), total_seconds=perf_counter()-start)
    (out / "verification.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(out.name, report, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path, help="New directory, must not already exist")
    args = parser.parse_args()
    verify(args.source, args.output)
