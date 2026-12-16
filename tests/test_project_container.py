"""Dedicated project files, legacy import and recovery never rewrite originals."""

import json
from pathlib import Path

import pytest

from deepskycraft import ProjectState, batch_queue, project_io
from deepskycraft.pipeline import CameraExportConfig, VolumeSceneConfig


def legacy(path: Path, source: Path, root: Path):
    data = {"version": 1, "scene_config": {"sample_path": str(source), "use_gaia": False},
            "camera_config": {"out_dir": str(root), "duration_sec": 6}}
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(data), encoding="utf-8-sig")
    return path


def test_new_container_and_legacy_import(tmp_path, monkeypatch):
    source = tmp_path / "M42.jpg"
    old = legacy(tmp_path / "星云.v2.DS3D.JSON", source, tmp_path)
    original = old.read_bytes()
    state = project_io.load_project(old)
    new = project_io.save_project(old, state)
    assert new.name == "星云.v2.dscraft" and project_io.project_name(new) == "星云.v2"
    assert new.read_bytes().startswith(b"DeepSkyCraft\x00\x01")
    assert old.read_bytes() == original and project_io.load_project(new) == state
    assert project_io.project_save_path(tmp_path / "星云.v2.json") == new
    assert project_io.project_save_path(tmp_path / "星云.v2") == new
    assert project_io.project_save_path(new) == new
    assert not project_io.is_project_path(tmp_path / "user_presets.json")
    saved = new.read_bytes()

    def fail_publish(*args):
        raise PermissionError("busy")

    monkeypatch.setattr(Path, "replace", fail_publish)
    with pytest.raises(PermissionError):
        project_io.save_project(new, state)
    assert new.read_bytes() == saved and not list(tmp_path.glob(".project-*.tmp"))


def test_recovery_prefers_valid_new_and_skips_corrupt_data(tmp_path):
    source = tmp_path / "original.jpg"
    source.write_bytes(b"fixture")
    root = tmp_path / "cache"
    old = legacy(project_io.autosave_path(root, legacy=True), source, tmp_path)
    assert project_io.recovery_path(root) == old
    new = project_io.save_project(project_io.autosave_path(root), project_io.load_project(old))
    assert project_io.recovery_path(root) == new
    saved = new.read_bytes()
    for bad in (saved[:-1], saved + b"?", saved[:-2] + b"??", saved[:13] + b"\x02" + saved[14:], old.read_bytes()):
        new.write_bytes(bad)
        with pytest.raises(ValueError):
            project_io.load_project(new)
        assert project_io.recovery_path(root) == old


def test_new_and_old_batch_names(tmp_path, monkeypatch):
    root = tmp_path / "exports"
    source = tmp_path / "input.png"
    old = legacy(tmp_path / "M42.ds3d.json", source, root)
    new = project_io.save_project(tmp_path / "M45.DSCRAFT",
                                  ProjectState(VolumeSceneConfig(source), CameraExportConfig(out_dir=root)))
    monkeypatch.setattr(batch_queue, "prepare_volume_scene", lambda *args, **kwargs: object())
    monkeypatch.setattr(batch_queue, "_check_video_output_dir", lambda *args: None)
    monkeypatch.setattr(batch_queue, "export_scene_video",
                        lambda scene, camera, **kwargs: {"video_path": camera.out_dir / "clip.mp4"})
    results = batch_queue.run_batch_projects([old, new], state_path=tmp_path / "batch" / "queue.json")
    assert [r.status for r in results] == ["completed", "completed"]
    assert [r.video_path.parent.name for r in results] == ["M42", "M45"]
