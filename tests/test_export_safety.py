"""Regression tests for protecting originals and the last recoverable session."""

from dataclasses import replace
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import pytest

from deepskycraft import pipeline, stereo_export
from deepskycraft.cache_manager import cache_usage, clean_reproducible_cache
from deepskycraft.project_io import ProjectState, autosave_path, load_recoverable_session, save_project
from deepskycraft.video_export import transcode_share_video


def _photo(path):
    y, x = np.indices((120, 200))
    Image.fromarray(np.stack((x, y, 225 - x), axis=-1).astype(np.uint8)).save(path)
    return pipeline.VolumeSceneConfig(path, use_gaia=False, target_type="emission")


@pytest.fixture(scope="module")
def scene(tmp_path_factory):
    photo = tmp_path_factory.mktemp("source") / "NGC7000.png"
    return pipeline.prepare_volume_scene(_photo(photo))


def _unexpected_render(*args, **kwargs):
    pytest.fail("Output conflicts must be reported before rendering")


def test_voyage_cannot_replace_source_layer(tmp_path, monkeypatch):
    source = tmp_path / "layer_0_deep.png"
    prepared = pipeline.prepare_volume_scene(_photo(source))
    original = source.read_bytes()
    camera = pipeline.CameraExportConfig(camera_mode="starship_voyage", duration_sec=1, fps=5,
                                         output_width=128, out_dir=tmp_path)
    monkeypatch.setattr(pipeline, "_render_volume_video", _unexpected_render)
    with pytest.raises(ValueError, match="layer_0_deep.png"):
        pipeline.export_scene_video(prepared, camera)
    assert list(tmp_path.iterdir()) == [source]
    assert source.read_bytes() == original


@pytest.mark.parametrize("mode,name", [
    ("cinematic", "frame_000.png"),
    ("cinematic", "frame_last.png"),
    ("cinematic", "cygnus_wall_crop_f004.png"),
    ("cinematic", "metrics.json"),
    ("cinematic", "NGC7000_flythrough.mp4"),
    ("cinematic", "NGC7000_flythrough_share_1080p.mp4"),
    ("starship_voyage", "frame_007.png"),
    ("starship_voyage", "summary.json"),
    ("starship_voyage", "layer_1_cool.png"),
    ("starship_voyage", "layer_2_warm.png"),
    ("starship_voyage", "layer_3_dust.png"),
])
def test_video_preflights_every_output(scene, tmp_path, monkeypatch, mode, name):
    source = scene._input_paths[0]
    linked = tmp_path / name
    linked.hardlink_to(source)
    camera = pipeline.CameraExportConfig(camera_mode=mode, duration_sec=1, fps=8, out_dir=tmp_path,
                                         output_width=2048, also_export_1080p=True)
    monkeypatch.setattr(pipeline, "_render_volume_video", _unexpected_render)
    with pytest.raises(ValueError, match="链接"):
        pipeline.export_scene_video(scene, camera)
    assert list(tmp_path.iterdir()) == [linked]
    assert linked.samefile(source)


def test_voyage_preserves_unrelated_inputs_and_late_links(tmp_path):
    source = tmp_path / "frame_original.png"
    prepared = pipeline.prepare_volume_scene(_photo(source))
    original = source.read_bytes()
    camera = pipeline.CameraExportConfig(camera_mode="starship_voyage", duration_sec=1, fps=5,
                                         output_width=128, out_dir=tmp_path)

    def add_links_during_render(done, total, stage):
        if stage == "encode":
            for name in ("frame_000.png", "metrics.json", "layer_0_deep.png", "summary.json"):
                (tmp_path / name).hardlink_to(source)

    metrics = pipeline.export_scene_video(prepared, camera, on_progress=add_links_during_render)
    assert metrics["engine"] == "multiplane_nebula"
    reported = json.loads((tmp_path / "metrics.json").read_text(encoding="utf-8"))
    summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert reported["orbit_deg"] == 32
    assert 0 < reported["effective_yaw_span_deg"] <= reported["orbit_deg"]
    assert reported["effective_yaw_span_deg"] == summary["camera"]["effective_yaw_span_deg"]
    assert source.read_bytes() == original and source.stat().st_nlink == 1
    assert all((tmp_path / name).is_file() for name in (
        "layer_0_deep.png", "layer_1_cool.png", "layer_2_warm.png", "layer_3_dust.png",
        "frame_000.png", "frame_004.png", "metrics.json", "summary.json", "frame_original_flythrough.mp4",
    ))


@pytest.mark.parametrize("export", [
    stereo_export.export_stereo_sbs, stereo_export.export_anaglyph, stereo_export.export_wiggle_gif,
])
def test_stereo_protects_photo_library_samples_and_inputs(scene, tmp_path, monkeypatch, export):
    monkeypatch.setattr(stereo_export, "_render_poses", _unexpected_render)
    monkeypatch.setattr(pipeline, "_ROOT", tmp_path)
    scene = replace(scene, _sample_dir=tmp_path / "custom-sample")
    cfg = stereo_export.StereoExportConfig()
    for directory in (Path("E:/photo_out/0-深空天体"), tmp_path / "datasets/samples", scene._sample_dir):
        with pytest.raises(ValueError, match="只读|read-only"):
            export(scene, cfg, directory / "sub" / "stereo.png")
    source = scene._input_paths[0]
    with pytest.raises(ValueError, match="输入"):
        export(scene, cfg, source)
    linked = tmp_path / "stereo.png"
    linked.hardlink_to(source)
    with pytest.raises(ValueError, match="链接"):
        export(scene, cfg, linked)
    assert linked.samefile(source)


def _link(link, target):
    try:
        link.symlink_to(target, target_is_directory=target.is_dir())
    except OSError as exc:
        if getattr(exc, "winerror", None) != 1314:
            raise
        # Windows without the symlink privilege still supports NTFS junctions.
        import _winapi
        target.mkdir(exist_ok=True)
        _winapi.CreateJunction(str(target), str(link))


def test_output_rejects_final_link_before_resolving(scene, tmp_path, monkeypatch):
    linked = tmp_path / "metrics.json"
    target = tmp_path / "unrelated.json"
    _link(linked, target)
    resolve = Path.resolve

    def resolve_directory_only(path, *args, **kwargs):
        assert path != linked, "Output validation must check the link itself first"
        return resolve(path, *args, **kwargs)

    monkeypatch.setattr(Path, "resolve", resolve_directory_only)
    monkeypatch.setattr(pipeline, "_render_volume_video", _unexpected_render)
    monkeypatch.setattr(stereo_export, "_render_poses", _unexpected_render)
    with pytest.raises(ValueError, match="链接"):
        pipeline.export_scene_video(scene, pipeline.CameraExportConfig(out_dir=tmp_path))
    with pytest.raises(ValueError, match="链接"):
        stereo_export.export_anaglyph(scene, stereo_export.StereoExportConfig(), linked)
    assert linked.is_symlink() or linked.is_junction()


def test_directory_link_does_not_bypass_read_only_sample(scene, tmp_path, monkeypatch):
    sample = tmp_path / "sample"
    sample.mkdir()
    alias = tmp_path / "alias"
    _link(alias, sample)
    scene = replace(scene, _sample_dir=sample)
    monkeypatch.setattr(pipeline, "_render_volume_video", _unexpected_render)
    monkeypatch.setattr(stereo_export, "_render_poses", _unexpected_render)
    with pytest.raises(ValueError, match="read-only"):
        pipeline.export_scene_video(scene, pipeline.CameraExportConfig(out_dir=alias))
    with pytest.raises(ValueError, match="read-only"):
        stereo_export.export_anaglyph(scene, stereo_export.StereoExportConfig(), alias / "stereo.png")
    assert not list(sample.iterdir())


def test_poc_export_respects_original_photo_directory(monkeypatch, capsys):
    from scripts import render_poc_video

    monkeypatch.setattr(sys, "argv", ["render_poc_video.py", "--out", "E:/photo_out/0-深空天体"])
    monkeypatch.setattr(render_poc_video, "_prepare_scene", _unexpected_render)
    with pytest.raises(SystemExit) as error:
        render_poc_video.main()
    assert error.value.code == 2
    assert "原始照片目录只读" in capsys.readouterr().err


def test_share_transcode_does_not_follow_a_link(tmp_path):
    master = tmp_path / "master.mp4"
    master.write_bytes(b"source")
    linked = tmp_path / "share.mp4"
    _link(linked, tmp_path / "other.mp4")
    with pytest.raises(ValueError, match="link"):
        transcode_share_video(master, linked)
    assert master.read_bytes() == b"source"


def test_clean_cache_preserves_last_session_without_active_scene(tmp_path):
    root = tmp_path / "cache"
    state = ProjectState(_photo(tmp_path / "source.png"), pipeline.CameraExportConfig(out_dir=tmp_path))
    session = save_project(autosave_path(root), state)
    catalog = root / "gaia" / ("a" * 64 + ".json")
    catalog.parent.mkdir()
    catalog.write_bytes(b"[]")
    usage = cache_usage(root)
    assert usage.total_bytes == session.stat().st_size + 2
    assert usage.reproducible_bytes == 2
    assert clean_reproducible_cache(root).freed_bytes == 2
    assert not catalog.exists()
    assert load_recoverable_session(session) == state
