"""Shared gallery export and safe republishing."""

from dataclasses import replace
import json
import os
from pathlib import Path
import shutil
import subprocess

import numpy as np
from PIL import Image
import pytest

from deepskycraft import GalleryTargetSpec, export_web_gallery
from deepskycraft.pipeline import CameraExportConfig, VolumeSceneConfig, prepare_volume_scene
from deepskycraft.web_export import WebExportConfig, export_web_bundle


DATA = {"manifest.json", "underlay.webp", "foreground.webp", "alpha.webp",
        "dust.webp", "geometry.webp", "sprites.webp", "stars.bin"}


def publish_gallery(*args, **kwargs):
    return export_web_gallery(*args, **kwargs, sky_allow_network=False)


@pytest.fixture(scope="module")
def targets(tmp_path_factory):
    photo = tmp_path_factory.mktemp("warp-source") / "cloud.png"
    y, x = np.mgrid[:72, :104]
    cloud = .3 * np.exp(-((x - 52)**2 + (y - 36)**2) / 450)
    image = np.stack((.04 + cloud, .05 + cloud * .7, .08 + cloud * .4), axis=-1)
    for sx, sy in [(23, 44), (61, 28), (88, 59)]:
        image += .6 * np.exp(-((x - sx)**2 + (y - sy)**2) / 3)[..., None]
    Image.fromarray((image * 255).astype(np.uint8)).save(photo)
    scene = prepare_volume_scene(VolumeSceneConfig(photo, use_gaia=False))
    # Ensure the fourth channel is zero while the other geometry channels contain data.
    scene = replace(scene, volume=replace(scene.volume, front_thickness=np.full_like(scene.volume.front_thickness, .12)))
    camera = CameraExportConfig(duration_sec=2)
    return [
        GalleryTargetSpec("a", "甲 · 星系", scene, camera, (.55, .78, 1)),
        GalleryTargetSpec("b", "乙 · 星云", scene, camera),
        GalleryTargetSpec("c", "丙 · 星云", scene, camera),
    ]


def test_shared_bundle_and_legacy_geometry(targets, tmp_path):
    out = tmp_path / "gallery"
    legacy = tmp_path / "legacy"
    config = WebExportConfig(80, 90, False)
    result = publish_gallery(targets, out, config, default_id="b")
    export_web_bundle(targets[0].scene, targets[0].camera, legacy, config)
    files = [p for p in out.rglob("*") if p.is_file()]
    gallery = json.loads((out / "gallery.json").read_text("utf-8"))
    assert (gallery["version"], gallery["default"], gallery["sky"]) == (1, "b", "sky")
    for spec, target in zip(targets, gallery["targets"], strict=True):
        assert (target["id"], target["name"], target["path"]) == (spec.id, spec.name, f"targets/{spec.id}")
        assert target["wcs_solver"] is None and "coords_label" not in target
        assert target["fov_deg"][1] == 10
        assert target["sky_to_image"] == [[-1, 0], [0, 1]]
    assert gallery["targets"][0]["accent"] == [.55, .78, 1]
    assert len({target["ra_deg"] for target in gallery["targets"]}) == len(targets)
    assert {p.name for p in out.iterdir()} == {
        "index.html", "viewer.js", "gallery.json", "启动本地预览.cmd", "targets", "sky"}
    assert {p.name for p in (out / "sky").iterdir()} == {"sky_stars.bin", "constellations.json", "milky_way.webp"}
    assert result["file_count"] == len(files) == 31
    assert result["sky"]["total_bytes"] == sum(p.stat().st_size for p in (out / "sky").iterdir())
    assert result["total_bytes"] == sum(p.stat().st_size for p in files)
    for target in targets:
        folder = out / "targets" / target.id
        assert {p.name for p in folder.iterdir()} == DATA
        assert result["target_bytes"][target.id] == sum(p.stat().st_size for p in folder.iterdir())
        manifest = json.loads((folder / "manifest.json").read_text("utf-8"))
        assert manifest == json.loads((legacy / "scene.json").read_text("utf-8"))
        for webp, png in (("geometry.webp", "geometry.png"), ("dust.webp", "dust.png"),
                          ("alpha.webp", "foreground_alpha.png")):
            with Image.open(folder / webp) as image, Image.open(legacy / png) as original:
                assert max(image.size) == 80
                np.testing.assert_array_equal(image.convert(original.mode), original)
    launcher = (out / "启动本地预览.cmd").read_bytes()
    assert b"\r\n" in launcher and b"'-m', 'http.server', '0'" in launcher and b"webbrowser.open" in launcher
    viewer = out / "viewer.js"
    source = viewer.read_text("utf-8")
    for token in ('getContext("webgl2"', "drawArraysInstanced", "milkyWayProg", '"warpTo"'):
        assert token in source
    assert "https://" not in source
    if node := shutil.which("node"):
        subprocess.run([node, "--check", str(viewer)], check=True, capture_output=True, text=True)


def test_refuse_mixing_package_types_without_changing_the_first_export(targets, tmp_path):
    gallery = tmp_path / "gallery"
    single = tmp_path / "single"
    publish_gallery(targets[:1], gallery)
    scene, camera = targets[0].scene, targets[0].camera
    export_web_bundle(scene, camera, single)

    def snapshot():
        return {p.relative_to(tmp_path): p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}

    before = snapshot()
    with pytest.raises(ValueError, match="gallery.json"):
        export_web_bundle(scene, camera, gallery)
    with pytest.raises(ValueError, match="scene.json"):
        publish_gallery(targets, single)
    with pytest.raises(ValueError, match="manifest.json"):
        export_web_bundle(scene, camera, gallery / "targets/a")
    assert snapshot() == before
    assert not list(tmp_path.rglob(".web-export-in-progress"))


def test_gallery_rejects_unsafe_destinations(targets, tmp_path):
    out = tmp_path / "gallery"
    for specs, kwargs in (([], {}), ([targets[0], targets[0]], {}), (targets, {"default_id": "missing"}),
                          ([targets[0], replace(targets[1], id="A")], {}),
                          ([replace(targets[0], id="../outside")], {}),
                          ([replace(targets[0], id="con")], {}),
                          ([replace(targets[0], accent=(0, 1, float("nan")))], {})):
        with pytest.raises(ValueError):
            publish_gallery(specs, out, **kwargs)
        assert not out.exists()
    for folder in (Path(__file__).resolve().parents[1] / "datasets" / "samples",
                   Path("E:/photo_out/0-深空天体")):
        with pytest.raises(ValueError, match="只读|read-only"):
            publish_gallery(targets, folder / "warp-gallery-forbidden")
    out.mkdir()
    asset = out / "viewer.js"
    asset.write_bytes(b"protected input")
    protected = replace(targets[1], scene=replace(targets[1].scene, _input_paths=(asset,)))
    with pytest.raises(ValueError, match="原始素材"):
        publish_gallery([targets[0], protected], out)
    assert list(out.iterdir()) == [asset] and asset.read_bytes() == b"protected input"


@pytest.mark.parametrize("name", ["targets", "sky"])
def test_gallery_refuses_directory_links(targets, tmp_path, name):
    out = tmp_path / "gallery"
    out.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    try:
        (out / name).symlink_to(outside, target_is_directory=True)
    except OSError as exc:
        if os.name != "nt":
            pytest.skip(f"Cannot create symlinks in this environment: {exc}")
        subprocess.run(["cmd.exe", "/c", "mklink", "/J", str(out / name), str(outside)],
                       check=True, capture_output=True)
    with pytest.raises(ValueError, match="链接"):
        publish_gallery(targets, out)
    assert not list(outside.iterdir())


def test_gallery_rolls_back_publication(targets, tmp_path, monkeypatch):
    out = tmp_path / "gallery"
    cfg = WebExportConfig(80)
    publish_gallery(targets[:2], out, cfg)
    before = {p.relative_to(out): p.read_bytes() for p in out.rglob("*") if p.is_file()}
    original = Path.replace

    def replace_path(self, destination):
        if self.name == "gallery.json" and destination == out / "gallery.json":
            raise OSError("publication interrupted")
        return original(self, destination)

    monkeypatch.setattr(Path, "replace", replace_path)
    with pytest.raises(OSError, match="interrupted"):
        publish_gallery(targets, out, replace(cfg, webp_quality=60), default_id="c")
    assert {p.relative_to(out): p.read_bytes() for p in out.rglob("*") if p.is_file()} == before
    assert not (out / "targets/c").exists()
    assert not (out / ".web-export-in-progress").exists()
