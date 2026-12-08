"""Shared gallery export, safe republishing and the real WebGL2 warp path."""

from dataclasses import replace
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
from queue import Empty, Queue
import shutil
import subprocess
from threading import Thread

import numpy as np
from PIL import Image
import pytest

from deepspace3d import GalleryTargetSpec, export_web_gallery
from deepspace3d.pipeline import CameraExportConfig, VolumeSceneConfig, prepare_volume_scene
from deepspace3d.web_export import WebExportConfig, export_web_bundle


DATA = {"manifest.json", "underlay.webp", "foreground.webp", "alpha.webp",
        "dust.webp", "geometry.webp", "sprites.webp", "stars.bin"}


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
    result = export_web_gallery(targets, out, config, default_id="b")
    export_web_bundle(targets[0].scene, targets[0].camera, legacy, config)
    files = [p for p in out.rglob("*") if p.is_file()]
    gallery = json.loads((out / "gallery.json").read_text("utf-8"))
    assert gallery == {"version": 1, "default": "b", "targets": [
        {"id": "a", "name": "甲 · 星系", "path": "targets/a", "accent": [.55, .78, 1]},
        {"id": "b", "name": "乙 · 星云", "path": "targets/b"},
        {"id": "c", "name": "丙 · 星云", "path": "targets/c"},
    ]}
    assert {p.name for p in out.iterdir()} == {"index.html", "viewer.js", "gallery.json", "启动本地预览.cmd", "targets"}
    assert result["file_count"] == len(files) == 28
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
    for token in ('getContext("webgl2"', "drawArraysInstanced", "warpProg", '"warpTo"'):
        assert token in source
    assert "https://" not in source
    if node := shutil.which("node"):
        subprocess.run([node, "--check", str(viewer)], check=True, capture_output=True, text=True)


def test_gallery_rejects_unsafe_destinations(targets, tmp_path):
    out = tmp_path / "gallery"
    for specs, kwargs in (([], {}), ([targets[0], targets[0]], {}), (targets, {"default_id": "missing"}),
                          ([targets[0], replace(targets[1], id="A")], {}),
                          ([replace(targets[0], id="../outside")], {}),
                          ([replace(targets[0], id="con")], {}),
                          ([replace(targets[0], accent=(0, 1, float("nan")))], {})):
        with pytest.raises(ValueError):
            export_web_gallery(specs, out, **kwargs)
        assert not out.exists()
    for folder in (Path(__file__).resolve().parents[1] / "datasets" / "samples",
                   Path("E:/photo_out/0-深空天体")):
        with pytest.raises(ValueError, match="只读|read-only"):
            export_web_gallery(targets, folder / "warp-gallery-forbidden")
    out.mkdir()
    asset = out / "viewer.js"
    asset.write_bytes(b"protected input")
    protected = replace(targets[1], scene=replace(targets[1].scene, _input_paths=(asset,)))
    with pytest.raises(ValueError, match="原始素材"):
        export_web_gallery([targets[0], protected], out)
    assert list(out.iterdir()) == [asset] and asset.read_bytes() == b"protected input"


def test_gallery_refuses_directory_links(targets, tmp_path):
    out = tmp_path / "gallery"
    out.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    try:
        (out / "targets").symlink_to(outside, target_is_directory=True)
    except OSError as exc:
        if os.name != "nt":
            pytest.skip(f"Cannot create symlinks in this environment: {exc}")
        subprocess.run(["cmd.exe", "/c", "mklink", "/J", str(out / "targets"), str(outside)],
                       check=True, capture_output=True)
    with pytest.raises(ValueError, match="链接"):
        export_web_gallery(targets, out)
    assert not list(outside.iterdir())


def test_gallery_rolls_back_publication(targets, tmp_path, monkeypatch):
    out = tmp_path / "gallery"
    cfg = WebExportConfig(80)
    export_web_gallery(targets[:2], out, cfg)
    before = {p.relative_to(out): p.read_bytes() for p in out.rglob("*") if p.is_file()}
    original = Path.replace

    def replace_path(self, destination):
        if self.name == "gallery.json" and destination == out / "gallery.json":
            raise OSError("publication interrupted")
        return original(self, destination)

    monkeypatch.setattr(Path, "replace", replace_path)
    with pytest.raises(OSError, match="interrupted"):
        export_web_gallery(targets, out, replace(cfg, webp_quality=60), default_id="c")
    assert {p.relative_to(out): p.read_bytes() for p in out.rglob("*") if p.is_file()} == before
    assert not (out / "targets/c").exists()
    assert not (out / ".web-export-in-progress").exists()


PROBE = """
<style>#sky { width: 360px; height: 240px }</style>
<script>
const get = id => document.getElementById(id);
const realFetch = fetch.bind(window);
const send = data => realFetch('/result', {method:'POST',body:JSON.stringify(data)});
const errors = [];
addEventListener('error', e => errors.push(e.message));
addEventListener('unhandledrejection', e => errors.push(String(e.reason)));
console.error = (...args) => errors.push(args.join(' '));
const proto = WebGL2RenderingContext.prototype;
const live = {Texture:0, Buffer:0, VertexArray:0, Sync:0, Program:0, Framebuffer:0};
for (const type of Object.keys(live)) {
    const create = type === 'Sync' ? 'fenceSync' : 'create'+type;
    const make = proto[create], remove = proto['delete'+type];
    proto[create] = function(...args) {
        const result = make.apply(this,args);
        if (result) live[type]++;
        return result;
    };
    proto['delete'+type] = function(handle) {
        if (handle) live[type]--;
        return remove.call(this,handle);
    };
}
let release, reject = true, aborted = false;
window.fetch = async (url, options) => {
    const path = String(url);
    if (path.endsWith('/a/geometry.webp')) await new Promise(done => {release=done;});
    if (path.endsWith('/c/geometry.webp') && reject) {
        await new Promise((_, fail) => options.signal.addEventListener('abort', () => {
            aborted = true;
            fail(options.signal.reason);
        }, {once:true}));
    }
    if (path.endsWith('/c/dust.webp') && reject) throw Error('network offline');
    return realFetch(url, options);
};
let pixels, needles = 0, geometry = null;
const drawInstanced = proto.drawArraysInstanced, draw = proto.drawArrays, upload = proto.texImage2D;
proto.texImage2D = function(...args) {
    upload.apply(this,args);
    if (!geometry && args.length === 6 && this.getParameter(this.ACTIVE_TEXTURE) === this.TEXTURE0) {
        const tex = this.getParameter(this.TEXTURE_BINDING_2D);
        const previous = this.getParameter(this.FRAMEBUFFER_BINDING);
        const fb = this.createFramebuffer();
        this.bindFramebuffer(this.FRAMEBUFFER,fb);
        this.framebufferTexture2D(this.FRAMEBUFFER,this.COLOR_ATTACHMENT0,this.TEXTURE_2D,tex,0);
        const data = new Uint8Array(args[5].width * args[5].height * 4);
        this.readPixels(0,0,args[5].width,args[5].height,this.RGBA,this.UNSIGNED_BYTE,data);
        geometry = Array.from(data).filter((_,i) => i%4===0).reduce((a,b) => a+b,0);
        this.bindFramebuffer(this.FRAMEBUFFER,previous);
        this.deleteFramebuffer(fb);
    }
};
proto.drawArraysInstanced = function(...args) {
    drawInstanced.apply(this,args);
    if (args[3] === 2400 && document.body.dataset.warp === 'sprint') needles++;
};
proto.drawArrays = function(...args) {
    draw.apply(this,args);
    const code = this.getError();
    if (code) errors.push('WebGL '+code);
    if (!pixels && needles >= 5) {
        const data = new Uint8Array(360*240*4);
        this.readPixels(0,0,360,240,this.RGBA,this.UNSIGNED_BYTE,data);
        let dark = 0, blue = 0;
        for (let i=0; i<data.length; i+=4) {
            dark += data[i+2] < 8;
            blue += data[i+2] > 42 && data[i+2] > data[i]+8;
        }
        pixels = {dark,blue};
    }
};
const phase = () => document.body.dataset.warp;
const current = () => document.querySelector('#destinations [aria-current="true"]')?.textContent;
const snapshot = () => JSON.stringify(live);
const delay = ms => new Promise(done => setTimeout(done,ms));
async function until(condition) {
    const end = performance.now()+11000;
    while (!condition()) {
        if (performance.now() >= end) throw Error('Timed out '+JSON.stringify([phase(),current(),errors,live]));
        await delay(20);
    }
}
addEventListener('DOMContentLoaded', async () => {
    try {
        await until(() => current()?.startsWith('乙') && geometry !== null);
        const baseline = snapshot();
        get('destinations').firstElementChild.click();
        await until(() => phase() === 'sprint' && release);
        postMessage({type:'warpTo',target:'c'},'*');
        await delay(1850);
        const extended = phase() === 'sprint' && current().startsWith('乙');
        release();
        await until(() => !phase() && current()?.startsWith('甲'));
        const swapped = snapshot() === baseline;
        postMessage({type:'warpTo',target:'missing'},'*');
        await delay(150);
        const ignoresInvalid = !phase() && current().startsWith('甲');
        postMessage({type:'warpTo',target:'c'},'*');
        await until(() => get('notice').textContent.includes('请重试') && !phase());
        const recovered = aborted && !get('notice').hidden && current().startsWith('甲') && snapshot() === baseline;
        reject = false;
        postMessage({type:'warpTo',target:'c'},'*');
        await until(() => !phase() && current()?.startsWith('丙'));
        await send({extended,swapped,recovered,ignoresInvalid,stable:snapshot()===baseline,pixels,errors,geometry});
    } catch (error) { await send({error:error.message,errors}); }
});
</script>
"""


def test_chromium_warp_query_click_message_upload_and_recovery(targets, tmp_path):
    browser = next((str(path) for path in (
        Path("C:/Program Files/Google/Chrome/Application/chrome.exe"),
        Path("C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe"),
    ) if path.is_file()), shutil.which("chromium") or shutil.which("google-chrome"))
    if not browser:
        pytest.skip("Chrome or Edge is unavailable")
    out = tmp_path / "gallery"
    export_web_gallery(targets, out, WebExportConfig(include_auto_tour=False))
    with Image.open(out / "targets/b/geometry.webp") as texture:
        geometry_sum = int(np.asarray(texture)[:,:,0].sum())
    page = (out / "index.html").read_text("utf-8").replace("</head>", PROBE + "</head>").encode("utf-8")
    results = Queue()

    class Handler(SimpleHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            if self.path != "/?target=b":
                return super().do_GET()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(page)

        def do_POST(self):
            results.put(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            self.send_response(204)
            self.end_headers()

    with ThreadingHTTPServer(("127.0.0.1", 0), partial(Handler, directory=str(out))) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        args = [browser, "--headless", "--no-first-run", "--disable-sync", "--disable-background-networking",
                "--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--window-size=480,640",
                "--force-device-scale-factor=1", f"--user-data-dir={tmp_path / 'browser'}",
                f"http://127.0.0.1:{server.server_port}/?target=b"]
        with subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) as process:
            try:
                result = results.get(timeout=45)
            except Empty:
                pytest.fail(f"Browser did not finish the WebGL2 probe (exit code {process.poll()})")
            finally:
                process.terminate()
                server.shutdown()
                thread.join()
    assert "error" not in result and not result["errors"], result
    assert result["extended"] and result["swapped"] and result["stable"], result
    assert result["recovered"] and result["ignoresInvalid"], result
    assert result["pixels"]["dark"] > 360*240*.50 and result["pixels"]["blue"] > 25, result
    assert result["geometry"] == geometry_sum
