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
const requestPhases = [], uploadPhases = [];
window.fetch = async (url, options) => {
    const path = String(url);
    if (path.includes('/c/') && !reject) requestPhases.push(document.body.dataset.warp);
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
let hitch = 0, clockOffset = 0, chargeAfterHitch, visibleSprint = false;
const optics = {idleFrames:0, idleExact:true};
const tints = {synced:true, charge:{}, brake:{}, reveal:{}};
let beamTint;
const raf = requestAnimationFrame.bind(window);
window.requestAnimationFrame = callback => raf(now => {
    if (hitch && --hitch === 0) clockOffset += 2500;
    callback(now + clockOffset);
});
const drawInstanced = proto.drawArraysInstanced, draw = proto.drawArrays, upload = proto.texImage2D;
proto.texImage2D = function(...args) {
    upload.apply(this,args);
    if (args.length === 6 && phase()) uploadPhases.push(phase());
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
    if (args[3] === 2400 && phase()) {
        if (phase() === 'sprint') needles++;
        beamTint = readTint(this,this.getParameter(this.CURRENT_PROGRAM));
    }
};
function readTint(gl, program) {
    return Array.from(gl.getUniform(program,gl.getUniformLocation(program,'warpTint')));
}
function changedPixels(gl, args, optical, current, withoutEffect) {
    const read = () => {
        const data = new Uint8Array(120*80*4);
        gl.readPixels(120,80,120,80,gl.RGBA,gl.UNSIGNED_BYTE,data);
        return data;
    };
    const lit = read();
    gl.uniform4fv(optical,withoutEffect);
    draw.apply(gl,args);
    const reference = read();
    gl.uniform4fv(optical,current);
    draw.apply(gl,args);
    let changed = 0;
    for (let i=0; i<lit.length; i+=4) {
        changed += Math.max(Math.abs(lit[i]-reference[i]), Math.abs(lit[i+1]-reference[i+1]),
                            Math.abs(lit[i+2]-reference[i+2])) > 2;
    }
    return changed;
}
proto.drawArrays = function(...args) {
    draw.apply(this,args);
    const code = this.getError();
    if (code) errors.push('WebGL '+code);
    const program = this.getParameter(this.CURRENT_PROGRAM);
    const flight = this.getUniform(program,this.getUniformLocation(program,'flight'));
    const optical = this.getUniformLocation(program,'warpOptical');
    const [blur, dispersion, flash, skyCut] = this.getUniform(program,optical);
    if (phase()) {
        const tint = readTint(this,program), target = current()[0];
        if (beamTint) tints.synced &&= tint.every((value,i) => value === beamTint[i]);
        if (phase() === 'charge') tints.charge[target] = tint;
        if (phase() === 'brake') tints.brake[target] ??= tint;
        if (phase() === 'sprint' && flight[0] === 0 && flash === 0) tints.cruise ??= tint;
        if (phase() === 'sprint' && flight[0] > 0.50) tints.reveal[target] = tint;
    }
    beamTint = null;
    if (!phase()) {
        optics.idleFrames++;
        optics.idleExact &&= blur === 0 && dispersion === 0 && flash === 0 && skyCut === 0;
    } else if (phase() === 'charge' && blur > 0.5 && flash > 0.12 && flight[0] > 0) {
        optics.charge = [blur,dispersion,flash,skyCut];
        optics.chargeChanges ??= changedPixels(this,args,optical,optics.charge,[0,0,flash,skyCut]);
    } else if (phase() === 'sprint') {
        if (!optics.ignition && flash > 0.4 && flight[0] === 0) {
            const readCenter = () => {
                const pixel = new Uint8Array(4);
                this.readPixels(180,120,1,1,this.RGBA,this.UNSIGNED_BYTE,pixel);
                return Array.from(pixel);
            };
            const lit = readCenter();
            this.uniform4f(optical,blur,dispersion,0,skyCut);
            draw.apply(this,args);
            const unlit = readCenter();
            this.uniform4f(optical,blur,dispersion,flash,skyCut);
            draw.apply(this,args);
            optics.ignition = {optical:[blur,dispersion,flash,skyCut],lit,unlit};
        }
        if (flight[0] === 0 && flash === 0 && !blur && !dispersion && !skyCut) optics.cruise = true;
        if (flight[0] > 0.5) optics.reveal = [blur,dispersion,flash,skyCut];
    } else if (phase() === 'brake') {
        if (blur > 0.5 && flash > 0.12) {
            optics.arrival = [blur,dispersion,flash,skyCut];
            optics.arrivalChanges ??= changedPixels(this,args,optical,optics.arrival,[0,0,flash,skyCut]);
            optics.cutChanges ??= changedPixels(this,args,optical,optics.arrival,[blur,dispersion,flash,0]);
        }
        if (blur === 0 && dispersion === 0 && flash === 0 && skyCut > 0) optics.focusing = true;
        if (blur === 0 && dispersion === 0 && flash === 0 && skyCut === 0) optics.settled = true;
    }
    if (clockOffset && !chargeAfterHitch) chargeAfterHitch = {phase:phase(),alpha:flight[0]};
    if (phase() === 'sprint' && current()?.startsWith('丙') && flight[0] > 0.5) visibleSprint = true;
    if (!pixels && needles >= 5 && phase() === 'sprint' && flight[2] === 1) {
        const data = new Uint8Array(360*240*4);
        this.readPixels(0,0,360,240,this.RGBA,this.UNSIGNED_BYTE,data);
        let dark = 0, blue = 0;
        for (let i=0; i<data.length; i+=4) {
            dark += data[i+2] < 32;
            blue += data[i+2] > 64 && data[i+2] > data[i]+8;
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
function projectedRadii() {
    // Read the actual production vertex shader's head and tail positions before the wrap.
    const gl = document.createElement('canvas').getContext('webgl2');
    const vs = gl.createShader(gl.VERTEX_SHADER), fs = gl.createShader(gl.FRAGMENT_SHADER);
    gl.shaderSource(vs,header+warpVS);
    gl.shaderSource(fs,header+'out vec4 color; void main() { color = vec4(0); }');
    for (const shader of [vs,fs]) {
        gl.compileShader(shader);
        if (!gl.getShaderParameter(shader,gl.COMPILE_STATUS)) throw Error(gl.getShaderInfoLog(shader));
    }
    const program = gl.createProgram();
    gl.attachShader(program,vs);
    gl.attachShader(program,fs);
    gl.transformFeedbackVaryings(program,['gl_Position'],gl.INTERLEAVED_ATTRIBS);
    gl.linkProgram(program);
    if (!gl.getProgramParameter(program,gl.LINK_STATUS)) throw Error(gl.getProgramInfoLog(program));
    gl.useProgram(program);
    gl.vertexAttrib3f(0,1.5,0,5);
    gl.vertexAttrib1f(1,0.5);
    for (const [key,value] of Object.entries({warpIntensity:1,corridorLength:25})) {
        gl.uniform1f(gl.getUniformLocation(program,key),value);
    }
    gl.uniform2f(gl.getUniformLocation(program,'viewport'),720,720);
    gl.uniform2f(gl.getUniformLocation(program,'flightLens'),1,1);
    const buffer = gl.createBuffer(), data = new Float32Array(8);
    gl.bindBuffer(gl.TRANSFORM_FEEDBACK_BUFFER,buffer);
    gl.bufferData(gl.TRANSFORM_FEEDBACK_BUFFER,data.byteLength,gl.DYNAMIC_READ);
    gl.bindBufferBase(gl.TRANSFORM_FEEDBACK_BUFFER,0,buffer);
    gl.enable(gl.RASTERIZER_DISCARD);
    const radii = [0,4,8].map(distance => {
        gl.uniform1f(gl.getUniformLocation(program,'warpDistance'),distance);
        gl.beginTransformFeedback(gl.POINTS);
        draw.call(gl,gl.POINTS,0,2);
        gl.endTransformFeedback();
        gl.getBufferSubData(gl.TRANSFORM_FEEDBACK_BUFFER,0,data);
        return [Math.hypot(data[0],data[1]),Math.hypot(data[4],data[5])];
    });
    if (gl.getError()) throw Error('Warp vertex transform feedback failed');
    return radii;
}
addEventListener('DOMContentLoaded', async () => {
    try {
        await until(() => current()?.startsWith('乙') && geometry !== null);
        const baseline = snapshot();
        hitch = 2;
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
        await send({extended,swapped,recovered,ignoresInvalid,stable:snapshot()===baseline,pixels,errors,geometry,
                    chargeAfterHitch,visibleSprint,requestPhases,uploadPhases,optics,tints,radii:projectedRadii()});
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
    # Model a brighter blue nebula and a dimmer rose nebula using the same test geometry.
    for target, scale in (("b", (.77, 1.40, 2.15)), ("c", (1.25, .84, 1.20))):
        underlay = out / "targets" / target / "underlay.webp"
        with Image.open(underlay) as texture:
            rgb = np.asarray(texture.convert("RGB")) * scale
        Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8)).save(underlay, lossless=True)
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
    # At full intensity, preserve dim gaps between the brighter blue beams and their glow.
    assert result["pixels"]["dark"] > 360*240*.35 and result["pixels"]["blue"] > 25, result
    assert result["geometry"] == geometry_sum
    assert result["chargeAfterHitch"]["phase"] == "charge" and result["chargeAfterHitch"]["alpha"] > 0.5
    assert result["visibleSprint"], result
    assert set(result["requestPhases"]) == {"charge"}, result
    assert set(result["uploadPhases"]) == {"sprint"}, result
    optics = result["optics"]
    assert optics["idleFrames"] >= 3 and optics["idleExact"], optics
    blur, dispersion, flash, sky_cut = optics["charge"]
    assert blur > .5 and dispersion == pytest.approx(.85 * blur) and .12 < flash <= .441 and sky_cut > .4, optics
    ignition = optics["ignition"]
    assert ignition["optical"] == pytest.approx([0, 0, .44, 0]), optics
    lit, unlit = ignition["lit"], ignition["unlit"]
    assert unlit[2] + 50 < lit[2] < 250 and lit[0] < lit[1] < lit[2], optics
    assert optics["cruise"], optics
    blur, dispersion, flash, sky_cut = optics["reveal"]
    assert blur > .5 and dispersion == pytest.approx(.65 / .72 * blur) and flash == 0 and sky_cut == 1, optics
    blur, dispersion, flash, sky_cut = optics["arrival"]
    assert blur > .5 and dispersion == pytest.approx(.75 * blur) and .12 < flash <= .16 and sky_cut >= .95, optics
    assert optics["chargeChanges"] > 10 and optics["arrivalChanges"] > 10 and optics["cutChanges"] > 10, optics
    assert optics["focusing"] and optics["settled"], optics
    tints = result["tints"]
    source, accent = tints["charge"]["乙"], tints["charge"]["甲"]
    rose = tints["brake"]["丙"]
    assert tints["synced"]
    for rgb_gain in (source, accent, rose):
        assert len(rgb_gain) == 4 and all(0 <= channel <= 1 for channel in rgb_gain[:3])
        assert .30 <= rgb_gain[3] <= 1.30 + 1e-6
    assert source[2] > source[0] and rose[0] > rose[2] > rose[1]
    assert source[3] > rose[3]
    assert accent[:3] == pytest.approx([.55, .78, 1])
    assert tints["brake"]["甲"] == pytest.approx(accent)
    assert tints["cruise"][0] < source[0] and tints["cruise"][3] == pytest.approx(source[3])
    assert tints["reveal"]["丙"] == pytest.approx(rose)
    tails, heads = zip(*result["radii"])
    assert all(tail < head for tail, head in zip(tails, heads))
    assert 0 < heads[0] < heads[1] < heads[2] < 1
    assert 0 < tails[0] < tails[1] < tails[2] < 1
