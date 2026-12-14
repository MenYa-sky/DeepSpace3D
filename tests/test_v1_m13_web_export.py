"""Offline bundle contract, browser rendering and workbench export round trip."""

from dataclasses import replace
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from queue import Empty, Queue
import re
import shutil
import sys
from threading import Thread
import time

import numpy as np
from PIL import Image
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from deepskycraft.pipeline import CameraExportConfig, VolumeSceneConfig, prepare_volume_scene
from deepskycraft.presets import PostProcessConfig, apply_post_process
from deepskycraft.web_export import WebExportConfig, export_web_bundle
from web_browser import headless_browser

FILES = {"scene.json", "index.html", "viewer.js", "stars.bin", "underlay.webp", "foreground.webp",
         "foreground_alpha.png", "dust.png", "geometry.png", "sprites.webp", "EMBED_README.txt"}


@pytest.fixture(scope="module")
def scene(tmp_path_factory):
    path = tmp_path_factory.mktemp("source") / "星云.png"
    y, x = np.mgrid[:128, :192]
    ridge = 0.3 * np.exp(-((0.4*x + 16 - y) / 10)**2)
    sky = np.stack((.07+x/600+ridge, .12+y/500+ridge/2, .16+ridge), axis=-1)
    for cx, cy in [(64, 50), (114, 72), (40, 85)]:
        sky += .45*np.exp(-((x-cx)**2 + (y-cy)**2)/6)[..., None]
    Image.fromarray(np.rint(255*sky).astype(np.uint8)).save(path)
    return prepare_volume_scene(VolumeSceneConfig(path, use_gaia=False))


def test_assets_reconstruct_geometry_photometry_and_stars(scene, tmp_path):
    camera = CameraExportConfig(post_process=PostProcessConfig(1.23, .93, .8, temperature=-.4))
    # A constant fourth plane exercises PNG's fully transparent RGBA texels.
    volume = replace(scene.volume, front_thickness=np.full_like(scene.volume.front_thickness, .123))
    scene = replace(scene, volume=volume)
    result = export_web_bundle(scene, camera, tmp_path)
    assert set(p.name for p in tmp_path.iterdir()) == FILES
    assert result["file_count"] == len(FILES)
    assert result["total_bytes"] == sum(p.stat().st_size for p in tmp_path.iterdir())
    assert all(p.stat().st_size > 0 for p in tmp_path.iterdir())
    assert Path(result["index_html"]) == tmp_path / "index.html"
    assert Path(result["bundle_dir"]) == tmp_path
    data = json.loads((tmp_path / "scene.json").read_text("utf-8"))
    assert data["sample_name"] == scene.sample_name and data["aspect"] == scene.aspect
    for k in ("fov_y_deg", "bounds_min", "bounds_max"):
        np.testing.assert_allclose(data[k], getattr(volume, k))
    assert data["home_z"] == pytest.approx(1/np.tan(np.deg2rad(data["fov_y_deg"]/2)))
    assert data["overscan"] > 0
    assert data["post_process"] == dict(exposure=1.23, contrast=.93, saturation=.8, temperature=-.4,
                                        closeup_sharpen=0.0, micro_filament=0.0, dof_strength=0.0)
    assert data["focus_xy"] == list(scene.auto_focus_xy) and not data["moving_focus"]
    poses = np.array(data["tour_poses"])
    assert 2 < len(poses) <= 121 and poses[0, 0] == 0 and poses[-1, 0] == 1
    assert np.all(np.diff(poses[:, 0]) > 0) and np.ptp(poses[:, 3]) > 0
    np.testing.assert_allclose(poses[0, 1:], poses[-1, 1:])
    assert [len(data["slice_profiles"][k]) for k in ("desktop", "mobile")] == [18, 12]
    pixels = np.asarray(Image.open(tmp_path / "geometry.png"))
    for i, name in enumerate(("main_depth", "main_thickness", "front_depth", "front_thickness")):
        plane = getattr(volume, name)
        bounds = data["geometry_ranges"][name]
        lo, hi = bounds["min"], bounds["max"]
        assert (lo, hi) == (float(plane.min()), float(plane.max()))
        restored = lo + pixels[..., i].astype(float)*(hi-lo)/255
        np.testing.assert_allclose(restored, plane, rtol=0, atol=(hi-lo)/510 + 1e-7)
    stars = np.fromfile(tmp_path / "stars.bin", dtype="<f4")
    sprites, points = (data["stars_layout"][k] for k in ("sprites", "points"))
    n = scene.sprite_count
    assert n > 0 and result["sprite_count"] == n
    assert sprites == dict(byte_offset=0, count=n, stride_bytes=32)
    assert points == dict(byte_offset=n*32, count=scene.stars.count-n, stride_bytes=28)
    assert result["point_star_count"] == points["count"]
    assert stars.nbytes == n*32 + points["count"]*28
    np.testing.assert_array_equal(stars[:n*8].reshape(-1, 8), np.column_stack((
        scene.sprites.positions, scene.sprites.half_sizes, scene.sprites.uv_rects)))
    mask = np.ones(scene.stars.count, bool)
    mask[scene.sprites.star_indices] = False
    np.testing.assert_array_equal(stars[n*8:].reshape(-1, 7), np.column_stack((
        scene.stars.positions[mask], scene.stars.radii[mask], scene.stars.colors[mask]*scene.stars.intensities[mask,None])))
    index, viewer, readme = ((tmp_path / k).read_text("utf-8") for k in ("index.html", "viewer.js", "EMBED_README.txt"))
    assert 'src="viewer.js"' in index and 'getContext("webgl2"' in viewer
    assert all("DeepSkyCraft" in text for text in (index, viewer, readme))
    assert "#version 300 es" in viewer and not re.search(r"(?:https?:)?//[\w.-]+\.[a-z]+", index+viewer)
    assert "<iframe" in readme and "python -m http.server" in readme


@pytest.mark.parametrize("tour", [True, False])
def test_multi_focus_metadata(scene, tmp_path, tour):
    camera = CameraExportConfig(camera_mode="multi_focus", focus_points=((-0.5, 0.2), (0.4, -0.3)),
                                post_process=PostProcessConfig(dof_strength=0.63))
    export_web_bundle(scene, camera, tmp_path, WebExportConfig(include_auto_tour=tour))
    data = json.loads((tmp_path / "scene.json").read_text("utf-8"))
    assert data["post_process"]["dof_strength"] == 0.63
    assert data["moving_focus"] and data["focus_xy"] == [-0.5, 0.2]
    assert bool(data["tour_poses"]) == tour
    if tour:
        assert np.ptp(np.asarray(data["tour_poses"])[:, 4]) > 0.1


def test_retry_without_sprites_or_tour(scene, tmp_path):
    export_web_bundle(scene, CameraExportConfig(), tmp_path)
    previous = (tmp_path / "scene.json").read_bytes()
    def fail(done, total, stage):
        if done == 5:
            raise RuntimeError("编码中断")
    with pytest.raises(RuntimeError, match="编码中断"):
        export_web_bundle(scene, CameraExportConfig(), tmp_path, on_progress=fail)
    assert (tmp_path / "scene.json").read_bytes() == previous
    assert set(p.name for p in tmp_path.iterdir()) == FILES
    plain = replace(scene, sprites=None)
    export_web_bundle(plain, CameraExportConfig(), tmp_path, WebExportConfig(60, 80, False))
    data = json.loads((tmp_path / "scene.json").read_text("utf-8"))
    assert data["tour_poses"] == []
    assert Image.open(tmp_path / "geometry.png").size == (60, 40)
    assert data["stars_layout"]["points"]["count"] == scene.stars.count
    points = np.fromfile(tmp_path / "stars.bin", "<f4").reshape(-1,7)
    np.testing.assert_array_equal(points[:,:3], scene.stars.positions)


@pytest.fixture(scope="module")
def r5_scene(scene):
    return prepare_volume_scene(VolumeSceneConfig(scene._input_paths[0], engine="volume_r5", use_gaia=False,
                                                  grid_long_edge=48, depth_slices=16, volume_mode="field"))


def test_protected_output_and_volume_engine(scene, r5_scene, tmp_path):
    for path in (ROOT / "datasets/samples/m13-protected", Path("E:/photo_out/0-深空天体/m13-protected")):
        with pytest.raises(ValueError, match="只读|read-only"):
            export_web_bundle(scene, CameraExportConfig(), path)
        assert not path.exists()
    with pytest.raises(ValueError, match="切换到“高清云层”"):
        export_web_bundle(r5_scene, CameraExportConfig(), tmp_path / "r5")
    assert not (tmp_path / "r5").exists()


def test_workbench_background_export(scene, r5_scene, tmp_path, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from deepskycraft.ui.workbench import DeepSkyCraftWorkbench

    app = QApplication.instance() or QApplication([])
    window = DeepSkyCraftWorkbench(cache_root=tmp_path / "cache")
    try:
        button = window.web_export_button
        assert button.text() == "导出网页 3D 互动包" and not button.isEnabled()
        window._source_loaded(scene._input_paths[0], scene.reference_preview)
        window.engine.setCurrentIndex(window.engine.findData("volume_r5"))
        window._scene_built(window._scene_config(), r5_scene)
        window._sync_actions()
        assert not button.isEnabled()
        window.engine.setCurrentIndex(window.engine.findData("hd_cloud"))
        window._scene_built(window._scene_config(), scene)
        window._set_output_dir(tmp_path)
        window._sync_actions()
        assert button.isEnabled()
        button.click()
        assert window._job is not None and not button.isEnabled()
        deadline = time.monotonic() + 30
        while window._job is not None and time.monotonic() < deadline:
            app.processEvents()
            time.sleep(.005)
        assert window._job is None and button.isEnabled()
        assert window.progress_bar.value() == window.progress_bar.maximum() == 8
        assert "已导出网页 3D 包" in window.statusBar().currentMessage()
        assert {p.name for p in (tmp_path / f"{scene.sample_name}_web").iterdir()} == FILES
    finally:
        window.close()
        app.processEvents()


# Probe the actual linked programs and framebuffer in Chromium. The HTTP handler
# adds this observer only to the test page, leaving the published viewer untouched.
_PROBE = """
<style>#sky {width:192px;height:128px}</style><script>
addEventListener("error", e => send({error:e.message}));
const send = data => fetch("/result", {method:"POST",body:JSON.stringify(data)});
const proto = WebGL2RenderingContext.prototype;
let floatTarget=false, phase=0;
const originalTexture=proto.texImage2D, originalDraw=proto.drawArrays;
proto.texImage2D=function(...args) {
    if(args[2]===this.RGBA16F) floatTarget=true;
    return originalTexture.apply(this,args);
};
for(const name of ["uniform1i","uniform1f","uniform2f","uniform3fv","uniform4f","uniform4fv","uniformMatrix3fv"]){
    const original=proto[name];
    proto[name]=function(loc,...args) {
        if(!loc) throw Error("Missing uniform for "+name);
        return original.call(this,loc,...args);
    };
}
const link=proto.linkProgram;
proto.linkProgram=function(program) {
    link.call(this,program);
    for(const [name,index] of [["gridUV",0],["center",0],["radius",1],["rectOrPeak",2]]) {
        const actual=this.getAttribLocation(program,name);
        if(actual!==-1 && actual!==index) throw Error("Attribute mismatch "+name);
    }
};
proto.drawArrays=function(...args) {
    originalDraw.apply(this,args);
    if(phase>=3) return;
    const pixels=new Uint8Array(192*128*4), samples=[];
    this.readPixels(0,0,192,128,this.RGBA,this.UNSIGNED_BYTE,pixels);
    if (this.getParameter(this.FRAMEBUFFER_BINDING)) {
        if (!phase) this.sharp=Array.from(pixels);
        return;
    }
    if (this.sharp) {
        if (!phase) this.blurred=Array.from(pixels);
        const program=this.getParameter(this.CURRENT_PROGRAM);
        const uv=this.getUniform(program,this.getUniformLocation(program,"focusUV"));
        (this.foci??=[]).push(Array.from(uv));
    }
    for(let y=8;y<128;y+=16) for(let x=8;x<192;x+=16) {
        const start=4*((127-y)*192+x);
        samples.push(...pixels.slice(start,start+3));
    }
    const code=this.getError();
    if(code) throw Error("WebGL error "+code);
    const tour=document.querySelector("#tour"), free=document.querySelector("#free");
    if(phase===0) {
        this.first=samples;
        this.startedInTour=tour.getAttribute("aria-pressed")==="true";
        phase++;
        document.querySelector("#sky").dispatchEvent(new WheelEvent("wheel",{deltaY:-400}));
    } else if(phase===1) {
        this.moved=samples;
        this.tookOver=free.getAttribute("aria-pressed")==="true";
        phase++;
        document.querySelector("#reset").click();
    } else {
        phase++;
        send({first:this.first,moved:this.moved,last:samples,floatTarget,
              sharp:this.sharp,blurred:this.blurred,foci:this.foci,
              tour:this.startedInTour,free:this.tookOver});
    }
};
document.addEventListener("DOMContentLoaded",()=>{
    new MutationObserver(()=>{
        const msg=document.querySelector("#notice").textContent;
        if(msg.includes("不可用")) send({error:msg});
    }).observe(document.querySelector("#notice"),{childList:true});
});
</script>
"""


@pytest.mark.parametrize(("fallback", "dof"), [(False, False), (True, False), (False, True), (True, True)],
                         ids=["desktop-hdr", "small-screen-rgba8", "desktop-dof", "small-screen-dof"])
def test_browser_draw_and_takeover(scene, tmp_path, fallback, dof):
    browser = next((str(p) for p in [Path("C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe"),
                                     Path("C:/Program Files/Google/Chrome/Application/chrome.exe")] if p.is_file()),
                   shutil.which("chromium") or shutil.which("google-chrome"))
    if not browser:
        pytest.skip("未安装 Chromium 浏览器")
    bundle = tmp_path / "bundle"
    focus_xy = (-0.5, 0.21875)  # The bright star at (64, 50), away from center.
    grade = PostProcessConfig(dof_strength=float(dof))
    export_web_bundle(scene, CameraExportConfig(focus_xy=focus_xy, post_process=grade), bundle)
    results = Queue()
    probe = _PROBE
    if fallback:
        probe += """<script>const extension=proto.getExtension;
        proto.getExtension=function(name){return name==="EXT_color_buffer_float"?null:extension.call(this,name)};
        </script>"""
    page = (bundle / "index.html").read_text("utf-8").replace("</head>", probe+"</head>").encode()

    class Handler(SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(bundle), **kwargs)

        def log_message(self, *args):
            pass

        def do_GET(self):
            if self.path != "/":
                return super().do_GET()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(page)

        def do_POST(self):
            results.put(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            self.send_response(204)
            self.end_headers()

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        args = [browser, "--headless", "--no-first-run", "--disable-sync", "--disable-background-networking",
                "--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader",
                "--force-device-scale-factor=1", "--window-size="+("480,640" if fallback else "960,640"),
                f"--user-data-dir={tmp_path / 'browser'}", f"http://127.0.0.1:{server.server_port}/"]
        try:
            with headless_browser(args) as process:
                try:
                    result = results.get(timeout=45)
                except Empty:
                    pytest.fail(f"浏览器未返回首帧或交互帧，退出码 {process.poll()}")
        finally:
            server.shutdown()
            thread.join()
    assert "error" not in result, result
    assert result["tour"] and result["free"]
    assert result["floatTarget"] == (not fallback)
    frame = np.reshape(result["first"], (8,12,3))
    ref = scene.reference_preview[8::16,8::16]
    assert np.abs(frame-ref).mean() < (7 if fallback else 4)
    assert result["moved"] != result["first"] and result["last"] == result["first"]
    if not dof:
        assert "sharp" not in result  # No intermediate pass when disabled.
        return
    first, moved, reset = result["foci"]
    np.testing.assert_allclose(first, [64/192, 1-50/128], atol=1e-5)
    np.testing.assert_allclose(reset, first, atol=1e-5)
    assert moved[0] < first[0] and moved[1] > first[1]
    sharp, blurred = (np.asarray(result[k], np.uint8).reshape(128, 192, 4)[::-1, :, :3]
                      for k in ("sharp", "blurred"))
    reference = apply_post_process(sharp, grade, focus_uv=(64/192, 50/128))
    difference = np.abs(blurred.astype(float) - sharp)
    assert difference[43:57, 57:71].max() <= 1
    assert difference[66:78, 108:120].max() > 5
    assert np.abs(blurred.astype(float) - reference).mean() < 0.8
