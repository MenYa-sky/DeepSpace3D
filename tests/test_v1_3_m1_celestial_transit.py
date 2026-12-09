"""Offline celestial assets and the actual WebGL2 gallery handoff."""

from dataclasses import replace
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from queue import Empty, Queue
from threading import Thread
import json
import shutil
import subprocess

from astropy.coordinates import SkyCoord
import numpy as np
from PIL import Image
import pytest

from deepspace3d import export_web_gallery
from deepspace3d.celestial_dome import (
    ICRS_TO_GALACTIC, SKY_FILES, STAR_LAYOUT, export_celestial_dome, icrs_vectors, parse_hipparcos_tsv,
)
from deepspace3d.web_export import WebExportConfig
from test_v1_2_m1_web_warp_gallery import targets


def test_offline_dome_is_deterministic_compact_and_aligned(tmp_path, monkeypatch):
    def no_network(*args, **kwargs):
        pytest.fail("Offline export attempted a catalog lookup")

    monkeypatch.setattr("deepspace3d.celestial_dome.urlopen", no_network)
    first, second = tmp_path / "one", tmp_path / "two"
    options = dict(allow_network=False, cache_path=tmp_path / "missing.json")
    result = export_celestial_dome(first, **options)
    assert export_celestial_dome(second, **options) == result
    assert result["source"] == "offline_fallback" and result["star_count"] == 8870
    assert result["total_bytes"] < 600_000
    assert all((first / name).read_bytes() == (second / name).read_bytes() for name in SKY_FILES)
    stars = np.fromfile(first / "sky_stars.bin", dtype=STAR_LAYOUT)
    directions = stars["xyz_mag"][:, :3]
    np.testing.assert_allclose(np.linalg.norm(directions, axis=1), 1, atol=1e-6)
    assert stars["xyz_mag"][0, 3] == pytest.approx(-1.46)
    np.testing.assert_allclose(directions[0], icrs_vectors(101.2872, -16.7161), atol=1e-6)
    np.testing.assert_allclose(directions[15], icrs_vectors(310.3580, 45.2803), atol=1e-6)
    assert all(stars["rgbx"][9, :3] > 0) and stars["rgbx"][9, 0] > stars["rgbx"][9, 2]
    gal_lat = np.abs(directions @ ICRS_TO_GALACTIC[2])
    assert np.count_nonzero(gal_lat < .25) > 1.2 * np.count_nonzero(gal_lat > .75)

    data = json.loads((first / "constellations.json").read_text("utf-8"))
    shapes = data["constellations"]
    assert len(shapes) == 43 and "CC BY-SA" in data["attribution"]["figure_source"]
    for ra, dec, constellation in [(23.47, 30.68, "Tri"), (315, 44.6, "Cyg"), (83.82, -5.39, "Ori")]:
        assert SkyCoord(ra, dec, unit="deg").get_constellation(short_name=True) == constellation
        points = np.asarray([point for line in shapes[constellation]["lines"] for point in line])
        separation = np.degrees(np.arccos(np.clip(icrs_vectors(*points.T) @ icrs_vectors(ra, dec), -1, 1)))
        assert separation.min() < {"Tri": 4.4, "Cyg": 3.6, "Ori": 1}[constellation]

    np.testing.assert_allclose(ICRS_TO_GALACTIC @ icrs_vectors(192.85948, 27.12825), [0, 0, 1], atol=3e-6)
    np.testing.assert_allclose(ICRS_TO_GALACTIC @ icrs_vectors(266.4051, -28.936175), [1, 0, 0], atol=3e-6)
    with Image.open(first / "milky_way.webp") as band:
        assert band.size == (1024, 512)
        pixels = np.array(band)
    ra, dec = np.meshgrid((np.arange(1024)+.5)*360/1024, 90-(np.arange(512)+.5)*180/512)
    vectors = icrs_vectors(ra, dec)
    near_plane = np.abs(vectors @ ICRS_TO_GALACTIC[2]) < .08
    far_plane = np.abs(vectors @ ICRS_TO_GALACTIC[2]) > .40
    assert pixels[near_plane].mean() > 12 and pixels[far_plane].mean() < .2
    assert np.abs(pixels[:, 0].astype(float)-pixels[:, -1]).mean() < 3


def test_hipparcos_epoch_and_successful_cache(tmp_path, monkeypatch):
    parsed = parse_hipparcos_tsv("HIP\tRAICRS\tDEICRS\tVmag\tB-V\tpmRA\tpmDE\n"
                                " 1\t359.999\t60\t4.55\t-.2\t3600\t-3600\n"
                                " 2\t25\t10\t6.50\t\t\t\n")
    assert parsed[1] == pytest.approx([.0165, 59.99125, 4.55, -.2])
    assert parsed[2] == [25, 10, 6.5, .55]

    from io import BytesIO
    calls = []

    def catalog(url, *, timeout):
        calls.append(url)
        return BytesIO("\n".join(f"{i}\t{i % 360}\t-20\t5.0\t.5\t0\t0"
                                 for i in range(1, 8851)).encode())

    monkeypatch.setattr("deepspace3d.celestial_dome.urlopen", catalog)
    path = tmp_path / "hipparcos_bright_6p5.json"
    assert export_celestial_dome(tmp_path / "download", cache_path=path)["source"] == "hipparcos"
    assert export_celestial_dome(tmp_path / "offline", cache_path=path,
                                 allow_network=False)["source"] == "hipparcos"
    assert len(calls) == 1 and "I%2F239%2Fhip_main" in calls[0] and "Vmag=%3C%3D6.5" in calls[0]


def _calibrated(targets):
    positions = [(23.47, 30.68), (315, 44.6), (83.82, -5.39)]
    return [replace(item, scene=replace(item.scene, wcs_center_radec=radec, wcs_fov_deg=(3.7, 2.5),
                                        sky_to_image=((0., -1.), (-1., 0.)), wcs_solver="astap"))
            for item, radec in zip(targets, positions, strict=True)]


def test_gallery_publishes_photo_wcs(targets, tmp_path):
    export_web_gallery(_calibrated(targets), tmp_path, sky_allow_network=False)
    a, b, c = json.loads((tmp_path / "gallery.json").read_text("utf-8"))["targets"]
    assert (a["ra_deg"], a["dec_deg"], a["fov_deg"]) == (23.47, 30.68, [3.7, 2.5])
    assert a["sky_to_image"] == [[0, -1], [-1, 0]]
    assert (a["wcs_solver"], a["coords_label"], b["coords_label"], c["coords_label"]) == (
        "astap", "01h 34m +30° 41′", "21h 00m +44° 36′", "05h 35m −05° 23′")


PROBE = """
<style>#sky { width: 360px; height: 240px }</style>
<script>
const get = id => document.getElementById(id);
const phase = () => document.body.dataset.warp;
const sleep = ms => new Promise(resolve => setTimeout(resolve,ms));
const realFetch = fetch.bind(window);
const send = data => realFetch('/result',{method:'POST',body:JSON.stringify(data)});
const errors = [];
addEventListener('error',e => errors.push(e.message));
addEventListener('unhandledrejection',e => errors.push(String(e.reason)));
console.error = (...args) => errors.push(args.join(' '));
const proto = WebGL2RenderingContext.prototype;
const live = {Texture:0,Buffer:0,VertexArray:0,Sync:0,Program:0,Framebuffer:0};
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
const requestPhases = new Set(), uploadPhases = new Set();
window.fetch = async (url,options) => {
    const path = String(url);
    if (path.includes('/c/') && !reject) requestPhases.add(phase());
    if (path.endsWith('/a/geometry.webp') && !release) await new Promise(done => {release=done;});
    if (path.endsWith('/c/geometry.webp') && reject) {
        await new Promise((_,fail) => options.signal.addEventListener('abort',() => {
            aborted = true;
            fail(options.signal.reason);
        },{once:true}));
    }
    if (path.endsWith('/c/dust.webp') && reject) {
        await until(() => phase()==='slew','inject a dropped connection mid-slew');
        await sleep(250);
        throw Error('network offline');
    }
    return realFetch(url,options);
};
let hitch = false, offset = 0, clock = 0, previous, geometry, pixels, skyDraw, idlePixels, markerCount, pointCount;
let arcPixels, halo;
const samples = {pullback:[],slew:[],zoomin:[],recover:[]};
const arcSamples = [];
const raf = requestAnimationFrame.bind(window);
window.requestAnimationFrame = callback => raf(now => {
    if (hitch) {
        offset += 2500;
        hitch = false;
    }
    now += offset;
    clock += Math.min((now-(previous ?? now))/1000,.05);
    previous = now;
    callback(now);
});
let sawLines = false;
const draw = proto.drawArrays, upload = proto.texImage2D;
const matrix = proto.uniformMatrix3fv;
let lastAxes;
proto.uniformMatrix3fv = function(location,transpose,value) {
    lastAxes = Array.from(value);
    matrix.call(this,location,transpose,value);
};
proto.texImage2D = function(...args) {
    upload.apply(this,args);
    if (args.length !== 6) return;
    const unit = this.getParameter(this.ACTIVE_TEXTURE);
    if (phase() && unit < this.TEXTURE0+6) uploadPhases.add(phase());
    if (geometry !== undefined || unit !== this.TEXTURE0) return;
    const tex = this.getParameter(this.TEXTURE_BINDING_2D);
    const old = this.getParameter(this.FRAMEBUFFER_BINDING);
    const fb = this.createFramebuffer();
    this.bindFramebuffer(this.FRAMEBUFFER,fb);
    this.framebufferTexture2D(this.FRAMEBUFFER,this.COLOR_ATTACHMENT0,this.TEXTURE_2D,tex,0);
    const data = new Uint8Array(args[5].width*args[5].height*4);
    this.readPixels(0,0,args[5].width,args[5].height,this.RGBA,this.UNSIGNED_BYTE,data);
    geometry = data.reduce((sum,n,i) => i%4===0 ? sum+n : sum,0);
    this.bindFramebuffer(this.FRAMEBUFFER,old);
    this.deleteFramebuffer(fb);
};
function readPixels(gl) {
    const data = new Uint8Array(360*240*4);
    gl.readPixels(0,0,360,240,gl.RGBA,gl.UNSIGNED_BYTE,data);
    return data;
}
proto.drawArrays = function(...args) {
    draw.apply(this,args);
    const err = this.getError();
    if (err) errors.push('WebGL '+err);
    if (this.getParameter(this.FRAMEBUFFER_BINDING)) return;
    const current = this.getParameter(this.CURRENT_PROGRAM);
    const location = name => this.getUniformLocation(current,name);
    const read = name => this.getUniform(current,location(name));
    if (args[0] === this.POINTS && location('markerAlpha')) {
        markerCount = args[2];
        if (phase() === 'slew') halo = Math.max(halo ?? 0,read('haloAlpha'));
    }
    if (args[0] === this.POINTS && location('pixelRatio') && !location('markerAlpha')) pointCount = args[2];
    if (args[0] === this.LINES && args[2] > 100) sawLines = true;
    if (location('milkyWay')) {
        const fov = 2*Math.atan(1/read('skyLens')[1])*180/Math.PI;
        samples[phase()].push([clock,fov,...lastAxes.slice(6)]);
        skyDraw = clock;
        if (!pixels && phase() === 'slew' && fov > 65) {
            const rgba = readPixels(this);
            pixels = {black:0,band:0};
            for (let i=0;i<rgba.length;i+=4) {
                if (rgba[i+2] < 5) pixels.black++;
                if (rgba[i+2] > 14 && rgba[i+2] < 90) pixels.band++;
            }
        }
    }
    if (!phase()) idlePixels = readPixels(this);
};
const drawInstanced = proto.drawArraysInstanced;
proto.drawArraysInstanced = function(...args) {
    const current = this.getParameter(this.CURRENT_PROGRAM);
    const location = name => this.getUniformLocation(current,name);
    const read = name => this.getUniform(current,location(name));
    if (!location('arcDraw')) return drawInstanced.apply(this,args);
    const pulse = read('arcPulse'), reveal = read('arcDraw');
    arcSamples.push([phase(),clock,reveal,pulse]);
    const before = !arcPixels && phase() === 'slew' && pulse >= .50 && pulse <= .54 && readPixels(this);
    drawInstanced.apply(this,args);
    const err = this.getError();
    if (err) errors.push('WebGL arc '+err);
    if (!before) return;
    const after = readPixels(this), bright = [];
    for (let i=0;i<after.length;i+=4) {
        if (after[i+1]-before[i+1] > 60 && after[i+2]-before[i+2] > 60) {
            const pixel = i/4;
            bright.push([pixel%360+.5,Math.floor(pixel/360)+.5,after[i],after[i+2]]);
        }
    }
    const caption = get('sky-caption');
    arcPixels = {bright,axes:lastAxes,lens:Array.from(read('skyLens')),mode:args[0],vertices:args[2],
                 captionOpacity:Number(getComputedStyle(caption).opacity),
                 layers:[...caption.children].map(el => Number(getComputedStyle(el).opacity))};
};
async function until(test,description) {
    const deadline = performance.now()+18000;
    while (performance.now() < deadline) {
        if (test()) return;
        await sleep(20);
    }
    throw Error('Timed out: '+description+' '+phase()+' '+get('notice').textContent);
}
const name = () => get('name').textContent;
const warp = target => window.postMessage({type:'warpTo',target},'*');
const snapshot = () => JSON.stringify(live);
addEventListener('DOMContentLoaded',async () => {
    try {
        await until(() => idlePixels && name().startsWith('乙'),'initial query target');
        await sleep(350);
        const baseline = snapshot(), original = idlePixels;
        document.querySelector('#destinations button').click();
        await until(() => samples.pullback.length >= 3,'pull-back');
        hitch = true;
        await until(() => !hitch,'injected hitch');
        const stayedInPullback = phase()==='pullback';
        await until(() => phase()==='slew' && release && arcSamples.at(-1)?.[3] > .86,'wide slew');
        const entered = skyDraw, progress = arcSamples.at(-1)[3];
        await until(() => skyDraw > entered+1,'slow load keeps animating');
        const extended = phase()==='slew' && name().startsWith('乙') && arcSamples.at(-1)[3] > progress;
        release();
        await until(() => !phase() && name().startsWith('甲'),'delayed arrival');
        const first = Object.fromEntries(Object.entries(samples).map(([name,rows]) => [name,[...rows]]));
        const firstArc = arcSamples.splice(0);
        const captionCleared = get('sky-caption').hidden && !get('sky-caption').textContent;
        const swapped = snapshot()===baseline;
        warp('../outside');
        await sleep(80);
        const ignoresInvalid = !phase();
        warp('c');
        await until(() => aborted && samples.recover.length && !phase(),'failed fetch recovery');
        const recovered = name().startsWith('甲') && snapshot()===baseline;
        reject = false;
        warp('c');
        await until(() => !phase() && name().startsWith('丙'),'retry');
        const retried = snapshot()===baseline;
        arcSamples.length = 0;
        warp('b');
        await until(() => !phase() && name().startsWith('乙'),'return to initial target');
        const idleExact = original.every((n,i) => n===idlePixels[i]);
        await send({errors,geometry,extended,captionCleared,ignoresInvalid,stayedInPullback,recovered,retried,
                    swapped,idleExact,reclaimed:snapshot()===baseline,samples:first,pixels,markerCount,
                    pointCount,sawLines,arcPixels,halo,firstArc,longArc:arcSamples,
                    requests:[...requestPhases],uploads:[...uploadPhases]});
    } catch (error) { await send({error:error.message,errors}); }
});
</script>
"""


def test_chromium_slew_progress_stable_idle_and_recovery(targets, tmp_path):
    browser = next((str(path) for path in (
        Path("C:/Program Files/Google/Chrome/Application/chrome.exe"),
        Path("C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe"),
    ) if path.is_file()), shutil.which("chromium") or shutil.which("google-chrome"))
    if not browser:
        pytest.skip("Chrome or Edge is unavailable")
    out = tmp_path / "gallery"
    stats = export_web_gallery(_calibrated(targets), out, WebExportConfig(include_auto_tour=False),
                               sky_allow_network=False)
    with Image.open(out / "targets/b/geometry.webp") as texture:
        geometry_sum = int(np.asarray(texture)[:, :, 0].sum())
    page = (out / "index.html").read_text("utf-8").replace("</head>", PROBE + "</head>").encode("utf-8")
    results = Queue()

    class Handler(SimpleHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            if self.path != "/?target=b":
                try:
                    return super().do_GET()
                except (ConnectionAbortedError, BrokenPipeError, ConnectionResetError):
                    return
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
                result = results.get(timeout=95)
            except Empty:
                pytest.fail(f"Browser did not finish the WebGL2 probe (exit code {process.poll()})")
            finally:
                process.terminate()
                server.shutdown()
                thread.join()
    assert "error" not in result and not result["errors"], result
    for key in ("extended", "captionCleared", "ignoresInvalid", "stayedInPullback", "recovered",
                "retried", "swapped", "idleExact", "reclaimed", "sawLines"):
        assert result[key], (key, result)
    assert result["requests"] == ["pullback"] and result["uploads"] == ["slew"]
    assert result["geometry"] == geometry_sum and result["markerCount"] == len(targets)
    assert result["pointCount"] == stats["sky"]["star_count"]
    assert result["pixels"]["black"] > 10_000 and result["pixels"]["band"] > 200
    pull, slew, zoom = (np.asarray(result["samples"][phase]) for phase in ("pullback", "slew", "zoomin"))
    pull_elapsed = pull[:, 0] - slew[0, 0] + 1.8
    zoom_elapsed = zoom[:, 0] - zoom[0, 0] - .25
    # Probe the actual lens uniforms at the midpoint of each active zoom.
    for elapsed, fov, wide_first in ((pull_elapsed, pull[:, 1], False), (zoom_elapsed, zoom[:, 1], True)):
        start, end = fov[0], fov[-1]
        if wide_first:
            assert start == pytest.approx(58) and end < 2.6
            np.testing.assert_allclose(fov[elapsed <= 0], 58, atol=1e-4)
            assert np.all(np.diff(fov) <= 0)
        else:
            assert start < 2.6 and end > 57
            assert np.all(np.diff(fov) >= 0)
        assert np.interp(.9, elapsed, fov) == pytest.approx(np.sqrt(start * end), rel=.12)

    a, b = icrs_vectors(315, 44.6), icrs_vectors(23.47, 30.68)
    np.testing.assert_allclose(pull[:, 2:], np.tile(a, (len(pull), 1)), atol=1e-6)
    np.testing.assert_allclose(zoom[:, 2:], np.tile(b, (len(zoom), 1)), atol=1e-6)
    np.testing.assert_allclose(slew[:, 2:] @ np.cross(a, b), 0, atol=1e-6)
    along_arc = np.arctan2(np.linalg.norm(np.cross(slew[:, 2:], a), axis=1), slew[:, 2:] @ a)
    assert np.min(np.diff(along_arc)) >= -1e-6
    assert along_arc[0] < .03 and np.linalg.norm(slew[-1, 2:]-b) < .025

    def arc_slew(rows):
        return np.array([[time, reveal, progress] for phase, time, reveal, progress in rows if phase == "slew"])

    route, long_route = (arc_slew(result[key]) for key in ("firstArc", "longArc"))
    time, reveal, progress = route.T
    np.testing.assert_array_equal(slew[:, 0], time)
    np.testing.assert_allclose(slew[:, 1], 58 + 40 * progress * (1 - progress), atol=1e-4)
    assert slew[:, 1].max() > 67.9
    assert all(draw == 0 for phase, _, draw, _ in result["firstArc"] if phase == "pullback")
    assert reveal[0] < .03 and np.any((reveal > .1) & (reveal < .9))
    assert np.all(np.diff(reveal) >= 0) and .49 < time[np.argmax(reveal == 1)] - time[0] < .61

    def measured_duration(samples):
        # Tracking progress stays linear here even when slow target loading extends the tail.
        time, _, progress = samples.T
        middle = (progress > .2) & (progress < .75)
        return np.polyfit(progress[middle], time[middle], 1)[0]

    angle_deg = np.degrees(np.arctan2(np.linalg.norm(np.cross(a, b)), a @ b))
    assert measured_duration(route) == pytest.approx(2.1 + angle_deg / 55 * 1.1, abs=.005)
    assert measured_duration(long_route) == pytest.approx(3.6, abs=.005)
    assert result["halo"] > .8
    arc = result["arcPixels"]
    assert (arc["mode"], arc["vertices"]) == (5, 4)  # GL_TRIANGLE_STRIP
    assert arc["captionOpacity"] == pytest.approx(.92)
    assert min(arc["layers"]) > .1
    bright = np.asarray(arc["bright"])
    assert len(bright) > 100
    assert np.count_nonzero(bright[:, 2] > .9 * bright[:, 3]) > 5  # warm pulse
    assert np.count_nonzero(bright[:, 2] < .8 * bright[:, 3]) > 40  # cool dashes
    axes = np.asarray(arc["axes"]).reshape(3, 3).T
    view = np.array([a, b]) @ axes
    start, end = (view[:, :2] / view[:, 2:] * arc["lens"] + 1) * [180, 120]
    along = (end - start) / np.linalg.norm(end - start)
    chord_distances = np.abs((bright[:, :2] - start) @ [-along[1], along[0]])
    assert chord_distances.max() > 6.0  # bowed into a spherical dome curve rather than a flat chord
    angle = np.arccos(np.clip(a @ b, -1.0, 1.0))
    arch = np.cross(a, b)
    arch = arch / np.linalg.norm(arch)
    if arch[2] < 0:
        arch = -arch
    bow = 0.16 * np.sin(min(angle, np.pi * 0.85) / 2)
    ts = np.linspace(0.0, 1.0, 240)[:, None]
    slerp = (np.sin((1 - ts) * angle) * a + np.sin(ts * angle) * b) / np.sin(angle)
    bowed = slerp + bow * np.sin(np.pi * ts) * arch
    bowed /= np.linalg.norm(bowed, axis=1, keepdims=True)
    curve_view = bowed @ axes
    curve_pts = (curve_view[:, :2] / curve_view[:, 2:] * arc["lens"] + 1) * [180, 120]
    distances = np.linalg.norm(bright[:, None, :2] - curve_pts[None, :, :], axis=2).min(axis=1)
    assert distances.max() < 1.6
    assert np.count_nonzero(distances > .65) > 15  # the bright ribbon spans more than a hairline
