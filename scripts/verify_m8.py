"""Render and inspect the three V1.0-M8 quality fixtures."""
from pathlib import Path
from dataclasses import replace
import json
import sys

import cv2
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from deepskycraft.pipeline import (
    VolumeSceneConfig, CameraExportConfig, prepare_volume_scene, export_scene_video, _crop_reference,
)
from deepskycraft.contracts import look_at, perspective
from deepskycraft.renderers.wgpu_hd_cloud_renderer import HdCloudRenderConfig, WgpuHdCloudRenderer
from deepskycraft.pipeline import build_camera_path_for_scene
from deepskycraft.presets import TARGET_PROFILES

SOURCE = Path("E:/photo_out/0-深空天体")
OUT = ROOT / "outputs/v1_m8_verify"
CASES = (
    ("M45.jpg", "reflection", "m45_reflection_breathe"),
    ("dd.jpg", "emission", "dd_m42_emission_auto"),
    ("m33.jpg", "galaxy", "m33_galaxy_turntable"),
)


def render(filename, target, name):
    profile = TARGET_PROFILES[target]
    scene = prepare_volume_scene(VolumeSceneConfig(
        SOURCE / filename, use_gaia=False, depth_range=profile.depth_range,
        cloud_thickness=profile.cloud_thickness, discover_sample_layers=False,
    ))
    assert scene.resolved_target_type == target
    cfg = CameraExportConfig(
        camera_mode="turntable" if target == "galaxy" else profile.camera_mode,
        dolly_fraction=0.20 if target == "galaxy" else profile.dolly_fraction,
        orbit_deg=22 if target == "galaxy" else profile.orbit_deg,
        output_width=1280, duration_sec=5, fps=30, out_dir=OUT / name,
    )
    metrics = export_scene_video(scene, cfg)
    print(name, metrics["first_frame_psnr_db"], flush=True)
    return scene, cfg, metrics


def luminance(photo):
    return cv2.cvtColor(photo.astype(np.float32), cv2.COLOR_RGB2GRAY)


def inspect_residual(photo):
    # Independent of the separator. Find local maxima above their low-pass
    # sky and require a closed drop on twelve rays at a compact PSF radius.
    fine = cv2.GaussianBlur(luminance(photo), (0, 0), 1)
    found = np.zeros(fine.shape, np.uint8)
    for r in (3, 6, 9):
        detail = fine - cv2.GaussianBlur(fine, (0, 0), 1.5*r)
        y, x = np.nonzero((detail > 12/255) & (detail == cv2.dilate(detail, np.ones((7, 7), np.uint8))))
        pad = np.pad(fine, r, mode="reflect")
        angles = np.arange(12) * np.pi/6
        ring = np.stack([pad[y+r+round(r*np.sin(a)), x+r+round(r*np.cos(a))] for a in angles])
        keep = fine[y, x] - ring.max(axis=0) > 14/255
        found[y[keep], x[keep]] = 1
    return cv2.connectedComponents(cv2.dilate(found, np.ones((5, 5), np.uint8)))[0] - 1


def bead_runs(photo):
    # Five equally spaced maxima on a common line. Test the full frame,
    # allowing one pixel of sampling error in each predicted position.
    gray = luminance(photo)
    fine = cv2.GaussianBlur(gray, (0, 0), 0.55)
    diff = fine - cv2.GaussianBlur(fine, (0, 0), 3.5)
    y, x = np.nonzero((diff > 9) & (diff == cv2.dilate(diff, np.ones((3, 3), np.uint8))))
    points = np.column_stack((x, y))
    tree = cKDTree(points)
    runs = []
    for i, j in tree.query_pairs(56):
        delta = (points[j] - points[i]) / 4
        if np.linalg.norm(delta) < 2.5:
            continue
        predicted = points[i] + np.arange(1, 4)[:, None] * delta
        distances, matches = tree.query(predicted)
        if np.any(distances > min(2.4, 0.34 * np.linalg.norm(delta))):
            continue
        chain = points[[i, *matches, j]]
        mid = np.rint(0.5*(chain[1:] + chain[:-1])).astype(int)
        peaks = gray[chain[:,1], chain[:,0]]
        valleys = gray[mid[:,1], mid[:,0]]
        # The outer two replicas can merge with the wings of their neighbor.
        # Require resolved interior troughs and transverse contrast all along
        # the putative line to discriminate a row of dots from a filamental edge.
        normal = np.rint(4 * delta[::-1] * [-1, 1] / np.linalg.norm(delta)).astype(int)
        offsets = np.clip(chain + normal, (0, 0), np.array(gray.shape[::-1])-1)
        other = np.clip(chain - normal, (0, 0), np.array(gray.shape[::-1])-1)
        shoulders = np.maximum(gray[offsets[:,1], offsets[:,0]], gray[other[:,1], other[:,0]])
        dips = np.minimum(peaks[1:], peaks[:-1]) - valleys
        if np.count_nonzero(dips > 5) >= 2 and np.all(peaks - shoulders > 5):
            runs.append(points[i].tolist())
    return runs


def seam_gradient(frame, continuous, box):
    # Difference against the intact photo on the same displaced main surface
    # at the same pose. Natural dust edges therefore largely cancel.
    x0, y0, x1, y1 = box
    deficit = np.maximum(luminance(continuous) - luminance(frame), 0)
    smooth = cv2.GaussianBlur(deficit, (0, 0), 2)
    dx = cv2.Sobel(smooth, -1, 1, 0, scale=1/8)
    dy = cv2.Sobel(smooth, -1, 0, 1, scale=1/8)
    return float(np.hypot(dx, dy)[y0:y1, x0:x1].max())


def save_zoom(name, photo):
    image = Image.fromarray(photo)
    image.resize((image.width*2, image.height*2), Image.Resampling.NEAREST).save(OUT / "crops" / name)


def project(scene, pose, size):
    w, h = size
    transform = perspective(pose.fov_y_deg, w/h, pose.near, pose.far) @ look_at(pose.eye, pose.target, pose.up)
    points = np.column_stack((scene.stars.positions, np.ones(scene.stars.count))) @ transform.T
    return (points[:, :2] / points[:, 3:] * (0.5, -0.5) + 0.5) * (w, h) - 0.5


def star_profile(gray, xy):
    x, y = xy
    cut = gray[y-32:y+32, x-32:x+32]
    if cut.shape != (64, 64):
        raise ValueError("Tracked star outside the verification window")
    yy, xx = np.mgrid[-32:32, -32:32]
    radius = np.hypot(xx, yy)
    profile = np.array([np.median(cut[(radius >= r) & (radius < r+1)]) for r in range(27)])
    half = (profile[:3].max() + np.median(profile[-5:]))/2
    crossing = np.flatnonzero(profile < half)[0]
    diameter = 2 * (crossing - .5 + (profile[crossing-1]-half)/(profile[crossing-1]-profile[crossing]))
    return float(diameter), profile


def core_notches(gray, centers, diameters):
    # Closing isolates narrow dark indentations. Use individual source
    # baselines because a real diffraction spike can have a dark neighbor.
    fine = cv2.GaussianBlur(gray, (0, 0), .65)
    closed = cv2.morphologyEx(fine, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9,9)))
    depth = closed - fine
    result = []
    for (x,y), diameter in zip(centers, diameters, strict=True):
        radius = int(np.ceil(diameter))
        yy,xx = np.ogrid[-radius:radius+1,-radius:radius+1]
        patch = depth[y-radius:y+radius+1, x-radius:x+radius+1]
        result.append(float(patch[xx**2+yy**2 <= radius**2].max()))
    return result


def check_cluster(scene, cfg, frames):
    h, w = frames[0].shape[:2]
    ref = _crop_reference(scene.reference_preview, scene.aspect, (w, h))
    blurred = cv2.GaussianBlur(luminance(ref), (0, 0), 4)
    prominence = blurred - cv2.GaussianBlur(luminance(ref), (0, 0), 12)
    maxima = blurred == cv2.dilate(blurred, np.ones((25, 25), np.uint8))
    y, x = np.nonzero(maxima & (prominence >= 15))
    ids = np.argsort(blurred[y, x])[-8:][::-1]
    centers = np.column_stack((x[ids], y[ids]))
    path, _ = build_camera_path_for_scene(scene, cfg)
    _, ids = cKDTree(project(scene, path.poses[0], (w, h))).query(centers)
    scores, diameters, profiles, notches = [], {}, {}, {}
    for x, y in centers:
        area = np.s_[y-32:y+32, x-32:x+32]
        scores.append(cv2.PSNR(ref[area], frames[0][area]))
    for i, frame in frames.items():
        xy = np.rint(project(scene, path.poses[i], (w, h))[ids]).astype(int)
        gray = luminance(frame)
        measured = [star_profile(gray, center) for center in xy]
        diameters[i] = np.array([m[0] for m in measured])
        profiles[i] = np.array([m[1] for m in measured])
        notches[i] = core_notches(gray, xy, diameters[i])
        left, top = xy.min(axis=0) - 45
        right, bottom = xy.max(axis=0) + 46
        area = np.s_[top:bottom, left:right]
        if i == 0:
            save_zoom("m45_stars_compare_f000.png", np.concatenate((ref[area], frame[area]), axis=1))
        if i == 75:
            save_zoom("m45_stars_f075.png", frame[area])
    original = luminance(ref)
    original_stars = [star_profile(original, xy) for xy in centers]
    reference_profiles = np.stack([profile for _, profile in original_stars])
    original_notches = core_notches(original, centers, [d for d,_ in original_stars])
    added_notch = max(np.max(np.subtract(notches[i], original_notches)) for i in (37,75))
    annular_error = float(np.max(np.abs(profiles[0][:, 3:] - reference_profiles[:, 3:])))
    def normalized(values):
        sky = np.median(values[:, -5:], axis=1, keepdims=True)
        return (values - sky) / np.maximum(values[:, :3].max(axis=1, keepdims=True)-sky, 1)

    profile_change = float(max(np.abs(normalized(profiles[i])-normalized(profiles[0])).mean(axis=1).max()
                               for i in (37,75)))
    growth = float(max((diameters[i] / diameters[0]).max() for i in (37, 75)))
    return dict(star_centers_xy=centers.tolist(), local_psnr_db=scores, mean_local_psnr_db=float(np.mean(scores)),
                max_home_annular_error_rgb8=annular_error, max_motion_diameter_ratio=growth,
                max_motion_profile_mae=profile_change, max_motion_core_notch_rgb8=max(max(notches[i]) for i in (37,75)),
                core_notch_by_frame_rgb8=notches, source_notches_rgb8=original_notches,
                max_added_motion_notch_rgb8=float(max(0, added_notch)),
                half_max_diameters_px={k:v.tolist() for k,v in diameters.items()})


def check_emission(scene, cfg, frames):
    h, w = frames[75].shape[:2]
    # Left shoulder of the luminous Trapezium and the adjoining Fish's Mouth.
    box = (int(.16*w), int(.49*h), int(.46*w), int(.85*h))
    left, top, right, bottom = box
    save_zoom("m42_core_seam_f075.png", frames[75][top:bottom, left:right])
    areas = [(35, 115), (15, 590), (980, 540), (970, 985)]
    save_zoom("m42_sky_stars_f037.png", np.vstack([
        np.hstack([frames[37][y:y+225, x:x+285] for x,y in areas[i:i+2]]) for i in (0, 2)
    ]))
    path, _ = build_camera_path_for_scene(scene, cfg)
    cloud = scene.volume
    control = replace(cloud, underlay_rgb=scene.starless_working,
                      foreground_alpha=np.zeros_like(cloud.foreground_alpha),
                      config=replace(cloud.config, depth_samples=1))
    with WgpuHdCloudRenderer() as renderer:
        renderer.upload_scene(control)
        ref = renderer.render_frame(path.poses[75], HdCloudRenderConfig(w, h, calibrate_sprite_flux=True))
    return dict(starless_isolated_count=inspect_residual(scene.starless_working),
                bead_runs_xy={i:bead_runs(frames[i]) for i in (37,75)},
                seam_roi_xyxy=box, max_anomalous_seam_gradient_rgb8_per_px=seam_gradient(frames[75], ref, box))


def inspect_video(metrics):
    cap = cv2.VideoCapture(metrics["video_path"])
    try:
        count = 0
        fps = cap.get(cv2.CAP_PROP_FPS)
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            count += 1
            if f"{frame.shape[1]}x{frame.shape[0]}" != metrics["resolution"]:
                raise ValueError("Decoded frame dimensions changed")
        return dict(decoded_frames=count, decoded_fps=fps)
    finally:
        cap.release()


def main():
    (OUT / "crops").mkdir(parents=True, exist_ok=True)
    summary = {"self_check_passed": False}
    report = OUT / "summary.json"
    report.write_text(json.dumps(summary), encoding="utf-8")
    for case in CASES:
        scene, cfg, result = render(*case)
        frames = {i:np.asarray(Image.open(cfg.out_dir / f"frame_{i:03}.png")) for i in (0,37,75)}
        result.update(inspect_video(result), target_type=scene.resolved_target_type, use_gaia=False,
                      loop_and_black_measurement="all rendered RGB8 frames before H.264 compression")
        gates = dict(video=(result["decoded_frames"] == 150 and result["decoded_fps"] == 30),
                     zero_black=result["max_black_pixels_per_frame"] == 0, loop=result["loop_mae"] == 0)
        if case[1] == "reflection":
            result.update(check_cluster(scene, cfg, frames))
            gates.update(first_psnr=result["first_frame_psnr_db"] >= 39.5, local=result["mean_local_psnr_db"] >= 35,
                         halo_profile=result["max_home_annular_error_rgb8"] <= 12,
                         motion_size=result["max_motion_diameter_ratio"] <= 1.30,
                         motion_profile=result["max_motion_profile_mae"] < 0.18,
                         unsplit_core=result["max_added_motion_notch_rgb8"] < 15)
        elif case[1] == "emission":
            result.update(check_emission(scene, cfg, frames))
            gates.update(starless=result["starless_isolated_count"] == 0,
                         no_beads=not any(result["bead_runs_xy"].values()),
                         seam=result["max_anomalous_seam_gradient_rgb8_per_px"] <= 3.0)
        else:
            h, w = frames[37].shape[:2]
            save_zoom("m33_core_f037.png", np.vstack((frames[37][h//2-112:h//2+112, w//2-230:w//2+230],
                                                      frames[37][-160:, w//2-230:w//2+230])))
        result["checks"] = gates
        summary[case[2]] = result
        print(gates, flush=True)
        report.write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
        del scene
    summary["self_check_passed"] = all(all(summary[name]["checks"].values()) for _,_,name in CASES)
    report.write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    return 0 if summary["self_check_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
