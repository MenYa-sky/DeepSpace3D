"""Build, preview and export reusable 3D nebula scenes."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import CancelledError, Future, ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from functools import cached_property, partial
import logging
import math
from pathlib import Path
import stat
from tempfile import NamedTemporaryFile
import threading
import time

import cv2
import numpy as np
from PIL import Image

from ._env import setting
from .camera_track import MAX_KEYS, ViewKey, compile_track, duration as track_duration, preview_indices
from .astro_catalog import (
    GAIA_DR3_DEPTH_SOURCE, HIPPARCOS_DEPTH_SOURCE, GaiaCatalogCache, GaiaCone, HipparcosCatalogCache,
    _scale_wcs, check_cancelled, query_gaia_dr3_cone, query_hipparcos_cone, query_widefield_catalog_stars, resolve_target_hint, solve_image_wcs,
)
from .camera_paths import (
    CAMERA_TEMPLATES,
    CLOUD_CAMERAS,
    REVEAL_CAMERAS,
    STARSHIP_ORBIT_RANGE,
    _crop_camera_path,
    build_camera_template,
    build_cloud_drift_path,
    build_interstellar_flythrough_path,
    build_isolated_orbit_path,
    build_nebula_canyon_path,
    build_starship_voyage_path,
    default_starship_orbit_deg,
    estimate_luminous_focus,
    estimate_salient_focus,
    estimate_secondary_focus,
    _poses_within_frustum,
    resolve_focus_points,
    validate_focus_bows,
)
from .contracts import CameraPath, CameraPose, SceneImageSet, StarField, default_camera_z, look_at, perspective
from .cloud_drift import build_drift_field, drift_composition, drift_stars, recover_cloud_detail, reflection_members
from .local_volume import reconstruct_volume
from .cloud_detail import PhotoSource, build_detail
from .cloud_lighting import illuminate_volume
from .reveal_path import RevealPlan, luminous_focus, plan_reveal
from .hd_cloud import HdCloudConfig, HdNebulaCloud, build_hd_nebula_cloud
from .hardware import gpu_vram_gb
from .io_loader import _find_layer, load_image_rgb_float32
from .multiplane_nebula import MultiplaneNebulaCloud, build_multiplane_nebula, is_widefield_nebula
from .nebula_depth import LocalEdit, NebulaDepthConfig
from .presets import TARGET_PROFILES, TARGET_TYPES, PostProcessConfig, _project_focus_uv, apply_post_process, detect_target_type
from .project_io import atomic_write_json
from .gaussian_cloud import GaussianNebulaCloud
from .renderers.wgpu_gaussian_renderer import GaussianRenderConfig, WgpuGaussianRenderer
from .renderers.wgpu_hd_cloud_renderer import HdCloudRenderConfig, WgpuHdCloudRenderer
from .renderers.wgpu_multiplane_renderer import MultiplaneRenderConfig, WgpuMultiplaneRenderer
from .renderers.wgpu_volume_renderer import VolumeRenderConfig, WgpuVolumeRenderer
from .star_separation import (
    SeparatedScene, StarSeparationConfig, StarSpriteAtlas, augment_starship_corridor_starfield,
    augment_surrounding_starfield, extract_star_sprite_atlas, separate_stars_and_nebula,
)
from .video_export import VideoWriter, _crop_fractions, resolve_output_dimensions, transcode_share_video
from .volume_grid import NebulaVolume, VolumeGridConfig, build_nebula_volume

_ROOT = Path(__file__).resolve().parents[2]
_CACHE = _ROOT / ".cache" / "poc13"
_HD_CACHE = _ROOT / ".cache" / "hd-cloud"
_LOG = logging.getLogger(__name__)
_LUMA_BT709 = np.array([[0.2126, 0.7152, 0.0722]], dtype=np.float32)
_MAX_VOLUME_WORKING_EDGE = 2400
_DEFAULT_PREVIEW_EDGE = 720
Progress = Callable[[int, int, str], None]


def _hd_working_edge() -> int:
    """Cap the HD texture budget, optionally lower it for a test or preview build."""
    cap = int(setting("HD_WORKING_EDGE", "3200"))
    if cap < 1:
        raise ValueError("DEEPSKYCRAFT_HD_WORKING_EDGE must be positive")
    if cap <= _MAX_VOLUME_WORKING_EDGE:
        return cap
    return min(cap, 3200) if (gpu_vram_gb() or 0) >= 8 else _MAX_VOLUME_WORKING_EDGE


@dataclass(frozen=True)
class VolumeSceneConfig:
    sample_path: Path
    starless_path: Path | None = None
    stars_path: Path | None = None
    volume_mode: str = "auto"
    grid_long_edge: int = 384
    depth_slices: int = 96
    use_gaia: bool = True
    prefer_starnet: bool = False
    seed: int = 42
    engine: str = "hd_cloud"
    depth_range: float = 0.85
    cloud_thickness: float = 0.24
    depth_samples: int = 16
    local_edits: tuple[LocalEdit, ...] = ()
    discover_sample_layers: bool = True
    target_type: str = "auto"
    astrometry_hint: str | None = None
    depth_map_path: Path | None = None
    thickness_map_path: Path | None = None
    cavity_mode: bool = False

    def __post_init__(self) -> None:
        if self.astrometry_hint is not None and not isinstance(self.astrometry_hint, str):
            raise ValueError("astrometry_hint must be a string")
        if self.target_type not in TARGET_TYPES:
            raise ValueError(f"Unknown target type: {self.target_type!r}")


@dataclass(frozen=True)
class CameraExportConfig:
    """Focus uses nominal-plane coordinates. output_width selects the output long edge."""

    camera_mode: str = "cinematic"
    dolly_fraction: float = 0.46
    orbit_deg: float | None = None
    focus_xy: tuple[float, float] | None = None
    duration_sec: float = 10.0
    fps: int = 30
    output_width: int = 1920
    out_dir: Path = Path("outputs/ui_exports")
    focus_b_xy: tuple[float, float] | None = None
    aspect_preset: str = "original"
    also_export_1080p: bool = False
    post_process: PostProcessConfig = field(default_factory=PostProcessConfig)
    focus_points: tuple[tuple[float, float], ...] = ()
    focus_arc_bows: tuple[float, ...] = ()
    view_keys: tuple[ViewKey, ...] = ()
    use_track: bool = True
    template_duration_sec: float | None = None

    @property
    def authored(self) -> bool:
        return self.use_track and len(self.view_keys) >= 2

    def __post_init__(self) -> None:
        if self.camera_mode == "starship_voyage":
            if self.orbit_deg is not None and not STARSHIP_ORBIT_RANGE[0] <= self.orbit_deg <= STARSHIP_ORBIT_RANGE[1]:
                raise ValueError("Starship sweep must be in [15, 60] degrees")
        elif self.orbit_deg is None:
            object.__setattr__(self, "orbit_deg", 27.0 if self.camera_mode in REVEAL_CAMERAS else 14.0)
        if (not isinstance(self.view_keys, tuple) or len(self.view_keys) > MAX_KEYS
                or type(self.use_track) is not bool or not all(isinstance(k, ViewKey) for k in self.view_keys)):
            raise ValueError("无效的自由运镜机位")
        if self.template_duration_sec is not None and (
                not math.isfinite(self.template_duration_sec) or self.template_duration_sec <= 0):
            raise ValueError("无效的模板时长")
        if self.authored:
            object.__setattr__(self, "template_duration_sec", self.template_duration_sec or self.duration_sec)
            object.__setattr__(self, "duration_sec", track_duration(self.view_keys))
        elif self.template_duration_sec is not None:
            object.__setattr__(self, "duration_sec", self.template_duration_sec)
            object.__setattr__(self, "template_duration_sec", None)
        validate_focus_bows(self.focus_arc_bows)
        if len(self.focus_points) > 6 or any(
            len(p) != 2 or not all(map(math.isfinite, p)) for p in self.focus_points
        ):
            raise ValueError("巡航最多支持 6 个兴趣点，每个点须有两个有限坐标")


@dataclass(frozen=True)
class PreparedVolumeScene:
    sample_name: str
    reference_preview: np.ndarray
    volume: NebulaVolume | HdNebulaCloud | GaussianNebulaCloud | MultiplaneNebulaCloud
    stars: StarField
    auto_focus_xy: tuple[float, float]
    wcs_solver: str | None
    gaia_matched_stars: int
    build_volume_sec: float
    aspect: float
    _native_photometry: bool = False
    _sample_dir: Path | None = None
    _input_paths: tuple[Path, ...] = ()
    sprites: StarSpriteAtlas | None = None
    hipparcos_matched_stars: int = 0
    auto_focus_b_xy: tuple[float, float] = (0.0, 0.0)
    starless_working: np.ndarray | None = None
    star_peak_xy: np.ndarray | None = None
    depth_config: NebulaDepthConfig | None = None
    hd_config: HdCloudConfig | None = None
    resolved_target_type: str = "emission"
    depth_input: np.ndarray | None = None
    thickness_input: np.ndarray | None = None
    stars_image: np.ndarray | None = None
    gaia_requested: bool = False
    single_image: bool = False
    residual_star_count: int = 0
    wcs_center_radec: tuple[float, float] | None = None
    wcs_fov_deg: tuple[float, float] | None = None
    sky_to_image: tuple[tuple[float, float], tuple[float, float]] = ((-1., 0.), (0., 1.))
    widefield_catalog_count: int = 0
    photo_star_count: int = 0
    local_edits: tuple[LocalEdit, ...] = ()
    # Re-anchor from the measured positions on each edit. Reusing already
    # compressed foreground depths would accumulate drift across undo/redo.
    _reflection_source: tuple[StarField, StarSpriteAtlas] | None = field(default=None, repr=False, compare=False)
    _starship_lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False, compare=False)
    _starship_cached: PreparedVolumeScene | None = field(default=None, init=False, repr=False, compare=False)
    _drift_cached: PreparedVolumeScene | None = field(default=None, init=False, repr=False, compare=False)
    _volume_cached: PreparedVolumeScene | None = field(default=None, init=False, repr=False, compare=False)
    _lit_cached: PreparedVolumeScene | None = field(default=None, init=False, repr=False, compare=False)
    _immersion_cached: PreparedVolumeScene | None = field(default=None, init=False, repr=False, compare=False)
    _detail_source: PhotoSource | None = field(default=None, repr=False, compare=False)
    _track_plan: tuple | None = field(default=None, init=False, repr=False, compare=False)
    _reveal_plan: tuple[tuple, RevealPlan] | None = field(default=None, init=False, repr=False, compare=False)
    _starship_preview_cached: tuple[int, PreparedVolumeScene] | None = field(
        default=None, init=False, repr=False, compare=False,
    )

    @cached_property
    def _starship_focus(self) -> tuple[float, float]:
        if self.starless_working is None:
            return self.auto_focus_xy
        return estimate_luminous_focus(self.starless_working)

    @cached_property
    def _widefield_starship(self) -> bool:
        return isinstance(self.volume, MultiplaneNebulaCloud) or (
            self.starless_working is not None and is_widefield_nebula(self.starless_working, self.resolved_target_type)
        )

    @cached_property
    def _drift_composition(self):
        if self.starless_working is None:
            return self.auto_focus_xy, (1., 0.)
        return drift_composition(self.starless_working, self.resolved_target_type, self.auto_focus_xy)

    @cached_property
    def _reveal_focus(self) -> tuple[float, float]:
        if self.starless_working is None:
            return self.auto_focus_xy
        return luminous_focus(self.starless_working, self.auto_focus_xy)

    def default_camera_focus(self, camera_mode: str) -> tuple[float, float]:
        if camera_mode in REVEAL_CAMERAS:
            return self._reveal_focus
        if camera_mode in CLOUD_CAMERAS:
            return self._drift_composition[0]
        return self._starship_focus if camera_mode == "starship_voyage" else self.auto_focus_xy

    @property
    def _starship_scene(self) -> PreparedVolumeScene:
        return _get_starship_scene(self)

    def _build_starship_scene(
        self, cancel_event: threading.Event | None = None, *, working_edge: int | None = None,
    ) -> PreparedVolumeScene:
        check_cancelled(cancel_event)
        if self.starless_working is None:
            raise ValueError("Starship voyage requires the prepared starless image")
        start = time.perf_counter()
        fov = self.volume.fov_y_deg
        target = self.resolved_target_type
        depth = self.depth_config or NebulaDepthConfig(preset=TARGET_PROFILES[target].depth_preset)
        hd = self.hd_config or HdCloudConfig(fov_y_deg=fov, seed=self.stars.seed)
        galaxy = target == "galaxy"
        rgb, star_xy = self.starless_working, self.star_peak_xy
        if self._widefield_starship:
            volume = build_multiplane_nebula(rgb, star_xy=star_xy, fov_y_deg=fov, max_edge=working_edge or 2400,
                                             seed=self.stars.seed,
                                             source_cloud=self.volume if isinstance(self.volume, HdNebulaCloud) else None)
        else:
            depth_range = max(depth.depth_range, hd.depth_range, 1.05 if galaxy else 1.18)
            depth = replace(depth, depth_range=depth_range, cavity_mode=depth.cavity_mode or target == "emission",
                            floating_sky_cut=True)
            hd = replace(hd, depth_range=depth_range, cloud_thickness=max(hd.cloud_thickness, 0.30 if galaxy else 0.36),
                         floating_sky_cut=True, veil_strength=0.0 if galaxy else 0.62)
            depth_input, thickness_input = self.depth_input, self.thickness_input
            if working_edge is not None:
                h, w = rgb.shape[:2]
                scale = working_edge / max(h, w)
                size = max(1, round(w * scale)), max(1, round(h * scale))
                rgb = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)
                if star_xy is not None:
                    star_xy = (star_xy + 0.5) * np.float32((size[0] / w, size[1] / h)) - 0.5
                if depth_input is not None:
                    depth_input = cv2.resize(depth_input, size, interpolation=cv2.INTER_AREA)
                if thickness_input is not None:
                    thickness_input = cv2.resize(thickness_input, size, interpolation=cv2.INTER_AREA)
            check_cancelled(cancel_event)
            volume = build_hd_nebula_cloud(
                rgb, star_xy=star_xy, depth_config=depth, config=hd,
                depth_input=depth_input, thickness_input=thickness_input, local_edits=self.local_edits,
            )
        check_cancelled(cancel_event)
        sources = ()
        if self.gaia_requested and self.wcs_center_radec and self.wcs_fov_deg:
            sources = query_widefield_catalog_stars(*self.wcs_center_radec, inner_fov_deg=self.wcs_fov_deg,
                                                    cache_dir=_ROOT / ".cache" / "gaia", cancel_event=cancel_event)
        check_cancelled(cancel_event)
        stars = augment_starship_corridor_starfield(
            self.stars, aspect=self.aspect, fov_y_deg=fov, seed=self.stars.seed, widefield_sources=sources,
            field_center_radec=self.wcs_center_radec, field_fov_deg=self.wcs_fov_deg, sky_to_image=self.sky_to_image,
            optical=True, **(dict(corridor_z_max=3.2, corridor_count=510, ambient_count=0)
                             if self._widefield_starship else {}),
        )
        check_cancelled(cancel_event)
        if isinstance(volume, MultiplaneNebulaCloud):
            stars = _interleave_canyon_stars(stars, self.stars.count, volume)
        catalog_count = int(np.count_nonzero(stars.source_codes[self.stars.count:]))
        sprites = self.sprites
        if sprites is not None:
            indices = sprites.star_indices
            scale = stars.radii[indices] / self.stars.radii[indices]
            sprites = replace(sprites, positions=stars.positions[indices], half_sizes=sprites.half_sizes * scale)
        return replace(self, volume=volume, stars=stars, sprites=sprites, _native_photometry=False,
                       photo_star_count=self.stars.count,
                       depth_config=depth, hd_config=hd,
                       widefield_catalog_count=catalog_count,
                       build_volume_sec=time.perf_counter() - start)

    @property
    def engine(self) -> str:
        if isinstance(self.volume, GaussianNebulaCloud):
            return "gaussian_cloud"
        if isinstance(self.volume, MultiplaneNebulaCloud):
            return "multiplane_nebula"
        return "hd_cloud" if isinstance(self.volume, HdNebulaCloud) else "volume_r5"

    @property
    def sprite_count(self) -> int:
        return 0 if self.sprites is None else len(self.sprites.star_indices)


def _rgb8(rgb: np.ndarray) -> np.ndarray:
    return np.rint(np.clip(rgb, 0.0, 1.0) * 255.0).astype(np.uint8)


def _interleave_canyon_stars(field: StarField, photo_count: int, cloud: MultiplaneNebulaCloud) -> StarField:
    """Place part of the synthetic corridor population behind and between the sheets."""
    rng = np.random.default_rng(field.seed)
    edges = (-1.9, *(layer.depth_z for layer in cloud.layers))
    count = 24
    indices = slice(photo_count, photo_count + count * (len(edges) - 1))
    depth = rng.uniform(np.repeat(edges[:-1], count) + 0.12, np.repeat(edges[1:], count) - 0.12)
    home_z = default_camera_z(cloud.fov_y_deg)
    scale = 1.0 - depth / home_z
    xy = rng.uniform(-1.0, 1.0, (len(depth), 2)) * (cloud.aspect, 1.0)
    positions = field.positions.copy()
    positions[indices] = np.column_stack((xy * scale[:, None], depth))
    radii = field.radii.copy()
    radii[indices] = rng.uniform(0.005, 0.012, len(depth)) * scale
    return replace(field, positions=positions, radii=radii)


def _srgb_to_linear(rgb: np.ndarray) -> np.ndarray:
    return np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055)**2.4)


_LINEAR_RGB8 = _srgb_to_linear(np.arange(256, dtype=np.float32) / 255.0)


def _build_stage(done: int, stage: str, on_progress: Progress | None, cancel_event: threading.Event | None) -> None:
    if on_progress:
        on_progress(done, 4, stage)
    check_cancelled(cancel_event)


def _volume_star_config(
    image_set: SceneImageSet, grid: VolumeGridConfig | HdCloudConfig, use_gaia: bool, prefer_starnet: bool,
    astrometry_hint: str | None = None, on_progress: Progress | None = None,
    cancel_event: threading.Event | None = None,
) -> tuple[StarSeparationConfig, str | None]:
    check_cancelled(cancel_event)
    hd = isinstance(grid, HdCloudConfig)
    task_cache = _HD_CACHE if hd else _CACHE
    config = StarSeparationConfig(
        fov_y_deg=grid.fov_y_deg, seed=grid.seed, prefer_starnet=prefer_starnet,
        starnet_cache_dir=task_cache / "starnet", min_parallax_snr=1.5 if hd else 3.0,
        deeper_starfield=hd,
    )
    if not use_gaia or image_set.source_path is None:
        return config, None
    solver = None
    _build_stage(0, "astap", on_progress, cancel_event)
    try:
        path = Path(image_set.source_path)
        hint = (astrometry_hint or "").strip()
        if hint:
            center = resolve_target_hint(hint)
        else:
            center = resolve_target_hint(path.stem) or resolve_target_hint(path.parent.name)
        solution = solve_image_wcs(
            path, cache_dir=task_cache / "astap", cancel_event=cancel_event, hint_is_manual=bool(hint and center),
            **({"ra_hint_deg": center[0], "dec_hint_deg": center[1]} if center else {}),
            read_cache_dirs=(_ROOT / ".cache" / "astap", _CACHE / "astap"),
        )
        check_cancelled(cancel_event)
        if solution is None:
            _LOG.warning("No offline WCS solution. Using estimated star depths.")
            return config, None
        solver = solution.solver
        wcs = _scale_wcs(solution.wcs, solution.wcs.pixel_shape, (image_set.width, image_set.height))
        cone = GaiaCone(solution.ra_center_deg, solution.dec_center_deg, solution.fov_radius_deg * 1.05)
        _build_stage(1, "gaia", on_progress, cancel_event)
        cache = GaiaCatalogCache(_ROOT / ".cache" / "gaia")
        sources = cache.load(cone)
        if sources is None:
            sources = GaiaCatalogCache(task_cache / "gaia").load(cone)
        if sources is None:
            # Older runs cached the exact image cone, which already covers the footprint.
            sources = cache.load(GaiaCone(
                solution.ra_center_deg, solution.dec_center_deg, solution.fov_radius_deg,
            ))
    except CancelledError:
        raise
    except Exception as exc:
        detail = (str(exc).splitlines() or [type(exc).__name__])[0][:160]
        _LOG.warning("Astrometry unavailable (%s). Using estimated star depths.", detail)
        return config, solver
    if sources is None:
        try:
            sources = query_gaia_dr3_cone(cone, cache=cache, cancel_event=cancel_event)
        except CancelledError:
            raise
        except Exception as exc:
            _LOG.warning("Gaia DR3 unavailable (%s)", type(exc).__name__)
    hipparcos = None
    if hd:
        check_cancelled(cancel_event)
        try:
            hipparcos = query_hipparcos_cone(cone, cache=HipparcosCatalogCache(task_cache / "hipparcos"),
                                            cancel_event=cancel_event)
        except OSError as exc:
            _LOG.warning("Hipparcos cache unavailable (%s)", type(exc).__name__)
    return replace(config, gaia_wcs=wcs, gaia_sources=sources, hipparcos_sources=hipparcos), solver


def _voyage_wcs(config: StarSeparationConfig) -> dict:
    wcs = config.gaia_wcs
    if wcs is None:
        return {}
    width, height = wcs.pixel_shape
    center = wcs.pixel_to_world((width-1)/2, (height-1)/2).icrs
    matrix = wcs.pixel_scale_matrix
    scale = np.linalg.norm(matrix, axis=0)
    inverse = np.linalg.inv(matrix / scale)
    inverse[1] *= -1  # Raster rows point down in the photo, world Y points up.
    fov = np.degrees(2 * np.arctan(np.radians(scale * (width, height)) / 2))
    return dict(wcs_center_radec=(float(center.ra.deg), float(center.dec.deg)),
                wcs_fov_deg=tuple(fov.tolist()), sky_to_image=tuple(map(tuple, inverse.tolist())))


def _volume_source_paths(path: Path) -> tuple[Path, Path | None, Path | None]:
    if not path.is_dir():
        return path, None, None
    source = _find_layer(path, "composite")
    if source is None:
        raise FileNotFoundError(f"No composite image found in {path}")
    return source, _find_layer(path, "starless"), _find_layer(path, "stars")


def _reconstruct_volume(
    image_set: SceneImageSet,
    reference: np.ndarray,
    grid: VolumeGridConfig,
    *,
    use_gaia: bool,
    prefer_starnet: bool = False,
    astrometry_hint: str | None = None,
    on_progress: Progress | None = None,
    cancel_event: threading.Event | None = None,
) -> tuple[PreparedVolumeScene, int]:
    star_config, solver = _volume_star_config(image_set, grid, use_gaia, prefer_starnet, astrometry_hint,
                                            on_progress, cancel_event)
    _build_stage(2, "separate", on_progress, cancel_event)
    layers = separate_stars_and_nebula(image_set, star_config)
    check_cancelled(cancel_event)
    focus_xy = estimate_salient_focus(layers.starless)
    _build_stage(3, "reconstruct", on_progress, cancel_event)
    start = time.perf_counter()
    volume = build_nebula_volume(layers.starless, grid)
    build_sec = time.perf_counter() - start
    native_photometry = max(reference.shape[:2]) > max(image_set.width, image_set.height)
    if native_photometry:
        _build_stage(3, "detail", on_progress, cancel_event)
        volume = _lift_photo_detail(volume, reference, image_set.composite, layers.starless)
    matched = int(np.count_nonzero(layers.stars.source_codes == GAIA_DR3_DEPTH_SOURCE))
    scene = PreparedVolumeScene(
        image_set.name, reference, volume, layers.stars, focus_xy, solver, matched, build_sec,
        volume.aspect, _native_photometry=native_photometry,
        auto_focus_b_xy=estimate_secondary_focus(layers.starless, focus_xy), starless_working=layers.starless,
        **_voyage_wcs(star_config),
    )
    return scene, len(star_config.gaia_sources or ())


def _reflection_star_depths(cloud: HdNebulaCloud, stars: StarField, xy: np.ndarray) -> StarField:
    """Keep luminous cluster members with their dust, preserving home photometry."""
    x, y = np.rint(xy).astype(np.intp).T
    home = default_camera_z(cloud.fov_y_deg)
    old_z = stars.positions[:, 2]
    sigma_px = stars.radii * len(cloud.main_depth) / (8 * (1 - old_z / home))
    flux = stars.intensities * sigma_px**2
    membership = np.clip((flux - 0.6) / 2.8, 0.0, 1.0)
    membership = membership**2 * (3.0 - 2.0 * membership)
    surface = cloud.front_depth[y, x]
    # Compress unrelated foreground extremes, then anchor the luminous members.
    offset = old_z - surface
    foreground = 0.55 * np.tanh(np.maximum(offset, 0.0) / 0.55)
    z = surface + (1.0 - membership) * (np.minimum(offset, 0.0) + foreground)
    ratio = (home - z) / (home - old_z)
    positions = np.column_stack((stars.positions[:, :2] * ratio[:, None], z))
    return replace(stars, positions=positions, radii=stars.radii * ratio)


def _anchor_reflection_stars(
    cloud: HdNebulaCloud, xy: np.ndarray, source: StarField, sprites: StarSpriteAtlas,
) -> tuple[StarField, StarSpriteAtlas]:
    stars = _reflection_star_depths(cloud, source, xy)
    ids = sprites.star_indices
    scale = stars.radii[ids] / source.radii[ids]
    return stars, replace(sprites, positions=stars.positions[ids], half_sizes=sprites.half_sizes * scale)


def _lift_star_layers(layers: SeparatedScene, photo: np.ndarray) -> SeparatedScene:
    """Transfer the measured PSFs onto the finer grid, keeping native cloud detail outside them."""
    h, w = photo.shape[:2]
    signal = layers.stars_rgb.max(axis=2)
    footprint = cv2.dilate(signal, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    mask = np.clip(cv2.resize(footprint, (w, h), interpolation=cv2.INTER_LINEAR) / .035, 0, 1)
    # Interpolate the measured sky through each PSF without cubic ringing.
    sky = cv2.GaussianBlur(layers.starless, (0, 0), 1)
    sky = cv2.resize(sky, (w, h), interpolation=cv2.INTER_LINEAR)
    stellar = np.maximum(photo - sky, 0) * mask[..., None]
    scale_x, scale_y = w / signal.shape[1], h / signal.shape[0]
    xy = (layers.peak_xy + 0.5) * np.array((scale_x, scale_y)) - 0.5
    positions = layers.stars.positions.copy()
    positions[:, 0] *= scale_x / scale_y
    return replace(layers, starless=photo - stellar, stars_rgb=stellar, peak_xy=xy.astype(np.float32),
                   stars=replace(layers.stars, positions=positions))


def _reconstruct_hd_cloud(
    image_set: SceneImageSet, reference: np.ndarray, config: HdCloudConfig, *,
    use_gaia: bool, prefer_starnet: bool = False, on_progress: Progress | None = None,
    local_edits: Sequence[LocalEdit] = (), depth_preset: str = "auto",
    cavity_mode: bool = False,
    astrometry_hint: str | None = None, depth_input: np.ndarray | None = None, thickness_input: np.ndarray | None = None,
    cancel_event: threading.Event | None = None,
) -> tuple[PreparedVolumeScene, int]:
    # The PSF detector and its inpainting kernels are calibrated in pixels.
    # Keep their angular footprint stable while retaining the finer photo for
    # both the cloud texture and photographic star cutouts.
    detection = image_set
    size = (image_set.width, image_set.height)
    scale = max(size) / _MAX_VOLUME_WORKING_EDGE
    # Reflection clusters need native centroids to keep resolved companions
    # separate from knots in the saturated primary's halo.
    if scale > 1 and depth_preset != "reflection" and image_set.starless is None and image_set.stars is None:
        detector_size = tuple(max(1, round(axis / scale)) for axis in size)
        detection = replace(image_set, composite=cv2.resize(image_set.composite, detector_size,
                                                             interpolation=cv2.INTER_AREA))
    star_config, solver = _volume_star_config(detection, config, use_gaia, prefer_starnet, astrometry_hint,
                                               on_progress, cancel_event)
    _build_stage(2, "separate", on_progress, cancel_event)
    if depth_preset == "galaxy":
        star_config = replace(star_config, preserve_galaxy_core=True)
    layers = separate_stars_and_nebula(detection, star_config)
    check_cancelled(cancel_event)
    if detection is not image_set:
        layers = _lift_star_layers(layers, image_set.composite)
    check_cancelled(cancel_event)
    focus = (estimate_luminous_focus(layers.starless) if depth_preset in ("galaxy", "remnant")
             else estimate_salient_focus(layers.starless))
    _build_stage(3, "reconstruct", on_progress, cancel_event)
    started = time.perf_counter()
    depth_config = NebulaDepthConfig(preset=depth_preset, depth_range=config.depth_range, cavity_mode=cavity_mode)
    stars = layers.stars
    tile_size = 2 * round(32 * max(1.0, scale)) + 1
    # More resolved PSFs need wide cutouts rather than 17px compact cores.
    wide_cutouts = 1536 if scale > 1 else 384
    sprites = extract_star_sprite_atlas(layers.stars_rgb, layers.peak_xy, stars, tile_size=tile_size,
                                        max_sprites=wide_cutouts, fov_y_deg=config.fov_y_deg, compact_tiles=True)
    starless = layers.starless
    stars_image = layers.stars_rgb
    if image_set.starless is None and image_set.stars is None:
        starless = np.minimum(starless + sprites.uncaptured_halo, image_set.composite)
        stars_image = image_set.composite - starless
    sprites = replace(sprites, uncaptured_halo=None)
    check_cancelled(cancel_event)
    cloud = build_hd_nebula_cloud(
        starless, star_xy=layers.peak_xy, config=config, depth_config=depth_config, local_edits=local_edits,
        depth_input=depth_input, thickness_input=thickness_input,
    )
    reflection_source = (stars, sprites) if depth_preset == "reflection" else None
    if reflection_source is not None:
        stars, sprites = _anchor_reflection_stars(cloud, layers.peak_xy, *reflection_source)
    scene = PreparedVolumeScene(
        image_set.name, reference, cloud, stars, focus, solver,
        int(np.count_nonzero(stars.source_codes == GAIA_DR3_DEPTH_SOURCE)),
        time.perf_counter() - started, cloud.aspect, sprites=sprites,
        hipparcos_matched_stars=int(np.count_nonzero(stars.source_codes == HIPPARCOS_DEPTH_SOURCE)),
        auto_focus_b_xy=estimate_secondary_focus(layers.starless, focus),
        depth_input=depth_input, thickness_input=thickness_input, stars_image=_rgb8(stars_image),
        starless_working=starless, star_peak_xy=layers.peak_xy, depth_config=depth_config,
        hd_config=config, local_edits=tuple(local_edits), _reflection_source=reflection_source, **_voyage_wcs(star_config),
    )
    return scene, len(star_config.gaia_sources or ())


def prepare_volume_scene(
    cfg: VolumeSceneConfig, on_progress: Progress | None = None, cancel_event: threading.Event | None = None,
) -> PreparedVolumeScene:
    """Prepare CPU-side volume and stars. Progress receives completed, total and stage."""
    if cfg.engine == "hd_cloud":
        grid = HdCloudConfig(
            depth_range=cfg.depth_range, cloud_thickness=cfg.cloud_thickness,
            depth_samples=cfg.depth_samples, seed=cfg.seed,
        )
        reconstruct = partial(_reconstruct_hd_cloud, local_edits=cfg.local_edits, cavity_mode=cfg.cavity_mode)
    elif cfg.engine == "volume_r5":
        grid = VolumeGridConfig(
            mode=cfg.volume_mode, grid_long_edge=cfg.grid_long_edge, depth_slices=cfg.depth_slices, seed=cfg.seed,
        )
        if cfg.depth_map_path or cfg.thickness_map_path:
            raise ValueError("外部深度图与厚度图需要高清云层引擎")
        reconstruct = _reconstruct_volume
    else:
        raise ValueError(f"Unknown engine: {cfg.engine!r}")
    _build_stage(0, "load", on_progress, cancel_event)
    path = Path(cfg.sample_path).expanduser().resolve()
    source, sample_starless, sample_stars = _volume_source_paths(path)
    working_edge = _hd_working_edge() if cfg.engine == "hd_cloud" else _MAX_VOLUME_WORKING_EDGE
    detail_source = PhotoSource.capture(source) if cfg.engine == "hd_cloud" else None
    composite = load_image_rgb_float32(source, max_dim=working_edge)
    target = cfg.target_type
    if target == "auto":
        source_name = f"{source.name} {path.name}" if path != source else source.name
        target = detect_target_type(composite, source_name)
    if cfg.engine == "hd_cloud":
        reconstruct = partial(reconstruct, depth_preset=TARGET_PROFILES[target].depth_preset)
    height, width = composite.shape[:2]
    layers = {}
    input_paths = [source]
    if not cfg.discover_sample_layers:
        sample_starless = sample_stars = None
    for name, layer in (
        ("starless", cfg.starless_path or sample_starless), ("stars", cfg.stars_path or sample_stars),
    ):
        if layer is None:
            continue
        layer = Path(layer).expanduser().resolve()
        if name == "starless" and cfg.engine == "hd_cloud":
            detail_source = PhotoSource.capture(layer)
        rgb = load_image_rgb_float32(layer, max_dim=working_edge)
        if rgb.shape != composite.shape:
            shrinking = height <= rgb.shape[0] and width <= rgb.shape[1]
            rgb = cv2.resize(rgb, (width, height), interpolation=cv2.INTER_AREA if shrinking else cv2.INTER_LINEAR)
        layers[name] = rgb
        input_paths.append(layer)
    for field, map_path in (("depth_input", cfg.depth_map_path), ("thickness_input", cfg.thickness_map_path)):
        if map_path is not None:
            resolved = Path(map_path).expanduser().resolve()
            plane = cv2.imdecode(np.fromfile(resolved, np.uint8), cv2.IMREAD_UNCHANGED)
            if plane is None or plane.ndim != 2 or plane.dtype not in (np.uint8, np.uint16):
                raise ValueError(f"需要 8 或 16 位灰度图：{resolved.name}")
            normalized = plane.astype(np.float32) / np.iinfo(plane.dtype).max
            resized = cv2.resize(normalized, (width, height), interpolation=cv2.INTER_LINEAR)
            reconstruct = partial(reconstruct, **{field: resized})
            input_paths.append(resolved)
    images = SceneImageSet(path.name if path.is_dir() else path.stem, composite, source_path=str(source), **layers)
    with Image.open(source) as photo:
        photo.thumbnail((3840, 3840), Image.Resampling.LANCZOS)
        reference = np.asarray(photo.convert("RGB"))
    scene, _ = reconstruct(
        images, reference, grid, use_gaia=cfg.use_gaia, prefer_starnet=cfg.prefer_starnet, astrometry_hint=cfg.astrometry_hint,
        on_progress=on_progress, cancel_event=cancel_event,
    )
    check_cancelled(cancel_event)
    scene = replace(
        scene, resolved_target_type=target, gaia_requested=cfg.use_gaia, single_image=not layers,
        residual_star_count=_count_residual_stars(scene.starless_working) if scene.engine == "hd_cloud" and not layers else 0,
        _sample_dir=path if path.is_dir() else None, _input_paths=tuple(input_paths),
        _detail_source=detail_source if not layers or "starless" in layers else None,
    )
    _build_stage(4, "ready", on_progress, cancel_event)
    return scene


def apply_local_edits_to_scene(
    scene: PreparedVolumeScene, local_edits: Sequence[LocalEdit], *, cavity_mode: bool | None = None,
) -> PreparedVolumeScene:
    """Replace the HD cloud geometry using the complete set of edits."""
    if not isinstance(scene.volume, HdNebulaCloud) or scene.starless_working is None:
        raise ValueError("Local edits require a prepared HD cloud scene")
    start = time.perf_counter()
    depth_config = scene.depth_config
    if cavity_mode is not None:
        depth_config = replace(depth_config or NebulaDepthConfig(), cavity_mode=cavity_mode)
    edits = tuple(local_edits)
    cloud = build_hd_nebula_cloud(
        scene.starless_working, star_xy=scene.star_peak_xy, depth_config=depth_config,
        depth_input=scene.depth_input, thickness_input=scene.thickness_input,
        config=scene.volume.config, local_edits=edits, _photometry=scene.volume._photometry,
    )
    stars, sprites = scene.stars, scene.sprites
    if scene._reflection_source is not None:
        stars, sprites = _anchor_reflection_stars(cloud, scene.star_peak_xy, *scene._reflection_source)
    return replace(scene, volume=cloud, stars=stars, sprites=sprites, depth_config=depth_config, local_edits=edits,
                   build_volume_sec=time.perf_counter() - start)


def _count_residual_stars(rgb: np.ndarray | None) -> int:
    if rgb is None:
        return 0
    # Compact high-contrast maxima with a closed falloff in every direction.
    gray = cv2.GaussianBlur(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (0, 0), 1)
    peaks = (gray - cv2.GaussianBlur(gray, (0, 0), 5) > 0.05) & (
        gray == cv2.dilate(gray, np.ones((7, 7), np.uint8)))
    y, x = np.nonzero(peaks)
    ring = np.pad(gray, 5, mode="reflect")
    surround = np.maximum.reduce([ring[y + 5 + dy, x + 5 + dx] for dx, dy in
                                  ((5, 0), (-5, 0), (0, 5), (0, -5), (4, 3), (-4, 3), (4, -3), (-4, -3))])
    candidates = np.zeros(gray.shape, np.uint8)
    keep = gray[y, x] - surround > 0.06
    candidates[y[keep], x[keep]] = 1
    return cv2.connectedComponents(candidates)[0] - 1


def inspect_scene_quality(scene: PreparedVolumeScene, metrics: dict | None = None) -> list[str]:
    metrics = metrics or {}
    warnings = []
    if scene.gaia_requested and not scene.wcs_solver:
        warnings.append("WCS 解析失败，已使用估算星深。可填写天体名或坐标后重新构建。")
    if scene.engine != "gaussian_cloud" and metrics.get("camera_mode") != "starship_voyage":
        psnr = metrics.get("first_frame_psnr_db")
        if psnr is not None and psnr < 34:
            warnings.append(f"首帧 PSNR 偏低（{psnr:.1f} dB）。")
        if metrics.get("max_black_pixels_per_frame", 0) > 0:
            warnings.append("导出画面存在纯黑像素，请检查边界与黑场。")
    if scene.single_image and scene.stars.count < 5:
        warnings.append("单图分离检测到的星点偏少，可导入恒星图。")
    if scene.single_image and scene.residual_star_count >= max(3, scene.stars.count * 0.02):
        warnings.append(f"无星图疑似残留 {scene.residual_star_count} 个亮星点。")
    return warnings


def export_intermediate_maps(scene: PreparedVolumeScene, out_dir: str | Path) -> dict[str, Path]:
    cloud = scene.volume
    if not isinstance(cloud, HdNebulaCloud) or scene.stars_image is None:
        raise ValueError("请先构建高清云层场景")
    directory = Path(out_dir).expanduser().resolve()
    cfg = scene.depth_config
    planes = {
        "starless": _rgb8(scene.starless_working), "stars": scene.stars_image,
        "depth_map": 0.5 + cloud.edited_depth / max(cfg.depth_range, 1e-6),
        "thickness_map": (cloud.edited_thickness - cfg.thickness_min) / max(cfg.thickness_max - cfg.thickness_min, 1e-6),
        "dust_mask": cloud.dust_mask,
    }
    paths = {key: directory / f"{key}.png" for key in planes}
    _check_export_files(scene, directory, (path.name for path in paths.values()))
    directory.mkdir(parents=True, exist_ok=True)
    for key, plane in planes.items():
        if plane.ndim == 2:
            plane = np.rint(np.clip(plane, 0, 1) * 65535).astype(np.uint16)
        _save_png(paths[key], Image.fromarray(plane))
    return paths


def _star_distance_view(scene: PreparedVolumeScene) -> np.ndarray:
    height, width = scene.volume.main_depth.shape
    frame = np.full((height, width, 3), (8, 12, 22), np.uint8)
    stars = scene.stars
    if stars.count:
        z = stars.positions[:, 2]
        far, near = np.percentile(z, (5, 95))
        depth = np.clip((z - far) / max(near - far, 1e-6), 0, 1)
        colors = np.array([(127, 172, 255), (246, 247, 245), (255, 173, 76)])
        palette = np.column_stack([np.interp(depth, [0, 0.5, 1], channel) for channel in colors.T]).astype(int)
        positions = np.rint(scene.star_peak_xy).astype(int)
        indices = np.argsort(stars.source_codes != 0, kind="stable")
        for i in indices:
            position = tuple(positions[i])
            color = palette[i].tolist()
            matched = stars.source_codes[i] != 0
            cv2.circle(frame, position, 4 if matched else 2, color, 1 if matched else -1, cv2.LINE_AA)
    return frame


def render_camera_route(scene: PreparedVolumeScene, camera: CameraExportConfig, frame: np.ndarray,
                        pose: CameraPose | None = None, *,
                        prepared: tuple[CameraPath, tuple[float, float]] | None = None) -> np.ndarray:
    """Draw an oblique projection of the eye positions over the current photographic view."""
    path, focus = prepared if prepared is not None else build_camera_path_for_scene(scene, camera)
    height, width = frame.shape[:2]

    def project(xy):
        uv = _project_focus_uv(xy, width / height, pose)
        return tuple(np.rint(np.clip(uv, -10, 10) * (width - 1, height - 1)).astype(int))
    # Project along a fixed 20-degree incline to make straight Z dollies visible.
    # The home eye is anchored at the image center, even on a cropped preview.
    home_z = path.poses[0].eye[2]
    incline = math.tan(math.radians(20))
    points = np.array([project((x, y + (home_z - z) * incline))
                       for x, y, z in (p.eye for p in path.poses)], np.int32)
    result = frame.copy()
    cv2.polylines(result, [points], False, (68, 222, 211), 2, cv2.LINE_AA)
    for i in (len(points) // 4, 3 * len(points) // 4):
        j = min(i + max(len(points) // 20, 1), len(points) - 1)
        cv2.arrowedLine(result, points[i], points[j], (255, 215, 133), 2, cv2.LINE_AA, tipLength=0.4)
    cv2.circle(result, points[0], 4, (95, 248, 157), -1, cv2.LINE_AA)
    cv2.circle(result, points[-1], 7, (255, 183, 105), 2, cv2.LINE_AA)
    foci = (focus,)
    if camera.camera_mode == "multi_focus":
        foci = resolve_focus_points(camera.focus_points, scene.auto_focus_xy, scene.auto_focus_b_xy, scene.aspect)
    for index, xy in enumerate(foci, 1):
        x, y = project(xy)
        cv2.drawMarker(result, (x, y), (255, 240, 160), cv2.MARKER_CROSS, 15, 2)
        if len(foci) > 1:
            cv2.putText(result, str(index), (x + 8, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (255, 240, 160), 1, cv2.LINE_AA)
    return result


def render_auxiliary_view(scene: PreparedVolumeScene, view_kind: str) -> np.ndarray:
    """Render an image-aligned HD depth or dust diagnostic as uint8 RGB."""
    cloud = scene.volume
    if not isinstance(cloud, HdNebulaCloud):
        raise ValueError("Auxiliary views require an HD cloud scene")
    if view_kind == "depth":
        # Keep the same scale while sculpting so colors show absolute depth changes.
        extent = max(cloud.config.depth_range, 1e-6)
        bgr = cv2.applyColorMap(_rgb8(0.5 + cloud.depth_map / extent), cv2.COLORMAP_INFERNO)
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    if view_kind == "thickness":
        scale = max(cloud.config.cloud_thickness, 1e-6)
        return cv2.cvtColor(_rgb8(cloud.main_thickness / scale), cv2.COLOR_GRAY2RGB)
    if view_kind == "star_distance":
        return _star_distance_view(scene)
    if view_kind == "dust":
        gray = 0.38 * cv2.cvtColor(cloud.underlay_rgb, cv2.COLOR_RGB2GRAY)[..., None]
        amber = np.array((1.0, 0.68, 0.32), dtype=np.float32)
        return _rgb8(gray + cloud.dust_mask[..., None] * (amber - gray))
    raise ValueError(f"Unknown auxiliary view: {view_kind!r}")


def build_camera_path_for_scene(
    scene: PreparedVolumeScene, cam_cfg: CameraExportConfig, *, cancel_event: threading.Event | None = None,
) -> tuple[CameraPath, tuple[float, float]]:
    """Resolve the focus and use the video aspect, including even-pixel rounding."""
    width, height = resolve_output_dimensions(scene.aspect, cam_cfg.aspect_preset, cam_cfg.output_width)
    return _build_camera_path(scene, cam_cfg, width / height, cancel_event=cancel_event)


def _build_camera_path(
    scene: PreparedVolumeScene, cam_cfg: CameraExportConfig, aspect: float, *,
    pullback_scale: float | None = None, cancel_event: threading.Event | None = None,
) -> tuple[CameraPath, tuple[float, float]]:
    if not math.isfinite(cam_cfg.duration_sec) or cam_cfg.duration_sec <= 0 or cam_cfg.fps < 1:
        raise ValueError("duration_sec and fps must be positive")
    count = round(cam_cfg.duration_sec * cam_cfg.fps)
    focus = scene.default_camera_focus(cam_cfg.camera_mode) if cam_cfg.focus_xy is None else cam_cfg.focus_xy
    volume = scene.volume
    if len(focus) != 2 or not all(math.isfinite(value) for value in focus):
        raise ValueError("focus_xy must contain two finite coordinates")
    if not 0.0 <= cam_cfg.dolly_fraction <= 1.0:
        raise ValueError("dolly_fraction must be in [0, 1]")
    if cam_cfg.authored:
        key = cam_cfg.view_keys, cam_cfg.fps, aspect, cam_cfg.camera_mode
        cached = scene._track_plan
        if cached is not None and cached[0] == key:
            return cached[1], focus
        # The lit and unlit volumes have identical frustum bounds. Avoid
        # waiting for scattering and fine textures just to edit the path.
        bounds_mode = "cloud_volume" if cam_cfg.camera_mode in REVEAL_CAMERAS else cam_cfg.camera_mode
        fitted = _scene_for_camera(scene, bounds_mode, cancel_event=cancel_event)
        path = compile_track(cam_cfg.view_keys, cam_cfg.fps, fitted.volume, aspect)
        check_cancelled(cancel_event)
        object.__setattr__(scene, "_track_plan", (key, path))
        return path, focus
    points = cam_cfg.focus_points
    if cam_cfg.camera_mode == "multi_focus":
        points = resolve_focus_points(points, scene.auto_focus_xy, scene.auto_focus_b_xy, scene.aspect)
        focus = points[0]
    common = dict(num_frames=count, fps=cam_cfg.fps, fov_y_deg=volume.fov_y_deg, focus_xy=focus)
    _, framing_scale = _crop_fractions(scene.aspect, aspect)
    if cam_cfg.camera_mode in REVEAL_CAMERAS:
        check_cancelled(cancel_event)
        key = (count, cam_cfg.fps, aspect, tuple(focus), cam_cfg.dolly_fraction, cam_cfg.orbit_deg)
        cached = scene._reveal_plan
        if cached is not None and cached[0] == key:
            return cached[1].path, focus
        fitted = _scene_for_camera(scene, "cloud_volume", cancel_event=cancel_event)
        plan = plan_reveal(
            fitted.volume.local_volume, **common, aspect=aspect, photo_aspect=scene.aspect,
            framing_scale=framing_scale, dolly_fraction=cam_cfg.dolly_fraction,
            orbit_deg=cam_cfg.orbit_deg, cancel_event=cancel_event, reflection=scene.resolved_target_type == "reflection",
        )
        check_cancelled(cancel_event)
        object.__setattr__(scene, "_reveal_plan", (key, plan))
        path = plan.path
    elif cam_cfg.camera_mode in CLOUD_CAMERAS:
        if not isinstance(volume, HdNebulaCloud) or scene.starless_working is None:
            raise ValueError("云间漫游、云体穿行、穿云追光和沉浸穿云需要高清云层，请切换引擎后重新构建场景")
        _, direction = (scene._drift_composition if cam_cfg.focus_xy is None else
                        drift_composition(scene.starless_working, scene.resolved_target_type, focus, focus=focus))
        h, w = volume.main_depth.shape
        col = int(np.clip((1 + focus[0] / volume.aspect) * w / 2, 0, w - 1))
        row = int(np.clip((1 - focus[1]) * h / 2, 0, h - 1))
        path = build_cloud_drift_path(
            **common, aspect=aspect, photo_aspect=scene.aspect, framing_scale=framing_scale,
            dolly_fraction=cam_cfg.dolly_fraction, orbit_deg=cam_cfg.orbit_deg, direction=direction,
            focus_z=0.18 * math.tanh(float(volume.main_depth[row, col]) / 0.25) + 0.08,
        )
    elif cam_cfg.camera_mode == "starship_voyage" and scene._widefield_starship:
        path = build_nebula_canyon_path(**common, sweep_deg=_camera_orbit_deg(scene, cam_cfg), aspect=scene.aspect)
        path = _crop_camera_path(path, framing_scale)
    elif cam_cfg.camera_mode == "starship_voyage":
        galaxy = scene.resolved_target_type == "galaxy"
        path = build_starship_voyage_path(
            **common, sweep_deg=_camera_orbit_deg(scene, cam_cfg),
            elevation_deg=14.0 if galaxy else 9.0,
            penetration_depth=0.0 if galaxy else 0.19 * default_camera_z(volume.fov_y_deg),
        )
        path = _crop_camera_path(path, framing_scale)
    elif cam_cfg.camera_mode == "turntable" and scene.engine == "hd_cloud":
        h, w = volume.main_depth.shape
        col = int(np.clip((1 + focus[0] / volume.aspect) * w / 2, 0, w - 1))
        row = int(np.clip((1 - focus[1]) * h / 2, 0, h - 1))
        path = build_isolated_orbit_path(
            focus_z=float(volume.main_depth[row, col]),
            **common, aspect=aspect, dolly_fraction=cam_cfg.dolly_fraction, orbit_deg=cam_cfg.orbit_deg,
            bounds_min=volume.bounds_min, bounds_max=volume.bounds_max,
            photo_aspect=volume.aspect, framing_scale=framing_scale,
        )
    elif cam_cfg.camera_mode in (*CAMERA_TEMPLATES, "cinematic"):
        focus_b = scene.auto_focus_b_xy if cam_cfg.focus_b_xy is None else cam_cfg.focus_b_xy
        hd = isinstance(volume, HdNebulaCloud)
        path = build_camera_template(
            cam_cfg.camera_mode,
            **common, aspect=aspect, dolly_fraction=cam_cfg.dolly_fraction, orbit_x_deg=cam_cfg.orbit_deg,
            focus_b_xy=focus_b, focus_points=points, focus_aspect=scene.aspect, focus_arc_bows=cam_cfg.focus_arc_bows,
            sweep_deg=cam_cfg.orbit_deg, pullback_scale=pullback_scale,
            bounds_min=volume.bounds_min, bounds_max=volume.bounds_max,
            ray_aligned_bounds=hd, framing_scale=framing_scale,
            photo_aspect=volume.aspect if hd and (
                cam_cfg.aspect_preset != "original" or cam_cfg.camera_mode not in ("cinematic", "elliptical")
            ) else None,
        )
    elif cam_cfg.camera_mode == "interstellar":
        path = build_interstellar_flythrough_path(
            **common, penetration_fraction=cam_cfg.dolly_fraction, look_yaw_deg=cam_cfg.orbit_deg,
        )
        path = _crop_camera_path(path, framing_scale)
    else:
        raise ValueError(f"Unknown camera mode: {cam_cfg.camera_mode!r}")
    return path, focus


def _get_starship_scene(
    scene: PreparedVolumeScene, cancel_event: threading.Event | None = None, *, preview_edge: int | None = None,
) -> PreparedVolumeScene:
    check_cancelled(cancel_event)
    if isinstance(scene.volume, MultiplaneNebulaCloud):
        return scene
    if scene._starship_cached is not None:
        return scene._starship_cached
    # Give preview reconstruction headroom for the feather and geometry filters.
    # Cache it separately so a subsequent still or video can use native detail.
    working_edge = None
    if preview_edge is not None and scene.starless_working is not None:
        candidate = max(256, preview_edge if scene._widefield_starship else 2 * preview_edge)
        source_edge = max(scene.starless_working.shape[:2])
        if candidate < (min(2400, source_edge) if scene._widefield_starship else source_edge):
            working_edge = candidate
    while not scene._starship_lock.acquire(timeout=0.02):
        check_cancelled(cancel_event)
    try:
        check_cancelled(cancel_event)
        if scene._starship_cached is not None:
            return scene._starship_cached
        cached = scene._starship_preview_cached
        if working_edge is not None and cached is not None and cached[0] == working_edge:
            return cached[1]
        built = scene._build_starship_scene(cancel_event, working_edge=working_edge)
        check_cancelled(cancel_event)
        if working_edge is None:
            object.__setattr__(scene, "_starship_cached", built)
            object.__setattr__(scene, "_starship_preview_cached", None)
        else:
            object.__setattr__(scene, "_starship_preview_cached", (working_edge, built))
        return built
    finally:
        scene._starship_lock.release()


def _scene_for_camera(
    scene: PreparedVolumeScene, camera_mode: str, *, cancel_event: threading.Event | None = None,
    preview_edge: int | None = None,
) -> PreparedVolumeScene:
    check_cancelled(cancel_event)
    if camera_mode in REVEAL_CAMERAS:
        grid = scene.volume.local_volume if isinstance(scene.volume, HdNebulaCloud) else None
        immersive = camera_mode == "cloud_immersion"
        if grid is not None and grid.illumination is not None and (grid.detail is not None) == immersive:
            return scene
        fitted = _scene_for_camera(scene, "cloud_volume", cancel_event=cancel_event)
        cache = "_immersion_cached" if immersive else "_lit_cached"
        while not fitted._starship_lock.acquire(timeout=0.02):
            check_cancelled(cancel_event)
        try:
            check_cancelled(cancel_event)
            if getattr(fitted, cache) is None:
                start = time.perf_counter()
                base = fitted.volume.local_volume
                def light(structure):
                    stars, sprites = fitted.stars, fitted.sprites
                    if fitted.resolved_target_type == "reflection":
                        stars, sprites = reflection_members(stars, sprites, fitted.volume, structure.reference)
                    illuminated = illuminate_volume(
                        structure, stars, fitted.aspect, default_camera_z(fitted.volume.fov_y_deg),
                        fitted.resolved_target_type, cancel_event=cancel_event,
                    )
                    return illuminated, stars, sprites

                if immersive:
                    # Photographic bands read only the drift field and original.
                    # Fit them concurrently with the independent 3D transport.
                    with ThreadPoolExecutor(1, thread_name_prefix="cloud-detail") as worker:
                        detail = worker.submit(
                            build_detail, fitted.volume.drift, fitted.resolved_target_type, fitted.volume.config.seed,
                            source=fitted._detail_source, stars_image=fitted.stars_image, cancel_event=cancel_event,
                        )
                        field, stars, sprites = light(reconstruct_volume(
                            fitted.volume, fitted.resolved_target_type, multiscale=True, home_photo=base.home_photo,
                            cancel_event=cancel_event,
                        ))
                        field = replace(field, illumination=replace(field.illumination, unlit=base),
                                        detail=detail.result())
                else:
                    field, stars, sprites = light(base)
                check_cancelled(cancel_event)
                lit = replace(fitted, volume=replace(fitted.volume, local_volume=field), stars=stars, sprites=sprites,
                              build_volume_sec=fitted.build_volume_sec + time.perf_counter() - start)
                object.__setattr__(fitted, cache, lit)
            return getattr(fitted, cache)
        finally:
            fitted._starship_lock.release()
    if camera_mode == "cloud_volume":
        # Both shots share the repaired source and the very same star field.
        # Resolve that dependency before taking the (non-reentrant) fit lock.
        if isinstance(scene.volume, HdNebulaCloud) and scene.volume.local_volume is not None:
            light = scene.volume.local_volume.illumination
            if light is not None:
                return replace(scene, volume=replace(scene.volume, local_volume=light.unlit))
            return scene
        drift = _scene_for_camera(scene, "cloud_drift", cancel_event=cancel_event)
        while not drift._starship_lock.acquire(timeout=0.02):
            check_cancelled(cancel_event)
        try:
            check_cancelled(cancel_event)
            if drift._volume_cached is None:
                start = time.perf_counter()
                grid = reconstruct_volume(drift.volume, drift.resolved_target_type, cancel_event=cancel_event)
                check_cancelled(cancel_event)
                built = replace(drift, volume=replace(drift.volume, local_volume=grid),
                                build_volume_sec=drift.build_volume_sec + time.perf_counter() - start)
                object.__setattr__(drift, "_volume_cached", built)
            return drift._volume_cached
        finally:
            drift._starship_lock.release()
    if camera_mode == "cloud_drift":
        if not isinstance(scene.volume, HdNebulaCloud) or scene.starless_working is None:
            raise ValueError("云间漫游、云体穿行、穿云追光和沉浸穿云需要高清云层，请切换引擎后重新构建场景")
        if scene.volume.local_volume is not None:
            return replace(scene, volume=replace(scene.volume, local_volume=None))
        if scene.volume.drift is not None:
            return scene
        # Material is independent of the lens and playback resolution.
        # A rebuilt/edited scene gets its own lock and empty caches.
        while not scene._starship_lock.acquire(timeout=0.02):
            check_cancelled(cancel_event)
        try:
            check_cancelled(cancel_event)
            if scene._drift_cached is None:
                start = time.perf_counter()
                rgb, sprites = scene.starless_working, scene.sprites
                if (scene.single_image and scene.resolved_target_type in ("emission", "remnant", "reflection")
                        and sprites is not None and len(sprites.star_indices)
                        and scene.stars_image is not None and scene.star_peak_xy is not None):
                    rgb, sprites = recover_cloud_detail(
                        rgb, scene.stars_image, scene.star_peak_xy, scene.stars, sprites,
                        default_camera_z(scene.volume.fov_y_deg), cancel_event=cancel_event,
                        reflection=scene.resolved_target_type == "reflection",
                    )
                field = build_drift_field(rgb, scene.volume, scene.stars, scene.resolved_target_type,
                                          cancel_event=cancel_event)
                check_cancelled(cancel_event)
                measured = None if scene._reflection_source is None else scene._reflection_source[0]
                stars, sprites = drift_stars(scene.stars, sprites, scene.volume, field, measured=measured)
                built = replace(scene, volume=replace(scene.volume, drift=field), stars=stars, sprites=sprites,
                                build_volume_sec=scene.build_volume_sec + time.perf_counter() - start)
                object.__setattr__(scene, "_drift_cached", built)
            return scene._drift_cached
        finally:
            scene._starship_lock.release()
    if camera_mode == "starship_voyage" and not (
        isinstance(scene.volume, MultiplaneNebulaCloud)
        or (isinstance(scene.volume, HdNebulaCloud) and scene.volume.config.floating_sky_cut)
    ):
        return _get_starship_scene(scene, cancel_event, preview_edge=preview_edge)
    return scene


def _camera_orbit_deg(scene: PreparedVolumeScene, config: CameraExportConfig) -> float:
    if config.orbit_deg is not None:
        return config.orbit_deg
    return default_starship_orbit_deg(scene.resolved_target_type)


def _camera_stars(scene: PreparedVolumeScene, camera_mode: str) -> StarField:
    if camera_mode == "interstellar" or (camera_mode == "turntable" and scene.engine == "volume_r5"):
        return augment_surrounding_starfield(
            scene.stars, aspect=scene.aspect, fov_y_deg=scene.volume.fov_y_deg, seed=scene.stars.seed,
        )
    return scene.stars


def _preview_dimensions(video_w: int, video_h: int, long_edge: int) -> tuple[int, int]:
    """Fit both axes inside the preview budget without widening the horizontal ray cone."""
    if video_w >= video_h:
        return long_edge, (long_edge * video_h + video_w - 1) // video_w
    return max(1, long_edge * video_w // video_h), long_edge


def _exposure_config(config, path: CameraPath, index: int, immersive: bool):
    """Use adjacent export poses even when a preview skips intermediate frames."""
    if immersive and 0 < index < path.num_frames - 1:
        return replace(config, shutter_poses=(path.poses[index - 1], path.poses[index + 1]))
    return config


@dataclass
class PreviewSources:
    """Optional ungraded A frames and focus coordinates paired with editable B frames."""

    before: list[np.ndarray] = field(default_factory=list)
    focus_uv: list[tuple[float, float]] = field(default_factory=list)
    # A detail-only edit during playback does not change the neutral reference.
    reference: list[np.ndarray] | None = None


def _preview_sample(renderer, config, pose, focus, camera, sources, cancel_event):
    """Sample one pose. Interactive grading reuses the GPU upload and defers RGB work."""
    frame = renderer.render_frame(pose, config)
    check_cancelled(cancel_event)
    moving = camera.camera_mode in ("dual_focus", "multi_focus")
    if sources is None:
        return _grade_frame(frame, camera.post_process, focus, pose, moving)
    before = frame
    if sources.reference is not None:
        before = sources.reference[len(sources.before)]
    elif isinstance(config, HdCloudRenderConfig) and (config.closeup_sharpen or config.micro_filament):
        neutral = replace(config, closeup_sharpen=0., micro_filament=0.)
        before = renderer.render_frame(pose, neutral)
        check_cancelled(cancel_event)
    sources.before.append(before)
    xy = pose.target[:2] if moving else focus
    sources.focus_uv.append(_project_focus_uv(xy, frame.shape[1] / frame.shape[0], pose))
    return frame


def _render_preview_with_pose(
    scene: PreparedVolumeScene, cam_cfg: CameraExportConfig, progress_t: float, preview_width: int = 960,
    *, cancel_event: threading.Event | None = None, sources: PreviewSources | None = None, session=None,
) -> tuple[np.ndarray, CameraPose]:
    if not 0.0 <= progress_t <= 1.0 or preview_width < 1:
        raise ValueError("progress_t must be in [0, 1] and preview_width must be positive")
    check_cancelled(cancel_event)
    video_w, video_h = resolve_output_dimensions(scene.aspect, cam_cfg.aspect_preset, cam_cfg.output_width)
    video_aspect = video_w / video_h
    path, focus = _build_camera_path(scene, cam_cfg, video_aspect, cancel_event=cancel_event)
    width, height = _preview_dimensions(video_w, video_h, preview_width)
    index = round(progress_t * (path.num_frames - 1))
    pose = path.poses[index]
    scene = _scene_for_camera(scene, cam_cfg.camera_mode, cancel_event=cancel_event)
    stars = _camera_stars(scene, cam_cfg.camera_mode)
    def upload():
        return preview_renderer(scene, stars, width, height, lightweight=False,
                                post_process=cam_cfg.post_process, camera_mode=cam_cfg.camera_mode,
                                cancel_event=cancel_event)

    def draw(renderer, config):
        if isinstance(config, HdCloudRenderConfig):
            config = replace(config, closeup_sharpen=cam_cfg.post_process.closeup_sharpen,
                             micro_filament=cam_cfg.post_process.micro_filament)
        exposure = _exposure_config(config, path, index, cam_cfg.camera_mode == "cloud_immersion")
        pair = PreviewSources() if sources is not None else None
        rgb = _preview_sample(renderer, exposure, pose, focus, cam_cfg, pair, cancel_event)
        return rgb, pair.before[0] if pair else None, pair.focus_uv[0] if pair else None

    if session is None:
        with upload() as handle:
            frame, before, uv = draw(*handle)
    else:
        key = cam_cfg, index, sources is not None
        frame, before, uv = session.sample(scene, (width, height, cam_cfg.camera_mode), key, upload, draw, cancel_event)
    check_cancelled(cancel_event)
    if sources is not None:
        sources.before.append(before)
        sources.focus_uv.append(uv)
    return frame, pose


def _grade_frame(
    frame: np.ndarray, config: PostProcessConfig, focus: tuple[float, float], pose: CameraPose, dual_focus: bool,
) -> np.ndarray:
    if config.dof_strength:
        focus_uv = _project_focus_uv(pose.target[:2] if dual_focus else focus, frame.shape[1] / frame.shape[0], pose)
        return apply_post_process(frame, config, focus_uv=focus_uv)
    return apply_post_process(frame, config)


def render_single_preview_frame(
    scene: PreparedVolumeScene, cam_cfg: CameraExportConfig, progress_t: float, preview_width: int = 960,
) -> np.ndarray:
    """Render one uint8 RGB frame with preview_width as the long-edge limit."""
    frame, _ = _render_preview_with_pose(scene, cam_cfg, progress_t, preview_width)
    return frame


def render_preview_sequence(
    scene: PreparedVolumeScene, cam_cfg: CameraExportConfig, *, preview_width: int = _DEFAULT_PREVIEW_EDGE, max_frames: int = 360,
    on_progress: Progress | None = None, cancel_event: threading.Event | None = None,
    sources: PreviewSources | None = None,
    on_sample: Callable | None = None, start_fraction: float = 0.,
) -> tuple[list[np.ndarray], float]:
    """Render RGB8 samples of the export path and return their real-time playback rate.

    With sources, frames include renderer detail only, for live RGB grading.
    A cancelled render returns an empty sequence and zero FPS. When a cancel
    event is supplied, native work and progress callbacks run on a worker.
    """
    if preview_width < 2 or max_frames < 1:
        raise ValueError("preview_width must be at least 2 and max_frames must be positive")
    try:
        check_cancelled(cancel_event)
        if cancel_event is None:
            return _render_preview_sequence(scene, cam_cfg, preview_width, max_frames, on_progress, cancel_event, sources, on_sample, start_fraction)

        # A GPU upload/readback or native image operation can be in flight
        # when stopped. Let the same thread finish it and release its resources.
        result = Future()
        done = threading.Event()

        def render() -> None:
            try:
                result.set_result(_render_preview_sequence(
                    scene, cam_cfg, preview_width, max_frames, on_progress, cancel_event, sources, on_sample, start_fraction,
                ))
            except BaseException as exc:
                result.set_exception(exc)
            finally:
                done.set()

        threading.Thread(target=render, name="deepskycraft-preview", daemon=True).start()
        while not done.wait(0.02):
            check_cancelled(cancel_event)
        check_cancelled(cancel_event)
        return result.result()
    except CancelledError:
        return [], 0


def _render_preview_sequence(
    scene: PreparedVolumeScene, cam_cfg: CameraExportConfig, preview_width: int, max_frames: int,
    on_progress: Progress | None, cancel_event: threading.Event | None, sources: PreviewSources | None = None,
    on_sample: Callable | None = None, start_fraction: float = 0.,
) -> tuple[list[np.ndarray], float]:
    check_cancelled(cancel_event)
    if on_progress and cam_cfg.camera_mode in REVEAL_CAMERAS:
        on_progress(0, 1, "plan_reveal")
    path, focus = build_camera_path_for_scene(scene, cam_cfg, cancel_event=cancel_event)
    video_w, video_h = resolve_output_dimensions(scene.aspect, cam_cfg.aspect_preset, cam_cfg.output_width)
    width, height = _preview_dimensions(video_w, video_h, preview_width)
    # Bound both RGB buffers on large monitors. Never sample more slots
    # than the encoded path has distinct frames.
    per_frame = width * height * 3 * (2 if sources is not None else 1)
    budget = max(2, 384 * 1024**2 // per_frame)
    count = min(max_frames, path.num_frames, budget, max(20, round(cam_cfg.duration_sec * 24)))
    indices = preview_indices(cam_cfg, count)
    count = len(indices)
    first = (int(np.argmin(np.abs(indices - start_fraction * (path.num_frames - 1))))
             if 0 < start_fraction < 1 else 0)
    check_cancelled(cancel_event)
    if on_progress:
        on_progress(0, count, "lighting" if cam_cfg.camera_mode in REVEAL_CAMERAS else "upload")
    scene = _scene_for_camera(scene, cam_cfg.camera_mode, cancel_event=cancel_event, preview_edge=None if cam_cfg.authored else preview_width)
    check_cancelled(cancel_event)
    if on_progress and cam_cfg.camera_mode in REVEAL_CAMERAS:
        on_progress(0, count, "upload")
    stars = _camera_stars(scene, cam_cfg.camera_mode)
    check_cancelled(cancel_event)
    with preview_renderer(scene, stars, width, height, post_process=cam_cfg.post_process,
                          camera_mode=cam_cfg.camera_mode, cancel_event=cancel_event) as (renderer, config):
        frames = [None] * count
        if sources is not None:
            sources.before[:] = [None] * count
            sources.focus_uv[:] = [None] * count
        for done in range(1, count+1):
            check_cancelled(cancel_event)
            slot = (first + done - 1) % count
            index = indices[slot]
            pose = path.poses[index]
            exposure = _exposure_config(config, path, index, cam_cfg.camera_mode == "cloud_immersion")
            pair = PreviewSources() if sources is not None else None
            if pair is not None and sources.reference is not None:
                pair.reference = [sources.reference[slot]]
            frames[slot] = _preview_sample(renderer, exposure, pose, focus, cam_cfg, pair, cancel_event)
            if sources is not None:
                sources.before[slot] = pair.before[0]
                sources.focus_uv[slot] = pair.focus_uv[0]
            check_cancelled(cancel_event)
            if on_sample:
                on_sample(slot, count, frames[slot])
            if on_progress:
                on_progress(done, count, "render")
    check_cancelled(cancel_event)
    return frames, count / cam_cfg.duration_sec


def _hd_render_config(
    width: int, height: int, post_process: PostProcessConfig, *,
    floating_mode: bool = False, photo_star_count: int = 0,
) -> HdCloudRenderConfig:
    return HdCloudRenderConfig(width, height, calibrate_sprite_flux=True,
                               closeup_sharpen=post_process.closeup_sharpen, micro_filament=post_process.micro_filament,
                               floating_mode=floating_mode, photo_star_count=photo_star_count)


@contextmanager
def preview_renderer(scene: PreparedVolumeScene, stars: StarField, width: int, height: int, *, lightweight=True,
                     native_textures=False, post_process: PostProcessConfig = PostProcessConfig(), camera_mode: str = "",
                     cancel_event: threading.Event | None = None):
    """Upload once and hold the scene until the consumer releases its preview session."""
    check_cancelled(cancel_event)
    volume = scene.volume
    upload_options = {}
    if isinstance(volume, HdNebulaCloud) and lightweight:
        # Filter the GPU input planes once. At preview resolution this also
        # avoids supersampling and resizing every frame for flux calibration.
        photo_h, photo_w = volume.main_depth.shape
        scale = min(1.0, max(width / photo_w, height / photo_h))
        textures = {}
        if scale < 1.0 and not native_textures:
            size = (max(1, round(photo_w * scale)), max(1, round(photo_h * scale)))
            if volume.drift is not None:
                textures["drift"] = volume.drift.resized(size)
            for name in ("underlay_rgb", "foreground_rgb", "foreground_alpha", "dust_transmittance",
                         "main_depth", "main_thickness", "front_depth", "front_thickness"):
                check_cancelled(cancel_event)
                textures[name] = cv2.resize(getattr(volume, name), size, interpolation=cv2.INTER_AREA)
            if volume.config.floating_sky_cut:
                for name in ("underlay_rgb", "foreground_rgb", "foreground_alpha", "dust_transmittance"):
                    plane = textures[name]
                    border = 1.0 if name == "dust_transmittance" else 0.0
                    plane[[0, -1]] = border
                    plane[:, [0, -1]] = border
                if volume.veil_rgb is not None:
                    veil_rgb = cv2.resize(volume.veil_rgb, size, interpolation=cv2.INTER_AREA)
                    veil_alpha = cv2.resize(volume.veil_alpha, size, interpolation=cv2.INTER_AREA)
                    for plane in (veil_rgb, veil_alpha):
                        plane[[0, -1]] = 0
                        plane[:, [0, -1]] = 0
                    textures["_photometry"] = replace(volume._photometry, veil_rgb=veil_rgb, veil_alpha=veil_alpha)
        quality = replace(
            volume.config, mesh_long_edge=min(volume.config.mesh_long_edge, 112),
            depth_samples=min(volume.config.depth_samples, 8), foreground_samples=min(volume.config.foreground_samples, 4),
        )
        volume = replace(volume, config=quality, **textures)
    if isinstance(volume, HdNebulaCloud):
        upload_args = (volume, stars, scene.sprites)
        renderer_type = WgpuHdCloudRenderer
        render_config = _hd_render_config(width, height, post_process,
                                          floating_mode=volume.config.floating_sky_cut,
                                          photo_star_count=scene.photo_star_count)
    elif isinstance(volume, MultiplaneNebulaCloud):
        upload_args = (volume, stars, scene.sprites)
        renderer_type = WgpuMultiplaneRenderer
        render_config = MultiplaneRenderConfig(width, height)
        if lightweight and not native_textures:
            upload_options["texture_edge"] = max(width, height)
    elif isinstance(volume, GaussianNebulaCloud):
        upload_args = (volume, stars)
        renderer_type = WgpuGaussianRenderer
        render_config = GaussianRenderConfig(width, height)
    else:
        upload_args = (volume, stars)
        renderer_type = WgpuVolumeRenderer
        render_config = VolumeRenderConfig(width, height, step_count=96) if lightweight else VolumeRenderConfig(width, height)
    check_cancelled(cancel_event)
    with renderer_type() as renderer:
        check_cancelled(cancel_event)
        renderer.upload_scene(*upload_args, **upload_options)
        check_cancelled(cancel_event)
        yield renderer, render_config


def _crop_reference(
    reference: np.ndarray, source_aspect: float, size: tuple[int, int],
) -> np.ndarray:
    image = Image.fromarray(reference)
    crop_x, crop_y = _crop_fractions(source_aspect, size[0] / size[1])
    x = (1.0 - crop_x) * image.width / 2.0
    y = (1.0 - crop_y) * image.height / 2.0
    return np.asarray(image.resize(
        size, Image.Resampling.LANCZOS, box=(x, y, image.width - x, image.height - y),
    ))


def _share_video_name(master: Path, size: tuple[int, int], requested: bool) -> str | None:
    return f"{master.stem}_share_1080p.mp4" if requested and max(size) > 1920 else None


def _add_share_video(
    metrics: dict[str, object], master: Path, size: tuple[int, int], requested: bool,
) -> None:
    if name := _share_video_name(master, size, requested):
        metrics["share_video_path"] = str(transcode_share_video(master, master.with_name(name)))


def _check_output_directory(out_dir: Path, sample_dir: Path | None) -> None:
    if out_dir.is_relative_to(Path("E:/photo_out/0-深空天体").resolve()):
        raise ValueError("原始照片目录只读")
    if (sample_dir and out_dir.is_relative_to(sample_dir)) or out_dir.is_relative_to(
        (_ROOT / "datasets/samples").resolve()
    ):
        raise ValueError("Output directory must be outside the read-only sample directories")


def _check_video_output_dir(scene: PreparedVolumeScene, out_dir: Path) -> None:
    _check_output_directory(out_dir, scene._sample_dir)


def _check_export_files(scene: PreparedVolumeScene, directory: Path, names: Iterable[str]) -> None:
    """Check the entire output set before rendering. Resolve only the parent, never a final link."""
    directory = directory.resolve()
    _check_video_output_dir(scene, directory)
    inputs = {source.resolve() for source in scene._input_paths}
    for name in names:
        if not name or Path(name).name != name or name == "..":
            raise ValueError(f"无效的导出文件名：{name}")
        path = directory / name
        if path in inputs:
            raise ValueError(f"导出不能覆盖输入素材：{name}")
        try:
            info = path.lstat()
        except FileNotFoundError:
            continue
        if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1
                or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
                or path.resolve() in inputs):
            raise ValueError(f"导出不能覆盖输入素材、链接或特殊文件：{name}")


def _save_png(path: Path, image: Image.Image) -> None:
    # A long render leaves time for a link to appear after preflight. Replace
    # the directory entry instead of opening an existing file for writing.
    with NamedTemporaryFile(dir=path.parent, prefix=".frame-", suffix=".png", delete=False) as file:
        temporary = Path(file.name)
    try:
        image.save(temporary, format="PNG")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


_CANYON_LAYER_FILES = ("layer_0_deep.png", "layer_1_cool.png", "layer_2_warm.png", "layer_3_dust.png")


def _voyage_frames(count: int) -> tuple[int, ...]:
    return tuple(round(index / 359 * (count - 1)) for index in (0, 140, 240, 359))


def _video_frame_files(
    sample_name: str, count: int, *, starship: bool, multiplane: bool,
) -> tuple[dict[str, int], str | None]:
    peak = count // 2
    indices = _voyage_frames(count) if starship else (0, count // 4, peak, 3 * count // 4)
    frames = {f"frame_{index:03d}.png": index for index in indices}
    if not starship:
        frames["frame_last.png"] = count - 1
    crop = f"cygnus_wall_crop_f{peak:03d}.png" if not multiplane and sample_name.casefold() == "ngc7000" else None
    return frames, crop


def export_scene_video(
    scene: PreparedVolumeScene, cam_cfg: CameraExportConfig, on_progress: Progress | None = None,
    *, cancel_event: threading.Event | None = None,
) -> dict[str, object]:
    """Encode H.264 and save key frames and metrics in the selected directory."""
    check_cancelled(cancel_event)
    out_dir = Path(cam_cfg.out_dir).expanduser().resolve()
    _check_video_output_dir(scene, out_dir)
    size = resolve_output_dimensions(scene.aspect, cam_cfg.aspect_preset, cam_cfg.output_width)
    if on_progress and cam_cfg.camera_mode in REVEAL_CAMERAS:
        on_progress(0, 1, "plan_reveal")
    path, focus = _build_camera_path(scene, cam_cfg, size[0] / size[1], cancel_event=cancel_event)
    reveal = scene._reveal_plan
    if on_progress and cam_cfg.camera_mode in REVEAL_CAMERAS:
        on_progress(0, path.num_frames, "lighting")
    scene = _scene_for_camera(scene, cam_cfg.camera_mode, cancel_event=cancel_event)
    starship = cam_cfg.camera_mode == "starship_voyage"
    multiplane = isinstance(scene.volume, MultiplaneNebulaCloud)
    master_name = f"{scene.sample_name}_flythrough.mp4"
    master = out_dir / master_name
    share_name = _share_video_name(master, size, cam_cfg.also_export_1080p)
    frames, crop = _video_frame_files(scene.sample_name, path.num_frames, starship=starship, multiplane=multiplane)
    names = [master_name, "metrics.json", *frames]
    if crop:
        names.append(crop)
    if share_name:
        names.append(share_name)
    if multiplane:
        names.extend(("summary.json", *_CANYON_LAYER_FILES))
    _check_export_files(scene, out_dir, names)
    reference = _crop_reference(scene.reference_preview, scene.aspect, size)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics = _render_volume_video(
        out_dir, scene.sample_name, reference, scene.volume, _camera_stars(scene, cam_cfg.camera_mode), path,
        center_peak_crop=cam_cfg.camera_mode != "turntable",
        native_photometry=scene._native_photometry, sprites=scene.sprites, on_progress=on_progress,
        post_process=cam_cfg.post_process, focus_xy=focus, dual_focus=cam_cfg.camera_mode in ("dual_focus", "multi_focus"),
        starship=starship, photo_star_count=scene.photo_star_count,
        cancel_event=cancel_event,
    )
    metrics.update(
        camera_mode=cam_cfg.camera_mode, dolly_fraction=cam_cfg.dolly_fraction, orbit_deg=_camera_orbit_deg(scene, cam_cfg),
        aspect_preset=cam_cfg.aspect_preset,
        engine=scene.engine, resolved_volume_mode=(scene.engine if isinstance(scene.volume, (HdNebulaCloud, MultiplaneNebulaCloud))
                                                  else scene.volume.mode),
        focus_xy=focus, wcs_solver=scene.wcs_solver,
        gaia_matched_stars=scene.gaia_matched_stars, build_volume_sec=scene.build_volume_sec,
        hipparcos_matched_stars=scene.hipparcos_matched_stars,
        video_path=str(master),
    )
    if isinstance(scene.volume, HdNebulaCloud) and scene.volume.local_volume is not None:
        z, h, w, _ = scene.volume.local_volume.voxels.shape
        metrics.update(local_volume_xyz=[w, h, z], inferred_hidden_regions=True)
        detail = scene.volume.local_volume.detail
        if detail is not None:
            metrics.update(cloud_material=detail.target, detail_size=list(detail.bands.shape[1::-1]),
                           native_detail_size=list(detail.native.shape[1::-1]) if detail.native.size > 1 else None,
                           detail_supports=["cloud", "strand", "near"])
        if cam_cfg.camera_mode in REVEAL_CAMERAS:
            if not cam_cfg.authored:
                metrics["planned_orbit_deg"] = float(np.clip(cam_cfg.orbit_deg, -40., 40.))
        light = scene.volume.local_volume.illumination
        if light is not None:
            metrics.update(
                light_positions=[s.xyz for s in light.sources], scattering_g=[s.g for s in light.sources],
                single_scattering_albedo=light.albedo, min_eye_z=min(p.eye[2] for p in path.poses),
                min_fov_y=min(p.fov_y_deg for p in path.poses), max_fov_y=max(p.fov_y_deg for p in path.poses),
            )
            if reveal is not None and reveal[1].path is path:
                plan = reveal[1]
                metrics.update(reveal_direction=plan.direction, foreground_xy=plan.foreground_xy,
                               candidate_count=plan.candidate_count,
                               clearance_scale=plan.clearance_scale, predicted_visibility_gain=plan.visibility_gain)
    if cam_cfg.authored:
        metrics["camera_track_keys"] = len(cam_cfg.view_keys)
    if cam_cfg.camera_mode == "starship_voyage":
        metrics.update(widefield_catalog_count=scene.widefield_catalog_count, photo_star_count=scene.photo_star_count)
    if multiplane:
        yaw = [math.degrees(math.atan2(p.target[0] - p.eye[0], p.eye[2] - p.target[2])) for p in path.poses]
        metrics["effective_yaw_span_deg"] = max(yaw) - min(yaw)
    if cam_cfg.camera_mode == "dual_focus":
        metrics["focus_b_xy"] = scene.auto_focus_b_xy if cam_cfg.focus_b_xy is None else cam_cfg.focus_b_xy
    if on_progress and share_name:
        on_progress(path.num_frames, path.num_frames, "transcode")
    check_cancelled(cancel_event)
    if share_name:
        _check_export_files(scene, out_dir, (share_name,))
        _add_share_video(metrics, master, size, cam_cfg.also_export_1080p)
    atomic_write_json(out_dir / "metrics.json", metrics)
    if multiplane:
        _save_canyon_summary(out_dir, scene, path, reference, metrics, cancel_event)
    if on_progress:
        on_progress(path.num_frames, path.num_frames, "done")
    return metrics


def _save_canyon_summary(
    out_dir: Path, scene: PreparedVolumeScene, path: CameraPath, reference: np.ndarray, metrics: dict,
    cancel_event: threading.Event | None,
) -> None:
    cloud = scene.volume
    height, width = reference.shape[:2]
    source_luma = cv2.cvtColor(reference, cv2.COLOR_RGB2GRAY)
    source_sky = source_luma <= np.percentile(source_luma, 10)
    frames = _voyage_frames(path.num_frames)
    keyframes = {}
    for index in dict.fromkeys(frames):
        check_cancelled(cancel_event)
        name = f"frame_{index:03d}.png"
        with Image.open(out_dir / name) as image:
            rgb = np.asarray(image)
        black = np.all(rgb == 0, axis=2)
        rim = np.concatenate((black[0], black[-1], black[1:-1, 0], black[1:-1, -1]))
        luma_dn = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        luma = luma_dn.astype(np.float32) / 255.0
        dx = cv2.Sobel(luma, cv2.CV_32F, 1, 0, scale=0.125)
        dy = cv2.Sobel(luma, cv2.CV_32F, 0, 1, scale=0.125)
        keyframes[name] = {"black_border_pixels": int(rim.sum()), "sobel_mean": float(cv2.magnitude(dx, dy).mean()),
                           "faintest_decile_median_dn": float(np.percentile(luma_dn, 5))}
        if index == 0:
            launch_sky = float(np.median(luma_dn[source_sky]))

    # Compare projections of the same home-ray probes on all four sheets.
    # Their relative displacement removes the shared camera translation.
    start, end = frames[1:3]
    samples = np.linspace(0.04, 0.96, 33)
    uv = np.stack(np.meshgrid(samples, samples), axis=-1).reshape(-1, 2)
    transforms = []
    for index in (start, end):
        pose = path.poses[index]
        transforms.append(perspective(pose.fov_y_deg, width / height, pose.near, pose.far, z_zero_to_one=True)
                          @ look_at(pose.eye, pose.target, pose.up))
    shifts, visible = {}, {}
    home_z = default_camera_z(cloud.fov_y_deg)
    for layer, filename in zip(cloud.layers, _CANYON_LAYER_FILES, strict=True):
        check_cancelled(cancel_event)
        thumb = Image.fromarray(_rgb8(np.dstack((layer.rgb, layer.alpha))))
        thumb.thumbnail((480, 480), Image.Resampling.LANCZOS)
        _save_png(out_dir / filename, thumb)
        h, w = layer.relief.shape
        relief = layer.relief[np.rint(uv[:, 1] * (h - 1)).astype(int), np.rint(uv[:, 0] * (w - 1)).astype(int)]
        z = layer.depth_z + relief
        world = np.column_stack(((2.0 * uv[:, 0] - 1.0) * cloud.aspect * (1.0 - z / home_z),
                                 (1.0 - 2.0 * uv[:, 1]) * (1.0 - z / home_z), z, np.ones_like(z)))
        clips = [world @ transform.T for transform in transforms]
        ndc = [clip[:, :2] / np.maximum(clip[:, 3:], path.poses[i].near) for i, clip in zip((start, end), clips)]
        shifts[layer.name] = (ndc[1] - ndc[0]) * (width / 2, -height / 2)
        visible[layer.name] = np.logical_and.reduce([
            (clip[:, 3] > path.poses[i].near) & (np.abs(points).max(axis=1) <= 1.0)
            for i, clip, points in zip((start, end), clips, ndc)
        ])
    pairs = {}
    for front, back in (("front_dust", "warm_ridge"), ("front_dust", "cool_cavity"), ("warm_ridge", "cool_cavity")):
        shared = visible[front] & visible[back]
        delta = (shifts[front] - shifts[back])[shared]
        pairs[f"{front}_vs_{back}"] = {"shared_visible_probes": int(shared.sum()),
                                      "median_relative_shift_px": float(np.median(np.linalg.norm(delta, axis=1))) if len(delta) else None}
    deep = cloud.layers[0]
    z_min, z_max = deep.depth_z + float(deep.relief.min()), deep.depth_z + float(deep.relief.max())
    half_height = 1.0 - z_min / home_z
    low, high = (-cloud.aspect * half_height, -half_height, z_min), (cloud.aspect * half_height, half_height, z_max)
    launch, arrival = path.poses[0], path.poses[-1]
    summary = {
        **metrics, "is_widefield_nebula": True, "use_gaia": scene.gaia_requested, "keyframes": keyframes,
        "layer_depths_z": {layer.name: layer.depth_z for layer in cloud.layers},
        "camera": {"launch_z_over_home_z": launch.eye[2] / home_z, "end_z_over_home_z": arrival.eye[2] / home_z,
                   "effective_yaw_span_deg": metrics["effective_yaw_span_deg"],
                   "base_inside_original_photo_all_frames": _poses_within_frustum(path.poses, width / height, low, high, -1e-6, home_z)},
        "launch_dark_sky": {"mask": "faintest luminance decile of the source at matching photo coordinates",
                            "source_median_dn": float(np.median(source_luma[source_sky])), "launch_median_dn": launch_sky},
        "parallax": {"frames": [start, end], "method": "projected shared home-ray probes on the displaced layers", "pairs": pairs},
    }
    atomic_write_json(out_dir / "summary.json", summary)


def _lift_photo_detail(
    volume: NebulaVolume, reference: np.ndarray, composite: np.ndarray, starless: np.ndarray,
) -> NebulaVolume:
    """Keep native luminance detail on the existing world-projected texture."""
    width, height = reference.shape[1::-1]
    size = (width, height)
    luma = cv2.transform(_srgb_to_linear(composite), _LUMA_BT709)
    working_luma = cv2.resize(luma, size, interpolation=cv2.INTER_LANCZOS4)
    native_luma = cv2.transform(_LINEAR_RGB8[reference], _LUMA_BT709)
    contrast = (native_luma + 0.002) / (np.maximum(working_luma, 0.0) + 0.002)
    # Suppress this detail around separated stars so they move only in 3D.
    star_mask = np.max(np.abs(composite - starless), axis=2)
    star_mask = cv2.resize(star_mask, size, interpolation=cv2.INTER_LINEAR)
    detail_weight = np.clip(1.0 - star_mask / 0.04, 0.0, 1.0)
    detail = cv2.resize(volume.photo_detail, size, interpolation=cv2.INTER_LINEAR)
    detail *= 1.0 + detail_weight * np.clip(contrast - 1.0, -0.5, 1.0)
    return replace(volume, photo_detail=detail)


def _calibrate_native_star_flux(
    renderer: WgpuVolumeRenderer, volume: NebulaVolume, stars: StarField,
    home: CameraPose, config: VolumeRenderConfig, reference: np.ndarray,
) -> StarField:
    """Fit stellar emission to native aperture samples through the home-view dust."""
    x, y, z = stars.positions.T
    camera_z = home.eye[2]
    visible = np.flatnonzero(z < camera_z - home.near)
    pixels_per_unit = (0.5 * config.height * default_camera_z(home.fov_y_deg)) / (camera_z - z[visible])
    px = np.rint((config.width - 1) / 2 + x[visible] * pixels_per_unit).astype(np.intp)
    py = np.rint((config.height - 1) / 2 - y[visible] * pixels_per_unit).astype(np.intp)
    on_image = (0 <= px) & (px < config.width) & (0 <= py) & (py < config.height)
    indices = visible[on_image]
    if not indices.size:
        return stars

    # Sample a small aperture around each working-resolution detection.
    offsets = np.arange(-3, 4)
    cols = np.clip(px[on_image, None, None] + offsets[None, None, :], 0, config.width - 1)
    rows = np.clip(py[on_image, None, None] + offsets[None, :, None], 0, config.height - 1)
    renderer.upload_scene(volume)
    nebula = _LINEAR_RGB8[renderer.render_frame(home, config)[rows, cols]]
    renderer.upload_scene(volume, stars)
    prediction = np.maximum(_LINEAR_RGB8[renderer.render_frame(home, config)[rows, cols]] - nebula, 0.0)
    observed = np.maximum(_LINEAR_RGB8[reference[rows, cols]] - nebula, 0.0)
    power = np.sum(prediction**2, axis=(1, 2, 3))
    gain = np.divide(
        np.sum(prediction * observed, axis=(1, 2, 3)), power,
        out=np.ones_like(power), where=power > 1e-8,
    )
    # The shader linearizes the fitted sRGB peaks before adding emission.
    peak = stars.colors[indices] * stars.intensities[indices, None]
    linear_peak = _srgb_to_linear(peak) * np.clip(gain[:, None], 0.4, 8.0)
    peak = np.where(linear_peak <= 0.0031308, 12.92 * linear_peak,
                    1.055 * linear_peak**(1 / 2.4) - 0.055)
    intensities, colors = stars.intensities.copy(), stars.colors.copy()
    intensities[indices] = peak.max(axis=1)
    colors[indices] = peak / intensities[indices, None]
    return replace(stars, intensities=intensities, colors=colors)


def _render_volume_video(
    out_dir: Path,
    sample_name: str,
    reference: np.ndarray,
    volume: NebulaVolume | HdNebulaCloud | GaussianNebulaCloud | MultiplaneNebulaCloud,
    stars: StarField,
    path: CameraPath,
    *,
    center_peak_crop: bool = False,
    native_photometry: bool = False,
    sprites: StarSpriteAtlas | None = None,
    on_progress: Progress | None = None,
    post_process: PostProcessConfig = PostProcessConfig(),
    focus_xy: tuple[float, float] = (0.0, 0.0),
    dual_focus: bool = False,
    starship: bool = False,
    photo_star_count: int = 0,
    cancel_event: threading.Event | None = None,
) -> dict[str, object]:
    check_cancelled(cancel_event)
    height, width = reference.shape[:2]
    hd = isinstance(volume, HdNebulaCloud)
    immersive = hd and volume.local_volume is not None and volume.local_volume.detail is not None
    multiplane = isinstance(volume, MultiplaneNebulaCloud)
    if hd:
        config = _hd_render_config(width, height, post_process, floating_mode=starship, photo_star_count=photo_star_count)
        renderer_type = WgpuHdCloudRenderer
    elif multiplane:
        config = MultiplaneRenderConfig(width, height)
        renderer_type = WgpuMultiplaneRenderer
    elif isinstance(volume, GaussianNebulaCloud):
        config = GaussianRenderConfig(width, height)
        renderer_type = WgpuGaussianRenderer
    else:
        config = VolumeRenderConfig(width, height)
        renderer_type = WgpuVolumeRenderer
    peak = path.num_frames // 2
    frame_files, crop_file = _video_frame_files(sample_name, path.num_frames, starship=starship, multiplane=multiplane)
    key_frames: dict[str, np.ndarray] = {}
    video_path = out_dir / f"{sample_name}_flythrough.mp4"
    last_luma: np.ndarray | None = None
    max_jump = 0.0
    max_black_pixels = 0
    frame_times: list[float] = []

    if on_progress:
        on_progress(0, path.num_frames, "upload")
    with renderer_type() as renderer:
        if hd or multiplane:
            upload_ms = renderer.upload_scene(volume, stars, sprites)
        else:
            if native_photometry and isinstance(volume, NebulaVolume):
                stars = _calibrate_native_star_flux(renderer, volume, stars, path.poses[0], config, reference)
            upload_ms = renderer.upload_scene(volume, stars)
        adapter = renderer.adapter_info if hd or starship else None
        start = time.perf_counter()
        with VideoWriter(video_path, width, height, path.fps) as video:
            for index, pose in enumerate(path.poses):
                check_cancelled(cancel_event)
                frame_start = time.perf_counter()
                frame = renderer.render_frame(pose, _exposure_config(config, path, index, immersive))
                frame_times.append(time.perf_counter() - frame_start)
                frame = _grade_frame(frame, post_process, focus_xy, pose, dual_focus)
                video.write_frame(frame)
                if index == 0:
                    first_frame = frame
                for filename, frame_index in frame_files.items():
                    if index == frame_index:
                        key_frames[filename] = frame
                if index == peak and crop_file:
                    if center_peak_crop:
                        crop = frame[round(0.265 * height):round(0.735 * height),
                                     round(0.285 * width):round(0.715 * width)]
                    else:
                        crop = frame[round(0.53 * height):, round(0.57 * width):]
                    key_frames[crop_file] = crop
                luma = cv2.transform(frame.astype(np.float32), _LUMA_BT709)
                max_black_pixels = max(max_black_pixels, luma.size - cv2.countNonZero(luma))
                if last_luma is not None:
                    max_jump = max(max_jump, cv2.mean(cv2.absdiff(luma, last_luma))[0])
                last_luma = luma
                if on_progress:
                    on_progress(index + 1, path.num_frames, "render")
            check_cancelled(cancel_event)
            if on_progress:
                on_progress(path.num_frames, path.num_frames, "encode")
        total_render_sec = time.perf_counter() - start
    for filename, key_frame in key_frames.items():
        check_cancelled(cancel_event)
        _save_png(out_dir / filename, Image.fromarray(key_frame))

    first = first_frame.astype(np.float32)
    ref_error = first - reference
    ref_mse = float(np.mean(ref_error**2))
    metrics = {
        "first_frame_mae": float(np.abs(ref_error).mean()),
        "first_frame_psnr_db": 10 * math.log10(255**2 / ref_mse) if ref_mse else None,
        "loop_mae": float(np.abs(first - frame).mean()),
        "max_luma_jump": max_jump,
        "max_black_pixels_per_frame": max_black_pixels,
        "total_render_sec": total_render_sec,
        "resolution": f"{width}x{height}",
        "frames": path.num_frames,
        "fps": path.fps,
        "stars": stars.count,
        "upload_ms": upload_ms,
        "avg_frame_ms": 1000.0 * float(np.mean(frame_times)),
        "max_lateral_eye_x": max(abs(pose.eye[0]) for pose in path.poses),
        "lateral_eye_x_span": max(pose.eye[0] for pose in path.poses) - min(pose.eye[0] for pose in path.poses),
    }
    if hd or multiplane:
        metrics.update(
            backend=renderer_type.backend_name, adapter=adapter, gpu_render_readback_sec=sum(frame_times),
            sprite_count=0 if sprites is None else len(sprites.star_indices),
        )
    elif isinstance(volume, GaussianNebulaCloud):
        metrics.update(gaussian_count=volume.count, backend=WgpuGaussianRenderer.backend_name, adapter=adapter, gpu_render_readback_sec=sum(frame_times))
    return metrics
