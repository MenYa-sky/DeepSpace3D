"""DeepSkyCraft（深空工坊）· 深空摄影三维重建与星际穿越视频工具。"""

from typing import TYPE_CHECKING

from .contracts import (
    CameraPath,
    CameraPose,
    ParticleCloud,
    ParticleRenderer,
    RenderConfig,
    RenderStats,
    SceneImageSet,
    StarField,
    default_camera_z,
    look_at,
    perspective,
)
from .gaussian_cloud import GaussianCloudConfig, GaussianNebulaCloud, build_gaussian_cloud
from .astro_catalog import find_astap_database_dir, query_widefield_catalog_stars
from .camera_paths import (
    CAMERA_TEMPLATES,
    build_camera_template,
    build_interstellar_flythrough_path,
    build_nebula_canyon_path,
    build_nasa_flythrough_path,
    build_safe_cinematic_path,
    build_starship_voyage_path,
    build_volume_orbit_path,
    build_volume_turntable_path,
    estimate_salient_focus,
    estimate_secondary_focus,
)
from .io_loader import load_image_rgb_float32, load_sample_dir
from .hd_cloud import HdCloudConfig, HdNebulaCloud, build_hd_nebula_cloud
from .multiplane_nebula import MultiplaneLayer, MultiplaneNebulaCloud, build_multiplane_nebula, is_widefield_nebula
from .nebula_depth import (
    DepthThicknessMaps,
    LocalEdit,
    NebulaDepthConfig,
    estimate_nebula_depth_and_thickness,
    save_depth_diagnostics,
)
from .nebula_particles import NebulaParticleConfig, build_nebula_particle_cloud
from .prototype_scene import (
    build_baseline_particle_cloud,
    build_return_flythrough_path,
    estimate_proxy_depth_and_thickness,
)
from .project_io import ProjectState, load_project, save_project
from .presets import (
    BUILTIN_PRESETS, TARGET_PROFILES, TARGET_TYPES, NebulaPreset, PostProcessConfig, TargetProfile,
    apply_post_process, detect_target_type,
)
from .star_separation import (
    StarSpriteAtlas, augment_starship_corridor_starfield, augment_surrounding_starfield, extract_star_sprite_atlas,
)
from .video_export import ASPECT_PRESETS, VideoWriter, resolve_output_dimensions
from .volume_grid import NebulaVolume, VolumeGridConfig, build_nebula_volume, classify_volume_mode

if TYPE_CHECKING:
    from .renderers.wgpu_gaussian_renderer import GaussianRenderConfig, WgpuGaussianRenderer
    from .batch_queue import BatchJobResult, run_batch_projects
    from .pipeline import apply_local_edits_to_scene, render_auxiliary_view, render_preview_sequence
    from .renderers.wgpu_hd_cloud_renderer import HdCloudRenderConfig, WgpuHdCloudRenderer
    from .renderers.wgpu_multiplane_renderer import MultiplaneRenderConfig, WgpuMultiplaneRenderer
    from .renderers.wgpu_volume_renderer import VolumeRenderConfig, WgpuVolumeRenderer
    from .stereo_export import StereoExportConfig, export_anaglyph, export_stereo_sbs, export_wiggle_gif
    from .web_export import GalleryTargetSpec, export_web_gallery

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "CameraPath",
    "CameraPose",
    "ParticleCloud",
    "ParticleRenderer",
    "RenderConfig",
    "RenderStats",
    "SceneImageSet",
    "StarField",
    "StarSpriteAtlas",
    "extract_star_sprite_atlas",
    "default_camera_z",
    "look_at",
    "perspective",
    "load_image_rgb_float32",
    "load_sample_dir",
    "build_baseline_particle_cloud",
    "build_return_flythrough_path",
    "CAMERA_TEMPLATES",
    "build_camera_template",
    "build_nasa_flythrough_path",
    "build_interstellar_flythrough_path",
    "build_safe_cinematic_path",
    "build_starship_voyage_path",
    "build_nebula_canyon_path",
    "build_volume_orbit_path",
    "build_volume_turntable_path",
    "estimate_salient_focus",
    "estimate_secondary_focus",
    "estimate_proxy_depth_and_thickness",
    "DepthThicknessMaps",
    "LocalEdit",
    "NebulaDepthConfig",
    "estimate_nebula_depth_and_thickness",
    "save_depth_diagnostics",
    "NebulaParticleConfig",
    "build_nebula_particle_cloud",
    "GaussianCloudConfig",
    "GaussianNebulaCloud",
    "build_gaussian_cloud",
    "GaussianRenderConfig",
    "WgpuGaussianRenderer",
    "query_widefield_catalog_stars",
    "NebulaVolume",
    "VolumeGridConfig",
    "build_nebula_volume",
    "classify_volume_mode",
    "augment_surrounding_starfield",
    "augment_starship_corridor_starfield",
    "find_astap_database_dir",
    "VolumeRenderConfig",
    "WgpuVolumeRenderer",
    "HdCloudConfig",
    "HdNebulaCloud",
    "build_hd_nebula_cloud",
    "MultiplaneLayer",
    "MultiplaneNebulaCloud",
    "build_multiplane_nebula",
    "is_widefield_nebula",
    "MultiplaneRenderConfig",
    "WgpuMultiplaneRenderer",
    "apply_local_edits_to_scene",
    "render_auxiliary_view",
    "render_preview_sequence",
    "HdCloudRenderConfig",
    "WgpuHdCloudRenderer",
    "VideoWriter",
    "ASPECT_PRESETS",
    "resolve_output_dimensions",
    "ProjectState",
    "save_project",
    "load_project",
    "BUILTIN_PRESETS",
    "TARGET_TYPES",
    "TARGET_PROFILES",
    "TargetProfile",
    "detect_target_type",
    "NebulaPreset",
    "PostProcessConfig",
    "apply_post_process",
    "StereoExportConfig",
    "export_stereo_sbs",
    "export_anaglyph",
    "export_wiggle_gif",
    "BatchJobResult",
    "run_batch_projects",
    "GalleryTargetSpec",
    "export_web_gallery",
]


def __getattr__(name: str):
    if name in ("GaussianRenderConfig", "WgpuGaussianRenderer"):
        from .renderers import wgpu_gaussian_renderer as renderer
    elif name in ("HdCloudRenderConfig", "WgpuHdCloudRenderer"):
        from .renderers import wgpu_hd_cloud_renderer as renderer
    elif name in ("MultiplaneRenderConfig", "WgpuMultiplaneRenderer"):
        from .renderers import wgpu_multiplane_renderer as renderer
    elif name in ("VolumeRenderConfig", "WgpuVolumeRenderer"):
        from .renderers import wgpu_volume_renderer as renderer
    elif name in ("apply_local_edits_to_scene", "render_auxiliary_view", "render_preview_sequence"):
        from . import pipeline

        value = getattr(pipeline, name)
        globals()[name] = value
        return value
    elif name in ("StereoExportConfig", "export_stereo_sbs", "export_anaglyph", "export_wiggle_gif"):
        from . import stereo_export as renderer
    elif name in ("BatchJobResult", "run_batch_projects"):
        from . import batch_queue as renderer
    elif name in ("GalleryTargetSpec", "export_web_gallery"):
        from . import web_export as renderer
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(renderer, name)
    globals()[name] = value
    return value
