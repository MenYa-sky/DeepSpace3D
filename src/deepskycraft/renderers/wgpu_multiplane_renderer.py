"""Headless WebGPU painter for disconnected nebula clouds and interleaved stars."""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Integral
import struct
import time
from typing import Self

import cv2
import numpy as np
import wgpu

from ..contracts import CameraPose, StarField, default_camera_z, look_at, perspective
from ..multiplane_nebula import MultiplaneLayer, MultiplaneNebulaCloud, _BASE_GUARD, _OVERSCAN, _resize_photo, _srgb_to_linear
from ..star_separation import StarSpriteAtlas
from .wgpu_hd_cloud_renderer import _vertex_layout
from .wgpu_volume_renderer import WgpuVolumeRenderer


_SHADER = """
struct Frame {
    view_proj: mat4x4<f32>,
    near_plane: f32,
    focal_pixels: f32,
    exposure: f32,
    overscan: f32,
};
@group(0) @binding(0) var<uniform> frame: Frame;
@group(0) @binding(1) var linear_sampler: sampler;
@group(0) @binding(2) var image: texture_2d<f32>;
@group(0) @binding(3) var diffuse_edge: texture_2d<f32>;

struct PlanePixel {
    @builtin(position) clip: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) depth: f32,
};

@vertex
fn plane(@location(0) world: vec3<f32>, @location(1) uv: vec2<f32>) -> PlanePixel {
    let clip = frame.view_proj * vec4<f32>(world, 1.0);
    return PlanePixel(clip, uv, clip.w);
}

fn overhang(uv: vec2<f32>) -> f32 {
    return max(max(-uv.x, uv.x - 1.0), max(-uv.y, uv.y - 1.0));
}

@fragment
fn cloud(pixel: PlanePixel) -> @location(0) vec4<f32> {
    let layer = textureSample(image, linear_sampler, pixel.uv);
    let edge = 1.0 - smoothstep(0.0, 0.58 * frame.overscan, overhang(pixel.uv));
    let near_fade = smoothstep(frame.near_plane + 0.12, frame.near_plane + 0.55, pixel.depth);
    return layer * edge * near_fade;
}

@fragment
fn deep_base(pixel: PlanePixel) -> @location(0) vec4<f32> {
    let layer = textureSample(image, linear_sampler, pixel.uv);
    let diffuse = textureSample(diffuse_edge, linear_sampler, clamp(pixel.uv, vec2<f32>(0.0), vec2<f32>(1.0)));
    let edge = smoothstep(0.0, 0.58 * frame.overscan, overhang(pixel.uv));
    let near_fade = smoothstep(frame.near_plane + 0.12, frame.near_plane + 0.55, pixel.depth);
    return mix(layer, diffuse, edge) * near_fade;
}

fn quad_corner(index: u32) -> vec2<f32> {
    return array<vec2<f32>, 4>(vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, -1.0),
                              vec2<f32>(-1.0, 1.0), vec2<f32>(1.0, 1.0))[index];
}

fn billboard(center: vec4<f32>, corner: vec2<f32>, radius: f32) -> vec4<f32> {
    let right_scale = length(vec3<f32>(frame.view_proj[0].x, frame.view_proj[1].x, frame.view_proj[2].x));
    let up_scale = length(vec3<f32>(frame.view_proj[0].y, frame.view_proj[1].y, frame.view_proj[2].y));
    return center + vec4<f32>(radius * corner * vec2<f32>(right_scale, up_scale), 0.0, 0.0);
}

struct StarPixel {
    @builtin(position) clip: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) @interpolate(flat) radiance: vec3<f32>,
};

@vertex
fn star(@builtin(vertex_index) index: u32, @location(0) world: vec3<f32>,
        @location(1) radiance: vec3<f32>, @location(2) radius: f32) -> StarPixel {
    let center = frame.view_proj * vec4<f32>(world, 1.0);
    let corner = quad_corner(index);
    if (center.w <= frame.near_plane) {
        return StarPixel(vec4<f32>(2.0, 2.0, 0.0, 1.0), corner, vec3<f32>(0.0));
    }
    let half_px = radius * frame.focal_pixels / center.w;
    let filtered = clamp(half_px, 1.6, 8.0);
    let fade = smoothstep(frame.near_plane + 0.08, frame.near_plane + 0.48, center.w);
    let flux = min(1.0, half_px * half_px / (filtered * filtered));
    return StarPixel(billboard(center, corner, filtered * center.w / frame.focal_pixels), corner, radiance * fade * flux);
}

@fragment
fn star_light(pixel: StarPixel) -> @location(0) vec4<f32> {
    return vec4<f32>(pixel.radiance * exp(-6.0 * dot(pixel.uv, pixel.uv)), 0.0);
}

@vertex
fn sprite(@builtin(vertex_index) index: u32, @location(0) world: vec3<f32>,
          @location(1) radius: f32, @location(2) rect: vec4<f32>) -> StarPixel {
    let center = frame.view_proj * vec4<f32>(world, 1.0);
    let corner = quad_corner(index);
    let uv = mix(rect.xy, rect.zw, 0.5 + 0.5 * corner * vec2<f32>(1.0, -1.0));
    if (center.w <= frame.near_plane) {
        return StarPixel(vec4<f32>(2.0, 2.0, 0.0, 1.0), uv, vec3<f32>(0.0));
    }
    let fade = smoothstep(frame.near_plane + 0.08, frame.near_plane + 0.48, center.w);
    let capped = min(radius, 24.0 * center.w / frame.focal_pixels);
    return StarPixel(billboard(center, corner, capped), uv, vec3<f32>(fade));
}

@fragment
fn sprite_light(pixel: StarPixel) -> @location(0) vec4<f32> {
    return vec4<f32>(textureSample(image, linear_sampler, pixel.uv).rgb * pixel.radiance, 0.0);
}

@vertex
fn fullscreen(@builtin(vertex_index) index: u32) -> @builtin(position) vec4<f32> {
    let xy = array<vec2<f32>, 3>(vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0))[index];
    return vec4<f32>(xy, 0.0, 1.0);
}

@fragment
fn tonemap(@builtin(position) pixel: vec4<f32>) -> @location(0) vec4<f32> {
    let light = max(vec3<f32>(0.0), textureLoad(image, vec2<i32>(pixel.xy), 0).rgb * frame.exposure);
    // Roll off the photographed sky pedestal smoothly while retaining
    // shadow detail. Scale RGB together to keep the nebula's hue.
    let peak = max(light.r, max(light.g, light.b));
    let toe = mix(0.105, 1.0, smoothstep(0.003, 0.105, peak));
    let excess = max(0.0, peak - 0.55);
    let display = light * toe * (0.55 + excess / (1.0 + excess / 0.45)) / max(0.55, peak);
    let encoded = select(1.055 * pow(display, vec3<f32>(1.0 / 2.4)) - 0.055,
                         12.92 * display, display <= vec3<f32>(0.0031308));
    return vec4<f32>(encoded, 1.0);
}
"""
_UNIFORM_SIZE = 80


@dataclass(frozen=True)
class MultiplaneRenderConfig:
    width: int = 1920
    height: int = 1272
    exposure: float = 1.0

    def __post_init__(self) -> None:
        if any(not isinstance(value, Integral) or value <= 0 for value in (self.width, self.height)):
            raise ValueError("Render dimensions must be positive integers")
        if not 0.0 <= self.exposure < math.inf:
            raise ValueError("exposure must be finite and nonnegative")


def _layer_mesh(layer: MultiplaneLayer, aspect: float, home_z: float, padding: float) -> tuple[np.ndarray, np.ndarray]:
    uv = np.linspace(0.0, 1.0, 96, dtype=np.float32)
    margin = np.linspace(0.0, padding, 13, dtype=np.float32)[1:]
    samples = np.concatenate((-margin[::-1], uv, 1.0 + margin))
    u, v = np.meshgrid(samples, samples)
    h, w = layer.relief.shape
    relief = cv2.remap(layer.relief, u * w - 0.5, v * h - 0.5, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    z = layer.depth_z + relief
    scale = 1.0 - z / home_z
    vertices = np.stack(((2.0 * u - 1.0) * aspect * scale, (1.0 - 2.0 * v) * scale, z, u, v), axis=-1)
    grid = np.arange(u.size, dtype=np.uint32).reshape(u.shape)
    a, b, c, d = grid[:-1, :-1], grid[:-1, 1:], grid[1:, :-1], grid[1:, 1:]
    indices = np.stack((a, c, b, b, c, d), axis=-1)
    return vertices.reshape(-1, 5), indices.ravel()


def _star_order(depth: np.ndarray, layer_depths: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(depth, kind="stable")
    stops = np.searchsorted(depth[order], layer_depths.astype(depth.dtype, copy=False))
    return order, np.array((0, *stops, len(depth)))


class WgpuMultiplaneRenderer:
    """Composite physical sheets and star depth bands in one linear HDR pass."""

    backend_name = "wgpu-multiplane"

    def __init__(self) -> None:
        self._adapter = wgpu.gpu.request_adapter_sync(power_preference="high-performance")
        if self._adapter is None:
            raise RuntimeError("No compatible WebGPU adapter found")
        self._device = self._adapter.request_device_sync()
        self._closed = False
        self._scene_resources: list = []
        self._target_resources: list = []
        self._size = (0, 0)
        try:
            self._uniform = self._device.create_buffer(size=_UNIFORM_SIZE, usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST)
            self._sampler = self._device.create_sampler(min_filter="linear", mag_filter="linear",
                                                        address_mode_u="clamp-to-edge", address_mode_v="clamp-to-edge")
            self._create_pipelines()
        except Exception:
            self._device.destroy()
            raise

    @property
    def adapter_info(self) -> str:
        info = self._adapter.info
        return f"{info.get('device', 'unknown')} ({info.get('backend_type', '')})"

    def _create_pipelines(self) -> None:
        shader = self._device.create_shader_module(code=_SHADER)
        add = {"src_factor": "one", "dst_factor": "one", "operation": "add"}
        over = {**add, "dst_factor": "one-minus-src-alpha"}
        mesh = [_vertex_layout(("float32x3", "float32x2"), 0, "vertex")]
        stars = [_vertex_layout(("float32x3", "float32x3", "float32"), 0, "instance")]
        sprites = [_vertex_layout(("float32x3", "float32", "float32x4"), 0, "instance")]

        def pipeline(vertex, fragment, buffers=(), blend=None, topology="triangle-list", target="rgba16float"):
            return self._device.create_render_pipeline(
                layout="auto", primitive={"topology": topology},
                vertex={"module": shader, "entry_point": vertex, "buffers": buffers},
                fragment={"module": shader, "entry_point": fragment,
                          "targets": [{"format": target, "blend": None if blend is None else {"color": blend, "alpha": blend}}]},
            )

        self._base_pipeline = pipeline("plane", "deep_base", mesh, over)
        self._cloud_pipeline = pipeline("plane", "cloud", mesh, over)
        self._star_pipeline = pipeline("star", "star_light", stars, add, "triangle-strip")
        self._sprite_pipeline = pipeline("sprite", "sprite_light", sprites, add, "triangle-strip")
        self._tonemap_pipeline = pipeline("fullscreen", "tonemap", target="rgba8unorm")

    def _bind(self, pipeline, bindings=()):
        return self._device.create_bind_group(
            layout=pipeline.get_bind_group_layout(0), entries=[
                {"binding": 0, "resource": {"buffer": self._uniform, "size": _UNIFORM_SIZE}},
                *({"binding": index, "resource": resource} for index, resource in bindings),
            ],
        )

    def _texture(self, resources: list, pixels: np.ndarray):
        height, width = pixels.shape[:2]
        texture = self._device.create_texture(size=(width, height, 1), format="rgba16float",
                                              usage=wgpu.TextureUsage.TEXTURE_BINDING | wgpu.TextureUsage.COPY_DST)
        resources.append(texture)
        self._device.queue.write_texture({"texture": texture}, np.ascontiguousarray(pixels, dtype=np.float16),
                                         {"bytes_per_row": width * 8, "rows_per_image": height}, (width, height, 1))
        return texture.create_view()

    def upload_scene(self, cloud: MultiplaneNebulaCloud, stars: StarField, sprites: StarSpriteAtlas | None = None,
                     *, texture_edge: int | None = None) -> float:
        """Upload a replacement scene, optionally filtering its textures for playback."""
        if self._closed:
            raise RuntimeError("Renderer is closed")
        start = time.perf_counter()
        depths = np.array([layer.depth_z for layer in cloud.layers])
        if depths.shape != (4,) or not np.all(np.diff(depths) > 0.0):
            raise ValueError("Expected four back-to-front layers")
        if texture_edge is not None and texture_edge < 1:
            raise ValueError("texture_edge must be positive")
        resources: list = []
        layers = []
        star_draws = []

        def buffer(samples, usage=wgpu.BufferUsage.VERTEX):
            value = self._device.create_buffer_with_data(data=np.ascontiguousarray(samples), usage=usage)
            resources.append(value)
            return value

        def star_draw(pipeline, data, star_depths, bindings=()):
            if len(data):
                order, offsets = _star_order(star_depths, depths)
                star_draws.append((pipeline, self._bind(pipeline, bindings), buffer(data[order]), offsets))

        try:
            home_z = default_camera_z(cloud.fov_y_deg)
            for index, layer in enumerate(cloud.layers):
                base = index == 0
                pipeline = self._base_pipeline if base else self._cloud_pipeline
                packed = np.empty((*layer.alpha.shape, 4), dtype=np.float32)
                packed[..., :3] = _srgb_to_linear(layer.rgb) * layer.alpha[..., None]
                packed[..., 3] = layer.alpha
                if texture_edge is not None:
                    packed = _resize_photo(packed, texture_edge)
                bindings = [(1, self._sampler), (2, self._texture(resources, packed))]
                if base:
                    diffuse = cv2.GaussianBlur(_resize_photo(packed, 64), (0, 0), sigmaX=2.0)
                    bindings.append((3, self._texture(resources, diffuse)))
                verts, ids = _layer_mesh(layer, cloud.aspect, home_z, _BASE_GUARD if base else _OVERSCAN)
                layers.append((pipeline, self._bind(pipeline, bindings), buffer(verts),
                               buffer(ids, wgpu.BufferUsage.INDEX), len(ids)))

            keep = np.ones(stars.count, dtype=bool)
            if sprites is not None and len(sprites.star_indices):
                ids = sprites.star_indices
                if ids.dtype.kind not in "iu" or (ids < 0).any() or (ids >= stars.count).any():
                    raise ValueError("Sprite indices must refer to stars in the field")
                keep[ids] = False
                positions = stars.positions[ids]
                sprite_rgb = sprites.atlas_rgb
                if texture_edge is not None:
                    # Keep several samples across compact PSFs while reducing
                    # the upload substantially for a small preview window.
                    sprite_rgb = _resize_photo(sprite_rgb, max(1024, 3 * texture_edge))
                atlas = np.zeros((*sprite_rgb.shape[:2], 4), dtype=np.float32)
                # The atlas contains display-encoded stellar signal on black.
                # Decode it before adding it to the linear nebula radiance.
                atlas[..., :3] = _srgb_to_linear(sprite_rgb)
                data = np.column_stack((positions, sprites.half_sizes, sprites.uv_rects)).astype(np.float32)
                star_draw(self._sprite_pipeline, data, positions[:, 2], ((1, self._sampler), (2, self._texture(resources, atlas))))
            radiance = _srgb_to_linear(stars.colors[keep]) * stars.intensities[keep, None]
            positions = stars.positions[keep]
            data = np.column_stack((positions, radiance, stars.radii[keep])).astype(np.float32)
            star_draw(self._star_pipeline, data, positions[:, 2])
        except Exception:
            for resource in resources:
                resource.destroy()
            raise
        for resource in self._scene_resources:
            resource.destroy()
        self._scene_resources, self._layers, self._star_draws = resources, layers, star_draws
        return (time.perf_counter() - start) * 1000.0

    def _ensure_targets(self, width: int, height: int) -> None:
        if self._size == (width, height):
            return
        resources = []
        try:
            for fmt, use in (("rgba16float", wgpu.TextureUsage.TEXTURE_BINDING), ("rgba8unorm", wgpu.TextureUsage.COPY_SRC)):
                resources.append(self._device.create_texture(size=(width, height, 1), format=fmt,
                                                             usage=wgpu.TextureUsage.RENDER_ATTACHMENT | use))
            hdr, output = (texture.create_view() for texture in resources)
            tonemap = self._bind(self._tonemap_pipeline, ((2, hdr),))
        except Exception:
            for resource in resources:
                resource.destroy()
            raise
        for resource in self._target_resources:
            resource.destroy()
        self._target_resources = resources
        self._hdr, self._output, self._tonemap = hdr, output, tonemap
        self._size = width, height

    def render_frame(self, pose: CameraPose, config: MultiplaneRenderConfig) -> np.ndarray:
        if self._closed or not self._scene_resources:
            raise RuntimeError("An open renderer with an uploaded scene is required")
        width, height = config.width, config.height
        self._ensure_targets(width, height)
        projection = perspective(pose.fov_y_deg, width / height, pose.near, pose.far, z_zero_to_one=True)
        view_proj = projection @ look_at(pose.eye, pose.target, pose.up)
        queue = self._device.queue
        queue.write_buffer(self._uniform, 0, view_proj.T.tobytes()
                           + struct.pack("<4f", pose.near, 0.5 * height * projection[1, 1], config.exposure, _OVERSCAN))
        encoder = self._device.create_command_encoder()
        render = WgpuVolumeRenderer._begin_pass(encoder, self._hdr, "clear")
        for band in range(5):
            for pipeline, group, instances, offsets in self._star_draws:
                first, stop = map(int, offsets[band:band + 2])
                if first != stop:
                    render.set_pipeline(pipeline)
                    render.set_bind_group(0, group)
                    render.set_vertex_buffer(0, instances)
                    render.draw(4, stop - first, first_instance=first)
            if band < len(self._layers):
                pipeline, group, vertices, indices, count = self._layers[band]
                render.set_pipeline(pipeline)
                render.set_bind_group(0, group)
                render.set_vertex_buffer(0, vertices)
                render.set_index_buffer(indices, "uint32")
                render.draw_indexed(count)
        render.end()
        resolve = WgpuVolumeRenderer._begin_pass(encoder, self._output, "clear")
        resolve.set_pipeline(self._tonemap_pipeline)
        resolve.set_bind_group(0, self._tonemap)
        resolve.draw(3)
        resolve.end()
        queue.submit([encoder.finish()])
        raw = queue.read_texture({"texture": self._target_resources[1]},
                                 {"bytes_per_row": width * 4, "rows_per_image": height}, (width, height, 1))
        return np.ascontiguousarray(np.frombuffer(raw, dtype=np.uint8).reshape(height, width, 4)[..., :3])

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for resource in self._scene_resources + self._target_resources:
            resource.destroy()
        self._scene_resources.clear()
        self._target_resources.clear()
        self._uniform.destroy()
        self._device.destroy()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
