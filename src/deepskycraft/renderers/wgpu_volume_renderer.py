"""Headless WebGPU raymarching and additive stellar light in a linear HDR buffer."""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral
import math
import struct
import time
from typing import TYPE_CHECKING, Self

import numpy as np
import wgpu

from ..contracts import CameraPose, StarField, default_camera_z, look_at, perspective

if TYPE_CHECKING:
    from ..volume_grid import NebulaVolume


_SHADER = """
struct Uniforms {
    view: mat4x4<f32>,
    proj: mat4x4<f32>,
    eye: vec3<f32>,
    near_plane: f32,
    bounds_min: vec3<f32>,
    home_z: f32,
    bounds_max: vec3<f32>,
    home_aspect: f32,
    background: vec3<f32>,
    detail_strength: f32,
    resolution: vec2<f32>,
    exposure: f32,
    steps: u32,
    star_angular_limit: f32,
    highlight_knee: f32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var linear_sampler: sampler;
@group(0) @binding(2) var emission: texture_3d<f32>;
@group(0) @binding(3) var absorption: texture_3d<f32>;
@group(0) @binding(4) var photo_detail: texture_2d<f32>;
@group(0) @binding(5) var hdr: texture_2d<f32>;

@vertex
fn fullscreen(@builtin(vertex_index) index: u32) -> @builtin(position) vec4<f32> {
    let corners = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0),
    );
    return vec4<f32>(corners[index], 0.0, 1.0);
}

fn intersect_box(origin: vec3<f32>, direction: vec3<f32>) -> vec2<f32> {
    // Parallel slabs either leave the interval unconstrained or exclude the ray.
    let parallel = abs(direction) < vec3<f32>(1e-8);
    let outside_low = select(vec3<bool>(false), origin < u.bounds_min, parallel);
    let outside_high = select(vec3<bool>(false), origin > u.bounds_max, parallel);
    if (any(outside_low) || any(outside_high)) {
        return vec2<f32>(1.0, 0.0);
    }
    let inverse = 1.0 / select(direction, vec3<f32>(1.0), parallel);
    let first = (u.bounds_min - origin) * inverse;
    let second = (u.bounds_max - origin) * inverse;
    let entry = select(min(first, second), vec3<f32>(-1e30), parallel);
    let exit = select(max(first, second), vec3<f32>(1e30), parallel);
    return vec2<f32>(max(max(entry.x, entry.y), entry.z), min(min(exit.x, exit.y), exit.z));
}

fn view_ray(pixel: vec2<f32>) -> vec3<f32> {
    let ndc = vec2<f32>(2.0, -2.0) * pixel / u.resolution + vec2<f32>(-1.0, 1.0);
    let camera_ray = vec3<f32>(ndc.x / u.proj[0][0], ndc.y / u.proj[1][1], -1.0);
    return normalize((transpose(u.view) * vec4<f32>(camera_ray, 0.0)).xyz);
}

fn photo_multiplier(point: vec3<f32>, direction: vec3<f32>, cam_disp: f32) -> f32 {
    let from_home = point - vec3<f32>(0.0, 0.0, u.home_z);
    if (from_home.z >= 0.0) {
        return 1.0;
    }
    let home_ndc = from_home.xy * (u.home_z / -from_home.z) / vec2<f32>(u.home_aspect, 1.0);
    let uv = home_ndc * vec2<f32>(0.5, -0.5) + vec2<f32>(0.5);
    if (any(uv < vec2<f32>(0.0)) || any(uv > vec2<f32>(1.0))) {
        return 1.0;
    }
    let alignment = clamp(dot(direction, normalize(from_home)), 0.0, 1.0);
    let detail = textureSampleLevel(photo_detail, linear_sampler, uv, 0.0).r;
    let home_weight = exp(-cam_disp * cam_disp * 5.5);
    return mix(1.0, detail, u.detail_strength * home_weight * alignment * alignment);
}

fn hash_corners(corners: vec4<u32>) -> vec4<f32> {
    var h = (corners ^ (corners >> vec4<u32>(16u))) * 0x7feb352du;
    h = (h ^ (h >> vec4<u32>(15u))) * 0x846ca68bu;
    h = h ^ (h >> vec4<u32>(16u));
    return vec4<f32>(h >> vec4<u32>(8u)) * (2.0 / 16777216.0) - 1.0;
}

fn value_noise_3d(point: vec3<f32>) -> f32 {
    const stride_x = 73856093u;
    const stride_y = 19349663u;
    const stride_z = 83492791u;
    let cell = bitcast<vec3<u32>>(vec3<i32>(floor(point)));
    let f = fract(point);
    let blend = f * f * (3.0 - 2.0 * f);
    let base = cell.x * stride_x + cell.y * stride_y + cell.z * stride_z;
    let corners = base + vec4<u32>(0u, stride_x, stride_y, stride_x + stride_y);
    let low = hash_corners(corners);
    let high = hash_corners(corners + stride_z);
    let xy = mix(low, high, blend.z);
    return mix(mix(xy.x, xy.y, blend.x), mix(xy.z, xy.w, blend.x), blend.y);
}

const MICRO_STRENGTH = 0.24;

fn world_micro_detail(world_pos: vec3<f32>) -> f32 {
    // Tilt and elongate the lattice so fine ridges survive integration
    // through the depth of the cloud.
    let p = vec3<f32>(world_pos.x + 0.24 * world_pos.y - 0.26 * world_pos.z,
                      0.55 * world_pos.y - 0.14 * world_pos.z, 0.33 * world_pos.z);
    let coarse = value_noise_3d(p * 14.0);
    let fine = value_noise_3d(p * 29.0 + vec3<f32>(17.0, 31.0, 47.0));
    let ridge = 1.0 - 2.0 * smoothstep(0.03, 0.35, abs(0.72 * coarse + 0.28 * fine));
    return 0.85 * ridge + 0.15 * fine;
}

@fragment
fn march_volume(@builtin(position) pixel: vec4<f32>) -> @location(0) vec4<f32> {
    let ray = view_ray(pixel.xy);
    let interval = intersect_box(u.eye, ray);
    let start = max(interval.x, 0.01);
    if (interval.y <= start) {
        return vec4<f32>(u.background, 1.0);
    }

    let extent = u.bounds_max - u.bounds_min;
    let ds = length(extent) / f32(u.steps);
    let inverse_extent = 1.0 / extent;
    let origin = u.eye - u.bounds_min;
    let cam_disp = length(u.eye - vec3<f32>(0.0, 0.0, u.home_z)) / max(u.home_z, 0.001);
    let micro_weight = MICRO_STRENGTH * smoothstep(0.05, 0.35, cam_disp);
    let ign = fract(52.9829189 * fract(dot(pixel.xy, vec2<f32>(0.06711056, 0.00583715))));
    // Phase the step boundaries against a fixed plane on each world ray.
    // Keep the clipped entry segment and sample each surviving segment at its midpoint.
    var step_size = ds * (1.0 - fract((dot(origin, ray) + start) / ds - ign));
    var t = start;
    var light = vec3<f32>(0.0);
    var transmittance = vec3<f32>(1.0);
    var weight_sum = 0.0;
    var weighted_t = 0.0;
    let max_steps = u.steps + min(2u, 0xffffffffu - u.steps);
    for (var i = 0u; i < max_steps && t < interval.y; i++) {
        let step_len = min(step_size, interval.y - t);
        let sample_t = t + 0.5 * step_len;
        let uvw = (origin + ray * sample_t) * inverse_extent;
        let near_fade = smoothstep(0.02, 0.24, sample_t);
        var emissivity = textureSampleLevel(emission, linear_sampler, uvw, 0.0).rgb * near_fade;
        var tau = textureSampleLevel(absorption, linear_sampler, uvw, 0.0).rgb * (step_len * near_fade);
        if (micro_weight > 0.0) {
            let world_pos = u.eye + ray * sample_t;
            let micro = clamp(1.0 + micro_weight * world_micro_detail(world_pos), 0.65, 1.45);
            emissivity *= micro;
            tau *= micro;
        }
        let step_transmittance = exp(-tau);
        // Analytic integral for a constant cell, with its low-opacity limit.
        let small_tau = 1.0 - tau * (0.5 - tau / 6.0);
        let integrated = select(
            (1.0 - step_transmittance) / max(tau, vec3<f32>(1e-3)),
            small_tau,
            tau < vec3<f32>(1e-3),
        ) * step_len;
        let contribution = transmittance * emissivity * integrated;
        let weight = dot(contribution, vec3<f32>(0.2126, 0.7152, 0.0722));
        weighted_t += weight * sample_t;
        weight_sum += weight;
        light += contribution;
        transmittance *= step_transmittance;
        t += step_len;
        step_size = ds;
    }
    if (weight_sum > 0.0 && u.detail_strength > 0.0) {
        let mean_position = u.eye + ray * (weighted_t / weight_sum);
        light *= photo_multiplier(mean_position, ray, cam_disp);
    }
    return vec4<f32>(light + transmittance * u.background, 1.0);
}

fn star_transmittance(position: vec3<f32>) -> vec3<f32> {
    let to_star = position - u.eye;
    let distance = length(to_star);
    let ray = to_star / distance;
    let interval = intersect_box(u.eye, ray);
    let start = max(interval.x, 0.0);
    let stop = min(interval.y, distance);
    if (stop <= start) {
        return vec3<f32>(1.0);
    }

    const samples = 20u;
    let ds = (stop - start) / f32(samples);
    let inverse_extent = 1.0 / (u.bounds_max - u.bounds_min);
    let uv_step = ray * ds * inverse_extent;
    var uvw = (u.eye + ray * (start + 0.5 * ds) - u.bounds_min) * inverse_extent;
    var t = start + 0.5 * ds;
    var density = vec3<f32>(0.0);
    for (var i = 0u; i < samples; i++) {
        density += textureSampleLevel(absorption, linear_sampler, uvw, 0.0).rgb * smoothstep(0.02, 0.24, t);
        uvw += uv_step;
        t += ds;
    }
    return exp(-density * ds);
}

struct StarVertex {
    @builtin(position) clip: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) @interpolate(flat) peak_srgb: vec3<f32>,
    @location(2) @interpolate(flat) transmission: vec3<f32>,
};

@vertex
fn star_quad(
    @builtin(vertex_index) index: u32,
    @location(0) position: vec3<f32>,
    @location(1) peak_srgb: vec3<f32>,
    @location(2) radius: f32,
) -> StarVertex {
    let corners = array<vec2<f32>, 4>(
        vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, -1.0),
        vec2<f32>(-1.0, 1.0), vec2<f32>(1.0, 1.0),
    );
    let corner = corners[index];
    let center = u.view * vec4<f32>(position, 1.0);
    let depth = -center.z;
    if (depth <= u.near_plane) {
        return StarVertex(vec4<f32>(2.0, 2.0, 0.0, 1.0), corner, peak_srgb, vec3<f32>(0.0));
    }
    // Bound the angular footprint and fade the star before it crosses the lens.
    var size = radius * min(1.0, depth / 0.35);
    if (u.star_angular_limit > 0.0) {
        size = min(size, depth * u.star_angular_limit);
    }
    let fade = smoothstep(u.near_plane, max(u.near_plane + 0.05, 0.35), depth);
    let clip = u.proj * vec4<f32>(center.xy + corner * size, center.zw);
    return StarVertex(clip, corner, peak_srgb, star_transmittance(position) * fade);
}

fn srgb_to_linear(rgb: vec3<f32>) -> vec3<f32> {
    return select(rgb / 12.92, pow((rgb + 0.055) / 1.055, vec3<f32>(2.4)), rgb > vec3<f32>(0.04045));
}

@fragment
fn shade_star(star: StarVertex) -> @location(0) vec4<f32> {
    let radius_squared = dot(star.uv, star.uv);
    if (radius_squared > 1.0) {
        discard;
    }
    // StarField stores a fitted sRGB residual and uses a quad radius of 4 sigma.
    let residual = star.peak_srgb * exp(-8.0 * radius_squared);
    return vec4<f32>(srgb_to_linear(residual) * star.transmission, 0.0);
}

@fragment
fn resolve(@builtin(position) pixel: vec4<f32>) -> @location(0) vec4<f32> {
    var linear = textureLoad(hdr, vec2<i32>(pixel.xy), 0).rgb * u.exposure;
    let peak = max(linear.r, max(linear.g, linear.b));
    if (u.highlight_knee < 1.0 && peak > u.highlight_knee) {
        let range = 1.0 - u.highlight_knee;
        let mapped_peak = u.highlight_knee + range * (1.0 - exp(-(peak - u.highlight_knee) / range));
        linear *= mapped_peak / peak;
    }
    let rgb = clamp(linear, vec3<f32>(0.0), vec3<f32>(1.0));
    let encoded = select(12.92 * rgb, 1.055 * pow(rgb, vec3<f32>(1.0 / 2.4)) - 0.055,
                         rgb > vec3<f32>(0.0031308));
    return vec4<f32>(encoded, 1.0);
}
"""

_UNIFORM_SIZE = 224


@dataclass(frozen=True)
class VolumeRenderConfig:
    """Resolution, integration quality, and color settings for the volume renderer."""

    width: int = 1280
    height: int = 720
    step_count: int = 192
    detail_strength: float = 0.85
    exposure: float = 1.0
    star_angular_limit: float = 0.0
    highlight_knee: float = 1.0

    def __post_init__(self) -> None:
        dimensions = (self.width, self.height, self.step_count)
        if any(not isinstance(value, Integral) or value <= 0 for value in dimensions):
            raise ValueError("width, height, and step_count must be positive integers")
        if self.step_count > 0xFFFFFFFF:
            raise ValueError("step_count must fit in an unsigned 32-bit integer")
        if not 0.0 <= self.detail_strength <= 1.0:
            raise ValueError("detail_strength must be in [0, 1]")
        if not math.isfinite(self.exposure) or self.exposure < 0.0:
            raise ValueError("exposure must be finite and nonnegative")
        if not math.isfinite(self.star_angular_limit) or self.star_angular_limit < 0.0:
            raise ValueError("star_angular_limit must be finite and nonnegative")
        if not 0.0 <= self.highlight_knee <= 1.0:
            raise ValueError("highlight_knee must be in [0, 1]")


class WgpuVolumeRenderer:
    """Render a dense nebula volume and optional stars to top-down RGB8 frames."""

    backend_name = "wgpu-volume"

    def __init__(self) -> None:
        self._adapter = wgpu.gpu.request_adapter_sync(power_preference="high-performance")
        if self._adapter is None:
            raise RuntimeError("No compatible WebGPU adapter found")
        self._device = self._adapter.request_device_sync()
        self._closed = False
        self._scene_textures: list[wgpu.GPUTexture] = []
        self._volume_group: wgpu.GPUBindGroup | None = None
        self._star_group: wgpu.GPUBindGroup | None = None
        self._star_buffer: wgpu.GPUBuffer | None = None
        self._star_count = 0
        self._scene_uniforms = b""
        self._target_size = (0, 0)
        self._hdr_texture: wgpu.GPUTexture | None = None
        self._output_texture: wgpu.GPUTexture | None = None
        self._hdr_view: wgpu.GPUTextureView | None = None
        self._output_view: wgpu.GPUTextureView | None = None
        self._resolve_group: wgpu.GPUBindGroup | None = None

        try:
            self._uniform_buffer = self._device.create_buffer(
                size=_UNIFORM_SIZE, usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST,
            )
            self._sampler = self._device.create_sampler(min_filter="linear", mag_filter="linear")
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
        hdr_target = {"format": wgpu.TextureFormat.rgba16float}
        self._volume_pipeline = self._device.create_render_pipeline(
            layout="auto",
            vertex={"module": shader, "entry_point": "fullscreen"},
            fragment={"module": shader, "entry_point": "march_volume", "targets": [hdr_target]},
        )
        add = {"src_factor": "one", "dst_factor": "one", "operation": "add"}
        self._star_pipeline = self._device.create_render_pipeline(
            layout="auto",
            vertex={
                "module": shader,
                "entry_point": "star_quad",
                "buffers": [
                    {
                        "array_stride": 28,
                        "step_mode": "instance",
                        "attributes": [
                            {"format": "float32x3", "offset": 0, "shader_location": 0},
                            {"format": "float32x3", "offset": 12, "shader_location": 1},
                            {"format": "float32", "offset": 24, "shader_location": 2},
                        ],
                    },
                ],
            },
            primitive={"topology": "triangle-strip"},
            fragment={
                "module": shader,
                "entry_point": "shade_star",
                "targets": [{**hdr_target, "blend": {"color": add, "alpha": add}}],
            },
        )
        self._resolve_pipeline = self._device.create_render_pipeline(
            layout="auto",
            vertex={"module": shader, "entry_point": "fullscreen"},
            fragment={
                "module": shader,
                "entry_point": "resolve",
                "targets": [{"format": wgpu.TextureFormat.rgba8unorm}],
            },
        )

    def _bind(self, pipeline: wgpu.GPURenderPipeline, resources: dict[int, object]) -> wgpu.GPUBindGroup:
        return self._device.create_bind_group(
            layout=pipeline.get_bind_group_layout(0),
            entries=[
                {"binding": 0, "resource": {"buffer": self._uniform_buffer, "size": _UNIFORM_SIZE}},
                *({"binding": index, "resource": resource} for index, resource in resources.items()),
            ],
        )

    def _upload_texture(self, samples: np.ndarray) -> wgpu.GPUTexture:
        is_volume = samples.ndim == 4
        channels = samples if is_volume else samples[..., None]
        height, width, count = channels.shape[-3:]
        depth = channels.shape[0] if is_volume else 1
        packed = np.empty((*channels.shape[:-1], 4), dtype=np.float16)
        np.minimum(channels, np.finfo(np.float16).max, out=packed[..., :count], casting="unsafe")
        packed[..., count:] = 0.0

        texture = self._device.create_texture(
            size=(width, height, depth),
            dimension="3d" if is_volume else "2d",
            format=wgpu.TextureFormat.rgba16float,
            usage=wgpu.TextureUsage.TEXTURE_BINDING | wgpu.TextureUsage.COPY_DST,
        )
        try:
            self._device.queue.write_texture(
                {"texture": texture},
                packed,
                {"bytes_per_row": width * 8, "rows_per_image": height},
                (width, height, depth),
            )
        except Exception:
            texture.destroy()
            raise
        return texture

    def upload_scene(self, volume: NebulaVolume, stars: StarField | None = None) -> float:
        """Replace the uploaded scene and return the upload duration in milliseconds."""
        if self._closed:
            raise RuntimeError("Renderer is closed")
        started = time.perf_counter()
        if (
            volume.emission.ndim != 4 or volume.emission.shape[-1] != 3
            or volume.absorption.shape != volume.emission.shape or min(volume.emission.shape) == 0
        ):
            raise ValueError("emission and absorption must share a nonempty (Z, Y, X, 3) grid")
        if volume.photo_detail.ndim != 2 or min(volume.photo_detail.shape) == 0:
            raise ValueError("photo_detail must be a nonempty (H, W) image")
        if not np.isfinite(volume.photo_detail).all() or np.any(volume.photo_detail < 0):
            raise ValueError("photo_detail values must be finite and nonnegative")
        if (
            len(volume.bounds_min) != 3 or len(volume.bounds_max) != 3
            or not all(math.isfinite(low) and math.isfinite(high) and low < high
                       for low, high in zip(volume.bounds_min, volume.bounds_max, strict=True))
        ):
            raise ValueError("Volume bounds must be finite XYZ vectors with positive extent")
        if not math.isfinite(volume.aspect) or volume.aspect <= 0.0:
            raise ValueError("Volume aspect must be finite and positive")
        if stars is not None:
            stars.validate()

        scene_uniforms = struct.pack(
            "<11f",
            *volume.bounds_min, default_camera_z(volume.fov_y_deg),
            *volume.bounds_max, volume.aspect,
            *volume.background_rgb,
        )
        textures: list[wgpu.GPUTexture] = []
        star_buffer = None
        star_group = None
        try:
            for samples in (volume.emission, volume.absorption, volume.photo_detail):
                textures.append(self._upload_texture(samples))
            emission_view, absorption_view, detail_view = (texture.create_view() for texture in textures)
            volume_group = self._bind(
                self._volume_pipeline,
                {1: self._sampler, 2: emission_view, 3: absorption_view, 4: detail_view},
            )
            if stars is not None and stars.count:
                packed = np.empty((stars.count, 7), dtype=np.float32)
                packed[:, :3] = stars.positions
                packed[:, 3:6] = stars.colors * stars.intensities[:, None]
                packed[:, 6] = stars.radii
                star_buffer = self._device.create_buffer_with_data(data=packed, usage=wgpu.BufferUsage.VERTEX)
                star_group = self._bind(self._star_pipeline, {1: self._sampler, 3: absorption_view})
        except Exception:
            for texture in textures:
                texture.destroy()
            if star_buffer is not None:
                star_buffer.destroy()
            raise

        self._release_scene()
        self._scene_textures = textures
        self._volume_group = volume_group
        self._star_group = star_group
        self._star_buffer = star_buffer
        self._star_count = stars.count if stars is not None else 0
        self._scene_uniforms = scene_uniforms
        return (time.perf_counter() - started) * 1000.0

    def _ensure_targets(self, width: int, height: int) -> None:
        if self._target_size == (width, height):
            return

        size = (width, height, 1)
        hdr = self._device.create_texture(
            size=size, format=wgpu.TextureFormat.rgba16float,
            usage=wgpu.TextureUsage.RENDER_ATTACHMENT | wgpu.TextureUsage.TEXTURE_BINDING,
        )
        output = None
        try:
            output = self._device.create_texture(
                size=size, format=wgpu.TextureFormat.rgba8unorm,
                usage=wgpu.TextureUsage.RENDER_ATTACHMENT | wgpu.TextureUsage.COPY_SRC,
            )
            hdr_view = hdr.create_view()
            output_view = output.create_view()
            resolve_group = self._bind(self._resolve_pipeline, {5: hdr_view})
        except Exception:
            hdr.destroy()
            if output is not None:
                output.destroy()
            raise

        self._release_targets()
        self._target_size = (width, height)
        self._hdr_texture, self._hdr_view = hdr, hdr_view
        self._output_texture, self._output_view = output, output_view
        self._resolve_group = resolve_group

    def render_frame(self, pose: CameraPose, config: VolumeRenderConfig) -> np.ndarray:
        """Raymarch, composite stars, then resolve a single frame to sRGB."""
        if self._closed:
            raise RuntimeError("Renderer is closed")
        if self._volume_group is None:
            raise RuntimeError("upload_scene() must be called before render_frame()")
        width, height = config.width, config.height
        self._ensure_targets(width, height)
        assert self._hdr_view is not None
        assert self._output_view is not None and self._output_texture is not None
        assert self._resolve_group is not None

        view = look_at(pose.eye, pose.target, pose.up)
        proj = perspective(pose.fov_y_deg, width / height, pose.near, pose.far, z_zero_to_one=True)
        # NumPy stores rows contiguously, while WebGPU matrices take columns.
        uniforms = (
            view.T.tobytes()
            + proj.T.tobytes()
            + struct.pack("<4f", *pose.eye, pose.near)
            + self._scene_uniforms
            + struct.pack("<4fI2f", config.detail_strength, width, height, config.exposure,
                          config.step_count, config.star_angular_limit, config.highlight_knee)
        )
        self._device.queue.write_buffer(self._uniform_buffer, 0, uniforms)
        encoder = self._device.create_command_encoder()

        volume_pass = self._begin_pass(encoder, self._hdr_view, "clear")
        volume_pass.set_pipeline(self._volume_pipeline)
        volume_pass.set_bind_group(0, self._volume_group)
        volume_pass.draw(3)
        volume_pass.end()

        if self._star_buffer is not None and self._star_group is not None:
            star_pass = self._begin_pass(encoder, self._hdr_view, "load")
            star_pass.set_pipeline(self._star_pipeline)
            star_pass.set_bind_group(0, self._star_group)
            star_pass.set_vertex_buffer(0, self._star_buffer)
            star_pass.draw(4, self._star_count)
            star_pass.end()

        resolve_pass = self._begin_pass(encoder, self._output_view, "clear")
        resolve_pass.set_pipeline(self._resolve_pipeline)
        resolve_pass.set_bind_group(0, self._resolve_group)
        resolve_pass.draw(3)
        resolve_pass.end()

        queue = self._device.queue
        queue.submit([encoder.finish()])
        raw = queue.read_texture(
            {"texture": self._output_texture},
            {"bytes_per_row": width * 4, "rows_per_image": height},
            (width, height, 1),
        )
        rgba = np.frombuffer(raw, dtype=np.uint8).reshape(height, width, 4)
        return np.ascontiguousarray(rgba[..., :3])

    @staticmethod
    def _begin_pass(
        encoder: wgpu.GPUCommandEncoder, view: wgpu.GPUTextureView, load_op: str,
    ) -> wgpu.GPURenderPassEncoder:
        return encoder.begin_render_pass(color_attachments=[
            {"view": view, "load_op": load_op, "store_op": "store", "clear_value": (0.0, 0.0, 0.0, 1.0)},
        ])

    def _release_scene(self) -> None:
        self._volume_group = None
        self._star_group = None
        for texture in self._scene_textures:
            texture.destroy()
        self._scene_textures.clear()
        if self._star_buffer is not None:
            self._star_buffer.destroy()
            self._star_buffer = None

    def _release_targets(self) -> None:
        self._resolve_group = None
        self._hdr_view = None
        self._output_view = None
        if self._hdr_texture is not None:
            self._hdr_texture.destroy()
            self._hdr_texture = None
        if self._output_texture is not None:
            self._output_texture.destroy()
            self._output_texture = None
        self._target_size = (0, 0)

    def close(self) -> None:
        """Release the scene, render targets, and device."""
        if self._closed:
            return
        self._closed = True
        self._release_scene()
        self._release_targets()
        self._uniform_buffer.destroy()
        self._device.destroy()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
