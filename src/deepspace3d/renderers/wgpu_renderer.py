"""Headless wgpu-py renderer for instanced particles and normalized cloud compositing."""

from __future__ import annotations

import struct
import time

import numpy as np
import wgpu

from ..contracts import (
    CameraPose,
    ParticleCloud,
    ParticleRenderer,
    RenderConfig,
    StarField,
    default_camera_z,
    look_at,
    perspective,
)

_WGSL_SHADER = """
struct Uniforms {
    view: mat4x4<f32>,
    proj: mat4x4<f32>,
    softness: f32,
    exposure: f32,
    dolly_size_boost: f32,
    start_camera_z: f32,
    background_rgb: vec3<f32>,
    alpha_floor: f32,
};

@group(0) @binding(0)
var<uniform> u: Uniforms;

@group(0) @binding(1)
var hdr: texture_2d<f32>;

struct VertexIn {
    @location(0) quad: vec2<f32>,
    @location(1) pos: vec3<f32>,
    @location(2) color: vec3<f32>,
    @location(3) size: f32,
    @location(4) opacity: f32,
};

struct VertexOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) color: vec3<f32>,
    @location(2) opacity: f32,
};

fn project_billboard(in: VertexIn, center: vec4<f32>, size: f32) -> VertexOut {
    var view_pos = center;
    view_pos.x = view_pos.x + in.quad.x * size;
    view_pos.y = view_pos.y + in.quad.y * size;

    var out: VertexOut;
    out.clip_pos = u.proj * view_pos;
    out.uv = in.quad;
    out.color = in.color;
    out.opacity = in.opacity;
    return out;
}

@vertex
fn vs_main(in: VertexIn) -> VertexOut {
    let center = u.view * vec4<f32>(in.pos, 1.0);
    return project_billboard(in, center, in.size);
}

fn project_cloud(in: VertexIn) -> VertexOut {
    let center = u.view * vec4<f32>(in.pos, 1.0);
    // Compare view depth to this particle's depth in the standard starting pose.
    let start_depth = u.start_camera_z - in.pos.z;
    let approach = smoothstep(0.0, max(start_depth, 0.0001), max(start_depth + center.z, 0.0));
    let boost = clamp(u.dolly_size_boost, 0.0, 1.0) * approach;
    return project_billboard(in, center, in.size * (1.0 + boost));
}

@vertex
fn vs_hdr(in: VertexIn) -> VertexOut {
    return project_cloud(in);
}

fn particle_alpha(in: VertexOut, decay: f32) -> f32 {
    let r2 = dot(in.uv, in.uv);
    if (r2 > 1.0) {
        discard;
    }
    let falloff = exp(-r2 * (decay / max(u.softness, 0.1))) * (1.0 - r2);
    return clamp(in.opacity * falloff, 0.0, 1.0);
}

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
    let alpha = particle_alpha(in, 2.5);
    let col = clamp(in.color * u.exposure, vec3<f32>(0.0), vec3<f32>(1.0));
    return vec4<f32>(col, alpha);
}

@fragment
fn fs_hdr(in: VertexOut) -> @location(0) vec4<f32> {
    let alpha = particle_alpha(in, 2.2);
    return vec4<f32>(in.color * alpha, alpha);
}

// Stars share the depth-ordered instance stream. A negative packed opacity
// denotes stellar intensity and leaves the cloud's coverage untouched.
@vertex
fn vs_volume(in: VertexIn) -> VertexOut {
    if (in.opacity >= 0.0) {
        return project_cloud(in);
    }
    let center = u.view * vec4<f32>(in.pos, 1.0);
    let depth = -center.z;
    let home_depth = u.start_camera_z - in.pos.z;
    let swell = 1.0 + 0.10 * smoothstep(0.25, 0.80, 1.0 - depth / max(home_depth, 0.001));
    // Bound the angular footprint as a star passes the lens.
    let size = in.size * swell * min(1.0, max(depth, 0.0) / 0.35);
    var out = project_billboard(in, center, size);
    out.opacity = in.opacity * smoothstep(0.10, 0.35, depth);
    if (depth <= 0.10) {
        out.clip_pos = vec4<f32>(2.0, 2.0, 0.0, 1.0);
    }
    return out;
}

struct VolumeLight {
    @location(0) nebula: vec4<f32>,
    @location(1) stars: vec4<f32>,
};

@fragment
fn fs_volume(in: VertexOut) -> VolumeLight {
    if (in.opacity < 0.0) {
        let r2 = dot(in.uv, in.uv);
        let core = exp(-8.0 * r2);
        let halo = exp(-2.0 * r2) * (1.0 - smoothstep(0.36, 1.0, r2));
        let light = -in.opacity * (0.94 * core + 0.06 * halo);
        return VolumeLight(vec4<f32>(0.0), vec4<f32>(in.color * light, 0.0));
    }
    let alpha = particle_alpha(in, 2.2);
    // Premultiplied source-over attenuates all previously drawn star light.
    return VolumeLight(vec4<f32>(in.color * alpha, alpha), vec4<f32>(0.0, 0.0, 0.0, alpha));
}

@vertex
fn vs_resolve(@builtin(vertex_index) index: u32) -> @builtin(position) vec4<f32> {
    let corners = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0),
    );
    return vec4<f32>(corners[index], 0.0, 1.0);
}

@fragment
fn fs_resolve(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let accum = textureLoad(hdr, vec2<i32>(pos.xy), 0);
    let normalized = accum.rgb / max(accum.a, u.alpha_floor);
    let coverage = smoothstep(0.0, u.alpha_floor, accum.a);
    let rgb = mix(u.background_rgb, normalized, coverage) * u.exposure;
    return vec4<f32>(clamp(rgb, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}

@group(0) @binding(2)
var star_light: texture_2d<f32>;

@fragment
fn fs_resolve_volume(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let p = vec2<i32>(pos.xy);
    let cloud = textureLoad(hdr, p, 0);
    let stars = textureLoad(star_light, p, 0).rgb;
    var nebula = cloud.rgb + (1.0 - cloud.a) * u.background_rgb;
    if (u.alpha_floor > 0.0) {
        let coverage = smoothstep(0.0, u.alpha_floor, cloud.a);
        nebula = mix(u.background_rgb, cloud.rgb / max(cloud.a, u.alpha_floor), coverage);
    }
    return vec4<f32>(clamp((nebula + stars) * u.exposure, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}
"""

_UNIFORM_SIZE = 160  # Two matrices and eight floats.

_QUAD_VERTS = np.array(
    [
        [-1.0, -1.0],
        [1.0, -1.0],
        [1.0, 1.0],
        [-1.0, -1.0],
        [1.0, 1.0],
        [-1.0, 1.0],
    ],
    dtype=np.float32,
)


class WgpuRenderer(ParticleRenderer):
    """Offscreen wgpu-py renderer using instanced camera-facing Gaussian quads."""

    def __init__(self) -> None:
        self._adapter = wgpu.gpu.request_adapter_sync(power_preference="high-performance")
        if self._adapter is None:
            raise RuntimeError("No compatible WebGPU adapter found")
        self._device = self._adapter.request_device_sync()

        self._shader = self._device.create_shader_module(code=_WGSL_SHADER)

        self._uniform_buf = self._device.create_buffer(
            size=_UNIFORM_SIZE,
            usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST,
        )

        self._quad_buf = self._device.create_buffer_with_data(
            data=_QUAD_VERTS.tobytes(),
            usage=wgpu.BufferUsage.VERTEX,
        )

        bind_group_layout = self._device.create_bind_group_layout(
            entries=[
                {
                    "binding": 0,
                    "visibility": wgpu.ShaderStage.VERTEX | wgpu.ShaderStage.FRAGMENT,
                    "buffer": {"type": wgpu.BufferBindingType.uniform},
                }
            ]
        )
        self._bind_group = self._device.create_bind_group(
            layout=bind_group_layout,
            entries=[
                {
                    "binding": 0,
                    "resource": {
                        "buffer": self._uniform_buf,
                        "offset": 0,
                        "size": _UNIFORM_SIZE,
                    },
                }
            ],
        )

        self._particle_pipeline_layout = self._device.create_pipeline_layout(
            bind_group_layouts=[bind_group_layout]
        )
        self._pipeline = self._create_particle_pipeline(
            "vs_main", "fs_main", wgpu.TextureFormat.rgba8unorm, wgpu.BlendFactor.src_alpha,
        )
        self._hdr_pipeline: wgpu.GPURenderPipeline | None = None
        self._resolve_pipeline: wgpu.GPURenderPipeline | None = None
        self._volume_pipeline: wgpu.GPURenderPipeline | None = None
        self._volume_resolve_pipeline: wgpu.GPURenderPipeline | None = None

        self._instance_buf: wgpu.GPUBuffer | None = None
        self._target_tex: wgpu.GPUTexture | None = None
        self._target_view: wgpu.GPUTextureView | None = None
        self._target_size: tuple[int, int] = (0, 0)
        self._hdr_tex: wgpu.GPUTexture | None = None
        self._hdr_view: wgpu.GPUTextureView | None = None
        self._resolve_bind_group: wgpu.GPUBindGroup | None = None
        self._star_tex: wgpu.GPUTexture | None = None
        self._star_view: wgpu.GPUTextureView | None = None
        self._volume_resolve_bind_group: wgpu.GPUBindGroup | None = None

        self._cloud: ParticleCloud | None = None
        self._packed_instances: np.ndarray | None = None
        self._instances_sorted = False
        self._count: int = 0
        self._has_stars = False

    def _create_particle_pipeline(
        self,
        vertex_entry: str,
        fragment_entry: str,
        texture_format: str,
        color_src_factor: str,
        *,
        star_compositing: bool = False,
    ) -> wgpu.GPURenderPipeline:
        target = {
            "format": texture_format,
            "blend": {
                "color": {
                    "src_factor": color_src_factor,
                    "dst_factor": wgpu.BlendFactor.one_minus_src_alpha,
                    "operation": wgpu.BlendOperation.add,
                },
                "alpha": {
                    "src_factor": wgpu.BlendFactor.one,
                    "dst_factor": wgpu.BlendFactor.one_minus_src_alpha,
                    "operation": wgpu.BlendOperation.add,
                },
            },
        }
        return self._device.create_render_pipeline(
            layout=self._particle_pipeline_layout,
            vertex={
                "module": self._shader,
                "entry_point": vertex_entry,
                "buffers": [
                    {
                        "array_stride": 8,
                        "step_mode": wgpu.VertexStepMode.vertex,
                        "attributes": [
                            {"format": wgpu.VertexFormat.float32x2, "offset": 0, "shader_location": 0},
                        ],
                    },
                    {
                        "array_stride": 32,
                        "step_mode": wgpu.VertexStepMode.instance,
                        "attributes": [
                            {"format": wgpu.VertexFormat.float32x3, "offset": 0, "shader_location": 1},
                            {"format": wgpu.VertexFormat.float32x3, "offset": 12, "shader_location": 2},
                            {"format": wgpu.VertexFormat.float32, "offset": 24, "shader_location": 3},
                            {"format": wgpu.VertexFormat.float32, "offset": 28, "shader_location": 4},
                        ],
                    },
                ],
            },
            primitive={
                "topology": wgpu.PrimitiveTopology.triangle_list,
                "cull_mode": wgpu.CullMode.none,
            },
            fragment={
                "module": self._shader,
                "entry_point": fragment_entry,
                "targets": [target, target] if star_compositing else [target],
            },
        )

    @property
    def backend_name(self) -> str:
        return "wgpu"

    @property
    def adapter_info(self) -> str:
        info = self._adapter.info
        return f"{info.get('device', 'unknown')} ({info.get('backend_type', '')})"

    def _ensure_target(self, width: int, height: int) -> None:
        if self._target_tex is not None and self._target_size == (width, height):
            return
        texture = self._device.create_texture(
            size=(width, height, 1),
            format=wgpu.TextureFormat.rgba8unorm,
            usage=wgpu.TextureUsage.RENDER_ATTACHMENT | wgpu.TextureUsage.COPY_SRC,
        )
        view = texture.create_view()
        if self._target_tex is not None:
            self._target_tex.destroy()
        self._release_hdr_target()
        self._target_tex = texture
        self._target_view = view
        self._target_size = (width, height)

    def _ensure_hdr_target(self) -> None:
        if self._hdr_tex is not None:
            return
        if self._resolve_pipeline is None:
            self._hdr_pipeline = self._create_particle_pipeline(
                "vs_hdr", "fs_hdr", wgpu.TextureFormat.rgba16float, wgpu.BlendFactor.one,
            )
            self._resolve_pipeline = self._create_resolve_pipeline("fs_resolve")
        self._hdr_tex = self._create_hdr_texture()
        self._hdr_view = self._hdr_tex.create_view()
        self._resolve_bind_group = self._bind_resolve(self._resolve_pipeline, self._hdr_view)

    def _ensure_star_target(self) -> None:
        if self._star_tex is not None:
            return
        if self._volume_resolve_pipeline is None:
            self._volume_pipeline = self._create_particle_pipeline(
                "vs_volume", "fs_volume", wgpu.TextureFormat.rgba16float, wgpu.BlendFactor.one,
                star_compositing=True,
            )
            self._volume_resolve_pipeline = self._create_resolve_pipeline("fs_resolve_volume")
        assert self._hdr_view is not None
        self._star_tex = self._create_hdr_texture()
        self._star_view = self._star_tex.create_view()
        self._volume_resolve_bind_group = self._bind_resolve(
            self._volume_resolve_pipeline, self._hdr_view, self._star_view,
        )

    def _create_hdr_texture(self) -> wgpu.GPUTexture:
        return self._device.create_texture(
            size=(*self._target_size, 1),
            format=wgpu.TextureFormat.rgba16float,
            usage=wgpu.TextureUsage.RENDER_ATTACHMENT | wgpu.TextureUsage.TEXTURE_BINDING,
        )
    def _create_resolve_pipeline(self, fragment_entry: str) -> wgpu.GPURenderPipeline:
        return self._device.create_render_pipeline(
            layout="auto",
            vertex={"module": self._shader, "entry_point": "vs_resolve"},
            fragment={
                "module": self._shader,
                "entry_point": fragment_entry,
                "targets": [{"format": wgpu.TextureFormat.rgba8unorm}],
            },
        )

    def _bind_resolve(
        self, pipeline: wgpu.GPURenderPipeline, *views: wgpu.GPUTextureView,
    ) -> wgpu.GPUBindGroup:
        return self._device.create_bind_group(
            layout=pipeline.get_bind_group_layout(0),
            entries=[
                {"binding": 0, "resource": {"buffer": self._uniform_buf, "size": _UNIFORM_SIZE}},
                *({"binding": index, "resource": view} for index, view in enumerate(views, 1)),
            ],
        )

    def _release_hdr_target(self) -> None:
        self._volume_resolve_bind_group = None
        self._star_view = None
        if self._star_tex is not None:
            self._star_tex.destroy()
            self._star_tex = None
        self._resolve_bind_group = None
        self._hdr_view = None
        if self._hdr_tex is not None:
            self._hdr_tex.destroy()
            self._hdr_tex = None

    def upload_scene(self, cloud: ParticleCloud, stars: StarField | None = None) -> float:
        """Upload the cloud and optional stars for per-frame view-depth compositing."""
        cloud.validate()
        if stars is not None:
            stars.validate()
        t0 = time.perf_counter()

        star_count = stars.count if stars is not None else 0
        packed = np.empty((cloud.count + star_count, 8), dtype=np.float32)
        nebula = packed[:cloud.count]
        nebula[:, 0:3] = cloud.positions
        nebula[:, 3:6] = cloud.colors
        nebula[:, 6] = cloud.sizes
        nebula[:, 7] = cloud.opacities
        if stars is not None:
            stellar = packed[cloud.count:]
            stellar[:, 0:3] = stars.positions
            stellar[:, 3:6] = stars.colors
            stellar[:, 6] = stars.radii
            stellar[:, 7] = -stars.intensities
        instance_buf = self._device.create_buffer_with_data(
            data=packed.tobytes(),
            usage=wgpu.BufferUsage.VERTEX | wgpu.BufferUsage.COPY_DST,
        )
        if self._instance_buf is not None:
            self._instance_buf.destroy()
        self._instance_buf = instance_buf
        self._cloud = cloud
        self._count = len(packed)
        self._has_stars = star_count > 0
        self._packed_instances = packed
        self._instances_sorted = False
        return (time.perf_counter() - t0) * 1000.0

    def render_frame(self, pose: CameraPose, config: RenderConfig) -> np.ndarray:
        if self._cloud is None or self._instance_buf is None or self._packed_instances is None:
            raise RuntimeError("upload_scene() must be called before render_frame()")

        alpha_floor = float(config.alpha_floor) if config.normalize_alpha else 0.0
        if config.normalize_alpha and not (np.isfinite(alpha_floor) and alpha_floor > 0.0):
            raise ValueError("alpha_floor must be finite and positive")

        self._ensure_target(config.width, config.height)
        assert self._target_tex is not None and self._target_view is not None
        color_view = self._target_view
        particle_pipeline = self._pipeline
        background = tuple(float(channel) for channel in config.background_rgb)
        clear_color = (*background, 1.0)
        use_hdr = config.normalize_alpha or self._has_stars
        if use_hdr:
            self._ensure_hdr_target()
            assert self._hdr_view is not None and self._hdr_pipeline is not None
            color_view = self._hdr_view
            particle_pipeline = self._hdr_pipeline
            clear_color = (0.0, 0.0, 0.0, 0.0)
        if self._has_stars:
            self._ensure_star_target()
            assert self._volume_pipeline is not None
            particle_pipeline = self._volume_pipeline

        view = look_at(pose.eye, pose.target, pose.up)
        aspect = config.width / float(config.height)
        proj = perspective(pose.fov_y_deg, aspect, pose.near, pose.far, z_zero_to_one=True)

        if config.sort_back_to_front or self._has_stars:
            # Ascending view-space Z draws farthest particles first.
            positions = self._packed_instances if self._has_stars else self._cloud.positions
            z_view = (
                positions[:, 0] * view[2, 0]
                + positions[:, 1] * view[2, 1]
                + positions[:, 2] * view[2, 2]
                + view[2, 3]
            )
            order = np.argsort(z_view, kind="stable") if self._has_stars else np.argsort(z_view)
            self._device.queue.write_buffer(self._instance_buf, 0, self._packed_instances[order].tobytes())
            self._instances_sorted = True
        elif self._instances_sorted:
            self._device.queue.write_buffer(self._instance_buf, 0, self._packed_instances.tobytes())
            self._instances_sorted = False

        # WGSL mat4x4<f32> is column-major; transpose row-major NumPy matrices.
        u_bytes = (
            np.ascontiguousarray(view.T, dtype=np.float32).tobytes()
            + np.ascontiguousarray(proj.T, dtype=np.float32).tobytes()
            + struct.pack(
                "<8f",
                float(config.softness),
                float(config.exposure),
                float(config.dolly_size_boost) if config.normalize_alpha else 0.0,
                default_camera_z(self._cloud.fov_y_deg) if use_hdr else 0.0,
                *background,
                alpha_floor,
            )
        )
        self._device.queue.write_buffer(self._uniform_buf, 0, u_bytes)

        encoder = self._device.create_command_encoder()
        color_views = [color_view, self._star_view] if self._has_stars else [color_view]
        render_pass = encoder.begin_render_pass(color_attachments=[
            {
                "view": attachment,
                "load_op": wgpu.LoadOp.clear,
                "store_op": wgpu.StoreOp.store,
                "clear_value": clear_color,
            }
            for attachment in color_views
        ])
        render_pass.set_pipeline(particle_pipeline)
        render_pass.set_bind_group(0, self._bind_group)
        render_pass.set_vertex_buffer(0, self._quad_buf)
        render_pass.set_vertex_buffer(1, self._instance_buf)
        render_pass.draw(6, self._count, 0, 0)
        render_pass.end()

        if use_hdr:
            resolve_pipeline = self._volume_resolve_pipeline if self._has_stars else self._resolve_pipeline
            resolve_bind_group = (
                self._volume_resolve_bind_group if self._has_stars else self._resolve_bind_group
            )
            assert resolve_pipeline is not None and resolve_bind_group is not None
            resolve_pass = encoder.begin_render_pass(
                color_attachments=[
                    {
                        "view": self._target_view,
                        "load_op": wgpu.LoadOp.clear,
                        "store_op": wgpu.StoreOp.store,
                        "clear_value": (0.0, 0.0, 0.0, 1.0),
                    }
                ]
            )
            resolve_pass.set_pipeline(resolve_pipeline)
            resolve_pass.set_bind_group(0, resolve_bind_group)
            resolve_pass.draw(3)
            resolve_pass.end()

        self._device.queue.submit([encoder.finish()])

        # Read back RGBA8 texture (top-to-bottom row order).
        bytes_per_row = config.width * 4
        raw = self._device.queue.read_texture(
            {"texture": self._target_tex, "origin": (0, 0, 0)},
            {"bytes_per_row": bytes_per_row, "rows_per_image": config.height},
            (config.width, config.height, 1),
        )
        rgba = np.frombuffer(raw, dtype=np.uint8).reshape((config.height, config.width, 4))
        return np.ascontiguousarray(rgba[:, :, :3])

    def close(self) -> None:
        self._release_hdr_target()
        self._hdr_pipeline = None
        self._resolve_pipeline = None
        self._volume_pipeline = None
        self._volume_resolve_pipeline = None
        self._target_view = None
        self._cloud = None
        self._packed_instances = None
        if self._instance_buf is not None:
            self._instance_buf.destroy()
            self._instance_buf = None
        if self._target_tex is not None:
            self._target_tex.destroy()
            self._target_tex = None
        if self._quad_buf is not None:
            self._quad_buf.destroy()
            self._quad_buf = None
        if self._uniform_buf is not None:
            self._uniform_buf.destroy()
            self._uniform_buf = None
