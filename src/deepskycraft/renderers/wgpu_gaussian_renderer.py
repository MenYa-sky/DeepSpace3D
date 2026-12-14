"""Headless depth-sorted EWA Gaussian splats with linear HDR stellar photometry."""
from __future__ import annotations

from dataclasses import dataclass
import math
import time

import numpy as np
import wgpu

from ..contracts import CameraPose, StarField, default_camera_z, look_at
from ..gaussian_cloud import GaussianNebulaCloud
from .wgpu_volume_renderer import WgpuVolumeRenderer


@dataclass(frozen=True)
class GaussianRenderConfig:
    width: int = 1280
    height: int = 720
    exposure: float = 1.0

    def __post_init__(self):
        if min(self.width, self.height) < 1 or not 0 < self.exposure < math.inf:
            raise ValueError("Invalid Gaussian render size or exposure")


_SHADER = """
struct Scene {
    view: mat4x4<f32>, size: vec2<f32>, focal: f32, near: f32,
    far: f32, exposure: f32, center_depth: f32, pad: f32,
};
struct Gaussian { pos_alpha: vec4<f32>, scale: vec4<f32>, rotation: vec4<f32>, color: vec4<f32> };
struct Star { pos_radius: vec4<f32>, light: vec4<f32> };
@group(0) @binding(0) var<uniform> u: Scene;
@group(0) @binding(1) var<storage,read> particles: array<Gaussian>;
@group(0) @binding(2) var<storage,read> indices: array<u32>;
@group(0) @binding(3) var<storage,read> stars: array<Star>;
@group(0) @binding(4) var hdr: texture_2d<f32>;
struct Vertex {
    @builtin(position) position: vec4<f32>, @location(0) delta: vec2<f32>,
    @location(1) @interpolate(flat) conic: vec3<f32>,
    @location(2) @interpolate(flat) light: vec4<f32>,
};
fn corner(i: u32) -> vec2<f32> {
    return vec2<f32>(f32(i & 1u), f32(i >> 1u)) * 2.0 - 1.0;
}
fn outside() -> Vertex {
    return Vertex(vec4<f32>(2,2,0,1), vec2<f32>(0), vec3<f32>(0), vec4<f32>(0));
}
fn clip(v: vec3<f32>, delta: vec2<f32>) -> vec4<f32> {
    return vec4<f32>((v.xy * (u.focal / -v.z) + delta) * 2.0 / u.size, 0, 1);
}
fn rotate(q: vec4<f32>, axis: vec3<f32>) -> vec3<f32> {
    return axis + 2.0 * cross(q.yzw, cross(q.yzw, axis) + q.x * axis);
}
fn project_axis(q: vec4<f32>, axis: vec3<f32>, center: vec3<f32>) -> vec2<f32> {
    let a = (u.view * vec4<f32>(rotate(q, axis), 0)).xyz;
    return (a.xy - center.xy * (a.z / center.z)) * (u.focal / -center.z);
}
@vertex fn splat(@builtin(vertex_index) i: u32, @builtin(instance_index) id: u32) -> Vertex {
    let p = particles[indices[id]];
    let v = (u.view * vec4<f32>(p.pos_alpha.xyz, 1)).xyz;
    let sx = project_axis(p.rotation, vec3<f32>(p.scale.x,0,0), v);
    let sy = project_axis(p.rotation, vec3<f32>(0,p.scale.y,0), v);
    let sz = project_axis(p.rotation, vec3<f32>(0,0,p.scale.z), v);
    // A = J W R S. Accumulate A A^T without materializing the 3D covariance.
    let x = vec3<f32>(sx.x, sy.x, sz.x);
    let y = vec3<f32>(sx.y, sy.y, sz.y);
    let xx = dot(x,x) + 0.35;
    let yy = dot(y,y) + 0.35;
    let xy = dot(x,y);
    let det = max(0.1225, xx*yy - xy*xy);
    let major = 0.5*(xx+yy) + length(vec2<f32>(0.5*(xx-yy), xy));
    var axis = vec2<f32>(1,0);
    if (abs(xy) > 1e-6) { axis = normalize(vec2<f32>(major-yy, xy)); }
    else if (yy > xx) { axis = vec2<f32>(0,1); }
    let ext = min(vec2<f32>(256), 3.3 * sqrt(vec2<f32>(major, det / major)));
    let offset = ext * corner(i);
    let delta = axis*offset.x + vec2<f32>(-axis.y,axis.x)*offset.y;
    let energy = sqrt(max(0.0, dot(cross(x,y),cross(x,y))) / det);
    let alpha = p.pos_alpha.w * min(energy,1.0) * smoothstep(u.near, max(0.15,u.near+0.01), -v.z);
    return Vertex(clip(v, delta), delta, vec3<f32>(yy,-xy,xx)/det, vec4<f32>(p.color.rgb*alpha,alpha));
}
@fragment fn gas(v: Vertex) -> @location(0) vec4<f32> {
    let d = v.delta;
    let g = exp(-0.5 * dot(v.conic, vec3<f32>(d.x*d.x, 2*d.x*d.y, d.y*d.y)));
    if (g < 1.0/255.0) { discard; }
    return v.light*g;
}
fn star(i: u32, id: u32, front: bool) -> Vertex {
    let s = stars[id];
    let v = (u.view * vec4<f32>(s.pos_radius.xyz,1)).xyz;
    let z = -v.z;
    if (z <= u.near || z >= u.far || (z < u.center_depth) != front) { return outside(); }
    // Photo radii enclose four standard deviations. Bound close lens crossings.
    let projected = u.focal*s.pos_radius.w/(4*z);
    let core = clamp(projected, 1.0, 3.8);
    // Conserve flux under the core filter so distant faint photo stars do not pile into a bright snowstorm.
    let flux = clamp(projected*projected/(core*core), 0.11, 1.0);
    let uv = corner(i) * 4.0;
    return Vertex(clip(v, uv*core), uv, vec3<f32>(0),
                  vec4<f32>(s.light.rgb*flux*smoothstep(u.near,u.near+0.12,z),0));
}
@vertex fn back_star(@builtin(vertex_index) i: u32, @builtin(instance_index) id: u32) -> Vertex {
    return star(i,id,false);
}
@vertex fn front_star(@builtin(vertex_index) i: u32, @builtin(instance_index) id: u32) -> Vertex {
    return star(i,id,true);
}
@fragment fn starlight(v: Vertex) -> @location(0) vec4<f32> {
    let r2 = dot(v.delta,v.delta);
    return v.light*(0.97*exp(-0.5*r2) + 0.03*exp(-0.18*r2));
}
@vertex fn fullscreen(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    return vec4<f32>(f32(i & 1u)*4-1, f32(i >> 1u)*4-1, 0, 1);
}
@fragment fn resolve(@builtin(position) pixel: vec4<f32>) -> @location(0) vec4<f32> {
    let light = textureLoad(hdr, vec2<i32>(pixel.xy), 0).rgb * u.exposure;
    let c = light / (1.0 + light);
    let srgb = select(1.055*pow(c,vec3<f32>(1.0/2.4))-0.055, 12.92*c, c <= vec3<f32>(0.0031308));
    return vec4<f32>(srgb,1);
}
"""


class WgpuGaussianRenderer:
    backend_name = "wgpu-gaussian"

    def __init__(self):
        adapter = wgpu.gpu.request_adapter_sync(power_preference="high-performance")
        self.adapter_info = f"{adapter.info['device']} ({adapter.info['backend_type']})"
        self._device = adapter.request_device_sync()
        self._buffers = []
        self._targets = []
        self._size = None
        self._positions = None
        try:
            self._uniform = self._device.create_buffer(size=96, usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST)
            module = self._device.create_shader_module(code=_SHADER)
            def pipeline(vertex, fragment, fmt, destination=None):
                target = {"format": fmt}
                if destination:
                    component = {"operation": "add", "src_factor": "one", "dst_factor": destination}
                    target["blend"] = {"color": component, "alpha": component}
                return self._device.create_render_pipeline(
                    layout="auto", primitive={"topology": "triangle-strip"},
                    vertex={"module": module, "entry_point": vertex},
                    fragment={"module": module, "entry_point": fragment, "targets": [target]},
                )
            self._gas = pipeline("splat", "gas", "rgba16float", "one-minus-src-alpha")
            self._back = pipeline("back_star", "starlight", "rgba16float", "one")
            self._front = pipeline("front_star", "starlight", "rgba16float", "one")
            self._resolve = pipeline("fullscreen", "resolve", "rgba8unorm")
        except Exception:
            self._device.destroy()
            raise

    def _bind(self, pipeline, entries):
        return self._device.create_bind_group(layout=pipeline.get_bind_group_layout(0), entries=[
            {"binding": 0, "resource": {"buffer": self._uniform}},
            *({"binding": binding, "resource": resource} for binding, resource in entries),
        ])

    def upload_scene(self, cloud: GaussianNebulaCloud, stars: StarField | None = None) -> float:
        if self._device is None:
            raise RuntimeError("Renderer is closed")
        start = time.perf_counter()
        packed = np.zeros((max(1, cloud.count), 16), np.float32)
        data = packed[:cloud.count]
        data[:, :3], data[:, 3], data[:, 4:7] = cloud.positions, cloud.opacities, cloud.scales
        data[:, 8:12], data[:, 12:15] = cloud.rotations, cloud.colors
        count = 0 if stars is None else stars.count
        stellar = np.zeros((max(1, count), 8), np.float32)
        if count:
            stellar[:, :3], stellar[:, 3] = stars.positions, stars.radii
            # The separator measures peak RGB in the source photo's sRGB transfer curve.
            measured = stars.colors * stars.intensities[:, None]
            linear = np.where(measured <= 0.04045, measured / 12.92, ((measured + 0.055) / 1.055)**2.4)
            stellar[:, 4:7] = linear / np.maximum(0.20, 1 - linear)
        buffers = []
        try:
            for values, usage in ((packed, 0), (np.zeros(len(packed), np.uint32), wgpu.BufferUsage.COPY_DST), (stellar, 0)):
                buffers.append(self._device.create_buffer_with_data(data=values, usage=wgpu.BufferUsage.STORAGE | usage))
            gas_group = self._bind(self._gas, [(1, {"buffer": buffers[0]}), (2, {"buffer": buffers[1]})])
            star_groups = [self._bind(p, [(3, {"buffer": buffers[2]})]) for p in (self._back, self._front)]
        except Exception:
            for buf in buffers:
                buf.destroy()
            raise
        for buf in self._buffers:
            buf.destroy()
        self._buffers, self._gas_group, self._star_groups = buffers, gas_group, star_groups
        self._positions = cloud.positions.copy()
        self._star_count = count
        return (time.perf_counter() - start) * 1000

    def _resize(self, w, h):
        if self._size == (w, h):
            return
        textures = []
        try:
            for fmt, use in (("rgba16float", wgpu.TextureUsage.TEXTURE_BINDING), ("rgba8unorm", wgpu.TextureUsage.COPY_SRC)):
                textures.append(self._device.create_texture(size=(w,h,1), format=fmt,
                                                            usage=use | wgpu.TextureUsage.RENDER_ATTACHMENT))
            views = [t.create_view() for t in textures]
            group = self._bind(self._resolve, [(4, views[0])])
        except Exception:
            for tex in textures:
                tex.destroy()
            raise
        for tex in self._targets:
            tex.destroy()
        self._size, self._targets, self._views, self._resolve_group = (w,h), textures, views, group

    def render_frame(self, pose: CameraPose, config: GaussianRenderConfig) -> np.ndarray:
        if self._device is None or self._positions is None:
            raise RuntimeError("An open renderer with an uploaded scene is required")
        w, h = config.width, config.height
        self._resize(w,h)
        view = look_at(pose.eye, pose.target, pose.up)
        depth = -np.einsum("ij,j->i", self._positions, view[2,:3]) - view[2,3]
        visible = np.flatnonzero((depth > pose.near) & (depth < pose.far))
        order = visible[np.argsort(-depth[visible], kind="stable")].astype(np.uint32)
        queue = self._device.queue
        if len(order):
            queue.write_buffer(self._buffers[1], 0, order)
        focal = 0.5 * h * default_camera_z(pose.fov_y_deg)
        uniform = np.array([w,h,focal,pose.near,pose.far,config.exposure,-view[2,3],0], np.float32)
        queue.write_buffer(self._uniform, 0, view.T.tobytes() + uniform.tobytes())
        encoder = self._device.create_command_encoder()
        hdr = WgpuVolumeRenderer._begin_pass(encoder, self._views[0], "clear")
        for pipeline, group, count in ((self._back, self._star_groups[0], self._star_count),
                                       (self._gas, self._gas_group, len(order)),
                                       (self._front, self._star_groups[1], self._star_count)):
            if count:
                hdr.set_pipeline(pipeline)
                hdr.set_bind_group(0, group)
                hdr.draw(4, count)
        hdr.end()
        output = WgpuVolumeRenderer._begin_pass(encoder, self._views[1], "clear")
        output.set_pipeline(self._resolve)
        output.set_bind_group(0, self._resolve_group)
        output.draw(3)
        output.end()
        queue.submit([encoder.finish()])
        raw = queue.read_texture({"texture": self._targets[1]}, {"bytes_per_row": w*4}, (w,h,1))
        return np.ascontiguousarray(np.frombuffer(raw, np.uint8).reshape(h,w,4)[:,:,:3])

    def close(self):
        if self._device is not None:
            for resource in self._buffers + self._targets:
                resource.destroy()
            self._uniform.destroy()
            self._device.destroy()
            self._device = self._positions = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
