"""Headless wgpu renderer for full-resolution, displaced optical cloud slices."""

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
from PIL import Image

from ..contracts import CameraPose, StarField, default_camera_z, look_at, perspective
from ..hd_cloud import HdNebulaCloud, _OVERSCAN, _to_optical
from ..star_separation import StarSpriteAtlas
from ..stellar_profiles import fit_star_profiles
from .drift_shader import DRIFT_SHADER
from .local_volume_shader import VOLUME_SHADER
from .wgpu_volume_renderer import WgpuVolumeRenderer


_SHADER = """
struct Scene {
    view_proj: mat4x4<f32>,
    inverse_view_proj: mat4x4<f32>,
    eye: vec3<f32>,
    home_z: f32,
    aspect: f32,
    grazing: f32,
    exposure: f32,
    near_plane: f32,
    calibrate_sprite_flux: f32,
    relative_focal_length: f32,
    closeup_sharpen: f32,
    micro_filament: f32,
    zoom_factor: f32,
    floating_mode: f32,
    photo_star_count: f32,
    focal_pixels: f32,
    veil_offset: f32,
    drift_samples: f32,
    volume_steps: f32,
    lit: f32,
    previous: mat4x4<f32>,
    following: mat4x4<f32>,
    half_viewport: vec2<f32>,
};
@group(0) @binding(0) var<uniform> scene: Scene;
@group(0) @binding(1) var smooth_sampler: sampler;
@group(0) @binding(2) var geometry: texture_2d<f32>;
@group(0) @binding(3) var underlay: texture_2d<f32>;
@group(0) @binding(4) var foreground: texture_2d<f32>;
@group(0) @binding(5) var optical_image: texture_2d<f32>;
@group(0) @binding(6) var sprite_atlas: texture_2d<f32>;
@group(0) @binding(7) var stellar_image: texture_2d<f32>;
@group(0) @binding(8) var veil: texture_2d<f32>;

struct SliceVertex {
    @builtin(position) clip: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) world: vec3<f32>,
    @location(2) @interpolate(flat) weight: f32,
};

fn home_uv(world: vec3<f32>) -> vec2<f32> {
    let scale = 1.0 - world.z / scene.home_z;
    return vec2<f32>(0.5) + 0.5 * world.xy / (scale * vec2<f32>(scene.aspect, -1.0));
}

fn displaced(uv: vec2<f32>, z: f32) -> vec3<f32> {
    let xy = (uv * 2.0 - 1.0) * vec2<f32>(scene.aspect, -1.0);
    return vec3<f32>(xy * (1.0 - z / scene.home_z), z);
}

@vertex
fn cloud_slice(@location(0) uv: vec2<f32>, @location(1) slice: vec3<f32>) -> SliceVertex {
    let surfaces = textureSampleLevel(geometry, smooth_sampler, uv, 0.0);
    let layer = select(surfaces.xy, surfaces.zw, slice.z == 1.0);
    let home = all(scene.eye == vec3<f32>(0.0, 0.0, scene.home_z));
    let z = select(layer.x + slice.x * layer.y, surfaces.x + 0.5 * surfaces.y + scene.veil_offset, slice.z > 1.0);
    let world = displaced(uv, select(z, 0.0, home));
    return SliceVertex(scene.view_proj * vec4<f32>(world, 1.0), uv, world, slice.y);
}

fn grazing_weight(world: vec3<f32>) -> f32 {
    let normal = cross(dpdx(world), dpdy(world));
    let view_ray = scene.eye - world;
    let home_ray = vec3<f32>(0.0, 0.0, scene.home_z) - world;
    let relative_angle = abs(dot(normal, normalize(view_ray)))
                       / max(1e-8, abs(dot(normal, normalize(home_ray))));
    if (scene.floating_mode > 0.0) {
        // Roll off light at a relief fold before its back face is culled.
        return smoothstep(0.0, 0.18, relative_angle)
             * mix(1.0, smoothstep(0.08, 0.52, relative_angle), scene.grazing);
    }
    return mix(1.0, 0.12 + 0.88 * smoothstep(0.08, 0.62, relative_angle), scene.grazing);
}

const LUMA: vec3<f32> = vec3<f32>(0.2126, 0.7152, 0.0722);

fn foreground_fade(view_depth: f32) -> f32 {
    return smoothstep(scene.near_plane + 0.08, scene.near_plane + 0.55, view_depth);
}

fn hash_cell(cell: vec3<f32>) -> f32 {
    var h = fract(cell * vec3<f32>(0.1031, 0.1030, 0.0973));
    h += dot(h, h.yxz + 33.33);
    return fract((h.x + h.y) * h.z);
}

fn value_noise(p: vec3<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let t = f * f * (3.0 - 2.0 * f);
    let x = vec3<f32>(1, 0, 0);
    let y = x.zxy;
    let z = x.yzx;
    let a = mix(hash_cell(i), hash_cell(i+x), t.x);
    let b = mix(hash_cell(i+y), hash_cell(i+x+y), t.x);
    let c = mix(hash_cell(i+z), hash_cell(i+x+z), t.x);
    let d = mix(hash_cell(i+y+z), hash_cell(i+x+y+z), t.x);
    return mix(mix(a,b,t.y), mix(c,d,t.y), t.z);
}

fn filament_light(light: vec3<f32>, world: vec3<f32>) -> vec3<f32> {
    let strength = scene.micro_filament * smoothstep(1.08, 2.40, scene.zoom_factor);
    if (strength == 0.0) { return light; }
    // Stretch the noise obliquely through the slab. Fade subpixel octaves
    // using their projected footprint so small previews stay temporally stable.
    let p = vec3<f32>(world.x + 0.58*world.y, world.y - 0.58*world.x, world.z)
          * vec3<f32>(145.0, 52.0, 87.0);
    let footprint = max(length(dpdx(p)), length(dpdy(p)));
    let band = 1.0 - smoothstep(0.35, 1.0, footprint);
    let mask = smoothstep(0.03, 0.14, dot(1.0 - exp(-light), LUMA));
    if (mask * band == 0.0) { return light; }
    let coarse = value_noise(p);
    let fine = value_noise(p.yzx * 2.03 + vec3<f32>(19.2, 7.6, 31.4));
    let field = coarse + 0.36 * (fine - 0.5) * (1.0 - smoothstep(0.35, 1.0, 2.03*footprint));
    let ridge = 0.5 - smoothstep(0.01, 0.31, abs(field - 0.5));
    return light * (1.0 + 0.24 * ridge * mask * band * strength);
}

@fragment
fn shade_main(slice: SliceVertex) -> @location(0) vec4<f32> {
    var weight = slice.weight * grazing_weight(slice.world);
    if (scene.floating_mode > 0.0) {
        weight *= smoothstep(scene.near_plane + 0.02, scene.near_plane + 0.28, 1.0 / slice.clip.w);
    }
    let light = textureSampleLevel(underlay, smooth_sampler, slice.uv, 0.0).rgb;
    return vec4<f32>(filament_light(light, slice.world) * weight, weight);
}

@fragment
fn shade_front(slice: SliceVertex) -> @location(0) vec4<f32> {
    let layer = textureSampleLevel(foreground, smooth_sampler, slice.uv, 0.0);
    var weight = slice.weight * grazing_weight(slice.world);
    var optical_depth = layer.a;
    if (scene.floating_mode > 0.0) {
        // Fragment position.w is the reciprocal of clip.w, i.e. view depth.
        weight *= foreground_fade(1.0 / slice.clip.w);
        if (scene.veil_offset > 0.0) {
            // Near-black dust pixels represent the full home-ray column.
            // Allow background scatter through that matte inside the foreground.
            let dark = 1.0 - smoothstep(0.012, 0.06, dot(layer.rgb, LUMA));
            let close = smoothstep(2.20, 3.50, scene.zoom_factor);
            optical_depth = mix(layer.a, min(layer.a, 0.85), dark * close);
        }
    }
    let coverage = 1.0 - exp(-optical_depth * weight);
    return vec4<f32>(filament_light(layer.rgb, slice.world) * coverage, coverage);
}

fn ray_uv(point: vec3<f32>, z: f32) -> vec2<f32> {
    let distance = point.z - scene.eye.z;
    let t = (z - scene.eye.z) / min(-1e-6, distance);
    return home_uv(mix(scene.eye, point, t));
}

fn layer_fraction(star_z: f32, eye_z: f32, layer: vec2<f32>) -> f32 {
    let half_width = max(0.003, layer.y * 0.5);
    let near = layer.x + half_width;
    let far = layer.x - half_width;
    return smoothstep(far, near, eye_z) - smoothstep(far, near, star_z);
}

fn inside(uv: vec2<f32>) -> bool {
    return all(uv >= vec2<f32>(0.0)) && all(uv <= vec2<f32>(1.0));
}

fn quad_corner(index: u32) -> vec2<f32> {
    let corners = array<vec2<f32>, 4>(
        vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, -1.0),
        vec2<f32>(-1.0, 1.0), vec2<f32>(1.0, 1.0)
    );
    return corners[index];
}

struct Billboard {
    clip: vec4<f32>,
    world: vec3<f32>,
    fade: f32,
    sweep: vec3<f32>,
};

struct Exposure {
    sweep: vec3<f32>,
    shift: vec2<f32>,
};

// The sweep xy spans half the exposure in
// units of PSF radius. z is the number of integration samples, or zero
// for a stationary star. No history buffer or re-projected cloud pixels.
fn shutter(center: vec3<f32>, half_pixels: f32) -> Exposure {
    let still = Exposure(vec3<f32>(0.0), vec2<f32>(0.0));
    if (scene.half_viewport.x == 0.0 || half_pixels < 0.01) { return still; }
    let at = scene.view_proj * vec4<f32>(center, 1.0);
    let before = scene.previous * vec4<f32>(center, 1.0);
    let after = scene.following * vec4<f32>(center, 1.0);
    // Clip each half-exposure in homogeneous space. An adjacent *frame*
    // crossing the near plane must not turn off the visible shutter.
    let gap = max(0.0, at.w - scene.near_plane);
    let t0 = min(0.30, gap / max(0.000001, at.w - before.w));
    let t1 = min(0.30, gap / max(0.000001, at.w - after.w));
    let a = mix(at, before, t0);
    let b = mix(at, after, t1);
    let travel = (b.xy / b.w - a.xy / a.w) * scene.half_viewport;
    let span = length(travel);
    let speed = span / max(0.00001, t0+t1);
    if (speed <= 1.5) { return still; }
    let length_px = min(64.0, span * smoothstep(1.5, 9.0, speed));
    // Perspective and near clipping make the two time intervals asymmetric.
    // Move the quad to the actual midpoint, preserving its normalized kernel.
    let shift = (0.5 * (a.xy / a.w + b.xy / b.w) - at.xy / at.w) * (length_px / span);
    return Exposure(vec3<f32>(travel * (0.5 * length_px / (span * half_pixels)),
                               max(2.0, ceil(length_px))), shift);
}

fn exposure_sample(i: u32, count: f32) -> vec2<f32> {
    let phase = (2.0 * f32(i) + 1.0) / count - 1.0;
    return vec2<f32>(phase, 1.0 - 0.55 * phase * phase);
}

fn photo_emergence(origin: vec2<f32>, brightness: f32) -> f32 {
    if (scene.floating_mode == 0.0 || origin.x >= scene.photo_star_count) {
        return 1.0;
    }
    let distance_ratio = length(scene.eye) / scene.home_z;
    let far = smoothstep(1.35, 2.65, distance_ratio);
    let inverse_square = 1.0 / max(1.0, distance_ratio * distance_ratio);
    let landmark = smoothstep(0.68, 1.32, brightness);
    let visibility = mix(inverse_square * inverse_square, 1.0, max(landmark, 0.58 * origin.y));
    return mix(1.0, visibility, far);
}

fn billboard(center: vec3<f32>, radius: f32, corner: vec2<f32>, extra: bool) -> Billboard {
    let depth = (scene.view_proj * vec4<f32>(center, 1.0)).w;
    if (depth <= scene.near_plane) {
        return Billboard(vec4<f32>(2.0, 2.0, 0.0, 1.0), center, 0.0, vec3<f32>(0.0));
    }
    // Bound the angular footprint and fade the star before a lens crossing.
    let fade_distance = max(scene.near_plane + 0.05, 0.35);
    let home_depth = max(0.05, scene.home_z - center.z);
    let ratio = min(1.0, depth / (home_depth * scene.relative_focal_length));
    let damped = min(pow(ratio, 0.80), 1.18 * ratio);
    var size = radius * damped * min(1.0, depth / fade_distance);
    var fade = smoothstep(scene.near_plane, fade_distance, depth);
    if (extra) {
        let half_pixels = radius * scene.focal_pixels / depth;
        let filtered = clamp(half_pixels, 1.85, 5.5);
        size = filtered * depth / scene.focal_pixels;
        fade *= min(1.0, pow(half_pixels / filtered, 2.0));
        fade *= smoothstep(scene.near_plane, 0.85, depth);
    }
    let right = normalize(vec3<f32>(scene.view_proj[0].x, scene.view_proj[1].x, scene.view_proj[2].x));
    let up = normalize(vec3<f32>(scene.view_proj[0].y, scene.view_proj[1].y, scene.view_proj[2].y));
    let world = center + size * (corner.x * right + corner.y * up);
    let exposure = shutter(center, size * scene.focal_pixels / depth);
    let sweep = exposure.sweep;
    var clip = scene.view_proj * vec4<f32>(world, 1.0);
    if (sweep.z > 0.0) {
        let origin = scene.view_proj * vec4<f32>(center, 1.0);
        clip += vec4<f32>((clip.xy - origin.xy) * abs(sweep.xy) + exposure.shift * clip.w, 0.0, 0.0);
    }
    return Billboard(clip, world, fade, sweep);
}

fn body_optical_depth(body: vec3<f32>) -> f32 {
    return min(1.2, 0.72 * dot(body, vec3<f32>(0.2126, 0.7152, 0.0722)));
}

fn stellar_transmission(world: vec3<f32>, uv: vec2<f32>) -> f32 {
    if (scene.drift_samples > 0.0) { return 1.0; }
    if (scene.floating_mode > 0.0 && (!inside(uv) || world.z >= scene.eye.z)) {
        return 1.0;
    }
    let initial = textureSampleLevel(geometry, smooth_sampler, uv, 0.0);
    // Refine the two intersections along the current pixel's ray. At home both
    // reduce to the original star coordinates, even at a displacement edge.
    let dust_guess = ray_uv(world, initial.z);
    let body_guess = ray_uv(world, initial.x);
    let dust_layer = textureSampleLevel(geometry, smooth_sampler, dust_guess, 0.0).zw;
    let body_layer = textureSampleLevel(geometry, smooth_sampler, body_guess, 0.0).xy;
    let dust_uv = ray_uv(world, dust_layer.x);
    let body_uv = ray_uv(world, body_layer.x);
    let dust = textureSampleLevel(underlay, smooth_sampler, dust_uv, 0.0).a;
    let body = textureSampleLevel(underlay, smooth_sampler, body_uv, 0.0).rgb;
    var dust_fraction = select(0.0, layer_fraction(world.z, scene.eye.z, dust_layer), inside(dust_uv));
    let body_fraction = select(0.0, layer_fraction(world.z, scene.eye.z, body_layer), inside(body_uv));
    if (scene.floating_mode > 0.0) {
        let dust_view_depth = (scene.view_proj * vec4<f32>(displaced(dust_uv, dust_layer.x), 1.0)).w;
        dust_fraction *= foreground_fade(dust_view_depth);
    }
    var veil_depth = 0.0;
    if (scene.veil_offset > 0.0) {
        let guess = ray_uv(world, initial.x + 0.5 * initial.y + scene.veil_offset);
        let base = textureSampleLevel(geometry, smooth_sampler, guess, 0.0).xy;
        let layer = vec2<f32>(base.x + 0.5 * base.y + scene.veil_offset, 0.0);
        let veil_uv = ray_uv(world, layer.x);
        if (inside(veil_uv)) {
            let veil_view_depth = (scene.view_proj * vec4<f32>(displaced(veil_uv, layer.x), 1.0)).w;
            veil_depth = textureSampleLevel(veil, smooth_sampler, veil_uv, 0.0).a
                         * layer_fraction(world.z, scene.eye.z, layer) * foreground_fade(veil_view_depth);
        }
    }
    return exp(-dust * dust_fraction - body_optical_depth(body) * body_fraction - veil_depth);
}

fn stellar_light(residual: vec3<f32>, uv: vec2<f32>, z: f32, attenuation: f32, photo: bool,
                 world: vec3<f32>) -> vec4<f32> {
    // Sum measured photographic residuals in the same space as the atlas
    // partition. Converting each overlapping star to optical depth first
    // would consume its neighbors' headroom.
    if (scene.drift_samples > 0.0) {
        let signal = min(residual * exp(aligned_light(uv)), vec3<f32>(1.0));
        if (scene.volume_steps > 0.0) {
            return vec4<f32>(signal * attenuation * volume_starlight(world, uv, z), 0.0);
        }
        return vec4<f32>(signal * attenuation * drift_starlight(world, uv, z), 0.0);
    }
    let back = textureSampleLevel(underlay, smooth_sampler, uv, 0.0).rgb;
    let front = textureSampleLevel(foreground, smooth_sampler, uv, 0.0);
    let base = mix(front.rgb, back, exp(-front.a));
    var transmission = attenuation;
    if (scene.calibrate_sprite_flux > 0.0 && inside(uv) && (scene.floating_mode == 0.0 || photo)) {
        let layers = textureSampleLevel(geometry, smooth_sampler, uv, 0.0);
        let dust = textureSampleLevel(underlay, smooth_sampler, uv, 0.0).a;
        let tau = dust * layer_fraction(z, scene.home_z, layers.zw)
                + body_optical_depth(back) * layer_fraction(z, scene.home_z, layers.xy);
        transmission *= exp(tau);
    }
    if (scene.floating_mode > 0.0) {
        var light = residual;
        if (photo && inside(uv)) {
            light *= exp(base);
            let peak = max(light.r, max(light.g, light.b));
            let excess = max(0.0, peak - 0.64);
            let knee = peak - excess + excess / (1.0 + excess / 0.29);
            let close = 1.0 - smoothstep(1.0, 1.6, length(scene.eye) / scene.home_z);
            light *= mix(1.0, knee / max(peak, 1e-7), close);
        }
        return vec4<f32>(min(light, vec3<f32>(1.0)) * transmission, 0.0);
    }
    return vec4<f32>(min(residual * exp(base), vec3<f32>(1.0)) * transmission, 0.0);
}

struct StarVertex {
    @builtin(position) clip: vec4<f32>,
    @location(0) corner: vec2<f32>,
    @location(1) world: vec3<f32>,
    @location(2) @interpolate(flat) peak: vec3<f32>,
    @location(3) source_uv: vec2<f32>,
    @location(4) @interpolate(flat) source_z: f32,
    @location(5) @interpolate(flat) fade: f32,
    @location(6) @interpolate(flat) photo: f32,
    @location(7) @interpolate(flat) sweep: vec3<f32>,
};

@vertex
fn star_quad(
    @builtin(vertex_index) index: u32,
    @location(0) center: vec3<f32>,
    @location(1) peak: vec3<f32>,
    @location(2) radius: f32,
    @location(3) origin: vec2<f32>,
) -> StarVertex {
    let corner = quad_corner(index);
    let photo = origin.x < scene.photo_star_count;
    let quad = billboard(center, radius, corner, scene.floating_mode > 0.0 && !photo);
    let source = home_uv(center + vec3<f32>(radius * corner, 0.0));
    var fade = quad.fade * photo_emergence(origin, max(peak.r, max(peak.g, peak.b)));
    if (scene.floating_mode > 0.0 && !photo && origin.y == 0.0 && center.z >= 1.0) {
        // The inner flight shell reaches full flux on approach without crowding launch.
        fade *= mix(1.0, 0.53, smoothstep(1.4, 2.75, length(scene.eye) / scene.home_z));
    }
    return StarVertex(quad.clip, corner * (1.0 + abs(quad.sweep.xy)), quad.world, peak, source,
                      center.z, fade, select(0.0, 1.0, photo), quad.sweep);
}

@fragment
fn shade_star(star: StarVertex) -> @location(0) vec4<f32> {
    if (star.sweep.z > 0.0) {
        let peak = star.peak * exp(aligned_light(star.source_uv));
        var flux = vec3<f32>(0.0);
        var total = 0.0;
        for (var i = 0u; i < u32(star.sweep.z); i++) {
            let tap = exposure_sample(i, star.sweep.z);
            let local = star.corner - tap.x * star.sweep.xy;
            let r2 = dot(local, local);
            if (r2 <= 1.0) { flux += tap.y * min(peak * exp(-8.0 * r2), vec3<f32>(1.0)); }
            total += tap.y;
        }
        return vec4<f32>(flux * (star.fade / total) * volume_starlight(star.world, star.source_uv, star.source_z), 0.0);
    }
    let r2 = dot(star.corner, star.corner);
    if (r2 > 1.0 || (scene.floating_mode == 0.0 && scene.volume_steps == 0.0 && star.world.z >= scene.eye.z)) {
        discard;
    }
    let uv = home_uv(star.world);
    return stellar_light(star.peak * exp(-8.0 * r2), star.source_uv, star.source_z,
                              star.fade * stellar_transmission(star.world, uv), star.photo > 0.0, star.world);
}

struct SpriteVertex {
    @builtin(position) clip: vec4<f32>,
    @location(0) atlas_uv: vec2<f32>,
    @location(1) world: vec3<f32>,
    @location(2) source_uv: vec2<f32>,
    @location(3) @interpolate(flat) source_z: f32,
    @location(4) @interpolate(flat) fade: f32,
    @location(5) @interpolate(flat) photo: f32,
    @location(6) @interpolate(flat) sweep: vec3<f32>,
    @location(7) @interpolate(flat) tint: vec3<f32>,
    @location(8) @interpolate(flat) rect: vec4<f32>,
};

@vertex
fn sprite_quad(
    @builtin(vertex_index) index: u32,
    @location(0) center: vec3<f32>,
    @location(1) radius: f32,
    @location(2) rect: vec4<f32>,
    @location(3) origin: vec3<f32>,
    @location(4) tint: vec3<f32>,
) -> SpriteVertex {
    let corner = quad_corner(index);
    let quad = billboard(center, radius, corner, false);
    let uv = mix(rect.xy, rect.zw, 0.5 + 0.5 * corner * vec2<f32>(1.0, -1.0));
    let source = home_uv(center + vec3<f32>(radius * corner, 0.0));
    let fade = quad.fade * photo_emergence(origin.xy, origin.z);
    let coord = select(uv, corner * (1.0 + abs(quad.sweep.xy)), quad.sweep.z > 0.0);
    return SpriteVertex(quad.clip, coord, quad.world, source, center.z, fade,
                        select(0.0, 1.0, origin.x < scene.photo_star_count), quad.sweep, tint, rect);
}

fn measured_psf(texel: vec4<f32>, compensation: vec3<f32>, tint: vec3<f32>, blend: f32) -> vec3<f32> {
    return mix(min(texel.rgb * compensation, vec3<f32>(1.0)), texel.a * tint, blend);
}

@fragment
fn shade_sprite(star: SpriteVertex) -> @location(0) vec4<f32> {
    if (scene.floating_mode == 0.0 && scene.volume_steps == 0.0 && star.world.z >= scene.eye.z) {
        discard;
    }
    let blend = select(0.0, smoothstep(1.02, 1.85, scene.zoom_factor), any(star.tint > vec3<f32>(0.0)));
    if (star.sweep.z > 0.0 || blend > 0.0) {
        // Average incident flux over the whole exposure, including time
        // outside the tile. Evaluate the gas column once at mid-exposure.
        let compensation = exp(aligned_light(star.source_uv));
        var flux = vec3<f32>(0.0);
        var total = 0.0;
        if (star.sweep.z > 0.0) {
            for (var i = 0u; i < u32(star.sweep.z); i++) {
                let tap = exposure_sample(i, star.sweep.z);
                let pos = star.atlas_uv - tap.x * star.sweep.xy;
                if (all(abs(pos) <= vec2<f32>(1.0))) {
                    let uv = mix(star.rect.xy, star.rect.zw, 0.5 + 0.5 * pos * vec2<f32>(1.0, -1.0));
                    let texel = textureSampleLevel(sprite_atlas, smooth_sampler, uv, 0.0);
                    flux += tap.y * measured_psf(texel, compensation, star.tint, blend);
                }
                total += tap.y;
            }
        } else {
            let texel = textureSampleLevel(sprite_atlas, smooth_sampler, star.atlas_uv, 0.0);
            flux = measured_psf(texel, compensation, star.tint, blend);
            total = 1.0;
        }
        if (all(flux == vec3<f32>(0.0))) { discard; }
        return vec4<f32>(flux * (star.fade / total) * volume_starlight(star.world, star.source_uv, star.source_z), 0.0);
    }
    let pixels = textureSampleLevel(sprite_atlas, smooth_sampler, star.atlas_uv, 0.0).rgb;
    let uv = home_uv(star.world);
    return stellar_light(pixels, star.source_uv, star.source_z,
                              star.fade * stellar_transmission(star.world, uv), star.photo > 0.0, star.world);
}

struct Fullscreen {
    @builtin(position) clip: vec4<f32>,
    @location(0) ndc: vec2<f32>,
};

@vertex
fn fullscreen(@builtin(vertex_index) index: u32) -> Fullscreen {
    let vertices = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0)
    );
    let xy = vertices[index];
    return Fullscreen(vec4<f32>(xy, 0.0, 1.0), xy);
}

fn neighbor_luma(pixel: vec2<i32>, center: f32) -> f32 {
    let last = vec2<i32>(textureDimensions(optical_image)) - vec2<i32>(1);
    let sample = textureLoad(optical_image, clamp(pixel, vec2<i32>(0), last), 0);
    if (sample.a < 0.035) { return center; }
    return dot(sample.rgb / select(sample.a, max(1.0, sample.a), scene.floating_mode > 0.0), LUMA);
}

@fragment
fn resolve(pixel: Fullscreen) -> @location(0) vec4<f32> {
    let sample = textureLoad(optical_image, vec2<i32>(pixel.clip.xy), 0);
    var light = sample.rgb / max(0.035, sample.a);
    if (scene.floating_mode > 0.0) {
        light = sample.rgb / max(1.0, sample.a);
    } else if (sample.a < 0.035) {
        // Extend the photo at the rare viewport ray outside the overscan.
        let projected = scene.inverse_view_proj * vec4<f32>(pixel.ndc, 0.5, 1.0);
        let uv = ray_uv(projected.xyz / projected.w, 0.0);
        let edge = textureSampleLevel(underlay, smooth_sampler, uv, 0.0).rgb;
        light = mix(edge, light, smoothstep(0.0, 0.035, sample.a));
    }
    var strength = scene.closeup_sharpen * smoothstep(1.05, 2.20, scene.zoom_factor);
    if (scene.floating_mode > 0.0) {
        // Recover local photographic contrast at the greater dive magnification.
        strength += 0.42 * smoothstep(1.30, 2.15, scene.zoom_factor);
    }
    if (strength > 0.0 && sample.a >= 0.035) {
        let center = dot(light, LUMA);
        let mask = smoothstep(0.03, 0.12, dot(1.0 - exp(-light), LUMA));
        let coord = vec2<i32>(pixel.clip.xy);
        let dx = vec2<i32>(select(2, 4, scene.floating_mode > 0.0), 0);
        let dy = dx.yx;
        let blur = 0.25 * (neighbor_luma(coord-dx, center) + neighbor_luma(coord+dx, center)
                         + neighbor_luma(coord-dy, center) + neighbor_luma(coord+dy, center));
        let gain = clamp((center - blur) / max(0.03, center), -0.12, 0.12);
        light *= 1.0 + 1.5 * strength * mask * gain;
    }
    let stars = textureLoad(stellar_image, vec2<i32>(pixel.clip.xy), 0).rgb;
    let headroom = clamp(exp(-max(vec3<f32>(0.0), light)) * (1.0 - stars), vec3<f32>(0.0), vec3<f32>(1.0));
    let encoded = 1.0 - pow(headroom, vec3<f32>(scene.exposure));
    return vec4<f32>(encoded, 1.0);
}
"""

_UNIFORM_SIZE = 352
_FLOAT_VERTEX_FORMATS = {"float32": 4, "float32x2": 8, "float32x3": 12, "float32x4": 16}


@dataclass(frozen=True)
class HdCloudRenderConfig:
    width: int = 1920
    height: int = 1272
    exposure: float = 1.0
    grazing_softness: float = 0.35
    calibrate_sprite_flux: bool = False
    supersample: bool = True
    closeup_sharpen: float = 0.0
    micro_filament: float = 0.0
    floating_mode: bool = False
    photo_star_count: int = 0
    shutter_poses: tuple[CameraPose, CameraPose] | None = None

    def __post_init__(self) -> None:
        if any(not isinstance(value, Integral) or value <= 0 for value in (self.width, self.height)):
            raise ValueError("Render dimensions must be positive integers")
        if not 0.0 <= self.exposure < math.inf:
            raise ValueError("exposure must be finite and nonnegative")
        if not 0.0 <= self.grazing_softness <= 1.0:
            raise ValueError("grazing_softness must be in [0, 1]")
        for name in ("closeup_sharpen", "micro_filament"):
            if not 0.0 <= getattr(self, name) <= 1.0:
                raise ValueError(f"{name} must be in [0, 1]")
        if not isinstance(self.photo_star_count, Integral) or self.photo_star_count < 0:
            raise ValueError("Photo star count must be a nonnegative integer")


def _vertex_layout(formats: tuple[str, ...], first_location: int, step_mode: str) -> dict:
    offset = 0
    attributes = []
    for location, fmt in enumerate(formats, first_location):
        attributes.append({"format": fmt, "offset": offset, "shader_location": location})
        offset += _FLOAT_VERTEX_FORMATS[fmt]
    return {"array_stride": offset, "step_mode": step_mode, "attributes": attributes}


def _mesh(cloud: HdNebulaCloud) -> tuple[np.ndarray, np.ndarray, int, int]:
    h, w = cloud.foreground_alpha.shape
    long_edge = cloud.config.mesh_long_edge
    cols = max(2, round(long_edge * w / max(h, w)))
    rows = max(2, round(long_edge * h / max(h, w)))
    u = np.linspace(-0.5 * _OVERSCAN, 1.0 + 0.5 * _OVERSCAN, cols, dtype=np.float32)
    v = np.linspace(-0.5 * _OVERSCAN, 1.0 + 0.5 * _OVERSCAN, rows, dtype=np.float32)
    vertices = np.stack(np.meshgrid(u, v), axis=-1).reshape(-1, 2)
    ids = np.arange(rows * cols, dtype=np.uint32).reshape(rows, cols)
    a, b = ids[:-1, :-1], ids[:-1, 1:]
    c, d = ids[1:, :-1], ids[1:, 1:]
    faces = np.stack((a, c, b, b, c, d), axis=-1)

    # Skip foreground faces whose whole bilinear sampling footprint is clear.
    support = cv2.integral((cloud.foreground_alpha > 0.0).astype(np.uint8))
    left = np.clip(np.floor(u[:-1] * w - 0.5).astype(np.intp), 0, w - 1)
    right = np.clip(np.ceil(u[1:] * w - 0.5).astype(np.intp), 0, w - 1) + 1
    top = np.clip(np.floor(v[:-1] * h - 0.5).astype(np.intp), 0, h - 1)
    bottom = np.clip(np.ceil(v[1:] * h - 0.5).astype(np.intp), 0, h - 1) + 1
    occupied = (support[np.ix_(bottom, right)] + support[np.ix_(top, left)]
                - support[np.ix_(bottom, left)] - support[np.ix_(top, right)]) > 0
    front = faces[occupied]
    return vertices, np.concatenate((faces.ravel(), front.ravel())), faces.size, front.size


def _slices(count: int, front: bool) -> np.ndarray:
    if not front:
        # Warp the main samples symmetrically towards the measured surface.
        # Even sample counts straddle it with a sub-texel core on close shots.
        radius = (2 * np.arange(count) + 1 - count) / count
        offset = 0.5 * radius**3
        halo = np.exp(-0.5 * (radius / 0.65)**2)
        core = np.abs(radius) == np.min(np.abs(radius))
        weight = 0.125 * halo / halo.sum() + 0.875 * core / core.sum()
        return np.column_stack((offset, weight, np.zeros(count))).astype(np.float32)
    # A narrow core anchors fine photo detail. Broad Gaussian wings retain
    # the surrounding thickness as the view moves away from the home ray.
    offset = (np.arange(count, dtype=np.float32) + 0.5) / count - 0.5
    offset[count // 2] = 0.0
    broad = np.exp(-0.5 * (offset / 0.22)**2)
    core = np.exp(-0.5 * (offset * count / 0.16)**2)
    core_share = 0.78
    weight = core_share * core / core.sum() + (1.0 - core_share) * broad / broad.sum()
    return np.column_stack((offset, weight, np.full_like(offset, float(front))))


class WgpuHdCloudRenderer:
    """Render a photo cloud and optional 3D stars as top-down RGB8 frames."""

    backend_name = "wgpu-hd-cloud"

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
            self._uniform = self._device.create_buffer(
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
        shader = self._device.create_shader_module(code=_SHADER + DRIFT_SHADER + VOLUME_SHADER)
        add = {"src_factor": "one", "dst_factor": "one", "operation": "add"}
        over = {**add, "dst_factor": "one-minus-src-alpha"}
        mesh = [_vertex_layout(("float32x2",), 0, "vertex"), _vertex_layout(("float32x3",), 1, "instance")]
        stars = [_vertex_layout(("float32x3", "float32x3", "float32", "float32x2"), 0, "instance")]
        sprites = [_vertex_layout(("float32x3", "float32", "float32x4", "float32x3", "float32x3"), 0, "instance")]

        def pipeline(vertex, fragment, target, buffers=(), primitive=None, blend=None):
            return self._device.create_render_pipeline(
                layout="auto",
                primitive=primitive or {},
                vertex={"module": shader, "entry_point": vertex, "buffers": buffers},
                fragment={"module": shader, "entry_point": fragment,
                          "targets": [{"format": target, "blend": blend}]},
            )

        hdr = wgpu.TextureFormat.rgba16float
        faces = {"cull_mode": "back"}
        self._main_pipeline = pipeline("cloud_slice", "shade_main", hdr, mesh, faces, {"color": add, "alpha": add})
        self._front_pipeline = pipeline("cloud_slice", "shade_front", hdr, mesh, faces, {"color": over, "alpha": over})
        self._drift_pipeline = pipeline("fullscreen", "integrate_drift", hdr)
        self._volume_pipeline = pipeline("fullscreen", "integrate_local_volume", hdr)
        self._star_pipeline = pipeline(
            "star_quad", "shade_star", hdr, stars, {"topology": "triangle-strip"}, {"color": add, "alpha": add},
        )
        self._sprite_pipeline = pipeline(
            "sprite_quad", "shade_sprite", hdr, sprites, {"topology": "triangle-strip"}, {"color": add, "alpha": add},
        )
        self._resolve_pipeline = pipeline("fullscreen", "resolve", wgpu.TextureFormat.rgba8unorm)

    def _bind(self, pipeline, **textures):
        bindings = {"geometry": 2, "underlay": 3, "foreground": 4, "optical_image": 5,
                    "sprite_atlas": 6, "stellar_image": 7, "veil": 8, "mist": 9,
                    "cloud_grid": 10, "photo_reference": 11, "incident_light": 12, "lamps": 13,
                    "supports": 14, "detail_bands": 15, "native_band": 16}
        return self._device.create_bind_group(
            layout=pipeline.get_bind_group_layout(0),
            entries=[
                {"binding": 0, "resource": {"buffer": self._uniform, "size": _UNIFORM_SIZE}},
                {"binding": 1, "resource": self._sampler},
                *({"binding": bindings[name], "resource": view} for name, view in textures.items()),
            ],
        )

    def _upload_texture(self, resources: list, planes: np.ndarray):
        volume = planes.ndim == 4
        d, h, w = planes.shape[:3] if volume else (1, *planes.shape[:2])
        fmt = {1: wgpu.TextureFormat.r16float, 2: wgpu.TextureFormat.rg16float,
               4: wgpu.TextureFormat.rgba16float}[planes.shape[-1]]
        texture = self._device.create_texture(
            size=(w, h, d), dimension="3d" if volume else "2d", format=fmt,
            usage=wgpu.TextureUsage.TEXTURE_BINDING | wgpu.TextureUsage.COPY_DST,
        )
        resources.append(texture)
        self._device.queue.write_texture(
            {"texture": texture}, planes, {"bytes_per_row": w * planes.shape[-1] * 2, "rows_per_image": h}, (w, h, d),
        )
        return texture.create_view()

    def upload_scene(
        self, cloud: HdNebulaCloud, stars: StarField | None = None, sprites: StarSpriteAtlas | None = None,
    ) -> float:
        """Replace the scene and return upload time in milliseconds."""
        if self._closed:
            raise RuntimeError("Renderer is closed")
        started = time.perf_counter()
        shape = cloud.underlay_rgb.shape
        if len(shape) != 3 or shape[-1] != 3 or min(shape) == 0 or cloud.foreground_rgb.shape != shape:
            raise ValueError("Cloud colors must share a nonempty (H, W, 3) shape")
        geometry_planes = (cloud.main_depth, cloud.main_thickness, cloud.front_depth, cloud.front_thickness)
        for plane in (*geometry_planes, cloud.foreground_alpha, cloud.dust_transmittance):
            if plane.shape != shape[:2] or not np.isfinite(plane).all():
                raise ValueError("Cloud maps must be finite and match the color texture")
        has_veil = cloud.veil_rgb is not None
        if stars is not None:
            stars.validate()
        sprite_count = 0 if sprites is None else len(sprites.star_indices)
        if sprites is not None:
            ids = sprites.star_indices
            if (ids.ndim != 1 or ids.dtype.kind not in "iu" or np.any(ids < 0)
                    or len(np.unique(ids)) != sprite_count or (stars is not None and np.any(ids >= stars.count))):
                raise ValueError("Sprite indices must be unique and refer to stars in the field")
            if (sprites.positions.shape != (sprite_count, 3) or sprites.half_sizes.shape != (sprite_count,)
                    or sprites.uv_rects.shape != (sprite_count, 4)
                    or not all(np.isfinite(a).all() for a in (sprites.positions, sprites.half_sizes, sprites.uv_rects))
                    or np.any(sprites.half_sizes <= 0)):
                raise ValueError("Sprite geometry must be finite and match the sprite indices")
            rgb = sprites.atlas_rgb
            if (rgb.ndim != 3 or rgb.shape[2] != 3 or min(rgb.shape) == 0
                    or not np.isfinite(rgb).all() or np.min(rgb) < 0 or np.max(rgb) > 1):
                raise ValueError("Sprite atlas must contain finite RGB values in [0, 1]")

        resources = []

        def buffer(samples, usage):
            value = self._device.create_buffer_with_data(data=samples, usage=usage)
            resources.append(value)
            return value

        try:
            drift_group = main_group = front_group = veil_group = None
            grid = cloud.local_volume
            if grid is not None:
                if (cloud.drift is None or grid.voxels.ndim != 4 or grid.voxels.shape[-1] != 4
                        or grid.voxels.shape[0] < 2
                        or min(grid.voxels.shape) < 1 or grid.voxels.dtype != np.float16
                        or grid.reference.shape != grid.voxels.shape[1:] or grid.reference.dtype != np.float16):
                    raise ValueError("Local volume requires a fitted photo, RGBA16F voxels and matching reference")
                grid_view = self._upload_texture(resources, grid.voxels)
            else:
                # Shared star shader has a static texture binding even when
                # it uses the legacy, non-volume attenuation path.
                grid_view = self._upload_texture(resources, np.zeros((1, 1, 1, 4), np.float16))
            vertex_buffer = index_buffer = slice_buffer = None
            main_faces = front_faces = 0
            if cloud.drift is not None:
                planes = cloud.drift.planes()
                if any(p.shape != (*shape[:2], 4) or p.dtype != np.float16 for p in planes):
                    raise ValueError("Drift planes must be RGBA16F at cloud resolution")
                geometry, underlay, foreground, veil, mist = (self._upload_texture(resources, p) for p in planes)
                if grid is not None:
                    light = grid.illumination
                    if light is None:
                        incident = np.zeros((1, 1, 1, 2), np.float16)
                        lamps = np.zeros((2, 8), np.float32)
                    else:
                        incident = light.incident
                        lamps = np.array([lamp.uniforms() for lamp in light.sources], np.float32)
                        if (incident.shape != (*grid.voxels.shape[:3], 2) or incident.dtype != np.float16
                                or lamps.shape != (2, 8) or not np.isfinite(lamps).all()):
                            raise ValueError("Volume lighting requires two emitters and matching RG16F irradiance")
                    detail = grid.detail
                    if detail is None:
                        supports = bands = native = self._upload_texture(resources, np.zeros((1, 1, 4), np.float16))
                    else:
                        if (grid.supports is None or grid.supports.shape != grid.reference.shape
                                or grid.supports.dtype != np.float16 or detail.bands.dtype != np.float16
                                or detail.native.dtype != np.float16 or detail.bands.ndim != 3
                                or detail.native.ndim != 3 or detail.bands.shape[-1] != 4
                                or detail.native.shape[-1] != 1 or min(*detail.bands.shape, *detail.native.shape) < 1):
                            raise ValueError("Invalid multiscale cloud supports or detail textures")
                        supports = self._upload_texture(resources, grid.supports)
                        bands = self._upload_texture(resources, detail.bands)
                        native = self._upload_texture(resources, detail.native)
                    drift_group = self._bind(
                        self._volume_pipeline, cloud_grid=grid_view, underlay=underlay, foreground=foreground,
                        veil=veil, mist=mist, photo_reference=self._upload_texture(resources, grid.reference),
                        incident_light=self._upload_texture(resources, incident),
                        supports=supports, detail_bands=bands, native_band=native,
                        lamps={"buffer": buffer(lamps, wgpu.BufferUsage.UNIFORM), "size": lamps.nbytes},
                    )
                else:
                    drift_group = self._bind(self._drift_pipeline, geometry=geometry, underlay=underlay,
                                             foreground=foreground, veil=veil, mist=mist)
            else:
                packed = np.empty((*shape[:2], 4), dtype=np.float16)
                packed[..., :3] = _to_optical(cloud.underlay_rgb)
                packed[..., 3] = -np.log(np.clip(cloud.dust_transmittance, 1e-7, 1.0))
                underlay = self._upload_texture(resources, packed)
                packed[..., :3] = _to_optical(cloud.foreground_rgb)
                packed[..., 3] = _to_optical(cloud.foreground_alpha)
                foreground = self._upload_texture(resources, packed)
                veil = mist = foreground
                if has_veil:
                    packed[..., :3] = _to_optical(cloud.veil_rgb)
                    packed[..., 3] = _to_optical(cloud.veil_alpha)
                    veil = self._upload_texture(resources, packed)
                for channel, plane in enumerate(geometry_planes):
                    packed[..., channel] = plane
                geometry = self._upload_texture(resources, packed)
                main_group = self._bind(self._main_pipeline, geometry=geometry, underlay=underlay)
                front_group = self._bind(self._front_pipeline, geometry=geometry, foreground=foreground)
                if has_veil:
                    veil_group = self._bind(self._front_pipeline, geometry=geometry, foreground=veil)
                vertices, indices, main_faces, front_faces = _mesh(cloud)
                vertex_buffer = buffer(vertices, wgpu.BufferUsage.VERTEX)
                index_buffer = buffer(indices, wgpu.BufferUsage.INDEX)
                main = _slices(cloud.config.depth_samples, False)
                # Accumulate faint halo contributions before the core in FP16.
                samples = np.concatenate((main[np.argsort(main[:, 1], kind="stable")],
                                          _slices(cloud.config.foreground_samples, True),
                                          np.array([[0, 1, 0], [0, 1, 1], [0, 1, 2]], dtype=np.float32)))
                slice_buffer = buffer(samples, wgpu.BufferUsage.VERTEX)
            star_maps = dict(geometry=geometry, underlay=underlay, foreground=foreground, veil=veil, mist=mist,
                             cloud_grid=grid_view)
            star_buffer = star_group = None
            star_count = 0
            if stars is not None and stars.count:
                star_data = np.column_stack((
                    stars.positions, stars.colors * stars.intensities[:, None], stars.radii,
                    np.arange(stars.count, dtype=np.float32), (stars.source_codes != 0).astype(np.float32),
                ))
                if sprite_count:
                    keep = np.ones(stars.count, dtype=bool)
                    keep[sprites.star_indices] = False
                    star_data = star_data[keep]
                star_count = len(star_data)
                if star_count:
                    star_buffer = buffer(star_data, wgpu.BufferUsage.VERTEX)
                    star_group = self._bind(self._star_pipeline, **star_maps)
            sprite_buffer = sprite_group = None
            if sprite_count:
                known = np.zeros(sprite_count, dtype=np.float32)
                peak = np.ones(sprite_count, dtype=np.float32)
                if stars is not None:
                    known = (stars.source_codes[ids] != 0).astype(np.float32)
                    peak = stars.colors[ids].max(axis=1) * stars.intensities[ids]
                atlas = np.zeros((*rgb.shape[:2], 4), dtype=np.float16)
                atlas[..., :3] = rgb
                tint = np.zeros((sprite_count, 3), dtype=np.float32)
                if grid is not None and grid.detail is not None and stars is not None:
                    tint = fit_star_profiles(
                        atlas, sprites, stars.radii[ids], cloud.drift, default_camera_z(cloud.fov_y_deg),
                    )
                sprite_data = np.column_stack((sprites.positions, sprites.half_sizes, sprites.uv_rects,
                                               ids, known, peak, tint))
                sprite_buffer = buffer(sprite_data.astype(np.float32, copy=False), wgpu.BufferUsage.VERTEX)
                sprite_group = self._bind(
                    self._sprite_pipeline, **star_maps,
                    sprite_atlas=self._upload_texture(resources, atlas),
                )
            resolve_group = None
            if self._target_resources:
                resolve_group = self._bind(self._resolve_pipeline, underlay=underlay, optical_image=self._optical_view,
                                           stellar_image=self._stellar_view)
        except Exception:
            for resource in resources:
                resource.destroy()
            raise

        for resource in self._scene_resources:
            resource.destroy()
        self._scene_resources = resources
        self._underlay = underlay
        self._drift_group = drift_group
        self._volume_steps = 0 if grid is None else grid.voxels.shape[0]
        self._immersive = grid is not None and grid.detail is not None
        self._lit = grid is not None and grid.illumination is not None
        if cloud.config.depth_samples <= 8:
            self._volume_steps //= 2
        self._drift_samples = min(5, max(1, cloud.config.depth_samples // 6)) if drift_group is not None else 0
        self._main_group, self._front_group, self._star_group = main_group, front_group, star_group
        self._veil_group = veil_group
        self._veil_offset = cloud.veil_offset
        self._resolve_group = resolve_group
        self._mesh_buffers = vertex_buffer, index_buffer, slice_buffer
        self._layer_faces = (main_faces, front_faces)
        self._layer_samples = (cloud.config.depth_samples, cloud.config.foreground_samples)
        self._star_buffer = star_buffer
        self._star_count = star_count
        self._sprite_buffer, self._sprite_group, self._sprite_count = sprite_buffer, sprite_group, sprite_count
        self._home_z = default_camera_z(cloud.fov_y_deg)
        self._photo_height = shape[0]
        self._aspect = cloud.aspect
        return (time.perf_counter() - started) * 1000.0

    def _ensure_targets(self, width: int, height: int) -> None:
        if self._size == (width, height):
            return
        resources = []
        try:
            for fmt, use in (("rgba16float", wgpu.TextureUsage.TEXTURE_BINDING),
                             ("rgba8unorm", wgpu.TextureUsage.COPY_SRC),
                             ("rgba16float", wgpu.TextureUsage.TEXTURE_BINDING)):
                resources.append(self._device.create_texture(
                    size=(width, height, 1), format=fmt, usage=wgpu.TextureUsage.RENDER_ATTACHMENT | use,
                ))
            optical_view, output_view, stellar_view = (texture.create_view() for texture in resources)
            resolve_group = self._bind(self._resolve_pipeline, underlay=self._underlay, optical_image=optical_view,
                                       stellar_image=stellar_view)
        except Exception:
            for resource in resources:
                resource.destroy()
            raise
        for resource in self._target_resources:
            resource.destroy()
        self._target_resources = resources
        self._optical_view, self._output_view, self._stellar_view = optical_view, output_view, stellar_view
        self._resolve_group = resolve_group
        self._size = width, height

    def render_frame(self, pose: CameraPose, config: HdCloudRenderConfig) -> np.ndarray:
        if self._closed:
            raise RuntimeError("Renderer is closed")
        if not self._scene_resources:
            raise RuntimeError("upload_scene() must be called before render_frame()")
        width, height = config.width, config.height
        # Integrate subpixel PSFs and cloud texture before reducing a preview
        # or export below the working photo resolution. Use the same footprint
        # throughout the shot to avoid a change in sharpness on departure.
        if config.calibrate_sprite_flux and config.supersample:
            scale = min(2.5, self._photo_height / height)
            if scale > 1.0:
                width, height = round(width * scale), round(height * scale)
        self._ensure_targets(width, height)
        view = look_at(pose.eye, pose.target, pose.up)
        proj = perspective(pose.fov_y_deg, config.width / config.height, pose.near, pose.far, z_zero_to_one=True)
        transform = proj @ view
        shutter = bytes(144)
        if self._immersive and config.shutter_poses is not None:
            def projection(q: CameraPose) -> bytes:
                matrix = perspective(q.fov_y_deg, config.width / config.height, q.near, q.far, z_zero_to_one=True)
                return (matrix @ look_at(q.eye, q.target, q.up)).T.tobytes()

            shutter = (b"".join(projection(q) for q in config.shutter_poses)
                       + struct.pack("<4f", config.width / 2, config.height / 2, 0., 0.))
        queue = self._device.queue
        queue.write_buffer(
            self._uniform, 0, transform.T.tobytes() + np.linalg.inv(transform).T.tobytes() +
            struct.pack(
                "<20f", *pose.eye, self._home_z, self._aspect, config.grazing_softness, config.exposure, pose.near,
                config.calibrate_sprite_flux,
                proj[1, 1] * min(1.0, self._aspect * height / width) / self._home_z,
                config.closeup_sharpen, config.micro_filament, self._home_z / max(pose.near, abs(pose.eye[2])),
                config.floating_mode, config.photo_star_count, 0.5 * proj[1, 1] * config.height, self._veil_offset,
                self._drift_samples, self._volume_steps, self._lit,
            ) + shutter,
        )
        encoder = self._device.create_command_encoder()
        clouds = encoder.begin_render_pass(color_attachments=[{
            "view": self._optical_view, "load_op": "clear", "store_op": "store",
            "clear_value": (0.0, 0.0, 0.0, 0.0),
        }])
        if self._drift_group is not None:
            clouds.set_pipeline(self._volume_pipeline if self._volume_steps else self._drift_pipeline)
            clouds.set_bind_group(0, self._drift_group)
            clouds.draw(3)
        else:
            self._draw_slices(clouds, pose)
        clouds.end()
        stellar = WgpuVolumeRenderer._begin_pass(encoder, self._stellar_view, "clear")
        if self._star_count:
            stellar.set_pipeline(self._star_pipeline)
            stellar.set_bind_group(0, self._star_group)
            stellar.set_vertex_buffer(0, self._star_buffer)
            stellar.draw(4, self._star_count)
        if self._sprite_count:
            stellar.set_pipeline(self._sprite_pipeline)
            stellar.set_bind_group(0, self._sprite_group)
            stellar.set_vertex_buffer(0, self._sprite_buffer)
            stellar.draw(4, self._sprite_count)
        stellar.end()
        resolve = WgpuVolumeRenderer._begin_pass(encoder, self._output_view, "clear")
        resolve.set_pipeline(self._resolve_pipeline)
        resolve.set_bind_group(0, self._resolve_group)
        resolve.draw(3)
        resolve.end()
        queue.submit([encoder.finish()])
        raw = queue.read_texture(
            {"texture": self._target_resources[1]}, {"bytes_per_row": width * 4, "rows_per_image": height},
            (width, height, 1),
        )
        pixels = np.frombuffer(raw, dtype=np.uint8).reshape(height, width, 4)[..., :3]
        if (width, height) != (config.width, config.height):
            return np.asarray(Image.fromarray(pixels).resize((config.width, config.height), Image.Resampling.LANCZOS))
        return np.ascontiguousarray(pixels)

    def _draw_slices(self, clouds, pose: CameraPose) -> None:
        vertex_buffer, index_buffer, slice_buffer = self._mesh_buffers
        clouds.set_vertex_buffer(0, vertex_buffer)
        clouds.set_vertex_buffer(1, slice_buffer)
        clouds.set_index_buffer(index_buffer, "uint32")
        main_faces, front_faces = self._layer_faces
        main_samples, front_samples = self._layer_samples
        first_main, first_front = 0, main_samples
        veil_instance = main_samples + front_samples + 2
        if tuple(pose.eye) == (0.0, 0.0, self._home_z):
            # Every depth on a photographic ray samples the same texel.
            # Integrate its unit optical weight once, without FP16 blend drift.
            first_main = main_samples + front_samples
            first_front = first_main + 1
            main_samples = front_samples = 1
        clouds.set_pipeline(self._main_pipeline)
        clouds.set_bind_group(0, self._main_group)
        clouds.draw_indexed(main_faces, main_samples, first_instance=first_main)
        if front_faces:
            clouds.set_pipeline(self._front_pipeline)
            clouds.set_bind_group(0, self._front_group)
            clouds.draw_indexed(front_faces, front_samples, first_index=main_faces, first_instance=first_front)
        if self._veil_group is not None:
            clouds.set_pipeline(self._front_pipeline)
            clouds.set_bind_group(0, self._veil_group)
            clouds.draw_indexed(main_faces, 1, first_instance=veil_instance)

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
