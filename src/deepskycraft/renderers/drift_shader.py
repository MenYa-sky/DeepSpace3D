"""WGSL for ray integration through a fitted deep-sky photograph."""

DRIFT_SHADER = """
@group(0) @binding(9) var mist: texture_2d<f32>;

fn medium(uv: vec2<f32>, layer: u32) -> vec4<f32> {
    switch layer {
        case 0u: { return textureSampleLevel(underlay, smooth_sampler, uv, 0.0); }
        case 1u: { return textureSampleLevel(foreground, smooth_sampler, uv, 0.0); }
        case 2u: { return textureSampleLevel(veil, smooth_sampler, uv, 0.0); }
        default: { return textureSampleLevel(mist, smooth_sampler, uv, 0.0); }
    }
}

fn center_uv(ray: vec3<f32>, guess: vec2<f32>, layer: u32) -> vec2<f32> {
    var uv = guess;
    for (var i = 0; i < 3; i++) {
        let z = textureSampleLevel(geometry, smooth_sampler, uv, 0.0)[layer];
        uv = ray_uv(ray, z);
    }
    return uv;
}

fn half_extent(uv: vec2<f32>, layer: u32) -> f32 {
    return medium(uv, 0u).a * vec4<f32>(0.075, 0.052, 0.037, 0.022)[layer];
}

fn aligned_light(uv: vec2<f32>) -> vec3<f32> {
    var light = medium(uv, 0u).rgb;
    for (var i = 1u; i < 4u; i++) {
        let m = medium(uv, i);
        light = mix(m.rgb, light, exp(-m.a));
    }
    return light;
}

// The photographed PSF already includes its original attenuation. Only
// apply the change in the intervening column, including partial immersion.
fn drift_starlight(ray: vec3<f32>, uv: vec2<f32>, z: f32) -> f32 {
    var delta = 0.0;
    let home = textureSampleLevel(geometry, smooth_sampler, uv, 0.0);
    for (var i = 1u; i < 4u; i++) {
        let p = center_uv(ray, uv, i);
        let current = textureSampleLevel(geometry, smooth_sampler, p, 0.0)[i];
        let a = layer_fraction(z, scene.home_z, vec2<f32>(home[i], 2.0 * half_extent(uv, i)));
        let b = layer_fraction(z, scene.eye.z, vec2<f32>(current, 2.0 * half_extent(p, i)));
        let extinction = select(1.0, 0.26, i == 1u);
        delta += extinction * (medium(uv, i).a * a - medium(p, i).a * b);
    }
    return exp(clamp(delta, -1.8, 0.48));
}

@fragment
fn integrate_drift(pixel: Fullscreen) -> @location(0) vec4<f32> {
    let point = scene.inverse_view_proj * vec4<f32>(pixel.ndc, 0.5, 1.0);
    let ray = point.xyz / point.w;
    let view = normalize(scene.eye - ray);
    // Free exploration can leave the supported photo frustum. There is no
    // observed sky behind the camera or on the back side of the photograph.
    if (view.z <= 0.0001) { return vec4<f32>(0.0, 0.0, 0.0, 1.0); }
    let base = ray_uv(ray, 0.0);
    if (all(scene.eye == vec3<f32>(0.0, 0.0, scene.home_z))) {
        return vec4<f32>(aligned_light(base), 1.0);
    }
    var light = vec3<f32>(0.0);
    // Quadrature follows the occupied intervals instead of sampling the
    // empty gaps. Reproject each density sample separately along this ray.
    for (var i = 0u; i < 4u; i++) {
        let uv = center_uv(ray, base, i);
        let z = textureSampleLevel(geometry, smooth_sampler, uv, 0.0)[i];
        let radius = half_extent(uv, i);
        let world = displaced(uv, z);
        let original = normalize(vec3<f32>(0.0, 0.0, scene.home_z) - world);
        let oblique = clamp(original.z / view.z, 0.75, 1.35);
        let phase = 1.0 - select(0.22, 0.85, i > 1u) * (1.0 - dot(original, view));
        // A narrow core carries observed detail. Soft wings provide depth
        // without stamping a second sharp copy of a filament on either side.
        let n = i32(scene.drift_samples);
        let wings = select(0.115, 0.36, i == 3u);
        for (var k = -n; k <= n; k++) {
            let fraction = f32(k) / f32(n);
            let weight = select(wings * 0.5 / f32(n), 1.0 - wings, k == 0);
            let sample_z = z + fraction * radius;
            if (scene.eye.z - sample_z <= scene.near_plane * view.z) { continue; }
            let p = ray_uv(ray, sample_z);
            let m = medium(p, i);
            if (i == 0u) {
                light += m.rgb * weight;
            } else {
                let transmission = exp(-m.a * weight * oblique);
                light = mix(m.rgb * phase, light, transmission);
            }
        }
    }
    // Isotropic, world-locked variation only on close approaches. Do not
    // imprint the regular oblique grain of the broad photographic slices.
    let detail = scene.micro_filament * smoothstep(1.10, 2.35, scene.zoom_factor);
    if (detail > 0.0) {
        let p = center_uv(ray, base, 1u);
        let z = textureSampleLevel(geometry, smooth_sampler, p, 0.0).y;
        let grain = value_noise(displaced(p, z) * 93.0) - 0.5;
        light *= 1.0 + 0.07 * detail * grain * min(1.0, medium(p, 1u).a);
    }
    return vec4<f32>(light, 1.0);
}
"""
