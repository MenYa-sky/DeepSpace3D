"""Perspective voxel traversal for the HD photo renderer."""

from ..cloud_drift import DRIFT_Z

VOLUME_SHADER = f"""
const BACK_Z: f32 = {DRIFT_Z[0]};
const FRONT_Z: f32 = {DRIFT_Z[1]};
""" + """
@group(0) @binding(10) var cloud_grid: texture_3d<f32>;
@group(0) @binding(11) var photo_reference: texture_2d<f32>;
struct Emitter {
    position_radius: vec4<f32>,
    color_g: vec4<f32>,
};
@group(0) @binding(12) var incident_light: texture_3d<f32>;
@group(0) @binding(13) var<uniform> lamps: array<Emitter, 2>;
@group(0) @binding(14) var supports: texture_2d<f32>;
@group(0) @binding(15) var detail_bands: texture_2d<f32>;
@group(0) @binding(16) var native_band: texture_2d<f32>;

fn scatter(lamp: Emitter, at: vec3<f32>, to_eye: vec3<f32>) -> vec3<f32> {
    let offset = at - lamp.position_radius.xyz;
    let radius = lamp.position_radius.w;
    let inv_distance = inverseSqrt(dot(offset, offset) + 0.16 * radius * radius);
    let mu = clamp(dot(offset, to_eye) * inv_distance, -1.0, 1.0);
    let g = lamp.color_g.w;
    let d = 1.0 + g*g - 2.0*g*mu;
    return lamp.color_g.rgb * ((1.0 - g*g) * inverseSqrt(d) / d);
}

// Intersect with each of the six planes of the *reference frustum*.
// A ray may start inside the medium, run along a wall, or look backwards.
fn clip_half(interval: vec2<f32>, margin: f32, slope: f32) -> vec2<f32> {
    if (abs(slope) < 1e-7) {
        return select(vec2<f32>(1.0, 0.0), interval, margin >= 0.0);
    }
    let hit = -margin / slope;
    if (slope > 0.0) { return vec2<f32>(max(interval.x, hit), interval.y); }
    return vec2<f32>(interval.x, min(interval.y, hit));
}

fn cloud_interval(o: vec3<f32>, d: vec3<f32>, bounds: vec2<f32>) -> vec2<f32> {
    let r = 1.0 - o.z / scene.home_z;
    let s = -d.z / scene.home_z;
    var t = clip_half(bounds, o.z - BACK_Z, d.z);
    t = clip_half(t, FRONT_Z - o.z, -d.z);
    t = clip_half(t, r * scene.aspect - o.x, s * scene.aspect - d.x);
    t = clip_half(t, r * scene.aspect + o.x, s * scene.aspect + d.x);
    t = clip_half(t, r - o.y, s - d.y);
    return clip_half(t, r + o.y, s + d.y);
}

fn coefficients(world: vec3<f32>) -> vec4<f32> {
    let uvw = vec3<f32>(home_uv(world), (world.z - BACK_Z) / (FRONT_Z - BACK_Z));
    return textureSampleLevel(cloud_grid, smooth_sampler, uvw, 0.0);
}

fn column_tau(eye: vec3<f32>, star: vec3<f32>) -> f32 {
    let dist = length(star - eye);
    if (dist < 0.0001) { return 0.0; }
    let dir = (star - eye) / dist;
    let t = cloud_interval(eye, dir, vec2<f32>(0.0, dist));
    if (t.y <= t.x) { return 0.0; }
    let ds = (t.y - t.x) / 32.0;
    var tau = 0.0;
    for (var i = 0; i < 32; i++) {
        tau += coefficients(eye + dir * (t.x + (f32(i) + 0.5) * ds)).a;
    }
    return tau * ds;
}

fn volume_starlight(world: vec3<f32>, uv: vec2<f32>, z: f32) -> f32 {
    // Undo only the attenuation already in this measured stellar PSF.
    let home = vec3<f32>(0.0, 0.0, scene.home_z);
    let before = column_tau(home, displaced(uv, z));
    let after = column_tau(scene.eye, world);
    return exp(clamp(before - after, -1.8, 0.48));
}

fn visibility_to(uv: vec2<f32>, z: f32, transmission: f32) -> f32 {
    if (transmission >= 0.70) { return 1.0; }
    let home = vec3<f32>(0.0, 0.0, scene.home_z);
    let point = displaced(uv, z);
    let change = column_tau(home, point) - column_tau(scene.eye, point);
    return smoothstep(0.0, 0.65, exp(min(0.0, change)));
}

// Independently intersect the folded filaments and the nearer thin veil.
// These coordinates depend on the world ray, never on the frame number.
fn fine_support(ray: vec3<f32>, dir: vec3<f32>, clip: vec2<f32>,
                guess: f32, layer: u32, transmission: f32) -> vec2<f32> {
    var z = guess;
    var uv = ray_uv(ray, z);
    for (var j = 0; j < 9; j++) {
        let height = textureSampleLevel(supports, smooth_sampler, uv, 0.0)[layer];
        z = mix(z, height, 0.68);
        uv = ray_uv(ray, z);
    }
    let distance = (z - scene.eye.z) / dir.z;
    if (distance <= clip.x || distance >= clip.y || !inside(uv)) { return vec2<f32>(0.0); }
    let field = textureSampleLevel(supports, smooth_sampler, uv, 0.0);
    let stable = 1.0 - smoothstep(0.001, 0.009, abs(field[layer] - z));
    let gate = stable * smoothstep(0.0, 0.11, distance - clip.x);
    let band = textureSampleLevel(detail_bands, smooth_sampler, uv, 0.0);
    // Estimate the ray footprint in both texture resolutions. Taper each
    // octave before aliasing in the preview or at oblique viewing angles.
    // On an inclined fold, a pixel spans more surface as its ray becomes
    // tangent. Account for the implicit intersection uv = ray_uv(z(uv)).
    let texel = 1.0 / vec2<f32>(textureDimensions(supports));
    let dx = vec2<f32>(texel.x, 0.0);
    let dy = vec2<f32>(0.0, texel.y);
    let gradient = 0.5 * vec2<f32>(
        textureSampleLevel(supports, smooth_sampler, uv+dx, 0.0)[layer]
        - textureSampleLevel(supports, smooth_sampler, uv-dx, 0.0)[layer],
        textureSampleLevel(supports, smooth_sampler, uv+dy, 0.0)[layer]
        - textureSampleLevel(supports, smooth_sampler, uv-dy, 0.0)[layer]) / texel;
    let slope = dot(gradient, (ray_uv(ray, z+.005) - ray_uv(ray, z-.005)) * 100.0);
    let stretch = 1.0 / clamp(1.0 - slope, .25, 1.0);
    let pitch = 0.5 * distance * stretch / ((1.0 - z / scene.home_z) * scene.focal_pixels * max(0.45, -dir.z));
    let footprint = pitch * f32(textureDimensions(detail_bands).y);
    let resolved = 1.0 - smoothstep(0.72, 1.55, footprint);
    let weight = gate * resolved * visibility_to(uv, z, transmission);
    var amount = 0.0;
    if (layer == 1u) {
        // Each measured ridge has exactly one depth. Repeating the same
        // pattern on the nearer support produces a second moving edge.
        let original = textureSampleLevel(native_band, smooth_sampler, uv, 0.0).r;
        let native_weight = 1.0 - smoothstep(0.61, 1.25, pitch * f32(textureDimensions(native_band).y));
        let close = smoothstep(1.65, 3.25, scene.zoom_factor);
        // Favour native, tangent-coherent fine structure over the broad
        // ridge near the lens. Neither the sky nor the star atlas is sharpened.
        let fine_gain = (1.25 + 1.18*band.g) + close * (.14 + .52*band.g);
        // The broader measured ridge overlaps the narrow residual. Let it
        // reinforce that one edge, never project an independent second lip.
        let aligned_ridge = sign(band.r) * clamp(sign(band.r)*band.a, 0.0, .85*abs(band.r));
        amount = fine_gain*band.r + (.97 - .31*close)*aligned_ridge
               + (1.65 + close*(.65 + .60*band.g))*native_weight*original;
    } else {
        // A narrow, finite density lobe around the near crease. The outer
        // taps follow the sightline through its thickness as the eye passes.
        let dz = 0.003 + 0.004*field.a;
        let a = textureSampleLevel(detail_bands, smooth_sampler, ray_uv(ray, z - dz), 0.0).b;
        let b = textureSampleLevel(detail_bands, smooth_sampler, ray_uv(ray, z + dz), 0.0).b;
        let fibre = .62 * band.b + .19 * (a + b);
        amount = scene.micro_filament * .34 * fibre * (.40 + .78*field.a);
    }
    return vec2<f32>(clamp(amount, -.32, .32) * weight, weight);
}

@fragment
fn integrate_local_volume(pixel: Fullscreen) -> @location(0) vec4<f32> {
    let near = scene.inverse_view_proj * vec4<f32>(pixel.ndc, 0.0, 1.0);
    let far = scene.inverse_view_proj * vec4<f32>(pixel.ndc, 1.0, 1.0);
    let ray = near.xyz / near.w;
    let dir = normalize(far.xyz / far.w - scene.eye);
    let t = cloud_interval(scene.eye, dir, vec2<f32>(length(ray - scene.eye), length(far.xyz / far.w - scene.eye)));
    if (t.y <= t.x) { return vec4<f32>(0.0, 0.0, 0.0, 1.0); }
    let span = t.y - t.x;
    let density = scene.volume_steps / (FRONT_Z - BACK_Z);
    // Anchor samples to the volume. When the near plane cuts a voxel,
    // shorten that segment without shifting the rest of the integration.
    let stride = 1.0 / (max(abs(dir.z), 0.78) * density);
    let axis = mix(dir, vec3<f32>(0.0, 0.0, sign(dir.z)), smoothstep(0.25, 0.76, abs(dir.z)));
    let origin = dot(scene.eye - vec3<f32>(0.0, 0.0, FRONT_Z), axis) / dot(dir, axis);
    let first = stride * (1.0 - fract((origin + t.x) / stride));
    var start = t.x;
    let n = i32(ceil(span / stride)) + 1;
    var light = vec3<f32>(0.0);
    var transmission = 1.0;
    for (var i = 0; i < n && start < t.y; i++) {
        let end = min(t.x + first + f32(i) * stride, t.y);
        let ds = end - start;
        let distance = 0.5 * (start + end);
        start = end;
        let world = scene.eye + distance * dir;
        let cell = coefficients(world);
        let tau = cell.a * ds;
        let tr = exp(-tau);
        let phi = select((1.0 - tr) / max(tau, 1e-6), 1.0 - 0.5 * tau, tau < 0.001);
        var source = cell.rgb;
        if (scene.lit > 0.0 && cell.a > 0.00001) {
            let uvw = vec3<f32>(home_uv(world), (world.z - BACK_Z) / (FRONT_Z - BACK_Z));
            let flux = textureSampleLevel(incident_light, smooth_sampler, uvw, 0.0).rg;
            source += flux.r * scatter(lamps[0], world, -dir) + flux.g * scatter(lamps[1], world, -dir);
        }
        light += transmission * ds * phi * source;
        transmission *= tr;
    }
    // Only fine photographic contrast is transported at the fitted
    // focus. Fade it before crossing that focus or seeing it edge-on.
    if (dir.z < -0.48) {
        var uv = ray_uv(ray, 0.0);
        var detail_z = 0.0;
        // At close range successive undamped intersections can alternate
        // between two sides of a ridge. Dampen the solve before entering.
        let close = 1.0 - smoothstep(FRONT_Z, FRONT_Z + 0.24, scene.eye.z);
        let iterations = select(4, 10, close > 0.0);
        for (var i = 0; i < iterations; i++) {
            let z = textureSampleLevel(photo_reference, smooth_sampler, uv, 0.0).a;
            let relaxation = select(1.0, 1.0 - 0.37 * close, i > 0);
            detail_z = mix(detail_z, z, relaxation);
            uv = ray_uv(ray, detail_z);
        }
        let distance = (detail_z - scene.eye.z) / dir.z;
        let view_weight = smoothstep(0.48, 0.82, -dir.z) * smoothstep(0.0, 0.25, distance - t.x);
        if (view_weight > 0.0 && distance < t.y && inside(uv)) {
            let anchor = textureSampleLevel(photo_reference, smooth_sampler, uv, 0.0);
            let mean = anchor.rgb;
            let stable = 1.0 - close * smoothstep(0.002, 0.015, abs(detail_z - anchor.a));
            var observed = aligned_light(uv);
            // An opaque foreground must also hide fine structure. Compare
            // only the segment up to its focus, not dust farther behind it.
            let visibility = visibility_to(uv, detail_z, transmission);
            let immersed = textureDimensions(detail_bands).x > 1u;
            let approach = smoothstep(1.12, 2.55, scene.zoom_factor);
            var fine = 0.0;
            if (immersed && approach > 0.0) {
                // Transport a signed band exactly once. Keep the original
                // photographic support at launch and in distant previews.
                let band = textureSampleLevel(detail_bands, smooth_sampler, uv, 0.0);
                let strand = fine_support(ray, dir, t, detail_z, 1u, transmission);
                // The measured band is in display luminance. Undo it in
                // optical space before moving the strand, so a steep lip
                // cannot leave a second, parallel edge on the source plane.
                let y = clamp(dot(1.0 - exp(-observed), LUMA), .04, .96);
                let slope = (.085 + y * (1.0 - .73*y)) / (-(1.0-y) * log(1.0-y));
                observed *= exp(-approach * strand.y * band.r * clamp(slope, 1.0, 1.5));
                fine = strand.x;
                if (scene.micro_filament > 0.0) {
                    fine += fine_support(ray, dir, t, detail_z, 2u, transmission).x;
                }
                fine = approach * clamp(fine, -.36, .36);
            }
            let contrast = (observed - mean) / max(mean, vec3<f32>(1e-5));
            light += light * contrast * view_weight * visibility * stable;
            if (immersed) {
                light *= exp(fine * stable * smoothstep(.48, .82, -dir.z));
            }
        }
    }
    return vec4<f32>(max(light, vec3<f32>(0.0)), 1.0);
}
"""
