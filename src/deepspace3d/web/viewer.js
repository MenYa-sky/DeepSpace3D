"use strict";

const $ = id => document.getElementById(id);
const canvas = $("sky");
const rad = Math.PI / 180;
const header = `#version 300 es
precision highp float;
precision highp int;
precision highp sampler2D;
`;
const cameraGLSL = `
uniform vec3 eye;
uniform mat3 axes;
uniform vec2 lens;
uniform float home, aspect;
vec4 project(vec3 world) {
    vec3 v = (world - eye) * axes;
    const float near = 0.05, far = 50.0;
    return vec4(v.xy*lens, ((far+near)*v.z-2.0*far*near)/(far-near), v.z);
}
vec2 photoUV(vec3 p) {
    return 0.5 + 0.5*p.xy / (vec2(aspect,-1.0)*(1.0-p.z/home));
}
`;
const surfaceGLSL = `
uniform sampler2D geometryMap, underlay, foreground, alphaMap, dustMap;
uniform vec4 rangeMin, rangeMax;
const vec3 LUMA = vec3(0.2126, 0.7152, 0.0722);
vec4 geometry(vec2 uv) { return mix(rangeMin, rangeMax, textureLod(geometryMap,uv,0.0)); }
vec3 optical(vec3 v) { return -log(max(vec3(1.0/65536.0), 1.0-v)); }
float opticalAlpha(vec2 uv) { return -log(max(1.0/65536.0, 1.0-texture(alphaMap,uv).r)); }
`;
const cloudVS = cameraGLSL + surfaceGLSL + `
layout(location=0) in vec2 gridUV;
uniform vec3 slice;
out vec2 uv;
out vec3 world;
void main() {
    uv = gridUV;
    vec4 layers = geometry(uv);
    vec2 layer = mix(layers.xy, layers.zw, slice.z);
    float z = all(equal(eye,vec3(0,0,home))) ? 0.0 : layer.x + slice.x*layer.y;
    world = vec3((2.0*uv-1.0)*vec2(aspect,-1.0)*(1.0-z/home), z);
    gl_Position = project(world);
}
`;
const cloudFS = cameraGLSL + surfaceGLSL + `
uniform vec3 slice;
uniform float opticalScale;
uniform float micro_filament, zoom_factor;
in vec2 uv;
in vec3 world;
out vec4 color;
float hash_cell(vec3 cell) {
    vec3 h = fract(cell * vec3(0.1031, 0.1030, 0.0973));
    h += dot(h, h.yxz + 33.33);
    return fract((h.x + h.y) * h.z);
}

float value_noise(vec3 p) {
    vec3 i = floor(p);
    vec3 f = fract(p);
    vec3 t = f * f * (3.0 - 2.0 * f);
    vec3 x = vec3(1, 0, 0);
    vec3 y = x.zxy;
    vec3 z = x.yzx;
    float a = mix(hash_cell(i), hash_cell(i+x), t.x);
    float b = mix(hash_cell(i+y), hash_cell(i+x+y), t.x);
    float c = mix(hash_cell(i+z), hash_cell(i+x+z), t.x);
    float d = mix(hash_cell(i+y+z), hash_cell(i+x+y+z), t.x);
    return mix(mix(a,b,t.y), mix(c,d,t.y), t.z);
}

vec3 filament_light(vec3 light, vec3 world) {
    float strength = micro_filament * smoothstep(1.08, 2.40, zoom_factor);
    if (strength == 0.0) { return light; }
    // Stretch the noise obliquely through the slab. Fade subpixel octaves
    // using their projected footprint so small previews stay temporally stable.
    vec3 p = vec3(world.x + 0.58*world.y, world.y - 0.58*world.x, world.z)
          * vec3(145.0, 52.0, 87.0);
    float footprint = max(length(dFdx(p)), length(dFdy(p)));
    float band = 1.0 - smoothstep(0.35, 1.0, footprint);
    float mask = smoothstep(0.03, 0.14, dot(1.0 - exp(-light), LUMA));
    if (mask * band == 0.0) { return light; }
    float coarse = value_noise(p);
    float fine = value_noise(p.yzx * 2.03 + vec3(19.2, 7.6, 31.4));
    float field = coarse + 0.36 * (fine - 0.5) * (1.0 - smoothstep(0.35, 1.0, 2.03*footprint));
    float ridge = 0.5 - smoothstep(0.01, 0.31, abs(field - 0.5));
    return light * (1.0 + 0.24 * ridge * mask * band * strength);
}
void main() {
    vec3 n = cross(dFdx(world), dFdy(world));
    float angle = abs(dot(n, normalize(eye-world))) /
                  max(1e-8,abs(dot(n, normalize(vec3(0,0,home)-world))));
    float w = slice.y * mix(1.0, 0.12+0.88*smoothstep(0.08,0.62,angle), 0.35);
    if (slice.z > 0.0) {
        float coverage = 1.0-exp(-opticalAlpha(uv)*w);
        color = vec4(filament_light(optical(texture(foreground,uv).rgb),world)*opticalScale*coverage, coverage);
    } else {
        color = vec4(filament_light(optical(texture(underlay,uv).rgb),world)*opticalScale*w, w);
    }
}
`;
const starVS = cameraGLSL + `
layout(location=0) in vec3 center;
layout(location=1) in float radius;
layout(location=2) in vec4 rectOrPeak;
out vec2 corner, atlasUV, sourceUV;
out vec3 world;
flat out vec3 peak;
flat out float sourceZ, fade;
void main() {
    corner = 2.0*vec2(gl_VertexID & 1, gl_VertexID >> 1)-1.0;
    float depth = dot(center-eye,axes[2]);
    float relativeFocal = min(lens.y, lens.x*aspect)/home;
    float ratio = clamp(depth/(max(0.05,home-center.z)*relativeFocal),0.0,1.0);
    float size = radius * min(pow(ratio,0.80),1.18*ratio) * clamp(depth/0.35,0.0,1.0);
    world = center + size*(corner.x*axes[0]+corner.y*axes[1]);
    fade = smoothstep(0.05,0.35,depth);
    atlasUV = mix(rectOrPeak.xy,rectOrPeak.zw,0.5+0.5*corner*vec2(1,-1));
    sourceZ = center.z;
    sourceUV = photoUV(center+vec3(radius*corner,0));
    peak = rectOrPeak.rgb;
    gl_Position = depth <= 0.05 ? vec4(2,2,0,1) : project(world);
}
`;
const starFS = cameraGLSL + surfaceGLSL + `
uniform sampler2D atlas;
uniform bool sprite;
in vec2 corner, atlasUV, sourceUV;
in vec3 world;
flat in vec3 peak;
flat in float sourceZ, fade;
out vec4 color;
bool inside(vec2 uv) { return all(greaterThanEqual(uv,vec2(0))) && all(lessThanEqual(uv,vec2(1))); }
vec2 rayUV(float z) {
    return photoUV(mix(eye,world,(z-eye.z)/min(-1e-6,world.z-eye.z)));
}
float fraction(float z,float eyeZ,vec2 layer) {
    float width = max(0.003,0.5*layer.y);
    vec2 ends = layer.x+vec2(-width,width);
    return smoothstep(ends.x,ends.y,eyeZ)-smoothstep(ends.x,ends.y,z);
}
float bodyTau(vec3 body) { return min(1.2,0.72*dot(body,vec3(0.2126,0.7152,0.0722))); }
float dustTau(vec2 uv) { return -log(max(1e-7,texture(dustMap,uv).r)); }
void main() {
    float r2 = dot(corner,corner);
    if (world.z >= eye.z || (!sprite && r2>1.0)) discard;
    vec3 residual = sprite ? texture(atlas,atlasUV).rgb : peak*exp(-8.0*r2);
    vec4 initial = geometry(photoUV(world));
    vec2 dust = geometry(rayUV(initial.z)).zw, body = geometry(rayUV(initial.x)).xy;
    vec2 duv = rayUV(dust.x), buv = rayUV(body.x);
    float tau = inside(duv) ? dustTau(duv)*fraction(world.z,eye.z,dust) : 0.0;
    if (inside(buv)) tau += bodyTau(optical(texture(underlay,buv).rgb))*fraction(world.z,eye.z,body);
    vec3 back = optical(texture(underlay,sourceUV).rgb);
    vec3 base = mix(optical(texture(foreground,sourceUV).rgb), back, exp(-opticalAlpha(sourceUV)));
    if (inside(sourceUV)) {
        vec4 layers = geometry(sourceUV);
        tau -= dustTau(sourceUV)*fraction(sourceZ,home,layers.zw) + bodyTau(back)*fraction(sourceZ,home,layers.xy);
    }
    color = vec4(min(residual*exp(base),vec3(1))*exp(-tau)*fade,0);
}
`;
const screenVS = `
out vec2 ndc;
void main() {
    ndc = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2)*2.0-1.0;
    gl_Position = vec4(ndc,0,1);
}
`;
const resolveFS = cameraGLSL + surfaceGLSL + `
uniform sampler2D cloudImage, starImage, warpImage;
uniform float opticalScale;
uniform float closeup_sharpen, zoom_factor;
uniform vec4 grade;
uniform vec4 flight;
uniform vec4 warpOptical;
uniform vec4 warpTint;
in vec2 ndc;
out vec4 color;
vec3 shoulder(vec3 light) {
    vec3 excess = max(light - 0.76, 0.0);
    return min(light, 0.76) + 0.24 * (1.0 - exp(-excess / 0.24));
}
vec3 compositeWarp(vec3 scene, ivec2 pixel) {
    vec2 p = ndc * vec2(lens.y / lens.x,1);
    float r = length(p);
    vec2 direction = p / max(r,0.001);
    float filaments = pow(0.5+0.5*sin(dot(direction,vec2(153,79))),7.0)
                    * (0.52+0.48*sin(dot(direction,vec2(-64,111))+5.0*r));
    float halo = exp(-2.4*r*r);
    float mist = smoothstep(0.10,0.55,r)*exp(-0.9*r*r)*(0.12+0.23*filaments);
    vec3 air = warpTint.rgb*warpTint.w*(0.075*halo + 0.32*mist);
    vec3 combined = scene + texelFetch(warpImage,pixel,0).rgb + flight.z*flight.y*air;
    float compression = flight.y;
    if (warpOptical.z > 0.001) {
        float r2 = dot(ndc,ndc);
        float coreGlow = exp(-3.2*r2);
        float broadHalo = 0.35*exp(-0.9*r2);
        combined += warpOptical.z*warpTint.rgb*warpTint.w*(coreGlow + 0.60*broadHalo);
        compression = max(compression,smoothstep(0.0,0.44,warpOptical.z));
    }
    return mix(combined,shoulder(combined),compression);
}
float neighbor_luma(ivec2 pixel, float center) {
    ivec2 last = textureSize(cloudImage,0) - ivec2(1);
    vec4 sum = texelFetch(cloudImage,clamp(pixel,ivec2(0),last),0);
    if (sum.a < 0.035) return center;
    return dot(sum.rgb / (opticalScale * sum.a), LUMA);
}
vec2 rayPhotoUV(vec2 screen) {
    vec3 ray = axes * vec3(screen/lens,1);
    return photoUV(eye + ray*(-eye.z/min(-1e-6,ray.z)));
}
vec3 sceneLight(vec4 sum, vec2 screen) {
    vec3 light = sum.rgb/(opticalScale*max(0.035,sum.a));
    if (sum.a < 0.035) {
        light = mix(optical(textureLod(underlay,rayPhotoUV(screen),0.0).rgb),light,smoothstep(0.0,0.035,sum.a));
    }
    return light;
}
vec3 toneScene(vec3 light, vec3 stars) {
    vec3 rgb = 1.0-clamp(exp(-max(light,vec3(0)))*(1.0-stars),0.0,1.0);
    rgb = (rgb*grade.x-0.5)*grade.y+0.5;
    rgb = clamp(mix(vec3(dot(rgb,vec3(0.299,0.587,0.114))),rgb,grade.z),0.0,1.0);
    return rgb + grade.w*vec3(0.42,0.08,-0.46)*rgb*(1.0-rgb);
}
vec3 sampleScene(vec2 uv) {
    uv = clamp(uv,0.0,1.0);
    return toneScene(sceneLight(textureLod(cloudImage,uv,0.0),2.0*uv-1.0),textureLod(starImage,uv,0.0).rgb);
}
vec3 zoomStreaks(vec2 uv) {
    vec2 dir = uv-0.5;
    float radius = length(dir);
    float stepScale = warpOptical.x*0.16*radius;
    vec2 span = stepScale*dir/max(radius,1e-6);
    vec2 dispersion = 0.018*warpOptical.y*dir;
    vec3 sum = vec3(0);
    float total = 0.0;
    for (int i=0; i<10; ++i) {
        float tap = 2.0*float(i)/9.0-1.0;
        float weight = 1.0-0.75*tap*tap;
        // A longer inward sampling tail carries source light outward on screen.
        vec2 point = uv+(tap-0.5)*span;
        sum += weight*vec3(sampleScene(point+dispersion).r,
                           sampleScene(point).g,
                           sampleScene(point-dispersion).b);
        total += weight;
    }
    return sum/total;
}
vec3 sharpScene(ivec2 pixel) {
    vec4 sum = texelFetch(cloudImage,pixel,0);
    vec3 light = sceneLight(sum,ndc);
    float strength = closeup_sharpen * smoothstep(1.05, 2.20, zoom_factor);
    if (strength > 0.0 && sum.a >= 0.035) {
        float center = dot(light, LUMA);
        float mask = smoothstep(0.03, 0.12, dot(1.0 - exp(-light), LUMA));
        ivec2 coord = pixel;
        ivec2 dx = ivec2(2, 0);
        ivec2 dy = dx.yx;
        float blur = 0.25 * (neighbor_luma(coord-dx, center) + neighbor_luma(coord+dx, center)
                         + neighbor_luma(coord-dy, center) + neighbor_luma(coord+dy, center));
        float gain = clamp((center - blur) / max(0.03, center), -0.12, 0.12);
        light *= 1.0 + 1.5 * strength * mask * gain;
    }
    return toneScene(light,texelFetch(starImage,pixel,0).rgb);
}
void main() {
    ivec2 pixel = ivec2(gl_FragCoord.xy);
    if (flight.x == 1.0 && flight.y == 0.0 && flight.w == 0.0 && all(equal(warpOptical,vec4(0)))) {
        color = vec4(sharpScene(pixel),1);
        return;
    }
    float radialFade = 1.0;
    if (flight.x > 0.0 && flight.w > 0.0) {
        float r = length((rayPhotoUV(ndc)-0.5)*vec2(aspect,1)/min(aspect,1.0));
        radialFade = 1.0-smoothstep(0.0,0.45,flight.w)*smoothstep(0.28,0.50,r);
    }
    if (flight.x == 0.0 || radialFade == 0.0) {
        color = vec4(compositeWarp(vec3(0),pixel),1);
        return;
    }
    float streakWeight = smoothstep(0.001,0.22,warpOptical.x);
    vec3 rgb = vec3(0);
    if (streakWeight < 1.0) rgb = sharpScene(pixel);
    if (streakWeight > 0.0) rgb = mix(rgb,zoomStreaks(0.5+0.5*ndc),streakWeight);
    if (warpOptical.w > 0.001) {
        float organic = smoothstep(0.025,0.22,dot(rgb,LUMA));
        rgb *= mix(1.0,organic,warpOptical.w);
    }
    rgb *= flight.x*radialFade;
    if (flight.y > 0.0 || warpOptical.z > 0.001) rgb = compositeWarp(rgb,pixel);
    color = vec4(rgb,1);
}
`;

const warpVS = `
layout(location=0) in vec3 corridorStar;
layout(location=1) in float size;
layout(location=2) in vec3 baseRGB;
uniform vec2 viewport, flightLens;
uniform float warpDistance, warpIntensity, corridorLength;
out vec2 needle;
flat out float radius, doppler, brightness, stretched;
flat out vec3 starColor;
void main() {
    float z = mod(corridorStar.z + warpDistance, corridorLength) - corridorLength;
    float streakLen = mix(28.0,36.0,size) * pow(warpIntensity,1.5);
    vec2 head = corridorStar.xy * flightLens / max(-z,0.06);
    vec2 tail = corridorStar.xy * flightLens / (max(-z,0.06) + streakLen);
    vec2 velocity = (head-tail) * viewport * 0.5;
    vec2 tangent = normalize(corridorStar.xy);
    if (dot(velocity,velocity) > 1e-6) tangent = normalize(velocity);
    vec2 normal = vec2(-tangent.y,tangent.x);
    float along = float(gl_VertexID & 1);
    float across = 2.0 * float(gl_VertexID >> 1) - 1.0;
    radius = length(tail * vec2(viewport.x / viewport.y,1));
    float beamWidth = mix(1.55,3.9,size)*clamp(viewport.y/720.0,0.62,1.6);
    float width = mix(mix(0.95,1.8,size),beamWidth,warpIntensity);
    vec2 pixelOffset = width * (across*normal + (2.0*along-1.0)*tangent);
    gl_Position = vec4(mix(tail,head,along) + 2.0*pixelOffset/viewport,0,1);
    needle = vec2(along,across);
    stretched = smoothstep(1.0,10.0,length(velocity));
    float mu = -z / length(vec3(corridorStar.xy,z));
    float beta = 0.91 * warpIntensity;
    float shift = sqrt(1.0-beta*beta) / (1.0-beta*mu);
    doppler = smoothstep(1.0,2.8,shift);
    brightness = (0.15 + 1.15*pow(size,2.7)) * smoothstep(0.06,0.5,-z) *
                 (1.0-0.85*smoothstep(0.79*corridorLength,corridorLength,-z));
    starColor = baseRGB;
}
`;
const warpFS = `
uniform float warpIntensity, warpVisibility;
uniform vec2 viewport;
uniform vec4 warpTint;
in vec2 needle;
flat in float radius, doppler, brightness, stretched;
flat in vec3 starColor;
out vec4 color;
void main() {
    float u = needle.x, v = 1.65*needle.y;
    float offset = 2.0*u-1.0;
    float point = exp(-6.0*offset*offset);
    float streak = smoothstep(0.0,0.22,u) * mix(0.42,1.0,sqrt(u)) * (1.0-smoothstep(0.97,1.0,u));
    float core = exp(-7.0*v*v);
    float aura = 0.38*exp(-1.6*v*v);
    float highlight = max(doppler,smoothstep(0.55,0.96,u));
    vec3 coreColor = mix(warpTint.rgb*mix(vec3(1),starColor,0.14),vec3(0.90,0.97,1.0),0.24*highlight);
    vec3 auraColor = warpTint.rgb;
    float r = length((2.0*gl_FragCoord.xy-viewport)/viewport.y);
    float prism = smoothstep(0.40,0.55,1.0-starColor.b) * smoothstep(0.32,0.95,r)
                * (1.0-smoothstep(0.65,0.98,u)) * warpIntensity * stretched;
    coreColor = mix(coreColor,vec3(1.0,0.73,0.43),0.36*prism);
    auraColor = mix(auraColor,vec3(1.0,0.65,0.32),0.52*prism);
    float opening = smoothstep(0.11,0.36,r)*mix(0.29,1.0,smoothstep(0.18,0.88,r));
    opening = mix(1.0,opening,warpIntensity);
    float vignette = 1.0-0.20*smoothstep(0.8,1.85,radius)*warpIntensity;
    color = vec4((coreColor*core + auraColor*aura*warpIntensity) * mix(point,streak,stretched)
                 * brightness * vignette * opening * warpVisibility * (0.72*warpTint.w),0);
}
`;

function program(gl, vertex, fragment) {
    const handle = gl.createProgram();
    for (const [type, source] of [[gl.VERTEX_SHADER,vertex],[gl.FRAGMENT_SHADER,fragment]]) {
        const shader = gl.createShader(type);
        gl.shaderSource(shader,header+source);
        gl.compileShader(shader);
        if (!gl.getShaderParameter(shader,gl.COMPILE_STATUS)) throw Error(gl.getShaderInfoLog(shader));
        gl.attachShader(handle,shader);
        gl.deleteShader(shader);
    }
    gl.linkProgram(handle);
    if (!gl.getProgramParameter(handle,gl.LINK_STATUS)) throw Error(gl.getProgramInfoLog(handle));
    const u = {};
    for (let i=0; i<gl.getProgramParameter(handle,gl.ACTIVE_UNIFORMS); i++) {
        const {name} = gl.getActiveUniform(handle,i);
        u[name] = gl.getUniformLocation(handle,name);
    }
    return {handle,u};
}

function grid(gl, aspect, edge, overscan) {
    const cols = Math.max(2,Math.round(edge*Math.min(1,aspect)));
    const rows = Math.max(2,Math.round(edge*Math.min(1,1/aspect)));
    const uv = new Float32Array(cols*rows*2);
    const indices = new Uint16Array((cols-1)*(rows-1)*6);
    let i = 0;
    for (let y=0; y<rows; y++) {
        for (let x=0; x<cols; x++) {
            const a = y*cols+x;
            uv[2*a] = x/(cols-1)*(1+overscan)-overscan/2;
            uv[2*a+1] = y/(rows-1)*(1+overscan)-overscan/2;
            if (x+1<cols && y+1<rows) {
                indices.set([a,a+cols,a+1,a+1,a+cols,a+cols+1],i);
                i += 6;
            }
        }
    }
    const vao = gl.createVertexArray();
    const vertexBuffer = gl.createBuffer(), indexBuffer = gl.createBuffer();
    gl.bindVertexArray(vao);
    gl.bindBuffer(gl.ARRAY_BUFFER,vertexBuffer);
    gl.bufferData(gl.ARRAY_BUFFER,uv,gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0,2,gl.FLOAT,false,0,0);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,indexBuffer);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER,indices,gl.STATIC_DRAW);
    gl.bindVertexArray(null);
    return {vao,buffers:[vertexBuffer,indexBuffer],count:indices.length};
}

function starGeometry(gl, bytes, layout, sprite) {
    const {byte_offset, stride_bytes, count} = layout;
    const rows = new Uint8Array(bytes,byte_offset,stride_bytes*count);
    return instanceGeometry(gl, rows, stride_bytes, count, sprite?4:3, sprite);
}

function instanceGeometry(gl, rows, stride, count, components, sprite=false) {
    const vao = gl.createVertexArray(), buffer = gl.createBuffer();
    gl.bindVertexArray(vao);
    gl.bindBuffer(gl.ARRAY_BUFFER,buffer);
    gl.bufferData(gl.ARRAY_BUFFER,rows,gl.STATIC_DRAW);
    for (const [index,size,offset] of [[0,3,0],[1,1,12],[2,components,16]]) {
        gl.enableVertexAttribArray(index);
        gl.vertexAttribPointer(index,size,gl.FLOAT,false,stride,offset);
        gl.vertexAttribDivisor(index,1);
    }
    gl.bindVertexArray(null);
    return {vao,buffers:[buffer],count,sprite};
}

const corridorLength = 25;
function warpGeometry(gl) {
    let seed = 0xad2913cf;
    function random() {
        seed = (Math.imul(seed,1664525)+1013904223) >>> 0;
        return seed / 4294967296;
    }
    const count = 2400, rows = new Float32Array(count*7);
    for (let i=0; i<count; ++i) {
        const angle = random()*2*Math.PI;
        // A hollow center and more near-axis stars than a uniform cross-section.
        const radius = mix(0.92,10.6,random()**1.65);
        const size = random()**1.4;
        const tint = random();
        rows.set([radius*Math.cos(angle),radius*Math.sin(angle),corridorLength*random(),size,
                  mix(0.70,1.00,tint),mix(0.85,0.70,tint),mix(1.00,0.43,tint)],i*7);
    }
    return instanceGeometry(gl,rows,28,count,3);
}

async function resource(path, signal) {
    const response = await fetch(path,{signal});
    if (!response.ok) throw Error("读取失败：" + path);
    return response;
}

function texture(gl, unit, filter) {
    gl.activeTexture(gl.TEXTURE0+unit);
    const tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D,tex);
    for (const axis of [gl.TEXTURE_WRAP_S,gl.TEXTURE_WRAP_T])
        gl.texParameteri(gl.TEXTURE_2D,axis,gl.CLAMP_TO_EDGE);
    for (const param of [gl.TEXTURE_MIN_FILTER,gl.TEXTURE_MAG_FILTER])
        gl.texParameteri(gl.TEXTURE_2D,param,filter);
    return tex;
}

const sceneSamplers = ["geometryMap","underlay","foreground","alphaMap","dustMap","atlas"];
const defaultWarpTint = [1,1,1,0.30];
const paletteSize = 32;
let paletteContext;
function extractPalette(bitmap) {
    paletteContext.drawImage(bitmap,0,0,paletteSize,paletteSize);
    const pixels = paletteContext.getImageData(0,0,paletteSize,paletteSize).data;
    let red=0, green=0, blue=0, luminance=0, total=0;
    for (let i=0; i<pixels.length; i+=4) {
        const r = pixels[i], g = pixels[i+1], b = pixels[i+2];
        const luma = 0.2126*r + 0.7152*g + 0.0722*b;
        if (luma <= 255*0.08) continue;
        const peak = Math.max(r,g,b);
        const saturation = (peak-Math.min(r,g,b))/peak;
        const weight = luma*(0.4+saturation);
        red += r*weight;
        green += g*weight;
        blue += b*weight;
        luminance += luma*weight;
        total += weight;
    }
    if (!total) return defaultWarpTint;
    // Separate hue from exposure. Lift subtle color differences and soften vivid samples.
    const peak = Math.max(red,green,blue);
    const chroma = 1-Math.min(red,green,blue)/peak;
    const strength = 1.35/(1+0.85*chroma);
    const rgb = [red,green,blue].map(channel => 1-strength*(1-channel/peak));
    const lumaGain = clamp((luminance/total)/(255*0.30),0.30,1.30);
    return [...rgb,lumaGain];
}

function targetAccent(target) {
    const accent = target.accent;
    if (Array.isArray(accent) && accent.length===3 && accent.every(Number.isFinite)) {
        return accent.map(channel => clamp(channel,0,1));
    }
    return null;
}

async function fetchTarget(target) {
    const base = new URL(target ? target.path.replace(/\/$/,"")+"/" : "./",document.baseURI);
    const controller = new AbortController();
    const get = file => resource(new URL(file,base),controller.signal);
    const manifest = await fetch(new URL("manifest.json",base),{signal:controller.signal});
    const legacy = !target && manifest.status===404;
    if (!legacy && !manifest.ok) throw Error("读取失败：manifest.json");
    const scene = await (legacy ? await get("scene.json") : manifest).json();
    const names = [legacy?"geometry.png":"geometry.webp", "underlay.webp", "foreground.webp",
                   legacy?"foreground_alpha.png":"alpha.webp", legacy?"dust.png":"dust.webp", "sprites.webp"];
    try {
        const [starBytes,...blobs] = await Promise.all([
            get("stars.bin").then(response => response.arrayBuffer()),
            ...names.map(file => get(file).then(response => response.blob()))
        ]);
        return {scene,target,starBytes,names,blobs};
    } catch (error) {
        controller.abort();
        throw error;
    }
}

async function loadTarget(gl, {scene,target,starBytes,names,blobs}) {
    const textures = [], meshes = {}, geometry = [];
    let tint = defaultWarpTint;
    function destroy() {
        for (const tex of textures) gl.deleteTexture(tex);
        for (const {vao,buffers} of [...geometry,...Object.values(meshes)]) {
            gl.deleteVertexArray(vao);
            for (const buffer of buffers) gl.deleteBuffer(buffer);
        }
    }
    const maxEdge = gl.getParameter(gl.MAX_TEXTURE_SIZE);
    async function upload(blob,unit) {
        // The geometry texture's fourth channel is data. Keep RGB even when A is zero.
        const options = {premultiplyAlpha:"none",colorSpaceConversion:"none"};
        let bitmap = await createImageBitmap(blob,options);
        const scale = maxEdge/Math.max(bitmap.width,bitmap.height);
        if (scale<1) {
            const width = Math.max(1,Math.round(bitmap.width*scale));
            const height = Math.max(1,Math.round(bitmap.height*scale));
            bitmap.close();
            bitmap = await createImageBitmap(blob,{...options,resizeWidth:width,resizeHeight:height});
        }
        try {
            if (gl.isContextLost()) throw Error("图形上下文已中断");
            if (target && unit===1) {
                tint = extractPalette(bitmap);
                const accent = targetAccent(target);
                if (accent) tint = [...accent,tint[3]];
            }
            textures[unit] = texture(gl,unit,gl.LINEAR);
            gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA,gl.RGBA,gl.UNSIGNED_BYTE,bitmap);
            if (gl.getError() !== gl.NO_ERROR) throw Error("无法上传纹理："+names[unit]);
        } finally { bitmap.close(); }
    }
    try {
        // Wait for every upload to settle before reclaiming partial GPU assets.
        const results = await Promise.allSettled(blobs.map(upload));
        const failure = results.find(result => result.status === "rejected");
        if (failure) throw failure.reason;
        geometry.push(starGeometry(gl,starBytes,scene.stars_layout.points,false));
        geometry.push(starGeometry(gl,starBytes,scene.stars_layout.sprites,true));
        meshes.desktop = grid(gl,scene.aspect,200,scene.overscan);
        meshes.mobile = grid(gl,scene.aspect,108,scene.overscan);
        gl.bindBuffer(gl.ARRAY_BUFFER,null);
        const ranges = ["main_depth","main_thickness","front_depth","front_thickness"].map(k => scene.geometry_ranges[k]);
        const profiles = Object.fromEntries(Object.entries(scene.slice_profiles).map(([tier,slices]) => [
            tier, [...slices.filter(s => !s[2]).sort((a,b) => a[1]-b[1]), ...slices.filter(s => s[2])]
        ]));
        if (gl.getError() !== gl.NO_ERROR) throw Error("无法上传场景几何");
        if (target) await waitForGPU(gl);
        return {scene,target,tint,textures,meshes,geometry,ranges,profiles,destroy};
    } catch (error) {
        destroy();
        throw error;
    }
}

async function waitForGPU(gl) {
    const fence = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE,0);
    if (!fence) throw Error("无法同步 GPU 上传");
    gl.flush();
    try {
        while (true) {
            const status = gl.clientWaitSync(fence,0,0);
            if (status === gl.ALREADY_SIGNALED || status === gl.CONDITION_SATISFIED) return;
            if (status === gl.WAIT_FAILED || gl.isContextLost()) throw Error("GPU 上传中断");
            await new Promise(done => setTimeout(done,16));
        }
    } finally { gl.deleteSync(fence); }
}

function renderer(gl, galleryMode) {
    const cloud = program(gl,cloudVS,cloudFS);
    const stars = program(gl,starVS,starFS);
    const resolve = program(gl,screenVS,resolveFS);
    const warpProg = galleryMode ? program(gl,warpVS,warpFS) : null;
    const corridor = galleryMode ? warpGeometry(gl) : null;
    for (const {handle,u} of [cloud,stars,resolve]) {
        gl.useProgram(handle);
        [...sceneSamplers,"cloudImage","starImage","warpImage"].forEach((name,unit) => {
            if (name in u) gl.uniform1i(u[name],unit);
        });
    }
    let configuredScene;
    function configure({scene,ranges}) {
        if (configuredScene === scene) return;
        configuredScene = scene;
        const grade = scene.post_process;
        for (const {handle,u} of [cloud,stars,resolve]) {
            gl.useProgram(handle);
            gl.uniform1f(u.home,scene.home_z);
            gl.uniform1f(u.aspect,scene.aspect);
            if (u.closeup_sharpen) gl.uniform1f(u.closeup_sharpen,grade.closeup_sharpen ?? 0);
            if (u.micro_filament) gl.uniform1f(u.micro_filament,grade.micro_filament ?? 0);
            if (u.rangeMin) {
                gl.uniform4fv(u.rangeMin,ranges.map(r => r.min));
                gl.uniform4fv(u.rangeMax,ranges.map(r => r.max));
            }
        }
        gl.uniform4f(resolve.u.grade,grade.exposure,grade.contrast,grade.saturation,grade.temperature);
    }
    function drawWarp(flight, viewport) {
        const {handle,u} = warpProg;
        const focal = 1 / Math.tan(rad*flight.fov/2);
        gl.bindFramebuffer(gl.FRAMEBUFFER,targets[2].fb);
        gl.clearColor(0,0,0,0);
        gl.clear(gl.COLOR_BUFFER_BIT);
        if (flight.visibility > 0) {
            gl.enable(gl.BLEND);
            gl.blendFunc(gl.ONE,gl.ONE);
            gl.useProgram(handle);
            gl.uniform2f(u.viewport,allocatedWidth,allocatedHeight);
            gl.uniform2f(u.flightLens,focal/viewport,focal);
            gl.uniform1f(u.warpDistance,flight.distance);
            gl.uniform1f(u.warpIntensity,flight.intensity);
            gl.uniform1f(u.warpVisibility,flight.visibility);
            gl.uniform1f(u.corridorLength,corridorLength);
            gl.uniform4fv(u.warpTint,flight.tint);
            gl.bindVertexArray(corridor.vao);
            gl.drawArraysInstanced(gl.TRIANGLE_STRIP,0,4,corridor.count);
        }
    }
    const smallScreen = matchMedia("(pointer: coarse), (max-width: 700px)");
    const homeProfile = [[0,1,0],[0,1,1]];
    const floating = gl.getExtension("EXT_color_buffer_float");
    const targets = (galleryMode?[6,7,8]:[6,7]).map(unit => ({
        unit,tex:texture(gl,unit,galleryMode && unit!==8 ? gl.LINEAR : gl.NEAREST),fb:gl.createFramebuffer()
    }));
    let allocatedWidth = 0, allocatedHeight = 0, opticalScale = 1;
    function allocate(w,h,useFloat) {
        let ok = true;
        for (const {unit,tex,fb} of targets) {
            gl.activeTexture(gl.TEXTURE0+unit);
            gl.bindTexture(gl.TEXTURE_2D,tex);
            gl.texImage2D(gl.TEXTURE_2D,0,useFloat?gl.RGBA16F:gl.RGBA8,w,h,0,gl.RGBA,
                          useFloat?gl.HALF_FLOAT:gl.UNSIGNED_BYTE,null);
            gl.bindFramebuffer(gl.FRAMEBUFFER,fb);
            gl.framebufferTexture2D(gl.FRAMEBUFFER,gl.COLOR_ATTACHMENT0,gl.TEXTURE_2D,tex,0);
            ok = (gl.checkFramebufferStatus(gl.FRAMEBUFFER) === gl.FRAMEBUFFER_COMPLETE) && ok;
        }
        return ok;
    }
    function resize() {
        const w = Math.max(1,canvas.clientWidth), h = Math.max(1,canvas.clientHeight);
        const scale = Math.min(devicePixelRatio||1,(smallScreen.matches?960:1920)/Math.max(w,h));
        const width = Math.max(1,Math.round(w*scale)), height = Math.max(1,Math.round(h*scale));
        if (width!==allocatedWidth || height!==allocatedHeight) {
            canvas.width = width;
            canvas.height = height;
            const hdr = floating && allocate(width,height,true);
            if (!hdr && !allocate(width,height,false)) throw Error("无法创建渲染缓冲区");
            if (!galleryMode) {
                // Complete every active sampler even when the warp branch is idle.
                gl.activeTexture(gl.TEXTURE0+8);
                gl.bindTexture(gl.TEXTURE_2D,targets[1].tex);
            }
            opticalScale = hdr ? 1 : 0.25;
            allocatedWidth = width;
            allocatedHeight = height;
            gl.viewport(0,0,width,height);
        }
        return width/height;
    }
    function draw(state, camera, flight) {
        const {scene,meshes,geometry,profiles,textures} = state;
        configure(state);
        // The receding/revealing cloud covers a fraction of the viewport.
        // Restore full geometry and slices as it comes back into view.
        const distant = flight && camera.eye[2] > 1.65*scene.home_z && flight.sceneAlpha < 0.85;
        const tier = smallScreen.matches || distant ? "mobile" : "desktop";
        const mesh = meshes[tier];
        const {right,up,forward} = basis(camera);
        function use({handle,u}) {
            gl.useProgram(handle);
            gl.uniform3fv(u.eye,camera.eye);
            gl.uniformMatrix3fv(u.axes,false,[...right,...up,...forward]);
            gl.uniform2f(u.lens,camera.lens/camera.viewport,camera.lens);
            if (u.zoom_factor) gl.uniform1f(u.zoom_factor,scene.home_z / Math.max(0.05,Math.abs(camera.eye[2])));
            if (u.opticalScale) gl.uniform1f(u.opticalScale,opticalScale);
        }
        const sceneAlpha = flight?.sceneAlpha ?? 1;
        if (sceneAlpha > 0) {
            textures.forEach((tex,unit) => {
                gl.activeTexture(gl.TEXTURE0+unit);
                gl.bindTexture(gl.TEXTURE_2D,tex);
            });
            gl.bindFramebuffer(gl.FRAMEBUFFER,targets[0].fb);
            gl.clearColor(0,0,0,0);
            gl.clear(gl.COLOR_BUFFER_BIT);
            gl.enable(gl.BLEND);
            gl.enable(gl.CULL_FACE);
            use(cloud);
            gl.bindVertexArray(mesh.vao);
            const [x,y,z] = camera.eye;
            const atHome = x===0 && y===0 && Math.fround(z)===Math.fround(scene.home_z);
            for (const slice of (atHome ? homeProfile : profiles[tier])) {
                gl.blendFunc(gl.ONE,slice[2]?gl.ONE_MINUS_SRC_ALPHA:gl.ONE);
                gl.uniform3fv(cloud.u.slice,slice);
                gl.drawElements(gl.TRIANGLES,mesh.count,gl.UNSIGNED_SHORT,0);
            }
            gl.disable(gl.CULL_FACE);
            gl.bindFramebuffer(gl.FRAMEBUFFER,targets[1].fb);
            gl.clear(gl.COLOR_BUFFER_BIT);
            gl.blendFunc(gl.ONE,gl.ONE);
            use(stars);
            for (const batch of geometry) {
                if (!batch.count) continue;
                gl.uniform1i(stars.u.sprite,Number(batch.sprite));
                gl.bindVertexArray(batch.vao);
                gl.drawArraysInstanced(gl.TRIANGLE_STRIP,0,4,batch.count);
            }
        }
        if (flight) drawWarp(flight,camera.viewport);
        gl.disable(gl.BLEND);
        gl.bindFramebuffer(gl.FRAMEBUFFER,null);
        gl.bindVertexArray(null);
        use(resolve);
        gl.uniform4f(resolve.u.flight,sceneAlpha,flight?.visibility ?? 0,flight?.intensity ?? 0,flight?.feather ?? 0);
        if (galleryMode) {
            gl.uniform4f(resolve.u.warpOptical,flight?.radialBlur ?? 0,flight?.chromatic ?? 0,
                         flight?.flashPulse ?? 0,flight?.lumaCut ?? 0);
            if (flight) gl.uniform4fv(resolve.u.warpTint,flight.tint);
        }
        gl.drawArrays(gl.TRIANGLES,0,3);
    }
    return {resize,draw};
}

const dot = (a,b) => a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
const mix = (a,b,t) => a+(b-a)*t;
const clamp = (v,min,max) => Math.max(min,Math.min(max,v));
function basis({yaw,pitch,roll}) {
    const sy = Math.sin(yaw), cy = Math.cos(yaw), sp = Math.sin(pitch), cp = Math.cos(pitch);
    const horizontal = [cy,0,sy], vertical = [-sy*sp,cp,cy*sp];
    const c = Math.cos(roll), s = Math.sin(roll);
    return {
        forward:[sy*cp,sp,-cy*cp],
        right:horizontal.map((v,i) => c*v-s*vertical[i]),
        up:vertical.map((v,i) => c*v+s*horizontal[i])
    };
}

function insideBounds(scene, camera) {
    const {eye,viewport,lens} = camera;
    const lo = scene.bounds_min, hi = scene.bounds_max;
    const nearRadius = 0.05*Math.sqrt(1+(1+viewport**2)/lens**2);
    if (eye[2]<=scene.geometry_ranges.main_depth.max+0.002+nearRadius) return false;
    const {right,up,forward} = basis(camera);
    const margin = 0.02*Math.min(1,scene.aspect);
    for (const x of [-viewport,viewport]) for (const y of [-1,1]) {
        const ray = forward.map((v,i) => v+(x*right[i]+y*up[i])/lens);
        if (ray[2]>=0) return false;
        for (const z of [lo[2],Math.min(hi[2],eye[2])]) {
            const distance = (z-eye[2])/ray[2];
            const taper = (scene.home_z-z)/(scene.home_z-lo[2]);
            for (let i=0; i<2; i++) {
                const hit = eye[i]+distance*ray[i];
                if (hit<=lo[i]*taper+margin || hit>=hi[i]*taper-margin) return false;
            }
        }
    }
    return true;
}

function tourAt(scene,t) {
    const frames = scene.tour_poses;
    let i = 1;
    while (i<frames.length-1 && t>frames[i][0]) i++;
    const a = frames[i-1], b = frames[i] || a;
    const blend = clamp((t-a[0])/(b[0]-a[0] || 1),0,1);
    const p = a.map((v,j) => mix(v,b[j],blend));
    const eye = p.slice(1,4), dir = p.slice(4,7).map((v,j) => v-eye[j]);
    const yaw = Math.atan2(dir[0],-dir[2]), pitch = Math.atan2(dir[1],Math.hypot(dir[0],dir[2]));
    const {right,up} = basis({yaw,pitch,roll:0});
    const worldUp = p.slice(8,11);
    return {eye,yaw,pitch,roll:Math.atan2(dot(worldUp,right),dot(worldUp,up)),fov:p[7],frameAspect:scene.tour_aspect};
}

function report(error) {
    canvas.hidden = true;
    $("hud").hidden = true;
    $("toggle").hidden = true;
    $("notice").hidden = false;
    $("notice").textContent = location.protocol==="file:" ?
        "请使用本地 HTTP 预览入口打开此页面。" : "三维预览暂不可用 · "+error.message;
}

async function discoverGallery() {
    const response = await fetch("gallery.json");
    if (response.status === 404) return null;
    if (!response.ok) throw Error("读取失败：gallery.json");
    const gallery = await response.json();
    if (gallery.version !== 1 || !Array.isArray(gallery.targets) || !gallery.targets.length ||
        gallery.targets.some(target => !target || typeof target.id !== "string" ||
            typeof target.name !== "string" || typeof target.path !== "string")) {
        throw Error("画廊目录格式无效");
    }
    return gallery;
}

const chargeSeconds = 0.85, sprintSeconds = 1.65, brakeSeconds = 0.95, sprintFov = 78;
const revealAt = 0.45, revealSeconds = sprintSeconds - revealAt, revealAlpha = 0.85;
function smooth(start,end,value) {
    const t = clamp((value-start)/(end-start),0,1);
    return t*t*(3-2*t);
}

function poseBetween(a,b,t) {
    const angle = (x,y) => x + t*Math.atan2(Math.sin(y-x),Math.cos(y-x));
    return {
        eye:a.eye.map((value,i) => mix(value,b.eye[i],t)),
        yaw:angle(a.yaw,b.yaw),pitch:angle(a.pitch,b.pitch),roll:angle(a.roll,b.roll),
        fov:mix(a.fov,b.fov,t),frameAspect:mix(a.frameAspect,b.frameAspect,t)
    };
}

async function start() {
    const gl = canvas.getContext("webgl2",{alpha:false,antialias:false,depth:false,stencil:false});
    if (!gl) throw Error("此浏览器未启用 WebGL2");
    const gallery = await discoverGallery();
    if (gallery) {
        // Prepare the sampling surface before any target's bitmap is decoded.
        paletteContext = new OffscreenCanvas(paletteSize,paletteSize).getContext("2d",{alpha:false,willReadFrequently:true});
        paletteContext.globalCompositeOperation = "copy";
        paletteContext.fillRect(0,0,paletteSize,paletteSize);
        paletteContext.getImageData(0,0,paletteSize,paletteSize);
    }
    const targets = new Map(gallery?.targets.map(target => [target.id,target]));
    const requested = new URLSearchParams(location.search).get("target");
    const initial = targets.get(requested) ?? targets.get(gallery?.default) ?? gallery?.targets[0];
    let active = await loadTarget(gl,await fetchTarget(initial));
    let scene = active.scene;
    const gpu = renderer(gl,Boolean(gallery));
    const home = (z=scene.home_z) => ({eye:[0,0,z],yaw:0,pitch:0,roll:0,fov:scene.fov_y_deg,frameAspect:scene.aspect});
    let camera = home(), viewport = gpu.resize(), auto = scene.tour_poses.length>0;
    let elapsed = 0, previous = null, pending = 0, noticeTimer;
    let warp = null, preferTour = true;
    const keys = new Set(), pointers = new Map();
    const destinationBar = $("destinations"), buttons = new Map();
    if (gallery) {
        for (const target of targets.values()) {
            const button = document.createElement("button");
            button.type = "button";
            button.textContent = target.name;
            const accent = targetAccent(target);
            if (accent) {
                const rgb = accent.map(channel => Math.round(255*channel));
                button.style.setProperty("--target-accent",`rgb(${rgb.join(" ")})`);
            }
            button.onclick = () => requestWarp(target.id);
            buttons.set(target.id,button);
            destinationBar.append(button);
        }
        destinationBar.hidden = false;
        window.addEventListener("message",event => {
            if (event.data?.type === "warpTo") requestWarp(event.data.target);
        });
    }
    function updateHUD() {
        const name = active.target?.name ?? scene.sample_name;
        document.title = name+" · 深空漫游";
        $("name").textContent = name;
        $("tour").disabled = !scene.tour_poses.length;
        for (const [id,button] of buttons) button.setAttribute("aria-current",String(id===active.target.id));
    }
    function fit(pose) {
        pose.viewport = viewport;
        pose.lens = Math.max(1,viewport/pose.frameAspect)/Math.tan(rad*pose.fov/2);
        return pose;
    }
    function safe() { return !$("safe").checked || insideBounds(scene,camera); }
    function advance(delta, apply) {
        if (!delta) return;
        apply(delta);
        if (safe()) return;
        let low=0, high=1;
        for (let i=0; i<10; i++) {
            const mid=(low+high)/2;
            apply(delta*mid);
            if (safe()) low=mid;
            else high=mid;
        }
        apply(delta*low);
    }
    function move(forward,side,vertical,distance) {
        const axes = basis(camera);
        const horizontal = [Math.cos(camera.yaw),0,Math.sin(camera.yaw)];
        const delta = axes.forward.map((v,i) => v*forward+horizontal[i]*side+(i===1?vertical:0));
        const length = Math.hypot(...delta);
        if (!length) return;
        for (const i of [2,0,1]) {
            const start = camera.eye[i];
            advance(distance*delta[i]/length,d => { camera.eye[i]=start+d; });
        }
    }
    function rotate(dx,dy) {
        const {yaw,pitch} = camera;
        const turn = dx*0.16*rad;
        advance($("safe").checked?clamp(turn,-Math.PI/2,Math.PI/2):turn,d => { camera.yaw=yaw+d; });
        advance(clamp(pitch-dy*0.16*rad,-85*rad,85*rad)-pitch,d => { camera.pitch=pitch+d; });
    }
    function wake() {
        if (!pending && !document.hidden) pending=requestAnimationFrame(frame);
    }
    function warpPhase(flight, phase) {
        flight.phase = phase;
        flight.time = 0;
        document.body.dataset.warp = phase;
    }
    function finishWarp() {
        warp = null;
        delete document.body.dataset.warp;
        destinationBar.removeAttribute("aria-busy");
        for (const button of buttons.values()) button.removeAttribute("aria-disabled");
    }
    function requestWarp(id) {
        const target = typeof id === "string" && targets.get(id);
        if (!target || target === active.target || warp) return;
        const focused = destinationBar.contains(document.activeElement);
        const from = camera;
        const away = {...home(Math.max(0.28,scene.home_z*0.22)), fov:sprintFov};
        const flight = {from,away,focused,sourceTint:active.tint,tint:active.tint,
                        time:0,distance:0,intensity:0,visibility:0,sceneAlpha:1,fov:from.fov};
        warp = flight;
        clearInput();
        clearTimeout(noticeTimer);
        $("notice").hidden = true;
        destinationBar.setAttribute("aria-busy","true");
        for (const button of buttons.values()) button.setAttribute("aria-disabled","true");
        warpPhase(flight,"charge");
        fetchTarget(target).then(assets => { flight.assets = assets; })
                           .catch(error => { flight.error = error; });
        wake();
    }
    function arrive(flight) {
        const old = active;
        active = flight.ready;
        scene = active.scene;
        old.destroy();
        elapsed = 0;
        auto = preferTour && scene.tour_poses.length > 0;
        const first = auto ? fit(tourAt(scene,0)) : null;
        flight.end = first && (!$("safe").checked || insideBounds(scene,first)) ? first : fit(home());
        flight.reveal = {...home(scene.home_z*11.5),fov:62};
        flight.approach = {...flight.reveal,eye:[0,0,scene.home_z*5.2]};
        flight.revealStart = flight.time;
        updateHUD();
        updateMode();
    }
    function warpFrame(dt) {
        dt = Math.min(dt,0.05);
        const flight = warp;
        flight.time += dt;
        if (flight.error && flight.phase !== "recover") {
            flight.approach = flight.pose ?? flight.from;
            flight.end = flight.from;
            flight.resumeAlpha = flight.sceneAlpha;
            flight.resumeIntensity = flight.intensity;
            flight.resumeVisibility = flight.visibility;
            flight.resumeFeather = flight.feather ?? 0;
            flight.resumeBlur = flight.radialBlur ?? 0;
            flight.resumeLumaCut = flight.lumaCut ?? 0;
            flight.resumeTint = flight.tint;
            warpPhase(flight,"recover");
            $("notice").textContent = "目标暂未载入 · 请重试";
            $("notice").hidden = false;
            noticeTimer = setTimeout(() => { $("notice").hidden = true; },5200);
        }
        if (flight.phase === "charge" && flight.time >= chargeSeconds) warpPhase(flight,"sprint");
        if (flight.phase === "sprint" && flight.reveal && flight.time >= flight.revealStart + revealSeconds) {
            warpPhase(flight,"brake");
        }
        if (flight.phase === "charge") {
            const t = clamp(flight.time/chargeSeconds,0,1);
            flight.pose = poseBetween(flight.from,flight.away,t**2.2);
            flight.pose.fov = mix(flight.from.fov,sprintFov,smooth(0.12,1,t));
            const shake = Math.sin(Math.PI*t)*t*0.011;
            flight.pose.yaw += shake*(Math.sin(t*95) + 0.5*Math.cos(t*157));
            flight.pose.pitch += shake*(Math.cos(t*113) + 0.5*Math.sin(t*179));
            flight.sceneAlpha = 1-smooth(0.64,1,t);
            flight.feather = smooth(0.18,0.92,t);
            flight.intensity = 0.45*smooth(0.10,1,t);
            flight.visibility = flight.intensity*smooth(0.38,1,t);
            flight.radialBlur = smooth(0.22,1,t)**1.35;
            flight.chromatic = 0.85*flight.radialBlur;
            flight.flashPulse = 0.44*smooth(0.68,1,t);
            flight.lumaCut = 0.55*smooth(0.25,0.95,t);
        } else if (flight.phase === "sprint") {
            if (flight.assets) {
                // Decoding and GPU uploads begin after the charge has finished.
                const assets = flight.assets;
                flight.assets = null;
                loadTarget(gl,assets).then(state => { flight.ready = state; })
                                     .catch(error => { flight.error = error; });
            }
            if (flight.ready && !flight.reveal && flight.time >= revealAt) arrive(flight);
            const arrival = flight.reveal ? smooth(0,revealSeconds,flight.time-flight.revealStart) : 0;
            const blend = smooth(0,0.80,arrival);
            const shift = smooth(0,0.28,flight.time)*(1-blend);
            const tint = flight.sourceTint.map((value,i) => mix(value,active.tint[i],blend));
            tint[0] *= 1-0.13*shift;
            tint[1] *= 1-0.04*shift;
            tint[2] = mix(tint[2],1,0.16*shift);
            flight.tint = tint;
            flight.pose = flight.reveal ? poseBetween(flight.reveal,flight.approach,arrival) : flight.away;
            flight.sceneAlpha = revealAlpha*arrival;
            flight.feather = 1;
            flight.intensity = flight.visibility = mix(0.45,1,smooth(0,0.27,flight.time));
            flight.radialBlur = 0.72*arrival;
            flight.chromatic = 0.65*arrival;
            flight.flashPulse = 0.44*(1-smooth(0,0.28,flight.time));
            flight.lumaCut = flight.reveal ? 1 : 0;
        } else {
            const t = clamp(flight.time/brakeSeconds,0,1);
            const recovering = flight.phase === "recover";
            flight.tint = recovering
                ? flight.resumeTint.map((value,i) => mix(value,active.tint[i],smooth(0,1,t)))
                : active.tint;
            flight.pose = poseBetween(flight.approach,flight.end,smooth(0,recovering?1:0.95,t));
            flight.pose.fov = mix(flight.approach.fov,flight.end.fov,smooth(0,0.74,t));
            flight.sceneAlpha = mix(recovering?flight.resumeAlpha:revealAlpha,1,smooth(0.04,0.89,t));
            // Keep edge-clamped sky offscreen until the approach nearly fills the view.
            flight.feather = (recovering?flight.resumeFeather:1)*(1-smooth(recovering?0:0.73,0.98,t));
            flight.intensity = (recovering?flight.resumeIntensity:1)*(1-smooth(0,0.74,t));
            flight.visibility = (recovering?flight.resumeVisibility:1)*(1-smooth(0.09,0.80,t));
            flight.radialBlur = (recovering?flight.resumeBlur:0.78)*(1-smooth(0,0.62,t));
            flight.chromatic = 0.75*flight.radialBlur;
            flight.flashPulse = !recovering && t<0.30 ? 0.16*Math.sin(Math.PI*t/0.30) : 0;
            flight.lumaCut = (recovering?flight.resumeLumaCut:1)*(1-smooth(0.18,0.88,t));
            if (t===1) {
                camera = fit(flight.end);
                finishWarp();
                if (flight.focused && document.activeElement === document.body) {
                    buttons.get(active.target.id).focus({preventScroll:true});
                }
                return null;
            }
        }
        if (flight.phase === "sprint") flight.fov = sprintFov;
        else if (flight.phase === "brake") {
            flight.fov = mix(sprintFov,flight.end.fov,smooth(0,0.74*brakeSeconds,flight.time));
        } else flight.fov = flight.pose.fov;
        flight.distance = (flight.distance + dt*(0.65+33*flight.intensity**1.5)) % corridorLength;
        return flight;
    }
    function frame(now) {
        pending=0;
        if (gl.isContextLost()) return;
        try {
            viewport=gpu.resize();
            fit(camera);
            const dt=previous===null ? 0 : Math.max(0,(now-previous)/1000);
            previous=now;
            if (warp) {
                const flight = warpFrame(dt);
                gpu.draw(active,flight?fit(flight.pose):camera,flight);
                if (warp || auto) wake();
                else previous=null;
                return;
            }
            if (!safe()) camera=fit(home());
            if (auto) {
                elapsed=(elapsed+dt)%scene.tour_duration_sec;
                const requested=fit(tourAt(scene,elapsed/scene.tour_duration_sec));
                // Some cinematic paths pass through the foreground. Stop at the
                // last covered view while safety is enabled, including on resize.
                if (!$("safe").checked || insideBounds(scene,requested)) camera=requested;
            } else if (keys.size) {
                move(keys.has("KeyW")-keys.has("KeyS"),keys.has("KeyD")-keys.has("KeyA"),
                     keys.has("KeyQ")-keys.has("KeyE"),0.65*Math.min(dt,0.08)*(keys.has("Shift")?3:1));
            }
            gpu.draw(active,camera,null);
            if (auto || keys.size) wake();
            else previous=null;
        } catch (error) { report(error); }
    }
    function updateMode() {
        $("tour").setAttribute("aria-pressed",String(auto));
        $("free").setAttribute("aria-pressed",String(!auto));
    }
    function mode(value) {
        preferTour=value;
        auto=value && scene.tour_poses.length>0;
        updateMode();
        wake();
    }
    function reset() {
        keys.clear();
        camera=fit(home());
        mode(false);
    }
    $("tour").onclick=() => { if (!warp) { keys.clear(); elapsed=0; previous=null; mode(true); canvas.focus(); } };
    $("free").onclick=() => { if (!warp) { mode(false); canvas.focus(); } };
    $("reset").onclick=() => { if (!warp) { reset(); canvas.focus(); } };
    $("safe").onchange=() => { if (!warp) { if (!safe()) camera=fit(home()); wake(); canvas.focus(); } };
    $("toggle").onclick=() => {
        const hud=$("hud");
        hud.hidden=!hud.hidden;
        $("toggle").textContent=hud.hidden?"显示控制":"隐藏控制";
        $("toggle").setAttribute("aria-expanded",String(!hud.hidden));
        canvas.focus();
    };
    window.addEventListener("keydown",e => {
        if (warp || e.ctrlKey || e.metaKey || e.altKey || e.code==="Tab") return;
        if (e.target.closest("button,input") && ["Space","Enter"].includes(e.code)) return;
        mode(false);
        const key=e.code.startsWith("Shift")?"Shift":e.code;
        if (key==="KeyR") reset();
        if (["KeyW","KeyA","KeyS","KeyD","KeyQ","KeyE","Shift"].includes(key)) {
            keys.add(key);
            e.preventDefault();
        }
    });
    window.addEventListener("keyup",e => keys.delete(e.code.startsWith("Shift")?"Shift":e.code));
    function clearInput() { keys.clear(); pointers.clear(); previous=null; }
    window.addEventListener("blur",clearInput);
    document.addEventListener("visibilitychange",() => {
        clearInput();
        if (document.hidden) { cancelAnimationFrame(pending); pending=0; }
        else wake();
    });
    canvas.addEventListener("pointerdown",e => {
        if (warp) return;
        mode(false);
        canvas.focus();
        canvas.setPointerCapture(e.pointerId);
        pointers.set(e.pointerId,[e.clientX,e.clientY]);
    });
    function spread() {
        const [a,b]=pointers.values();
        return Math.hypot(b[0]-a[0],b[1]-a[1]);
    }
    canvas.addEventListener("pointermove",e => {
        const last=pointers.get(e.pointerId);
        if (!last) return;
        const before=pointers.size===2?spread():0;
        pointers.set(e.pointerId,[e.clientX,e.clientY]);
        if (pointers.size===1) rotate(e.clientX-last[0],e.clientY-last[1]);
        else if (pointers.size===2) move(1,0,0,(spread()-before)*0.006);
        wake();
    });
    for (const event of ["pointerup","pointercancel","lostpointercapture"])
        canvas.addEventListener(event,e => pointers.delete(e.pointerId));
    canvas.addEventListener("wheel",e => {
        e.preventDefault();
        if (warp) return;
        mode(false);
        const pixels=e.deltaY*(e.deltaMode===1?16:e.deltaMode===2?canvas.clientHeight:1);
        move(1,0,0,clamp(-pixels*0.0013,-0.4,0.4));
    },{passive:false});
    window.addEventListener("resize",wake);
    fit(camera);
    updateHUD();
    updateMode();
    $("notice").hidden=true;
    wake();
}
canvas.addEventListener("webglcontextlost",event => {
    event.preventDefault();
    report(Error("图形上下文已中断，正在等待恢复"));
});
canvas.addEventListener("webglcontextrestored",() => location.reload());
start().catch(report);
