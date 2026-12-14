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
uniform sampler2D cloudImage, starImage;
uniform float opticalScale;
uniform float closeup_sharpen, zoom_factor;
uniform vec4 grade;
in vec2 ndc;
out vec4 color;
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
    color = vec4(sharpScene(ivec2(gl_FragCoord.xy)),1);
}
`;

// Approximate the desktop Gaussian with a separable 1:3:3:1 kernel over
// prefiltered mip levels. The sample count stays fixed as resolution grows.
const dofFS = `
uniform sampler2D gradedImage;
uniform vec2 focusUV;
uniform float dofStrength;
out vec4 color;
vec3 blurRow(vec2 uv, float stepX, float lod) {
    vec2 dx = vec2(stepX,0.0);
    return (textureLod(gradedImage,uv-1.5*dx,lod).rgb
        + 3.0*textureLod(gradedImage,uv-0.5*dx,lod).rgb
        + 3.0*textureLod(gradedImage,uv+0.5*dx,lod).rgb
        + textureLod(gradedImage,uv+1.5*dx,lod).rgb) * 0.125;
}
void main() {
    vec2 size = vec2(textureSize(gradedImage,0));
    float edge = min(size.x,size.y);
    vec2 uv = gl_FragCoord.xy/size;
    float radius = length(gl_FragCoord.xy-focusUV*size)/edge;
    float blend = dofStrength*smoothstep(0.16,0.66,radius);
    vec3 sharp = texelFetch(gradedImage,ivec2(gl_FragCoord.xy),0).rgb;
    if (blend == 0.0) { color = vec4(sharp,1.0); return; }
    float sigma = max(0.1,0.006*edge*dofStrength);
    float lod = max(0.0,log2(sigma));
    vec2 dy = vec2(0.0,sigma/size.y);
    float dx = sigma/size.x;
    vec3 blurred = (blurRow(uv-1.5*dy,dx,lod) + 3.0*blurRow(uv-0.5*dy,dx,lod)
                  + 3.0*blurRow(uv+0.5*dy,dx,lod) + blurRow(uv+1.5*dy,dx,lod))*0.125;
    color = vec4(mix(sharp,blurred,blend),1.0);
}
`;

const skyCameraGLSL = `
uniform mat3 skyAxes;
uniform vec2 skyLens;
vec3 skyRay(vec2 screen) {
    return normalize(skyAxes * vec3(screen/skyLens,1));
}
`;
const skyVS = skyCameraGLSL + `
layout(location=0) in vec3 skyPosition;
uniform vec2 shift;
vec4 projectSky() {
    vec3 view = skyPosition * skyAxes;
    return vec4(view.xy*skyLens + shift*view.z, 0.0, view.z);
}
`;
const milkyWayFS = skyCameraGLSL + `
uniform sampler2D milkyWay;
uniform float bandStrength;
in vec2 ndc;
out vec4 color;
void main() {
    vec3 ray = skyRay(ndc);
    const float pi = 3.141592653589793;
    float ra = atan(ray.y, ray.x)/(2.0*pi);
    float dec = asin(clamp(ray.z,-1.0,1.0))/pi;
    color = vec4(vec3(0.006,0.008,0.012) + bandStrength*texture(milkyWay,vec2(ra,0.5-dec)).rgb, 1.0);
}
`;
const skyStarsVS = skyVS + `
layout(location=1) in float magnitude;
layout(location=2) in vec3 rgb;
uniform float pixelRatio;
out vec3 starColor;
out float brightness, coreSize;
void main() {
    gl_Position = projectSky();
    float flux = pow(10.0,-0.4*(magnitude-1.0));
    gl_PointSize = pixelRatio * (3.5 + 6.0*pow(flux,0.25));
    brightness = min(1.25,0.72*pow(flux,0.25));
    coreSize = 1.30 + 0.38*pow(flux,0.17);
    starColor = rgb;
}
`;
const skyStarsFS = `
in vec3 starColor;
in float brightness, coreSize;
out vec4 color;
void main() {
    vec2 p = 2.0*gl_PointCoord-1.0;
    float r = dot(p,p);
    float star = (exp(-10.0*coreSize*r) + .22*exp(-4.5*r)) * (1.0-smoothstep(.63,1.0,r));
    color = vec4(starColor * brightness * star,1);
}
`;
const skyLinesVS = skyVS + `
void main() { gl_Position = projectSky(); }
`;
const skyLinesFS = `
uniform vec4 tint;
out vec4 color;
void main() { color = tint; }
`;
const skyArcVS = skyCameraGLSL + `
layout(location=0) in vec3 startDir;
layout(location=1) in vec3 endDir;
layout(location=2) in vec2 routeRange;
uniform vec2 screenSize;
uniform float arcDraw;
out vec2 dashPosition;
flat out float dashLength, routePosition;
void main() {
    gl_Position = vec4(2,2,0,1);
    if (arcDraw <= routeRange.x) return;
    float reveal = min(1.0,(arcDraw-routeRange.x)/(routeRange.y-routeRange.x));
    vec3 a = startDir * skyAxes;
    vec3 b = mix(startDir,endDir,reveal) * skyAxes;
    const float nearZ = .05;
    if (max(a.z,b.z) <= nearZ) return;
    // Clip in camera space before dividing by depth, including dashes crossing the horizon.
    if (a.z < nearZ) a = mix(a,b,(nearZ-a.z)/(b.z-a.z));
    if (b.z < nearZ) b = mix(b,a,(nearZ-b.z)/(a.z-b.z));
    vec2 scale = .5*screenSize*skyLens;
    vec2 start = a.xy/a.z*scale;
    vec2 delta = b.xy/b.z*scale-start;
    dashLength = length(delta);
    if (dashLength < .01) return;
    vec2 along = delta/dashLength;
    vec2 across = vec2(-along.y,along.x);
    // Extend the quad around the two-pixel stroke for rounded caps and feathering.
    vec2 corner = vec2(gl_VertexID & 1,gl_VertexID >> 1);
    dashPosition = vec2(mix(-2.0,dashLength+2.0,corner.x),mix(-2.0,2.0,corner.y));
    routePosition = mix(routeRange.x,routeRange.y,.5*reveal);
    gl_Position = vec4(2.0*(start + along*dashPosition.x + across*dashPosition.y)/screenSize,0,1);
}
`;
const skyArcFS = `
uniform float arcAlpha, arcPulse;
in vec2 dashPosition;
flat in float dashLength, routePosition;
out vec4 color;
void main() {
    vec2 edge = vec2(dashPosition.x-clamp(dashPosition.x,0.0,dashLength),dashPosition.y);
    float distance = length(edge);
    float coverage = 1.0-smoothstep(.65,1.55,distance);
    float pulse = 1.0-smoothstep(.015,.09,abs(routePosition-arcPulse));
    vec3 tint = mix(vec3(148,224,245)/255.0,vec3(1.0,.93,.78),.76*pulse);
    color = vec4(tint,arcAlpha*mix(.68,.76,pulse)*coverage);
}
`;
const skyMarkerVS = skyVS + `
uniform float pixelRatio;
uniform ivec2 endpoints;
flat out float endpoint;
void main() {
    gl_Position = projectSky();
    endpoint = float(gl_VertexID == endpoints.x || gl_VertexID == endpoints.y);
    gl_PointSize = mix(19.0,31.0,endpoint)*pixelRatio;
}
`;
const skyMarkerFS = `
uniform float markerAlpha, haloAlpha;
flat in float endpoint;
out vec4 color;
void main() {
    vec2 p = abs(2.0*gl_PointCoord-1.0);
    float outer = abs(length(p)-.69);
    p *= mix(1.0,31.0/19.0,endpoint);
    float diamond = p.x+p.y;
    float ring = 1.0-smoothstep(.045,.14,abs(diamond-.34));
    float glow = exp(-6.0*dot(p,p))*(1.0-smoothstep(.5,1.0,diamond));
    float halo = .76*(1.0-smoothstep(.025,.09,outer))+.14*(1.0-smoothstep(.05,.24,outer));
    color = vec4(.67,.89,.96,markerAlpha*(.69*ring+.24*glow)+endpoint*haloAlpha*halo);
}
`;
const skyPhotoFS = skyCameraGLSL + `
uniform sampler2D photo;
uniform mat3 anchorAxes;
uniform mat2 skyToImage;
uniform vec2 photoFocal, photoScale;
uniform float skyMix, photoOpacity;
in vec2 ndc;
out vec4 color;
void main() {
    vec3 local = skyRay(ndc) * anchorAxes;
    vec2 plane = skyToImage * (local.xy/max(1e-5,local.z)) * photoFocal;
    vec2 projected = plane * photoScale;
    vec2 samplePos = mix(ndc,projected,skyMix);
    vec3 rgb = texture(photo,samplePos*.5+.5).rgb;
    float luma = dot(rgb,vec3(.2126,.7152,.0722));
    vec2 imagePos = abs(samplePos/photoScale);
    float edge = 1.0-max(imagePos.x,imagePos.y);
    float feather = smoothstep(0.0,.44,edge);
    float brightness = smoothstep(.025,.24,luma);
    float opacity = photoOpacity * float(local.z > 0.0) * feather * mix(.18,1.0,brightness);
    opacity = mix(1.0,opacity,skyMix);
    color = vec4(rgb*opacity,opacity);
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
    const timeout = target ? setTimeout(() => controller.abort(),30_000) : undefined;
    try {
        const manifest = await fetch(new URL("manifest.json",base),{signal:controller.signal});
        const legacy = !target && manifest.status===404;
        if (!legacy && !manifest.ok) throw Error("读取失败：manifest.json");
        const scene = await (legacy ? await get("scene.json") : manifest).json();
        const names = [legacy?"geometry.png":"geometry.webp", "underlay.webp", "foreground.webp",
                       legacy?"foreground_alpha.png":"alpha.webp", legacy?"dust.png":"dust.webp", "sprites.webp"];
        const [starBytes,...blobs] = await Promise.all([
            get("stars.bin").then(response => response.arrayBuffer()),
            ...names.map(file => get(file).then(response => response.blob()))
        ]);
        return {scene,target,starBytes,names,blobs};
    } catch (error) {
        controller.abort();
        throw error;
    } finally {
        clearTimeout(timeout);
    }
}

async function loadTarget(gl, {scene,target,starBytes,names,blobs}) {
    const textures = [], meshes = {}, geometry = [];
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
        return {scene,target,textures,meshes,geometry,ranges,profiles,destroy};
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

async function fetchSky(path) {
    if (path !== "sky") return null;
    const signal = AbortSignal.timeout(20_000);
    const [stars, figures, band] = await Promise.all([
        resource("sky/sky_stars.bin",signal).then(r => r.arrayBuffer()),
        resource("sky/constellations.json",signal).then(r => r.json()),
        resource("sky/milky_way.webp",signal).then(r => r.blob())
    ]);
    return {stars,figures:figures.constellations,band};
}

function celestialRenderer(gl, targets) {
    const milkyWayProg = program(gl,screenVS,milkyWayFS);
    const skyStarsProg = program(gl,skyStarsVS,skyStarsFS);
    const skyLinesProg = program(gl,skyLinesVS,skyLinesFS);
    const skyArcProg = program(gl,skyArcVS,skyArcFS);
    const skyMarkerProg = program(gl,skyMarkerVS,skyMarkerFS);
    const skyPhotoProg = program(gl,screenVS,skyPhotoFS);
    const bandTexture = texture(gl,9,gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_WRAP_S,gl.REPEAT);
    gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA,1,1,0,gl.RGBA,gl.UNSIGNED_BYTE,new Uint8Array(4));
    gl.useProgram(milkyWayProg.handle);
    gl.uniform1i(milkyWayProg.u.milkyWay,9);
    gl.useProgram(skyPhotoProg.handle);
    gl.uniform1i(skyPhotoProg.u.photo,8);

    function mesh() {
        const vao = gl.createVertexArray(), buffer = gl.createBuffer();
        gl.bindVertexArray(vao);
        gl.bindBuffer(gl.ARRAY_BUFFER,buffer);
        gl.enableVertexAttribArray(0);
        return {vao,buffer,count:0};
    }
    const stars = mesh();
    gl.vertexAttribPointer(0,3,gl.FLOAT,false,20,0);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1,1,gl.FLOAT,false,20,12);
    gl.enableVertexAttribArray(2);
    gl.vertexAttribPointer(2,3,gl.UNSIGNED_BYTE,true,20,16);
    function lines() {
        const result = mesh();
        gl.vertexAttribPointer(0,3,gl.FLOAT,false,0,0);
        gl.bindVertexArray(null);
        return result;
    }
    const figures = lines(), markers = lines(), arc = mesh();
    for (const [index,size,offset] of [[0,3,0],[1,3,12],[2,2,24]]) {
        gl.enableVertexAttribArray(index);
        gl.vertexAttribPointer(index,size,gl.FLOAT,false,32,offset);
        gl.vertexAttribDivisor(index,1);
    }
    gl.bindVertexArray(null);
    const markerIndices = new Map(targets.map((target,i) => [target,i]));
    function update(mesh, vertices, stride=3) {
        gl.bindBuffer(gl.ARRAY_BUFFER,mesh.buffer);
        gl.bufferData(gl.ARRAY_BUFFER,vertices,gl.STATIC_DRAW);
        mesh.count = vertices.byteLength/(stride*(vertices.BYTES_PER_ELEMENT ?? 1));
    }
    update(markers,new Float32Array(targets.flatMap(target => target.anchor.dir)));

    async function upload(data) {
        if (!data) return;
        if (!data.stars.byteLength || data.stars.byteLength%20) throw Error("Invalid sky star catalog");
        const vertices = [];
        for (const figure of Object.values(data.figures)) for (const polyline of figure.lines) {
            for (let i=1; i<polyline.length; i++) {
                const segment = greatCircle(skyVector(...polyline[i-1]),skyVector(...polyline[i]));
                const steps = Math.max(1,Math.ceil(segment.angle/rad));
                for (let j=0; j<steps; j++) vertices.push(...segment.at(j/steps),...segment.at((j+1)/steps));
            }
        }
        const bitmap = await createImageBitmap(data.band,{colorSpaceConversion:"none"});
        try {
            gl.activeTexture(gl.TEXTURE0+9);
            gl.bindTexture(gl.TEXTURE_2D,bandTexture);
            gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA,gl.RGBA,gl.UNSIGNED_BYTE,bitmap);
            update(stars,data.stars,20);
            update(figures,new Float32Array(vertices));
        } finally { bitmap.close(); }
    }
    function setArc(path) {
        const vertices = [], count = Math.ceil(path.angle/(1.7*rad));
        const raw = cross(path.at(0),path.at(1)), len = Math.hypot(...raw);
        let arch = len > 1e-6 ? raw.map(v => v/len) : [0,0,1];
        if (arch[2] < 0) arch = arch.map(v => -v);
        const bow = 0.16*Math.sin(Math.min(path.angle,Math.PI*0.85)/2);
        const curve = t => unit(path.at(t).map((v,k) => v + bow*Math.sin(Math.PI*t)*arch[k]));
        for (let i=0; i<count; i++) {
            const start = (i+.14)/count, end = (i+.66)/count;
            vertices.push(...curve(start),...curve(end),start,end);
        }
        update(arc,new Float32Array(vertices),8);
    }
    function use({handle,u}, flight, viewport) {
        gl.useProgram(handle);
        const {right,up,dir,fov} = flight.sky;
        const focal = 1/Math.tan(fov*rad/2);
        gl.uniformMatrix3fv(u.skyAxes,false,[...right,...up,...dir]);
        gl.uniform2f(u.skyLens,focal/viewport,focal);
        if (u.shift) gl.uniform2f(u.shift,0,0);
        if (u.pixelRatio) gl.uniform1f(u.pixelRatio,canvas.height/Math.max(1,canvas.clientHeight));
        return u;
    }
    function draw(flight, camera, scene) {
        gl.bindFramebuffer(gl.FRAMEBUFFER,null);
        gl.bindVertexArray(null);
        gl.disable(gl.BLEND);
        const band = use(milkyWayProg,flight,camera.viewport);
        // Keep the 1024 px dust map subdued when a narrow view magnifies its texels.
        gl.uniform1f(band.bandStrength,mix(.32,.88,smooth(11,48,flight.sky.fov)));
        gl.drawArrays(gl.TRIANGLES,0,3);
        gl.enable(gl.BLEND);
        gl.blendFunc(gl.ONE,gl.ONE);
        use(skyStarsProg,flight,camera.viewport);
        gl.bindVertexArray(stars.vao);
        if (stars.count) gl.drawArrays(gl.POINTS,0,stars.count);
        gl.blendFunc(gl.SRC_ALPHA,gl.ONE_MINUS_SRC_ALPHA);
        if (flight.lines > 0) {
            const u = use(skyLinesProg,flight,camera.viewport);
            gl.uniform4f(u.tint,.604,.831,.910,.28*flight.lines/4);
            gl.bindVertexArray(figures.vao);
            // Average four subpixel samples to keep one-pixel constellation strokes soft.
            for (const x of [-.5,.5]) for (const y of [-.5,.5]) {
                gl.uniform2f(u.shift,x/canvas.width,y/canvas.height);
                gl.drawArrays(gl.LINES,0,figures.count);
            }
        }
        if (flight.photoOpacity > 0 || flight.skyMix < 1) {
            gl.bindVertexArray(null);
            gl.blendFunc(gl.ONE,gl.ONE_MINUS_SRC_ALPHA);
            const u = use(skyPhotoProg,flight,camera.viewport);
            const {east,north,dir,matrix,fov} = flight.photo.anchor;
            gl.uniformMatrix3fv(u.anchorAxes,false,[...east,...north,...dir]);
            gl.uniformMatrix2fv(u.skyToImage,false,matrix);
            gl.uniform2f(u.photoFocal,...fov.map(value => 1/Math.tan(value*rad/2)));
            const lens = camera.lens/scene.home_z;
            gl.uniform2f(u.photoScale,lens*scene.aspect/camera.viewport,lens);
            gl.uniform1f(u.skyMix,flight.skyMix);
            gl.uniform1f(u.photoOpacity,flight.photoOpacity);
            gl.drawArrays(gl.TRIANGLES,0,3);
        }
        if (flight.lines > 0) {
            gl.blendFunc(gl.SRC_ALPHA,gl.ONE_MINUS_SRC_ALPHA);
            const route = use(skyArcProg,flight,camera.viewport);
            gl.uniform2f(route.screenSize,Math.max(1,canvas.clientWidth),Math.max(1,canvas.clientHeight));
            gl.uniform1f(route.arcDraw,flight.arcDraw);
            gl.uniform1f(route.arcAlpha,flight.lines);
            gl.uniform1f(route.arcPulse,flight.progress);
            gl.bindVertexArray(arc.vao);
            gl.drawArraysInstanced(gl.TRIANGLE_STRIP,0,4,arc.count);

            const marker = use(skyMarkerProg,flight,camera.viewport);
            gl.uniform2i(marker.endpoints,markerIndices.get(flight.source),markerIndices.get(flight.target));
            gl.uniform1f(marker.markerAlpha,.62*flight.lines);
            gl.uniform1f(marker.haloAlpha,.86*flight.lines*smooth(18,52,flight.sky.fov));
            gl.bindVertexArray(markers.vao);
            gl.drawArrays(gl.POINTS,0,markers.count);
        }
        gl.disable(gl.BLEND);
    }
    return {upload,setArc,draw};
}

function renderer(gl, celestial) {
    const cloud = program(gl,cloudVS,cloudFS);
    const stars = program(gl,starVS,starFS);
    const resolve = program(gl,screenVS,resolveFS);
    for (const {handle,u} of [cloud,stars,resolve]) {
        gl.useProgram(handle);
        [...sceneSamplers,"cloudImage","starImage"].forEach((name,unit) => {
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
    const smallScreen = matchMedia("(pointer: coarse), (max-width: 700px)");
    const homeProfile = [[0,1,0],[0,1,1]];
    const floating = gl.getExtension("EXT_color_buffer_float");
    const targets = (celestial?[6,7,8]:[6,7]).map(unit => ({
        unit,tex:texture(gl,unit,gl.NEAREST),fb:gl.createFramebuffer()
    }));
    let allocatedWidth = 0, allocatedHeight = 0, opticalScale = 1;
    // Allocate the post-process pass only for scenes using depth of field.
    // Units 0–7 hold the scene, 8–9 hold the gallery transition and sky.
    let dof;
    function dofTarget() {
        if (!dof) {
            dof = {...program(gl,screenVS,dofFS),tex:texture(gl,10,gl.LINEAR),fb:gl.createFramebuffer()};
            gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MIN_FILTER,gl.LINEAR_MIPMAP_LINEAR);
            gl.useProgram(dof.handle);
            gl.uniform1i(dof.u.gradedImage,10);
        }
        gl.activeTexture(gl.TEXTURE0+10);
        gl.bindTexture(gl.TEXTURE_2D,dof.tex);
        if (dof.width!==allocatedWidth || dof.height!==allocatedHeight) {
            gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA8,allocatedWidth,allocatedHeight,0,gl.RGBA,gl.UNSIGNED_BYTE,null);
            gl.bindFramebuffer(gl.FRAMEBUFFER,dof.fb);
            gl.framebufferTexture2D(gl.FRAMEBUFFER,gl.COLOR_ATTACHMENT0,gl.TEXTURE_2D,dof.tex,0);
            if (gl.checkFramebufferStatus(gl.FRAMEBUFFER)!==gl.FRAMEBUFFER_COMPLETE)
                throw Error("无法创建景深缓冲区");
            dof.width = allocatedWidth;
            dof.height = allocatedHeight;
        }
        return dof.fb;
    }
    function allocate(w,h,useFloat) {
        let ok = true;
        for (const {unit,tex,fb} of targets) {
            gl.activeTexture(gl.TEXTURE0+unit);
            gl.bindTexture(gl.TEXTURE_2D,tex);
            const hdr = useFloat && unit !== 8;
            gl.texImage2D(gl.TEXTURE_2D,0,hdr?gl.RGBA16F:gl.RGBA8,w,h,0,gl.RGBA,
                          hdr?gl.HALF_FLOAT:gl.UNSIGNED_BYTE,null);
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
        const tier = smallScreen.matches ? "mobile" : "desktop";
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
        const drawPhoto = !flight || flight.photoOpacity > 0 || flight.skyMix < 1;
        if (drawPhoto) {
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
            gl.disable(gl.BLEND);
            const output = flight ? targets[2].fb : null;
            const strength = scene.post_process.dof_strength ?? 0;
            gl.bindFramebuffer(gl.FRAMEBUFFER,strength > 0 ? dofTarget() : output);
            gl.bindVertexArray(null);
            use(resolve);
            gl.drawArrays(gl.TRIANGLES,0,3);
            if (strength > 0) {
                gl.bindFramebuffer(gl.FRAMEBUFFER,output);
                gl.generateMipmap(gl.TEXTURE_2D);
                gl.useProgram(dof.handle);
                // Project the same z=0 focal point as the desktop preview.
                // The framebuffer's Y axis points up, unlike the image array.
                const [fx,fy] = camera.focus ?? scene.focus_xy ?? [0,0];
                const offset = [fx-x,fy-y,-z], depth = dot(offset,forward);
                const scale = depth > 0.05 ? 0.5*camera.lens/depth : 0;
                gl.uniform2f(dof.u.focusUV,clamp(0.5+scale*dot(offset,right)/camera.viewport,0,1),
                             clamp(0.5+scale*dot(offset,up),0,1));
                gl.uniform1f(dof.u.dofStrength,strength);
                gl.drawArrays(gl.TRIANGLES,0,3);
            }
        }
        if (flight) celestial.draw(flight,camera,scene);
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
    return {eye,yaw,pitch,roll:Math.atan2(dot(worldUp,right),dot(worldUp,up)),fov:p[7],frameAspect:scene.tour_aspect,
            focus:scene.moving_focus ? p.slice(4,6) : scene.focus_xy};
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

const pullbackSeconds = 1.80, arcDrawSeconds = .55, arrivalSeconds = .25, zoomSeconds = 1.80;
const wideFov = 58;
const cross = (a,b) => [a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];
const unit = vector => {
    const length = Math.hypot(...vector);
    return vector.map(value => value/length);
};
function skyVector(ra,dec) {
    const a = ra*rad, d = dec*rad;
    return [Math.cos(a)*Math.cos(d),Math.sin(a)*Math.cos(d),Math.sin(d)];
}
function skyAnchor(target,index) {
    // Assign positions to version 1 galleries published before WCS metadata.
    const ra = target.ra_deg ?? (23.5+137.507764*index)%360;
    const dec = target.dec_deg ?? 25*Math.cos(2*index);
    const dir = skyVector(ra,dec);
    const east = [-Math.sin(ra*rad),Math.cos(ra*rad),0];
    const north = cross(dir,east);
    const [[a,b],[c,d]] = target.sky_to_image ?? [[-1,0],[0,1]];
    const handedness = Math.sign(a*d-b*c);
    const photoUp = unit(east.map((v,i) => handedness*(a*north[i]-b*v)));
    return {dir,east,north,photoUp,matrix:[a,c,b,d],fov:target.fov_deg ?? [16,10]};
}
function greatCircle(from,to) {
    const axis = cross(from,to);
    const sine = Math.hypot(...axis), cosine = clamp(dot(from,to),-1,1);
    // Antipodes admit infinitely many arcs. Choose one deterministically.
    const normal = sine > 1e-12 ? unit(axis) :
        unit(cross(from,Math.abs(from[2]) < .9 ? [0,0,1] : [1,0,0]));
    const angle = Math.atan2(sine,cosine), tangent = cross(normal,from);
    return {
        angle,
        at(t) {
            if (t <= 0) return from;
            if (t >= 1) return to;
            return from.map((v,i) => v*Math.cos(t*angle)+tangent[i]*Math.sin(t*angle));
        },
        transport(vector,t) {
            const c = Math.cos(t*angle), s = Math.sin(t*angle);
            const skew = cross(normal,vector), axial = dot(normal,vector);
            return vector.map((v,i) => c*v+s*skew[i]+(1-c)*axial*normal[i]);
        }
    };
}
function rollBetween(dir,from,to,t) {
    const angle = Math.atan2(dot(dir,cross(from,to)),dot(from,to))*t;
    const side = cross(dir,from);
    return from.map((v,i) => Math.cos(angle)*v+Math.sin(angle)*side[i]);
}
function skyPose(dir,up,fov) {
    return {dir,up,right:cross(dir,up),fov};
}
function skyTrack(path,upA,upB) {
    const end = path.at(1);
    const transported = path.transport(upA,1);
    const correction = Math.atan2(dot(end,cross(transported,upB)),dot(transported,upB));
    return (t,fov) => {
        const dir = path.at(t), up = path.transport(upA,t), right = cross(dir,up);
        const angle = correction*t;
        return skyPose(dir,up.map((v,i) => v*Math.cos(angle)+right[i]*Math.sin(angle)),fov);
    };
}
function smooth(start,end,value) {
    const t = clamp((value-start)/(end-start),0,1);
    return t*t*(3-2*t);
}
function zoomFov(from,to,t) {
    return Math.exp(mix(Math.log(from),Math.log(to),smooth(0,1,t)));
}

function poseBetween(a,b,t) {
    const angle = (x,y) => x + t*Math.atan2(Math.sin(y-x),Math.cos(y-x));
    return {
        eye:a.eye.map((value,i) => mix(value,b.eye[i],t)),
        focus:a.focus?.map((value,i) => mix(value,b.focus[i],t)),
        yaw:angle(a.yaw,b.yaw),pitch:angle(a.pitch,b.pitch),roll:angle(a.roll,b.roll),
        fov:mix(a.fov,b.fov,t),frameAspect:mix(a.frameAspect,b.frameAspect,t)
    };
}

async function start() {
    const gl = canvas.getContext("webgl2",{alpha:false,antialias:false,depth:false,stencil:false});
    if (!gl) throw Error("此浏览器未启用 WebGL2");
    const gallery = await discoverGallery();
    const targets = new Map(gallery?.targets.map((target,i) => [target.id,{...target,anchor:skyAnchor(target,i)}]));
    const skyAssets = fetchSky(gallery?.sky).catch(() => null);
    const requested = new URLSearchParams(location.search).get("target");
    const initial = targets.get(requested) ?? targets.get(gallery?.default) ?? targets.values().next().value;
    let active = await loadTarget(gl,await fetchTarget(initial));
    let scene = active.scene;
    const celestial = gallery && celestialRenderer(gl,[...targets.values()]);
    const gpu = renderer(gl,celestial);
    if (celestial) skyAssets.then(celestial.upload).catch(error => console.warn("天空背景载入失败",error));
    const home = () => ({eye:[0,0,scene.home_z],yaw:0,pitch:0,roll:0,fov:scene.fov_y_deg,
                         frameAspect:scene.aspect,focus:scene.focus_xy});
    let camera = home(), viewport = gpu.resize(), auto = scene.tour_poses.length>0;
    let elapsed = 0, previous = null, pending = 0, noticeTimer;
    let warp = null, preferTour = true;
    const keys = new Set(), pointers = new Map();
    const destinationBar = $("destinations"), buttons = new Map(), caption = $("sky-caption");
    const captionSource = document.createElement("span"), captionTarget = document.createElement("span");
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
        document.title = name+" · DeepSkyCraft";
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
    function warpPhase(flight, phase, time=0) {
        flight.phase = phase;
        flight.time = time;
        document.body.dataset.warp = phase;
    }
    function finishWarp() {
        warp = null;
        delete document.body.dataset.warp;
        caption.hidden = true;
        caption.textContent = "";
        destinationBar.removeAttribute("aria-busy");
        for (const button of buttons.values()) button.removeAttribute("aria-disabled");
    }
    function requestWarp(id) {
        const target = typeof id === "string" && targets.get(id);
        if (!target || target === active.target || warp) return;
        const from = camera, source = active.target;
        const a = source.anchor, b = target.anchor;
        const path = greatCircle(a.dir,b.dir);
        const flight = {
            from,source,target,track:skyTrack(path,a.north,b.north),
            slewDuration:clamp(2.1+(path.angle/rad/55)*1.1,2.3,3.6),arcDraw:0,
            focused:destinationBar.contains(document.activeElement),progress:0,photo:source
        };
        warp = flight;
        celestial.setArc(path);
        captionSource.textContent = captionTitle(source);
        captionTarget.textContent = captionTitle(target);
        caption.append(captionSource,captionTarget);
        clearInput();
        clearTimeout(noticeTimer);
        $("notice").hidden = true;
        destinationBar.setAttribute("aria-busy","true");
        for (const button of buttons.values()) button.setAttribute("aria-disabled","true");
        warpPhase(flight,"pullback");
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
        flight.photo = flight.target;
        updateHUD();
        updateMode();
        warpPhase(flight,"zoomin");
    }
    function captionTitle(target) {
        return target.coords_label ? target.name+" · "+target.coords_label : target.name;
    }
    function label(opacity,blend=0) {
        caption.hidden = opacity <= 0;
        if (caption.hidden) return;
        caption.style.opacity = opacity;
        captionSource.hidden = blend === 1;
        captionTarget.hidden = blend === 0;
        captionSource.style.opacity = 1-blend;
        captionTarget.style.opacity = blend;
        // Offset the two captions while both are visible so the letterforms stay distinct.
        captionSource.style.translate = `0 ${-1.5*blend}em`;
        captionTarget.style.translate = `0 ${1.5*(1-blend)}em`;
    }
    function photoSkyFov(target,pose) {
        const lensRatio = fit({...pose}).lens/scene.home_z;
        return 2*Math.atan(Math.tan(target.anchor.fov[1]*rad/2)/lensRatio)/rad;
    }
    function startRecovery(flight) {
        const a = flight.source.anchor;
        const last = flight.sky ?? skyPose(a.dir,a.photoUp,photoSkyFov(flight.source,flight.from));
        flight.recovery = {
            track:skyTrack(greatCircle(last.dir,a.dir),last.up,a.photoUp),
            fov:last.fov, lines:flight.lines ?? 0, skyMix:flight.skyMix ?? 0,
            photoOpacity:flight.photoOpacity ?? 1, pose:flight.pose ?? flight.from
        };
        warpPhase(flight,"recover");
        $("notice").textContent = "目标暂未载入 · 请重试";
        $("notice").hidden = false;
        noticeTimer = setTimeout(() => { $("notice").hidden = true; },5200);
    }
    function settle(flight,pose) {
        camera = fit(pose);
        finishWarp();
        if (flight.focused && document.activeElement === document.body) {
            buttons.get(active.target.id).focus({preventScroll:true});
        }
        return null;
    }
    function warpFrame(dt) {
        const flight = warp;
        flight.time += dt;
        if (flight.error && flight.phase !== "recover") startRecovery(flight);
        if (flight.phase === "pullback" && flight.time >= pullbackSeconds) {
            warpPhase(flight,"slew",flight.time-pullbackSeconds);
        }
        if (flight.phase === "pullback") {
            const t = flight.time/pullbackSeconds, a = flight.source.anchor;
            flight.pose = poseBetween(flight.from,home(),smooth(0,.38,t));
            flight.sky = skyPose(a.dir,rollBetween(a.dir,a.photoUp,a.north,smooth(.12,.95,t)),
                                 zoomFov(photoSkyFov(flight.source,flight.from),wideFov,t));
            flight.skyMix = smooth(.04,.34,t);
            flight.photoOpacity = 1;
            flight.lines = smooth(.08,.82,t);
            label(.92*smooth(0,.12,t));
        } else if (flight.phase === "slew") {
            if (flight.assets) {
                const assets = flight.assets;
                flight.assets = null;
                loadTarget(gl,assets).then(state => { flight.ready = state; })
                                     .catch(error => { flight.error = error; });
            }
            // Slow the last part of the same great circle while decoding.
            // When loading finishes, resume from the current angular position.
            const remaining = 1-flight.progress;
            const duration = flight.slewDuration * (flight.ready ? 1 : Math.max(1,.16/Math.max(remaining,1e-6)));
            flight.progress = Math.min(1,flight.progress + Math.min(dt,flight.time)/duration);
            const t = flight.progress;
            if (t >= 1 && flight.ready) {
                arrive(flight);
                return warpFrame(0);
            }
            flight.sky = flight.track(smooth(0,1,t),wideFov+40*t*(1-t));
            flight.pose = home();
            flight.skyMix = flight.lines = 1;
            flight.arcDraw = smooth(0,arcDrawSeconds,flight.time);
            flight.photoOpacity = 1-smooth(.02,.25,t);
            label(.92,smooth(.42,.58,t));
        } else if (flight.phase === "zoomin") {
            const t = clamp((flight.time-arrivalSeconds)/zoomSeconds,0,1), b = flight.target.anchor;
            if (t === 1) return settle(flight,flight.end);
            flight.pose = poseBetween(home(),flight.end,smooth(.67,1,t));
            flight.sky = skyPose(b.dir,rollBetween(b.dir,b.north,b.photoUp,smooth(.13,.96,t)),
                                 zoomFov(wideFov,photoSkyFov(flight.target,flight.end),t));
            flight.skyMix = 1-smooth(.76,1,t);
            flight.lines = 1-smooth(.14,.83,t);
            flight.photoOpacity = smooth(0,.32,t);
            label(.92*(1-smooth(.14,1,t)),1);
        } else {
            const t = smooth(0,1,flight.time/.95), start = flight.recovery;
            if (t === 1) return settle(flight,flight.from);
            flight.pose = poseBetween(start.pose,flight.from,t);
            flight.sky = start.track(t,mix(start.fov,photoSkyFov(flight.source,flight.from),t));
            flight.skyMix = start.skyMix*(1-smooth(.55,1,t));
            flight.lines = start.lines*(1-t);
            flight.photoOpacity = mix(start.photoOpacity,1,smooth(.15,.71,t));
            label(.92*flight.lines);
        }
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
                const flight = warpFrame(Math.min(dt,.05));
                if (flight?.skyMix > 0) {
                    const pose = fit(flight.pose);
                    const contain = Math.min(1,viewport/pose.frameAspect)/Math.tan(rad*pose.fov/2);
                    pose.lens = mix(pose.lens,contain,smooth(.35,1,flight.skyMix));
                    gpu.draw(active,pose,flight);
                } else {
                    gpu.draw(active,flight ? fit(flight.pose) : camera,null);
                }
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
