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
void main() {
    ivec2 pixel = ivec2(gl_FragCoord.xy);
    vec4 sum = texelFetch(cloudImage,pixel,0);
    vec3 light = sum.rgb/(opticalScale*max(0.035,sum.a));
    if (sum.a < 0.035) {
        vec3 ray = axes * vec3(ndc/lens,1);
        vec2 uv = photoUV(eye + ray*(-eye.z/min(-1e-6,ray.z)));
        light = mix(optical(texture(underlay,uv).rgb),light,smoothstep(0.0,0.035,sum.a));
    }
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
    vec3 stars = texelFetch(starImage,pixel,0).rgb;
    vec3 rgb = 1.0-clamp(exp(-max(light,vec3(0)))*(1.0-stars),0.0,1.0);
    rgb = (rgb*grade.x-0.5)*grade.y+0.5;
    rgb = clamp(mix(vec3(dot(rgb,vec3(0.299,0.587,0.114))),rgb,grade.z),0.0,1.0);
    color = vec4(rgb+grade.w*vec3(0.42,0.08,-0.46)*rgb*(1.0-rgb),1);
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
    gl.bindVertexArray(vao);
    gl.bindBuffer(gl.ARRAY_BUFFER,gl.createBuffer());
    gl.bufferData(gl.ARRAY_BUFFER,uv,gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0,2,gl.FLOAT,false,0,0);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,gl.createBuffer());
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER,indices,gl.STATIC_DRAW);
    gl.bindVertexArray(null);
    return {vao,count:indices.length};
}

function starGeometry(gl, bytes, layout, sprite) {
    const {byte_offset, stride_bytes, count} = layout;
    const vao = gl.createVertexArray();
    gl.bindVertexArray(vao);
    const rows = new Uint8Array(bytes,byte_offset,stride_bytes*count);
    gl.bindBuffer(gl.ARRAY_BUFFER,gl.createBuffer());
    gl.bufferData(gl.ARRAY_BUFFER,rows,gl.STATIC_DRAW);
    for (const [index,size,offset] of [[0,3,0],[1,1,12],[2,sprite?4:3,16]]) {
        gl.enableVertexAttribArray(index);
        gl.vertexAttribPointer(index,size,gl.FLOAT,false,stride_bytes,offset);
        gl.vertexAttribDivisor(index,1);
    }
    gl.bindVertexArray(null);
    return {vao,count,sprite};
}

async function resource(path) {
    const response = await fetch(path);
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

async function renderer(gl, scene) {
    const cloud = program(gl,cloudVS,cloudFS);
    const stars = program(gl,starVS,starFS);
    const resolve = program(gl,screenVS,resolveFS);
    const sources = [
        ["geometryMap","geometry.png"], ["underlay","underlay.webp"], ["foreground","foreground.webp"],
        ["alphaMap","foreground_alpha.png"], ["dustMap","dust.png"], ["atlas","sprites.webp"]
    ];
    const maxEdge = gl.getParameter(gl.MAX_TEXTURE_SIZE);
    await Promise.all(sources.map(async ([,file],unit) => {
        const blob = await (await resource(file)).blob();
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
        texture(gl,unit,gl.LINEAR);
        gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA,gl.RGBA,gl.UNSIGNED_BYTE,bitmap);
        bitmap.close();
    }));
    const bytes = await (await resource("stars.bin")).arrayBuffer();
    const geometry = [
        starGeometry(gl,bytes,scene.stars_layout.points,false),
        starGeometry(gl,bytes,scene.stars_layout.sprites,true)
    ];
    const ranges = ["main_depth","main_thickness","front_depth","front_thickness"].map(k => scene.geometry_ranges[k]);
    const grade = scene.post_process;
    for (const {handle,u} of [cloud,stars,resolve]) {
        gl.useProgram(handle);
        [...sources.map(s => s[0]),"cloudImage","starImage"].forEach((name,unit) => {
            if (name in u) gl.uniform1i(u[name],unit);
        });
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
    const small = () => matchMedia("(pointer: coarse), (max-width: 700px)").matches;
    // scene.json carries the desktop renderer's normalized core and halo.
    // Sum the faint additive layers first, preserving foreground compositing order.
    const profiles = Object.fromEntries(Object.entries(scene.slice_profiles).map(([tier, slices]) => [
        tier, [...slices.filter(s => !s[2]).sort((a,b) => a[1]-b[1]), ...slices.filter(s => s[2])]
    ]));
    const homeProfile = [[0,1,0],[0,1,1]];
    const meshes = {
        desktop:grid(gl,scene.aspect,200,scene.overscan),
        mobile:grid(gl,scene.aspect,108,scene.overscan)
    };
    const floating = gl.getExtension("EXT_color_buffer_float");
    const targets = [6,7].map(unit => ({unit,tex:texture(gl,unit,gl.NEAREST),fb:gl.createFramebuffer()}));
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
        const scale = Math.min(devicePixelRatio||1,(small()?960:1920)/Math.max(w,h));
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
    function draw(camera) {
        const tier = small() ? "mobile" : "desktop";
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
        gl.bindFramebuffer(gl.FRAMEBUFFER,null);
        gl.bindVertexArray(null);
        use(resolve);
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
        "请按 EMBED_README.txt 中的方法启动本地预览。" : "三维预览暂不可用 · "+error.message;
}

async function start() {
    const gl = canvas.getContext("webgl2",{alpha:false,antialias:false,depth:false,stencil:false});
    if (!gl) throw Error("此浏览器未启用 WebGL2");
    const scene = await (await resource("scene.json")).json();
    const gpu = await renderer(gl,scene);
    document.title = scene.sample_name+" · 深空漫游";
    $("name").textContent = scene.sample_name;
    const home = () => ({eye:[0,0,scene.home_z],yaw:0,pitch:0,roll:0,fov:scene.fov_y_deg,frameAspect:scene.aspect});
    let camera = home(), viewport = gpu.resize(), auto = scene.tour_poses.length>0;
    let elapsed = 0, previous = null, pending = 0;
    const keys = new Set(), pointers = new Map();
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
    function frame(now) {
        pending=0;
        if (gl.isContextLost()) return;
        try {
            viewport=gpu.resize();
            fit(camera);
            if (!safe()) camera=fit(home());
            const dt=previous===null ? 0 : Math.max(0,(now-previous)/1000);
            previous=now;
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
            gpu.draw(camera);
            $("notice").hidden=true;
            if (auto || keys.size) wake();
            else previous=null;
        } catch (error) { report(error); }
    }
    function mode(value) {
        auto=value;
        $("tour").setAttribute("aria-pressed",String(auto));
        $("free").setAttribute("aria-pressed",String(!auto));
        wake();
    }
    function reset() {
        keys.clear();
        camera=fit(home());
        mode(false);
    }
    $("tour").disabled=!scene.tour_poses.length;
    $("tour").onclick=() => { keys.clear(); elapsed=0; previous=null; mode(true); canvas.focus(); };
    $("free").onclick=() => { mode(false); canvas.focus(); };
    $("reset").onclick=() => { reset(); canvas.focus(); };
    $("safe").onchange=() => { if (!safe()) camera=fit(home()); wake(); canvas.focus(); };
    $("toggle").onclick=() => {
        const hud=$("hud");
        hud.hidden=!hud.hidden;
        $("toggle").textContent=hud.hidden?"显示控制":"隐藏控制";
        $("toggle").setAttribute("aria-expanded",String(!hud.hidden));
        canvas.focus();
    };
    window.addEventListener("keydown",e => {
        if (e.ctrlKey || e.metaKey || e.altKey || e.code==="Tab") return;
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
        mode(false);
        const pixels=e.deltaY*(e.deltaMode===1?16:e.deltaMode===2?canvas.clientHeight:1);
        move(1,0,0,clamp(-pixels*0.0013,-0.4,0.4));
    },{passive:false});
    window.addEventListener("resize",wake);
    fit(camera);
    mode(auto);
}
canvas.addEventListener("webglcontextlost",event => {
    event.preventDefault();
    report(Error("图形上下文已中断，正在等待恢复"));
});
canvas.addEventListener("webglcontextrestored",() => location.reload());
start().catch(report);
