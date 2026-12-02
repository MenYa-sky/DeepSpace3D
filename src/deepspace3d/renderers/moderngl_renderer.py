"""Headless ModernGL (OpenGL 3.3) instanced soft-particle renderer (POC-07)."""

from __future__ import annotations

import time

import moderngl
import numpy as np

from ..contracts import (
    CameraPose,
    ParticleCloud,
    ParticleRenderer,
    RenderConfig,
    look_at,
    perspective,
)

_VERT_SHADER = """
#version 330 core

in vec2 in_quad;
in vec3 in_pos;
in vec3 in_color;
in float in_size;
in float in_opacity;

uniform mat4 u_view;
uniform mat4 u_proj;

out vec2 v_uv;
out vec3 v_color;
out float v_opacity;

void main() {
    vec4 view_pos = u_view * vec4(in_pos, 1.0);
    view_pos.xy += in_quad * in_size;
    gl_Position = u_proj * view_pos;
    v_uv = in_quad;
    v_color = in_color;
    v_opacity = in_opacity;
}
"""

_FRAG_SHADER = """
#version 330 core

in vec2 v_uv;
in vec3 v_color;
in float v_opacity;

uniform float u_softness;
uniform float u_exposure;

out vec4 frag_color;

void main() {
    float r2 = dot(v_uv, v_uv);
    if (r2 > 1.0) {
        discard;
    }
    float falloff = exp(-r2 * (2.5 / max(u_softness, 0.1))) * (1.0 - r2);
    float alpha = clamp(v_opacity * falloff, 0.0, 1.0);
    vec3 col = clamp(v_color * u_exposure, 0.0, 1.0);
    frag_color = vec4(col, alpha);
}
"""

# Two triangles forming a camera-facing quad in [-1, 1]^2.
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


class ModernGLRenderer(ParticleRenderer):
    """Offscreen ModernGL renderer using instanced camera-facing Gaussian quads."""

    def __init__(self) -> None:
        self._ctx = moderngl.create_standalone_context(require=330)
        self._ctx.enable(moderngl.BLEND)
        self._ctx.blend_func = (
            moderngl.SRC_ALPHA,
            moderngl.ONE_MINUS_SRC_ALPHA,
            moderngl.ONE,
            moderngl.ONE_MINUS_SRC_ALPHA,
        )
        self._ctx.disable(moderngl.DEPTH_TEST)

        self._prog = self._ctx.program(vertex_shader=_VERT_SHADER, fragment_shader=_FRAG_SHADER)
        self._quad_vbo = self._ctx.buffer(_QUAD_VERTS.tobytes())
        self._instance_vbo: moderngl.Buffer | None = None
        self._vao: moderngl.VertexArray | None = None

        self._fbo: moderngl.Framebuffer | None = None
        self._fbo_size: tuple[int, int] = (0, 0)

        self._cloud: ParticleCloud | None = None
        self._packed_instances: np.ndarray | None = None  # (N, 8) float32
        self._count: int = 0

    @property
    def backend_name(self) -> str:
        return "moderngl"

    @property
    def adapter_info(self) -> str:
        info = self._ctx.info
        return f"{info.get('GL_RENDERER', 'unknown')} ({info.get('GL_VERSION', '')})"

    def _ensure_fbo(self, width: int, height: int) -> None:
        if self._fbo is not None and self._fbo_size == (width, height):
            return
        if self._fbo is not None:
            self._fbo.release()
        color_att = self._ctx.texture((width, height), 4, dtype="f1")
        self._fbo = self._ctx.framebuffer(color_attachments=[color_att])
        self._fbo_size = (width, height)

    def upload_scene(self, cloud: ParticleCloud) -> float:
        cloud.validate()
        t0 = time.perf_counter()

        self._cloud = cloud
        self._count = cloud.count

        packed = np.empty((self._count, 8), dtype=np.float32)
        packed[:, 0:3] = cloud.positions
        packed[:, 3:6] = cloud.colors
        packed[:, 6] = cloud.sizes
        packed[:, 7] = cloud.opacities
        self._packed_instances = packed

        if self._vao is not None:
            self._vao.release()
        if self._instance_vbo is not None:
            self._instance_vbo.release()

        self._instance_vbo = self._ctx.buffer(packed.tobytes(), dynamic=True)
        self._vao = self._ctx.vertex_array(
            self._prog,
            [
                (self._quad_vbo, "2f", "in_quad"),
                (self._instance_vbo, "3f 3f 1f 1f /i", "in_pos", "in_color", "in_size", "in_opacity"),
            ],
        )
        self._ctx.finish()
        return (time.perf_counter() - t0) * 1000.0

    def render_frame(self, pose: CameraPose, config: RenderConfig) -> np.ndarray:
        if self._cloud is None or self._vao is None or self._instance_vbo is None or self._packed_instances is None:
            raise RuntimeError("upload_scene() must be called before render_frame()")

        self._ensure_fbo(config.width, config.height)
        assert self._fbo is not None

        view = look_at(pose.eye, pose.target, pose.up)
        aspect = config.width / float(config.height)
        proj = perspective(pose.fov_y_deg, aspect, pose.near, pose.far, z_zero_to_one=False)

        if config.sort_back_to_front:
            # View-space Z is negative in front of camera; ascending order is farthest -> nearest.
            z_view = (
                self._cloud.positions[:, 0] * view[2, 0]
                + self._cloud.positions[:, 1] * view[2, 1]
                + self._cloud.positions[:, 2] * view[2, 2]
                + view[2, 3]
            )
            order = np.argsort(z_view)
            self._instance_vbo.write(self._packed_instances[order].tobytes())

        self._fbo.use()
        self._ctx.viewport = (0, 0, config.width, config.height)
        bg = config.background_rgb
        self._fbo.clear(bg[0], bg[1], bg[2], 1.0)

        # OpenGL expects column-major float bytes; numpy arrays are row-major, so transpose.
        self._prog["u_view"].write(np.ascontiguousarray(view.T, dtype=np.float32).tobytes())
        self._prog["u_proj"].write(np.ascontiguousarray(proj.T, dtype=np.float32).tobytes())
        self._prog["u_softness"].value = float(config.softness)
        self._prog["u_exposure"].value = float(config.exposure)

        self._vao.render(moderngl.TRIANGLES, instances=self._count)
        self._ctx.finish()

        raw = self._fbo.read(components=3, alignment=1)
        img = np.frombuffer(raw, dtype=np.uint8).reshape((config.height, config.width, 3))
        # OpenGL origin is bottom-left; flip to top-to-bottom RGB.
        return np.ascontiguousarray(img[::-1, :, :])

    def close(self) -> None:
        if self._vao is not None:
            self._vao.release()
            self._vao = None
        if self._instance_vbo is not None:
            self._instance_vbo.release()
            self._instance_vbo = None
        if self._fbo is not None:
            self._fbo.release()
            self._fbo = None
        if self._quad_vbo is not None:
            self._quad_vbo.release()
            self._quad_vbo = None
        if self._prog is not None:
            self._prog.release()
            self._prog = None
        if self._ctx is not None:
            self._ctx.release()
            self._ctx = None
