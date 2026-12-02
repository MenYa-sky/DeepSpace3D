# POC-01：Seiza 源码、架构与许可证审查报告

更新日期：2026-11-30  
审查基线：`https://github.com/theatrus/seiza`（commit `b6dfb16`，workspace `v0.59.0`，`seiza-parallax v0.29.0`）  
本地缓存路径：`E:\AI_studio\深空照片3D\.cache\seiza-ref`（约 32.7 MB，未提交 Git）

---

## 1. 仓库身份与许可证核查

- **仓库**：`theatrus/seiza`（作者 Yann Ramin）
- **许可证**：**Apache-2.0**（已直接核对根目录 `LICENSE` 与 `Cargo.toml`）
- **合规结论**：
  - 允许私有开发、开源或商业化分发，允许修改与提取模块；
  - 分发时须保留 Apache-2.0 许可文本、原版权声明，并在修改文件中注明改动。
  - 注意：`seiza-py` 内附带 `LICENSE-Inter.txt`（字体许可），若不复用其叠加文字字体则不受影响。

---

## 2. 核心架构与 `seiza-parallax` 原理审查

Seiza 是 Rust 编写的多 crate 天文处理工作区（含 `seiza-py` Python 绑定，支持 `pip install seiza` 与 NumPy 交互），与本项目最相关的 crate 为：

| Crate / 模块 | 能力 | 与本项目匹配度 |
| --- | --- | --- |
| `seiza` / `seiza-sources` | 天文解析（Plate Solving）、天体目录 | **高**（对应 POC-08） |
| `seiza-fits` / `seiza-xisf` / `seiza-image-io` | FITS / XISF / 常见图像读写 | **高**（对应 POC-03） |
| `seiza-stars` | 恒星局部峰值提取（抗饱和星核、抗星晕波纹） | **高**（对应 POC-08） |
| `seiza-parallax` | 视差穿越视频（恒星 Gaia 距离、分层平面、尘埃透光、CPU 渲染、FFmpeg 编码） | **部分可借鉴，核心渲染路线不同** |
| `seiza-py` | Python 绑定（已暴露 `parallax`、`stars`、`solve` 等模块） | **高**（可直接在 Python 中测试/调用） |

### `seiza-parallax` 的实际实现方式（源码核实）

1. **恒星处理（极有价值）**：
   - 使用 `find_peak_stars` 找星，结合 Gaia DR3 + Bailer-Jones 距离并带本地缓存（`default_gaia_cache`）。
   - `Scene::new` 给每颗星建软边界抠图，重叠星光按模型比例分配，保留亮星星晕。
2. **尘埃与遮挡（极有价值）**：
   - `Dust::from_star_counts` 与 `Dust::with_darkness` 根据“透过星云可见恒星数量减少”及暗区估算尘埃透射率（`Transmission`），实现前景尘埃遮挡背景恒星。
3. **保色混合与边界安全（极有价值）**：
   - 屏幕混合采用“光量”空间加法 $-\ln(1 - v)$，避免提亮时偏色，且保证首帧精确还原原图。
   - `Shot::fitted` 自动根据镜头平移/旋转/穿越幅度裁剪或收束路线，避免暴露边缘黑边和背景填充区。
4. **星云表达与渲染（关键差异点）**：
   - `seiza-parallax` 将无星图处理为**单张背景平面 + 若干离散 2D 深度平面（`Plane` / `lift_region` + push-pull 填洞）**，并在 **CPU（`rayon` 多线程）** 上逐帧绘制。
   - **它不做连续三维粒子云、局部厚度建模或 GPU 柔化/高斯粒子渲染**，在近距离深入星云内部时容易出现平面层叠感（纸片感）。

---

## 3. 复用决策建议（回答 Q33）

**结论：采用“独立 Python 项目 + 复用/借鉴 Seiza 天文与视差基础能力”，不以 `seiza-parallax` 作为直接二次开发主干。**

- **为什么不直接基于 `seiza-parallax` 二次开发**：
  1. 本项目 POC 核心视觉目标是“连续三维粒子云 + 厚度 + GPU 柔化渲染”，与 `seiza-parallax` 的“CPU 多平面透视贴图”底层模型不同；
  2. Seiza 核心为 Rust（要求 Rust 1.92 / edition 2024），直接在 Rust 内改造三维粒子引擎和桌面测试界面会显著拉高 POC 迭代成本。
- **具体复用策略**：
  1. **直接依赖/调用**：在 POC-08 优先验证 `pip install seiza`（Python 绑定）能否直接承担 WCS 解析、Gaia DR3/Bailer-Jones 距离查询与恒星峰值提取，免去重复造轮子；
  2. **算法思想借鉴**：借鉴其软星点抠图、$-\ln(1-v)$ 保色混合、基于恒星密度的暗尘埃透射率估算、以及 `Shot::fitted` 安全镜头约束思想；
  3. **核心自研**：星云连续深度图、厚度图、自适应三维粒子生成、GPU 粒子渲染后端（ModernGL vs wgpu-py 实测选型）及穿梭返回镜头系统。
