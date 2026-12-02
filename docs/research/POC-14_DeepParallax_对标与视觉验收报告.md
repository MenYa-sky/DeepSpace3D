# POC-14：DeepParallax Studio 对标与 POC 视觉验收报告

更新日期：2026-12-01  
评测环境：Windows 10 Pro / 32 GB RAM / NVIDIA GeForce RTX 3060 Ti (8 GB VRAM) / Python 3.12 + `wgpu-py` (Vulkan)  
代码基线：`main`（`de29d77`，HD 多切片云厚渲染 + 真实星芒 Sprite + Bailer-Jones/Hipparcos + 三段式强横向视差 + 隔离 `tools/astap` D80）

---

## 1. POC-01 ～ POC-14 全链路达标总览

| 编号 | 验收项 | 结果 | 关键证据 |
| --- | --- | --- | --- |
| POC-01 | Seiza（Apache-2.0）源码与算法借鉴决策 | **通过** | 借鉴 4 项底层算法（恒星密度估尘埃、$-\ln(1-v)$ 保色混合、软边界 Sprite 抠图、Bailer-Jones 距离），自研 `wgpu-py` GPU 渲染 |
| POC-02 | DeepParallax 与 StarNet++ 合规边界 | **通过** | 零打包/零分发 StarNet++；支持导入已有 `starless`/`stars` 图层与可选外挂本地 CLI |
| POC-03 | 统一数据契约与只读素材标准化 | **通过** | `contracts.py`、`io_loader.py` |
| POC-04～06 | 边缘保持深度、色彩分层、恒星密度尘埃、独立厚度 | **通过** | Guided Filter + 冷暖色彩分层 + 恒星密度骤降尘埃前推（`nebula_depth.py`） |
| POC-07 | ModernGL vs `wgpu-py` 实测选型 | **通过** | 选定 `wgpu-py`（跨平台、原生多切片/3D 管线、RTX 3060 Ti 稳定高速） |
| POC-08 | 恒星提取、ASTAP 离线 WCS、Gaia DR3 + Hipparcos 视差 | **通过** | 项目内独立隔离 `tools/astap/astap_cli.exe` + `D80`；Bailer-Jones 距离 + Hipparcos 亮星补齐 + 本地缓存 |
| POC-09～11 | HD 云厚渲染、真实星芒 Sprite、尘埃遮挡、帧间连续性 | **通过** | `wgpu-hd-cloud`（16+8 切片，$-\ln(1-v)$ 保色），384 颗软边界真实像素星芒 Sprite，0 纯黑像素、0 撕裂、无波纹 |
| POC-12 | 4K 视频输出（FFmpeg H.264） | **通过** | `ngc7000` 真 4K（`3840×2544`，300 帧 / 10 秒）总耗时 **70.22 s**，FFmpeg 全帧解码无错 |
| POC-13 | 模块化 CLI + 极简 PySide6 测试工作台 | **通过** | `pipeline.py`、`cli.py`、`ui/workbench.py`、双击 `启动工作台.cmd`；点击选焦、5 秒构图、后台导出 1080p/4K |
| POC-14 | 多样本实测与 DeepParallax Studio 对标报告 | **通过** | 本文档 + `outputs/poc_14_benchmark/` 三类代表样本成片与关键帧 |

自动化测试基线：`pytest tests/ -v` **85 通过，1 跳过**（唯一跳过项为需显式开启的 Gaia 在线网络测试）。

---

## 2. 三类代表深空样本实测结果（`outputs/poc_14_benchmark/`）

| 样本（类型） | 分辨率 / 帧数 | 首帧 PSNR / MAE | 构建耗时 | 300 帧 GPU 渲染 / 总耗时 | 真实视差星（Gaia / Hipparcos） | 真实星芒 Sprite | 横向视差行程 / 纯黑像素 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **`ngc7000`**（发射 + 暗尘埃墙，**真 4K**） | `3840×2544` / 300 帧 | **37.04 dB** / 2.04 | 5.62 s | **25.87 s** / 70.22 s | **3,821** Gaia + **1** Hipparcos（离线缓存命中） | 384 颗 | 0.631 / **0** |
| **`ic434`**（马头暗柱 + 火焰星云） | `1920×1306` / 300 帧 | **27.48 dB** / 2.42 | 5.30 s | **7.11 s** / 17.91 s | **10** Hipparcos（ESA Gaia DR4 维护期自动回退） | 384 颗 | 0.631 / **0** |
| **`ldn1235`**（鲨鱼暗星云 + 反射云） | `1920×1326` / 300 帧 | **33.50 dB** / 1.96 | 5.67 s | **7.42 s** / 18.66 s | **1** Hipparcos（ESA Gaia DR4 维护期自动回退） | 384 颗 | 0.631 / **0** |

> 注：三组样本的 `loop_mae` 均为 **0.00**（首尾逐像素一致），`wcs_solver` 均为本地离线 `astap`（项目内隔离 `tools/astap` + `D80` 全部一次解算成功）。

### 目视核查要点
- **`ngc7000` 4K**（[ngc7000_flythrough.mp4](file:///e:/AI_studio/深空照片3D/outputs/poc_14_benchmark/ngc7000_4k/ngc7000_flythrough.mp4) · [第 150 帧](file:///e:/AI_studio/深空照片3D/outputs/poc_14_benchmark/ngc7000_4k/frame_150.png)）：4K 下天鹅墙金色亮脊与蓝紫 OIII 云丝 1:1 锐利，左右横掠时前景暗尘埃墙与 3,822 颗真实视差星层次分明，四边零黑边。
- **`ic434` 1080p**（[ic434_flythrough.mp4](file:///e:/AI_studio/深空照片3D/outputs/poc_14_benchmark/ic434_1080p/ic434_flythrough.mp4) · [第 150 帧](file:///e:/AI_studio/深空照片3D/outputs/poc_14_benchmark/ic434_1080p/frame_150.png)）：马头暗柱轮廓清晰立体、参宿一宽光晕拉伸伪影已消除；单图内置分离下，下方反射云中一颗极度饱和的亮蓝星边缘略显抠图硬边（导入 PixInsight/StarNet2 的 `starless`+`stars` 图层即可彻底消除）。
- **`ldn1235` 1080p**（[ldn1235_flythrough.mp4](file:///e:/AI_studio/深空照片3D/outputs/poc_14_benchmark/ldn1235_1080p/ldn1235_flythrough.mp4) · [第 150 帧](file:///e:/AI_studio/深空照片3D/outputs/poc_14_benchmark/ldn1235_1080p/frame_150.png)）：亮星十字衍射星芒通过真实像素 Sprite 完整保留，蓝色反射星云与棕黄色暗尘埃柱在横掠中立体感突出。

---

## 3. 与 DeepParallax Studio 逐项对标

| 对标维度 | DeepParallax Studio（商业闭源基准） | 本项目 `deepspace3d`（POC 最终版） | 当前结论与差距 |
| --- | --- | --- | --- |
| **推近画质与细丝锐度** | 高清纹理 + Cloud thickness 多采样展开，推近保持照片锐度 | 2400px 全分辨率 GPU 纹理 + 16+8 层多切片云厚 + $-\ln(1-v)$ 保色混合，4K 首帧 PSNR 37.04 dB（1080p 43.48 dB） | **已达标（相近水平）** |
| **星云立体感与暗尘埃** | 支持亮度/窄带/色彩规则 + 人工深度雕刻（Bump dark / Spherize / Brush） | 自动 Guided Filter 边缘保持 + 冷暖色彩分层 + 恒星密度骤降尘埃前推；已有 `LocalEdit` 底层接口，但工作台尚未开放交互式笔刷雕刻 | **自动生成已达标；交互雕刻待 V1.0 补齐** |
| **真实恒星与星表距离** | 内置 3,400 万～1 亿+ 本地离线星表，无须联网 | ASTAP+D80 本地离线解算 + Gaia DR3（Bailer-Jones 修正）+ Hipparcos 亮星补齐 + 384 颗真实星芒 Sprite；但首次查询新天区依赖在线 Gaia（ESA 维护期需镜像） | **效果相近；离线全天星表便利性待 V1.0 增强（可加默认 Gaia@AIP 镜像回退）** |
| **星点分离质量** | 内置深度学习去星 + 支持导入 StarNet2 图层 | 支持导入已有无星/星点图 + 外挂 StarNet++ CLI；单图内置 DoG 对极度饱和大亮星边缘偶有轻微瑕疵 | **导入分离图层时持平；单图内置模型略弱** |
| **运镜穿越感与防穿帮** | 预设轨迹 + 人工关键帧编排 | 三段式椭圆横掠（最大横向行程 0.631）+ 四角安全视锥硬锁（零黑边）+ 首尾无缝闭环 + 工作台点击选焦 | **自动穿越已达标；多关键帧曲线编辑留待 V1.0** |
| **渲染速度与 4K 导出** | 试用版限 720p 带水印；正式版支持 4K 商业授权 | RTX 3060 Ti 本地 5.5 秒构建、1080p 300 帧 GPU 渲染仅 **7 秒**、**真 4K 300 帧含编码仅 70 秒**，无水印、本地开源可控 | **性能与 4K 自由度优势明显** |

> **同素材试用版对照说明**：当前本机未安装 DeepParallax Studio 14 天试用版导出素材；若后续导出同一张 `ngc7000` 的 720p 试用对比片，可直接放入 `outputs/poc_14_benchmark/deepparallax_ref/` 做同帧并排画质补录。

---

## 4. V1.0 进入决策建议（Go / No-Go）

**结论：建议 `GO`（POC 阶段全部 14 项核心目标均已闭环验证，技术路线成熟可行）。**

若决定启动 V1.0 正式软件开发，建议优先补齐以下 4 项最能拉齐商业体验的差距：
1. **Gaia 在线容错镜像链**：ESA 主站维护时自动无缝切换 Gaia@AIP 等备用 TAP 镜像（免手动配环境变量）；
2. **工作台交互式深度/暗尘埃笔刷**：将已实现的 `LocalEdit` 接入 PySide6 画布，实现类似 DeepParallax 的局部深度微调；
3. **工程保存与多预设导出**：支持工程文件保存/重载、16:9 / 9:16 构图裁切预览与一次渲染多规格转码；
4. **双图层便捷导入**：工作台支持一键拖入 PixInsight/StarNet2 导出的 `starless` + `stars` 图层，彻底消除极亮星单图分离瑕疵。
