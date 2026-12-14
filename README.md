# DeepSkyCraft · 深空工坊

把一张深空照片做成可循环的星际穿越视频，或导出可交互探索的纯静态 WebGL2 网页 3D 互动包。工作台在 Windows 本地运行，输出视频、工程和网页包时都可以另选目录。

## 快速上手 · Quick start

1. 在已配置的项目目录双击 **启动工作台.cmd**。若希望以后从桌面进入，双击 **创建桌面快捷方式.cmd**，随后打开桌面上的 **DeepSkyCraft 工作台**。
2. 点 **选择单张深空照片**，导入 JPG、PNG 或 TIFF。在 **3D 体积重建** 中保留 **自动识别** 和 **高清云层**，点 **构建 3D 场景**。
3. 点 **动态预览** 看完一次运镜。在 **工程与视频** 中选择输出目录，点 **导出 MP4** 或 **导出网页 3D 互动包**。

**English quick start.** On Windows, open `启动工作台.cmd` (Launch Workbench), select a finished photo, then choose **构建 3D 场景** (Build 3D Scene). Use **动态预览** (Motion Preview) to review the shot. Choose **导出 MP4** for video or **导出网页 3D 互动包** for a self-contained WebGL2 viewer.

**Inputs and controls.** Import a single photo, a composite with registered starless and star layers, or monochrome LRGB / SHO channels. The workbench recognizes five target types and uses ASTAP, Gaia DR3 and Hipparcos to place matched stars at catalog-based depths. Choose a camera path, drag focus points and curve handles, or use WASD to explore. The default 720px preview follows the shot's actual duration. For sharing, export a 4K master and transcode a 1080p copy in the same job.

想从暗尘一侧飞入亮云，可在 **高清云层 → 镜头与焦点 → 沉浸穿云** 选择 8 秒、57% 推进、27°，点选想看见的亮壁。工作台会比较不同方向的遮挡，按天体类型重建云体，随视角计算吸收和散射。切换到 **穿云追光** 可以在相同路线上比较近景细节。想保留完整轮廓，可以试 **云体穿行** 或 **云间漫游**。四个镜头均支持桌面预览、自由探索与 MP4。单张照片的隐藏结构和光源位置由可见信息推断，详见[使用指南](docs/使用指南.md)。

### 环境与安装 · Requirements & setup

使用 Python 3.12.x、可供 wgpu 使用的 GPU 和驱动。项目已在 Windows 10、RTX 3060 Ti（8 GB 显存）、32 GB 内存上验证。PySide6 提供工作台，视频编码通过 imageio-ffmpeg 调用 FFmpeg。网页访客只需支持 WebGL2 的浏览器。

若是全新检出，在项目根目录的 PowerShell 中安装依赖。已有可用 `.venv` 时直接执行最后一行。

For a fresh checkout, use Python 3.12 on Windows with a wgpu-compatible GPU and run the commands below in PowerShell from the project root. With an existing environment, use the last command to launch the UI. Catalog matching uses local ASTAP and its D80 star database. The first catalog lookup for a sky region requires network access.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --no-cache-dir -e ".[poc,dev]"
.\.venv\Scripts\python.exe scripts/launch_ui.py
```

需要天文定位时，准备本地 `tools/astap/astap_cli.exe` 和 `tools/astap/D80/` 星库。首次获取对应天区的 Gaia/Hipparcos 数据需要网络，后续可复用本地缓存。样本照片由用户提供，可直接打开，也可按 [样本目录约定](datasets/samples/README.md) 存放。

## 功能一览 · Features

| 从素材到作品 | 可用功能 |
| --- | --- |
| 输入与识别 | 单图内置分星、成品图配无星＋恒星双图层、LRGB / SHO 单色通道合成。自动识别发射星云、反射星云、暗尘埃、星系、遗迹。 |
| 场景与真实恒星视差 | ASTAP 定位，使用 Gaia DR3 与 Hipparcos 星表距离构建匹配恒星的视差，未匹配星使用估算深度。可用笔刷局部修改云层深度与厚度。 |
| 编排与预览 | 支持沉浸穿云、穿云追光、云体穿行、云间漫游、星际飞船、推进、横掠和多焦点巡航等路径。可在画布拖动焦点与圆柄调弧，默认 720px、约 15 fps 动态预览以 1:1 时长播放。WASD 自由探索支持停稳高清与截图。 |
| 交付 | 最高 4K MP4，1080p 分享版由母版免重渲转码。工程可加入串行批量队列。纯静态 WebGL2 网页 3D 互动包含本地资源，支持桌面和手机触控。 |

## 命令行 · CLI

Python 包名为 `deepskycraft`。已有脚本仍可运行 `python -m deepspace3d.cli`。旧版 `.ds3d.json` 工程可直接打开，自动保存和批量队列沿用原位置。新用户的预设保存在 `~/.deepskycraft/user_presets.json`，若只有旧版预设则继续使用原文件。

环境变量优先读取 `DEEPSKYCRAFT_` 前缀，同时兼容原 `DEEPSPACE3D_` 前缀。支持的设置有 `ASTAP_EXE`、`GAIA_TAP_URL`、`STARNET_CLI`、`HD_WORKING_EDGE` 和 `WORKBENCH_CACHE`。

以下命令均从项目根目录运行。视频示例直接读取一张照片，网页示例读取带 `composite.jpg` 的 `ngc7000` 样本目录。请替换为自己的输入路径，给不同版本指定独立输出目录。

```powershell
# 让当前 PowerShell 会话可以从源码目录运行 CLI 和 pytest
$env:PYTHONPATH = (Resolve-Path .\src).Path

# 10 秒、30 fps、16:9 的 4K 母版，同时转码 1080p
.\.venv\Scripts\python.exe -m deepskycraft.cli render --sample "datasets/samples/ngc7000/composite.jpg" --camera elliptical --width 3840 --aspect 16:9 --duration 10 --fps 30 --also-1080p --out-dir "outputs/my_video"

# 网页包入口为 outputs/my_web/ngc7000_web/index.html
.\.venv\Scripts\python.exe -m deepskycraft.cli export-web --sample "datasets/samples/ngc7000" --out-dir "outputs/my_web"

# 完整单元测试与 M8 画质门禁
.\.venv\Scripts\python.exe -m pytest tests/ -v
.\.venv\Scripts\python.exe scripts/verify_m8.py
```

M8 门禁读取 `E:\photo_out\0-深空天体` 中约定的 `M45.jpg`、`dd.jpg`、`m33.jpg`，将关键帧和指标写入 `outputs/v1_m8_verify/`。复现门禁需要这三张对应的照片。

## 手册与开源合规 · Documentation & credits

- 完整操作、调参建议和桌面 / 手机实机联调清单见[使用指南](docs/使用指南.md)。项目里程碑、验收环境与历史记录见[项目开发总档](项目开发总档.md)。
- 星点分离、光量保色混合、尘埃估算及安全视锥借鉴 Yann Ramin 的 Seiza（Apache-2.0）算法思想。具体审查记录见 [Seiza 源码与许可证审查](docs/research/POC-01_Seiza_源码与许可证审查.md)。
- StarNet++ 不随项目打包分发。可以导入自己分离的图层，或配置自备的本地 CLI。见 [StarNet 调研与使用边界](docs/research/POC-02_DeepParallax_与_StarNet_调研.md)。
- The star, dust and camera algorithms draw on Seiza (Apache-2.0). StarNet++ is an optional external tool supplied by the user.
