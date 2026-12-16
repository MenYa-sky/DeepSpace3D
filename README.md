<p align="center"><img src="./docs/images/DeepSkyCraft.png" width="116" height="116" alt="DeepSkyCraft" /></p>

<h1 align="center">DeepSkyCraft</h1>

<p align="center"><strong>深空工坊 · 从一张深空照片开始，设计一段穿越星云的镜头</strong></p>
<p align="center">在 Windows 本地创作，原片只读，可导出 4K 视频或 WebGL2 互动网页</p>

<p align="center">
  <img src="https://img.shields.io/badge/Windows-x64-5268d9?style=flat-square" alt="Windows x64" />
  <img src="https://img.shields.io/badge/Python-3.12-5268d9?style=flat-square" alt="Python 3.12" />
  <img src="https://img.shields.io/badge/MP4-4K-5268d9?style=flat-square" alt="4K MP4" />
  <img src="https://img.shields.io/badge/WebGL-2-5268d9?style=flat-square" alt="WebGL2" />
</p>

<p align="center">
  <a href="#快速上手">快速上手</a> · <a href="#功能">功能</a> · <a href="#截图">截图</a> · <a href="#从源码运行">从源码运行</a> · <a href="#命令行">命令行</a> · <a href="#开源合规与致谢">开源合规与致谢</a>
</p>
<p align="center">
  <strong>简体中文</strong> · <a href="./README.en.md">English</a>
</p>

## 快速上手

首次使用请先[配置运行环境](#从源码运行)。已有环境时，双击项目根目录的 **启动工作台.cmd**，将一张带亮星和暗尘带的照片拖入首页。

1. 在 **素材与重建** 中选择 **高清云层**，点 **构建 3D 场景**。没有安装星表时，取消勾选 **启用 ASTAP、Gaia DR3 与 Hipparcos** 即可离线体验。
2. 点 **下一步 · 运镜设计**，先用 **椭圆横掠**，按 `Space` 播放。观察亮星和背后的尘带是否产生相对移动。
3. 进入 **调色与细节**，拖动 **A/B 对比** 分界线，检查同一帧的亮星边缘和暗部纹理。
4. 在 **检查与导出** 选择输出目录，点 **导出 MP4**。想让观众自己探索画面，切换到 **网页 3D**，导出后保留整个 `_web` 文件夹。

## 功能

**想深入云层？** 试试 **沉浸穿云**。在画面中点选暗尘带后方的一处亮边，设置 8 秒、推进 57%、弧线角度 27°。把时间轴停在最靠近云层的一帧，调低或调高 **近景微丝**，观察细丝是否仍然顺着原片的云纹延伸。

| 工作步骤 | 可以做什么 |
| --- | --- |
| **1 · 素材与重建** | 从成品图分离恒星和星云，载入已配准的无星图与恒星图，或合成 LRGB / SHO 通道。自动识别发射星云、反射星云、暗尘埃、星系和遗迹。查看深度、厚度、暗尘埃和恒星距离。 |
| **2 · 运镜设计** | 拖动焦点和弧线控制柄，设计横掠、推进或多焦点巡航。用自由探索记录机位，分配每段的时长、停留和侧倾。预览默认最长边 720 像素，目标 24 fps。 |
| **3 · 调色与细节** | 同帧对比调色前后，调整亮度、对比度、饱和度、色温和景深。近景锐化与微丝在后台重新渲染后更新。 |
| **4 · 检查与导出** | 检查画幅与裁切，输出 4K MP4，并从母版转码 1080p 分享版。可将多个工程加入批量队列，也可导出支持鼠标和触控的互动网页。 |

> 按 `C` 切换调色对比，`F` 进入专注预览，`Ctrl+S` 保存工程。自由探索时用 `WASD` 移动、`Q` / `E` 升降、`K` 记录机位。更多操作见[使用指南](./docs/使用指南.md)。

**星表与深度。** ASTAP 负责定位。匹配到可靠距离的恒星使用 Gaia DR3 或 Hipparcos 数据，其他星点使用估算深度。云层形状、遮挡背面的结构和光源位置由单张照片推断。星表距离不能确定每一缕星云与恒星的真实前后关系。

**网页与视频。** 网页导出需要 **高清云层** 和兼容镜头，例如 **椭圆横掠**。自由运镜、云间漫游、云体穿行、穿云追光和沉浸穿云支持桌面预览与视频。导出网页前请关闭自由运镜并切换镜头。

## 截图

<img src="./docs/images/studio-home.png" width="100%" alt="DeepSkyCraft 首页，左侧从照片开始，右侧打开工程" />

从首页右上角的 **•••** 可以打开最近工程、选择样本目录或合成多通道照片。工程保存为 `.dscraft`，旧版 `.ds3d.json` 仍可打开、拖入和批量渲染。工程记录设置和素材路径，归档时请一并保留原片和图层。

## 从源码运行

使用 Windows x64、Python 3.12.x 和支持 wgpu 的显卡及驱动。项目曾在 Windows 10、RTX 3060 Ti（8 GB 显存）、32 GB 内存上验证。工作台使用 PySide6，视频编码通过 imageio-ffmpeg 调用 FFmpeg。

在项目根目录打开 PowerShell。首次安装依赖需要联网，已有可用 `.venv` 时只需运行最后一行。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --no-cache-dir -e ".[poc,dev]"
.\启动工作台.cmd
```

- **照片**　自备 JPG、PNG 或 TIFF，可直接拖入，也可按[样本目录约定](./datasets/samples/README.md)存放。
- **星表**　按需准备 `tools/astap/astap_cli.exe` 和 `tools/astap/D80/`。首次查询天区的 Gaia / Hipparcos 数据需要联网，之后可复用本地缓存。
- **预设**　用户预设位于 `~/.deepskycraft/user_presets.json`。迁移旧预设时，请先备份目标位置已有的文件。

## 命令行

将示例输入替换为自己的照片或样本目录。示例使用 `--no-gaia`，配置好星表后可移除此选项。每次导出请使用独立目录。

```powershell
# 10 秒、30 fps、16:9 的 4K 视频，同时转码 1080p 分享版
.\.venv\Scripts\python.exe -m deepskycraft.cli render --sample "datasets/samples/ngc7000/composite.jpg" --camera elliptical --width 3840 --aspect 16:9 --duration 10 --fps 30 --also-1080p --out-dir "outputs/my_video" --no-gaia

# 网页入口为 outputs/my_web/ngc7000_web/index.html
.\.venv\Scripts\python.exe -m deepskycraft.cli export-web --sample "datasets/samples/ngc7000" --out-dir "outputs/my_web" --no-gaia
```

<details>
<summary>环境变量、测试与 Windows 独立版构建</summary>

环境变量统一使用 `DEEPSKYCRAFT_` 前缀，支持 `ASTAP_EXE`、`GAIA_TAP_URL`、`STARNET_CLI`、`HD_WORKING_EDGE` 和 `WORKBENCH_CACHE`。

第一条命令运行单元测试。第二条命令执行 M8 画质检查，运行前请为[检查脚本](./scripts/verify_m8.py)设置本地 `SOURCE`，按 `CASES` 准备三张照片。画质检查结果写入 `outputs/v1_m8_verify/`。

```powershell
.\.venv\Scripts\python.exe -m pytest tests/ -v
.\.venv\Scripts\python.exe scripts/verify_m8.py
```

仅在需要构建独立版时使用以下命令。准备系统 .NET Framework 编译器和全新的输出目录。第二条命令校验清单并生成本地 MSI。安装包不含 ASTAP、D80、StarNet++ 和用户素材。分发前请核实依赖许可与签名。

```powershell
.\.venv\Scripts\python.exe -B scripts/build_windows.py outputs/windows/DeepSkyCraft
.\.venv\Scripts\python.exe -B scripts/build_windows.py outputs/windows/DeepSkyCraft --msi
```

</details>

## 开源合规与致谢

- 星点分离、光量保色混合、尘埃估算及安全视锥借鉴了 Yann Ramin 的 Seiza（Apache-2.0）。详见 [Seiza 源码与许可证审查](./docs/research/POC-01_Seiza_源码与许可证审查.md)。
- StarNet++ 由用户自行配置，也可以直接导入已分离的图层。详见 [StarNet 调研与使用边界](./docs/research/POC-02_DeepParallax_与_StarNet_调研.md)。
