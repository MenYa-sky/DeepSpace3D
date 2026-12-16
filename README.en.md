<p align="center"><img src="./docs/images/DeepSkyCraft.png" width="116" height="116" alt="DeepSkyCraft" /></p>

<h1 align="center">DeepSkyCraft</h1>

<p align="center"><strong>Turn a single deep-sky photograph into a 3D flythrough</strong></p>
<p align="center">Work locally on Windows. Export a 4K video or an interactive WebGL2 scene.</p>

<p align="center">
  <img src="https://img.shields.io/badge/Windows-x64-5268d9?style=flat-square" alt="Windows x64" />
  <img src="https://img.shields.io/badge/Python-3.12-5268d9?style=flat-square" alt="Python 3.12" />
  <img src="https://img.shields.io/badge/MP4-4K-5268d9?style=flat-square" alt="4K MP4" />
  <img src="https://img.shields.io/badge/WebGL-2-5268d9?style=flat-square" alt="WebGL2" />
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> · <a href="#features">Features</a> · <a href="#screenshot">Screenshot</a> · <a href="#run-from-source">Run from source</a> · <a href="#command-line">Command line</a> · <a href="#credits">Credits</a>
</p>
<p align="center">
  <a href="./README.md">简体中文</a> · <strong>English</strong>
</p>

## Quick start

[Set up the project](#run-from-source) once, then double-click **启动工作台.cmd** in the project folder. Drag a finished photograph with bright stars and a dark dust lane onto the home screen.

1. In **素材与重建** (Scene), select **高清云层** (HD Clouds) and click **构建 3D 场景**. To work offline without a catalog, clear **启用 ASTAP、Gaia DR3 与 Hipparcos**.
2. Continue to **运镜设计** (Camera), choose **椭圆横掠** (Elliptical Sweep) and press `Space`. Watch how the bright stars move relative to the dust lane.
3. In **调色与细节** (Color and Detail), drag the **A/B 对比** divider to inspect star edges and shadow detail at the same instant.
4. In **检查与导出** (Review and Export), choose an output folder and click **导出 MP4**. For an interactive scene, choose **网页 3D** and keep the entire exported `_web` folder together.

## Features

**Fly into a cloud.** Try **沉浸穿云** (Cloud Immersion). Pick a bright rim beyond a dust lane and start with an 8-second shot, 57% push-in and a 27° arc. Pause at the closest approach and adjust **近景微丝** to see how the fine filaments follow the texture in your photograph.

| Step | What you can do |
| --- | --- |
| **1 · Scene** | Separate stars from a finished image, import aligned starless and star layers, or combine LRGB / SHO channels. The workbench recognizes emission and reflection nebulae, dark dust, galaxies and remnants. Inspect depth, thickness, dust and stellar distances. |
| **2 · Camera** | Drag the focus and curve handles to create a sweep, push-in or multi-focus tour. Record viewpoints in free exploration and set segment timing, holds and roll. The default preview targets 24 fps at 720 pixels on the long edge. |
| **3 · Color and detail** | Compare the same frame before and after changing brightness, contrast, saturation, temperature and depth of field. Foreground sharpening and fine filaments update after a background render. |
| **4 · Review and export** | Check the crop, export a 4K MP4 and transcode a 1080p copy from the master. Queue multiple projects or export a WebGL2 scene with mouse and touch controls. |

> Press `C` to toggle the grading comparison, `F` for a focused preview and `Ctrl+S` to save. In free exploration, use `WASD` to move, `Q` / `E` to rise or descend and `K` to record a viewpoint. See the [user guide in Chinese](./docs/使用指南.md).

**How depth is estimated.** ASTAP solves the star field. Stars with reliable catalog matches use distances from Gaia DR3 or Hipparcos. Other stars use estimated depths. Cloud geometry, hidden structures and lighting are inferred from a single photograph. Stellar distances alone cannot establish where each dust filament lies relative to the stars.

**Web and video.** Web export requires HD Clouds and a compatible camera such as Elliptical Sweep. Custom viewpoint tracks and the four cloud paths (云间漫游, 云体穿行, 穿云追光 and 沉浸穿云) support desktop preview and video. Disable custom tracks and switch to a compatible camera before exporting for the web.

## Screenshot

<img src="./docs/images/studio-home.png" width="100%" alt="DeepSkyCraft home screen with actions to start from a photo or open a project" />

The **•••** menu opens recent projects, sample folders and multichannel composition. Save projects as `.dscraft`. Legacy `.ds3d.json` files still work with Open, drag-and-drop and batch rendering. Projects store settings and file references, so keep the original photographs and layers with your project.

## Run from source

Use Windows x64, Python 3.12.x and a GPU with a wgpu-compatible driver. The project has been tested on Windows 10 with an RTX 3060 Ti (8 GB VRAM) and 32 GB RAM. The workbench uses PySide6 and calls FFmpeg through imageio-ffmpeg.

Open PowerShell in the project root. The first install requires an internet connection. If you already have a working `.venv`, run only the last line.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --no-cache-dir -e ".[poc,dev]"
.\启动工作台.cmd
```

- **Images** — Supply your own JPG, PNG or TIFF. Drag it into the workbench or follow the [sample folder layout](./datasets/samples/README.md).
- **Catalogs** — For plate solving, provide `tools/astap/astap_cli.exe` and `tools/astap/D80/`. The first Gaia / Hipparcos query for a sky region needs network access. Later queries can reuse cached data.
- **Presets** — Back up any existing `~/.deepskycraft/user_presets.json` before moving presets from another computer.

## Command line

Replace the example paths with your own photo or sample folder. Remove `--no-gaia` to use configured catalogs. Choose a separate output folder for each export.

```powershell
# 10 seconds of 16:9 video at 4K and 30 fps, plus a 1080p copy
.\.venv\Scripts\python.exe -m deepskycraft.cli render --sample "datasets/samples/ngc7000/composite.jpg" --camera elliptical --width 3840 --aspect 16:9 --duration 10 --fps 30 --also-1080p --out-dir "outputs/my_video" --no-gaia

# Web entry point at outputs/my_web/ngc7000_web/index.html
.\.venv\Scripts\python.exe -m deepskycraft.cli export-web --sample "datasets/samples/ngc7000" --out-dir "outputs/my_web" --no-gaia
```

<details>
<summary>Environment variables, tests and standalone Windows builds</summary>

Prefix `ASTAP_EXE`, `GAIA_TAP_URL`, `STARNET_CLI`, `HD_WORKING_EDGE` and `WORKBENCH_CACHE` with `DEEPSKYCRAFT_`.

The second command runs the M8 image quality check. Set `SOURCE` in [the verification script](./scripts/verify_m8.py) and supply the three photographs listed in `CASES` first. The check writes results to `outputs/v1_m8_verify/`.

```powershell
.\.venv\Scripts\python.exe -m pytest tests/ -v
.\.venv\Scripts\python.exe scripts/verify_m8.py
```

For an optional standalone build, use the system .NET Framework compiler and a new output directory. The second command verifies the manifest and creates an MSI locally. ASTAP, D80, StarNet++ and user images are excluded. Check dependency licenses and signing before distribution.

```powershell
.\.venv\Scripts\python.exe -B scripts/build_windows.py outputs/windows/DeepSkyCraft
.\.venv\Scripts\python.exe -B scripts/build_windows.py outputs/windows/DeepSkyCraft --msi
```

</details>

## Credits

- Star separation, light blending, dust estimation and camera limits draw on Yann Ramin’s Seiza (Apache-2.0). See the [source and license review](./docs/research/POC-01_Seiza_源码与许可证审查.md).
- Supply your own StarNet++ CLI or import separated layers. See the [StarNet integration notes](./docs/research/POC-02_DeepParallax_与_StarNet_调研.md).
