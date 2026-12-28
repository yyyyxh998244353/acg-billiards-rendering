# Strict Online Local-Light PCA Pipeline (`pca_online/`)

This directory contains the final per-tile local-light PCA training, strict online reconstruction, and 46-frame video evaluation code + results (companion to the updated root `scene.h`).

> **Implementation-level technical report**（实现级技术报告，含完整公式、数据格式、参数消融、检查点与排错表）：[`.agents/docs/pca-final-implementation-report.md`](../.agents/docs/pca-final-implementation-report.md)

## Scene Changes in `scene.h` (`-DACG_SCENE_LHF=1`, Opt-In Compile Profile)
> On `main`, `scene.h` defaults to `ACG_SCENE_LHF=0` and `ACG_GLASS_CORE_GAIN=0.0f` so the canonical 9-ft official scene stays 0-byte bit-exact. Pass `-DACG_SCENE_LHF=1` to activate Haifeng Liu's presentation profile (and add `-DACG_GLASS_CORE_GAIN=0.22f` for the opt-in artistic glowing glass-ball showcase):
- Four short edge line lights (`0.24 m` centered on the four rail midpoints, `ACG_EDGE_LIGHT_GAIN=1.50f` at compile time), full-BRDF primary NEE + diffuse secondary NEE.
- Weak overhead main area light (`ACG_MAIN_LIGHT_GAIN=0.21f` at compile time).
- 1.5× ball diameter (`radius = 0.0428625 m`, table cushion nose kept at `nominal_radius = 0.028575 m`).
- Four glass balls: slots `1, 6, 9, 14` (slots 1 and 14 use high-transparency clear glass `ior=1.45, absorption={0.06, 0.04, 0.06}`), with `edge_light_direct_diffuse` and `glass_core_point_direct_diffuse` included across bounce paths.
- Opt-in artistic glowing center point light inside transparent glass ball 1 (`ACG_GLASS_CORE_SLOT=1`, `ACG_GLASS_CORE_GAIN=0.22f`, visible luminous core radius `0.22 * R`; default `0.0f` disabled). Shadow rays ignore the emitting glass shell (artistic NEE showcase rather than physical refractive caustics).

## End-to-End Reproduction on Another Machine

### 1. Compile the renderer and local-light PCA sampler
On Linux / macOS (`g++` or `clang++`):
```bash
# Glowing glass-ball v17 showcase (for non-glowing 3-angle evaluation, omit ACG_GLASS_CORE_GAIN or set 0.0f):
g++ -O2 -std=c++17 -I . -DACG_SCENE_LHF=1 -DACG_EDGE_LIGHT_GAIN=1.50f -DACG_MAIN_LIGHT_GAIN=0.21f -DACG_GLASS_CORE_SLOT=1 -DACG_GLASS_CORE_GAIN=0.22f -x c++ render.cu -o render_live
g++ -O2 -std=c++17 -I . -DACG_SCENE_LHF=1 -DACG_EDGE_LIGHT_GAIN=1.50f pca_online/pca_tiles_local_aa.cpp -o pca_online/pca_tiles_local_aa
```
On Windows (MSVC x64 Developer Command Prompt):
```cmd
cl /nologo /O2 /std:c++17 /EHsc /utf-8 /TP /I . /DACG_SCENE_LHF=1 /DACG_EDGE_LIGHT_GAIN=1.50f /DACG_MAIN_LIGHT_GAIN=0.21f /DACG_GLASS_CORE_SLOT=1 /DACG_GLASS_CORE_GAIN=0.22f render.cu /Fe:render_live.exe
cl /nologo /O2 /std:c++17 /EHsc /utf-8 /TP /I . /DACG_SCENE_LHF=1 /DACG_EDGE_LIGHT_GAIN=1.50f pca_online\pca_tiles_local_aa.cpp /Fe:pca_online\pca_tiles_local_aa.exe
```

> 上面的 `render_live` 是**发光球场景**（带 1 号球中心点光源）的渲染器。主场景 46 帧源帧由 commit `4c49504` 的 `scene.h`（v16，无发光核心与玻璃折射路径边光漫反射 NEE）编译；若用当前 `scene.h` 重渲主场景，请加 `/DACG_GLASS_CORE_GAIN=0.0f`。24×24 最终方案采样器（`pca_tiles_local_24.cpp`）的编译命令见第 6 节。

### 2. Train the 308 per-tile PCA bases (`k = 20`)
```bash
python pca_online/train_bases.py
```

### 3. Render 46 source frames (640×360, 32 spp, auto-generates 1.5×-ball snapshots)
```bash
python pca_online/render_source.py
```

### 4. Run Robust Trim-3 Strict Online PCA and encode videos + efficiency chart
```bash
python pca_online/fit_glowing_glass.py
```
Outputs will be written to `outputs/final-glowing-glass-video/` (`pca-glowing-glass.webp`, `source-glowing-glass.webp`, `efficiency-glowing-glass.png`, `fit_stats.json`, `fit_per_frame.csv`).

### 5. Improved 70-sample border-weighted layout (40 edge/corner + 30 interior)
To reduce visible 20×20 tile seams, use `fit_s70.py` (same untouched bases, `k=20`, Trim-3, `th=0.045`):
```bash
python pca_online/fit_s70.py --source outputs/final-pca-video/source \
    --out outputs/final-pca-video-s70 --tag main
python pca_online/fit_s70.py --source outputs/final-glowing-glass-video/source \
    --out outputs/final-glowing-glass-video-s70 --tag glow
```
This layout places 40 of 70 samples on the tile perimeter (including corners), cutting per-tile border error by 12.5%–15.7% across all 4 clips; see `.agents/docs/pca-s70-border-sampling-report.md`.

### 6. 24×24 overlapping halo + 2-px feather, k=28 (recommended for seam removal)
```bash
# compile the 24x24 halo sampler (Linux/macOS; add -DACG_SCENE_LHF=1 on main)
g++ -O2 -std=c++17 -I . -DACG_SCENE_LHF=1 -DACG_EDGE_LIGHT_GAIN=1.50f \
   pca_online/pca_tiles_local_24.cpp -o pca_online/pca_tiles_local_24
# Windows MSVC equivalent:
# cl /nologo /O2 /std:c++17 /EHsc /utf-8 /TP /I . /DACG_SCENE_LHF=1 /DACG_EDGE_LIGHT_GAIN=1.50f \
#    pca_online\pca_tiles_local_24.cpp /Fe:pca_online\pca_tiles_local_24.exe

# train 24x24 bases (20x20 core + 2-px halo, k=28)
python pca_online/train_bases_24.py --k 28 --out outputs/pca24-s28/bases24

# still image + tile grid + seam stats (default frame 30; add --frames 15,30,35,42 for 4-frame stats)
python pca_online/fit_overlap.py --source outputs/final-pca-video/source \
    --out outputs/pca24-s28/main --tag main --frames 30
python pca_online/fit_overlap.py --source outputs/final-glowing-glass-video/source \
    --out outputs/pca24-s28/glow --tag glow --frames 30
```
Each tile is predicted on a 24×24 window and cross-faded over the 4-px overlap band; pixels in ball tiles/pockets stay direct path tracing. Defaults: 90 samples (48 perimeter + 42 interior), Trim-3, `Ridge=2e-4`, `th=0.047`. Compared with the 70-sample layout on 4 frames: AA boundary gradient error **−15.4% (default) / −12.1% (glow)**, AF/FA gradient error **−25%–35%**, coverage **79.45% / 73.97%**, relL2 **2.653% / 2.798%**. See `.agents/docs/pca-24x24-overlap-k28-report.md`.

### 7. Sampling layout comparison (24×24, k=28)
`sampling.py` provides 7 comparison layouts: `new90_24` (default 48 rim + 42 inner), `uniform90_24`, `edge60_24`, `edge72_24`, `halton90_24`, `stagger90_24`, `new120_24`. Evaluate them with:
```bash
python pca_online/compare_layouts.py --frames 15,30,35,42
```
Result (4-frame mean): the default `new90_24` has the lowest AA seam-gradient error among 90-sample layouts (0.603/0.674 `/255`); `uniform90_24` is faster but visibly seamier; `new120_24` is cleanest (relL2 2.538%/2.651%) at 2.00×/1.86× interior speedup. See `.agents/docs/pca-24x24-sampling-layouts-report.md`.

## Files
- `tiles.txt`: Exact list of 308 non-pocket 20×20 felt tiles.
- `sampling.py`: Sample layouts (`old56` = 8×7 border-inclusive grid; `new70` = 40 perimeter + 30 interior).
- `pca_tiles_local_24.cpp` / `train_bases_24.py`: 24×24 halo (20×20 core + 2-px halo) sampler and trainer; also produces a `valid_mask` for corner pocket tiles.
- `fit_overlap.py`: 24×24 overlap + feather evaluator (still PNG, grid overlay, seam metrics, per-frame CSV/JSON).
- `compare_layouts.py`: Runs several sampling layouts through the 24×24 overlap pipeline and aggregates accept rate / relL2 / seam metrics / speedup.
- `pca_tiles_local_aa.cpp`: Per-tile local-light sampler (413 lights/tile with low-height local sources clamped inside the playing bed, 2×2 Box AA, static rail occlusion, exact `camera_receiver(camera_guide(..., 2))` ray alignment).
- `physics_ball150.py`: 1.5× ball diameter physics simulator (`R = 0.0428625 m`).
- `render_source.py`: 8-worker parallel source frame renderer (640×360, 32 spp, 46 frames).
- `train_bases.py`: Edge-weighted (`4×` edge lights, `0.5×` local lights) per-channel SVD trainer (`k = 20`).
- `fit_and_chart.py`: Strict online PCA (`k = 20`, 56 border-inclusive 8×7 uniform samples, Ridge `λ = 2e-3`, `th = 0.06`, no weave-blurring deblock, skipping outermost rail ring), WebP video encoder, and efficiency chart generator.
- `fit_glowing_glass.py`: Robust Trim-3 strict online PCA (`k = 20`, 56 samples, drop top 3 firefly outliers, `th = 0.040`, `Ridge = 2e-3`) for the moving glowing glass ball scene.
- `fit_s70.py`: Generic 46-frame runner for the 70-sample border-weighted layout (`--layout old56|new70`, `--trim`, `--threshold`), outputs still PNG (default frame 30), per-frame CSV, stats JSON, and efficiency chart; optional `--save-video` for WebP videos.
- `results/`: 46-frame WebP videos for the original 56-sample runs; still PNGs for 70-sample and 24×24 k=28 runs (`still-{main,glow}-s70-f0030.png`, `still-{main,glow}-24x24-k28-f0030.png`); efficiency charts; 46-frame / 4-frame stats JSON/CSV files (`fit_stats_24x24_k28_46frame.json`, `fit_stats_24x24_k28_4frame.json`, `layout_experiment.json`).

## Summary Metrics (46 frames, 640×360, 32 spp 8-bit PPM baseline; analytical ray-savings speedup)
- Default break angle: **74.66%** interior accept rate, **2.794%** display relL2, **64.20%** interior ray savings (**2.79×** analytical interior speedup, **1.30×** whole-frame speedup)
- `angle-up` (same untouched bases): **74.04%** accept rate, **2.848%** display relL2, **2.75×** analytical interior speedup
- `angle-down` (same untouched bases): **77.67%** accept rate, **2.795%** display relL2, **3.01×** analytical interior speedup
- Moving glowing glass ball 1 (same untouched bases, Robust Trim-3 `th = 0.040`, compiled with `-DACG_SCENE_LHF=1 -DACG_GLASS_CORE_GAIN=0.22f`): **62.91%** accept rate, **3.038%** display relL2, **54.10%** interior ray savings (**2.18×** analytical interior speedup, **1.24×** whole-frame speedup)
- New 70-sample border-weighted layout (`th = 0.045`, Trim-3): default angle **74.67%** / **2.775%** relL2 / **2.60×** interior speedup; glowing ball **69.85%** / **2.944%** / **2.36×**; per-tile border error reduced **12.5%–15.7%** vs old 56-point layout
- Final 24×24 halo + feather + k=28 + Ridge=2e-4 (`th = 0.047`), 46 frames: default angle **80.70%** / **2.671%** relL2 / **62.54%** interior ray savings (**2.67×** interior, **1.29×** whole-frame); glowing ball **75.46%** / **2.839%** / **58.48%** (**2.41×** interior, **1.26×** whole-frame)
- Full reports & figures: [`docs/README.md`](../docs/README.md), [`.agents/docs/project-experience-pca.md`](../.agents/docs/project-experience-pca.md), [`.agents/docs/pca-complete-journey-report.md`](../.agents/docs/pca-complete-journey-report.md), [`.agents/docs/pca-24x24-overlap-k28-report.md`](../.agents/docs/pca-24x24-overlap-k28-report.md), [`.agents/docs/pca-24x24-sampling-layouts-report.md`](../.agents/docs/pca-24x24-sampling-layouts-report.md), [`.agents/docs/pca-s70-border-sampling-report.md`](../.agents/docs/pca-s70-border-sampling-report.md), [`.agents/docs/final-pca-video-report.md`](../.agents/docs/final-pca-video-report.md), [`.agents/docs/final-glowing-glass-video.md`](../.agents/docs/final-glowing-glass-video.md)
