# Strict Online Local-Light PCA Pipeline (`pca_online/`)

This directory contains the final per-tile local-light PCA training, strict online reconstruction, and 46-frame video evaluation code + results (companion to the updated root `scene.h`).

## Scene Changes in `scene.h`
- Four short edge line lights (`0.24 m` centered on the four rail midpoints, `ACG_EDGE_LIGHT_GAIN=1.50f` at compile time), full-BRDF primary NEE + diffuse secondary NEE.
- Weak overhead main area light (`ACG_MAIN_LIGHT_GAIN=0.21f` at compile time).
- 1.5× ball diameter (`radius = 0.0428625 m`, table cushion nose kept at `nominal_radius = 0.028575 m`).
- Four glass balls: slots `1, 6, 9, 14` (slots 1 and 14 use high-transparency clear glass `ior=1.45, absorption={0.06, 0.04, 0.06}`), with `edge_light_direct_diffuse` and `glass_core_point_direct_diffuse` included inside `trace_bounce_loop`.
- Glowing center point light inside transparent glass ball 1 (`ACG_GLASS_CORE_SLOT=1`, `ACG_GLASS_CORE_GAIN=0.22f`, visible luminous core radius `0.22 * R`).

## End-to-End Reproduction on Another Machine

### 1. Compile the renderer and local-light PCA sampler
On Linux / macOS (`g++` or `clang++`):
```bash
g++ -O2 -std=c++17 -I . -DACG_EDGE_LIGHT_GAIN=1.50f -DACG_MAIN_LIGHT_GAIN=0.21f -DACG_GLASS_CORE_SLOT=1 -DACG_GLASS_CORE_GAIN=0.22f -x c++ render.cu -o render_live
g++ -O2 -std=c++17 -I . -DACG_EDGE_LIGHT_GAIN=1.50f pca_online/pca_tiles_local_aa.cpp -o pca_online/pca_tiles_local_aa
```
On Windows (MSVC x64 Developer Command Prompt):
```cmd
cl /nologo /O2 /std:c++17 /EHsc /utf-8 /TP /I . /DACG_EDGE_LIGHT_GAIN=1.50f /DACG_MAIN_LIGHT_GAIN=0.21f /DACG_GLASS_CORE_SLOT=1 /DACG_GLASS_CORE_GAIN=0.22f render.cu /Fe:render_live.exe
cl /nologo /O2 /std:c++17 /EHsc /utf-8 /TP /I . /DACG_EDGE_LIGHT_GAIN=1.50f pca_online\pca_tiles_local_aa.cpp /Fe:pca_online\pca_tiles_local_aa.exe
```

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

## Files
- `tiles.txt`: Exact list of 308 non-pocket 20×20 felt tiles.
- `pca_tiles_local_aa.cpp`: Per-tile local-light sampler (413 lights/tile with low-height local sources clamped inside the playing bed, 2×2 Box AA, static rail occlusion, exact `camera_receiver(camera_guide(..., 2))` ray alignment).
- `physics_ball150.py`: 1.5× ball diameter physics simulator (`R = 0.0428625 m`).
- `render_source.py`: 8-worker parallel source frame renderer (640×360, 32 spp, 46 frames).
- `train_bases.py`: Edge-weighted (`4×` edge lights, `0.5×` local lights) per-channel SVD trainer (`k = 20`).
- `fit_and_chart.py`: Strict online PCA (`k = 20`, 56 border-inclusive 8×7 uniform samples, Ridge `λ = 2e-3`, `th = 0.06`, no weave-blurring deblock, skipping outermost rail ring), WebP video encoder, and efficiency chart generator.
- `fit_glowing_glass.py`: Robust Trim-3 strict online PCA (`k = 20`, 56 samples, drop top 3 firefly outliers, `th = 0.040`, `Ridge = 2e-3`) for the moving glowing glass ball scene.
- `results/`: Final 46-frame WebP videos (3 non-glowing break angles + moving glowing glass ball 1), efficiency charts, and summary JSON/CSV files.

## Summary Metrics (46 frames, 640×360, 32 spp)
- Default break angle: **74.66%** interior accept rate, **2.794%** relL2, **64.20%** interior ray savings (**2.79×** interior speedup, **1.30×** whole-frame speedup)
- `angle-up` (same untouched bases): **74.04%** accept rate, **2.848%** relL2, **2.75×** interior speedup
- `angle-down` (same untouched bases): **77.67%** accept rate, **2.795%** relL2, **3.01×** interior speedup
- Moving glowing glass ball 1 (same untouched bases, Robust Trim-3 `th = 0.040`): **62.91%** accept rate, **3.038%** relL2, **54.10%** ray savings (**2.18×** interior speedup, **1.24×** whole-frame speedup)
- Full reports: `.agents/docs/pca-complete-journey-report.md` (complete journey + 12 figures), `.agents/docs/final-pca-video-report.md`, `.agents/docs/final-glowing-glass-video.md`
