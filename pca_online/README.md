# Strict Online Local-Light PCA Pipeline (`pca_online/`, Experimental)

> **Scope note**: `pca_online/` is Haifeng Liu's experimental offline PCA training & 46-frame evaluation suite (separate from the canonical Wave-10 H100 real-time path-tracing benchmark). `train_bases.py` relies on an offline tile-sampling helper (`make_aa_maps`) generated during the offline PCA runs; all trained evaluation artifacts & 46-frame comparison videos are already archived in `pca_online/results/`.

This directory contains the final per-tile local-light PCA training, strict online reconstruction, and 46-frame video evaluation code + results (companion to `-DACG_SCENE_LHF=1` in root `scene.h`).

## Scene Profile (`-DACG_SCENE_LHF=1` in `scene.h`)
The root `scene.h` defaults to the canonical 9-ft official Wave-10 scene (`ACG_SCENE_LHF=0`). Compile with `-DACG_SCENE_LHF=1` to activate Haifeng's v15 presentation profile (or override individual macros):
- Four short edge line lights (`0.24 m` centered on the four rail midpoints, `ACG_EDGE_LIGHT_GAIN=1.50f`), full-BRDF primary NEE + diffuse secondary NEE.
- Weak overhead main area light (`ACG_MAIN_LIGHT_GAIN=0.21f`).
- 1.5× ball diameter (`ACG_BALL_RADIUS_SCALE=1.5f`, `radius = 0.0428625 m`, table cushion nose kept at `nominal_radius = 0.028575 m`).
- Four glass balls (`ACG_EXTRA_GLASS_BALLS=1`): slots `1, 6, 9, 14` (slots 1 and 14 use high-transparency clear glass `ior=1.45, absorption={0.06, 0.04, 0.06}`).
- Lifted felt background (`ACG_FELT_BG_GAIN=2.0f`).

### Build Commands (macOS / Linux)
```bash
# Tile local-light AA sampler
clang++ -O3 -std=c++17 -DACG_SCENE_LHF=1 -I. pca_online/pca_tiles_local_aa.cpp -o /tmp/pca_tiles_local_aa

# Real-time path tracing with Haifeng's LHF scene profile
./scripts/run_live_pt.sh mac --scene lhf
```

## Files
- `pca_tiles_local_aa.cpp`: Per-tile local-light sampler (413 lights/tile with low-height local sources clamped inside the playing bed, 2×2 Box AA, static rail occlusion, exact `camera_receiver(camera_guide(..., 2))` ray alignment).
- `physics_ball150.py`: 1.5× ball diameter physics simulator (`R = 0.0428625 m`).
- `render_source.py`: 8-worker parallel source frame renderer (640×360, 32 spp, 46 frames).
- `train_bases.py`: Edge-weighted (`4×` edge lights, `0.5×` local lights) per-channel SVD trainer (`k = 20`).
- `fit_and_chart.py`: Strict online PCA (`k = 20`, 56 border-inclusive 8×7 uniform samples, Ridge `λ = 2e-3`, `th = 0.06`, no weave-blurring deblock, skipping outermost rail ring), WebP video encoder, and efficiency chart generator.
- `results/`: Final 46-frame WebP videos for 3 break angles (`pca-online-k20-s56.webp` + `source-rt.webp`, `pca-angle-up.webp` + `source-angle-up.webp`, `pca-angle-down.webp` + `source-angle-down.webp`), `efficiency-comparison.png`, `fit_stats.json`, `fit_per_frame.csv`, `training_summary.json`.

## Summary Metrics (46 frames, 640×360, 32 spp)
- Default break angle: **74.66%** interior accept rate, **2.794%** relL2, **64.20%** interior ray savings (**2.79×** interior speedup, **1.30×** whole-frame speedup)
- `angle-up` (same untouched bases): **74.04%** accept rate, **2.848%** relL2, **2.75×** interior speedup
- `angle-down` (same untouched bases): **77.67%** accept rate, **2.795%** relL2, **3.01×** interior speedup
- Full report: `.agents/docs/final-pca-video-report.md`
