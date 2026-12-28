# Analytical Billiards Path Tracing — Real-Time CUDA/C++ Renderer & Dual-Engine Live Studio

[![Project Website](https://img.shields.io/badge/GitHub%20Pages-Live%20Interactive%20Showcase-0b6b4f?style=flat-square)](https://yyyyxh998244353.github.io/acg-billiards-rendering/)
[![CUDA sm_90](https://img.shields.io/badge/NVIDIA%20H100-144.1%20FPS%20%7C%20720p60-76b900?style=flat-square)](.agents/docs/blueprint-optimizations.md)
[![C++17 / ARM64 NEON](https://img.shields.io/badge/Apple%20M5%20Pro-106.2%20FPS%20Live%20PT-1d4ed8?style=flat-square)](#3-launch-dual-engine-live-studio-webgl-2--live-pipe-path-tracing)

> **Tsinghua Advanced Computer Graphics (ACG 2026) — Topic 1 (Image Rendering)**
>
> **Authors**: Xinhe Yang (`yyyyxh329@outlook.com`) & Haifeng Liu (`lhf25@mails.tsinghua.edu.cn`)
>
> **Live Interactive Project Page (with zero-server 60 FPS WebGL 2 Billiards Simulator & Interactive Ablation Explorer)**:
> https://yyyyxh998244353.github.io/acg-billiards-rendering/

Zero-mesh, zero-external-texture **analytical 9-foot tournament billiards path tracer** written from scratch in dual-target **C++17 / CUDA (`sm_90`)** with deterministic rigid-body break physics (`physics.py` / `live_physics.py`), **Wave-10 real-time SVGF + dual-stream H100 path tracing**, full **Topic-1 optical & stylized rendering suite**, and a **Dual-Engine Live Studio** (`WebGL 2` 60 FPS free-camera + live persistent C++/CUDA `--live-pipe` path-tracing stream).

---

## Key Measured Results

### Final Real-Time H100 Path Tracing & Online 24×24 PCA Summary

| Workload / Mode | Hardware | Resolution & Setting | Measured Speed | Quality / Notes |
|---|---|---|---:|---|
| **4-Glass + 4-LED Real-Time (`balanced`, default)** | NVIDIA H100 PCIe (`sm_90`, 0 RT Cores) | 1280×720 · 13-kernel zero-spill Wavefront + 1.12 ms SVGF/KPCN2 | **62.5 FPS** (`16.0 ms`) | **47.20 dB** vs 4096-spp GT · **67×** faster than unoptimized 32-spp GPU (`0.90 FPS`) · **3.3×** over unoptimized 2-spp GPU (`18.9 FPS`) |
| **4-Glass + 4-LED Real-Time (`fast`)** | NVIDIA H100 PCIe | 1280×720 · real-time | **92.2 FPS** (`10.8 ms`) | **46.59 dB** vs 4096-spp GT · **4.9×** over unoptimized 2-spp GPU |
| **Classic Overhead-Lit Real-Time (`balanced` / `fast`)** | NVIDIA H100 PCIe | 1280×720 · real-time | **111.6 – 152.0 FPS** | **200×+** over initial 8-core CPU (`0.8 FPS`) · **3.3–4.4×** over initial 2-spp GPU (`34.2 FPS`) |
| **Strict Online 24×24 Feathered PCA (`pca_online/`)** | 46-frame dynamic break (`640×360`, 32 spp) | `k=28`, `new90_24` (90 px/tile), Trim-3, `Ridge=2e-4`, `2 px` feather | **2.67×** felt ray speedup (`1.29×` full-frame) | **80.70%** accept · **2.671%** relL2 · AA seam grad `0.611 / 255` · Moving glowing glass (zero retrain): **75.46%** / **2.839%** / **2.41×** felt |

### Canonical Overhead-Lit Reference Benchmark (`92ed6c9`)

All benchmarks use canonical deterministic break physics (`--seed 42`) and independent dual-stream 1024-spp ground truth (`ref_1024_ab/{A,B}`) for unbiased Noise-Free RMSE (`NF-RMSE`) and temporal flicker evaluation.

| Mode / Workload | Hardware | Resolution & SPP | Frame Time / FPS | Image Quality / Parity |
|---|---|---|---:|---|
| **C0 Raw Baseline** (2 spp, no SVGF) | NVIDIA H100 PCIe | 1280×720 · 2 spp | 29.21 ms (**34.2 FPS**) | NF-RMSE `0.02186` |
| **Wave-10 Fast (`C4`)** | NVIDIA H100 PCIe | 1280×720 · 1 spp | 7.03 ms (**142.2 FPS**, peak **144.1 FPS**) | NF-RMSE `0.00334` (**MSE −97.7%**) |
| **Wave-10 Main (`C3`, Frozen Ref)** | NVIDIA H100 PCIe | 1280×720 · nominal 2 spp (`avg ~1.20/frame`) | 8.15 ms (**122.7 FPS**) | NF-RMSE `0.00301` (**MSE −98.1%**, Flicker `0.00248`) |
| **Wave-10 Main + SAH BVH (`L04`)** | NVIDIA H100 PCIe | 1280×720 · nominal 2 spp (`avg ~1.20/frame`) | 7.88 ms (**127.0 FPS**, **−3.4% time**) | NF-RMSE `0.00301` (**+0.0% lossless**) |
| **Wave-10 HQ (`C5`, No Amortize)** | NVIDIA H100 PCIe | 1280×720 · nominal 2 spp | 10.93 ms (**91.5 FPS**) | NF-RMSE **`0.00260`** (**MSE −98.6%**, record; `0.999×` efficiency parity vs `C3`) |
| **Wave-10 1080p Real-Time** | NVIDIA H100 PCIe | 1920×1080 · 1–2 spp | 14.10–16.21 ms (**61.7–70.9 FPS**) | Real-time 1080p60 path tracing |
| **Live Studio `--live-pipe` (H100 `i5`, `-c 8`)** | NVIDIA H100 PCIe | 1280×720 / 1080p · 1 spp (Fast, `bvh=sah`) | **83.35 FPS** (720p, `p50_e2e 17.93 ms`) · **46.41 FPS** (1080p) | `v1.0.3-oral` 2-stage async 4:4:4 JPEG (`138 KB`, single-client HTTP MJPEG; GPU `7.12 ms / 140.4 FPS`) |
| **Live Studio `--live-pipe` (CPU)** | Apple M5 Pro | 960×540 · 1 spp (Fast, 15-core OpenMP) | **106.2 FPS** (Canonical) · **53.7 FPS** (LHF 4-glass) | `v1.0.3-oral` 2-stage async 4:4:4 JPEG (`74 KB`, ARM64 NEON + 2D Strip LPT) |
| **Offline 4K Hero Still** | NVIDIA H100 PCIe | 3840×2160 · 2048 spp | **281.59 s** (17B primary paths) | Unbiased full-path reference (glass caustics, wood grain, felt weave) |
| **Offline 1080p30 Cinema Replay** | NVIDIA H100 PCIe | 1920×1080 · 48 spp · 180f | **1.727 s/frame** (`310.6 s` total) · H.264 BT.709 | Full-material 6-second tournament break sequence |

### 19-Configuration Leave-One-Out Ablation on H100 (`92ed6c9`, 720p, `--seed 42`)

Removing each Wave-10 subsystem individually from the frozen main checkpoint **`C3` (`8.15 ms / 122.7 FPS`, `NF-RMSE 0.00301`)** proves every active component earns its place:

| Ablation ID | Change vs `C3` | Time (ms) | Δ Time | FPS | NF-RMSE (`×1e-3`) | Δ NF-RMSE | Key Subregion Attribution |
|---|---|---:|---:|---:|---:|---:|---|
| `C0_raw_2spp` | Raw 2-spp baseline (no SVGF) | 29.21 | +258.4% | 34.2 | 21.86 | +627.0% | Unfiltered MC baseline |
| `C1_def_svgf_2spp` | Raw 2-spp + default GPU-SVGF | 29.89 | +266.6% | 33.5 | 17.95 | +496.9% | Default SVGF (MSE −32.6% vs C0) |
| **`C3_w10_main_2spp`** | **Frozen Main Checkpoint (nominal 2 spp, `avg ~1.20`)** | **8.15** | **0.0%** | **122.7** | **3.01** | **0.0%** | Felt `1.86` · Timber `2.85` · Floor `2.71` · Ball `4.98` |
| `C4_w10_fast_1spp` | Wave-10 Fast preset (1 spp) | 7.03 | −13.7% | 142.2 | 3.34 | +10.9% | MSE −97.7% vs C0 (`t60` peak `6.94 ms / 144.1 FPS`) |
| `C5_w10_hq_2spp` | Wave-10 HQ preset (no amortize) | 10.93 | +34.0% | 91.5 | **2.60** | **−13.4%** | Record MSE −98.6% vs C0, Flicker `0.00232` |
| `L01_no_sample_split` | Disable Dual-Stream Split | 13.57 | **+66.5%** | 73.7 | 3.01 | **−0.005%** | Statistically equivalent H100 warp-coherence speedup |
| `L02_no_amortize` | Disable 4-Phase Amortize | 9.78 | **+20.0%** | 102.3 | 2.74 | −9.0% | Saves 20% time with small bias trade-off |
| `L03_no_rt_adaptive` | Disable RT-Adaptive SPP | 14.24 | **+74.7%** | 70.2 | 4.37 | **+45.5%** | #1 Win-Win: Ball `9.50`, Flicker `+117.0%` |
| `L04_sah_bvh` | Enable `auto` + Exact SAH BVH | **7.88** | **−3.4%** | **127.0** | **3.01** | **+0.0%** | Optional H100 traversal speedup (`+3.5%` FPS) |
| `L05_no_analytic_penumbra` | Disable Hybrid Penumbra | 8.39 | **+2.9%** | 119.2 | 3.34 | **+11.2%** | Win-Win analytic soft shadows |
| `L06_no_selective_rr` | Disable Selective CS-RR | 11.80 | **+44.8%** | 84.7 | 2.79 | −7.3% | Cuts deep-bounce cost by 45% |
| `L07_no_direct_split` | Disable `ds=4` Direct Split | 7.66 | −6.1% | 130.6 | 4.61 | **+53.3%** | Felt `3.80` (**+318% MSE**) |
| `L08_no_glass_split` | Disable Glass Split | 7.69 | −5.6% | 130.0 | 4.33 | **+43.9%** | Ball `8.41`, Flicker `+100.8%` |
| `L09_no_oracles` | Disable Certified Oracles | 7.99 | −2.0% | 125.2 | 4.82 | **+60.3%** | Timber `7.02` (**+506% MSE**) |
| `L10_no_area_cv` | Disable Arvo-Stokes Area CV | 8.04 | −1.4% | 124.4 | 3.42 | **+13.7%** | Felt `2.66` (**+104% MSE**) |
| `L11_no_stbn` | Disable Primary/Bounce STBN | 7.97 | −2.2% | 125.5 | 3.45 | **+14.8%** | Blue-noise error-to-high-freq shaping |
| `L12_no_sp4` | Disable `sp=4` Wake/Halo | 8.10 | −0.7% | 123.5 | 3.21 | **+6.8%** | Flicker `+15.6%` |
| `L13_no_ball_reproj` | Disable Ball Motion Reproj | 8.12 | −0.4% | 123.2 | 3.22 | **+6.9%** | Flicker `+19.2%` |
| `L14_no_svgf` | Disable GPU SVGF (+ dependent RT-adaptive & amortize) | 14.30 | +75.4% | 69.9 | 16.38 | **+444.9%** | Tears down `prev_hist` temporal scaffold; Flicker `+823.0%` |

Full data & methodology: [`.agents/docs/blueprint-optimizations.md` (Section 17)](.agents/docs/blueprint-optimizations.md).

---

## Quick Start

### 1. Build & Render on CPU (macOS Apple Silicon / Linux x86-64)

```sh
# macOS (ARM64 NEON, OpenMP optional) or Linux (add -fopenmp)
c++ -O3 -std=c++17 -x c++ render.cu -o render_live

# Deterministic tournament break physics (--seed 42 is canonical)
python3 physics.py outputs/first-look --seed 42 --fps 30 --frames 0 27

# Render frame 27 (stage 2 = full materials + point & area lights + analytical table)
./render_live 2 640 360 16 outputs/first-look/f27.ppm 0 outputs/first-look/after.txt
```

### 2. Build & Run Real-Time Wave-10 on NVIDIA H100 (`sm_90`)

```sh
nvcc -O3 -std=c++17 -arch=sm_90 --use_fast_math -Xcompiler -fopenmp \
  -DACG_CUDA_MIN_BLOCKS=3 render.cu -o render_gpu

# Wave-10 Main (720p60, 2 spp, ~122.7 FPS; add ACG_BVH=auto ACG_BVH_SAH=1 for 127.0 FPS)
ACG_CUDA_SVGF=1 ACG_CUDA_SAMPLE_SPLIT=1 ACG_SVGF=2 ACG_SVGF_LEVELS=2 \
ACG_SVGF_STEP_BASE=3 ACG_SVGF_KERNEL=3 ACG_SVGF_SEPARABLE=1 ACG_SVGF_FP16=1 \
ACG_SVGF_SPEC_DEMOD=2 ACG_SVGF_DIRECT_SPLIT=4 ACG_SVGF_STATIC_CAP=1 \
ACG_SVGF_STATIC_ALPHA_MIN=0.05 ACG_SVGF_STATIC_PENUMBRA=4 ACG_SVGF_ADAPTIVE_LEVELS=5 \
ACG_SVGF_GLASS_TEMPORAL=1 ACG_SVGF_BALL_TEMPORAL=1 ACG_SVGF_BALL_REPROJ=5 \
ACG_RT_ADAPTIVE=2 ACG_RT_GLASS_HALO=2 ACG_RT_BALL_ADAPT=4 ACG_RT_DISOCCLUDE=2 \
ACG_RT_WAKE_SPP=4 ACG_RT_STATIC_BALL_SPP=4 ACG_RT_GLASS_SPP=8 ACG_RT_BALL_SPP=8 \
ACG_RT_AMORTIZE=5 ACG_PRIMARY_NEE=2 ACG_INDIRECT_NEE=2 ACG_ANALYTIC_MODE=hybrid \
ACG_PENUMBRA_CLIP=1 ACG_UNOCC_AREA_SPP=2 ACG_GLASS_SPLIT=3 ACG_FLUX_NEE=1 \
ACG_AREA_STRATIFY=1 ACG_ANALYTIC_STRATIFY=1 ACG_ANALYTIC_AREA_CV=2 \
ACG_UNOCC_TIMBER=6 ACG_UNOCC_CUSHION=2 ACG_UNOCC_FLOOR=2 ACG_STBN=1 \
ACG_BOUNCE_STBN=1 ACG_TEMPORAL_SEED_ROTATE=1 ACG_RR_START=0 ACG_RR_MODE=4 \
  ./render_gpu 2 1280 720 2 outputs/w10_rt.ppm 0 outputs/first-look/after.txt
```

### 3. One-Command Real-Time Path Tracing Live Demo (MacBook CPU & H100 CUDA)

The live server defaults to **genuine Wave-10 C++/CUDA Monte Carlo Path Tracing (`--engine pt`)** with **zero silent fallback to WebGL 2 raster**. Inside the UI, click **`降噪: Wave-10 SVGF`** (or press `D`) to toggle live between **raw un-denoised 1–2 spp Monte Carlo noise** and **Wave-10 SVGF**, or switch between `极速 1spp` / `均衡 2spp` / `精修 HQ`.

#### Local Apple Silicon / Linux CPU (auto-detects Homebrew `libomp` OpenMP + `uv` Pillow ~74 KB 4:4:4 JPEG + 2-stage async pipeline)
```sh
# Canonical 9-ft official Wave-10 scene (960x540, 106.2 FPS end-to-end live JPEG stream on M5 Pro)
./scripts/run_live_pt.sh mac --preset fast

# Haifeng's v15 LHF presentation scene (1.5x balls, 4 glass balls, 0.24 m edge line lights; 53.7 FPS on M5 Pro)
./scripts/run_live_pt.sh mac --scene lhf
```
Then open `http://127.0.0.1:8765/`.

#### Remote NVIDIA H100 (`sm_90`, `v1.0.3-oral` 2-stage async JPEG `--live-pipe` on `i5` with Slurm `--cpus-per-task=8`, `bvh=sah`, single-client HTTP MJPEG): Canonical 720p Fast **83.35 FPS** (+40.6% vs serial `59.30 FPS`, `138 KB` JPEG, `p50_e2e 17.93 ms`, GPU `7.12 ms / 140.4 FPS`), 1080p Fast **46.41 FPS** (+48.0% vs `31.36 FPS`); LHF 4-glass 720p Fast **56.02 GPU FPS** (`17.85 ms`, +39.2% vs `24.84 ms`) / **43.83 HTTP FPS** (+44.2% vs `30.40 FPS`), Balanced **43.11 HTTP FPS** (`sRGB RMSE 0.02000` vs 256-spp GT)
```sh
# 0. (Optional on Slurm login node i1 — 0 GPU sec!) Pre-cache CUDA 12.8 + sm_90 binary + Pillow wheel in shared NFS:
./scripts/run_live_pt.sh h100 --bootstrap-cuda --build-only --res 1280x720 --bvh sah

# 1. On the H100 node (allocate -c 8 host CPUs so async JPEG encoding never contends with OpenMP; starts in 0.26 s when pre-cached!):
#    srun -p compute -w i5 --gres=gpu:h100:1 --cpus-per-task=8 --pty bash
./scripts/run_live_pt.sh h100 --bootstrap-cuda --res 1280x720 --bvh sah

#    Or Haifeng's v15 LHF scene (1.5x balls, 4 glass balls, 4 rail-midpoint edge line lights):
./scripts/run_live_pt.sh h100 --scene lhf --res 1280x720 --bvh sah

# 2. On your MacBook (map to local port 8766 to avoid colliding with local Mac :8765, then visit http://127.0.0.1:8766/):
ssh -N -J i1 -L 8766:127.0.0.1:8765 i5
```

> **Open Live Interfaces** (`live_server.py` + `render.cu` + `scripts/run_live_pt.sh`):
> - `render --print-build-info` exposes compile-time `backend`, `openmp`, `scene`, `ball_radius_m`, `ball_scale`, `glass_slots`, and light gains as JSON (single source of truth; `live_server.py` auto-syncs `live_physics.Simulation(ball_scale=...)`).
> - CLI & script knobs: `live_server.py` (`--engine auto|pt|webgl`, `--pt-preset fast|balanced|hq`, `--pt-bvh scan|sah`, `--pt-denoise on|off`, `--pt-width`, `--pt-height`, `--pt-spp`, `--pt-env ACG_KEY=VAL`, plus `ACG_LIVE_PIPELINE=0` to disable the 2-stage async JPEG encoder for A/B testing); `scripts/run_live_pt.sh` (`--scene canonical|lhf`, `--port`, `--host`, `--denoise`, `--build-only`, `--rebuild`).
> - HTTP/JSON endpoints: `GET /pt/stats` (separating `render_fps`, `delivered_fps`, `encoding`, and `avg_frame_kb`, with `render_ms` trace-exclusive and `svgf_ms` separate), `GET /pt/stream` (MJPEG), `GET /pt/frame` (single snapshot), `POST /control` (`set_pt_preset`, `set_pt_denoise`, `break_now`, `toggle_pause`, `set_mode`, `set_speed`).
> - Explicit WebGL 2 raster hybrid preview remains available via `?engine=webgl` or the UI toggle (`WebGL 2 光栅预览（非光追）`, hidden under strict `--engine pt`) for free-camera / movable-light comparison.

### 4. Haifeng's LHF Presentation Profile (`-DACG_SCENE_LHF=1`), Opt-In Glowing Glass Core & Self-Contained 24×24 Online PCA (`pca_online/`, `docs/`)

`scene.h` defaults to `ACG_SCENE_LHF=0` and `ACG_GLASS_CORE_GAIN=0.0f` (guaranteed 0-byte identical to the frozen `v1.0.3-oral` canonical 9-ft official benchmark via compile-time `if constexpr`: Mac CPU 5-frame SHA-256 `e8d2635e...`, H100 CUDA `sm_90` `733468cd...`). Compiling with `-DACG_SCENE_LHF=1` activates Haifeng Liu's presentation scene (1.5× ball diameter `0.0428625 m`, pocketless `box` table physics matching `physics_ball150.py`, 4 glass balls `{1, 6, 9, 14}` with independent SVGF temporal caps, 4 × `0.24 m` rail-midpoint short line lights `ACG_EDGE_LIGHT_GAIN=1.50f` with facing cull + `visibility_to_light` + unbiased 1-of-4 secondary-bounce NEE, overhead `ACG_MAIN_LIGHT_GAIN=0.21f`, lifted felt `ACG_FELT_BG_GAIN=2.0f`). Adding `-DACG_GLASS_CORE_GAIN=0.22f` (default `0.0f`) activates the glowing center core (`r=0.22*R`) inside glass ball 1.

[`pca_online/`](pca_online/README.md) is **fully self-contained** (`tiles.txt` 308 tiles, `pca_tiles_local_24.cpp`, `train_bases_24.py`, `sampling.py`, `fit_overlap.py`, `compare_layouts.py`, plus historical 20×20 scripts) for 46-frame `640×360, 32 spp` strict online PCA evaluation (separate from the real-time H100 wavefront benchmarks):
- **Final 24×24 overlapping halo + 2-px feather (`k=28`, `new90_24` 90 samples = 48 border + 42 interior, Trim-3, `Ridge=2e-4`, `th=0.047`)**:
  - Default break angle (46 frames): **80.70%** interior accept / **2.671%** display relL2 / **62.54%** interior ray savings (**2.67×** felt ray speedup, **1.29×** full-frame), AA seam gradient error `0.611 / 255` (`-15.4%` vs 70-sample non-overlapping).
  - Moving glowing glass ball 1 (same untouched bases, zero retraining, 46 frames): **75.46%** interior accept / **2.839%** display relL2 / **58.48%** interior ray savings (**2.41×** felt ray speedup, **1.26×** full-frame), AA seam gradient error `0.688 / 255`.
- **Historical 20×20 56-sample 3-angle baseline** (`k=20`, Ridge `λ=2e-3`): default `74.66%` (`2.79×`), `angle-up` `74.04%` (`2.75×`), `angle-down` `77.67%` (`3.01×`).
- Implementation-grade technical report, project write-up & 36 figures: [`.agents/docs/pca-final-implementation-report.md`](.agents/docs/pca-final-implementation-report.md), [`.agents/docs/project-experience-pca.md`](.agents/docs/project-experience-pca.md), [`docs/README.md`](docs/README.md), and [`docs/figures/36-before-after-pca.png`](docs/figures/36-before-after-pca.png).

### 5. Opt-In Topic-1 Optical & Stylized Modes

All Topic-1 extras default to `0` so baseline rendering remains bit-exact (`0`-byte diff):

| Feature | Environment Toggle | Implementation |
|---|---|---|
| Disney Principled BSDF & Multi-Layer Clearcoat | `ACG_PRINCIPLED=1` | `topic1_extras.h` |
| 10-Level Analytical Mipmap + Footprint Filter | `ACG_MIPMAP=1` (`ACG_MIPMAP_L0=1` ablation) | `topic1_extras.h` |
| Procedural 256×128 HDR Environment Skybox (Exact Solid-Angle 2D-CDF IS) | `ACG_HDR_ENV=1` (`2`=BSDF control) | `topic1_extras.h` |
| MIS Ablation (`0`=Veach Power Heuristic β=2 MIS, `1`=BSDF-only, `2`=NEE-only) | `ACG_MIS_ABLATE=0\|1\|2` | `topic1_extras.h` |
| 3D Random-Walk RGB Subsurface Scattering (Exit-NEE Hero-MIS) | `ACG_SSS=1` (RGB) / `2` (Mono) | `topic1_extras.h` |
| Homogeneous & 3D Domain-Warped fBM Inhomogeneous Volume | `ACG_VOL_HOMO=1` / `ACG_VOL_INHOMO=1` | `topic1_extras.h` |
| Physical Cauchy Spectral Dispersion (`380–700 nm`) | `ACG_DISPERSION=1` | `topic1_extras.h` |
| 4-Band Toon / Cel Shading + 3×3 Depth/Normal Sobel & 4-Neighbor ID Ink | `ACG_TOON=1` | `topic1_extras.h` |
| Continuous-Shutter Motion Blur Interpolation | `ACG_MOTION_INTERP=1` | `render.cu`, `scene.h` |
| Exact Sweep Surface Area Heuristic (SAH) Ball BVH | `ACG_BVH=auto ACG_BVH_SAH=1` | `ball_bvh.h` |

### 6. Run Verification & Regression Tests

```sh
# 1. C++17 + CUDA-Emu full regression suite (geometry, SVGF, CV, oracles, Topic-1, Wave-10)
clang++ -O2 -std=c++17 -DACG_CUDA_EMU -fsanitize=address,undefined -Wall -Wextra \
  check_soft_intervals.cpp -o /tmp/check_tests && /tmp/check_tests

# 2. Live physics, HTTP/SSE/MJPEG server, 2-stage pipeline, env-scrubbing, and --live-pipe wire protocol tests (40/40)
ACG_LIVE_PT_BIN=./render_live python3 -m unittest -v test_live_physics.py
```

---

## Official Topic-1 Rubric Coverage (15 + 10 = 25/25 per Author, Zero Overlap)

- **Shared Mandatory Red Items (`B1–B10`, 15 pts)**: Diffuse/specular path tracing (`scene.h`), analytical zero-mesh 9-ft billiards scene, stackless static + dynamic Ball BVH (`ball_bvh.h`), transmissive glass balls 6 & 9 (`glass_bounce`/`glass_attenuation`), procedural rolling UV/color textures (`ball_finishes.h`), IS + selective RR, thin-lens DoF (`ACG_DOF_APERTURE`), multi-shutter & continuous motion blur (`ACG_MOTION_INTERP`), stochastic unbiased 3-state non-binary alpha screen (`0 / 0.65 / 1.0` coverage), point + area dual lights (`ACG_LIGHT_MASK`) & stratified AA.
- **Xinhe Yang Formal Optional Claim (10 / 10 pts)**: `O2` Exact-Sweep SAH BVH (`2`) + `O3` Disney Principled BSDF (`2`) + `O6` 10-Level Adaptive Mipmap (`2`) + `O7` Veach Power Heuristic $\beta=2$ MIS (`2`) + `O13` 256×128 Spherical Solid-Angle 2D-CDF HDR Skybox (`2`) = **10 pts** *(backup: `O4` standalone dielectric clearcoat varnish `scene.h::varnish`, `2 pts`)*.
- **Haifeng Liu Formal Optional Claim (10 / 10 pts)**: `O10` 3D Random-Walk RGB SSS (`3`) + `O11` Cauchy Spectral Dispersion (`2`) + `O8/O9` Homogeneous & Inhomogeneous fBM Volume (`2`) + `O14` Continuous 16-Ball Rigid-Body Physics Simulation (`2`) + `O1` Scene Aesthetics (`1`) = **10 pts** *(backups: `O12` 4-Band Toon + Sobel/ID Ink `2 pts`, `O5` Normal/Height & Roughness Relief Maps `2 pts`)*.

---

## Architecture, Module Ownership & Progressive Branch Roadmap

This repository was developed collaboratively by **Xinhe Yang** and **Haifeng Liu**. To make code review and TA module inspection effortless, the confirmed-effective features are organized as a clean, sequential, cumulatively compiling branch chain from `origin/main` (`9753b63`) — while preserving the untouched original experimental checkpoints as annotated tags (`archive/wave10-measured` @ `92ed6c9`, `archive/pre-reorg-34cec6b` @ `34cec6b`).

> **Note on shared integration headers**: Both authors integrate their modules into `scene.h`, `render.cu`, `topic1_extras.h`, and `check_soft_intervals.cpp`. Module ownership below identifies primary authorship of each self-contained subsystem and its corresponding branch.

| Progressive Branch | Primary Author | Confirmed-Effective Scope |
|---|---|---|
| `feat/01-core-renderer-and-bvh` | **Xinhe Yang** (`yyyyxh329@outlook.com`) | Analytical 9-ft table geometry, procedural finishes (`ball_finishes.h`), primary Sobol/STBN sampling (`primary_sampling.h`), Ball BVH (`ball_bvh.h`), `sequence.h`, `run.slurm` |
| `feat/02-physics-penumbra-and-adaptive` | **Haifeng Liu** (`lhf25@mails.tsinghua.edu.cn`) | Deterministic break physics (`physics.py`), replay & trajectory tooling (`preview_replay.py`, `bench_replay.py`), analytic soft intervals (`soft_intervals.h`), penumbra grid (`penumbra_grid.h`), pilot-variance adaptive sampling (`adaptive_sampling.h`), 2-bit temporal shadow reuse (`temporal_shadow.h`), `felt_pyramid.h`, `far_rail_filter.h`, `interpolate.h` |
| `feat/03-realtime-svgf-and-cpu-neon` | **Xinhe Yang** (`yyyyxh329@outlook.com`) | Zero-redundancy spatiotemporal SVGF (`svgf.h`: `ds=4`, `sp=4`, `br=5`, `amort=5`), ARM64 NEON SIMD & 2D Strip LPT scheduling, Arvo-Stokes & `RoomAnalyticCell` control variates (`indirect_cv.h`), certified Timber/Cushion/Floor visibility oracles |
| `feat/04-topic1-rendering-and-sah` | **Xinhe Yang** (`yyyyxh329@outlook.com`) | Exact sweep SAH BVH (`ball_bvh.h`), Disney Principled BSDF, 10-level Mipmap, HDR 2D-CDF Skybox, and MIS ablation core (`topic1_extras.h`) |
| `feat/05-topic1-optics-and-stylization` | **Haifeng Liu** (`lhf25@mails.tsinghua.edu.cn`) | 3D Random-Walk RGB SSS (Exit-NEE Hero-MIS), homogeneous & 3D domain-warped fBM inhomogeneous volumes, Cauchy `380–700 nm` spectral dispersion, Toon + Sobel ink, continuous-shutter `ACG_MOTION_INTERP` |
| `feat/06-cuda-h100-wave10` | **Xinhe Yang** (`yyyyxh329@outlook.com`) | H100 `sm_90` dual-stream sample splitting (`ACG_CUDA_SAMPLE_SPLIT=1`), spin-free warp-aggregated 64-bit queue (`device_warp_atomic_add_u64`), GPU-resident G-Buffer/StaticSafe & `svgf_cuda.cuh`, `launch_map.h`, `ACG_CUDA_MIN_BLOCKS=3` |
| `feat/07-live-dual-engine-studio` | **Haifeng Liu** (`lhf25@mails.tsinghua.edu.cn`) | Dual-Engine Live Studio (`live_physics.py`, `live_server.py`, `live.html`, `live.js`), persistent `--live-pipe` binary streaming integration, `test_live_physics.py`, final README & 19-config ablation report |

---

## Documentation & Experimental Logs

- [`docs/README.md`](docs/README.md), [`.agents/docs/pca-final-implementation-report.md`](.agents/docs/pca-final-implementation-report.md) & [`.agents/docs/project-experience-pca.md`](.agents/docs/project-experience-pca.md) — Haifeng Liu's final 24×24 overlapping-halo strict online PCA implementation, 7-layout ablation, and 36 experiment figures (`docs/figures/`).
- [`.agents/docs/web-learning-submission.md`](.agents/docs/web-learning-submission.md) — Clean Spotlight showcase overview & Web Learning `<= 100 words` submission package.
- [`.agents/docs/blueprint-optimizations.md`](.agents/docs/blueprint-optimizations.md) — Waves 1–10 optimization architecture, Pareto curves, 16-subregion Bias²/Var analysis, and Section 17 19-config H100 ablation study.
- [`.agents/docs/h100-hybrid-sampling.md`](.agents/docs/h100-hybrid-sampling.md) — H100 offline 1080p30 cinema production & hybrid sampling records.
- [`PLAN.md`](PLAN.md) & [`EXPERIMENTS.md`](EXPERIMENTS.md) — Original design plan and early Phase 1–4 CPU/GPU baselines.

This repository is public for academic inspection and carries no open-source license.
