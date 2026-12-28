# Analytical Billiards Path Tracing

Tsinghua Advanced Computer Graphics (ACG 2026), Topic 1 (Image Rendering).
Authors: Xinhe Yang (`yyyyxh329@outlook.com`) and Haifeng Liu (`lhf25@mails.tsinghua.edu.cn`).

- Project page (embedded H100 real-time capture and interactive WebGL 2 preview): https://yyyyxh998244353.github.io/acg-billiards-rendering/
- Direct MP4 capture (NVIDIA H100, 720p, 4-glass + 4-LED, 62.5 FPS median render, 240 frames at 30 FPS / 8 s): https://yyyyxh998244353.github.io/acg-billiards-rendering/media/realtime_h100_62fps.mp4

This repository is a C++17 and CUDA (`sm_90`) analytical path tracer for a 9-foot billiards table with no external meshes or image textures. Table geometry, rail profiles, felt weave, wood grain, and ball markings are evaluated analytically or procedurally in code. The project includes deterministic rigid-body break physics (`physics.py`, `live_physics.py`), a 13-kernel zero-spill CUDA wavefront path tracer with a 1.12 ms SVGF and neural denoiser, a live HTTP MJPEG path-tracing server (`live_server.py`), and an offline-trained, online-reconstructed 24x24 local-light PCA pipeline (`pca_online/`).

## Measured results

All GPU timings were recorded on one NVIDIA H100 PCIe (`sm_90`, no hardware RT cores) with online PCA disabled (`ACG_PCA=0`) using deterministic `--seed 42` break trajectories. Quality numbers are PSNR against unbiased high-spp path-traced references; online PCA numbers are measured separately on the 32-spp 46-frame CPU dynamic break benchmark (`pca_online/`).

| Workload / Mode | Hardware | Resolution and setting | Measured speed | Quality and baseline comparison |
| --- | --- | --- | ---: | --- |
| 4-glass + 4-LED real-time (`balanced`, default) | NVIDIA H100 PCIe | 1280x720, 13-kernel wavefront + 1.12 ms SVGF/neural denoiser (`ACG_PCA=0`) | 62.5 FPS median (16.01 ms, 240-frame break); 61.3 FPS (16.31 ms, frame 60) | 47.20 dB PSNR vs 4096-spp reference on frame 60; 67x over unoptimized 32-spp GPU (0.93 FPS / 1080 ms), 3.3x over unoptimized 2-spp GPU (18.9 FPS) |
| 4-glass + 4-LED real-time (`fast`) | NVIDIA H100 PCIe | 1280x720, real-time wavefront (`ACG_PCA=0`) | 92.2 FPS (10.84 ms) | 46.59 dB PSNR vs 4096-spp reference; 4.9x over unoptimized 2-spp GPU |
| 4-glass + 4-LED real-time (`hq`) | NVIDIA H100 PCIe | 1280x720, real-time wavefront (`ACG_PCA=0`) | 34.2 FPS (29.23 ms) | 47.56 dB PSNR vs 4096-spp reference |
| Classic overhead-lit real-time (`balanced` / `fast`) | NVIDIA H100 PCIe | 1280x720, real-time wavefront (`ACG_PCA=0`) | 111.6 to 152.0 FPS (8.96 to 6.58 ms) | 52.21 / 51.31 dB PSNR vs 2048-spp reference; 3.3x to 4.4x over initial 2-spp GPU (34.2 FPS), and up to 179x to 207x at 152.0 FPS over initial 8-core CPU 2-spp baseline (1180 to 1362 ms) |
| Live MJPEG stream (`--live-pipe`, H100) | NVIDIA H100 PCIe (8 host CPUs) | 1280x720 / 1920x1080, `fast`, `bvh=sah`, 2-stage async 4:4:4 JPEG | 83.35 FPS (720p, p50 17.93 ms) / 46.41 FPS (1080p) overhead-lit; 43.83 FPS (`fast`) / 43.11 FPS (`balanced`) 4-glass + 4-LED at 720p | End-to-end single-client HTTP MJPEG delivery |
| Live MJPEG stream (`--live-pipe`, CPU) | Apple M5 Pro (15-core OpenMP) | 960x540, `fast`, ARM64 NEON + 2-stage async 4:4:4 JPEG | 106.2 FPS (overhead-lit) / 53.7 FPS (4-glass + 4-LED) | End-to-end local HTTP MJPEG stream (~74 KB/frame) |
| Strict online 24x24 feathered PCA (`pca_online/`) | 46-frame dynamic break | 640x360, 32 spp, `k=28`, `new90_24` (90 px/tile), Trim-3, `Ridge=2e-4`, 2-px feather | 2.67x felt ray speedup (1.29x full-frame) | 80.70% interior accept, 2.671% display relL2, AA seam grad 0.611 / 255 |
| Strict online 24x24 PCA on moving glowing glass ball 1 | 46-frame dynamic break | Same bases (zero retraining), `-DACG_GLASS_CORE_GAIN=0.22f` | 2.41x felt ray speedup (1.26x full-frame) | 75.46% interior accept, 2.839% display relL2, AA seam grad 0.688 / 255 |

## Optical modes

All optional modes below default to `0`, leaving the default build bit-exact. Most live in `topic1_extras.h`.

| Mode | Environment toggle | Source file |
| --- | --- | --- |
| Disney Principled BSDF and clearcoat | `ACG_PRINCIPLED=1` | `topic1_extras.h` |
| 10-level analytical mipmap and footprint filter | `ACG_MIPMAP=1` (`ACG_MIPMAP_L0=1` control) | `topic1_extras.h` |
| Procedural 256x128 HDR skybox with 2D-CDF importance sampling | `ACG_HDR_ENV=1` (`2` for BSDF-only control) | `topic1_extras.h` |
| MIS mode selection (0 = Veach power heuristic, 1 = BSDF only, 2 = NEE only) | `ACG_MIS_ABLATE=0\|1\|2` | `topic1_extras.h` |
| 3D random-walk subsurface scattering (RGB / monochrome) | `ACG_SSS=1` / `2` | `topic1_extras.h` |
| Homogeneous and 3D domain-warped fBM inhomogeneous volumes | `ACG_VOL_HOMO=1` / `ACG_VOL_INHOMO=1` | `topic1_extras.h` |
| Cauchy spectral dispersion (380-700 nm) | `ACG_DISPERSION=1` | `topic1_extras.h` |
| 4-band toon shading with Sobel and object-ID ink | `ACG_TOON=1` | `topic1_extras.h` |
| Continuous-shutter motion blur | `ACG_MOTION_INTERP=1` | `render.cu`, `scene.h` |
| Exact-sweep SAH ball BVH | `ACG_BVH=auto ACG_BVH_SAH=1` | `ball_bvh.h` |

## Quick start

### Live path tracing on macOS or Linux CPU

`scripts/run_live_pt.sh` builds the native OpenMP path tracer and starts `live_server.py` in `--engine pt` mode. Open `http://127.0.0.1:8765/` after startup; press `D` in the browser to toggle live between raw Monte Carlo output and denoised output.

```sh
# Classic overhead-lit 9-foot table (960x540)
./scripts/run_live_pt.sh mac --preset fast

# 4-glass + 4-LED presentation scene (-DACG_SCENE_LHF=1)
./scripts/run_live_pt.sh mac --scene lhf
```

### Live path tracing on NVIDIA H100 (`sm_90`)

Allocate at least 8 host CPU cores so the 2-stage async JPEG encoder does not compete with OpenMP host prep.

```sh
# Optional: pre-cache CUDA 12.8 toolchain and sm_90 binary on a login node
./scripts/run_live_pt.sh h100 --bootstrap-cuda --build-only --res 1280x720 --bvh sah

# On an H100 node: start the 4-glass + 4-LED live server (use --scene canonical for overhead-lit)
./scripts/run_live_pt.sh h100 --scene lhf --res 1280x720 --bvh sah

# Forward to a local machine and open http://127.0.0.1:8766/
ssh -N -L 8766:127.0.0.1:8765 <h100-host>
```

Useful runtime endpoints on `live_server.py`: `GET /pt/stats`, `GET /pt/stream` (MJPEG), `GET /pt/frame`, and `POST /control`. Passing `?engine=webgl` opens the WebGL 2 free-camera preview.

### Single-frame CPU and CUDA builds

```sh
# CPU build (add -fopenmp on Linux, or Homebrew libomp flags on macOS)
c++ -O3 -std=c++17 -x c++ render.cu -o render_live

# Generate deterministic break snapshots (--seed 42) and render frame 27
python3 physics.py outputs/first-look --seed 42 --fps 30 --frames 0 27
./render_live 2 640 360 16 outputs/first-look/f27.ppm 0 outputs/first-look/after.txt

# CUDA sm_90 build (add -DACG_SCENE_LHF=1 for 4-glass + 4-LED; add -DACG_GLASS_CORE_GAIN=0.22f for glowing ball 1)
nvcc -O3 -std=c++17 -arch=sm_90 --use_fast_math -Xcompiler -fopenmp \
  -DACG_CUDA_MIN_BLOCKS=2 -DACG_CUDA_FAST_MATH=1 render.cu -o render_gpu -lrt
```

### Online 24x24 local-light PCA reproduction (`pca_online/`)

`pca_online/` is self-contained (`tiles.txt`, C++ tile samplers, Python SVD trainer and evaluator, and saved summary artifacts under `pca_online/results/`). Three steps reproduce the 24x24 overlapping-halo `k=28` pipeline:

```sh
# 1. Compile the 24x24 halo tile sampler and the 1.5x-ball 4-glass + 4-LED renderer (-DACG_PBR_FINAL=0 matches R=0.0428625 m in fit_overlap.py)
clang++ -O3 -std=c++17 -I . -DACG_SCENE_LHF=1 -DACG_PBR_FINAL=0 -DACG_EDGE_LIGHT_GAIN=1.50f \
  pca_online/pca_tiles_local_24.cpp -o pca_online/pca_tiles_local_24
clang++ -O3 -std=c++17 -I . -DACG_SCENE_LHF=1 -DACG_PBR_FINAL=0 -DACG_EDGE_LIGHT_GAIN=1.50f \
  -DACG_MAIN_LIGHT_GAIN=0.21f -DACG_GLASS_CORE_GAIN=0.0f -x c++ render.cu -o render_live

# 2. Sample 413 local lights per tile (2x2 box AA + static occlusion) and train k=28 bases
python3 pca_online/train_bases_24.py --k 28 --out outputs/pca24-s28/bases24

# 3. Render 46 source frames (640x360, 32 spp) and run strict online 24x24 feathered PCA
python3 pca_online/render_source.py --exe ./render_live --out outputs/pca24-s28/source_main
python3 pca_online/fit_overlap.py --source outputs/pca24-s28/source_main \
  --out outputs/pca24-s28/main --tag main --frames 30
```

Pass `--frames 0,1,...,45` to `fit_overlap.py` for full 46-frame statistics, or run `python3 pca_online/compare_layouts.py --frames 15,30,35,42` to compare all 7 sampling layouts in `pca_online/sampling.py`. To evaluate the moving glowing glass ball with the same untouched bases, recompile `render_live` with `-DACG_GLASS_CORE_SLOT=1 -DACG_GLASS_CORE_GAIN=0.22f` and re-run step 3. Historical 46-frame source clips in `pca_online/results/` were rendered from commits `4c49504` (main scene) and `a0fd7ef` (glowing ball); `pca_tiles_local_24.cpp` excludes the active emitting edge lamp during static shadow checks so all 413 training lights stay active with current physical LED geometry.

## Verification

```sh
# 1. C++17 + CUDA-emulation regression suite under ASan and UBSan
clang++ -O2 -std=c++17 -DACG_CUDA_EMU -fsanitize=address,undefined -Wall -Wextra \
  check_soft_intervals.cpp -o /tmp/check_tests && /tmp/check_tests

# 2. Live physics, HTTP/MJPEG server, 2-stage pipeline, and --live-pipe wire protocol tests
ACG_LIVE_PT_BIN=./render_live python3 -m unittest -v test_live_physics.py

# 3. Static sm_90 register, stack, spill, and shared-memory budget check (run after nvcc build)
nvcc -O3 -std=c++17 -arch=sm_90 --use_fast_math -Xptxas=-v -Xcompiler -fopenmp \
  -DACG_CUDA_MIN_BLOCKS=2 -DACG_CUDA_FAST_MATH=1 -DACG_SCENE_LHF=1 \
  render.cu -o /tmp/render_gpu_check -lrt 2> /tmp/ptxas_sm90.log
python3 scripts/check_ptxas_budget.py --strict-unbudgeted /tmp/ptxas_sm90.log
```

`scripts/check_ptxas_budget.py` defaults to `--profiles core,led_direct,walr,kpcn,neyman,wavefront` and also accepts `--baseline prev.json` and `--json-out out.json`.

## Module ownership

Both authors contribute to shared files (`scene.h`, `render.cu`, `topic1_extras.h`, `check_soft_intervals.cpp`).

| Author | Primary modules and subsystems |
| --- | --- |
| Xinhe Yang (`yyyyxh329@outlook.com`) | Analytical 9-foot table geometry and procedural finishes (`ball_finishes.h`), primary Sobol/STBN sampling (`primary_sampling.h`), static/dynamic and SAH ball BVH (`ball_bvh.h`), `sequence.h`, CPU NEON SIMD and 2D strip scheduling, spatiotemporal SVGF (`svgf.h`, `svgf_cuda.cuh`), Arvo-Stokes control variates and visibility oracles (`indirect_cv.h`), Disney Principled BSDF, 10-level mipmap, HDR 2D-CDF skybox, and MIS (`topic1_extras.h`), H100 `sm_90` 13-kernel wavefront engine, LED direct cache, caustics, and neural denoiser (`wavefront_cuda.cuh`, `led_direct_cuda.cuh`, `caustic_cuda.cuh`, `kpcn_sm90.cuh`, `launch_map.h`, `scripts/check_ptxas_budget.py`, `scripts/run_live_pt.sh`) |
| Haifeng Liu (`lhf25@mails.tsinghua.edu.cn`) | Deterministic 16-ball break physics (`physics.py`, `pca_online/physics_ball150.py`), replay and trajectory tools (`preview_replay.py`, `bench_replay.py`), analytic soft intervals and penumbra grid (`soft_intervals.h`, `penumbra_grid.h`), variance-guided adaptive sampling (`adaptive_sampling.h`), temporal shadow reuse (`temporal_shadow.h`, `felt_pyramid.h`, `far_rail_filter.h`, `interpolate.h`), 3D random-walk RGB subsurface scattering, homogeneous and inhomogeneous fBM volumes, Cauchy spectral dispersion, toon and Sobel ink (`topic1_extras.h`), continuous-shutter motion blur, 4-glass + 4-LED scene profile and online 24x24 local-light PCA (`pca_online/`, `pca_tile.h`), live dual-engine studio (`live_physics.py`, `live_server.py`, `live.html`, `live.js`, `test_live_physics.py`) |

This repository is public for academic inspection and carries no open-source license.
