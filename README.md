# Real-Time Analytical Billiards Path Tracing

Tsinghua Advanced Computer Graphics (ACG 2026), Topic 1 (Image Rendering).
Authors: Xinhe Yang (`yyyyxh329@outlook.com`) and Haifeng Liu (`lhf25@mails.tsinghua.edu.cn`).

- Project page (live capture, algorithmic walkthrough, and H100 ablation study): https://yyyyxh998244353.github.io/acg-billiards-rendering/
- Direct MP4 capture (720p, 240-frame dynamic break, real-time H100 output): https://yyyyxh998244353.github.io/acg-billiards-rendering/media/realtime_h100_62fps.mp4

A C++17 and CUDA (`sm_90`) analytical path tracer for dynamic 16-ball billiards with refractive glass spheres. All table geometry, felt micro-weave, walnut grain, and rolling ball finishes are evaluated analytically in code, paired with deterministic rigid-body break physics (`physics.py`, `live_physics.py`) and an offline-trained, online-reconstructed 24x24 local-light PCA pipeline (`pca_online/`).

## Final mainline results (1280x720)

All GPU numbers below were measured on one NVIDIA H100 (`sm_90`, no hardware RT cores) using the same compiled binary (`-DACG_SCENE_LHF=1`) on the deterministic `--seed 42` break sequence, scored on frame 60 against a 4096-spp unbiased reference.

| Configuration | SPP | Median Time | FPS | Comparison |
| --- | --- | ---: | ---: | --- |
| Naive 8-core CPU baseline (raw, no opts) | 4 uniform | 1,610.4 ms | 0.62 | Reference CPU baseline |
| Naive GPU baseline (raw, no opts) | 32 uniform | 1,189.9 ms | 0.84 | 35.66 dB PSNR (RMSE 0.0165) |
| Naive GPU baseline (raw, no opts) | 4 uniform | 121.1 ms | 8.26 | 30.87 dB PSNR (RMSE 0.0286) |
| Unbiased algorithms + 13-kernel Wavefront (raw, zero denoiser) | 32 / 4 uniform | 190.4 / 24.5 ms | 5.25 / 40.8 | **6.25x** (32 spp) / **4.93x** (4 spp) equal-SPP raw speedup |
| **Final real-time mainline (`balanced`, all optimizations ON)** | **Adaptive 4-56** (4 base, 32 ball, 56 glass + 1M caustics) | **15.7 ms** (240f) / **16.1 ms** (61f) | **63.6** (240f) / **62.3** (61f) | **45.73 dB PSNR** (RMSE 0.0052): **102x** faster than 8-core CPU 4 spp; **76x** faster with **3.2x** lower error than naive 32-spp GPU; **5.5x** lower error than naive 4-spp GPU |
| High-sample online 24x24 feathered cloth PCA (`pca_online/`) | 32 (46-frame CPU break) | - | - | **2.67x** felt ray speedup (80.7% tile accept, zero visible seams; **2.41x** on moving glowing glass ball with zero retraining) |

### Core mainline components

- **Algorithmic variance and intersection reduction**: Arvo polygon area-light control variates (`scene.h`), certified visibility bounds and 8x8 penumbra gating (`penumbra_grid.h`, `soft_intervals.h`), Veach power-heuristic Multiple Importance Sampling (MIS) and flux-weighted light selection, variance-guided adaptive/Neyman sampling (`adaptive_sampling.h`, `neyman_cuda.cuh`), deterministic glass-path splitting (capped at 4 branches to eliminate Fresnel reflection flicker), exact-sweep dynamic SAH BVH with 94.4% in-place refit (`ball_bvh.h`), selective Russian roulette, spatiotemporal blue noise / Owen-Sobol stratification (`primary_sampling.h`), geometric-normal ray offsets against grazing self-intersection, event-driven swept-circle continuous collision detection (`physics.py`, `live_physics.py`, max penetration `6.94e-18 m`), and 24x24 overlapping feathered cloth PCA (`pca_online/`).
- **GPU execution and anti-trail filtering**: 13-kernel zero-spill CUDA wavefront scheduler (`wavefront_cuda.cuh`), decoupled depth-0 4-LED direct-lighting pass (`led_direct_cuda.cuh`), 1M-photon refractive caustic map (`caustic_cuda.cuh`), albedo-demodulated separable SVGF with analytical shadow-wake disocclusion, rigid-ball reprojection, and 3x3 neighborhood variance clamping (`svgf_cuda.cuh`), plus a lightweight 0.85 ms FP16 Tensor Core neural denoiser bonus (`kpcn_sm90.cuh`).

## Optical bonus modes

All optional optical effects default to `0` so the mainline build stays bit-exact. Most live in `topic1_extras.h`.

| Optical effect | Environment toggle | Source |
| --- | --- | --- |
| Disney Principled BSDF and clearcoat | `ACG_PRINCIPLED=1` | `topic1_extras.h` |
| 10-level analytical mipmap and footprint filter | `ACG_MIPMAP=1` (`ACG_MIPMAP_L0=1` control) | `topic1_extras.h` |
| Procedural 256x128 HDR skybox with 2D-CDF importance sampling | `ACG_HDR_ENV=1` (`2` BSDF-only control) | `topic1_extras.h` |
| MIS mode ablation (0 = Veach power, 1 = BSDF only, 2 = NEE only) | `ACG_MIS_ABLATE=0\|1\|2` | `topic1_extras.h` |
| 3D random-walk subsurface scattering (RGB / monochrome) | `ACG_SSS=1` / `2` | `topic1_extras.h` |
| Homogeneous and 3D domain-warped fBM inhomogeneous volumes | `ACG_VOL_HOMO=1` / `ACG_VOL_INHOMO=1` | `topic1_extras.h` |
| Cauchy spectral rainbow dispersion (380-700 nm) | `ACG_DISPERSION=1` | `topic1_extras.h` |
| 4-band cel shading with Sobel and object-ID ink | `ACG_TOON=1` | `topic1_extras.h` |
| Continuous-shutter motion blur | `ACG_MOTION_INTERP=1` | `render.cu`, `scene.h` |
| Exact-sweep SAH ball BVH | `ACG_BVH=auto ACG_BVH_SAH=1` | `ball_bvh.h` |

## Build and verification

```sh
# CUDA sm_90 build (final mainline: 4 glass balls + 4 edge LEDs) + static register/spill gate
nvcc -O3 -std=c++17 -arch=sm_90 --use_fast_math -Xptxas=-v -Xcompiler -fopenmp \
  -DACG_CUDA_MIN_BLOCKS=2 -DACG_CUDA_FAST_MATH=1 -DACG_SCENE_LHF=1 \
  render.cu -o render_gpu -lrt 2> ptxas_sm90.log
python3 scripts/check_ptxas_budget.py --strict-unbudgeted ptxas_sm90.log

# CPU build (add -fopenmp on Linux)
clang++ -O3 -std=c++17 -DACG_SCENE_LHF=1 -x c++ render.cu -o render_cpu

# Regression tests (ASan + UBSan) and live physics/server suite
clang++ -O2 -std=c++17 -DACG_CUDA_EMU -DACG_SCENE_LHF=1 -fsanitize=address,undefined -Wall -Wextra \
  check_soft_intervals.cpp -o /tmp/check_tests && /tmp/check_tests
ACG_LIVE_PT_BIN=./render_cpu python3 -m unittest -v test_live_physics.py
```

## Module ownership

- **Xinhe Yang**: analytical table geometry and procedural finishes (`ball_finishes.h`), Sobol/STBN sampling (`primary_sampling.h`), dynamic SAH BVH (`ball_bvh.h`), SVGF (`svgf.h`, `svgf_cuda.cuh`), Arvo control variates and visibility oracles (`indirect_cv.h`), Principled BSDF / mipmap / HDR 2D-CDF / MIS (`topic1_extras.h`), 13-kernel CUDA wavefront, LED direct engine, caustics, and Tensor Core denoiser (`wavefront_cuda.cuh`, `led_direct_cuda.cuh`, `caustic_cuda.cuh`, `kpcn_sm90.cuh`, `neyman_cuda.cuh`).
- **Haifeng Liu**: deterministic 16-ball rigid-body break physics (`physics.py`, `live_physics.py`), analytic soft intervals and penumbra grid (`soft_intervals.h`, `penumbra_grid.h`), variance-guided adaptive sampling (`adaptive_sampling.h`), 3D random-walk SSS / volumetric fog / Cauchy dispersion / cel shading (`topic1_extras.h`), continuous-shutter motion blur, 4-glass + 4-LED scene and 24x24 online local-light PCA (`pca_online/`, `pca_tile.h`), live HTTP MJPEG server (`live_server.py`, `test_live_physics.py`).

This repository is public for academic inspection and carries no open-source license.
