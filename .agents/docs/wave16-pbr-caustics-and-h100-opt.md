# Wave-16: Physically-Based Final Scene (4 Glass Balls + 4 Cylindrical LED Rails + Planar Caustics) & H100 (`sm_90`) Full-Stack Optimization

## 1. Objective, Hardware Telemetry & Build Configuration

- **Base commit**: `main @ 557640b` (PR #23 merged).
- **Working branch**: `feat/wave16-pbr-caustics-and-h100-speed`.
- **Target hardware**: `i5` NVIDIA H100 PCIe (`sm_90`, 114 SMs @ `1755 MHz`, `1593 MHz` HBM2e, 81,559 MiB, 0 RT Cores, `350 W` TDP).
  - Observed steady-state telemetry (`nvidia-smi` 5 Hz polling during 120-frame & 300-frame runs): `sm_clk = 1755 MHz` (locked max boost), `temp <= 34 C`, `power = 85–114 W`, `sw_pwr_hits = 0`, `hw_thm_hits = 0`.
- **CUDA toolchain**: `nvcc 12.8.93` (`/home/yyyyxh/.cache/acg-cuda12/bin/nvcc`), flags:
  ```bash
  -O3 -std=c++17 -arch=sm_90 --use_fast_math -Xcompiler -fopenmp \
    -DACG_CUDA_MIN_BLOCKS=2 -DACG_CUDA_ARCH_STR=\"sm_90\" -DACG_CUDA_FAST_MATH=1 -Xptxas -v
  ```
- **Four build profiles verified (`68/68` `ptxas` checks `[OK]`)**:
  1. **S1 Canonical**: `-DACG_SCENE_LHF=0` (`1.0x` balls, 2 glass balls `[6, 9]`, overhead lamp only).
  2. **S2 PBR Final (default under `-DACG_SCENE_LHF=1`)**: `-DACG_SCENE_LHF=1` (`ACG_PBR_FINAL=1`, `1.0x` pocketed pool balls, 4 glass balls `[1, 6, 9, 14]`, 4 physical cylindrical LED rails, planar refractive caustic photon map, fine worsted felt micro-weave, SO(3) quaternion rolling).
  3. **S2 Legacy LHF**: `-DACG_SCENE_LHF=1 -DACG_PBR_FINAL=0` (preserves v15 `1.5x` balls & non-physical edge lines for strict backward compatibility).
  4. **S3 Glowing Glass Core + PBR Final**: `-DACG_SCENE_LHF=1 -DACG_GLASS_CORE_GAIN=0.22f`.
- **Archived non-Git evidence**: `/Users/yyyyxh/work/docs/acg-billiards-rendering/wave16-pbr-ablation/` (`v2/visual/`, `v2/ablation/`, `v3/deliverables/`, `final/`).

---

## 2. Physically-Based Rendering Overhaul (`ACG_PBR_FINAL=1`) & Noise Elimination

| Issue (Wave-15) | Root Cause | Wave-16 Physical Fix | Files |
| --- | --- | --- | --- |
| Phantom rail edge glow without physical light source | Non-physical floating line segments (`edge_light_direct`) had no geometry and zero BSDF/MIS coupling; `depth>=1` used diffuse-only hack. | 4 physical cylindrical LED tubes (`Surface::EdgeLamp` barrel + `Surface::Brass` end-caps, `r = 0.009 m`, `y = rail_top + 0.050 m`, `half_len = 0.12 m`) with exact area radiance `L_e = gain / (2 * r * 2 * half_len)`, unbiased Power-Heuristic NEE + BSDF MIS at both depth 0 and depth >= 1, SVGF bypass (`mesh_id=-1, demodulate=0`), and 0-leak `floor_lamp_classify` / `timber_top_lamp_status` frustum guards against all 4 `edge_lamp_box(e)`. | `scene.h`, `svgf_cuda.cuh` |
| Missing refractive caustics beneath glass spheres | Path tracing from diffuse Felt through small refractive glass spheres to overhead + LED emitters has near-zero hit probability at 2 spp. | Deterministic GPU/CPU-testable planar refractive caustic photon map (`1024x512` table-UV map, 6 MB/buffer L2-resident, `262,144` flux-conserved photons targeted strictly inside glass sphere subtended cones from overhead + all 4 LED bars, single 5-tap separable binomial pass `~2.5 mm` crisp focus, fixed seed `0x51a7c31du` for zero temporal jitter, exact single-ball `caustic_suppress` preventing double-counting). | `caustic_cuda.cuh`, `scene.h`, `render.cu`, `svgf_cuda.cuh` |
| Corduroy diagonal moire on green felt | `cloth_weave` band-limit and relief slope amplitude aliased at 720p/1080p view distance; mismatched bed vs cushion gain. | `ACG_FELT_MICRO_WEAVE=1` (`1.6x` band-limit, `0.15x` worsted relief slope, scalar/NEON `CushionCloth` tangent projection parity) and matched bed/cushion albedo (`ACG_FELT_BG_GAIN=1.0f`, `ACG_MAIN_LIGHT_GAIN=0.42f`). | `scene.h` |
| Oversized `1.5x` balls & non-rolling texture | Legacy LHF scaled balls `1.5x` on a pocketless box table and only transported `(x, y, z)` centers. | True `1.0x` balls on 6-pocket pool table (`table_mode="pocketed"`) + SO(3) no-slip quaternion rolling (`live_physics.py` -> `PT_FLAG_HAS_QUATS=4` 476 B binary wire framing -> `render.cu` -> `scene.h` shortest-arc `interpolate_balls`). | `live_physics.py`, `live_server.py`, `render.cu`, `scene.h` |
| Noisy dark wood floor & 2-spp metallic-ball -> LED green blotches | Floor was excluded from `direct_split_mode=4` and skipped L1 a-trous in `adaptive_levels=5`; high-radiance LED bars (`L_e ~ 347`) created single-sample `Felt -> MetalBall -> LED` indirect fireflies blurred by SVGF. | `direct_split_mode=5` (adds Floor to static direct split + routes depth-1 BSDF->`Lamp`/`EdgeLamp` MIS into `direct_rgb` strictly when `direct_include_floor` is true so modes `1..4` stay 0-LSB unchanged), `adaptive_levels=6` (keeps Floor L1 a-trous active), and chromaticity-preserving NaN-safe indirect-only firefly cap (`0.85f` on demodulated split indirect irradiance in `gpu_svgf_demod_pixel`; zero impact on direct light, balls, or raw MC/GT). | `scene.h`, `svgf.h`, `svgf_cuda.cuh` |

---

## 3. H100 (`sm_90`) Infrastructure Optimization & Subtraction

### 3.1 Proven Negative-ROI Subtraction (Deleted After v1 22-Config H100 A/B)
- **Deleted `ACG_PASS1_WORKSTEAL` (`pass1_cursor`, `render_pixels_split_fast<..., true>`)**: Measured **+6.10 ms slower** (`47.87 -> 41.77 ms` when OFF) on H100 v1 due to persistent-grid register/barrier overhead vs standard tile grid.
- **Deleted `ACG_PCA_ANCHOR_INLINE`**: Measured **+5.08 ms slower** (`47.87 -> 42.79 ms` when OFF) on H100 v1 due to anchor/interior warp divergence.
- **Fixed `ACG_CUDA_MIN_BLOCKS` drift (`3 -> 2`)** in `scripts/run_live_pt.sh` and `scripts/run_h100_3scene_ablation.py`, restoring Hopper's optimal 255-register launch bounds (`0/0` spill on `P2_Hot`, `12/28 B` on `Pass1`, `26/28 B` on `P2_Glass`).

### 3.2 Proven Positive-ROI Additions
- **Exact 1-of-4 Depth-0 Physical Edge-Lamp MIS (`edge_wake_strat = 3u`)**: Non-wake static surfaces, overhead-only wakes, and opaque balls sample 1-of-4 irradiance-weighted cylindrical LED bars at depth 0 (cutting depth-0 edge shadow rays by **-75%**) while keeping 4x per-light stratification on shadowed edge-lamp wakes (`edge_wake_mask` 4-bit encoding `0x10 | bits`) and exact `w_nee + w_bsdf == 1` unbiased MIS.
- **Depth-0 Only Glass Fresnel Split (`ACG_GLASS_SPLIT=4`)**: Eliminates recursive secondary split explosion and applies delta RR at `depth >= 4` (floor `0.25`), saving `-0.44 ms` on H100 with matching glass RMSE (`0.0581` vs `0.0580`).
- **SAH Ball BVH (`ACG_BVH=auto ACG_BVH_SAH=1`)**: Saves **`-2.14 ms` (`-7.4%`)** on H100 with `0.000 dB` quality delta.
- **Checkerboard 4-Phase Amortization (`ACG_RT_AMORTIZE=5`)**: Saves **`-2.09 ms` (`-7.2%`)** on H100 for only `-0.13 dB`.

### 3.3 `sm_90` PTXAS Register & Spill Governance (`nvcc 12.8.93`, `68/68 [OK]`)

| Kernel | S1 (`ACG_SCENE_LHF=0`) | S2 PBR Final (`ACG_SCENE_LHF=1`) | S2 Legacy (`PBR_FINAL=0`) | S3 GlassCore (`0.22f`) | Budget Cap (`r / stk / st / ld`) |
| --- | --- | --- | --- | --- | --- |
| `Pass1` | `255r / 1040B / 12/16B` | **`255r / 1088B / 12/28B`** | `255r / 1088B / 12/28B` | `255r / 1104B / 36/44B` | `255 / 1152 / 64 / 80` `[OK]` |
| `Pass1_PCA` | `255r / 1040B / 12/16B` | **`255r / 1088B / 12/28B`** | `255r / 1088B / 12/28B` | `255r / 1104B / 36/60B` | `255 / 1152 / 64 / 80` `[OK]` |
| `P2_Glass` | `255r / 1072B / 18/20B` | **`255r / 1136B / 26/28B`** | `255r / 1136B / 26/28B` | `255r / 1168B / 48/64B` | `255 / 1216 / 48 / 64` `[OK]` |
| `P2_Hot` | `254r / 1024B / 0/0B` | **`254r / 1072B / 0/0B`** | `255r / 1072B / 0/0B` | `252r / 1072B / 0/0B` | `255 / 1152 / 8 / 8` `[OK]` |
| `PcaFb` | `255r / 1072B / 48/48B` | **`255r / 1104B / 24/24B`** | `255r / 1104B / 24/24B` | `255r / 1104B / 44/36B` | `255 / 1152 / 80 / 80` `[OK]` |
| `PcaSolve` | `88r / 0B / 0/0B` | **`88r / 0B / 0/0B`** | `88r / 0B / 0/0B` | `88r / 0B / 0/0B` | `96 / 0 / 0 / 0` `[OK]` |
| `CausticTr` | `115r / 48B / 0/0B` | **`119r / 48B / 0/0B`** | `113r / 48B / 0/0B` | `119r / 48B / 0/0B` | `128 / 256 / 0 / 0` `[OK]` |
| `CausticBH/BV/Sh` | `28/28/32r / 0B / 0/0B` | **`28/28/32r / 0B / 0/0B`** | `28/28/32r / 0B / 0/0B` | `28/28/32r / 0B / 0/0B` | `48/48/64 / 0 / 0 / 0` `[OK]` |

---

## 4. H100 Silicon 120-Frame Complete Ablation Results (`i5` H100 PCIe, `1755 MHz` Locked)

All 720p quality metrics are measured on break frame 60 against a `256-spp` unbiased PBR Final + Caustics Ground Truth (`12,332 ms` / frame on H100). Wall times are steady-state medians across 120 frames (10-frame warmup excluded).

### 4.1 Progressive Ladder & Presets (S2 PBR Final, `1280x720`)

| Config | Wall p50 (ms) | Wall p95 (ms) | FPS | `Pass1` (ms) | `P2_Glass` (ms) | `P2_Hot` (ms) | `Caustic` (ms) | PSNR (dB) | RMSE Felt | RMSE Glass | RMSE Rail | RMSE Floor |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `L0_BareMC_1spp` | 29.36 | 30.01 | 34.1 | — | — | — | 0.00 | 25.49 | 0.0393 | 0.1354 | 0.0734 | 0.0607 |
| `L1_Transport_2spp` | 37.53 | 38.37 | 26.6 | — | — | — | 0.00 | 27.41 | 0.0334 | 0.0999 | 0.0548 | 0.0502 |
| `L2_SVGF_NoSplit_2spp` | 35.62 | 42.86 | 28.1 | — | — | — | 0.00 | 37.43 | 0.0139 | 0.0588 | 0.0120 | 0.0115 |
| `L3_Split_Amort_SAH_2spp` | 24.89 | 27.25 | **40.2** | 16.07 | 6.57 | 5.67 | 0.00 | 37.31 | 0.0140 | 0.0588 | 0.0125 | 0.0117 |
| `L4_OnlinePCA_2spp` | 26.71 | 29.16 | 37.4 | 11.72 | 12.24 | 6.54 | 0.00 | 37.32 | 0.0140 | 0.0588 | 0.0125 | 0.0117 |
| **`L5_Full_W16_Balanced_2spp`** | **26.78** | **29.34** | **37.3** | **11.66** | **12.26** | **6.53** | **0.14** | **37.71** | **0.0130** | **0.0581** | **0.0125** | **0.0117** |
| **`L5_Full_W16_Fast_1spp`** | **20.84** | **22.42** | **48.0** | **7.36** | **10.83** | **6.65** | **0.14** | **37.04** | **0.0136** | **0.0582** | **0.0152** | **0.0123** |
| **`L5_Full_W16_HQ_2spp`** | **32.06** | **34.19** | **31.2** | **13.57** | **15.38** | **8.73** | **0.14** | **37.93** | **0.0127** | **0.0578** | **0.0120** | **0.0113** |

### 4.2 Leave-One-Out (LOO) Attribution vs `L5_Full_W16_Balanced_2spp` (`26.78 ms / 37.3 FPS / 37.71 dB`)

| LOO Variant | Wall p50 (ms) | Delta ms | FPS | PSNR (dB) | Delta dB | Key Silicon Finding |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `LOO_NoSAH` (`BVH=scan`) | 28.92 | `+2.14` | 34.6 | 37.71 | `0.00` | SAH BVH strictly saves `-7.4%` with zero quality cost. |
| `LOO_NoAmort` (`AMORT=0`) | 28.87 | `+2.09` | 34.6 | 37.85 | `+0.14` | `AMORT=5` saves `-7.2%` for `-0.14 dB`; kept in Fast/Balanced, OFF in HQ. |
| `LOO_RR6` (`RR_MODE=6`) | 27.30 | `+0.52` | 36.6 | 37.73 | `+0.02` | `RR_MODE=6` trims Floor RMSE (`0.0117 -> 0.0115`) at `+0.52 ms`; assigned to HQ. |
| `LOO_GlassSplit3` | 27.22 | `+0.44` | 36.7 | 37.71 | `0.00` | `GLASS_SPLIT=4` saves `-0.44 ms` with equivalent glass RMSE (`0.0581` vs `0.0580`). |
| `LOO_OldFloorModes` (`ds=4 al=5`) | 26.84 | `+0.06` | 37.3 | 37.62 | `-0.09` | `ds=5 al=6` is strictly faster AND cuts Floor RMSE `-6.2%` (`0.0125 -> 0.0117`). |
| `LOO_NoCaustics` | 26.71 | `-0.07` | 37.4 | 37.32 | **`-0.40`** | `1024x512` 262k-photon caustics cost only `0.14 ms` (`0.5%` GPU) for **`+0.40 dB`** & `-7.2%` Felt RMSE. |
| **`LOO_NoPCA` (`PCA_ONLINE=0`)** | **25.16** | **`-1.62`** | **39.8** | **37.70** | `-0.01` | **Honest silicon insight**: Online PCA cuts `Pass1` by **`-4.42 ms` (`-27.5%`)** and `PcaSolve` is only `0.25 ms`, but `PcaFb` (`5.79 ms` on residual non-converged tiles) contends with concurrent `P2_Glass` on the 114 SMs (`p2_glass_ms: 6.53 -> 12.26 ms`), netting `+1.62 ms` at 720p 2spp. Accordingly, `live_server.py` leaves `ACG_PCA_ONLINE` opt-in (`39.8 FPS` Balanced default), while full-stack benchmark + showcase video run with `ACG_PCA_ONLINE=1` (`37.3 FPS` peak-action / `38.0–41.0 FPS` full-break showcase). |

### 4.3 1080p & Cross-Scene Regressions

| Run | Resolution / SPP | Wall p50 (ms) | Wall p95 (ms) | FPS | Notes |
| --- | --- | ---: | ---: | ---: | --- |
| `W16_1080p_Balanced_2spp` | `1920x1080 / 2 spp` | 55.30 | 60.60 | **18.1** | Full Wave-16 + Caustics (`0.16 ms`) + PCA |
| `W16_1080p_Fast_1spp` | `1920x1080 / 1 spp` | 43.40 | 46.45 | **23.0** | Full Wave-16 + Caustics (`0.16 ms`) + PCA |
| **`S1_Canonical_W16_2spp`** | `1280x720 / 2 spp` | **8.60** | **9.11** | **116.3** | Up from `64.2 FPS` pre-subtraction (**+81%**) |
| `S2_Legacy_W15Env_2spp` | `1280x720 / 2 spp` | 32.15 | 35.07 | 31.1 | Wave-16 PBR Final (`37.3 FPS`) is **+20% faster** than Legacy W15 despite adding physical LEDs + caustics + Floor denoising |
| `S3_GlassCore_W16_2spp` | `1280x720 / 2 spp` | 31.52 | 35.33 | **31.7** | Glowing Glass Core + Wave-16 PBR Final + Caustics |
| Final 300-frame video (`v3`, `ind_ff_cap=0.85f`) | `1280x720 / 2 spp` | 26.33 | 31.62 | **38.0** | Seamless 224-frame (`7.47 s`) single-break H.264 15.3 Mbps MP4 (`v2` 300-frame: `41.0 FPS / 24.40 ms`) |

---

## 5. Hardware Ceiling Analysis: H100 PCIe (`sm_90`) vs Renting RTX 5090 (`sm_120`)

Observed H100 silicon profile (`gpu_util = 92–96%`, `mem_util = 2–3%`, `power = 107 W / 350 W`, `0` throttle, `Pass1 + Pass2 = 95%` of GPU time, `SVGF + Caustics + Disocclude + D2H = 0.85 ms` total):
- **Bottleneck**: Pure **FP32 SIMT shader-core ray-intersection + branch/register pressure** (`255 regs/thread`, 2 blocks/SM = 256 threads/SM = `12.5%` theoretical warp occupancy, `~107 W` because Tensor Cores & HBM bandwidth are idle).
- **Why H100 cannot go much faster in CUDA C++ without hardware RT**: All 114 SMs are already saturated on FP32 scalar ray-sphere/box/cylinder math (`mem_util = 2%`, `P2_Hot` `0/0` spill, `Pass1` `12/28 B` spill).
- **Should you rent an RTX 5090?**
  - **Without rewriting the renderer in OptiX / Vulkan Ray Tracing**: RTX 5090 (`170 SMs @ ~2.4 GHz`, ~105 TFLOPS FP32 vs H100 PCIe `114 SMs @ 1.755 GHz`, ~51 TFLOPS FP32) gives roughly **`~1.8–2.1x`** speedup on our existing pure-CUDA shader kernel (`~70–80 FPS` at 720p, `~35–40 FPS` at 1080p) — nice, but **unnecessary** since H100 already sustains `37–48 FPS` at 720p (`116 FPS` on S1) and zero-cost cluster access is already available.
  - **Only worth renting RTX 5090 if**: you specifically need live `1080p >= 30 FPS` or plan an **OptiX 8/9 hardware RT-Core + SER (Shader Execution Reordering)** rewrite (where 5090's 4th-gen RT Cores + SER would unlock `4–8x` on divergent glass paths, whereas H100 has **0 RT Cores**).

---

## 6. Verification & Multi-Model Audit Consultation Receipt

### 6.1 Automated Tests Verified (Post-Final-Edit)
- **Local 4-config `check_soft_intervals.cpp` (`W1..W16-9`)**: `S1`, `LHF_LEGACY`, `PBR_FINAL`, `PBR_NOFAST` — **4/4 PASSED** (including `W16-3` `<1.5%` physical cylinder MIS agreement vs independent uniform area MC + Welch Z-test vs pure BRDF, `W16-4` caustic flux conservation, `W16-6` quaternion shortest-arc `interpolate_balls`, `W16-8` indirect firefly cap & `+Inf` NaN-immunity, `W16-9` selective `edge_wake_mask` MIS).
- **ASan + UBSan + `ACG_CUDA_EMU`** (`PBR_FINAL`, `W1..W16-9`): **PASSED** (0 memory/UB errors).
- **6-config `-Wall -Wextra -fsyntax-only`** (`S1`, `LHF_LEGACY`, `PBR_FINAL`, `S3`, `ACG_NO_REFRACTION`, `ACG_NO_FAST_HOTPATH`): **0 new warnings**.
- **`test_live_physics.py`**: **46/46 PASSED** locally (1 skipped without local CUDA bin) and **46/46 PASSED (0 skipped)** live on `i5` H100 against `render_S2_pbr` with final locked `live_server.py` presets.
- **Static checks**: `git diff --check` clean, `DEBUG-` scan empty, `py_compile` & `bash -n` clean.

### 6.2 Consultation Receipt Table

| Role / Perspective | Channel & Model | Status | Key Confirmed Findings Fixed |
| --- | --- | --- | --- |
| **GPT (Boundary / Defense)** | `pal-gpt` / `gpt-6.3-astra` (`thinking_mode: max`) | Completed (Part A `scene.h` + Part B `render.cu`/`svgf*`/`caustic*`/Python) | `ACG_CAUSTICS` + `ACG_FELT_CACHE` (`anchor_spp != 0`) guard; `-DACG_NO_ANY_HIT_SHADOW` overhead `Lamp` + `skip_edge_lamp` fix; `build_indirect_cv_table` missing `edge_lamp_direct_bounce`; `FeltPass::Basis+Residual` edge-light algebra; single-ball `caustic_refract`; caustic boundary splat clamping & RAII; `interpolate_balls` degenerate quat fallback; `ACG_CUDA_MIN_BLOCKS=2` drift. |
| **Claude (Design / Subtraction)** | `agy-experts` / `claude-opus-5-5-high` | Completed | Deterministic caustic photon seed `0x51a7c31du`; `felt_micro_weave` `1.6x` band-limit + scalar `CushionCloth` tangent projection; `base_pc` copies replacing 18-arg `PathControl` ctors; `is_direct_split_static_hit` `include_floor` parity; `static_assert(edge_line_half_x == edge_line_half_z)`. |
| **Independent Code Reviewer (Pass 1 & Pass 2 v2 Delta)** | `task-reviewer` (`pro`) | Completed (2 passes) | Pass 2 caught & fixed: P1 #1 unconditional depth-1 BSDF->`Lamp` MIS routing affecting `direct_split_mode=1..4` (now strictly gated on `direct_include_floor` across `trace_felt_pass` + `trace_primary_felt_precomputed`); P1 #2 `+Inf * 0.f -> NaN` hazard in `gpu_svgf_demod_pixel` firefly cap; P2 fast/slow `is_ds_hit` & `caustic_refract` parity, CPU `edge_wake_strat=3u`, `caustic_cuda.cuh` `#ifndef ACG_NO_REFRACTION` & `w*h==0` guard, `above_all_y` future-proofing, and `W16-8..W16-9` tests. |
| **DeepSeek (`pal-ds`)** | Disabled (zero balance Hard Deny) | Not called (policy) | Counter-example/falsification covered by `gpt-6.3-astra`. |

---

## 7. Final Deliverables (Verified & Staged)

- **Showcase Video**: `~/Desktop/ACG_Wave16_PBR_4Glass_4LEDs_720p_30fps_H100_38fps.mp4` (`1280x720`, `30.0 fps`, `7.47 s` / 224 uninterrupted frames with 15-frame pre-warm, `15.3 Mbps` H.264 High, `14 MB`).
- **Representative Image**: `~/Desktop/ACG_Wave16_Representative_Image_PBR_1080p.png` (`1920x1080`, `128-spp` unbiased PBR Final + `262k`-photon planar refractive caustics, `2.2 MB`).
- **2x2 Progressive Ablation Figure**: `~/Desktop/ACG_Wave16_Ablation_2x2_720p.png` (`2588x1560`, `5.5 MB`, directly annotated from `ablation_results.json`).
