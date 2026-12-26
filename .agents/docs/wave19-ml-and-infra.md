# Wave-19: Real-Time Quality Leap (S1 Analytic 4-LED Direct, Secondary/Metallic Caustics, EdgeLamp Halo Fix) & ML/Infra Exploration

- **Branch / Base**: `feat/wave19-ml-and-infra` off `main @ dc9b774`
- **Target Hardware**: NVIDIA H100 80GB (`sm_90`, CUDA 12.8.93), `-O3 -std=c++17 -arch=sm_90 --use_fast_math -Xcompiler -fopenmp -DACG_CUDA_MIN_BLOCKS=2`
- **Primary Benchmark Scene**: `S2` PBR Final (`-DACG_SCENE_LHF=1 -DACG_PBR_FINAL=1`, 4 glass balls + 4 physical edge LED bars + micro-weave felt) at `1280x720`; cross-scene sanity verified on `S1` Canonical (`-DACG_SCENE_LHF=0`) and `S3` Glass Core (`-DACG_GLASS_CORE_GAIN=0.22f`).
- **Clean Ground Truth Protocol (Zero Estimator Contamination)**:
  - `f60` (moving break frame 60, `seed=42`, `break_replay`, 8×`1/240s` substeps/frame): **4096-spp** unbiased raw MC + refractive photon caustics (`16 × 256-spp` averaged independent seeds using `PT_RAW_MC_ENV`, `ACG_SVGF=0`, `ACG_LED_DIRECT_MODE=0`, `ACG_CAUSTIC_SECONDARY=0`, `ACG_CAUSTIC_PHOTONS=2097152`, `ACG_GLASS_SPLIT=3`, `ACG_RR_MODE=6`, `ACG_RR_START=3`).
  - `f57..f59` (for multi-frame temporal residual `tRMSE_residual`): **1024-spp** (`4 × 256-spp` chunks) using the exact same unbiased raw MC env. Note that finite 1024-spp GT noise adds a small common floor to `tRMSE_residual`, so headline spatial claims rest on `4096-spp` `f60`.

---

## 1. Executive Summary & Shipping Defaults

Only empirically proven winners are enabled by default in `live_server.py::PT_COMMON_ENV` / `PT_PRESETS`. Every rejected or experimental ML/statistical method remains cleanly opt-in via `--pt-env` for ablation and oral demonstration, with zero hot-path overhead when disabled.

| Preset (`S2` 1280×720, H100) | Config | Wall Med (ms) | FPS | PSNR vs 4096-spp GT | Felt RMSE (`blobs`) | Rail RMSE (`led_rail`) | Floor RMSE | Opaque Ball | Glass Core | Glass Halo | tRMSE (`f57..60`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Wave-18 Baseline (`balanced`)** | `2 spp`, PCA=1, Am=3 | 31.03 | 32.2 | **41.952 dB** | 0.00731 (`388`) | 0.00745 (`0.01234`) | 0.00557 | 0.03125 | 0.04770 | 0.01986 | 0.00925 |
| **Wave-18 16-spp Bar (+HaloFix)** | `16 spp`, SVGF, Disocc=2, NoPCA, Am=0 | 274.19 | 3.6 | **45.220 dB** | 0.00413 (`21`) | 0.00384 (`0.00443`) | 0.00458 | 0.03098 | 0.04893 | 0.02166 | 0.00816 |
| **Wave-19 `fast` (Shipped)** | `1 spp`, `S1 + Sec2 + HaloFix`, PCA=1, Am=5 | 18.08 | **55.3** | **42.456 dB** (+0.50 dB vs W18 bal!) | 0.00564 (`186`) | 0.00877 (`0.01484`) | 0.00562 | 0.03264 | 0.04693 | 0.02157 | 0.00973 |
| **Wave-19 `balanced` (Shipped)** | `2 spp`, `S1 + Sec2 + HaloFix`, PCA=1, Am=3 | 30.06–33.46 *(28.51 over 240f)* | **30.0–35.1** | **44.651 dB (+2.70 dB)** | 0.00447 (`80`) | 0.00516 (`0.00657`) | 0.00555 | 0.03039 | 0.04379 | 0.01809 | **0.00799** |
| **Wave-19 `balanced` (`--pca off`)** | `2 spp`, `S1 + Sec2 + HaloFix`, PCA=0, Am=3 | 33.98 *(31.1 quiet)* | 29.4–32.1 | **44.773 dB (+2.82 dB)** | 0.00429 (`80`) | 0.00516 (`0.00657`) | 0.00555 | 0.03039 | 0.04379 | 0.01809 | **0.00798** |
| **Wave-19 `hq` (`--pca on`)** | `3 spp`, `S1 + Sec2 + HaloFix`, PCA=1, Am=3 | 42.81 *(38.6 quiet)* | 23.4–25.9 | **44.966 dB (+3.01 dB)** | 0.00419 (`61`) | 0.00487 (`0.00609`) | 0.00554 | 0.03011 | 0.04380 | 0.01806 | **0.00791** |
| **Wave-19 `hq` (Shipped, `--pca off`)** | `3 spp`, `S1 + Sec2 + HaloFix`, PCA=0, Am=0 | 54.55 | **18.3** | **45.197 dB (+3.25 dB)** | **0.00397** (`59`) | 0.00472 (`0.00592`) | 0.00537 | **0.03011** | **0.04380** | **0.01806** | **0.00791** |
| **Wave-19 Static (`balanced` f60)** | `2 spp`, `S1 + Sec2 + HaloFix`, 61 static frames | 24.57 | **40.7** | **45.819 dB** (+2.27 dB vs W18 static 43.55) | 0.00396 (`22`) | 0.00509 (`0.00642`) | 0.00609 | 0.02238 | 0.02726 | 0.01384 | — |
| **Wave-19 Static (`hq` Am=0 f60)** | `3 spp`, `S1 + Sec2 + HaloFix`, NoPCA, Am=0 | 52.29 | 19.1 | **46.669 dB** | 0.00342 (`15`) | 0.00463 (`0.00580`) | 0.00550 | 0.02152 | 0.02726 | 0.01377 | — |

### Honest Assessment of Remaining Gaps & Limitations
- **What Wave-19 matches/exceeds**: Wave-19 `hq` (`3 spp`, `Am=0`, `--pca off`) reaches `45.197 dB` (`+3.245 dB` over Wave-18 `41.952 dB`), matching the Wave-18 `16-spp + SVGF + Disocc=2 + HaloFix` pipeline (`45.220 dB`) within `0.023 dB` at **5.0× higher FPS** (`18.3` vs `3.6 FPS`). Wave-19 `balanced` (`2 spp`) jumps `+2.699 dB` to `44.651 dB` while running **faster** on a quiet H100 (`30.06 ms` / `33.3 FPS`, and `28.51 ms` / `35.1 FPS` median over a full 240-frame break sequence; `33.46 ms` / `29.9 FPS` on shared-node Phase-3 runs).
- **Where `16-spp` still leads (not hidden)**:
  - **Felt bright-outlier blobs (`b`)**: `80` (`balanced`) / `59` (`hq`) vs `21` at `16 spp` (roughly `2.8×–3.8×` more residual sparse outliers in high-motion shadow wakes, though down `-79.4%` from Wave-18's `388`).
  - **LED rail RMSE (`led_rail`)**: `0.00657` (`balanced`) / `0.00592` (`hq`) vs `0.00443` at `16 spp` (`+34%..+48%` higher error on glossy timber bevels near the LED strips, though down `-46.8%` from Wave-18's `0.01234`).
- **Bias-limited ball regions**: `op_ball` (`~0.030–0.031`) and `g_core` (`0.0438` at `2 spp` vs `0.0489` at `16 spp`) are governed by SVGF/reprojection bias and secondary caustic coverage rather than primary sample count; `ACG_CAUSTIC_SECONDARY=2` improves `g_core` (`-8.2%` vs W18, `-10.5%` vs 16-spp without Sec2) and `g_halo` (`-8.9%` vs W18, `-16.5%` vs 16-spp) directly.
- **Timing note**: Phase-2 (`30.06 ms` for `S1+Sec2`) and the 240-frame video capture (`28.51 ms` / `35.1 FPS`) ran on an uncontended H100, whereas Phase-3 (`33.46 ms` / `29.9 FPS`) ran under shared-node CPU/GPU contention. Both ranges (`30–35 FPS` quiet, `~30 FPS` shared) are reported transparently.

---

## 2. Shipped Wave-19 Innovations (Enabled by Default)

1. **1-px `EdgeLamp` AA/DoF Halo Isolation (`render.cu::build_svgf_static_gbuffer`) — `+0.219 dB`, `0.00 ms` runtime**:
   - **Root cause**: Pinhole guide rays adjacent to physical `EdgeLamp` cylinders hit dark Timber/Pocket/Cushion (`albedo ~ 0.08`, `demodulate = 1`), while DoF/AA camera rays hit the 80-nit `EdgeLamp` strip (`mesh_id = -1`). Dividing 80-nit radiance by `0.08` injected `~500`-nit spikes into SVGF a-trous, bleeding a `+147/255` white wash across rail/pocket pixels.
   - **Fix**: Dilate a 1-px static isolation ring (`mesh_id = 30`, `demodulate = 0u`, unit albedo) around static `EdgeLamp` pixels (never touching `Felt` `mesh_id = 0` or dynamic balls stamped later per frame). Drops `led_rail` RMSE `0.01234 -> 0.01029` immediately at zero per-frame cost.
2. **Decoupled Analytic 4-LED Direct Engine (`led_direct_cuda.cuh`, `ACG_LED_DIRECT_MODE=1` `S1`) — `+2.205 dB` over HaloFix, `-1.14 ms` FASTER (`0.33 ms` kernel)**:
   - Evaluates the 4 physical edge LED bars analytically on depth-0 static non-emissive surfaces with a conservative 3D sphere-cone shadow certifier (`safety_pad = 1e-4 > eps`) and MC fallback strictly on uncertain penumbra/occluded pixels, while suppressing depth-0 LED NEE and depth-1 BSDF→`EdgeLamp` hits inside primary path tracing (`PathControl::skip_d0_edge_led`) and merging into `direct_hdr` (respecting `-1.f` SVGF amortization sentinels).
   - Auto-ignored with a stderr note on non-LED (`S1` canonical) builds; automatically stripped by `live_server.py` (`PT_CUDA_ONLY_ENV_KEYS`) when driving any non-CUDA (`backend != 'cuda'`) binary.
3. **Secondary Diffuse Felt Caustics & Metallic Conductor Reflective Caustics (`caustic_cuda.cuh`, `scene.h`, `ACG_CAUSTIC_SECONDARY=2`) — `+0.275 dB`, `+0.09 ms`**:
   - Moves photon tracing + 5-tap separable binomial blur BEFORE primary path tracing (`0.26 ms` total) so secondary bounce rays hitting flat Felt query the current frame's zero-lag caustic irradiance map (`__constant__ device_sec_caustic`), and extends the photon tracer to metallic Brass/Gold/Chrome balls with matched 3-state (`caustic_state = 0/1/2/3`) path suppression guarded by `sec.map_rgb != nullptr`.
   - Cuts `g_core` `0.04767 -> 0.04379`, `g_halo` `0.01889 -> 0.01809`, `felt` `0.00465 -> 0.00447`, and `tRMSE` `0.00818 -> 0.00799`.
4. **HQ Preset Amortization Removal (`live_server.py::PT_PRESETS['hq']`, `ACG_RT_AMORTIZE='0'`)**:
   - Eliminates 50% static-pixel temporal amortization in `hq` (`fast=5 > balanced=3 > hq=0`), pushing `3 spp` dynamic PSNR from `45.099 -> 45.197 dB` and static converged PSNR to `46.669 dB`.

---

## 3. Component Isolation & Rejected / Opt-In Explorations

All experiments were isolated cleanly on `S2` (`1280x720`, `f60` `4096-spp` GT, `f57..60` `1024-spp` GT):

| Variant | Wall (ms) | FPS | PSNR (dB) | Delta vs Parent | Felt (`b`) | Rail (`led`) | `g_core` | `tRMSE` | Decision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `W18_Balanced_Base` | 31.03 | 32.2 | 41.952 | — | 0.00731 (`388`) | 0.00745 (`0.01234`) | 0.04770 | 0.00925 | Baseline |
| `+ HaloFix` (`V2_Base_HaloFix`) | 31.00 | 32.3 | 42.171 | **+0.219** | 0.00731 (`388`) | 0.00659 (`0.01029`) | 0.04770 | 0.00925 | **SHIP ON** |
| `+ S1` (`V2_S1_Only`, `led=0.33ms`) | 29.87 | 33.5 | 44.376 | **+2.205** | 0.00465 (`83`) | 0.00516 (`0.00657`) | 0.04767 | 0.00818 | **SHIP ON** |
| `+ S1 + Sec1` (`CAUSTIC_SECONDARY=1`) | 30.04 | 33.3 | 44.477 | **+0.101** | 0.00465 (`83`) | 0.00516 (`0.00657`) | 0.04439 | 0.00808 | Superseded by Sec2 |
| `+ S1 + Sec2` (`CAUSTIC_SECONDARY=2`) | 30.06 | 33.3 | **44.651** | **+0.275** | 0.00447 (`80`) | 0.00516 (`0.00657`) | **0.04379** | **0.00799** | **SHIP ON** |
| `V2_A2_Fixed` (ReSTIR DI, `led=2.50ms`) | 32.15 | 31.1 | 37.453 *(44.643 static)* | -6.923 dyn | 0.01583 (`546`) | 0.00577 (`0.00792`) | 0.04769 | 0.00945 | **OFF** (temporal validation gap under motion; prints stderr warning) |
| `V2_S1_Owen` (`ACG_OWEN_SOBOL=1`) | 30.23 | 33.1 | 44.341 | -0.035 | 0.00463 (`82`) | 0.00532 (`0.00706`) | 0.04989 | 0.00817 | **OFF** (opt-in; slight regression on `gc`/`led`) |
| `V2_S1_Reproj7` (`BALL_REPROJ=7`) | 30.28 | 33.0 | 44.354 | -0.022 | 0.00466 (`83`) | 0.00516 (`0.00657`) | 0.04720 | 0.00819 | **OFF** (opt-in; keep `6`) |
| `A_Slice3` w/ `GLASS_SPLIT=5` (Phase-1) | 30.06 | 33.3 | 42.141 | `gc +23%` | 0.00665 (`301`) | 0.00761 (`0.01282`) | 0.05855 | 0.00892 | **OFF** (80% RR kill on Fresnel reflection adds specular variance; keep `3`) |
| `V2_S1_PCAPlus` (`PCA_PLUS=1`, Trim=0) | 29.82 | 33.5 | 44.373 | -0.003 | 0.00466 (`83`) | 0.00516 (`0.00657`) | 0.04767 | 0.00818 | **OFF** (opt-in; unbiased Trim=0 fixed Phase-1 `-0.25 dB` bias; neutral quality, `-0.04..-0.50 ms` faster) |
| `V2_S1_WALR_Fixed` (`WALR=1, LED=0`) | 30.49 | 32.8 | 43.489 | -0.887 | 0.00485 (`64`) | 0.00656 (`0.00767`) | 0.04821 | 0.00828 | **OFF** (opt-in; cuts felt blobs `83->64` but blurs rail gradients) |
| `D_BallRidge_Only` (`BALL_RIDGE=1`) | 31.04 | 32.2 | 41.939 | -0.013 | 0.00731 (`388`) | 0.00745 (`0.01234`) | 0.04770 | 0.00926 | **OFF** (opt-in) |
| `E_KPCN_Analytic` (untrained default) | 31.52 | 31.7 | 40.546 | -1.406 | 0.00730 (`392`) | 0.01220 (`0.02262`) | 0.04769 | 0.00924 | **OFF** (`0.53 ms` TensorCore) |
| `P3_Clean_2spp_PCA_KPCN` (real-data trained) | 33.98 | 29.4 | 44.651 | +0.000 (`+0.007` Am0) | 0.00445 (`82`) | 0.00517 (`0.00666`) | 0.04379 | 0.00800 | **OFF** (opt-in; see §4) |

---

## 4. Hopper `sm_90` Tensor Core Tiny Temporal KPCN Study (`kpcn_sm90.cuh`, `scripts/train_kpcn_h100.py`)

- **Architecture & Infra**: Pure-CUDA `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32` FP16 Tensor Core network (`C_in=16 -> 32 -> 32 -> 16`, 2,560 params, `5,320 B` FP16 `KPCN1` binary with FNV-1a checksum and strict `< sm_80` warp-shuffle fallback) predicting per-pixel separable 5-tap softmax spatial kernels + temporal blend `alpha ∈ [0.05, 1.0]` on post-SVGF demodulated static irradiance, strictly bypassing glass, balls, background, and emissive pixels (`0.00` bypass error).
- **Latency & Register Profile**: `KpcnPredH` = `77r/96`, `0B` stack, `0/0` spill, `26,624B` SMEM; `KpcnApplyV` = `37r/64`, `0B` stack, `0/0` spill; total runtime **`0.53 ms` @ `1280×720` on H100**.
- **Real-Data Training & Out-of-Sample Result**:
  - Captured 8 disjoint real H100 break frames (`f32..f39`, `ACG_KPCN_DUMP_DIR`) paired with `1024-spp` clean GT, split into `seq_0` (`f32..35`, train) and `seq_1` (`f36..39`, val). Note: `f32..39` and `f57..60` are frame-disjoint but drawn from the same break sequence.
  - Training recovered `+0.50 dB` over the untrained analytic default (`43.788 -> 44.281 dB` L1+SSIM+temp; `44.307 dB` vs raw `44.288 dB` = `+0.020 dB` with MSE+temp objective; FP16 forward agreement `rel_out_diff = 6e-6`).
  - On held-out H100 `f57..60`: `+0.000 dB` (`2 spp PCA`), `+0.001 dB` (`2 spp NoPCA`), `+0.007 dB` (`2 spp Am0`), `+0.006 dB` (`3 spp Am0 static`) at `+0.53 ms`.
- **Engineering Conclusion**: A 5×5 separable convex learned post-filter trained on 8 frames adds negligible gain on top of `S1 + SVGF`, indicating that residual post-SVGF error is predominantly bias (not 5×5-filterable variance), whereas source-level analytic variance reduction (`S1 + Sec2 + HaloFix`) delivers `+2.70..+3.25 dB` at `-1.1 ms` lower latency. KPCN therefore remains opt-in (`ACG_KPCN=0` default).

---

## 5. `ptxas` Multi-Profile Static Register/Spill Gate (`S1 / S2 / S3`)

Enforced by `scripts/check_ptxas_budget.py --strict-unbudgeted` (now defaulting to `--profiles core,led_direct,walr,kpcn`). Every single one of the **19 auxiliary & Wave-19 kernels compiles with `0/0` spill bytes across all 3 scenes (`S1`, `S2`, `S3`)**, and core `P2_Hot` maintains `0/0` spill (`250–254r`).

| Kernel (`S2` PBR Final, `sm_90`) | Regs / Cap | Stack / Cap | Spill St/Ld (Cap) | SMEM / Cap | Status |
| --- | ---: | ---: | ---: | ---: | :---: |
| `Pass1` / `Pass1_PCA` | 255 / 255 | 1088B / 1152 | 4 / 4 (64/80) | 1264B / 4096 | OK |
| `P2_Glass` | 255 / 255 | 1136B / 1216 | 24 / 24 (48/64) | 1264B / 4096 | OK |
| `P2_Hot` | 252 / 255 | 1072B / 1152 | **0 / 0** (8/8) | 1264B / 4096 | OK |
| `PcaSolve` | 80 / 96 | 0B / 0 | **0 / 0** (0/0) | 19960B / 24576 | OK |
| `CausticTr` | 118 / 128 | 224B / 256 | **0 / 0** (0/0) | 0B | OK |
| `LedBake` (`__launch_bounds__(128,2)`) | 181 / 255 | 272B / 320 | **0 / 0** (0/0) | 488B / 4096 | OK |
| `LedMat` (`__launch_bounds__(128,2)`) | 92 / 168 | 160B / 256 | **0 / 0** (0/0) | 488B / 4096 | OK |
| `LedAnalyt` | 87 / 128 | 40B / 256 | **0 / 0** (0/0) | 256B / 4096 | OK |
| `ReSTIR_R1` / `ReSTIR_R2` (`(128,3)`) | 162–168 / 168 | 88–152B / 256 | **0 / 0** (0/0) | 744B / 4096 | OK |
| `LedMerge` | 19 / 48 | 0B / 0 | **0 / 0** (0/0) | 0B | OK |
| `WalrLite` / `WalrRemod` | 80–94 / 96 | 0B / 128 | **0 / 0** (0/0) | 0B / 8192 | OK |
| `KpcnPredH` (`mma.sync m16n8k16`) | 77 / 96 | 0B / 128 | **0 / 0** (0/0) | 26624B / 32768 | OK |
| `KpcnApplyV` | 37 / 64 | 0B / 64 | **0 / 0** (0/0) | 0B | OK |

---

## 6. Post-Audit Unbiased Raw-MC Energy Conservation Check (64 spp, `ACG_SVGF=0`)

To rule out double-counting or missing energy in `ACG_LED_DIRECT_MODE=1` (`S1`) and `ACG_CAUSTIC_SECONDARY=2` (`Sec2`), we evaluated all four `(mode, secondary)` combinations on `f60` at **64 spp pure raw MC (`ACG_SVGF=0`, `ACG_RT_ADAPTIVE=0`, `ACG_PCA_ONLINE=0`)** against the clean `4096-spp` ground truth (`mode=0, sec=0`):

| Raw 64-spp Config (`ACG_SVGF=0`) | PSNR (dB) | Energy Ratio `E` | `bias_felt` | Felt RMSE | Rail RMSE | LED Rail RMSE | Glass Core | Glass Halo |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `LED=0, Sec=0` (baseline raw MC) | 38.836 | 0.99806 | -0.00027 | 0.00951 | 0.01179 | 0.01134 | 0.05836 | 0.02294 |
| `LED=1 (S1), Sec=0` | **39.035** (+0.199) | **0.99815** (+0.009%) | -0.00026 | 0.00935 | 0.01110 | **0.00784** (-30.9%) | 0.05805 | 0.02458 |
| `LED=0, Sec=2` | **39.437** (+0.601) | **0.99822** (+0.016%) | -0.00022 | 0.00836 | 0.01173 | 0.01134 | **0.04866** (-16.6%) | 0.02181 |
| `LED=1 (S1), Sec=2` (shipped) | **39.679** (+0.843) | **0.99830** (+0.024%) | **-0.00021** | **0.00816** (-14.2%) | **0.01103** | **0.00784** (-30.9%) | **0.04829** (-17.3%) | 0.02346 |

Total energy ratio stays within **0.024%** of baseline (`0.99806 -> 0.99830`) and `bias_felt` shrinks monotonically (`-0.00027 -> -0.00021`), confirming zero double-counting and pure variance reduction even without SVGF.

---

## 7. Tri-Model Final Audit & Consultation Receipt Table

| Perspective | Channel & Model | Status | Key Findings & Adjudication |
| --- | --- | :---: | --- |
| **GPT (Defensive / Edge Cases)** | `pal-gpt` `gpt-6.3-astra` (`max`), 2 focused packets (`render.cu`+`live_server.py`; `scene.h`+`caustic_cuda.cuh`) | Complete | **0 P0**. Verified & fixed: (P1) guard `suppress_cond` & `caustic_refract` with `sec.map_rgb != nullptr` + empty-map tracking; (P2) never store device `d_map_ptr` into host `host_sec_caustic.map_rgb`; (P2) tighten `live_server.py` non-CUDA env stripping (`backend != 'cuda'`); (P2) `create_directories` + `ofs.good()` in `ACG_KPCN_DUMP_DIR`. Adjudicated false positive: `merge_led_direct_kernel` checking `linear_hdr[3*i] < 0.f` is required because SVGF (`svgf_cuda.cuh:1969`) uses `-1.f` as an amortization skip sentinel reusing both `prev_hist` and `prev_direct_hist` (clarifying comment added). |
| **Claude (Design / Subtraction / Methodology)** | `agy-experts` `claude-opus-5-5-high` | Complete | **0 P0**. Verified & addressed: explicit stderr warning on experimental `ACG_LED_DIRECT_MODE=2`; fail-closed non-CUDA stripping in `live_server.py`; direct 64-spp raw-MC (no-SVGF) C1/C2 energy-conservation verification; transparent reporting of felt-blob/rail gaps, bias-limited ball regions, quiet vs shared H100 timing, and honest KPCN capacity/data framing. Verified already clean: `kpcn_sm90.cuh:536` already guards `mma.sync` with `#if __CUDA_ARCH__ >= 800`, and `live_server.py::_build_env()` already scrubs inherited `ACG_*` env vars. |
| **Independent Two-Axis Reviewer** | Local `task-reviewer` (`pro`) | Complete | **0 P0**. Verified & fixed: (P1) pass `prepared[0].from_snapshot` (not `false`) into `walr_cuda` ball-ridge roughness lookup; (P1) reject `ACG_PCA_INDIRECT_ONLY=1` with `ACG_SVGF_DIRECT_SPLIT!=0`; (P1) `create_directories` + `ofs.good()` on KPCN dump; (P2) synchronous `cudaMemcpyToSymbol` in `sync_secondary_view_async`; (P2) bypass emissive `mesh_id=30,31` in `kpcn_sm90.cuh` & `walr_cuda.cuh`; (P2) `WriteVar=true` on WALR Pass 2 when `!fuse_remod`; (P2) collapse duplicate include guard in `walr_cuda.cuh`; (P2) default `check_ptxas_budget.py --profiles` to `core,led_direct,walr,kpcn`; (Nit) fix `pca_tile.h:69` stale comment & remove dead `write_var` in `svgf_cuda.cuh`. |
| **Gemini (Adjudicator & Sole Writer)** | Main session (`gemini-4-neon`) | Complete | Adjudicated all findings against source truth, implemented all 9 verified P1/P2 fixes, re-verified local ASan/UBSan + H100 `S1/S2/S3` `ptxas` + 50/50 `test_live_physics.py` (0 skipped). |

---

## 8. Verification Scope & Artifacts

- **Local CPU/Sanitizer**: `check_soft_intervals.cpp` (`W19-1..W19-6`) verified with `-O2 -std=c++17 -Wall -Wextra` on `S1_Canon` (`-DACG_CUDA_EMU=1`) and `S2_PBR` (`-fsanitize=address,undefined`); `python3 -W error -m unittest test_live_physics.py` (49 passed, 1 skipped without `ACG_LIVE_PT_BIN`).
- **H100 CUDA `sm_90`**: `render_s1`, `render_s2`, `render_s3` compiled with `0` warnings/errors; `scripts/check_ptxas_budget.py --strict-unbudgeted` passed 100% (`core,led_direct,walr,kpcn`); `ACG_LIVE_PT_BIN=.../render_s2 python3 -W error -m unittest test_live_physics.py` passed **50/50 (0 skipped)**; `S1` Canonical (`77.4 FPS`) and `S3` Glass Core (`24.6 FPS`) 61-frame sanity passed.
- **Visual Deliverables & Archived Evidence** (stored outside Git in `~/work/docs/acg-billiards-rendering/wave19-evidence/` and delivered to `~/Desktop/`):
  - `ACG_Wave19_PBR_4Glass_4LEDs_720p_30fps_H100_35fps.mp4` (`240 frames`, `8.0s @ 30fps`, `28.51 ms / 35.1 FPS` median on H100)
  - `ACG_Wave19_Before_vs_After_Quality_Comparison_720p.png` (2×2 full frames + 3 zoomed diagnostic crop rows)
  - `ACG_Wave19_Representative_Image_PBR_1080p.png` (`1920×1080`, `1024-spp` PBR Final + `Sec2` caustics)
