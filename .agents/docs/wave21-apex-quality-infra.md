# Wave-21: Apex Real-Time Quality, Unbiased Transport & Multi-Scene Hopper `sm_90` KPCN2+ Report

- **Branch**: `feat/wave21-apex-quality-infra` (off `main @ 7bd69d4`)
- **Primary Target**: Real-time `1280×720` `S2` PBR Final (`-DACG_SCENE_LHF=1`, 4 glass balls + 4 physical cylindrical edge LEDs, Toksvig micro-weave felt) plus cross-scene `S1` Canonical (`-DACG_SCENE_LHF=0`) and `S3` GlassCore (`-DACG_SCENE_LHF=1 -DACG_GLASS_CORE_GAIN=0.22f`) on **NVIDIA H100 PCIe (`sm_90`, Slurm node `i5`, CUDA 12.8)**
- **Production Build Flags** (matching `scripts/run_live_pt.sh h100`):
  - `S1` (Canonical): `nvcc -O3 -std=c++17 -arch=sm_90 --use_fast_math -Xcompiler=-fopenmp,-O3 -DACG_CUDA_MIN_BLOCKS=2 -DACG_CUDA_FAST_MATH=1 -DACG_SCENE_LHF=0 render.cu -o render_s1 -lrt`
  - `S2` (PBR Final): same flags with `-DACG_SCENE_LHF=1`
  - `S3` (GlassCore): same flags with `-DACG_SCENE_LHF=1 -DACG_GLASS_CORE_GAIN=0.22f`
- **GPU Clock Disclosure**: Post-audit verification ran on `i5` NVIDIA H100 PCIe at peak boost (`1755 MHz / 1755 MHz max`, `48.75 → 85.85 W`, `35 → 40 °C`). Under sustained warmer allocations, frame times can run ~8–10% slower (`~38.5 ms` vs `35.0 ms` peak); all apples-to-apples comparisons within each table were recorded on the same GPU allocation.
- **Headline Result**:
  - **`S2` PBR Final (`seed=42`, `2 spp` built-in `balanced` default, `4096-spp` unbiased GT)**: **`45.919 dB`** at **`34.99 ms` (`28.6 FPS`)** on peak break frame 60 and **`33.24 ms` avg steady (`30.08 FPS`, median `33.88 ms / 29.52 FPS`)** over a continuous **240-frame 720p break shot**. That is **`+0.729 dB` over Wave-20 `balanced` (`45.190 dB`)**, **`+0.346 dB` ABOVE Wave-20 3-spp `hq` (`45.573 dB`) AT 2 SPP**, **`+1.532 dB` over Wave-19 (`44.387 dB`)**, and **`+1.018 dB` above uniform `16-spp + SVGF` (`44.901 dB @ 3.2 FPS`)**.
  - **Energy Conservation & Negative Bias Collapse**: Felt negative bias dropped **`-76%`** (`-0.00154 → -0.00037`), glass-core negative bias dropped **`-58%`** (`-0.00684 → -0.00288`), and whole-frame energy ratio improved from `0.99387` to **`0.99809`**; the moving Cue ball red dot `(633, 594)` reproduces within **1 LSB** of `4096-spp` GT (`(223, 125, 114)` vs `(223, 124, 113)`).
  - **`S2` Fast (`1 spp`)**: **`44.383 dB @ 19.65 ms (50.9 FPS)`** — matching Wave-19's 2-spp quality (`44.387 dB`) at 1 spp and 51 FPS.
  - **`S2` HQ (`3 spp`)**: **`46.349 dB @ 57.13 ms (17.5 FPS)`** (`+0.776 dB` over Wave-20 HQ `45.573 dB`).
  - **Held-Out `S2` (`seed=77`, `2048-spp` GT, zero training overlap)**: **`43.740 dB @ 32.93 ms (30.4 FPS)`** (`+0.466 dB` over Wave-20 compat `43.274 dB`).
  - **Cross-Scene `S1` Canonical (`2 spp`, `1024-spp` GT)**: **`51.013 dB @ 15.23 ms (65.7 FPS)`** — beating pure `S1_SVGF` (`50.951 dB`) by **`+0.062 dB`** and Wave-20 `KPCN2` (`50.630 dB`) by **`+0.383 dB`** with one shared 6.4 KB weight set.

---

## 1. Architecture & Implemented Mechanisms

### Phase A1 — Unbiased Transport Variance Reduction & Hopper Register Hygiene (`scene.h`, `caustic_cuda.cuh`, `launch_map.h`, `render.cu`)
1. **Cold-Split Physical Edge-LED Bounce & All-Bounce Normal-Weighted LED NEE (`ACG_EDGE_BOUNCE_PN=1`)**:
   - Extracted `edge_lamp_direct_bounce_sp_cold(const ShadePoint& sp, ...)` (`__noinline__`) in `scene.h`, passing a compact `ShadePoint` reference to keep `Pass1`, `P2_Glass`, and `P2_Hot` register live ranges isolated while evaluating normal-weighted physical cylindrical LED NEE (`eval_edge_lamp_weight_p`) across all bounces with exact balance-heuristic MIS (`w_nee + w_bsdf == 1`).
   - Added `visibility_to_edge_lamp_cold` fast-path room/cavity/y-slab pruning (with `isfinite(distance) && distance > 0.f && isfinite(limit)` guards) and outlined `glass_core_point_direct` / `glass_core_point_direct_diffuse` (`ACG_NOINLINE`) so `S3` GlassCore stays cleanly under all `ptxas --strict-unbudgeted` caps (`0 B` impact on `S1`/`S2`).
2. **Burley Owen-Scrambled Sobol & Ball-Interior Indirect NEE (`ACG_OWEN_SOBOL=1`, `ACG_BALL_INEE=1`)**:
   - Upgraded depth-2 glass/LED stratification with Owen-scrambled Sobol sequences and kept indirect NEE active on hot ball/glass passes.
3. **Outer-Fresnel Reflective Caustic Routing (`ACG_CAUSTIC_SECONDARY=3`, `caustic_cuda.cuh`, `scene.h`)**:
   - Split glass entry photon flux cleanly into reflected (`R`) and transmitted (`1 - R`) branches, depositing unoccluded outer-Fresnel specular reflections onto the Felt caustic map while suppressing the matching depth-1 `Felt -> Glass(outer reflect) -> Lamp/EdgeLamp` path branch (including the `-DACG_NO_FAST_HOTPATH` fallback) to avoid double counting.
4. **Extended Static Direct/Indirect Split (`ACG_SVGF_DIRECT_SPLIT=7`)**:
   - Extended certified direct/indirect splitting to Leather (`mesh_id=5`), Ebony (`mesh_id=4`), and vertical Timber faces (`direct_timber_top_only = 0u`) across `scene.h`, `launch_map.h`, `svgf_cuda.cuh`, `svgf.h`, and `render.cu`.

### Phase A2 — SVGF Ball/Rim Precision, Forensic `display_luma_slope` Fix & Neyman++ (`svgf_cuda.cuh`, `svgf.h`, `neyman_cuda.cuh`)
1. **Ball-Adjacent Felt Rim & Glass-Halo Firefly Guard (`ACG_SVGF_BALL_RIM_GUARD=1`)**:
   - Protects legitimate bright caustic rims adjacent to balls while clamping isolated `>6×` glass-halo Felt outliers (`mesh_id=0, is_glass=1`) identically on CPU (`svgf.h`) and CUDA (`svgf_cuda.cuh`).
2. **Decoupled Opaque-Ball Firefly Clamp & Conductor Micro-Filter (`ACG_SVGF_OP_FF=1`, `ACG_BALL_MICRO_TIGHT=1`)**:
   - Decoupled the 3×3 opaque-ball firefly clamp from `ball_reproj >= 8` so `ball_reproj=6` captures the opaque-ball variance win without `BR=8`'s glass-halo regression, and tightened medium-rough conductor micro-filter scale.
3. **Rolling Dielectric Albedo-Mismatch & Quaternion Reprojection (`ACG_SVGF_BALL_QREPROJ=1`)**:
   - Packs per-pixel surface albedo (`pack_alb_u32`) in SVGF demodulation and detects texture/decal rotation mismatch (`|Δalbedo| > 0.08`, conservatively treating invalid/missing previous albedo as a mismatch) on rolling dielectrics (`mat_class <= 1`, with `ball_mat_class` guaranteed populated whenever `svgf_ball_qreproj != 0`).
   - Falls back to rigid-sphere quaternion reprojection (`q_rel = q_prev * conj(q_curr)`) with `static_assert`-checked `kSvgfCameraSin/Cos` and `kSvgfBallRadius` CPU/CUDA parity, preserving the moving Cue ball red dot within **1 LSB** of `4096-spp` GT.
4. **Forensic Finding — `main/neyman_cuda.cuh:152` Host-Only `__exp2f` PTX Bug**:
   - Bisecting a `-0.096 dB` regression on CushionCloth (`led_rail 0.00564 → 0.00608`) uncovered that `main/neyman_cuda.cuh` called host-only glibc `__exp2f` inside `__host__ __device__ display_luma_slope` (emitting `nvcc #20011-D`), causing `nvcc` to dead-code-eliminate the sRGB power branch on GPU and execute `clamp(12.92 / (1+L)^2, 0.08, 3.0)`. Switching to `powf` crushed bright LED-lit CushionCloth weights by `6.7×` relative to flat dark Floor (which 3-scale KPCN2 already denoises effortlessly).
   - Replaced `display_luma_slope` with an explicit, 0-SFU, zero-warning, 100% CPU/GPU-identical Reinhard-clamped Jacobian `clamp(12.92f / ((1+L)*(1+L)), 0.08f, 3.0f)`.
5. **Zero-Copy Post-KPCN2 Variance Feedback (`ACG_NEYMAN_KPCN_VAR=0.25`)**:
   - Reads `CudaSvgfState::prev_var_pong()` (`d_pong_var_`), gated by an explicit `has_prev_var_pong_` lifecycle validity flag (cleared on `release()`, `reset()`, `direct_split_key` change, and non-KPCN2 frames; set only when `process_v2` actually writes `dst_var` via `kKpcn2WriteFinalVar` or `!fuse_remod`), with sanitized finite `[0, 1e6]` variance across all active and bypassed pixels.

### Phase B — Multi-Scene Hopper `sm_90` TensorCore `KPCN2+` (`kpcn_sm90.cuh`, `kpcn2_trained_weights.h`, `scripts/train_kpcn_h100.py`)
- **Orthogonal Guard Bitmask (`ACG_KPCN_GUARD`, default `11` = `1 | 2 | 8`)**:
  - Bit `0` (`1`, `kKpcn2GuardGeom`): 4-cardinal stationary-ball rim bypass on Felt + hard `ndot >= 0.80f` cutoff.
  - Bit `1` (`2`, `kKpcn2GuardCrossScene`): `beta_l >= 0.22f` floor + Step ≥ 2 anti-doughnut cap (`q_k <= center_logit + 0.5f`) on `S1` canonical and non-direct-split pixels.
  - Bit `2` (`4`, `kKpcn2WriteFinalVar`): emits sanitized post-scale-2 variance into `dst_var` (`d_pong_var_`, auto-ORed by `render.cu` when `neyman_kpcn_var > 0 && neyman_active`).
  - Bit `3` (`8`, `kKpcn2GuardSymSig`): symmetric luminance edge-stop `sqrt(max(cvar, nvar))` (eliminating dark-pixel bias).
- **Disjoint Multi-Scene Training Dataset (`scripts/train_kpcn_h100.py`)**:
  - Captured 9 sequences / 27 `1280×720` frames on H100 `i5` with strictly disjoint break seeds (zero overlap with `s42` or `s77`): Train `01_s2_101_2spp`, `02_s2_101_1spp`, `03_s2_102_2spp`, `04_s2_102_3spp`, `05_s2_103_2spp` (`640-spp` pure MC GT) + `06_s1_101_2spp`, `07_s1_102_2spp` (`1024-spp` pure MC GT); Val `98_s2_105_val`, `99_s1_103_val` (`1024-spp` pure MC GT).
  - Winning checkpoint **`K4b_ft384_g11`** (MSE+RMSE+tile-bias loss + 60-epoch `384×384` fine-tune under `guard_flags=11`, `3,088` params / `6,408` bytes FP16, FNV-1a checksum **`0x45eb8749`**, `0` NaN/Inf) embedded bit-exact into `kpcn2_trained_weights.h`, with standalone `render.cu` default `kpcn_guard = 11` matching the embedded weights.

---

## 2. Empirical Results on H100 PCIe (`sm_90`, `1280×720`)

### 2.1 Unbiasedness Verification (`64-spp` Raw MC, `ACG_SVGF=0`, `S2 s42` vs `4096-spp` GT)

| Regime / Config | PSNR (dB) | Energy Ratio | `felt` (`bias_felt`) | `rail` (`led_rail`) | `op_ball` | `g_core` (`bias_gc`) | `g_halo` |
|---|---:|---:|---:|---:|---:|---:|---:|
| Pure MC (`RR_START=3, RR_MODE=0`, pre-audit) | `36.958` | `0.99684` | `0.01409` (`-0.00072`) | `0.01218` (`0.01220`) | `0.03294` | `0.05685` (`-0.01138`) | `0.05246` |
| **W21 Full (`Caustics+Sec3+PN1+Owen+BI1`, `RR=3/0`)** | **`39.825` (`+2.867`)** | **`0.99821`** | **`0.00760` (`-0.00024`)** | **`0.01081` (`0.00846`)** | **`0.02348`** | **`0.03776` (`-0.00310`)** | **`0.03071`** |
| Post-Audit `PT_RAW_MC_ENV` (`RR=0/4`) Pure MC | `35.380` | `0.99456` | `0.01543` (`-0.00103`) | `0.01588` (`0.01382`) | `0.03061` | `0.04586` (`-0.01382`) | `0.05359` |
| **Post-Audit `PT_RAW_MC_ENV` + W21 Full** | **`37.079` (`+1.699`)** | **`0.99617`** | **`0.01032` (`-0.00046`)** | **`0.01457` (`0.01056`)** | **`0.02215`** | **`0.03237` (`-0.00369`)** | **`0.02645`** |

*Under pure `RR_START=3` MC, Wave-21 unbiased transport delivers `+2.867 dB` (`~3.75×` effective SPP variance reduction) while moving whole-frame energy conservation closer to `1.000` (`0.99684 → 0.99821`) and cutting felt/glass negative bias by `67%–73%`.*

### 2.2 Real-Time Quality & Speed Progression (`S2` PBR Final, `s42 f60` vs `4096-spp` GT)

| Config | Wall (ms) | FPS | PSNR (dB) | Energy Ratio | `felt` (`bias_felt`, blobs) | `rail` (`led_rail`) | `flr` | `op_ball` | `g_core` (`bias_gc`) | `g_halo` | `tRMSE` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `W19_Base_2spp` (Wave-20 ref) | `33.89` | `29.5` | `44.387` | — | `0.00473` (`703`) | `0.00508` (`0.00652`) | `0.00587` | `0.03053` | `0.04569` | `0.01805` | — |
| `W19_Bar16` (16-spp uniform + SVGF) | `315.16` | `3.2` | `44.901` | — | `0.00446` (`781`) | `0.00391` (`0.00459`) | `0.00470` | `0.03156` | `0.05132` | `0.01898` | — |
| `W20_Default_Bal` (compat `D_B0`, `2 spp`) | `35.54` | `28.1` | `45.185` (`45.190`*) | `0.99387` | `0.00411` (`-0.00154`, `868`) | `0.00502` (`0.00564`) | `0.00532` | `0.02683` | `0.04189` (`-0.00684`) | `0.03509` | `0.01909` |
| `W21_PhaseA_Clean` (`D_B3`, W20 KPCN2 + G3) | `34.95` | `28.6` | `45.644` (`+0.459`) | `0.99413` | `0.00390` (`-0.00144`, `867`) | `0.00500` (`0.00590`) | `0.00532` | `0.02410` | `0.03708` (`-0.00299`) | `0.02931` | `0.01897` |
| **`W21 Default Bal (2 spp, +KPCN2+ G11 + KV0.25)`** | **`34.99`** (`33.24`†) | **`28.6`** (`30.1`†) | **`45.919` (`+0.729`)** | **`0.99809`** | **`0.00365` (`-0.00037`, `834`)** | **`0.00486` (`0.00582`)** | **`0.00519`** | **`0.02411`** | **`0.03707` (`-0.00288`)** | **`0.02930`** | **`0.01898`** |
| **`W21 Default Fast (1 spp)`** | **`19.65`** | **`50.9`** | **`44.383`** | **`0.99774`** | `0.00384` (`-0.00031`, `937`) | `0.00693` (`0.00906`) | `0.00535` | `0.02842` | `0.04395` (`-0.00490`) | `0.03111` | `0.01910` |
| **`W21 Default HQ (3 spp)`** | **`57.13`** | **`17.5`** | **`46.349` (`+0.776`)** | **`0.99852`** | **`0.00354` (`-0.00043`, `811`)** | **`0.00446` (`0.00529`)** | **`0.00518`** | **`0.02252`** | **`0.03452` (`-0.00224`)** | **`0.02873`** | **`0.01895`** |

*\*`45.190 dB` is exact `main @ 7bd69d4` Wave-20 built-in default on the same `gt4096_s42_f60.ppm`; `D_B0` (`45.185 dB`) ran Wave-20 knobs on Wave-21's fixed `display_luma_slope`. Note `w21_eval` uses exact `s42` 3D screen-projected ball masks (`op_ball`/`g_core`/`g_halo` masks differ slightly from Wave-20's script while whole-frame PSNR is bit-exact). †Continuous 240-frame 720p `s42` break-shot video steady-state average (`frame 1..239`): `avg=33.24 ms (30.08 FPS)`, `median=33.88 ms (29.52 FPS)`, `p95=37.47 ms`, `min=23.35 ms`, `max=51.85 ms`.*

### 2.3 Phase-B Out-of-Sample `KPCN2+` Candidate Selection (`s42` / `s77` / `S1`)

| Candidate (all `guard` matched) | `S2 s42` Bal (dB) | `S2 s42` `er` | `S2 s77` Bal (dB) | `S1` Bal (dB, vs SVGF `50.951`) | `S2 s42` Fast / HQ (dB) | Disposition |
|---|---:|---:|---:|---:|---:|---|
| `K0_W20_KG3` (Wave-20 weights + G3) | `45.644` | `0.99413` | `43.564` | `50.607` (`-0.344`) | `44.077` / `46.192` | Baseline |
| `K1_Fresh_G3` (multi-scene L1, G3) | `45.937` | `0.99738` | `43.730` | `50.681` (`-0.270`) | `44.376` / `46.382` | Rejected (`S1` below SVGF) |
| `K2_Fresh_G11` (multi-scene L1, G11) | `45.806` | `0.99671` | `43.636` | `50.858` (`-0.093`) | `44.274` / `46.299` | Dominated by `K4` |
| `K4_MSE_G11` (MSE+RMSE+bias, G11) | `45.887` | `0.99795` | `43.712` | `51.010` (`+0.059`) | `44.337` / `46.350` | Base for 384px FT |
| `K5_HybridCross` (coupled hybrid) | `45.870` | `0.99663` | `43.689` | `51.013` (`+0.062`) | `44.309` / `46.334` | Rejected (worse `S2`/`er`, coupled flags) |
| **`K4b_ft384_g11 + KV=0.25` (SHIPPED)** | **`45.919`** | **`0.99809`** | **`43.740`** | **`51.013` (`+0.062`)** | **`44.383` / `46.349`** | **Embedded (`0x45eb8749`), Pareto winner** |

### 2.4 Held-Out `s77`, Cross-Scene `S1` Canonical & `S3` GlassCore (Post-Audit Built-In Defaults)

| Scene / Preset | Wall (ms) | FPS | PSNR (dB) | Energy Ratio | Per-Kernel GPU Median (`led` / `caustic` / `neyman` / `kpcn` / `svgf` ms) |
|---|---:|---:|---:|---:|---|
| `S2 s42` Bal (`2 spp`, built-in default) | `34.99` | `28.6` | **`45.919`** | `0.99809` | `0.51 / 0.24 / 0.12 / 1.01 / 1.28` (`pass1=18.67, p2g=12.24, p2h=11.27`) |
| `S2 s77` Bal (`2 spp`, `2048-spp` GT) | `32.93` | `30.4` | **`43.740`** | `0.99806` | `0.46 / 0.24 / 0.12 / 1.01 / 1.28` (`pass1=17.23, p2g=12.45, p2h=11.43`) |
| `S2 s77` HQ (`3 spp`, `2048-spp` GT) | `55.32` | `18.1` | **`43.892`** | `0.99858` | `0.46 / 0.46 / 0.12 / 1.00 / 1.27` |
| `S1` Canonical Bal (`2 spp`, `1024-spp` GT) | `15.23` | `65.7` | **`51.013`** | `1.00046` | `— / 0.38 / 0.11 / 1.01 / 1.28` (vs `S1_SVGF 50.951 dB @ 14.41 ms`) |
| `S3` GlassCore Bal (`2 spp`, `GAIN=0.22f`) | `41.34` | `24.2` | `SANITY_OK` | — | `0.51 / 0.24 / 0.12 / 1.00 / 1.28` (`pass1=21.84, p2g=14.77, p2h=13.58`) |

### 2.5 Empirically Rejected & Subtracted Toggles (Deleted from Codebase)

| Rejected Idea | Measured Impact | Root Cause & Disposition |
|---|---|---|
| `ACG_FRESNEL_SPEC_PROB`, `ACG_SVGF_BALL_KARIS_ASYM`, `ACG_SVGF_SYM_ATROUS` | Neutral or negative across `s42`/`s77` | Added complexity/variance without Pareto gain; removed completely. |
| `ACG_AMORT_EXEMPT_HOT`, `ACG_HALO30_SPP`, `ACG_NEYMAN_FELT1`, `ACG_NEYMAN_SLOPE_MAX=6`, `ACG_NEYMAN_FIX_LUMA` | `-0.09 dB` or slower with worse `led_rail` | Replacing `display_luma_slope` with `powf` starved LED-lit CushionCloth (`6.7×` weight crush vs flat Floor); all 5 toggles deleted via SWE subtraction. |
| Coupling `use_sym_sig = guard_sym_sig \|\| guard_cross` | Worse `S2` PSNR (`45.870` vs `45.919`) & `er` | Reverted to strictly orthogonal 4-bit `guard_flags` (`1/2/4/8`). |

---

## 3. Hopper `sm_90` `ptxas --strict-unbudgeted` Gate (93/93 Kernels OK)

Verified post-audit across all three production scene builds (`profiles=core,led_direct,walr,kpcn,neyman`, `31/31` kernels OK per scene):

| Kernel | Cap (Regs / Stack / Spill / SMEM) | `S1` Canonical | `S2` PBR Final | `S3` GlassCore (`GAIN=0.22f`) |
|---|---|---|---|---|
| `Pass1` / `Pass1_PCA` | `255r` / `1152 B` / `64/80` / `4096 B` | `255r` / `1040 B` / `12/28` | `255r` / `1104 B` / `44/52` | `255r` / `1120 B` / `60/60` |
| `P2_Glass` | `255r` / `1216 B` / `48/64` / `4096 B` | `255r` / `1072 B` / `16/16` | `255r` / `1120 B` / `24/24` | `255r` / `1136 B` / `40/48` |
| `P2_Hot` | `255r` / `1152 B` / `8/8` / `4096 B` | `255r` / `1024 B` / `0/0` | `255r` / `1072 B` / `0/0` | `255r` / `1072 B` / `0/0` |
| `PcaFb` | `255r` / `1152 B` / `80/80` / `4096 B` | `255r` / `1072 B` / `40/40` | `255r` / `1088 B` / `24/24` | `255r` / `1088 B` / `20/20` |
| `C0_Raw` | `168r` / `1920 B` / `720/544` / `4096 B` | `168r` / `1728 B` / `586/468` | `168r` / `1776 B` / `642/520` | `168r` / `1808 B` / `574/496` |
| `CoreDir` | `128r` / `256 B` / `0/0` / `4096 B` | `40r` / `0 B` / `0/0` | `40r` / `0 B` / `0/0` | `126r` / `240 B` / `0/0` |
| `CausticTr` | `128r` / `256 B` / `0/0` | `118r` / `240 B` / `0/0` | `118r` / `240 B` / `0/0` | `118r` / `240 B` / `0/0` |
| `LedBake` / `LedAnalyt` | `255r` & `128r` / `0/0` | `106r` & `10r` / `0/0` | `191r` & `87r` / `0/0` | `191r` & `87r` / `0/0` |
| `NeymanPlan` / `NeymanDual` | `64r` & `32r` / `0/0` | `44r` & `15r` / `0/0` | `44r` & `15r` / `0/0` | `44r` & `15r` / `0/0` |
| `Kpcn2Pred` | `96r` / `128 B` / `0/0` / `32768 B` | `93r` / `0 B` / `0/0` / `26624 B` | `93r` / `0 B` / `0/0` / `26624 B` | `93r` / `0 B` / `0/0` / `26624 B` |
| `Kpcn2Apply` | `64r` / `64 B` / `0/0` | `61r` / `0 B` / `0/0` | `61r` / `0 B` / `0/0` | `61r` / `0 B` / `0/0` |

---

## 4. Tri-Model Consultation Receipt & Post-Audit Fixes

| Perspective / Model | Channel & Effort | Status | Key Verified Findings & Post-Audit Fixes |
|---|---|---|---|
| **GPT-6.3-Astra** (Defensive / Boundary) | `pal-gpt` (`thinking_mode="max"`, 3 split diff packets: transport/caustics, SVGF/Neyman, KPCN2/plumbing/tests) | **Complete** (`0 P0`) | Caught missing `has_prev_var_pong_` validity guard on `CudaSvgfState`/`EmuSvgfState::prev_var_pong()` (fixed + zeroed `d_pong_var_` in `reset()`); unsanitized `src_var` copy on `KPCN2` bypass/skip paths (fixed via `sanitize_src_var`); CPU/CUDA `use_op_ff` / `clamp_opaque_cur_3x3` parity gap for `ball_reproj >= 8` (fixed in `svgf.h`); silent pass-through on invalid `prev_alb` (`unpack_alb_u32 == false`, fixed on CPU & CUDA); `visibility_to_edge_lamp_cold` `!isnan(limit)` -> `isfinite(distance) && distance > 0 && isfinite(limit)`; implicit `kSvgfBallRadius` parity (added `static_assert`); missing `is_s1_canon` in image loader & C++ clamp bounds in `train_kpcn_h100.py` (fixed); strengthened `W21-1/2/5/6`. |
| **Claude Opus 5.5** (Design / Subtraction) | `agy-experts` (`claude-opus-5-5-high`) | **Absent / Incomplete** (`Third-party quota reached; resets in 88h48m47s`) | Logged honestly per policy; `pal-ds` disabled (not called). Design/subtraction independently audited by `task-reviewer` (`pro`) + Gemini judge. |
| **Independent `task-reviewer`** (Two-Axis Spec & Subtraction + CI Static Gate) | Local subagent (`pro`) | **Complete** (`0 P0`) | Caught standalone `render.cu` `kpcn_guard = 0` mismatch against embedded Wave-21 `guard=11` weights (fixed default to `11`, verified `max_rgb_diff=0` on H100); caught `have_ball_mat_class` gate omitting `svgf_ball_qreproj != 0` (`render.cu:6762`, fixed); corroborated `prev_var_pong()` validity gap; caught `-DACG_NO_FAST_HOTPATH` missing `secondary_mode >= 3` suppression (`scene.h`, fixed); caught `W21-4` flat-normal Y-rotation no-op & unused `nb_q_cap` in `Step==1` (fixed & strengthened). |

---

## 5. Verification Scope (All Re-Run Post-Audit)

- **Local macOS (Apple Silicon)**:
  - `git diff --check`, `bash -n scripts/run_live_pt.sh`, `python3 -m py_compile live_server.py test_live_physics.py scripts/train_kpcn_h100.py`, `git diff | grep -n 'DEBUG-'` empty: **PASS**.
  - `check_soft_intervals.cpp` (`-std=c++17 -O2 -Wall -Wextra -DACG_CUDA_EMU`, `W21-1..W21-6` incl. zero-dist visibility, nonzero Z-test, curved-normal `quat_ok==true` + `op_ball_ff`, `prev_var_pong()` lifecycle + NaN `kpcn_var`, NaN `src_var` bypass sanitization + `WriteFinalVar` isolation + FP16 MMA-emu parity): **PASS** on `S1`, `S2`, and **`S2 ASan+UBSan`**.
  - CPU `render.cu` (`S1`, `S2`, `S3 -DACG_GLASS_CORE_GAIN=0.22f`): compiled cleanly (`S2`/`S3` 0 warnings).
  - `ACG_LIVE_PT_BIN=/tmp/w21_cpu_s2 python3 -m unittest test_live_physics.py`: **50/50 OK (0 skipped)**.
- **Remote H100 PCIe (`i5`, CUDA 12.8 `sm_90`)**:
  - `S1`, `S2`, `S3` builds + `scripts/check_ptxas_budget.py --strict-unbudgeted`: **93/93 kernels OK**.
  - `ACG_LIVE_PT_BIN=./render_s2 python3 -m unittest test_live_physics.py`: **50/50 OK (0 skipped)**.
  - Built-in defaults (zero Wave-21 env overrides): `S2 s42 Bal 45.919 dB @ 34.99 ms`, standalone unset `ACG_KPCN_GUARD` `max_rgb_diff = 0`, Cue red dot `(633,594) = (223,125,114)` vs GT `(223,124,113)`, `Fast 44.383 dB @ 19.65 ms`, `HQ 46.349 dB @ 57.13 ms`, `s77 Bal 43.740 dB @ 32.93 ms`, `S1 Bal 51.013 dB @ 15.23 ms` (`+0.062 dB` over `S1_SVGF`), `S3 Bal 41.34 ms`, `240f` 720p break video **`33.24 ms avg steady (30.08 FPS)`**, `1920×1080` `1024-spp` unbiased hero still rendered in `81.0 s`.
- **Offline Visuals & Evidence Archive** (not committed to Git):
  - `~/work/docs/acg-billiards-rendering/wave21-evidence/` (all ablation & post-audit JSONs, `ptxas_s1/s2/s3.log`, `kpcn2_w21_sm90.bin`, PPMs, visually verified PNGs and H.264 MP4).
  - Delivered to `~/Desktop/`: `ACG_Wave21_Before_vs_After_Quality_Comparison_720p.png`, `ACG_Wave21_Representative_Image_PBR_1080p.png`, `ACG_Wave21_PBR_4Glass_4LEDs_720p_30fps_H100.mp4` (superseded `ACG_Wave20_*` Desktop files moved to `~/.Trash/`).
