# Wave-22: Apex Bias-Wall Breakthrough & Hopper `sm_90` Warp-Aligned Infra Report

- **Branch**: `feat/wave22-bias-wall-and-infra` (off `main @ 9da3dba`)
- **Primary Target**: Real-time `1280×720` `S2` PBR Final (`-DACG_SCENE_LHF=1`, 4 glass balls + 4 physical cylindrical edge LEDs, Toksvig micro-weave felt) plus held-out `S2 s77`, cross-scene `S1` Canonical (`-DACG_SCENE_LHF=0`), and `S3` GlassCore (`-DACG_SCENE_LHF=1 -DACG_GLASS_CORE_GAIN=0.22f`) on **NVIDIA H100 PCIe (`sm_90`, Slurm node `i5`, CUDA 12.8)**.
- **Production Build Flags** (matching `scripts/run_live_pt.sh h100`):
  - `S1` (Canonical): `nvcc -O3 -std=c++17 -arch=sm_90 --use_fast_math -Xcompiler=-fopenmp,-O3 -DACG_CUDA_MIN_BLOCKS=2 -DACG_CUDA_FAST_MATH=1 -DACG_SCENE_LHF=0 render.cu -o render_s1 -lrt`
  - `S2` (PBR Final): same flags with `-DACG_SCENE_LHF=1`
  - `S3` (GlassCore): same flags with `-DACG_SCENE_LHF=1 -DACG_GLASS_CORE_GAIN=0.22f`
- **GPU Clock Disclosure**: Post-audit verification ran on `i5` NVIDIA H100 PCIe (`345 MHz` idle before run → `1755 / 1755 MHz` sustained boost during workload, `48.49 → 84.62 W`, `35 → 39 °C`). All apples-to-apples comparisons within each ablation table were recorded on the same allocation; all `4096-spp` / `2048-spp` / `1024-spp` ground truths are finite-sample unbiased Monte Carlo references (retaining minor intrinsic MC variance on grazing caustics).
- **Headline Results (Zero Env Overrides — Built-In Defaults)**:
  - **`S2` PBR Final (`seed=42`, `2 spp` built-in `balanced` default, `4096-spp` GT)**: **`46.099 dB`** (`+0.180 dB` over Wave-21 `45.919 dB`, `+0.909 dB` over Wave-20 `45.190 dB`, `+1.712 dB` over Wave-19 `44.387 dB`, `+1.198 dB` over uniform `16-spp + SVGF`) at **`34.70 ms` (`28.8 FPS`, `-0.29 ms` faster than Wave-21 `34.99 ms`)** on peak break frame 60, and **`32.68 ms` avg steady (`30.60 FPS`) / `33.32 ms` median (`30.01 FPS`)** across a continuous **240-frame 720p break shot** (both mean and median ≥ 30.0 FPS!).
  - **Bias Wall & Border Reduction**: Whole-frame energy ratio improved from `0.99809` to **`0.99850`**, Felt negative bias dropped a further **`-46%`** (`-0.00037 → -0.00020`), LED-border RMSE (`led_bdr`) dropped **`-26.7%`** (`0.01622 → 0.01190`), opaque-ball RMSE dropped **`-6.1%`** (`0.02411 → 0.02263`), opaque-rim RMSE dropped **`-4.2%`** (`0.02092 → 0.02004`), and the moving Cue ball red dot `(633, 594)` reproduces at **`(223, 124, 114)` vs `4096-GT (223, 124, 113)`** (R exact, G exact, B within 1 LSB).
  - **`S2` Fast (`1 spp`)**: **`44.402 dB @ 19.70 ms (50.8 FPS)`** (`+0.019 dB` over Wave-21 `44.383 dB`, `er = 0.99818`).
  - **`S2` HQ (`3 spp`)**: **`46.428 dB @ 57.25 ms (17.5 FPS)`** (`+0.079 dB` over Wave-21 `46.349 dB`, `er = 0.99877`).
  - **Held-Out `S2` (`seed=77`, `2048-spp` GT)**: Balanced **`43.901 dB @ 32.51 ms (30.8 FPS)`** (`+0.161 dB` over Wave-21 post-audit `43.740 dB` / `+0.100 dB` same-eval `43.801 dB`, `-0.42 ms` faster); HQ **`44.007 dB @ 55.24 ms (18.1 FPS)`** (first time crossing `44.00 dB` on held-out `s77`, `+0.115 dB` over Wave-21 `43.892 dB`).
  - **Cross-Scene `S1` Canonical (`2 spp`, `1024-spp` GT)**: **`51.054 dB @ 15.08 ms (66.3 FPS)`** (`+0.041 dB` over Wave-21 `51.013 dB`, `+0.056 dB` above `S1_SVGF_Ref 50.998 dB`, `-0.15 ms` faster).
  - **Cross-Scene `S3` GlassCore (`2 spp`, `GAIN=0.22f`)**: **`41.10 ms (24.3 FPS)`** (`-0.24 ms` faster than Wave-21 `41.34 ms`), **`93/93` `ptxas --strict-unbudgeted` PASS**.

---

## 1. Architecture & 4 LOO-Proven Mechanisms + Iso-FPS Reinvestment

Wave-22 began with a systematic residual-error dissection of Wave-21's `45.919 dB` plateau, exposing four concrete structural bottlenecks (pinhole-vs-thin-lens DoF mismatch at LED-Timber borders, Pass-1 amortized warp mismatch against Neyman `8×4` warp tiles, SVGF Pass-3 `short_hist` box-blurring of moving-ball silhouettes/wakes before KPCN2, and isoluminant chromatic rim bleed at ball-adjacent Felt pixels). After 20+ isolated H100 arms, exact leave-one-out (LOO) ablations on both `s42` and held-out `s77`, and strict SWE subtraction of 10 non-winning experiments, exactly **4 strictly LOO-positive features** and **1 iso-FPS reinvestment** ship:

1. **Startup 4D Thin-Lens Owen-Sobol DoF LED Bake & Certified `d=2` Pure-Timber Ownership (`ACG_LED_DOF_BAKE=32`, `led_direct_cuda.cuh`)** — **`+0.077 dB` LOO on `s42`, `0.00 ms` steady-state**:
   - `make_thin_lens_camera_ray(...)` replicates `acg_scene_detail::camera(...)` (`camera_aperture = 0.004f`, focused at `y = radius`) driven by 4D Owen-scrambled Sobol `(jx, jy, u_rad, u_phase)`, replacing the legacy `2×2` pinhole bake when `dof_bake_spp` ∈ `[2, 32]` (`0` preserves bit-exact legacy pinhole; `1` rejected explicitly).
   - Transparent `Grille` holes (`coverage(p)`) continue primary traversal (`max_g_iter = 4`, Sobol dim 4) to underlying Floor geometry; direct `EdgeLamp` self-emission hits contribute zero reflected radiance so mixed border pixels naturally scale by `(1 - α_led)` when normalizing by `dof_bake_spp`.
   - Packs sampled co-planar Timber certification into bit 4 (`kStaticVisPureTimber = 1u << 4`) of the existing 1 B/px `static_vis_flag` (`0 B` extra VRAM) when the center ray and all `dof_bake_spp` thin-lens rays hit front-facing `Timber` with `dot(hit.normal, center_n) > 0.85f` and `|dot(p - center_p, center_n)| <= 0.005f`. `is_led_owned_pixel` then safely recovers `d=2` pure Timber pixels bordered by 1-px EdgeLamp dilation (`mid==30`) while **preserving** `kLedOwnedDepthDiffMax` / `kLedOwnedNormalCosMin` geometric discontinuity checks (caught & hardened in GPT P1 audit) and still rejecting `mid==29`, balls (`>=100`), and glass halos.
   - `LedBake`: `200r/255`, `stk=240B/320`, `0/0` spill (`0.00 ms` per frame after startup bake).

2. **Amortization-Aligned 32-Lane Neyman Warp-Tiles (`ACG_NEYMAN_AMORT_ALIGN=1`, `neyman_cuda.cuh`, `render.cu`)** — **`-1.16 ms` AND `+0.020 dB` LOO**:
   - Previously, `render_pixels` under `rt_amortize >= 3` dispatched 32-lane warps via `acg_launch::acg_tile_pixel_amort` (`4-px horizontal × 8 even-or-odd rows`), while `cuda_neyman_plan_kernel` computed `tile_pass1_spp` on regular `8×4` warp tiles (`acg_tile_pixel`). Every amortized Pass-1 warp therefore straddled 2–4 distinct Neyman tiles with mixed `1-spp` / `2-spp` loop counts, causing intra-warp tail divergence.
   - `amort_align=1` aligns `cuda_neyman_plan_kernel` directly to `acg_tile_grid_amort` / `acg_tile_pixel_amort` with O(1) lookup `warp_tile_id_amort(px, py, tile_nx) = (((py >> 4) << 1) | (py & 1)) * tile_nx + (px >> 2)`, propagated to Pass-1 via zero-ABI `__constant__ int d_neyman_amort_align` locked in step with `eff_rt_amortize >= 3` across frame 0, steady frames, and live-pipe history resets.
   - `plan_neyman_cpu` shares a single deduplicated 5-stage butterfly reduction (`offsets {16, 8, 4, 2, 1}`) matching CUDA FP32 rounding bit-for-bit, with dynamic `tile_nx()`/`tile_ny()` layout sync, legacy height-boundary preservation (`524273..524280` when `amort_align=0`), and signed 32-bit index overflow checks.
   - `NeymanPlan`: `45r/64`, `0B` stack, `0/0` spill (`0.131 ms`). Also enabled `#pragma omp parallel for` in `build_svgf_static_gbuffer` under `-Xcompiler -fopenmp` for faster startup.

3. **SVGF Pass-3 Variance-Only `short_hist` Guard on Felt (`ACG_SVGF_SHORT_HIST_GUARD=1`, `svgf.h`, `svgf_cuda.cuh`)** — **`+0.018 dB` LOO, `er +0.00039`**:
   - Pixel bisection on Ball 4's moving silhouette exposed that `gpu_svgf_short_hist_pixel` was overwriting `ping_col[i]` with an unweighted `3×3` box blur on every moving-ball silhouette & wake Felt pixel with `history_len < 4` (crushing Ball 4 silhouette `[136,140,142] → [78,107,95]` *before* KPCN2 ever ran).
   - `ACG_SVGF_SHORT_HIST_GUARD=1` (active on both CPU `svgf.h` and CUDA `svgf_cuda.cuh`) computes spatial `ping_var` with 4-cardinal ball-silhouette & `ring_tag & 0x20u` neighbor exclusion while keeping `ping_col` unblurred on Felt (`mid==0`), preserving sharp moving wakes, caustics, and silhouettes for KPCN2.

4. **Bidirectional Ball-Rim Guard in `KPCN2+` (`kKpcn2GuardRimBidir = 1u << 4`, `ACG_KPCN_GUARD=27`, `kpcn_sm90.cuh`, `scripts/train_kpcn_h100.py`)** — **`+0.004 dB` LOO on both `s42` and held-out `s77`**:
   - Extends Felt stationary-ball rim bypass from 4-cardinal to all 8-neighbors AND excludes 4-cardinal ball-adjacent Felt neighbors inside the `3×3` bilateral loop across all three dilated scales (`Step = 1, 2, 4`), blocking isoluminant chromatic rim bleed from colored billiard balls onto outer green Felt.
   - Standalone `render.cu` default `kpcn_guard` updated from `11` to `27` (`1 | 2 | 8 | 16`), verified bit-exact (`max_rgb_diff = 0`) against explicit `ACG_KPCN_GUARD=27`. `Kpcn2Apply`: `62r/64`, `0B` stack, `0/0` spill.

5. **Iso-FPS Balanced Budget Reinvestment (`live_server.py`)**:
   - Reinvesting `NeymanAmortAlign`'s `-1.16 ms` savings into `PT_PRESETS['balanced']` (`ACG_RT_BALL_SPP: 12 → 16`, `ACG_RT_STATIC_BALL_SPP: 6 → 8`, moving `ACG_RT_STATIC_BALL_SPP` out of `PT_COMMON_ENV` into `balanced` so all three presets specify it explicitly) delivers **`+0.085 dB`** extra on `S2 s42` (`46.014 → 46.099 dB`), **`+0.037 dB`** on `S2 s77` (`43.864 → 43.901 dB`), and **`+0.084 dB`** on `S1` (`50.970 → 51.054 dB`), while remaining **strictly faster than Wave-21 on every single scene**.

---

## 2. Empirical Results on H100 PCIe (`sm_90`, `1280×720`)

### 2.1 Unbiasedness Verification (`64-spp` Raw MC, `ACG_SVGF=0`, `ACG_STBN=0`, `S2 s42` vs `4096-spp` GT)

| Regime / Config | Wall (ms) | PSNR (dB) | Energy Ratio | `felt` (`bf`) | `rail` (`led_bdr`) | `op` (`orim`) | `gc` (`bgc`) | `gh` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Post-Audit `PT_RAW_MC_ENV` (`RR=0/4`) Pure MC | `1441.80` | `35.133` | `0.99423` | `0.01541` (`-0.00104`) | `0.01588` (`0.01485`) | `0.03297` (`0.04703`) | `0.05962` (`-0.01201`) | `0.05471` |
| **Post-Audit `PT_RAW_MC_ENV` + W22 Full Transport** | `1530.91` | **`36.763` (`+1.630`)** | **`0.99584`** | **`0.01041` (`-0.00047`)** | **`0.01487` (`0.00984`)** | **`0.02303` (`0.01712`)** | **`0.03863` (`-0.00345`)** | **`0.03088`** |

*Zero transport bias regression; `led_direct_cuda.cuh`, `neyman_cuda.cuh`, `svgf*`, and `kpcn_sm90.cuh` leave raw Monte Carlo transport strictly unbiased.*

### 2.2 Phase-2 Exact Leave-One-Out (LOO) Ablation (`S2 s42` & Held-Out `S2 s77`, Iso-SPP Base)

| Arm | `S2 s42` PSNR (dB) | `Δ` vs `Full_6` | `s42` Wall (ms) | `s42` `er` | `s42` `lbdr` | `s42` `op` | `S2 s77` PSNR (dB) | `s77` `gc` | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `W21_Recovered_Base` (Round-2 ref) | `45.919` | — | `35.17` | `0.99809` | `0.01622` | `0.02411` | `43.801` | `0.04354` | Wave-21 Baseline |
| `Full_6` (4 kept + `GHaloLin` + `BallCore`) | `46.008` | `0.000` | `34.27` | `0.99850` | `0.01311` | `0.02420` | `43.863` | `0.04463` | Superseded by `Clean_4` |
| `LOO_noGHaloLin` | `46.007` | `-0.001` | `34.07` (`-0.20`) | `0.99849` | `0.01311` | `0.02420` | **`43.867` (`+0.004`)** | **`0.04354`** | **Subtract `GHaloLin`** (hurt `s77`/`gc`, `+0.20 ms`) |
| `LOO_noBallCore` | **`46.016`** | **`+0.008`** | `34.18` (`-0.09`) | `0.99850` | `0.01315` | **`0.02406`** | `43.859` | `0.04463` | **Subtract `BallCoreSharp`** (hurt `s42`/`op`) |
| `LOO_noRimBidir` (`guard=11` vs `27`) | `46.005` | `-0.003` | `34.29` | `0.99852` | `0.01311` | `0.02423` | `43.859` (`-0.004`) | `0.04463` | **KEEP `RimBidir`** (`+0.003/+0.004 dB` on both) |
| `LOO_noShortHist` | `45.996` | `-0.012` | `34.16` | `0.99810` | `0.01311` | `0.02419` | — | — | **KEEP `ShortHistGuard`** (`+0.012..+0.018 dB`, `er +0.00040`) |
| `LOO_noLedDoF` | `45.937` | `-0.071` | `34.20` | `0.99847` | `0.01616` | `0.02421` | — | — | **KEEP `LedDoFBake=32`** (`+0.071..+0.077 dB`, `lbdr -19%`) |
| `LOO_noNyAmort` | `45.994` | `-0.014` | `35.34` (`+1.07`) | `0.99849` | `0.01317` | `0.02423` | — | — | **KEEP `NeymanAmortAlign`** (`-1.07..-1.16 ms` AND `+0.014..+0.020 dB`) |
| **`Clean_4` (4 LOO-proven kept, Iso-SPP)** | **`46.014`** | **`+0.006`** | **`34.10`** | **`0.99849`** | **`0.01315`** | **`0.02406`** | **`43.864`** | **`0.04354`** | **Clean Iso-SPP Core (`+0.095 dB`, `-1.07 ms`)** |

### 2.3 Iso-FPS Budget Reinvestment Pareto Sweep (`Clean_4` Base on `S2 s42`)

| Arm | Wall (ms) | `Δms` vs W21 (`35.17`) | PSNR (dB) | `ΔdB` vs W21 (`45.919`) | `op` | `orim` | `gc` | Disposition |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `R0_IsoSPP` (`Clean_4`, `B=12, St=6, G=20`) | `34.18` | `-0.99` | `46.014` | `+0.095` | `0.02406` | `0.02073` | `0.03707` | Fast iso-SPP baseline |
| `R1_BallHalo1` | `34.52` | `-0.65` | `46.043` | `+0.124` | `0.02391` | `0.01971` | `0.03707` | Dominated by `R2` |
| **`R2_Ball16_St8` (`B=16, St=8, G=20`)** | **`35.02`** | **`-0.15`** | **`46.099`** | **`+0.180`** | **`0.02263`** | **`0.02004`** | **`0.03707`** | **SELECTED (best iso-or-faster PSNR on all 3 scenes!)** |
| `R5_Glass22_Halo1` | `35.03` | `-0.14` | `46.095` | `+0.176` | `0.02391` | `0.01971` | `0.03538` | Lower PSNR than `R2` at same ms |
| `R6_Glass24_Only` | `35.15` | `-0.02` | `46.088` | `+0.169` | `0.02406` | `0.02073` | `0.03461` | Lower PSNR & slower than `R2` |
| `R3_Ball16_St8_Halo1` | `35.64` | `+0.47` | `46.129` | `+0.210` | `0.02246` | `0.01882` | `0.03707` | Exceeds Wave-21 frame time |
| `R4_Glass22_Ball16` | `35.57` | `+0.40` | `46.152` | `+0.233` | `0.02263` | `0.02004` | `0.03538` | Exceeds Wave-21 frame time |
| `R8_NyBudget095` | `36.25` | `+1.08` | `46.037` | `+0.118` | `0.02410` | `0.02065` | `0.03706` | Poor dB/ms |

### 2.4 Multi-Scene `KPCN2++` Fine-Tune OOS Gate (Disjoint Seeds `101..103` Train / `105,103` Val)

Two warm-started MPS fine-tune candidates (`--guard-flags 27`, resumed from `kpcn2_w21_sm90.bin` `0x45eb8749`) were evaluated strictly out-of-sample on H100 `i5` against the embedded Wave-21 weights:

| Weights (`ACG_KPCN_GUARD=27`) | `S2 s42` Bal (dB / `er` / `bf`) | `S2 s77` Bal (dB / `er`) | `S1` Bal (dB) | `S2 s42` Fast / HQ (dB) | OOS Gate Verdict |
|---|---|---|---|---|---|
| **`W21_EMBEDDED` (`0x45eb8749`)** | **`46.099` / `0.99850` / `-0.00020`** | **`43.901` / `0.99819`** | `51.054` | **`44.402` / `46.428`** | **KEPT UNTOUCHED** |
| `kpcn2_w22_ftA` (`lr=6e-4, 45ep`) | `45.933` / `0.99546` / `-0.00121` | `43.829` / `0.99596` | `51.095` | `44.208` / `46.334` | **Rejected** (Jensen-concavity darkening on `S2`) |
| `kpcn2_w22_ftB` (`lr=1.2e-3, 60ep`) | `45.982` / `0.99590` / `-0.00117` | `43.856` / `0.99644` | `51.100` | `44.258` / `46.347` | **Rejected** (Jensen-concavity darkening on `S2`) |

*Root cause*: Capturing `S2` training GTs at `640 spp` pure MC (`ACG_CAUSTICS=0`) leaves residual Monte Carlo variance on specular/caustic Felt; because `sRGB(Reinhard(X))` is strictly concave, `E[sRGB(Reinhard(X))] < sRGB(Reinhard(E[X]))`, causing fine-tuning to pull `S2` Felt energy downward (`bf: -0.00020 → -0.00117`). By contrast, `S1` used lower-variance `1024-spp` GTs and gained `+0.046 dB`. Under our strict cross-scene OOS gate, `0x45eb8749` remains superior on 4/5 benchmarks and is kept verbatim with zero weight churn.

### 2.5 Post-Audit Built-In Default Verification Across All Scenes & Presets (Zero Env Overrides)

| Scene / Preset | Wall (ms) | FPS | PSNR (dB) | `er` | `felt` (`bf`) | `rail` (`lbdr`) | `op` (`orim`) | `gc` (`bgc`) | Per-Kernel GPU Median (`pass1` / `p2g` / `p2h` / `led` / `caust` / `ny` / `kpcn` / `svgf` ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`S2 s42` Bal (`2 spp`, built-in)** | **`34.70`** (`32.68`†) | **`28.8`** (`30.6`†) | **`46.099`** | **`0.99850`** | `0.00341` (`-0.00020`) | `0.00469` (`0.01190`) | `0.02263` (`0.02004`) | `0.03707` (`-0.00283`) | `17.75 / 12.68 / 11.56 / 0.51 / 0.24 / 0.13 / 1.06 / 1.34` |
| `S2 s42` Bal (unset `ACG_KPCN_GUARD`) | `34.83` | `28.7` | `46.099` | `0.99850` | `0.00341` (`-0.00020`) | `0.00469` (`0.01190`) | `0.02263` (`0.02004`) | `0.03707` (`-0.00283`) | **`max_rgb_diff = 0` vs explicit `ACG_KPCN_GUARD=27`** |
| **`S2 s42` Fast (`1 spp`, built-in)** | **`19.70`** | **`50.8`** | **`44.402`** | `0.99818` | `0.00359` (`-0.00012`) | `0.00690` (`0.01567`) | `0.02842` (`0.02221`) | `0.04394` (`-0.00475`) | `10.93 / 5.19 / 3.99 / 0.51 / 0.14 / 0.14 / 1.06 / 1.34` |
| **`S2 s42` HQ (`3 spp`, built-in)** | **`57.25`** | **`17.5`** | **`46.428`** | `0.99877` | `0.00333` (`-0.00032`) | `0.00430` (`0.01119`) | `0.02258` (`0.01975`) | `0.03452` (`-0.00220`) | `25.99 / 28.29 / 27.34 / 0.51 / 0.47 / 0.12 / 1.06 / 1.33` |
| **`S2 s77` Bal (`2 spp`, `2048-GT`)** | **`32.51`** | **`30.8`** | **`43.901`** | `0.99819` | `0.00575` (`-0.00044`) | `0.00487` (`0.01320`) | `0.02574` (`0.02270`) | `0.04354` (`-0.00084`) | `16.36 / 12.83 / 11.94 / 0.46 / 0.24 / 0.13 / 1.06 / 1.34` |
| **`S2 s77` HQ (`3 spp`, `2048-GT`)** | **`55.24`** | **`18.1`** | **`44.007`** | `0.99865` | `0.00571` (`-0.00046`) | `0.00462` (`0.01269`) | `0.02554` (`0.02262`) | `0.04319` (`-0.00132`) | `27.82 / 24.45 / 23.50 / 0.46 / 0.46 / 0.12 / 1.06 / 1.33` |
| **`S1` Canonical Bal (`2 spp`, `1024-GT`)** | **`15.08`** | **`66.3`** | **`51.054`** | `1.00054` | `0.00205` (`+0.00010`) | `0.00278` (`0.00000`) | `0.01418` (`0.01048`) | `0.02302` (`+0.00682`) | `7.50 / 4.44 / 4.01 / — / 0.38 / 0.12 / 1.06 / 1.34` |
| `S1_SVGF_Ref` (`ACG_KPCN=0`) | `14.26` | `70.1` | `50.998` | `0.99934` | `0.00201` (`-0.00009`) | `0.00277` (`0.00000`) | `0.01512` (`0.01086`) | `0.02302` (`+0.00680`) | `7.50 / 4.45 / 4.01 / — / 0.38 / 0.11 / — / 0.58` |
| **`S3` GlassCore Bal (`2 spp`, `GAIN=0.22`)** | **`41.10`** | **`24.3`** | `SANITY_OK` | — | — | — | — | — | `21.08 / 15.32 / 13.93 / 0.51 / 0.24 / 0.13 / 1.06 / 1.34` |

*†Continuous 240-frame 720p `s42` break-shot video steady-state (`frame 1..239`): `avg_steady = 32.68 ms (30.60 FPS)`, `med_steady = 33.32 ms (30.01 FPS)`, `p95 = 36.96 ms`, `min = 22.71 ms`, `max = 52.05 ms`, `0` queue overflows (`glass_overflow=0 hot_overflow=0`). `1920×1080` `1024-spp` unbiased hero still rendered in `81.09 s`.*

### 2.6 Empirically Rejected & Subtracted Experiments (Zero Code Left Behind)

| Rejected Experiment | Measured Impact | Root Cause & Disposition |
|---|---|---|
| `lens_sobol_owen` in `scene.h::camera()` + `ACG_NOINLINE` `edge_lamp_direct_d0_sp_cold` | `-0.046 dB`, `+1.86 ms`, `Pass1` spill `44/52 → 62/80`, `S3 Pass1 78/88 FAIL` | Extra register/ABI spill in `Pass1`; completely reverted. |
| `caustic_cuda.cuh` `blur_mode = 0/1/2` | `-0.121 / -0.052 / -0.018 dB` | Reduced caustic smoothing increased Felt variance; completely reverted. |
| `ACG_STATIC_GBUF_DOF` (all-static & Floor-only) | `-0.013 dB` / `-0.019 dB` | `Grille` `coverage(p)` vs static G-buffer albedo mismatch; subtracted. |
| `ACG_W22_BALL_RIM_REPROJ` (`1/2`) | `-0.036 dB` | Variance spike exceeded silhouette sharpening; subtracted. |
| `ACG_P2_SCHED=1|2` (reorder `P2_Hot` vs `P2_Glass`) | `+0.26 ms` slower | Both 255-reg kernels run 2 CTAs/SM (100% SM-throughput bound, zero free slack); subtracted. |
| `ACG_W22_GLASS_RIM_SPP` | `0.013 dB/ms` vs `0.036 dB/ms` (`BALL_SPP`), `+8 B` `Pass1_PCA` spill | Strictly worse efficiency and spill; subtracted. |
| `ACG_W22_GHALO_LIN` | `s77 -0.004 dB`, `gc 0.04354 → 0.04463`, `+0.20 ms` | Linear glass halo hurt held-out `s77` glass cores; subtracted cleanly. |
| `ACG_W22_BALL_CORE` | `s42 -0.008 dB`, `op 0.02406 → 0.02420` | Tighter opaque-ball micro-filter increased ball variance on `s42`; subtracted cleanly. |
| `kKpcn2GuardFeltShadow`, `glass_split == 6` | `0.000 dB` / `-0.006 dB` | Zero or negative quality gain; subtracted. |
| `kpcn2_w22_ftA/ftB` (640-spp S2 GT fine-tune) | `S2 s42 -0.117..-0.166 dB`, `er -0.0026` | Jensen-concavity darkening from 640-spp S2 GT variance; rejected via OOS gate. |

---

## 3. Hopper `sm_90` `ptxas --strict-unbudgeted` Gate (`93/93` Kernels OK)

Verified post-audit across `S1`, `S2`, and `S3` (`profiles=core,led_direct,walr,kpcn,neyman`, `31/31` kernels OK per scene, `rc=0` on all 3):

| Kernel | `S1` Canonical (`reg / stk / spill`) | `S2` PBR Final (`reg / stk / spill`) | `S3` GlassCore (`reg / stk / spill`) | Budget Cap | Status |
|---|---|---|---|---|---|
| `Pass1` | `255r / 1040B / 12/28` | `255r / 1104B / 44/52` | `255r / 1120B / 60/60` | `255r / 1152B / 64/80` | **OK** |
| `Pass1_PCA` | `255r / 1040B / 12/28` | `255r / 1104B / 44/52` | `255r / 1120B / 60/60` | `255r / 1152B / 64/80` | **OK** |
| `P2_Glass` | `255r / 1072B / 16/16` | `255r / 1120B / 24/24` | `255r / 1136B / 40/48` | `255r / 1216B / 48/64` | **OK** |
| `P2_Hot` | `255r / 1024B / 0/0` | `255r / 1072B / 0/0` | `255r / 1072B / 0/0` | `255r / 1152B / 8/8` | **OK** |
| `LedBake` | `156r / 160B / 0/0` | `200r / 240B / 0/0` | `200r / 240B / 0/0` | `255r / 320B / 0/0` | **OK** |
| `Kpcn2Pred` | `93r / 0B / 0/0` (`26624B` smem) | `93r / 0B / 0/0` (`26624B` smem) | `93r / 0B / 0/0` (`26624B` smem) | `96r / 128B / 0/0` | **OK** |
| `Kpcn2Apply` | `62r / 0B / 0/0` | `62r / 0B / 0/0` | `62r / 0B / 0/0` | `64r / 64B / 0/0` | **OK** |
| `NeymanPlan` | `45r / 0B / 0/0` | `45r / 0B / 0/0` | `45r / 0B / 0/0` | `64r / 0B / 0/0` | **OK** |
| Remaining 23 kernels/scene | All `0/0` spill (`C0_Raw`/`Pilot` under cap) | All within caps (`0/0` spill on post-trace) | All within caps (`CoreDir 126r/240B/0/0`) | Strict unbudgeted | **OK (`93/93`)** |

---

## 4. Tri-Model Consultation Receipt Table & Audit Resolution

| Perspective / Channel | Model / Tier | Scope Audited | Status | Key Verified Findings & Disposition |
|---|---|---|---|---|
| **GPT (Defense / Edge Cases)** (`pal-gpt`) | `gpt-6.3-astra` (`thinking_mode="max"`) | Packet 1 (`led_direct_cuda.cuh`, `neyman_cuda.cuh`, `launch_map.h`, `scene.h`, `render.cu` excerpts) + Packet 2/3 (`svgf*`, `kpcn_sm90.cuh`, `render.cu`, `live_server.py`, `train_kpcn_h100.py`, `test_live_physics.py`, `check_soft_intervals.cpp`) | **Completed** (2 blind threads) | **1 real P1 fixed**: `is_led_owned_pixel` `pure_timber_dof && mid==30` skipped depth/normal cliff checks → preserved `kLedOwnedDepthDiffMax` & `kLedOwnedNormalCosMin` checks + regression test. **P2s fixed**: `kStaticVisPureTimber` `<= 5 mm` plane-offset check; `plan_neyman_cpu` exact 5-stage CUDA butterfly reduction (`{16,8,4,2,1}`); `CudaNeymanState` legacy height boundary, 32-bit overflow guard, and live `tile_nx()`/`tile_ny()` sync; all 11 `W22-1..W22-4` & `test_live_physics.py` tightening items (sentinel `var=-1`, exact `1.12f` variance, `ring_tag=0x20u`, non-rim `far_i` invariance, per-scale `Step={1,2,4}` bidirectional exclusion, NaN rejection, literal CPU env stripping & 3-preset assertions). |
| **Claude (Design / Subtraction)** (`agy-experts`) | `claude-opus-5-5-high` | Wave-22 architecture & subtraction packet | **Absent/Incomplete** | Provider returned `Third-party quota reached. Resets in 84h40m54s.` Logged honestly; not substituted. |
| **Local Two-Axis Reviewer** (`task-reviewer`) | `pro` | Full read-only worktree diff (`Axis 1` Spec/Contracts + `Axis 2` Standards/Subtraction/CI Static Readiness) | **Completed — PASS / PASS** (`0 P0 / 0 P1`) | **P2s fixed**: reject `ACG_LED_DOF_BAKE=1` explicitly in `render.cu`; deduplicate `plan_neyman_cpu` warp loop; verified `sizeof(CudaSvgfParams)=912`, `sizeof(NeymanParams)=144`, `0` dead switches, `0` Wave-22 warnings under `-Wall -Wextra`. |
| **DeepSeek (`pal-ds`)** | — | — | **Not Called (Disabled)** | Permanently disabled per user rule (`workmac.md` / `user_global`, insufficient balance). |

---

## 5. Verification Scope & Visual Deliverables

- **Local macOS (Post-Audit)**:
  - `git diff --check`, `bash -n scripts/run_live_pt.sh`, `python3 -m py_compile live_server.py test_live_physics.py scripts/train_kpcn_h100.py`, `git diff | grep -n 'DEBUG-'` empty — **PASS**.
  - `check_soft_intervals.cpp` (`-DACG_CUDA_EMU`, including `W22-1..W22-4` & GPT P1/P2 regressions): `S1` (`-DACG_SCENE_LHF=0`), `S2` (`-DACG_SCENE_LHF=1`), and `S2 ASan+UBSan` (`-fsanitize=address,undefined`) — **ALL PASS**.
  - CPU `render.cu` (`S1`, `S2`, `S3`) build + `50/50` CPU `test_live_physics.py` — **PASS**.
- **Remote H100 `i5` (Post-Audit)**:
  - Parallel `nvcc sm_90` builds (`S1`, `S2`, `S3`) + `93/93` `ptxas --strict-unbudgeted` — **PASS**.
  - `50/50` CUDA `test_live_physics.py` — **PASS** (`20.37 s`).
  - Zero-override built-in defaults (`S2 s42` Bal/Fast/HQ, unset `ACG_KPCN_GUARD` `max_rgb_diff=0`, Cue dot `(223,124,114)` vs `(223,124,113)`, `S2 s77` Bal/HQ, `S1` Bal vs `S1_SVGF_Ref`, `S3` Bal, `64-spp` raw MC unbiasedness) — **ALL PASS**.
- **Visual Deliverables (Visually Inspected via Image Read; Archived Outside Git in `~/work/docs/acg-billiards-rendering/wave22-evidence/` and Delivered to `~/Desktop/`)**:
  - `ACG_Wave22_Before_vs_After_Quality_Comparison_720p.png` (`2316×1901`, Wave-20 → Wave-21 → Wave-22 vs 4096-GT with 4× zoom crops): visually confirmed sharper LED/Timber borders, 1-LSB Cue dot, clean glass caustics, cleaner opaque/metallic cluster, zero ghosting/trails.
  - `ACG_Wave22_Representative_Image_PBR_1080p.png` (`1920×1080`, `1024-spp` unbiased hero still): visually confirmed clean studio PBR output.
  - `ACG_Wave22_PBR_4Glass_4LEDs_720p_30fps_H100.mp4` (`240 frames`, `1280×720`, `30 fps`, CRF 16 x264, `avg 32.68 ms / 30.60 FPS`): decoded frame 60 (`mp4_verify_f60.png`) visually confirmed zero trails, flicker, or compression banding.
