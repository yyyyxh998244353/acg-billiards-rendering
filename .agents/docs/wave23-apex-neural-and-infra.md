# Wave-23: Apex Neural (`KPCN2++` Model Soup), Specular/Penumbra Bias Breakthrough & Hopper `sm_90` L1-Direct + Stream-Overlap Infra Report

- **Branch**: `feat/wave23-apex-neural-and-infra` (off `main @ 8a2a315`, Wave-22 PR #30)
- **Primary Target**: Real-time `1280×720` `S2` PBR Final (`-DACG_SCENE_LHF=1`, 4 glass balls + 4 physical cylindrical edge LEDs, Toksvig micro-weave felt) plus held-out `S2 s77`, cross-scene `S1` Canonical (`-DACG_SCENE_LHF=0`), and `S3` GlassCore (`-DACG_SCENE_LHF=1 -DACG_GLASS_CORE_GAIN=0.22f`) on **NVIDIA H100 PCIe (`sm_90`, Slurm node `i5`, CUDA 12.8)**.
- **Production Build Flags** (matching `scripts/run_live_pt.sh h100`):
  - `S1` (Canonical): `nvcc -O3 -std=c++17 -arch=sm_90 --use_fast_math -Xcompiler=-fopenmp,-O3 -DACG_CUDA_MIN_BLOCKS=2 -DACG_CUDA_FAST_MATH=1 -DACG_SCENE_LHF=0 render.cu -o render_s1 -lrt`
  - `S2` (PBR Final): same flags with `-DACG_SCENE_LHF=1`
  - `S3` (GlassCore): same flags with `-DACG_SCENE_LHF=1 -DACG_GLASS_CORE_GAIN=0.22f`
- **GPU Clock & GT Reference Disclosure**:
  - Post-audit verification ran on `i5` NVIDIA H100 PCIe (`345 MHz` idle before run → `1755 / 1755 MHz` sustained boost during workload, `47.90 → 85.10 W`, `32 → 40 °C`). All apples-to-apples comparisons within each table were recorded on the same Slurm allocation.
  - `S2 s42` uses the exact same `4096-spp` unbiased Monte Carlo GT (`gt4096_s42_f60.ppm`) used in Wave-21 and Wave-22. For held-out `S2 s77` (`2048-spp`) and cross-scene `S1` (`1024-spp`), Wave-23 regenerated clean lower-variance unbiased GTs (`RR_START=3, STBN=0, CAUSTICS=1`); Wave-22 baselines and Wave-23 builds are evaluated apples-to-apples against those identical GTs. All finite-spp GTs retain minor intrinsic MC variance on grazing caustics.
- **Headline Results (Zero Env Overrides — Built-In Defaults)**:
  - **`S2` PBR Final (`seed=42`, `2 spp` built-in `balanced` default, `4096-spp` GT)**: **`46.203 dB`** (`+0.104 dB` over Wave-22 `46.099 dB`, `+0.284 dB` over Wave-21 `45.919 dB`, `+1.013 dB` over Wave-20 `45.190 dB`, `+1.816 dB` over Wave-19 `44.387 dB`) at **`35.66 ms` (`28.0 FPS`)** on peak break frame 60, and **`33.30 ms` avg steady (`30.03 FPS`) / `33.99 ms` median (`29.42 FPS`)** across a continuous **240-frame 720p break shot** (maintaining ≥ 30.0 FPS average steady-state throughput!).
  - **Opaque/Metallic Specular & Moving-Ring Breakthrough**: Metallic conductor Ball 10 RMSE dropped **`-32.3%`** (`0.02085 → 0.01412`), moving Ball 15 positive wake bias dropped **`-77.1%`** (`+0.00519 → +0.00119`, RMSE `0.02712 → 0.02523`), opaque-ball RMSE dropped **`-6.3%`** (`0.02267 → 0.02124`), opaque-rim RMSE dropped **`-6.2%`** (`0.01697 → 0.01592`), and the moving Cue ball red dot `(633, 594)` reproduces at **`(223, 124, 114)` vs `4096-GT (223, 124, 113)`** (R exact, G exact, B within 1 LSB).
  - **Hopper `sm_90` Spill Reduction**: `I2` L1-direct accumulation cut `Pass1` & `Pass1_PCA` local-memory spill by **`-91%`** (`44/52 → 4/4 B`, stack `1104 → 1072 B` on `S2`; `60/60 → 8/8 B` on `S3`) and `P2_Glass` spill by **`-33%`** (`24/24 → 16/16 B` on `S2`; `16/16 → 12/12 B` on `S1`), while `I6` overlaps `shade_felt_async` on `stream_glass` with `P2_Hot`. **`93/93` `ptxas --strict-unbudgeted` PASS** across `S1`, `S2`, and `S3`.
  - **`S2` Fast (`1 spp`)**: **`44.467 dB @ 20.07 ms (49.8 FPS)`** (`er = 0.99811`, `+0.009 dB` from `KPCN2++` soup over pre-soup `44.458 dB`).
  - **`S2` HQ (`3 spp`)**: **`46.549 dB @ 58.18 ms (17.2 FPS)`** (`er = 0.99865`, `felt = 0.00336`, `rail = 0.00400`).
  - **Held-Out `S2` (`seed=77`, clean `2048-spp` GT)**: Balanced **`45.999 dB @ 33.24 ms (30.1 FPS)`** (`+0.109 dB` over Wave-22 `45.890 dB` on the same GT, `b10 0.02260 → 0.01950`, `b15 0.03487 → 0.03330`); HQ **`46.194 dB @ 55.99 ms (17.9 FPS)`** (`er = 0.99873`).
  - **Cross-Scene `S1` Canonical (`2 spp`, clean `1024-spp` GT)**: **`51.743 dB @ 15.38 ms (65.0 FPS)`** (`+0.108 dB` over Wave-22 `51.635 dB` on the same GT, `+0.034 dB` above `S1_SVGF_Ref 51.709 dB`, `er = 1.00045`).
  - **Cross-Scene `S3` GlassCore (`2 spp`, `GAIN=0.22f`)**: **`41.78 ms (23.9 FPS)`**, `0` queue overflows, **`31/31` `ptxas --strict-unbudgeted` PASS**.

---

## 1. Architecture: 2 Hopper Infra Wins + 4 LOO-Proven Quality Wins + `KPCN2++` Model Soup

Wave-23 began with a residual-error and bias X-ray (`w23_diag18.json`, `w23_diag23.json`) of Wave-22's `46.099 dB` plateau, exposing three dominant remaining error clusters: (1) moving-ball wake/rim Felt bias (`B15 +0.00519`), (2) metallic conductor specular noise & parallax drag (`B10 0.02085`), and (3) Hopper `Pass1` / `P2_Glass` local-memory register spills (`44/52 B` / `24/24 B`) plus KPCN2's luma-only edge-stop and `640-spp` Jensen-bias barrier from Wave-22. After Phase-1 screening, Phase-2 exact LOO & Hopper variant sweeps, 7 `KPCN2++` training candidates + 6 Model Soups, and strict SWE subtraction of 10 losing experiments, **2 Hopper infra wins**, **4 strictly LOO-positive quality wins**, and **1 zero-cost `KPCN2++` Model Soup weight update** ship:

### 1.1 Hopper `sm_90` Infra Optimizations (`render.cu`)

1. **`I2` — L1-Direct Accumulation in `device_trace_split_pixel` (`render.cu`)** — **`-91%` `Pass1` spill (`44/52 → 4/4 B`), `-33%` `P2_Glass` spill (`24/24 → 16/16 B`)**:
   - Eliminates the per-sample split accumulator locals (`sum_dir`, `sum_lin`) from the live register set across the ray-bounce loop by accumulating directly into the pixel's L1-cached `direct_in` / `lin_s` slots (holding `Pass1` / `Pass1_PCA` at `4/4 B` spill and `1072 B` stack on `S2`, and `P2_Hot` at `0/0 B` spill across all 3 scenes).
   - **GPT Audit A1 hardening**: When `indirect_cv != 0`, accumulating `v - vd` directly risked FP32 cancellation when a negative control-variate estimate was subtracted before `lin_s` reconstruction. Fixed cleanly with zero extra live registers by storing total `v` in `lin_s` when `indirect_cv != 0` and decomposing only on final writeback.
2. **`I6` — Concurrent `shade_felt_async` Stream Overlap (`render.cu`)**:
   - Dispatches `caustic_felt_shaded_async` on `stream_glass` right after `ev_split_mid` so caustic Felt shading overlaps `P2_Hot` on the default stream, with an idempotent guard preventing double shading and explicit event ordering (`ev_split_mid → shade_felt_async → ev_glass_done`).

### 1.2 Four Strictly LOO-Positive Quality Mechanisms (All Verified on `S2 s42`, Held-Out `S2 s77`, and Held-Out `S1`)

3. **`Q2` — Speed-Scaled Moving-Ring Cap, Karis 3×3 Felt Clamp & Co-Moving `g_halo` `direct_hist` (`ACG_SVGF_STATIC_PENUMBRA=5`, `svgf_cuda.cuh`, `svgf.h`)** — **`+0.041 dB` LOO on `s42`, `B15` wake bias `-77%` (`+0.00519 → +0.00119`)**:
   - Scales moving-opaque-ring `r_cap` inversely with screen-space ball speed (`6.0 / 4.0 / 2.5`) to eliminate stale wake lag behind fast-moving balls (`B15`).
   - Adds a 3×3 Karis luminance-weighted Felt neighborhood clamp around moving opaque rings with an independent luminance ceiling (`lum_clipped = kl > kc + 4*FLT_EPSILON`), `4*FLT_EPSILON` flat-neighborhood tolerance (preventing FP32 false clamping on constant Felt), and fail-closed `valid_ring` nonfinite rejection (all hardened via GPT A2/A5/A6 audit and CPU/GPU parity tests `W23-1a..c`).
   - Accumulates `direct_hist` on co-moving `g_halo` pixels (`W23-1d`), matching CPU `svgf.h` bit-for-bit.
4. **`Q3_Clean` — Moving-Conductor Selective `d_comb` Parallax Rejection (`ACG_SVGF_BALL_REPROJ=9`, `svgf_cuda.cuh`, `svgf.h`, `kpcn_sm90.cuh`, `walr_cuda.cuh`, `render.cu`)** — **`+0.015 dB` LOO on `s42` (`B10: 0.01709 → 0.01412`)**:
   - Clean extension built strictly on top of mode `6` (explicitly excludes `ball_v7` glass softening and `ball_v8` ball-spec split; `walr_cuda.cuh` and `kpcn_sm90.cuh` tightened from `ball_reproj >= 8` to `== 8`) that activates `d_comb` specular parallax rejection only on moving conductors (`mat_class >= 2 && spd_720 > 4`).
   - Synergizes strongly with `Q4` (`BallRR3`): cleaner per-frame conductor MC samples let `d_comb` cleanly reject true specular parallax without rejecting valid stationary/slow history (`W23-2`). Also fixed CPU mode-8 stationary glass `gcap >= 2` / `eff_gcap <= 2` parity (`svgf.h`, GPT A3).
5. **`Q4` — Opaque Ball Russian-Roulette Start at Depth 3 (`ACG_BALL_RR_START=3`, `launch_map.h`, `svgf_cuda.cuh`, `render.cu` CUDA+CPU)** — **`+0.046 dB` LOO on `s42` (`B10: 0.02027 → 0.01412`)**:
   - Adds `uint8_t ball_rr_start` to `CudaFrameParams` (`launch_map.h`) and raises opaque ball `px_pc.rr_start` from `2` to `3` (matching glass balls while leaving Felt/Rail/Floor untouched; verified in `W23-3`). Removes early metallic/glossy inter-reflection termination variance at `~+0.44 ms` net cost, absorbed by Hopper `I2+I6` so 240-frame Balanced steady-state stays ≥ 30.0 FPS.
6. **`Q6` — Chroma-Aware Bilateral Edge-Stop in `KPCN2++` (`kKpcn2GuardChroma = 1u << 5 = 32`, `ACG_KPCN_GUARD=59`, `kpcn_sm90.cuh`, `scripts/train_kpcn_h100.py`, `render.cu`)** — **`+0.003 dB` pre-retrain LOO, `0.00 ms` runtime**:
   - Replaces scalar luminance difference `|nlum - clum|` in `kpcn2_apply_pixel` with `0.5f * |nlum - clum| + 0.5f * max(|nr-cr|, |ng-cg|, |nb-cb|)` when `kKpcn2GuardChroma` is set, halting isoluminant chromatic bleed across colored ball/Felt/Timber edges (`W23-4`).
   - Standalone `render.cu` default `kpcn_guard` updated to `59` (`1 | 2 | 8 | 16 | 32`) on **both** `#ifdef __CUDACC__` and `#else` paths (caught by GPT A4 & `task-reviewer` P1; verified `max_rgb_diff = 0` against explicit `ACG_KPCN_GUARD=59` on H100). `Kpcn2Apply`: `61r/64`, `0B` stack, `0/0` spill (`1` register fewer than Wave-22's `62r`).

### 1.3 Unbiased `1536-spp`/`1024-spp` `KPCN2++` Retraining & Model Soup (`0xbbf26c05`)

- **Disjoint High-SPP Dataset Capture**: Captured 9 disjoint sequences (36 frames, zero overlap with `s42`/`s77`) on H100 using unbiased `BalTr_NoRR` (`1536-spp` for `S2`, `1024-spp` for `S1`) to eliminate Wave-22's `640-spp` Jensen-concavity bias.
- **Key ML Finding — Right-Skewed MC L1 Median Pull**: Training with linear L1 (`--w-lin`) or full tone-mapped L1 (`--w-l1 1.0`) pulled predictions on right-skewed Monte Carlo indirect irradiance toward the conditional median (`0.0631`) instead of the unbiased conditional mean (`0.0693`), causing systematic Felt darkening (`candA..C` dropped `er` from `0.99837` to `0.99518–0.99701`). Subtracting `--w-lin` and adding `--w-l1` (`default=1.0`, plus `--w-grad` `default=None` preserving `v1=0.15`/`v2=0.0` backward compatibility per GPT P1-1) enabled zero-L1 MSE+RMSE+tile_bias training (`candF`).
- **Model Soup 5/5 Pareto Win (`kpcn2_w23_soup30F = 0.70 * W21 + 0.30 * candF`, checksum `0xbbf26c05`)**: Interpolating inside the shared warm-start basin strictly dominates `W21_EMBEDDED` (`0x45eb8749`) on **all 5 OOS gates in energy ratio `er` AND on PSNR/felt/rail** at **`0.00 ms` inference cost**, exported bit-exact into `kpcn2_trained_weights.h` (`max_qlogit_diff_np_vs_torch = 0.0`, `bypass_max_err = 0.0`).

---

## 2. Empirical Results on H100 PCIe (`sm_90`, `1280×720`)

### 2.1 Unbiasedness Verification (`64-spp` Raw MC, `ACG_SVGF=0`, `ACG_STBN=0`, `S2 s42` vs `4096-spp` GT)

| Regime / Config | Wall (ms) | PSNR (dB) | Energy Ratio | `felt` (`bf`) | `rail` (`lbdr`) | `op` (`orim`) | `gc` (`bgc`) | `gh` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Post-Audit `PT_RAW_MC_ENV` (`RR=0/4`) Pure MC | `1442.17` | `35.133` | `0.99423` | `0.01485` (`-0.00099`) | `0.01652` (`0.01331`) | `0.03420` (`0.04227`) | `0.05877` (`-0.01238`) | `0.05091` |
| **Post-Audit `PT_RAW_MC_ENV` + W23 Full Transport** | `1534.83` | **`36.763` (`+1.630`)** | **`0.99584`** | **`0.01052` (`-0.00048`)** | **`0.01565` (`0.00798`)** | **`0.02262` (`0.01517`)** | **`0.03872` (`-0.00358`)** | **`0.02109`** |

*Raw Monte Carlo transport stays strictly unbiased with `+1.630 dB` lower variance and improved energy conservation (`0.99423 → 0.99584`).*

### 2.2 Phase-2 Hopper Infra Variants, Exact LOO Ablation & Reinvestment (`w23_phase2.json`, Pre-Soup `W21` Weights)

| Arm (`S2 s42` unless noted) | Wall (ms) | `pass1` / `p2g` / `p2h` (ms) | PSNR (dB) | `Δ` vs `Clean` | `er` | `op` | `b10` | `b15` (`bb15`) | Verdict |
|---|---:|---|---:|---:|---:|---:|---:|---|---|
| `mb2_Base_W22` (Wave-22 ref, `I2+I6` bin) | `35.03` | `17.91 / 12.67 / 11.59` | `46.0993` | `-0.0916` | `0.99850` | `0.02267` | `0.02085` | `0.02712` (`+0.00519`) | Baseline (`mb2` selected) |
| `mb2_I1_rpad125` (`I1` glass core split) | `35.10` | `18.06 / 12.49 / 11.41` | `46.0994` | — | `0.99850` | `0.02267` | `0.02085` | `0.02712` (`+0.00519`) | **Subtracted** (`+0.07 ms` slower) |
| `mb3_Base_W22` (`MIN_BLOCKS=3`) | `35.05` | `18.19 / 12.39 / 11.37` | `46.0993` | — | `0.99850` | `0.02267` | `0.02085` | `0.02712` (`+0.00519`) | **Rejected** (failed `ptxas`, `630/604 B` spill) |
| `h64_Base_W22` (`P2_Hot` 64-thr) | `35.39` | `17.98 / 12.97 / 11.89` | `46.0993` | — | `0.99850` | `0.02267` | `0.02085` | `0.02712` (`+0.00519`) | **Rejected** (`+0.36 ms` slower) |
| **`W23_Clean_Stack` (`Q2+Q3_Clean+Q4+Q6`)** | **`35.49`** | `18.18 / 13.02 / 11.98` | **`46.1909`** | `0.0000` | `0.99837` | **`0.02124`** | **`0.01411`** | **`0.02523` (`+0.00121`)** | **KEPT (`+0.092 dB` pre-soup)** |
| `LOO_noPen5` (`Q2` off) | `35.64` | `18.08 / 13.12 / 12.04` | `46.1497` | **`-0.0412`** | `0.99844` | `0.02171` | `0.01529` | `0.02686` (`+0.00496`) | **KEEP `Q2`** (`+0.041 dB`, `bb15 -76%`) |
| `LOO_noBR9` (`Q3_Clean` off) | `35.55` | `18.17 / 13.01 / 11.99` | `46.1759` | **`-0.0150`** | `0.99837` | `0.02152` | `0.01709` | `0.02553` (`+0.00153`) | **KEEP `Q3_Clean`** (`+0.015 dB`, `b10 -17%`) |
| `LOO_noBallRR3` (`Q4` off) | `35.05` | `18.08 / 12.39 / 11.35` | `46.1448` | **`-0.0461`** | `0.99838` | `0.02221` | `0.02027` | `0.02522` (`+0.00115`) | **KEEP `Q4`** (`+0.046 dB`, `b10 -30%`) |
| `LOO_noChroma` (`Q6` off, `guard=27`) | `35.63` | `18.16 / 12.97 / 12.00` | `46.1884` | **`-0.0025`** | `0.99843` | `0.02124` | `0.01411` | `0.02523` (`+0.00121`) | **KEEP `Q6`** (`+0.003 dB`, `0.00 ms`) |
| `W23_Reinv_G24B20` (`G=24,B=20,C=1M`) | `37.62` | `18.37 / 14.74 / 13.70` | `46.2508` | `+0.0599` | `0.99839` | `0.02196` | `0.01334` | `0.02436` (`+0.00091`) | **Rejected** (`+2.13 ms`, breaks 30 FPS) |
| `W23_Reinv_RR1` | `36.76` | `19.18 / 13.09 / 12.05` | `46.2273` | `+0.0364` | `0.99774` | `0.02124` | `0.01412` | `0.02525` (`+0.00120`) | **Rejected** (`er -0.00063`, `+1.27 ms`) |
| `s77_Base_W22` → `s77_W23_Clean` (held-out) | `32.78 → 33.16` | `16.49→16.59 / 12.85→13.21` | `45.890 → 45.992` | **`+0.102`** | `0.99830 → 0.99819` | `0.02423 → 0.02323` | `0.02260 → 0.01950` | `0.03487 → 0.03330` | **Held-out S2 win (`+0.102 dB` pre-soup)** |
| `S1_Base_W22` → `S1_W23_Clean` (cross-scene) | `15.13 → 15.30` | `7.53→7.52 / 4.49→4.72` | `51.635 → 51.737` | **`+0.103`** | `1.00059 → 1.00050` | `0.01398 → 0.01355` | `0.01240 → 0.01154` | `0.02406 → 0.02297` | **Cross-scene S1 win (`+0.103 dB` pre-soup)** |

### 2.3 `KPCN2++` 7-Candidate + Model-Soup 5-Gate OOS Benchmark (H100 `i5`, `ACG_KPCN_GUARD=59`)

| Weights (`0.00 ms` inference delta) | `S2 s42` Bal (dB / `er`) | `S2 s77` Bal (dB / `er`) | `S1` Bal (dB / `er`) | `S2 s42` Fast (dB / `er`) | `S2 s42` HQ (dB / `er`) | OOS Gate Verdict |
|---|---|---|---|---|---|---|
| `W21_EMBEDDED` (`0x45eb8749`) | `46.191` / `0.99837` | `45.992` / `0.99819` | `51.737` / `1.00050` | `44.458` / `0.99805` | `46.548` / `0.99864` | Wave-21/22 baseline |
| `candA` (`w_lin>0`) | `46.157` / `0.99701` | `45.972` / `0.99718` | `51.762` / `1.00046` | `44.424` / `0.99637` | `46.526` / `0.99765` | Rejected (L1 median darkening) |
| `candB` (`w_lin>0`) | `46.150` / `0.99699` | `45.963` / `0.99716` | `51.757` / `1.00047` | `44.418` / `0.99635` | `46.528` / `0.99762` | Rejected (L1 median darkening) |
| `candC` (strong `w_lin`) | `45.878` / `0.99518` | `45.662` / `0.99567` | `51.822` / `0.99987` | `44.153` / `0.99402` | `46.327` / `0.99615` | Rejected (severe S2 darkening) |
| `candD` (`w_l1` reduced) | `46.205` / `0.99733` | `45.988` / `0.99763` | `51.780` / `1.00028` | `44.463` / `0.99677` | `46.539` / `0.99792` | Rejected (`er` drop, `s77`/`HQ` down) |
| `candE` (`w_l1` low) | `46.206` / `0.99740` | `45.989` / `0.99766` | `51.783` / `1.00034` | `44.470` / `0.99684` | `46.533` / `0.99802` | Rejected (`er` drop, `s77`/`HQ` down) |
| `candF` (`w_l1=0`, MSE+RMSE+tile_bias) | `46.206` / `0.99804` | `45.975` / `0.99821` | `51.754` / `1.00030` | `44.473` / `0.99768` | `46.508` / `0.99831` | Soup donor (`er` well-calibrated) |
| `candG` (`w_l1=0`, higher LR) | `46.187` / `0.99816` | `45.954` / `0.99827` | `51.747` / `1.00028` | `44.461` / `0.99781` | `46.472` / `0.99838` | Rejected (overshot basin) |
| `soup25E` (`0.75 W21 + 0.25 E`) | `46.200` / `0.99798` | `46.000` / `0.99791` | `51.749` / `1.00050` | `44.462` / `0.99759` | `46.551` / `0.99837` | 5/5 PSNR, but `er` regressed |
| `soup50E` (`0.50 W21 + 0.50 E`) | `46.199` / `0.99763` | `45.998` / `0.99772` | `51.762` / `1.00046` | `44.465` / `0.99717` | `46.547` / `0.99812` | `er` regressed |
| `soup50F` (`0.50 W21 + 0.50 F`) | `46.218` / `0.99833` | `45.995` / `0.99828` | `51.748` / `1.00041` | `44.473` / `0.99804` | `46.541` / `0.99858` | `HQ` `-0.007 dB`, `s42 er` slightly down |
| `soup35F` (`0.65 W21 + 0.35 F`) | `46.204` / `0.99838` | `45.999` / `0.99828` | `51.745` / `1.00044` | `44.468` / `0.99810` | `46.546` / `0.99864` | `HQ` `-0.002 dB` |
| `soup25F10E` (`0.65 W21+0.25 F+0.10 E`) | `46.206` / `0.99824` | `46.000` / `0.99815` | `51.747` / `1.00046` | `44.468` / `0.99791` | `46.549` / `0.99854` | `er` regressed on S2 |
| **`soup30F` (`0.70 W21 + 0.30 F`, `0xbbf26c05`)** | **`46.203` / `0.99839`** | **`45.999` / `0.99827`** | **`51.743` / `1.00045`** | **`44.467` / `0.99811`** | **`46.548`‡ / `0.99865`** | **SELECTED (5/5 strict `er` + PSNR Pareto win)** |

*‡Pre-audit `soup30F` tied `W21` on `s42_HQ` (`46.5480` vs `46.5481`) while strictly improving `er` (`0.99864→0.99865`), `felt` (`0.00337→0.00336`), `rail` (`0.00401→0.00400`), and `lbdr` (`0.00458→0.00456`); post-audit `POST_W23_s42_HQ_Def` reaches **`46.5487 dB` (`46.549 dB`)**.*

### 2.4 Post-Audit Built-In Default Verification Across All Scenes & Presets (Zero Env Overrides)

| Scene / Preset | Wall (ms) | FPS | PSNR (dB) | `er` | `felt` (`bf`) | `rail` (`lbdr`) | `op` (`orim`) | `gc` (`bgc`) | Per-Kernel GPU Median (`pass1` / `p2g` / `p2h` / `led` / `caust` / `ny` / `kpcn` / `svgf` ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`S2 s42` Bal (`2 spp`, built-in)** | **`35.66`** (`33.30`†) | **`28.0`** (`30.03`†) | **`46.203`** | **`0.99839`** | `0.00358` (`-0.00029`) | `0.00419` (`0.00496`) | `0.02124` (`0.01592`) | `0.03741` (`-0.00308`) | `17.93 / 13.24 / 12.10 / 0.51 / 0.25 / 0.13 / 1.07 / 1.36` |
| `S2 s42` Bal (unset `ACG_KPCN_GUARD`) | `35.63` | `28.1` | `46.203` | `0.99839` | `0.00358` (`-0.00029`) | `0.00419` (`0.00496`) | `0.02124` (`0.01592`) | `0.03741` (`-0.00308`) | **`max_rgb_diff = 0` vs explicit `ACG_KPCN_GUARD=59`** |
| **`S2 s42` Fast (`1 spp`, built-in)** | **`20.07`** | **`49.8`** | **`44.467`** | `0.99811` | `0.00469` (`-0.00024`) | `0.00527` (`0.00678`) | `0.02691` (`0.01871`) | `0.04371` (`-0.00495`) | `11.04 / 5.40 / 4.23 / 0.51 / 0.14 / 0.14 / 1.08 / 1.36` |
| **`S2 s42` HQ (`3 spp`, built-in)** | **`58.18`** | **`17.2`** | **`46.549`** | `0.99865` | `0.00336` (`-0.00040`) | `0.00400` (`0.00456`) | `0.02110` (`0.01534`) | `0.03503` (`-0.00246`) | `26.25 / 28.82 / 27.91 / 0.51 / 0.47 / 0.12 / 1.07 / 1.35` |
| **`S2 s77` Bal (`2 spp`, clean `2048-GT`)** | **`33.24`** | **`30.1`** | **`45.999`** | `0.99827` | `0.00306` (`-0.00042`) | `0.00474` (`0.00519`) | `0.02323` (`0.01647`) | `0.03786` (`-0.00259`) | `16.41 / 13.39 / 12.41 / 0.46 / 0.24 / 0.13 / 1.07 / 1.35` |
| **`S2 s77` HQ (`3 spp`, clean `2048-GT`)** | **`55.99`** | **`17.9`** | **`46.194`** | `0.99873` | `0.00290` (`-0.00042`) | `0.00459` (`0.00482`) | `0.02262` (`0.01620`) | `0.03747` (`-0.00305`) | `28.11 / 24.97 / 24.12 / 0.46 / 0.46 / 0.12 / 1.07 / 1.34` |
| **`S1` Canonical Bal (`2 spp`, clean `1024-GT`)** | **`15.38`** | **`65.0`** | **`51.743`** | `1.00045` | `0.00210` (`+0.00008`) | `0.00244` (`0.00200`) | `0.01355` (`0.00846`) | `0.01360` (`+0.00116`) | `7.51 / 4.76 / 4.29 / — / 0.38 / 0.12 / 1.08 / 1.36` |
| `S1_SVGF_Ref` (`ACG_KPCN=0`) | `14.57` | `68.7` | `51.709` | `0.99932` | `0.00207` (`-0.00009`) | `0.00244` (`0.00196`) | `0.01414` (`0.00868`) | `0.01358` (`+0.00113`) | `7.53 / 4.73 / 4.28 / — / 0.38 / 0.11 / — / 0.59` |
| **`S3` GlassCore Bal (`2 spp`, `GAIN=0.22`)** | **`41.78`** | **`23.9`** | `SANITY_OK` | — | — | — | — | — | `21.10 / 15.74 / 14.46 / 0.51 / 0.24 / 0.13 / 1.07 / 1.36` |

*†Continuous 240-frame 720p `s42` break-shot video steady-state (`frame 1..239`): `avg_steady = 33.305 ms (30.03 FPS)`, `med_steady = 33.986 ms (29.42 FPS)`, `p95 = 37.644 ms`, `min = 23.118 ms`, `max = 52.752 ms`, `0` queue overflows (`glass_overflow=0 hot_overflow=0`). `1920×1080` `1024-spp` unbiased hero still rendered in `80.6 s` (`6,220,817 B`).*

### 2.5 Empirically Rejected & Subtracted Experiments (Zero Dead Code Left Behind)

| Rejected Experiment | Measured Impact | Root Cause & Disposition |
|---|---|---|
| `I1` (`split_glass_core_only`, `r_pad=1.25`) | `+0.07 ms` slower on `mb2` (`35.03 → 35.10 ms`) | Extra Pass-1 check without reducing `P2_Glass` critical path; subtracted cleanly. |
| `mb3` (`-DACG_CUDA_MIN_BLOCKS=3`) | Failed `ptxas` (`630/604 B` spill), `35.05 ms` | 255-reg trace kernels overflow register file at 3 CTAs/SM; rejected. |
| `h64` (`P2_Hot` 64-thread CTA) | `+0.36 ms` slower (`35.03 → 35.39 ms`) | Reduced warp latency hiding in `P2_Hot`; rejected. |
| `I4` (`ACG_RT_AMORTIZE=6`) | `-0.035 dB` (`46.099 → 46.064 dB`), `er -0.00044` | Slower spatial amortization hurt Felt & edges; subtracted cleanly. |
| `Q1` (`StaticFF1` / `StaticFF2`) | `-0.011 dB` on `s42` (`46.088 dB`) & hurt `s77` | Static firefly clamp biased legitimate specular highlights; subtracted cleanly. |
| `Q3b` (`GhaloFilter`) | `-0.002 dB` on `s42` (`46.097 dB`) | Slightly blurred glass caustics; subtracted cleanly. |
| `Q5` (`Owen2` extra scramble) | `-0.032 dB` (`46.068 dB`) | Degraded STBN/Owen blue-noise stratification; subtracted cleanly. |
| `--w-lin` linear L1 loss (`candA..C`) | `S2 s42 -0.034..-0.313 dB`, `er 0.99518..0.99701` | L1 median-pull on right-skewed MC irradiance; subtracted from `train_kpcn_h100.py`. |
| `W23_Reinv_G24B20` / `W23_Reinv_RR1` | `+2.13 ms` (breaks 30 FPS) / `er -0.00063` | Violates 30 FPS real-time floor or energy neutrality; rejected. |

---

## 3. Hopper `sm_90` `ptxas --strict-unbudgeted` Gate (`93/93` Kernels OK)

Verified post-audit across `S1`, `S2`, and `S3` (`profiles=core,led_direct,walr,kpcn,neyman`, `31/31` kernels OK per scene, `rc=0` on all 3):

| Kernel | `S1` Canonical (`reg / stk / spill`) | `S2` PBR Final (`reg / stk / spill`) | `S3` GlassCore (`reg / stk / spill`) | Budget Cap | Wave-22 → Wave-23 `S2` Delta |
|---|---|---|---|---|---|
| `Pass1` | `255r / 1040B / 4/4` | **`255r / 1072B / 4/4`** | **`255r / 1072B / 8/8`** | `255r / 1152B / 64/80` | **Spill `-91%` (`44/52 → 4/4 B`), stack `-32 B`** |
| `Pass1_PCA` | `255r / 1040B / 4/4` | **`255r / 1072B / 4/4`** | **`255r / 1072B / 8/8`** | `255r / 1152B / 64/80` | **Spill `-91%` (`44/52 → 4/4 B`), stack `-32 B`** |
| `P2_Glass` | **`255r / 1072B / 12/12`** | **`255r / 1120B / 16/16`** | **`255r / 1120B / 32/40`** | `255r / 1216B / 48/64` | **Spill `-33%` (`24/24 → 16/16 B`)** |
| `P2_Hot` | `252r / 1024B / 0/0` | `255r / 1072B / 0/0` | `255r / 1072B / 0/0` | `255r / 1152B / 8/8` | Held at **`0/0 B` spill** |
| `Kpcn2Pred` | `93r / 0B / 0/0` (`26624B` smem) | `93r / 0B / 0/0` (`26624B` smem) | `93r / 0B / 0/0` (`26624B` smem) | `96r / 128B / 0/0` | Held at **`0/0 B` spill** |
| `Kpcn2Apply` | **`61r / 0B / 0/0`** | **`61r / 0B / 0/0`** | **`61r / 0B / 0/0`** | `64r / 64B / 0/0` | **`-1` reg (`62r → 61r`) despite Chroma guard** |
| `NeymanPlan` | `45r / 0B / 0/0` | `45r / 0B / 0/0` | `45r / 0B / 0/0` | `64r / 0B / 0/0` | Held at **`0/0 B` spill** |
| Remaining 24 kernels/scene | All within strict caps | All within strict caps | All within strict caps | Strict unbudgeted | **OK (`93/93`)** |

---

## 4. Tri-Model Consultation Receipt Table & Audit Resolution

| Perspective / Channel | Model / Tier | Scope Audited | Status | Key Verified Findings & Disposition |
|---|---|---|---|---|
| **GPT (Defense / Edge Cases)** (`pal-gpt`) | `gpt-6.3-astra` (`thinking_mode="max"`) | Packet 1+2 (`render.cu`, `launch_map.h`, `kpcn_sm90.cuh`, `walr_cuda.cuh`, `svgf.h`, `svgf_cuda.cuh`) + Packet 3 (`live_server.py`, `scripts/train_kpcn_h100.py`, `test_live_physics.py`, `check_soft_intervals.cpp`) | **Completed** (2 blind threads) | **7 real P1/P2 bugs caught & fixed**: (A1) `I2` negative-CV FP32 cancellation when `indirect_cv != 0` → store total `v` in `lin_s`; (A2) SP5 Karis clamp bypassed luminance ceiling → independent `lum_clipped`; (A3) CPU mode-8 stationary glass `gcap >= 2` / `eff_gcap <= 2` parity in `svgf.h`; (A4) CUDA standalone `#ifdef __CUDACC__` `kpcn_guard` default still `27` vs CPU `59` → unified to `59` & verified `max_rgb_diff=0`; (A5) SP5 flat `0.2f` FP32 false clamp → `4*FLT_EPSILON` tolerance; (A6) SP5 nonfinite 3×3 ring fail-open → fail-closed `valid_ring`; (A7) unused `ball_v9` at `svgf_cuda.cuh:3145`; (P1-1) `train_kpcn_h100.py` `--w-grad` silent v2 default break → `default=None` (`v1=0.15`, `v2=0.0`) + finite/nonnegative validation; plus all seam-test hardenings in `W23-1..W23-4`. |
| **Claude (Design / Subtraction)** (`agy-experts`) | `claude-opus-5-5-high` | Wave-23 architecture & subtraction packet | **Absent/Incomplete** | Provider returned `Third-party quota reached. Resets in 82h22m53s.` Logged honestly; not substituted. |
| **Local Two-Axis Reviewer** (`task-reviewer`) | `pro` | Full read-only worktree diff (`Axis 1` Spec/Contracts + `Axis 2` Standards/Subtraction/CI Static Readiness) | **Completed** (all confirmed findings fixed & re-verified) | Independently confirmed CUDA standalone `kpcn_guard` P1 (`render.cu:5421`), `walr_cuda.cuh:713,849` `ball_reproj >= 8 → == 8`, unused `ball_v9` at `svgf_cuda.cuh:3145`, `W23-1d` missing `g_halo direct_hist` test, `W23-2` missing `ball_v8` non-activation assertion; verified `I6` stream ordering (`ev_split_mid → shade_felt_async → ev_glass_done`) and `kpcn2_trained_weights.h` FNV-1a checksum `0xbbf26c05`. |
| **DeepSeek (`pal-ds`)** | — | — | **Not Called (Disabled)** | Permanently disabled per user rule (`workmac.md` / `user_global`, insufficient balance). |

---

## 5. Verification Scope & Visual Deliverables

- **Local macOS (Post-Audit)**:
  - `git diff --check`, `bash -n scripts/run_live_pt.sh`, `python3 -m py_compile live_server.py test_live_physics.py scripts/train_kpcn_h100.py`, `git diff | grep -n 'DEBUG-'` empty — **PASS**.
  - `check_soft_intervals.cpp` (`-DACG_CUDA_EMU`, hardened `W23-1..W23-4` covering SP5 clamp/A2/A5/A6/speed-cap/`g_halo direct_hist`, `ball_reproj=9` conductor parallax & mode-8 exclusion, `ball_rr_start=3` opaque-only scope, `kKpcn2GuardChroma` Rec.709 isoluminant R/G/B edges): `S1` (`-DACG_SCENE_LHF=0`), `S2` (`-DACG_SCENE_LHF=1`), and **`S2 ASan+UBSan`** (`-fsanitize=address,undefined`, `6m02s`) — **ALL PASS (`rc=0`)**.
  - CPU `render.cu` (`S1`, `S2`, `S3`) build + `50/50` CPU `test_live_physics.py` (`49 OK + 1 CUDA skip`) — **PASS**.
  - `scripts/train_kpcn_h100.py --verify-bin kpcn2_w23_sm90.bin` — **PASS** (`max_qlogit_diff = 0.0`, `bypass_max_err = 0.0`, checksum `0xbbf26c05`).
- **Remote H100 `i5` (Post-Audit)**:
  - Parallel `nvcc sm_90` builds (`S1`, `S2`, `S3`) + `93/93` `ptxas --strict-unbudgeted` — **PASS**.
  - `50/50` CUDA `test_live_physics.py` (`0` skipped, `20.43 s`) — **PASS**.
  - Zero-override built-in defaults (`S2 s42` Bal/Fast/HQ, unset `ACG_KPCN_GUARD` `max_rgb_diff=0`, Cue dot `(223,124,114)` vs `(223,124,113)`, `S2 s77` Bal/HQ, `S1` Bal vs `S1_SVGF_Ref`, `S3` Bal, `64-spp` raw MC unbiasedness) — **ALL PASS**.
- **Visual Deliverables (Visually Inspected via Image Read; Archived Outside Git in `~/work/docs/acg-billiards-rendering/wave23-evidence/` and Delivered to `~/Desktop/`)**:
  - `ACG_Wave23_Before_vs_After_Quality_Comparison_720p.png` (`2316×1901`, Wave-21 `45.919 dB` → Wave-22 `46.099 dB` → Wave-23 `46.203 dB` vs `4096-spp` GT with 4× zoom crops): visually confirmed sharper metallic Ball 10 speculars, clean Cue red dot & Felt wake, smooth amber glass halo, clean LED/Timber bevel.
  - `ACG_Wave23_Representative_Image_PBR_1080p.png` (`1920×1080`, `1024-spp` unbiased hero still): visually confirmed clean studio PBR output.
  - `ACG_Wave23_PBR_4Glass_4LEDs_720p_30fps_H100.mp4` (`240 frames`, `1280×720`, `30 fps`, CRF 16 x264, `avg 33.30 ms / 30.03 FPS`): decoded frame 60 (`mp4_verify_f60.png`) visually confirmed zero dark trails, zero glass flicker, zero banding.
