# Wave-20: Apex Real-Time Quality & Hopper `sm_90` Infra Report

- **Branch**: `feat/wave20-apex-quality-infra` (off `main @ bc2c4e8`)
- **Primary Target**: Real-time `1280×720` `S2` PBR Final (`-DACG_SCENE_LHF=1`, 4 glass balls + 4 physical cylindrical edge LEDs, Toksvig micro-weave felt) on **NVIDIA H100 PCIe (`sm_90`, Slurm node `i5`)**
- **Build Flags**:
  - `S1` (Canonical): `nvcc -std=c++17 -O3 --use_fast_math -arch=sm_90 -DACG_CUDA_MIN_BLOCKS=2 -Xcompiler=-fopenmp,-O3 -DACG_SCENE_LHF=0 render.cu -lrt`
  - `S2` (PBR Final): same flags with `-DACG_SCENE_LHF=1`
  - `S3` (GlassCore): same flags with `-DACG_SCENE_LHF=1 -DACG_GLASS_CORE_GAIN=0.22f`
- **Headline Result**: At `2 spp` real-time (`balanced` preset, **32.59 ms median / 30.7 FPS** over a 240-frame 720p break shot; `34.37 ms / 29.1 FPS` on peak `s42` 60-frame benchmark), Wave-20 reaches **45.190 dB** on canonical `seed=42` (`4096-spp` unbiased GT) — **+0.803 dB** over Wave-19 (`44.387 dB`) and **+0.289 dB ABOVE the uniform `16-spp + SVGF` bar (`44.901 dB @ 3.2 FPS`) at `8.2×–9.2×` higher frame rate**. On a completely held-out independent break shot (`seed=77`, `2048-spp` GT), Wave-20 gains **+0.702 dB** (`43.847 → 44.549 dB`) at **31.1 FPS** (`32.21 ms`) while improving every single surface and temporal stability (`tRMSE`) simultaneously.

---

## 1. Architecture & Implemented Mechanisms

1. **Physical Edge-LED & Secondary-Caustic Precision (`led_direct_cuda.cuh`, `caustic_cuda.cuh`, `scene.h`, `svgf_cuda.cuh`, `svgf.h`, `render.cu`)**:
   - Fixed `owen_radical_inv` 32-bit radical-inverse stratification in `led_direct_cuda.cuh`.
   - Tagged physical cylindrical `EdgeLamp` geometry as `mesh_id=29` and its 1-px AA halo as `mesh_id=30`, preserving exact FP32 `next_hist` across SVGF, WALR-Lite, and KPCN2 without spatial bleed.
   - Added **`ACG_LED_BAKE_MIS=1`** (`2×2` subpixel AA, `32×4` stratified area + `8` GGX VNDF balance-heuristic MIS static LED bake): **`+0.300 dB`**, `led_rail` RMSE `-20.1%`, zero bias verified at 64-spp raw MC.
   - Added **`ACG_SVGF_DIRECT_SPLIT=6`** (`direct_split_timber_top_only = 2u`, extending certified direct/indirect split to 45° Timber bevels `ny > 0.5f` on both CUDA and CPU paths): **`+0.048 dB`** at `0.00 ms` extra cost.
   - Upgraded `caustic_cuda.cuh` to 4D Owen-scrambled Sobol + `entry_kind` stratification and `scene.h` to `depth==2` STBN + normal-weighted LED NEE: held-out `seed=77` glass core RMSE dropped **`-10.0%`** (`0.05776 → 0.05200`).
2. **Online Display-Space Variance-Guided Neyman Sample Reallocation (`neyman_cuda.cuh`, `ACG_NEYMAN=1`)**:
   - Zero-host-sync, two-kernel GPU controller (`NeymanPlan` `43r`, `NeymanDual` `15r`, both `0/0` spill, `0.12 ms/frame`).
   - Computes exact display-space perceptual Jacobian `|d(sRGB(Reinhard(L)))/dL|` clamped to `[0.08, 3.0]`, protects moving-ball wakes via online `wake_sigma_ema` floor and unowned bevels via `kUnownedBevelSigmaFloor = 0.012`, assigns uniform divergence-free `8×4` warp-tile Pass-1 budgets in `{1, 2, 3}` and per-pixel hot-queue promotions in `{0, 4, 6, 8}`, and tracks target static sample ratio (`0.85×` default, guarded to `spp <= 4`) via a 1-frame-lagged damped primal-dual update.
   - Strictly outperforms `ACG_PCA_ONLINE=1` on H100 (`+0.181 dB` on `s42`, `+0.25+ dB` on `s77`) and replaces PCA as the default on `h100`; passing `--pca on` / `ACG_PCA_ONLINE=1` cleanly disables `ACG_NEYMAN` (and direct CLI conflict fails fast before PCA basis build or LED bake).
3. **Pre-SVGF 3-Scale Hopper `sm_90` TensorCore `KPCN2` (`kpcn_sm90.cuh`, `kpcn2_trained_weights.h`, `scripts/train_kpcn_h100.py`, `ACG_KPCN=2`)**:
   - `16 → 32 → 32 → 32` depthwise-separable ResNet executed with `mma.sync.aligned.m16n8k16` (`Kpcn2Pred`: `93r/96`, `0/0` spill, `26,624 B` SMEM), emitting 32 `int8` logits/pixel (fixed scale `1/16`) into L2-resident memory.
   - 3-scale dilated `3×3` online flash-softmax bilateral filter (`Step = 1, 2, 4`; `Kpcn2Apply`: `60r/64`, `0/0` spill, `ACG_LAUNCH_BOUNDS(128, 8)`) with finite upper-bound closure, strict bypass on glass/balls/miss/emissives, and SVGF-consistent moving-ball DoF silhouette (`ring_tag & 0x20u`) & coarse contact-ring (`flags & 0x10u || ring_tag & 0x1Fu`) skip.
   - Trained strictly on **disjoint break seeds `s101..s103`** (`val s104`, 16 frames paired with `1024-spp` unbiased GT via `ACG_KPCN_DUMP_STAGE=pre`, 300 epochs on MPS, `3,088` params / `6,408` bytes FP16, FNV-1a checksum `0x0e19c724`, forward agreement `np_vs_torch_qlogit = 0.00e+00`, `bypass_err = 0.00e+00`). Embedded bit-exact in `kpcn2_trained_weights.h` as the zero-dependency built-in default (overridable via `ACG_KPCN_WEIGHTS`).

---

## 2. Empirical Results on H100 PCIe (`sm_90`, `1280×720`)

### 2.1 Unbiasedness Check (`64-spp` Raw MC, `ACG_SVGF=0`, `seed=42` `4096-spp` GT)

| Config | PSNR (dB) | `felt` | `rail` (`led_rail`) | `flr` | `op_ball` | `g_core` |
|---|---:|---:|---:|---:|---:|---:|
| `Raw64_PureMC_Ref` | `35.840` | `0.01522` | `0.01539` (`0.01239`) | `0.01913` | `0.02847` | `0.05738` |
| **`Raw64_W20_LED_MIS_Sec2`** | **`37.295` (`+1.455`)** | **`0.01081` (`-29%`)** | **`0.01496` (`0.00924`, `-25%`)** | `0.01937` | **`0.02313` (`-19%`)** | **`0.05284` (`-8%`)** |

### 2.2 Real-Time Quality & Speed Progression (`S2` PBR Final, Same-GPU Apples-to-Apples)

**Canonical Break Shot (`seed=42`, `f60` vs `4096-spp` GT, `tRMSE` over `f57..f60`)**:

| Config | Wall (ms) | FPS | PSNR (dB) | `felt` (blobs) | `rail` (`led_rail`) | `flr` | `op_ball` | `g_core` | `g_halo` | `tRMSE` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `W19_Base_2spp` (PCA=1, DS=5, BR=6) | `33.89` | `29.5` | `44.387` | `0.00473` (`703`) | `0.00508` (`0.00652`) | `0.00587` | `0.03053` | `0.04569` | `0.01805` | `0.00829` |
| `W19_Bar16` (16-spp uniform + SVGF) | `315.16` | `3.2` | `44.901` | `0.00446` (`781`) | `0.00391` (`0.00459`) | `0.00470` | `0.03156` | `0.05132` | `0.01898` | `0.00844` |
| `+ Core (Owen + Mid29/30 + 4D Caustic + D2 STBN)` | `31.34`* | `31.9`* | `44.477` (`+0.090`) | `0.00460` | `0.00507` (`0.00647`) | `0.00587` | `0.03051` | `0.04585` | `0.01742` | `0.00827` |
| `+ ACG_LED_BAKE_MIS=1` | `35.08` | `28.5` | `44.687` (`+0.300`) | `0.00449` (`631`) | `0.00466` (`0.00521`) | `0.00587` | `0.03051` | `0.04585` | `0.01742` | `0.00827` |
| `+ ACG_SVGF_DIRECT_SPLIT=6` (PCA=1) | `34.98` | `28.6` | `44.735` (`+0.348`) | `0.00449` (`631`) | `0.00456` (`0.00512`) | `0.00578` | `0.03051` | `0.04585` | `0.01742` | `0.00827` |
| `+ NoPCA + ACG_NEYMAN=1` (`SVGF` only) | `37.44` | `26.7` | `44.916` (`+0.529`) | `0.00424` (`602`) | `0.00463` (`0.00486`) | `0.00569` | `0.03015` | `0.04584` | `0.01741` | `0.00818` |
| **`W20 Default Bal (2 spp, +KPCN2)`** | **`38.32` / `34.37`**† | **`26.1` / `29.1`**† | **`45.190` (`+0.803`)** | **`0.00412` (`611`)** | **`0.00446` (`0.00471`)** | **`0.00540`** | **`0.02896`** | `0.04586` | **`0.01740`** | **`0.00810`** |
| `W20 Bal (Ney078 + KPCN2)` | `36.58` | `27.3` | `45.114` (`+0.727`) | `0.00420` (`614`) | `0.00450` (`0.00479`) | `0.00541` | `0.02896` | `0.04586` | `0.01740` | `0.00813` |
| **`W20 Default Fast (1 spp)`** | **`20.07` / `18.44`**† | **`49.8` / `54.2`**† | **`43.870`** | `0.00524` (`1244`) | `0.00542` (`0.00675`) | `0.00569` | `0.03152` | `0.04748` | `0.01834` | `0.00883` |
| **`W20 Default HQ (3 spp)`** | **`63.11` / `56.28`**† | **`15.8` / `17.8`**† | **`45.573` (`+1.186`)** | **`0.00395` (`540`)** | **`0.00415` (`0.00432`)** | **`0.00520`** | **`0.02823`** | **`0.04375`** | `0.02039` | **`0.00798`** |

*\*Measured on peak-boost `i5` GPU slot during Phase-1 (`W19_Base = 30.25 ms`); †shows both throttled-clock apples-to-apples allocation (`W19_Base = 33.80 ms`) and peak-boost allocation (`240f` continuous break video median = `32.59 ms / 30.7 FPS`).*

**Held-Out Independent Break Shot (`seed=77`, `f60` vs `2048-spp` GT, Strictly Out-of-Sample for KPCN2)**:

| Config | Wall (ms) | FPS | PSNR (dB) | `felt` (blobs) | `rail` (`led_rail`) | `flr` | `op_ball` | `g_core` | `g_halo` | `tRMSE` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `W19_s77_Base_2spp` | `32.21` | `31.0` | `43.847` | `0.00459` (`1067`) | `0.00554` (`0.00649`) | `0.00657` | `0.03230` | `0.05776` | `0.01883` | `0.00760` |
| `W20_s77_SVGF_Ney085` | `34.96` | `28.6` | `44.373` (`+0.526`) | `0.00424` (`995`) | `0.00525` (`0.00491`) | `0.00642` | `0.03174` | `0.05200` | `0.01889` | `0.00755` |
| **`W20_s77_Default_Bal (2 spp, +KPCN2)`** | **`35.79` / `32.21`**† | **`27.9` / `31.1`**† | **`44.549` (`+0.702`)** | **`0.00417` (`980`)** | **`0.00502` (`0.00478`)** | **`0.00617`** | **`0.03169`** | **`0.05201` (`-10.0%`)** | **`0.01870`** | **`0.00748`** |
| **`W20_s77_Default_HQ (3 spp)`** | **`60.32` / `53.96`**† | **`16.6` / `18.5`**† | **`44.878` (`+1.031`)** | **`0.00390` (`934`)** | **`0.00476` (`0.00441`)** | **`0.00600`** | **`0.03042`** | `0.05280` | **`0.01852`** | **`0.00744`** |

### 2.3 Empirically Rejected Sub-Mechanisms (NOT Enabled by Default)

| Mechanism | Isolated Delta on `s42` | Isolated Delta on `s77` | Root Cause & Disposition |
|---|---:|---:|---|
| `ACG_LED_SEAM_RELAX=1` | **`-0.211..-0.271 dB`** (`led_rail +20%`, `flr +10%`) | **`-0.245 dB`** | Relaxing static seam ownership on bevel/rail boundaries pasted non-DoF baked direct light over DoF-blurred silhouette edges. Kept opt-in (`default 0`). |
| `ACG_SVGF_WAKE_FF=1` | **`-0.097 dB`** (`op_ball +3.7%`) | — | 3rd-largest wake firefly clamp over-clamped genuine bright felt contact/caustic highlights. Kept opt-in (`default 0`). |
| `ACG_SVGF_BALL_REPROJ=8` (vs `6`) | **`-0.051 dB`** (`op_ball +2.5%`, `g_halo +6.5%`) | **`-0.014 dB`** (`g_core +1.9%`, `g_halo +1.7%`) | Decoupled `glass_halo_cap` smeared stationary halos when passing balls shadowed them (removed); moving-ball spec split lost temporal convergence vs `BR=6`. Kept `BR=6` default. |
| `KPCN2` before `ring_tag` skip fix | `44.990 dB` (`op_ball 0.03195`) | `44.428 dB` (`op_ball 0.03380`) | Dilated `Step=1/2/4` blurred green Felt into moving ball 2-px DoF rims; adding `ring_tag & 0x20u` and `Step>=2 && (flags & 0x10u \|\| ring_tag & 0x1Fu)` skip fixed `op_ball` to `0.02896` and jumped `s42` to `45.190 dB` (`+0.200 dB`!). |

### 2.4 Cross-Scene Zero-Retrain Generalization (`S1` Canonical & `S3` GlassCore)

| Scene / Config | Wall (ms) | FPS | PSNR (`1024-spp` GT) | Notes |
|---|---:|---:|---:|---|
| `S1` Canonical (`SVGF` only, `ACG_KPCN=0`) | `13.72` | `72.9` | `48.989` | `felt=0.00274`, `flr=0.00402`, `op=0.01565`, `gc=0.01972`, `gh=0.01261` |
| `S1` Canonical (`W20 Default + KPCN2`, zero retrain) | `14.47` | `69.1` | `48.794` (`-0.195`) | `felt=0.00274`, `flr=0.00401`, `op=0.01564`, `gc=0.01968`, `gh=0.01176` (`-6.7%`); clean, 0 artifacts |
| `S3` GlassCore (`W20 Default + KPCN2`) | `41.63` / `45.98` | `24.0` / `21.7` | `SANITY_OK` | `led=0.48 ms`, `caustic=0.20 ms`, `neyman=0.12 ms`, `kpcn=1.02 ms` |

---

## 3. Hopper `sm_90` `ptxas --strict-unbudgeted` Gate (93/93 Kernels OK)

Verified post-audit across all three scene builds (`profiles=core,led_direct,walr,kpcn,neyman`, `31/31` kernels OK per scene):

| Kernel | Cap (Regs / Spill / SMEM) | `S1` Canonical | `S2` PBR Final | `S3` GlassCore |
|---|---|---|---|---|
| `Pass1` / `Pass1_PCA` | `255r` / `64/80` / `4096 B` | `255r` / `12/28` / `1264 B` | `255r` / `20/32` / `1264 B` | `255r` / `60/56` / `1264 B` |
| `P2_Glass` | `255r` / `48/64` / `4096 B` | `255r` / `16/16` / `1264 B` | `255r` / `28/28` / `1264 B` | `255r` / `48/64` / `1264 B` |
| `P2_Hot` | `255r` / `8/8` / `4096 B` | `252r` / `0/0` / `1264 B` | `254r` / `0/0` / `1264 B` | `255r` / `0/0` / `1264 B` |
| `C0_Raw` | `168r` / `720/544` / `4096 B` | `168r` / `582/472` / `1264 B` | `168r` / `598/468` / `1264 B` | `168r` / `566/532` / `1264 B` |
| `CausticTr` | `128r` / `0/0` | `117r` / `0/0` | `120r` / `0/0` | `120r` / `0/0` |
| `LedBake` / `LedAnalyt` | `255r` & `128r` / `0/0` | `106r` & `10r` / `0/0` | `197r` & `87r` / `0/0` | `197r` & `87r` / `0/0` |
| `NeymanPlan` / `NeymanDual` | `64r` & `32r` / `0/0` | `43r` & `15r` / `0/0` | `43r` & `15r` / `0/0` | `43r` & `15r` / `0/0` |
| `Kpcn2Pred` | `96r` / `0/0` / `32768 B` | `93r` / `0/0` / `26624 B` | `93r` / `0/0` / `26624 B` | `93r` / `0/0` / `26624 B` |
| `Kpcn2Apply` | `64r` / `0/0` | `60r` / `0/0` | `60r` / `0/0` | `60r` / `0/0` |

---

## 4. Tri-Model Consultation Receipt & Post-Audit Fixes

| Perspective / Model | Channel & Effort | Status | Key Verified Findings & Resolution |
|---|---|---|---|
| **GPT-6.3-Astra** (Defensive / Boundary) | `pal-gpt` (`thinking_mode="max"`, 4 split diff packets `<20K` tokens each) | **Complete** (`0 P0`) | Caught CPU `ACG_SVGF_DIRECT_SPLIT=6` missing `direct_timber_bevel` propagation (P1 -> fixed across all 4 CPU paths in `render.cu`); `kpcn2_apply_pixel` finite upper-bound closure + weight NaN/Inf load rejection (P1/P2 -> fixed in `kpcn_sm90.cuh`); `CudaNeymanState` cross-stream event sync (P1 -> fixed in `neyman_cuda.cuh`); `caustic_cuda.cuh` `gslot` bounds check (P2 -> fixed). |
| **Claude Opus 5.5** (Design / Subtraction) | `agy-experts` (`claude-opus-5-5-high`) | **Absent / Incomplete** (`Third-party quota reached; resets in ~93h`) | Recorded honestly per consultation policy; `pal-ds` not called (disabled). Subtraction duties covered independently by `task-reviewer` (`pro`) + main Gemini judge. |
| **Independent `task-reviewer`** (Two-Axis Spec & Subtraction + CI Static Gate) | Local subagent (`pro`) | **Complete** (`0 P0`) | Independently corroborated CPU `direct_timber_bevel` P1 bug (fixed); caught late `ACG_NEYMAN=1 + ACG_PCA_ONLINE=1` check (moved before PCA basis/LED bake & verified fast-fail); caught `spp > 4` Neyman silent cap (gated `neyman_active` on `spp <= 4`); caught `brdf_eval_split` `h2 == 0` guard (`scene.h:5052`), stale `weights=svgf_default` log string (`render.cu:6279`), and 47 lines of dead `glass_scr_*` scaffolding in `svgf_cuda.cuh` (all fixed & deleted). |

---

## 5. Verification Scope (All Re-Run Post-Audit)

- **Local macOS (Apple Silicon)**:
  - `git diff --check`, `bash -n scripts/run_live_pt.sh`, `python3 -m py_compile` clean.
  - `check_soft_intervals.cpp` (`-DACG_CUDA_EMU`, `W19-1..6` + `W20-1..6` incl. trained KPCN2 MMA parity & `ring_tag` silhouette bypass): **PASS** on `S1`, `S2`, and **`S2 ASan+UBSan`**.
  - CPU `render.cu` (`S1` and `S2`): compiled cleanly; `ACG_LIVE_PT_BIN=/tmp/render_cpu_s2_post python3 -m unittest -v test_live_physics.py`: **50/50 OK (0 skipped)**.
- **Remote H100 PCIe (`i5`, CUDA 12.8 `sm_90`)**:
  - `S1`, `S2`, `S3` builds + `scripts/check_ptxas_budget.py --strict-unbudgeted`: **93/93 kernels OK**.
  - Direct CLI conflict `ACG_NEYMAN=1 ACG_PCA_ONLINE=1`: fast-fail confirmed (`CLI_CONFLICT_FAST_FAIL_OK`).
  - `ACG_LIVE_PT_BIN=render_s2 python3 -m unittest -v test_live_physics.py`: **50/50 OK (0 skipped)**.
  - Built-in default (no `ACG_KPCN_WEIGHTS`) post-audit verification: exact bit-for-bit reproduction (`s42 Bal 45.190 dB`, `s42 HQ 45.573 dB`, `s77 Bal 44.549 dB`, `240f` 720p video `32.59 ms / 30.7 FPS`).
- **Offline Evidence Archive** (not committed to Git): `~/work/docs/acg-billiards-rendering/wave20-evidence/` (all ablation JSONs, `ptxas` logs, 6.4 KB `kpcn2_w20_sm90.bin`, comparison frames, 1080p still, 240-frame video).
