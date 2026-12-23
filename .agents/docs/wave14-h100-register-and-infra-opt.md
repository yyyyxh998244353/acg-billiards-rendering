# Wave-14: NVIDIA H100 (`sm_90`) Register Governance, Scheduling & Infra Optimization

## 1. Objective & Hardware Context

- **Target hardware**: `i5` NVIDIA H100 PCIe (`sm_90`, 114 SMs @ 1.755 GHz, 0 RT Cores, 256 KB shared/L1 per SM, 65,536 32-bit registers per SM).
- **Toolchain**: `nvcc` 12.8.93 (`-O3 -std=c++17 -arch=sm_90 --use_fast_math -DACG_CUDA_FAST_MATH=1`).
- **Baseline**: `main @ 9b62644` (unified mainline with Wave-13 anti-ghosting/glass guard + Online Local-Light PCA).
- **Quality gate**: Zero GT128 RMSE regression across all three scenes (S1 Canonical, S2 LHF v15, S3 Glowing Glass Core v17), plus bit-exact parity on all refactored helpers (`check_soft_intervals.cpp` W14-1..W14-6).
- **Raw archived evidence** (not committed to Git): `~/work/docs/acg-billiards-rendering/h100-infra-opt/` (`mega_bench_h100.json`, `h6_sweep_h100.json`, `h7_ab_h100.json`, `pca_bench_h100.json`, `gt_parity_h100.json`, `prof_h5_h100.json`, `scale_h5_h100.json`, `ptxas_S{1,2,3}_{base,final}.log`).

---

## 2. Why "95% of Peak FP32" Is Not the Right Roofline — and What Actually Bounds H100 Path Tracing

H100 PCIe's headline `51.2 TFLOPS` FP32 peak assumes dense, branch-free FMA GEMM with uniform control flow. This renderer executes divergent Monte Carlo path tracing on SMs with **0 RT Cores**:

1. **Register working-set vs occupancy wall**: Under `main @ 9b62644`, `Pass1`/`P2_Glass`/`P2_Hot` were constrained to `168r` (12 warps/SM), producing `496–546B` (`Pass1`) and `240–404B` (`P2_Hot`/`P2_Glass`) of local-memory spill stores/loads per thread.
2. **Spill-driven L1/L2 traffic & instruction bloat**: Raising the split-kernel register cap to `255r` (8 warps/SM) combined with `MaxL1` carveout (`~228 KB` L1), removing CPU-style `eval_felt_slate` bloat from CUDA, register-scalar `soft_slice_eval_01`, and `lighting_sp_bounce_cold` outlining cut spills by **65%–100%**. Once spills collapsed, `255r` monotonically beat both `168r` and `128r` across every split realtime workload (`C3`, `C4`, `1080p`, `S2`, `S3`), while `168r` remained faster on monolithic `C0_Raw` (`-0.36 ms`) because `C0_Raw` still carries intrinsic spills at `255r`.
3. **Remaining workload-roofline bounds** (measured via `prof_h5_h100.json` on 114 SMs):
   - **SM load imbalance**: `Pass1` `1.21–1.32x`, `P2_Hot` `1.18–1.27x`, `P2_Glass` `1.22–2.47x` (720p S1 only activates `89/114` SMs during `P2_Glass` because only 2 glass balls cover ~20k pixels; 1080p/S2/S3 saturate all `114/114` SMs).
   - **Warp atomic collapse**: `__match_any_sync` + `__shfl_down_sync` reduction collapsed `P2_Glass` global L2 atomics by **`7.86x–9.01x`** (`14k–54k` atomics eliminated per frame).
   - **Amortized CTA retirement**: Phase-homogeneous `64x16` `acg_tile_pixel_amort` mapping retired **`19.6%–35.6%`** of CTAs before SharedPose SMEM staging.
   - **Hidden host critical-path bottleneck**: Host profiling revealed `use_gpu_penumbra` was silently gated off by `!log_penumbra_grid` (always false in realtime), leaving CPU `update_penumbra_balls` on the host critical path (`0.328 ms` on 16 cores / `1.96 ms` on 1 core at 720p; `0.758 ms` / `4.23 ms` at 1080p).

---

## 3. Code Changes Implemented

| File | Change | Effect |
| --- | --- | --- |
| `render.cu` | Hopper `sm_90` default `__launch_bounds__` (`Pass1`/`P2_Hot`: `128t/mb2 [255r]`, `P2_Glass`: `64t/mb4 [255r]`, `C0_Raw`/`Pilot`: `128t/mb3 [168r]`), `MaxL1` carveout, slim `device_trace_split_pixel<SharedPose>` (compile-time `kSplitStage = 2`), pinned H2D async upload + `CudaStreamSyncOnExit` covering stream 0 & `stream_glass`, single-sync D2H, `CoreDir` SharedPose SMEM (`124r`), `device_warp_atomic_add_u64`, `render_hot_samples` warp-match `__shfl_down_sync` reduction, host geometric upper-bound guard preventing `glass_samples` overflow, and **`use_gpu_penumbra` fix** (removed `!log_penumbra_grid`). | Eliminates 65–100% of split-kernel spills, collapses `P2_Glass` atomics `7.9x–9.0x`, cuts `C0_Raw` `host_gap` `0.347 -> 0.055 ms`, and enables GPU penumbra updates on realtime frames. |
| `scene.h` | Removed CUDA `eval_felt_slate` + inline `Ceiling`/`Wall`/`Felt` bounce fast-paths (`&& !defined(__CUDA_ARCH__)`); inlined `glass_core_point_visibility` and switched its 16-sphere loop to `BallBVH` traversal + `segment_in_open_play_cavity`; factored `lighting_sp_bounce_dispatch<FixedStage>` (`FixedStage == 2` calls `lighting_sp_bounce_cold`, monolithic `FixedStage == -1` inlines `lighting_sp`); register-scalar `edge_light_direct_diffuse` + hoisted `EdgeLineEqui`; shared `is_direct_split_static_mesh_id`. | Cuts H100 `Pass1` by `-12.7%` (720p C3) / `-13.5%` (1080p) / `-7.7%` (S2), cuts `S3` by `-2.41 ms` (`-7.0%`), keeps `P2_Hot` at `0/0` spills without taxing `C0_Raw`. |
| `soft_intervals.h` | Added register-only 0/1-blocker `soft_slice_eval_01` (`0-ULP` parity vs `SoftSlice`, guarded against multi-bit masks) and outlined `soft_slice_eval_multi_cold`. | Eliminates 288B local stack frame on 0/1-blocker analytic area-light evaluations. |
| `penumbra_grid.h` | Extracted shared `ACG_HD` helpers (`PenumbraBallPrep`, `prep_penumbra_ball_slot`, `update_penumbra_cell_balls`) used by both CPU and `update_penumbra_balls_gpu_kernel`. | Single-source CPU/GPU penumbra grid update (`55r, 0/0` spills on `sm_90`). |
| `launch_map.h` | Phase-homogeneous `64x16` `acg_tile_pixel_amort` bijection keeping `pat4` / `pat2` constant across every 128-thread CTA. | Retires `19.6%–35.6%` of static CTAs before SharedPose SMEM staging. |
| `svgf_cuda.cuh` | Per-edge conservative AABBs (`ex0/ex1/ez0/ez1[4]`, `edge_valid_mask`) in `GpuMovingBallWake` + `static_assert` size/alignment guards. | Halves S2/S3 GPU disocclusion time (`-50.8%` / `-53.9%`, 0-bit exact). |
| `scripts/check_ptxas_budget.py` | Static `sm_90` PTXAS register/stack/spill gate across 11 kernels (arch-filtered, componentwise max on duplicates). | Prevents silent register/spill regressions across S1/S2/S3 (**33/33 `[OK]`**). |
| `check_soft_intervals.cpp` | Added W14-1..W14-6 unit & oracle regressions (including `1x1..1920x1080` amort bijection and pocketed-ball `BallBVH` + brute-force 16-sphere oracle). | Guards 0-ULP / 0-bit mathematical parity across all Wave-14 helpers. |

---

## 4. `sm_90` PTXAS Register, Stack & Spill Governance (`base` vs `final`, Default Flags)

Compiled on `i1` with `nvcc 12.8.93 -O3 -std=c++17 -arch=sm_90 --use_fast_math -DACG_CUDA_FAST_MATH=1` (zero extra `-D` launch-bound overrides; verified by `scripts/check_ptxas_budget.py` **33/33 `[OK]`**):

| Kernel | Scene | Base (`regs / stk / spill st/ld`) | Final (`regs / stk / spill st/ld`) | Spill Reduction |
| --- | --- | --- | --- | --- |
| `Pass1` (`render_pixels_split_fast<1,0>`) | S1 / S2 / S3 | `168r` / `1488–1616B` / `496–546 / 512–536B` | `255r` / `1072–1152B` / `64–154 / 100–180B` | **-69% to -88%** |
| `Pass1_PCA` (`render_pixels_split_fast<1,1>`) | S1 / S2 / S3 | `168r` / `1488–1632B` / `468–518 / 452–520B` | `255r` / `1072–1152B` / `56–146 / 104–164B` | **-69% to -89%** |
| `P2_Glass` (`render_hot_samples<1,1>`) | S1 / S2 / S3 | `168r` / `1488–1584B` / `292–404 / 192–216B` | `255r` / `1088–1152B` / `26–52 / 28–60B` | **-72% to -91%** |
| `P2_Hot` (`render_hot_samples<1,0>`) | S1 / S2 / S3 | `168r` / `1232–1376B` / `240–256 / 164–196B` | `252–255r` / `1024–1072B` / **`0 / 0 B`** | **-100%** |
| `PcaFb` (`render_pca_fallback_pixels<1>`) | S1 / S2 / S3 | `168r` / `1472–1616B` / `476–494 / 380–408B` | `255r` / `1072–1136B` / `54–66 / 56–68B` | **-84% to -89%** |
| `C0_Raw` (`render_pixels<1,Full,0>`) | S1 / S2 / S3 | `128r` / `2016–2096B` / `716–1068 / 652–1000B` | `168r` / `1728–1792B` / `554–680 / 448–464B` | **-23% to -54%** |
| `Pilot` (`pilot_pixel_stats`) | S1 / S2 / S3 | `128r` / `1792–1872B` / `288–580 / 344–748B` | `168r` / `1504–1600B` / `176–228 / 144–152B` | **-39% to -81%** |
| `CoreDir` (`eval_glass_core_direct_kernel`) | S3 | `143r` / `224B` / `0 / 0B` | `124r` / `224B` / `0 / 0B` | `-19` regs |
| `Disocc` / `PenUpd` / `BallTile` | S1 / S2 / S3 | `56–59r` (`Disocc`), CPU (`PenUpd`/`BallTile`) | `56–58r` / `55r` / `26r` / **`0 / 0 B`** | **0 spills** |

---

## 5. Measured H100 PCIe (`i5`) Performance & Quality Parity

> **Infrastructure transparency note**: Node `i5` (`gpu:h100:2`) entered `DOWN+DRAIN+NOT_RESPONDING (Maintainance)` on `2026-12-23T10:06:13` (`i3` was stuck `COMPLETING`; `i4` A100 QOS `QOSGrpGRESMinutes` was exhausted). Accordingly, Tier 1 reports **directly measured `i5` H100 numbers** (`h7_ab_h100.json`, 16 CPUs, clean idle H100 @ 1.755 GHz, steady-state frames), and Tier 2 separates the two post-maintenance fixes (`use_gpu_penumbra` + `C0_Raw` `FixedStage == 2` gating) whose live combined wall-time re-measurement awaits `i5` recovery.

### Tier 1 — Directly Measured on `i5` H100 PCIe (`h7_ab_h100.json`, 16-CPU host)

| Workload | Baseline `wall / gpu` (ms) | Best Measured `i5` `wall / gpu` (ms) | Measured Config | `wall` Delta | `gpu` Delta | Key Breakdown (`base -> measured`) |
| --- | --- | --- | --- | --- | --- | --- |
| `C3_main_2spp_720p` (S1) | `7.896 / 7.489` (126.6 FPS) | **`7.242 / 6.817`** (138.1 FPS) | `h6_255r` | **-8.3%** | **-9.0%** | `p1: 4.420 -> 3.860` (`-12.7%`), `p2: 2.414 -> 2.329` |
| `C4_fast_1spp_720p` (S1) | `6.742 / 6.325` (148.3 FPS) | **`6.284 / 5.811`** (159.1 FPS) | `h6_255r` | **-6.8%** | **-8.1%** | `p1: 3.199 -> 2.875` (`-10.1%`), `p2: 2.426 -> 2.292` |
| `C3_main_2spp_1080p` (S1) | `15.832 / 15.020` (63.2 FPS) | **`14.540 / 13.643`** (68.8 FPS) | `h6_255r` | **-8.2%** | **-9.2%** | `p1: 8.480 -> 7.338` (`-13.5%`), `p2: 5.110 -> 4.938` |
| `S2_lhf_2spp_720p` (S2) | `26.448 / 25.997` (37.8 FPS) | **`24.498 / 24.023`** (40.8 FPS) | `h6_255r` | **-7.4%** | **-7.6%** | `dis: 0.396 -> 0.195` (`-50.8%`), `p1: 17.193 -> 15.864` (`-7.7%`), `p2: 7.658 -> 7.179` (`-6.3%`) |
| `S3_glow_2spp_720p` (S3) | `34.971 / 34.517` (28.6 FPS) | **`31.998 / 31.502`** (31.3 FPS) | `h7_sh` (`BallBVH` + inline) | **-8.5%** | **-8.7%** | `dis: 0.346 -> 0.161` (`-53.5%`), `p1: 23.583 -> 21.209` (`-10.1%`), `p2: 8.960 -> 8.363` (`-6.7%`), `svgf: 0.678 -> 0.641` (`-5.5%`) |
| `C0_raw_2spp_720p` (S1) | `24.009 / 23.662` (41.7 FPS) | `24.959 / 24.904` (`h6_255r`), `24.700 / 24.639` (`h6_168r`) | pre-`FixedStage==2` fix | +4.0% (before fix) | +5.2% (before fix) | `host_gap: 0.347 -> 0.055 ms`; `+1.36 ms` regression was caused by `lighting_sp_bounce_cold` ABI overhead on `FixedStage==-1`, fixed in Tier 2. |

*(Note: In `h7_sh`, the rejected `h7_ldg` + CUDA `shadow_column_clear` experiments were still present alongside `glass_core_point_visibility` `BallBVH`, which added ~`+0.6 ms` on S2 and ~`+0.2 ms` on 1080p vs `h6_255r`; the final merged tree **reverted** `h7_ldg` and CUDA `shadow_column_clear` while **keeping** `h6_255r` + `glass_core_point_visibility` `BallBVH`.)*

### Tier 2 — Post-Maintenance Final Fixes (Verified via PTXAS & CPU/CUDA-emu; Live `i5` Re-Measurement Pending Recovery)

1. **`use_gpu_penumbra` activation (`render.cu:5448`)**: Removed `!log_penumbra_grid` so `update_penumbra_balls_gpu_kernel` (`55r, 0/0` spills) executes on realtime frames instead of host CPU `update_penumbra_balls` (`0.328 ms` on 16-core / `1.96 ms` on 1-core at 720p; `0.758 ms` / `4.23 ms` at 1080p).
2. **`C0_Raw` `FixedStage == 2` gating + `168r` (`scene.h` + `render.cu`)**: Monolithic `render_pixels` (`FixedStage == -1`) now inlines `lighting_sp` and compiles at `168r` (`ACG_CUDA_RAW_MIN_BLOCKS=3`), eliminating the `+1.36 ms` `lighting_sp_bounce_cold` ABI regression while keeping `P2_Hot` (`FixedStage == 2`) at `0/0` spills.
3. **Audit hardening**: Host geometric upper-bound guard on `glass_samples` capacity, `CudaStreamSyncOnExit` ordered after all buffers & `stream_glass`, `!defined(__CUDA_ARCH__)` guards on NEON `eval_felt_slate`, and `glass_core_point_visibility` `balls.box`/`sqrtf`/NaN parity.

### GT128 Quality Parity (`gt_parity_h100.json`, Measured on `i5` H100)

| Scene / Frame | `rt2spp` Base vs GT128 RMSE | `rt2spp` Opt vs GT128 RMSE | Delta | GT128 Opt vs Base RMSE (`max_lsb`) |
| --- | --- | --- | --- | --- |
| `S1_f027` | `1.2862` | `1.2861` | `-0.0001` | `0.0084` (`2`) |
| `S2_f065` | `3.4013` | `3.4029` | `+0.0016` | `0.0402` (`22`) |
| `S3_f112` | `3.5294` | `3.5295` | `+0.0001` | `0.0395` (`22`) |

---

## 6. Empirically Falsified Hypotheses (Rejected)

| Hypothesis | Measured `i5` H100 Result | Root Cause |
| --- | --- | --- |
| Move `__constant__` tables (`device_room`, `device_table_tree`, STBN, Sobol) to `__device__ const` (`h7_ldg`) | Regressed all 6 workloads (`+0.07` to `+0.46 ms`) | Hopper's dedicated IMC constant cache keeps uniform scene/LUT loads out of L1D cache. |
| Enable CUDA `shadow_column_clear` + screen Y-cull inside `visibility_to_light` | Regressed `S2` by `+0.50 ms` | Extra branches and register pressure inside inner shadow helper outweighed culled tests. |
| Lower `split_thresh` from `2` to `1` (`h7_sp1`) | Regressed `1080p` (`+0.15 ms`), `S2` (`+1.18 ms`), `S3` (`+0.66 ms`); bypassed `amort_qmc_cnt` | Flooded `P2_Hot` atomic queue and broke QMC frame counters on 2spp static-safe pixels. |
| Shrink `P2_Glass` block size to `32t` (`h6_g32_255`) | Regressed `1080p/S2/S3` (`+0.10` to `+0.32 ms`) | Doubled SharedPose SMEM staging overhead per active warp. |
| Put `ACG_NOINLINE` glass-overflow fallback inside `render_pixels_split_fast` | Spiked `Pass1` `sm_90` spills `+88` to `+124B` (`stk` `1152 -> 1584B`) | ABI call frame forced caller-save spills across `Pass1`; replaced with zero-cost host geometric upper-bound guard. |

---

## 7. Verification Scope & Audit Summary

- **Local CPU & CUDA-emu verification**:
  - 6-config `-Wall -Wextra -fsyntax-only` (`default`, `LHF`, `LHF+GLASS_CORE`, `NO_FAST_HOTPATH`, `NO_REFRACTION`, `PACKED_ROOM`): **6/6 PASS** (0 errors, 0 new warnings).
  - `check_soft_intervals.cpp` (`-O2 -DACG_CUDA_EMU`, plus ASan/UBSan): **ALL PASS** (including W14-1..W14-6 & `1x1..1920x1080` amort bijection).
  - Standalone S3 ASan/UBSan test (`-DACG_CUDA_EMU -DACG_SCENE_LHF=1 -DACG_GLASS_CORE_GAIN=0.22f`): **W14-5 active edge disocclude (`697` wake px, 0-bit exact)** & **W14-6 active `glass_core_point_visibility` (`2000` rays including pocketed-ball direct ray vs independent brute-force 16-sphere oracle, 0-bit exact)** **PASS**.
  - `python3 -m unittest test_live_physics.py`: **41 tests OK (skipped=1)**.
  - `git diff --check main`, `DEBUG-` scan, `py_compile scripts/check_ptxas_budget.py`: **CLEAN**.
- **Remote `i1` `sm_90` verification**:
  - S1 / S2 / S3 default-flag `nvcc 12.8.93 -arch=sm_90 -Xptxas -v` builds + `--print-build-info`: **PASS**.
  - `python3 scripts/check_ptxas_budget.py ptxas_S{1,2,3}_final.log`: **33/33 `[OK]`**.
  - Live `i5` H100 final-HEAD re-run: **Blocked externally** (`i5` `DOWN+DRAIN+NOT_RESPONDING` maintenance since `2026-12-23T10:06:13`); re-run `scripts/run_h100_3scene_ablation.py` once `i5` returns to confirm combined Tier-2 wall-time delta.
- **Independent 3-AI + local `task-reviewer` audit**:
  - Reviewed by `agy-experts` (`claude-opus-5-5-high`), `pal-gpt` (`gpt-6.3-astra`, `thinking_mode: "max"`), and local `task-reviewer` (`pro`). All confirmed P0/P1 findings (glass queue overflow fallback, `nvcc -DACG_PACKED_ROOM` `eval_felt_slate` guard, `glass_core_point_visibility` `balls.box`/`sqrtf`/NaN parity, RAII `CudaStreamSyncOnExit` destruction order & `stream_glass` drain, `check_ptxas_budget.py` `sm_90` filter & duplicate-max, W14-3/W14-5/W14-6 test coverage) were resolved and re-verified.
