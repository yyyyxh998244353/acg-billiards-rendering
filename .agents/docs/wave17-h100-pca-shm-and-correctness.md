# Wave-17: H100 (`sm_90`) Online PCA Repair, Zero-Copy POSIX SHM Transport, Analytical Geometry Culling & 5 Correctness Fixes

## 1. Objective, Build Configuration & Hardware

- **Base commit**: `main @ d46ba4d` (PR #24 merged).
- **Working branch**: `feat/wave17-h100-infra-and-algo`.
- **Target hardware**: `i5` NVIDIA H100 PCIe (`sm_90`, 114 SMs @ `1755 MHz`, `1593 MHz` HBM2e, 81,559 MiB, 0 RT Cores).
- **CUDA toolchain**: `nvcc 12.8.93` (`/home/yyyyxh/.cache/acg-cuda12/bin/nvcc`), flags:
  ```bash
  -O3 -std=c++17 -arch=sm_90 --use_fast_math -Xcompiler -fopenmp \
    -DACG_CUDA_MIN_BLOCKS=2 -DACG_CUDA_FAST_MATH=1 -DACG_CUDA_ARCH_STR="sm_90" \
    -Xptxas -v render.cu -o <bin> -lrt
  ```
- **Three build profiles verified (`51/51` `ptxas` checks `[OK]`)**:
  1. **S1 Canonical**: `-DACG_SCENE_LHF=0` (`1.0x` balls, 2 glass balls `[6, 9]`, overhead lamp).
  2. **S2 PBR Final**: `-DACG_SCENE_LHF=1 -DACG_PBR_FINAL=1` (`1.0x` pocketed balls, 4 glass balls `[1, 6, 9, 14]`, 4 physical cylindrical LED rails, planar refractive caustic photon map, micro-weave felt, SO(3) quaternion rolling).
  3. **S3 Glowing Glass Core + PBR Final**: `-DACG_SCENE_LHF=1 -DACG_PBR_FINAL=1 -DACG_GLASS_CORE_SLOT=9 -DACG_GLASS_CORE_GAIN=1.6` (and benchmarked against `slot=1, gain=0.22`).
- **Non-Git archived evidence**: `~/work/docs/acg-billiards-rendering/wave17-h100-evidence/` (`final_locked_h100_run.log`, `ptxas_S1/S2/S3.log`, `w17_bench_results.json`, `w17v2_pre_hardening_results.json`, `w17v2_final_results.json`).

---

## 2. Five Confirmed Correctness Fixes

| # | Bug (Wave-16 `d46ba4d`) | Root Cause | Wave-17 Fix | Files |
| --- | --- | --- | --- | --- |
| 1 | Online PCA EdgeLamp basis rows zeroed (`0.000`) under `ACG_PBR_FINAL=1` | `PcaTileBasis::build_or_load` traced shadow rays to all 12 EdgeLamp training points passing default `skip_edge_lamp = -1`, so every ray self-occluded on the lamp's own cylindrical shell. | Added `int edge_lamp_idx = -1` to `acg_pca::detail::LocalLight`, set `i` (`0..3`) on the 12 EdgeLamp lights, passed as 10th arg to `visibility_with_inverse`, and bumped `kCacheSchemaVersion` `2u -> 3u`. | `pca_tile.h` |
| 2 | `trace_p2` indirect CV probe omitted physical EdgeLamp bounce lighting | Under `phys_edge_lights_enabled`, 2-bounce probe `trace_p2` evaluated overhead/point lights but missed `edge_lamp_direct_bounce`. | Added `if constexpr (phys_edge_lights_enabled) out = out + edge_lamp_direct_bounce(...)` in `trace_p2` (`IndirectCvTable` is rebuilt in RAM per run; no stale disk cache). | `scene.h` |
| 3 | Uninitialized `block_tree.packed_safe` in SMEM `BallBVH` under `-DACG_PACKED_ROOM` | All 5 `SharedPose` SMEM loaders copied node boxes/tags/masks but left `block_tree.packed_safe` uninitialized. | Populated `block_tree.packed_safe = device_balls->tree->packed_safe` in all 5 `SharedPose` kernel loaders under `#ifdef ACG_PACKED_ROOM`. | `render.cu` |
| 4 | Split-queue overflow could drop pixels silently + host pointer UB on device struct | Overflowing `glass_samples`/`hot_samples` lacked overflow telemetry/reporting; host formed `&device_split_counters.get()->...` pointers directly. | Added `offsetof(SplitQueueCounters, ...)` device offset arithmetic, zeroed partial tail `[base, cap)` safely, tracked `overflow_count[2]` with stderr `WARNING` + `ACG_SPLIT_STATS=1`, preserved Pass-2 sampling phase (`overflow_from_split` skips `amort_qmc_cnt` mutation), and scaled `hot_sample_capacity` multiplier to `clamp(max(4, spp, rt_ball_spp, rt_wake_spp), 4, 16)`. | `render.cu`, `launch_map.h` |
| 5 | Glass exit certification lacked explicit upper-radius bound check | `certify_glass_exits` and `intersect_glass_exit` assumed `ball_surface_radius(slot, 2) <= radius`. | Added compile-time `static_assert(verify_ball_surface_radii_bounded())` in `ball_bvh.h`, guarded `gr > eps && gr <= radius + 1e-6f` in `certify_glass_exits`, and bounded `intersect_glass_exit` by `max_chord = 2.f * gr`. | `ball_bvh.h`, `scene.h` |

---

## 3. H100 Silicon-Proven Optimizations Kept

1. **Online Local-Light PCA Repair & Dual-Channel Residual Gate (`pca_tile.h`, `pca_tile_cuda.cuh`, `render.cu`)**:
   - **Root cause of Wave-16 PCA slowdown (`-1.56 ms` loss on S2)**: On `main @ d46ba4d`, PCA accepted only **`1 / 219` tiles (`0.46%`)**, wasting `6.23 ms` in Pass-3 fallback due to (a) Bug #1 zeroing all 12 EdgeLamp training rows, (b) 1-of-4 random EdgeLamp sampling noise on the 56 anchors, and (c) 4-spp Monte Carlo indirect variance rejecting clean Felt tiles under the single strict residual gate.
   - **Fix**: Combined Bug #1 (`kCacheSchemaVersion = 3u`), deterministic all-4-LED anchor evaluation (`ACG_PCA_ANCHOR_EDGE_ALL=1` default under `phys_edge_lights_enabled`), and the **Dual-Channel PCA Residual Gate** (`ACG_PCA_TOT_TH=0.20f` default under `phys_edge_lights_enabled`): when `dual_rhs` and the direct channel is informative (`b2_dir > min_b2`), enforce BOTH strict `rel_dir <= threshold` AND relaxed `rel_tot <= max(total_threshold, threshold)` (dark shadowed tiles with `b2_dir <= min_b2` keep strict `threshold`; `threshold == 0` preserves unscaled error reporting; exact CPU/GPU parity).
   - **Result**: Tile acceptance on S2 720p jumped **`0.46% -> 75.34%`** (`165 / 219`, `81.74%` at 1080p, `95.95%` on S1, `73.06%` on S3), collapsing `pca_fb_ms` from `6.23 ms -> 1.83 ms`, flipping PCA from a **`1.56 ms` slowdown** into a **`-1.81 ms` net speedup at 720p (`-4.52 ms` at 1080p!) AND `+0.23 dB` higher PSNR** (Felt RMSE `0.01528 -> 0.01449`).
   - Added `alignas(16)` + `ACG_GRID_CONSTANT` + `static_assert(is_trivially_copyable_v && sizeof <= 4096)` to `GpuClassifyParams` and `GpuSolveParams` (0 stack, 0 spills).
2. **Zero-Copy 3-Slot POSIX SHM `--live-pipe` Transport (`render.cu`, `live_server.py`, `scripts/run_live_pt.sh`)**:
   - `LiveShmRing` (`render.cu`): Attaches to consumer-created POSIX SHM (`shm_open`, `fstat`, strict Linux `posix_fallocate` check to prevent `SIGBUS` -> clean `'ACGR'` pipe fallback on any failure, `mmap`, `cudaHostRegister`), DMAs GPU RGB8 straight into slot `frame_id % slots` when `direct_cuda_to_shm`, and writes a 40-byte `'ACGS'` header (`<IIIIQfffI`) strictly after `cudaStreamSynchronize(0)`.
   - `_ShmRing` & `PathTraceWorker` (`live_server.py`): 3-slot refcounted zero-copy ring with Linux `os.posix_fallocate`, generalized `2 * slots - 1` wraparound-safe `next_free_frame_id` with cancellation and out-of-lock `on_wait` deferred release reclamation, strict `shm_slot == frame_id % slots` + exclusive `_slot_refs[slot] == 0` validation, eager POSIX unlink on `close()` with deferred `shm.close()` until active views release, and atomic single-slot `_pending_raw` under `_frame_cond` (deleting `queue.Queue` + `None` sentinel races).
   - **Result**: Eliminated host pipe copy stall: read latency dropped **`1.24 ms -> 0.01 ms`** at 720p (`-1.21 ms` wall time on S2, `-1.17 ms` / `+18.1 FPS` on S1) and **`2.66 ms -> 0.01 ms`** at 1080p (`-2.65 ms` wall time!).
3. **Compile-Time Certified 2-Comparison Floor LED Umbra & Felt->Lamp Inner-Cavity Early-Out (`scene.h`)**:
   - `certify_floor_led_umbra_rect(1.60f, 1.10f)` proves at compile time (projective convexity across all 8×8×4 = 256 corner pairs with `1e-4` slab inset and explicit vertical separation `b.a.y > sb.b.y > y_hi`) that every point in `[-1.60, 1.60] x [room_min_y, -0.5] x [-1.10, 1.10]` is 100% occluded from all 4 EdgeLamps by the solid table slab (0 leaks, outside rail untouched). Uses 1 existing padding bit `PathControl::floor_led_umbra:1` (`sizeof(PathControl) == 8` unchanged). Saves `-0.07..-0.20 ms` with `0.000 dB` Floor drift.
   - `visibility_to_area_light` skips `any_hit_edge_lamps` when both endpoints lie inside the compile-time certified `cavity_disjoint()` inner prism `|x| < rail_x - edge_lamp_r - 8*eps && |z| < rail_z - edge_lamp_r - 8*eps`.
4. **Safe Wide-Interval FP32 `soft_cosine_integral` (`soft_intervals.h`)**:
   - Enabled on CUDA unless `ACG_SOFT_FP64_STRICT` (`!defined(ACG_SOFT_FP64_STRICT) && (defined(__CUDA_ARCH__) || defined(ACG_SOFT_FP32_WIDE))`), guarded by `fabs(w) > 0.05 && (s2 + ab) > 0.05 * s2 && ab <= s2 && s2f > 1e-30f` (preventing opposite-sign denominator loss and same-sign rational/angular cancellation). Saves ~`-0.24 ms` with 0 register/spill increase.
5. **Locked Moving-Glass Reprojection (`live_server.py`)**:
   - Locked `PT_COMMON_ENV['ACG_SVGF_BALL_REPROJ'] = '6'`, reducing moving glass RMSE `0.06398 -> 0.06302` (`core 0.07477 -> 0.07404`) at `0.00 ms` cost.

---

## 4. Falsified Ideas Subtracted After Wave-17 v1 H100 Silicon Ablation

Every candidate below was prototyped, measured on H100 `i5` (`w17_bench_results.json`), proved negative-ROI or budget-breaking, and **completely removed** (`svgf_cuda.cuh` and `indirect_cv.h` have 0-line diff vs `main @ d46ba4d`):

| Falsified Candidate | Measured H100 Outcome | Action Taken |
| --- | --- | --- |
| `-DACG_GLASS_EXIT` | Only `-0.04 ms` while blowing `P2_Glass` spills `26/28 -> 50/60 B [FAIL]` and `C0_Raw` `674 -> 1070 B [FAIL]`. | Subtracted; kept compile-time optional. |
| GPU `IndirectCvTable` (`gpu_eval_d1_room_cv_cold`) | `+1.5 ms` slower, lower PSNR (`35.840` vs `35.885 dB`), `+96 B` stack bloat. | Deleted completely. |
| `ACG_CYL_CV=1` (analytic cylinder diffuse CV) | `+2.6 ms` slower on H100 with stack bloat despite `+0.12 dB` Rail gain. | Deleted completely. |
| `ACG_PASS1_COMPACT=1\|2` | `+4.0..6.0 ms` slower (`30.37 ms`) and `28/24 B` spills; CTA telemetry proved 63% of CTAs are already `97..128` full and 26% empty (only 10% partial), while compaction broke 2D warp coherence. | Deleted completely (and stripped diagnostic `ACG_PASS1_STATS` in v2). |
| Inline 32-test `floor_edge_lamp_umbra_mask(org)` | `+0.95 ms` slower due to 32 inline segment tests per Floor ray. | Replaced with 2-comparison compile-time certified umbra rect. |
| `ACG_PCA_ANCHOR_NO_HOT=1` | `+4.0 ms` slower (`30.09 ms`). | Deleted completely. |
| `ball_reproj=7` (Newton refractive MV + 3×3 bilateral) | Worse moving glass RMSE than `ball_reproj=6` (`0.06496` vs `0.06301`). | Deleted completely; locked `ball_reproj=6`. |

---

## 5. Final Locked H100 (`sm_90`) Silicon Benchmark & Leave-One-Out Ablation

Measured on `i5` H100 PCIe (`1755 MHz`), 65-frame canonical break (`Simulation(seed=42, mode='break_replay')`, steady-state median/p95 across frames 10..64, frame 60 scored against 256-spp unbiased PBR Final + Caustics GT `gt256_f60.ppm`; SAH BVH enabled in matrix matching Wave-16 H100 benchmark harness; `0` split overflows across every case):

### 5.1 1280×720 S2 PBR Final (4 Glass Balls + 4 Physical LED Rails + Caustics + SVGF)

| Case | Wall Med (ms) | FPS | p95 (ms) | C++ (ms) | Pipe Rd (ms) | PSNR (dB) | Felt RMSE | Glass RMSE (Core) | PCA FB (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `00_Base_d46_Bal_PCA1_Pipe` (`main`) | 25.67 | 39.0 | 29.01 | 24.37 | 1.24 | 35.892 | 0.01526 | 0.06398 (0.07477) | 6.226 |
| `01_Base_d46_Bal_PCA0_Pipe` (`main`) | 24.11 | 41.5 | 26.94 | 22.91 | 1.17 | 35.885 | 0.01529 | 0.06398 (0.07477) | — |
| `02_W17v2_Bal_PCA0_SHM` | 22.52 | 44.4 | 25.47 | 22.46 | 0.01 | 35.890 | 0.01528 | 0.06302 (0.07404) | — |
| **`03_W17v2_Bal_PCA1_SHM` (Locked)** | **20.71** | **48.3** | **22.73** | **20.65** | **0.01** | **36.120** | **0.01449** | **0.06302 (0.07404)** | **1.827** |
| `04_W17v2_Bal_PCA1_tot25_SHM` | 20.48 | 48.8 | 22.44 | 20.42 | 0.01 | 36.131 | 0.01446 | 0.06302 (0.07404) | 1.667 |
| `05_W17v2_Bal_PCA1_gs3_SHM` | 21.18 | 47.2 | 23.17 | 21.12 | 0.01 | 36.126 | 0.01449 | 0.06224 (0.07215) | 2.094 |
| `06_W17v2_Bal_PCA1_NoUmbra_LOO` | 20.78 | 48.1 | 22.78 | 20.67 | 0.01 | 36.122 | 0.01449 | 0.06305 (0.07408) | 2.088 |
| `07_W17v2_Bal_PCA1_Pipe_LOO` | 21.92 | 45.6 | 23.85 | 20.70 | 1.17 | 36.120 | 0.01449 | 0.06302 (0.07404) | 1.935 |
| `08_W17v2_Bal_PCA1_NoEdgeAll` | 22.12 | 45.2 | 24.12 | 22.06 | 0.01 | 35.917 | 0.01519 | 0.06302 (0.07404) | 3.425 |
| `09_W17v2_Bal_PCA1_LegacyTh065` | 23.28 | 43.0 | 26.43 | 23.22 | 0.01 | 36.034 | 0.01479 | 0.06302 (0.07404) | 5.186 |
| **`10_W17v2_Fast_1spp_PCA1_SHM`** | **16.59** | **60.3** | **17.65** | **16.54** | **0.01** | **35.516** | **0.01533** | **0.06305 (0.07404)** | **1.356** |
| `11_W17v2_Fast_1spp_PCA0_SHM` | 17.58 | 56.9 | 19.06 | 17.53 | 0.01 | 35.306 | 0.01612 | 0.06305 (0.07404) | — |
| **`12_W17v2_HQ_2spp_PCA1_SHM`** | **26.90** | **37.2** | **28.45** | **26.84** | **0.01** | **36.400** | **0.01393** | **0.06046 (0.06724)** | **2.152** |

### 5.2 1080p & Multi-Scene (S1 Canonical / S2 PBR Final / S3 Glow)

| Case | Wall Med (ms) | FPS | p95 (ms) | C++ (ms) | Pipe Rd (ms) | Gap (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`13_1080p_S2_Bal_PCA1_SHM`** | **28.90** | **34.6** | **44.18** | **28.84** | **0.01** | **0.06** |
| `14_1080p_S2_Bal_PCA1_Pipe` | 31.55 | 31.7 | 46.79 | 28.87 | 2.66 | 2.68 |
| `15_1080p_S2_Bal_PCA0_SHM` | 33.42 | 29.9 | 47.87 | 33.36 | 0.01 | 0.06 |
| **`16_720p_S1_Canon_PCA1_SHM`** | **7.49** | **133.6** | **8.19** | **7.46** | **0.01** | **0.03** |
| `17_720p_S1_Canon_PCA1_Pipe` | 8.66 | 115.5 | 9.26 | 7.47 | 1.13 | 1.19 |
| **`18_720p_S3_Glow_PCA1_SHM`** | **18.74** | **53.3** | **26.53** | **18.69** | **0.01** | **0.05** |

*(Additional `ACG_BVH=scan` parity run across S1/S2/S3 in `w17v2_final_results.json` also confirmed `glass_overflow=0, hot_overflow=0` on every case and positive PCA1 speedup on all three scenes: S1 `8.26 -> 8.01 ms`, S2 `25.1 -> 23.08 ms`, S3 `31.99 -> 29.27 ms`.)*

---

## 6. Compiler Register & Spill Budget Gate (`51/51 [OK]`)

Verified via `scripts/check_ptxas_budget.py` on final locked `S1`, `S2`, and `S3` builds (`nvcc 12.8.93`, `-arch=sm_90`):

| Kernel | S1 (`reg \| stk \| spill`) | S2 (`reg \| stk \| spill`) | S3 (`reg \| stk \| spill`) | Budget Cap | Status |
| --- | --- | --- | --- | --- | :---: |
| `Pass1` | `255 \| 1040B \| 12/16` | `255 \| 1088B \| 12/28` | `255 \| 1104B \| 32/40` | `255r \| 1152B \| 64/80` | **OK** |
| `Pass1_PCA` | `255 \| 1040B \| 4/4` | `255 \| 1088B \| 12/28` | `255 \| 1104B \| 32/40` | `255r \| 1152B \| 64/80` | **OK** |
| `P2_Glass` | `255 \| 1072B \| 18/20` | `255 \| 1136B \| 26/28` | `255 \| 1168B \| 48/64` | `255r \| 1216B \| 48/64` | **OK** |
| `P2_Hot` | `254 \| 1024B \| 0/0` | `255 \| 1072B \| 0/0` | `252 \| 1072B \| 0/0` | `255r \| 1152B \| 8/8` | **OK** |
| `PcaFb` | `255 \| 1072B \| 48/48` | `255 \| 1104B \| 24/24` | `255 \| 1104B \| 44/36` | `255r \| 1152B \| 80/80` | **OK** |
| `C0_Raw` | `168 \| 1712B \| 574/464` | `168 \| 1776B \| 678/456` | `168 \| 1792B \| 682/524` | `168r \| 1920B \| 720/544` | **OK** |
| `Pilot` | `168 \| 1504B \| 180/160` | `168 \| 1568B \| 240/208` | `168 \| 1600B \| 228/148` | `168r \| 1664B \| 320/320` | **OK** |
| `PcaCls` | `28 \| 0B \| 0/0` | `28 \| 0B \| 0/0` | `28 \| 0B \| 0/0` | `48r \| 0B \| 0/0` | **OK** |
| `PcaSolve` | `88 \| 0B \| 0/0` | `88 \| 0B \| 0/0` | `88 \| 0B \| 0/0` | `96r \| 0B \| 0/0` | **OK** |
| 8 Auxiliary Kernels (`CoreDir`, `Disocc`, `PenUpd`, `BallTile`, `Caustic*`) | All 0 spill | All 0 spill | All 0 spill | Within cap | **OK** |

---

## 7. Verification Scope & Tri-Model Consultation Receipt

### Verification Executed
- **H100 `sm_90` 3-scene compile + `ptxas` gate**: `51/51 [OK]` (`rc=0`).
- **H100 Live Integration Test (`ACG_LIVE_PT_BIN=S2`)**: `python3 -W error -m unittest -v test_live_physics.py` -> **`49/49 OK (0 skipped)`** in `17.778 s`.
- **macOS Local Python Test**: `python3 -W error -m unittest -v test_live_physics.py` -> `49 tests, 48 passed, 1 skipped (no local CUDA bin)`, plus negative mutation verification proving 3-slot exhaustion test fails when `on_wait` is disabled.
- **macOS Local C++ ASan + UBSan + `ACG_CUDA_EMU`**: `check_soft_intervals.cpp` (`W17-1..W17-4` + all Wave-1..16 regressions) passed on both `-DACG_PBR_FINAL=1 -DACG_SOFT_FP32_WIDE` and `-DACG_SCENE_LHF=0`, plus `-O2` check with `-DACG_SOFT_FP32_WIDE -DACG_SOFT_FP64_STRICT`.
- **9-Config `-Wall -Wextra -fsyntax-only` + `bash -n scripts/run_live_pt.sh` + `git diff --check`**: All green; zero `DEBUG-` markers.

### Tri-Model Consultation Receipt Table

| Perspective | Channel & Model | Scope | Initial Finding Summary | Final Verdict |
| --- | --- | --- | --- | --- |
| **GPT (Defense / Boundary)** | MCP `pal-gpt` / `gpt-6.3-astra` (`thinking_mode=max`) | CUDA/C++/Shell PR diff + `51/51 ptxas` | Flagged 2 P1s (`soft_intervals.h` `ab <= s2` cancellation guard, `scene.h` `origin.y >= room_min_y` bound) + 4 P2s (`threshold > 0` scaling, strict Linux `posix_fallocate`, `overflow_from_split` phase guard, `ACG_SOFT_FP64_STRICT` macro precedence). All 6 fixed & verified in Round 2. | **APPROVE** |
| **GPT (Defense / Boundary)** | MCP `pal-gpt` / `gpt-6.3-astra` (`thinking_mode=max`) | Python SHM ring & lifecycle (`live_server.py`, `test_live_physics.py`) | Flagged P1.1–P1.4 (in-range wrong SHM slot, queue shutdown race, Linux `posix_fallocate`, overlapping-client encoder recovery) + P2.1–P2.8 (cancellation, `2*slots-1` wraparound, `on_wait` deferred release progress, eager unlink, deterministic `slot_wait` spy). All fixed & verified through Round 5. | **APPROVE** |
| **Claude (Design / Subtraction)** | MCP `agy-experts` / `claude-opus-5-5-high` | Architecture, SWE subtraction & math proofs | Flagged dual-channel dark-tile & `tot < th` clamping, umbra certifier `y_lo = room_min_y` + `fp_margin` + `b.a.y > sb.b.y`, `cavity_disjoint()` `static_assert`, and stripping `ACG_PASS1_STATS`. All applied & re-verified on H100. | **APPROVE_WITH_NITS** (all P1/key P2 closed) |
| **Gemini (Adjudicator & Sole Writer)** | Main session (`gemini-4-neon`) | Full implementation, H100 silicon ablation & integration | Executed 20-agent initial audit, 25-case v1 ablation + 19-case v2 locked matrix, subtracted 7 falsified features, closed all tri-model P1/P2 findings. | **APPROVED & MERGED** |
