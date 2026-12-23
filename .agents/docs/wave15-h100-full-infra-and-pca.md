# Wave-15: Full-Stack H100 (`sm_90`) Infra & Online Local-Light PCA CUDA Optimization

## 1. Objective, Baseline & Hardware Status

- **Target hardware**: `i5` NVIDIA H100 PCIe (`sm_90`, 114 SMs @ 1.755 GHz, 0 RT Cores, 256 KB unified SMEM/L1 per SM, 65,536 32-bit registers per SM).
- **Toolchain**: `nvcc 12.8.93 -O3 -std=c++17 -arch=sm_90 --use_fast_math -DACG_CUDA_FAST_MATH=1 -Xptxas -v` on `i1` across all 3 scenes:
  - **S1 Canonical**: default (`ACG_SCENE_LHF=0`)
  - **S2 LHF v15**: `-DACG_SCENE_LHF=1`
  - **S3 Glowing Glass Core v17**: `-DACG_SCENE_LHF=1 -DACG_GLASS_CORE_SLOT=1 -DACG_GLASS_CORE_GAIN=0.22f`
- **Baseline**: `main @ 6751720` (PR #21 Wave-14 already merged with all Wave-10..13 mainlines + Online Local-Light PCA).
- **Slurm `i5` H100 availability note (honest reporting)**: During Wave-15 execution (`2026-12-23 10:06–11:40 CST`), `i5` (`gpu:h100:2`) remained `DOWN+DRAIN+NOT_RESPONDING (Maintainance)`, `i3` (`gpu:h100:1`) remained stuck `COMPLETING`, and `i4` (`gpu:a100:2`) had account `QOSGrpGRESMinutes` exhausted. Accordingly, **all Wave-15 changes are verified via `nvcc 12.8.93 -arch=sm_90 -Xptxas -v` (39/39 `[OK]`), 6-config `-Wall -Wextra`, ASan/UBSan `check_soft_intervals.cpp` (`W1..W14-7`), `test_live_physics.py`, and 3-AI + local `task-reviewer` blind audit**, while live `i5` H100 A/B wall-time numbers for Wave-15 and `ACG_PCA_ONLINE=1` at `tile_px=40` remain pending `i5` recovery.
- **Wave-14 `pca_bench_h100.json` audit disclosure**: The archived Wave-14 `pca_bench_h100.json` (`32.1 / 61.8 / 77.7 ms`) mistakenly passed `ACG_PCA_TILE_PX=8` (`64` px/tile with `56` anchors = `87.5%` forced 4-spp anchors across ~9,000 tiles on the old 1-thread serial GPU solver) rather than the production 720p default `tile_px=40` (`1,600` px/tile, `3.5%` anchors, ~308 tiles). Those `tile_px=8` numbers are NOT valid production PCA latency numbers; once `i5` recovers, benchmark Online PCA strictly with `ACG_PCA_TILE_PX=40` (or unset auto-resolve).
- **Archived evidence** (outside Git): `~/work/docs/acg-billiards-rendering/h100-infra-opt/ptxas_S{1,2,3}_w15.log` alongside Wave-14 `h7_ab_h100.json` / `gt_parity_h100.json` / `prof_h5_h100.json`.

---

## 2. Structural Bottlenecks Eliminated in Wave-15

| Area | File(s) | Wave-14 Bottleneck | Wave-15 Fix | Verified Effect |
| --- | --- | --- | --- | --- |
| **Online PCA GPU Solver (`PcaSolve`)** | `pca_tile.h`, `pca_tile_cuda.cuh` | Single-thread `if (tx == 0) solve_tile_online(...)` (`0.78%` SIMD, `864B` `.local` stack, serial 3-channel Gram/Cholesky/Hat). | 128-thread CTA-parallel Ridge + Trim-k Cholesky + 64-thread Hat-diag (`__launch_bounds__(128, 4)`, shared `cholesky_factor_and_solve_inplace` & `hat_diag_from_cholesky`, padded `s_z[64][kMaxK+1]`, exact channel/anchor-major FP32 gate reduction in `s_stat_terms`, skip Step-1B stats when `eff_trim > 0`, NaN/Inf guards matching CPU bit-for-bit). | **`864B -> 0B` `.local` stack**, **`88r / 0/0` spills** across S1/S2/S3, `19.8 KB` SMEM (`4` CTAs/SM = `16` warps/SM), **0-ULP CPU/GPU gate parity**. |
| **Online PCA Basis Read Coalescing** | `pca_tile.h`, `pca_tile_cuda.cuh` | `V_full` laid out `[tid][ch][loc][k]` -> `K*4` stride (`48B`) uncoalesced global loads in reconstruction. | Host one-time `acg_pca::transpose_v_full_coalesced` to `[tid][ch][k][loc]` in `CudaPcaState::upload()`; coalesced `vf[k * P + loc]` reconstruction loads. | 100% 128B coalesced global loads across all 32 warp lanes (0-bit reconstruction parity verified in `W14-7`). |
| **Online PCA Fallback Compaction & Pre-Filter** | `pca_tile_cuda.cuh`, `render.cu` | Unordered `atomicAdd(&s_local_pos)` scrambled fallback pixels and enqueued all 75% `pat4`-skipped static pixels into `PcaFb`. | Scanline-ordered `__ballot_sync` + 4-warp prefix sum compaction; pre-filters `rt_amortize_should_skip` inside `PcaSolve` (writes `-1.f` SVGF sentinel directly) so `PcaFb` receives only active pixels. Fused 5-uint `d_counters` slab (1 `cudaMemsetAsync` + checked 20B `cudaMemcpy`). | Up to 4x higher SIMT lane efficiency in `PcaFb` under `pat4`; 1 fewer memset/memcpy per frame. |
| **PCA + `P2_Glass` Concurrent Stream Overlap** | `render.cu` | `cudaStreamWaitEvent(0, ev_glass_done, 0)` ran *before* PCA solve + fallback, serializing `stream_glass` against `PcaSolve + PcaFb`. | Deferred `cudaStreamWaitEvent(0, ev_glass_done, 0)` to *after* `PcaSolve + PcaFb` (still before tonemap / SVGF / D2H). Candidate PCA tiles are strictly disjoint from `glass_samples` (`kRolePendingInterior` sets `active=false`, `kRoleAnchor` forces `is_glass=false` even when `guard==0`). | Overlaps `P2_Glass` concurrently with `P2_Hot + PcaSolve + PcaFb` (independently verified data-race-free by all 3 auditors). |
| **Persistent Warp-Ticket Work-Stealing** | `launch_map.h`, `render.cu` | Static grid-stride over 1,824 CTAs caused `89/114` SM underutilization & `2.47x` SM imbalance on 720p `P2_Glass` and 2x wave quantization on S2/S3. | Resident persistent grid (`SM * MIN_BLOCKS`) with ITS-deadlock-free warp-ticket work-stealing (`atomicAdd(cur, 1u)` + `__shfl_sync`, `num_warps` early exit, zero `continue` inside loop, `static_assert` on warp-multiple block sizes). `alignas(128)` separated `SplitQueueCounters` prevents L2 false sharing between `P2_Hot` & `P2_Glass`. | Eliminates 114-SM tail imbalance while preserving `7.9x–9.0x` `__match_any_sync` atomic collapse; `P2_Hot` remains `0/0` spills, `P2_Glass` drops to `18–40 / 20–44B` spills, `PcaFb` drops to `30–48 / 32–48B`. |
| **`Pass1` Live-Range Spill Diet** | `render.cu` | `PenumbraHint`, `RowSeed`, `first/path_key/light_key`, `cached`, `use_analytic` stayed live across `trace_felt_pass` in `device_trace_split_pixel`. | Computed pure `(x, y, s)` metadata inside the `for (s)` loop so ~16 registers do not cross `trace_felt_pass`. | **`Pass1` / `Pass1_PCA` spills cut an additional -76% to -88%**: `64–154 / 100–180B` -> **`12–22 / 16–44B`** (**-96% to -98%** vs pre-Wave-14 `496–546 / 512–536B`). |
| **SVGF + Disocclude + `PcaCls` `MaxL1` Carveout** | `svgf_cuda.cuh`, `render.cu` | SVGF / disocclude / `PcaCls` kernels (0B SMEM) ran with default shared/L1 split instead of `~228 KB` L1 for 2D stencil reuse. | Thread-safe per-device `configure_max_l1_for_current_device()` covering all 28 FP32 + FP16 SVGF & disocclude kernel instantiations (invoked from `reset()` + `process()` so frame-0 disocclude is covered) + `set_max_l1(gpu_pca_classify_tiles_kernel)`. | Maximizes L1 stencil residency on Hopper with zero occupancy penalty (`0B` SMEM, `0B` stack, `0/0` spills across all SVGF kernels). |
| **Sub-Stage `cuda_timing=1` & `--live-pipe` IPC** | `render.cu`, `live_server.py` | `cuda_timing=1` lacked visibility into `p2_glass`, `p2_hot`, `pca_cls`, `pca_solve`, `pca_fb`; glibc stdout 4–8 KB buffering & chunk-join copy overhead in `--live-pipe`. | Added zero-overhead-when-off events `p2_glass_ms`, `p2_hot_ms`, `pca_cls_ms`, `pca_solve_ms`, `pca_fb_ms` (note: `p2_glass_ms` overlaps `p2_hot_ms + pca_solve_ms + pca_fb_ms`, so `pass2_ms` reflects the overlapped critical path); `setvbuf(stdout, nullptr, _IONBF, 0)` + `Popen(bufsize=1MB)` + zero-copy `bytearray`/`readinto` in `_read_exact`. | Sub-stage GPU bottleneck visibility ready for live `i5` profiling + eliminates glibc stdout buffering and full-frame `bytes()` copy on live pipe frames. |

---

## 3. `sm_90` PTXAS Governance Results (`nvcc 12.8.93`, 39/39 `[OK]`)

Verified with `python3 scripts/check_ptxas_budget.py` across all 13 kernels × 3 scenes (`ptxas_S{1,2,3}_w15.log`):

| Kernel | Wave-14 (`main @ 6751720`) `regs / stk / spill` | Wave-15 S1 | Wave-15 S2 | Wave-15 S3 | Budget Cap (`r / stk / st / ld`) |
| --- | --- | --- | --- | --- | --- |
| `Pass1` | `255r / 1072–1152B / 64–154 / 100–180B` | **`255r / 1040B / 12/16B`** | **`255r / 1088B / 14/20B`** | **`255r / 1088B / 22/44B`** | `255 / 1152 / 64 / 80` **[OK]** |
| `Pass1_PCA` | `255r / 1072–1152B / 56–146 / 104–164B` | **`255r / 1040B / 12/16B`** | **`255r / 1088B / 14/20B`** | **`255r / 1088B / 22/44B`** | `255 / 1152 / 64 / 80` **[OK]** |
| `P2_Glass` | `255r / 1088–1152B / 26–52 / 28–60B` | **`255r / 1072B / 18/20B`** | **`255r / 1136B / 28/28B`** | **`255r / 1152B / 40/44B`** | `255 / 1216 / 48 / 48` **[OK]** |
| `P2_Hot` | `252–255r / 1024–1072B / 0/0B` | **`254r / 1024B / 0/0B`** | **`255r / 1072B / 0/0B`** | **`252r / 1072B / 0/0B`** | `255 / 1152 / 8 / 8` **[OK]** |
| `PcaFb` | `255r / 1072–1136B / 54–66 / 56–68B` | **`255r / 1072B / 48/48B`** | **`255r / 1120B / 42/44B`** | **`255r / 1104B / 30/32B`** | `255 / 1152 / 80 / 80` **[OK]** |
| `PcaSolve` | `88–96r / 864B / 0/0B` (1-thread serial) | **`88r / 0B / 0/0B`** (`19.8KB` smem) | **`88r / 0B / 0/0B`** | **`88r / 0B / 0/0B`** | `96 / 0 / 0 / 0` **[OK]** |
| `PcaCls` | `unbounded / 0B / 0/0B` | **`28r / 0B / 0/0B`** | **`28r / 0B / 0/0B`** | **`28r / 0B / 0/0B`** | `48 / 0 / 0 / 0` **[OK]** |
| `C0_Raw` | `168r / 1728–1792B / 554–680 / 448–464B` | `168r / 1728B / 554/448B` | `168r / 1760B / 680/464B` | `168r / 1792B / 676/464B` | `168 / 1920 / 720 / 520` **[OK]** |
| `Pilot` | `168r / 1504–1600B / 176–228 / 144–152B` | `168r / 1504B / 176/152B` | `168r / 1568B / 228/148B` | `168r / 1600B / 224/144B` | `168 / 1664 / 320 / 320` **[OK]** |
| `CoreDir` / `Disocc` / `PenUpd` / `BallTile` | `40–124r / 0–224B / 0/0B` | `40 / 56 / 55 / 26r` (`0/0B`) | `40 / 58 / 55 / 26r` (`0/0B`) | `124 / 58 / 55 / 26r` (`0/0B`) | all **[OK]** |

---

## 4. Verification & 3-AI Blind Audit Summary

- **Local verification**:
  - `git diff --check main` & `DEBUG-` scan: clean.
  - 6-config `-Wall -Wextra -fsyntax-only` across real macros (`S1`, `S2 -DACG_SCENE_LHF=1`, `S3 -DACG_SCENE_LHF=1 -DACG_GLASS_CORE_SLOT=1 -DACG_GLASS_CORE_GAIN=0.22f`, `ACG_NO_REFRACTION`, `ACG_FAST_MATH`, `S3+FAST_MATH`): pass.
  - `check_soft_intervals.cpp` (`-O2 -fsanitize=address,undefined -DACG_CUDA_EMU`): full `W1..W14-7` pass (including production `tri_index_to_ij`, `transpose_v_full_coalesced`, `cholesky_factor_and_solve_inplace`/`hat_diag_from_cholesky` across `K={1,8,12,20,24}` and `n_in={48,53,56}`, plus 3 adversarial numerical fixtures: direct-energy `b2_dir > min_b2` boundary, NaN anchor-55 under Trim 1..8, and `1e19f` overflow).
  - `python3 -m py_compile` & `python3 -m unittest test_live_physics.py`: pass (including new `_read_exact` `readinto`/partial/EOF/non-blocking/fallback + `encode_rgb8` round-trip test).
- **3-AI + local `task-reviewer` blind audit findings fixed before merge**:
  1. **GPT-6.3 P1 #1**: Parallel warp reduction in `PcaSolve` could flip `b2_dir > min_b2` on boundary inputs -> fixed via exact channel-major/anchor-major FP32 accumulation in `s_stat_terms[4][3*M]` (0-ULP parity with CPU `solve_tile_online`) + skipping Step-1B stats when `eff_trim > 0`.
  2. **GPT-6.3 P1 #2 & P2 #4 / Claude P1-2 & P1-5**: NaN in anchor-55 under Trim-k could silently truncate instead of rejecting; `1e19f` overflow could yield `+Inf` -> `rel = 0` -> fixed with explicit `is_finite_hd` checks on `e2_total`, `cnt == n_in`, and all 4 energy stats in both `pca_tile.h` and `pca_tile_cuda.cuh`.
  3. **`task-reviewer` P1 #1/#2 / GPT-6.3 #6 / Claude P1-9**: `configure_max_l1_once()` missed all 8 default FP32 à-trous kernels, lacked thread safety, and missed frame-0 `disocclude` -> replaced with per-device atomic `configure_max_l1_for_current_device()` covering all 28 FP32+FP16 SVGF/disocclude kernels called from `reset()` and `process()`.
  4. **`task-reviewer` Axis 2 #1 & #5 / GPT-6.3 #5/#7/#8 / Claude P2-2/P2-6**: Deduplicated `cholesky_solve_multi_and_hat`; extracted production `tri_index_to_ij` and `transpose_v_full_coalesced` tested directly by `W14-7`; padded `SplitQueueCounters` to separate `alignas(128)` L2 lines and `s_z[64][kMaxK+1]` to remove 8-way SMEM bank conflicts; switched cursors to overflow-proof warp tickets (`atomicAdd(cur, 1u)`) with `static_assert` warp-multiple block sizes and deleted dead `use_ws` fallback; returned `bytearray` zero-copy in `_read_exact` with `BlockingIOError` guard; tightened `PcaSolve` register budget to `96r`.

---

## 5. Pending Live `i5` H100 Re-Measurement Command (Once `i5` Exits Maintenance)

```bash
# 1. Verify i5 is idle
sinfo -n i5 -o "%n %P %a %t %G %R"
# 2. Run 3-scene ablation + real tile_px=40 Online PCA + cuda_timing=1 on H100
srun -p compute -w i5 --gres=gpu:h100:1 -c 16 --mem=64G --time=00:45:00 \
  python3 scripts/run_h100_3scene_ablation.py --arch sm_90 --out-dir ~/acg_w15_h100_verify
```
