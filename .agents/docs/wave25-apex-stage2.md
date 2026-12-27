# Wave-25: Apex Hopper `sm_90` Wavefront Fusion, SoA KPCN2++, Overlap Scheduling & Glass Rim Quality

- **Branch**: `feat/wave25-apex-wavefront-ris` (base `main @ ff40de2`, PR #32)
- **Verified Content Digest (H100 `i5`)**: `a62bfa5cdc866f92` (`scene.h`, `render.cu`, `wavefront_cuda.cuh`, `svgf_cuda.cuh`, `svgf.h`, `kpcn_sm90.cuh`, `led_direct_cuda.cuh`, `caustic_cuda.cuh`, `live_server.py`, `scripts/check_ptxas_budget.py`)
- **Hardware & Build Conditions**:
- **GPU**: `1x NVIDIA H100 PCIe` (Hopper `sm_90`, 114 SMs, 350 W TDP, 0 RT Cores) on cluster node `i5`.
  - Idle telemetry: `345 / 1755 MHz`, `49.03 W`, `33 °C`.
  - Steady-state load telemetry (`BuiltIn_S42_balanced` / `Video240` / end): `1755 / 1755 MHz` (full boost, no throttling), `135.60–161.68 W`, `40–44 °C`.
- **CUDA Build Flags**: `nvcc -O3 -std=c++17 -arch=sm_90 --use_fast_math -Xptxas=-v -Xcompiler=-fopenmp,-O3 -DACG_CUDA_MIN_BLOCKS=2 -DACG_CUDA_FAST_MATH=1`
  - `S1` (Canonical): `-DACG_SCENE_LHF=0`
  - `S2` (Final PBR 4-Glass + 4-LED): `-DACG_SCENE_LHF=1`
  - `S3` (Core-Lit Glass + 4-LED): `-DACG_SCENE_LHF=1 -DACG_GLASS_CORE_GAIN=0.22f`
- **Reference GT Accounting**:
  - `S2 s42` PSNR/er is scored against the exact same `gt4096_s42_f60.ppm` (`4096-spp` unbiased MC) used in Wave-24, so Wave-24 vs Wave-25 `S2 s42` PSNRs are strictly apples-to-apples.
  - Held-out `S2 s77` and `S1` use freshly generated `2048-spp` unbiased references (`gt2048_s77_f60.ppm`, `gt2048_s1_f60.ppm`); cross-wave `S77` quality delta is measured directly on the same GT via `BuiltIn_S77_balanced` vs `IsoW24_S77_balanced`.

---

## 1. Key Stage-2A / 2B / 2C Changes

1. **Wavefront Kernel Specialization & Register Cuts ([wavefront_cuda.cuh](file:///Users/yyyyxh/study/acg-billiards-rendering/wavefront_cuda.cuh), [scene.h](file:///Users/yyyyxh/study/acg-billiards-rendering/scene.h))**:
   - Fused depth-0 ray generation and primary intersection into `wf_gen_isect_d0_kernel` (`WfGenIsD0`, `168r, 96B, 0/0`), eliminating a full global memory round-trip of primary rays.
   - Added dedicated `wf_shade_d0_fast_felt_kernel` (`WfFastFelt`, `(128,5)`, `80–84r, 104B, 0/0`) with `material_flat_felt` fast path, tightened `WfShEdge`/`WfShOvh` to `96r, 0/0` (down from `119–125r`), tightened `WfOpqBnc` to `114–128r, 0/0` (down from `154–158r`), and moved bounce intersection cold helpers to scalar arguments (`WfIsBnc`, `151r, 72B, 0/0`).
   - Added bounce 4-EdgeLamp Owen-Sobol QMC and inline edge-lamp Y/XZ cavity rejection.
   - Enabled Wavefront-native single-ball `depth == 2` deterministic glass internal-exit splitting under `glass_split == 3` (`WfGlass`, `96r, 0B, 0/0`): `has_glass_first` is cleared on `depth == 0` exterior reflection so a second glass ball never splits at `depth == 2`, bounding concurrent descendants strictly to `<= 4` per primary sample (`R0`, `T0->T1`, `T0->R1->T2`, `T0->R1->R2`). Legacy register-saturated `255r` megakernels (`scene.h` `trace_glass_reflection_branch`) remain at `depth <= 1` splitting to preserve `P2_Glass`/`Pilot`/`C0_Raw` `sm_90` budgets; both paths remain strictly unbiased.
2. **Dual-Stream Overlap & Host Prep Elimination ([render.cu](file:///Users/yyyyxh/study/acg-billiards-rendering/render.cu), [led_direct_cuda.cuh](file:///Users/yyyyxh/study/acg-billiards-rendering/led_direct_cuda.cuh), [caustic_cuda.cuh](file:///Users/yyyyxh/study/acg-billiards-rendering/caustic_cuda.cuh))**:
   - Split LED ownership pre-pass (`compute_led_owned_kernel`, `10–30r, 0/0`) and overlapped `eval_led_analytic_kernel<true>` (`89r, 40B, 0/0`) on `stream_glass`.
   - Deferred `ev_caustic_done` wait to right before bounce `depth = 1` inside `trace_frame_async`, hiding 7D Owen-Sobol QMC caustic tracing (`CausticTr`, `112–118r, 240B, 0/0`, with `segment_in_open_play_cavity` exit guard) + blur behind depth-0 primary shading.
   - Cached invariant `ball_mat_class` / `micro_scale` host tables across steady-state stage-2 frames (bypassed on `stage != 2 || live_reset_history`).
   - Guarded `h_pinned_balls`/`h_pinned_bvh` overwrites with `ev_pose_upload` and added explicit 64-bit resolution/SPP bounds checks.
3. **9-Plane SoA `sm_90` KPCN2++ & Zero-Regression Glass-Rim SVGF ([kpcn_sm90.cuh](file:///Users/yyyyxh/study/acg-billiards-rendering/kpcn_sm90.cuh), [svgf.h](file:///Users/yyyyxh/study/acg-billiards-rendering/svgf.h), [svgf_cuda.cuh](file:///Users/yyyyxh/study/acg-billiards-rendering/svgf_cuda.cuh))**:
   - Converted KPCN2 logit buffers to a 9-plane per-scale SoA layout (`Kpcn2Pred 93r`, `Kpcn2Apply 64r`, `0/0` spill), reducing `kpcn_ms` from `1.07 ms` to `0.85 ms` (`-20.6%`) and total `svgf_ms` from `1.35 ms` to `1.12 ms` (`-17.0%`) with 0-ULP bit-exact output.
   - Fused `led_owned` + `led_direct` merge via transient `flags[i] |= 0x20u` and skipped unused smooth-variance passes when KPCN2 is active (`SvgfDemod 30r`, `SvgfTemp 106–107r`, `0/0` spill, now gated in `scripts/check_ptxas_budget.py`).
   - Added shared `acg_svgf::is_adj_glass_ball` (1-px AA glass silhouette gets full `rt_glass_spp`; outer 2-px Felt halo capped at 32 spp), 1-px glass silhouette firefly guard (`ff_cap >= 28.0f`), stationary 1-px glass-silhouette temporal cap `gcap` (gated on `ball_rim_ff_guard != 0` and vetoed by adjacent moving/unknown opaque balls even when `ball_temporal == 0`), and moving-glass edge-aware bilinear reprojection (`max_tl - min_tl > 0.20f`).
4. **Built-in Preset Reinvestment ([live_server.py](file:///Users/yyyyxh/study/acg-billiards-rendering/live_server.py))**:
   - `fast`: `2 / 32 / 16` (`2.0x` glass SPP, `1.33x` ball SPP vs Wave-24 `2 / 16 / 12`)
   - `balanced` (default): `4 / 56 / 32` (`1.4x` glass SPP vs Wave-24 `4 / 40 / 32`)
   - `hq`: `8 / 160 / 48` (`2.5x` glass SPP vs Wave-24 `8 / 64 / 48`)

---

## 2. Gate 1: Strict `ptxas` Register & Spill Budget (`S1`, `S2`, `S3`)

All **141/141** kernel checks pass `scripts/check_ptxas_budget.py --strict-unbudgeted` (`ptxas_rc = 0`). Every Wavefront, SVGF, KPCN2, LED, Caustic, Neyman, WALR, and PCA kernel has **`0/0` register spill** across `S1`, `S2`, and `S3`:

| Kernel | Reg Cap | `S1` (regs / stk / spill) | `S2` (regs / stk / spill) | `S3` (regs / stk / spill) |
| --- | ---: | --- | --- | --- |
| `WfReset` / `WfPrep` / `WfClamp` | 32 | `6 / 10 / 15r, 0B, 0/0` | `6 / 10 / 15r, 0B, 0/0` | `6 / 10 / 15r, 0B, 0/0` |
| `WfGenIsD0` (fused) | 168 | `168r / 96B / 0/0` | `168r / 96B / 0/0` | `168r / 96B / 0/0` |
| `WfFastFelt` (new) | 128 | `80r / 104B / 0/0` | `80r / 104B / 0/0` | `84r / 104B / 0/0` |
| `WfGlass` | 128 | `96r / 0B / 0/0` | `96r / 0B / 0/0` | `96r / 0B / 0/0` |
| `WfShEdge` | 96 | `96r / 48B / 0/0` | `96r / 72B / 0/0` | `96r / 72B / 0/0` |
| `WfShOvh` | 96 | `96r / 72B / 0/0` | `96r / 72B / 0/0` | `96r / 72B / 0/0` |
| `WfIsBnc` | 168 | `151r / 72B / 0/0` | `151r / 72B / 0/0` | `151r / 72B / 0/0` |
| `WfFastD0` | 168 | `163r / 304B / 0/0` | `163r / 304B / 0/0` | `154r / 304B / 0/0` |
| `WfPenD0` | 168 | `146r / 488B / 0/0` | `148r / 488B / 0/0` | `146r / 488B / 0/0` |
| `WfOpqD0` | 168 | `162r / 512B / 0/0` | `154r / 512B / 0/0` | `152r / 512B / 0/0` |
| `WfOpqBnc` | 128 | `128r / 256B / 0/0` | `114r / 256B / 0/0` | `121r / 256B / 0/0` |
| `SvgfDemod` / `SvgfTemp` | 48 / 128 | `30r / 107r, 0B, 0/0` | `30r / 106r, 0B, 0/0` | `30r / 106r, 0B, 0/0` |
| `Kpcn2Pred` / `Kpcn2Apply` | 96 / 64 | `93r / 64r, 0B, 0/0` | `93r / 64r, 0B, 0/0` | `93r / 64r, 0B, 0/0` |
| `LedOwned` / `LedAnalyt` | 48 / 128 | `10r / 10r, 0B, 0/0` | `30r / 89r, 40B, 0/0` | `30r / 89r, 40B, 0/0` |
| `CausticTr` | 128 | `112r / 240B / 0/0` | `118r / 240B / 0/0` | `118r / 240B / 0/0` |

---

## 3. Raw Unbiasedness, Iso-SPP Speedup & Zero-Override Built-In Presets (`1280x720`, H100 `i5`)

### 3.1 Gate 2: Raw 64-spp Unbiased MC & Legacy Split Smoke (`S2 s42 f60` vs `gt4096`)

| Run | Wall (ms) | Kernel (ms) | Speedup vs W23 Mega / W24 WF | PSNR (dB) | Energy Ratio (`er`) | `ov` |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| *Wave-23 `Raw64_Mega_RR3` (ref)* | 2320.26 | 2050.14 | `1.00x` / — | 36.8646 | 0.996725 | 0 |
| *Wave-24 `Raw64_WF_RR3` (ref)* | 846.08 | 575.52 | `3.56x` / `1.00x` | 36.8677 | 0.996715 | 0 |
| **`Wave-25 Raw64_WF_RR3_S2`** | **952.94** *(incl. 1st-call init)* | **457.44** | **`4.48x` / `1.26x`** | **37.0617** (`+0.194 dB`) | **0.997275** | **0** |
| `LegacySplit_TimingSmoke` (`ACG_WAVEFRONT=0`, `CUDA_TIMING=1`) | 47.91 | 44.75 | PASS (`svgf=1.14`, `kpcn=0.85`) | — | — | 0 |

### 3.2 Gate 3A: Exact Iso-SPP Comparison vs Wave-24 (`S2 s42`, 61f, `f60` vs `gt4096`)

| Iso-SPP Config | Wave-24 FPS / Wall / Kern / SVGF | Wave-25 FPS / Wall / Kern / SVGF | Speedup (`FPS`) | Wave-24 -> Wave-25 PSNR | `ov` |
| --- | --- | --- | ---: | --- | ---: |
| `fast` (`2/16/12`) | `97.2 FPS` / `10.29` / `7.11` / `1.35 ms` | **`103.7 FPS`** / `9.64` / `6.50` / `1.12 ms` | **`+6.7%`** | `46.1229 -> 46.2456 dB` (**`+0.123 dB`**) | 0 |
| `balanced` (`4/40/32`) | `62.1 FPS` / `16.10` / `12.94` / `1.35 ms` | **`64.4 FPS`** / `15.52` / `12.09` / `1.13 ms` | **`+3.7%`** | `46.9902 -> 47.0823 dB` (**`+0.092 dB`**) | 0 |
| `hq` (`8/64/48`) | `33.7 FPS` / `29.68` / `26.43` / `1.33 ms` | **`39.7 FPS`** / `25.17` / `21.68` / `1.11 ms` | **`+17.9%`** | `47.2770 -> 47.4389 dB` (**`+0.162 dB`**) | 0 |

### 3.3 Gate 3B–3D & Gate 4: Zero-Override Built-In Presets & 240-Frame Steady-State Video

| Run (`1280x720`) | SPP (`base/gl/ball`) | Wall (ms) | p95 (ms) | **FPS** | GPU (ms) | Kern (ms) | SVGF / KPCN2 (ms) | **PSNR (dB)** | `Δ` vs W24 Built-In | `ov` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| `BuiltIn_S42_fast` | `2/32/16` (`2.0x` gl) | 10.84 | 11.41 | **92.2** | 9.40 | 7.71 | `1.13 / 0.85` | **46.5922** | **`+0.469 dB`** | 0 |
| **`BuiltIn_S42_balanced` (Default)** | **`4/56/32` (`1.4x` gl)** | **16.31** | **17.19** | **61.3** | **14.70** | **12.78** | **`1.12 / 0.85`** | **47.1958** | **`+0.206 dB`** | **0** |
| **`BuiltIn_S42_hq`** | **`8/160/48` (`2.5x` gl)** | **29.23** | **30.32** | **34.2** | **27.66** | **25.74** | **`1.11 / 0.84`** | **47.5553** | **`+0.278 dB` & `+0.5 FPS`** | **0** |
| `BuiltIn_S77_fast` (held-out) | `2/32/16` | 10.31 | 10.65 | **97.0** | 8.83 | 7.13 | `1.12 / 0.85` | 44.1563 | — | 0 |
| `BuiltIn_S77_balanced` (held-out) | `4/56/32` | 15.40 | 16.59 | **64.9** | 13.98 | 12.06 | `1.12 / 0.85` | **44.4905** | `+0.068 dB` vs IsoW24 (`44.4225`) | 0 |
| `BuiltIn_S77_hq` (held-out) | `8/160/48` | 28.79 | 30.07 | **34.7** | 27.19 | 25.28 | `1.11 / 0.84` | 44.7187 | — | 0 |
| `BuiltIn_S1_fast` | `2/32/16` | 6.58 | 6.95 | **152.0** | 5.17 | 3.47 | `1.12 / 0.85` | 51.3124 | `+7.1 FPS` (`+4.9%`) | 0 |
| `BuiltIn_S1_balanced` | `4/56/32` | 8.96 | 9.58 | **111.6** | 7.56 | 5.48 | `1.12 / 0.85` | 52.2094 | `+8.4 FPS` (`+8.1%`) | 0 |
| `BuiltIn_S1_hq` | `8/160/48` | 16.23 | 17.03 | **61.6** | 14.72 | 12.59 | `1.11 / 0.84` | 53.0594 | `+10.6 FPS` (`+20.8%`) | 0 |
| `BuiltIn_S3_balanced` (core-lit) | `4/56/32` | 19.39 | 20.87 | **51.6** | 17.62 | 15.70 | `1.12 / 0.85` | — | `1.4x` glass SPP + D2 split | 0 |
| **`Video240_S2_BuiltInBal` (240f)** | **`4/56/32`** | **16.01** | **17.29** | **62.5** | **14.47** | **12.55** | **`1.12 / 0.85`** | — | — | **0** |

*`WF_TIMING=1` breakdown on `BuiltIn_S42_balanced_wf` (`sum=12.39 ms` kernel GPU): `gen(fused)=0.92`, `glass0=0.03`, `fast0=1.09`, `pen0=0.16`, `opq0=1.74`, `sh0=0.50`, `b_isect=3.52`, `b_glass=0.20`, `b_opq=2.00`, `b_sh=1.94`, `clamp=0.03` ms.*

*ROI PSNR progression on `ACG_Wave25_Before_vs_After_Quality_Comparison.png` (Wave-24 Bal -> Wave-25 Bal -> Wave-25 HQ vs GT4096): Region A (Cluster & Glass #6) `38.67 -> 38.98 -> 39.37 dB`; Region B (Moving Glass & Bottom LED) `42.55 -> 43.29 -> 43.46 dB`; Region C (Glass #14 1-px AA Silhouette) `42.93 -> 43.49 -> 44.29 dB`.*

---

## 4. Verification Scope & Consultation Receipt Table

### 4.1 Verification Matrix
- **H100 `i5` (`digest=a62bfa5cdc866f92`)**:
  - Gate 1 (`check_ptxas_budget.py --strict-unbudgeted`, `S1`/`S2`/`S3`): **PASS** (`141/141 [OK]`, `0/0` spill on all Wavefront/SVGF/KPCN2/LED/Caustic/Neyman/PCA kernels).
  - Gate 2 (`Raw64_WF_RR3_S2` + `LegacySplit_TimingSmoke`): **PASS** (`ov=0`, `4.48x` vs W23 Mega, `LegacySplit` `rc=0`).
  - Gate 3A–3D (Iso-SPP + zero-override built-in `fast`/`balanced`/`hq` across `S2 s42`, `S2 s77`, `S1`, `S3`): **PASS** (`ov=0`).
  - Gate 4 (240f 720p `S2` steady-state break video): **PASS** (`62.5 FPS`, `16.01 ms`, `p95=17.29 ms`, `ov=0`; encoded H.264 CRF 16 MP4 + 6-frame contact strip visually inspected).
  - Gate 5 (`--live-pipe` `PathTraceWorker` 5-frame smoke test): **PASS** (`ok=True`, `frames=5`, `render_fps=77.42`, `err=None`).
- **macOS (`arm64`)**:
  - `git diff --check`, `DEBUG-` hygiene, CPU `-Wall -Wextra` builds (`S1` + `S2`), `check_soft_intervals.cpp` (`-DACG_CUDA_EMU`, `S1`, `S2`, and `S2 ASan+UBSan` covering `W1..W25-7`), and `unittest test_live_physics.py` (`50 tests`, `skipped=1`): **PASS**.

### 4.2 Consultation Receipt Table (Tri-Model Audit)

| Perspective | Channel & Model | Status | Key Confirmed Findings Actioned |
| --- | --- | --- | --- |
| **GPT (Defensive / Edge Cases)** | `pal-gpt` (`gpt-6.3-astra`, `thinking_mode="max"`, 4 slices) | **Complete** | Fixed `ev_split_mid`/`ev_glass_done` timing crash under legacy `ACG_WAVEFRONT=0 ACG_CUDA_TIMING=1`; fixed `adj_mov_opq` bypass when `ball_temporal == 0`; moved `last_done_` after `cudaMemsetAsync(d_prev_alb_, 0)`; restored `ACG_MAX_HITS`/`kClampEventIdx` `static_assert`s; added `ev_pose_upload` pinned-buffer guard and 64-bit dim/SPP bounds; fixed `kpcn_sm90.cuh` UB pointer advance, `led_direct_cuda.cuh` NaN depth guard, `svgf` `wk > 0` check, `wavefront_cuda.cuh` `want_n==2` / `enable_timing` leak / `ensure(<=0)` / flat-felt `nx==0 && nz==0`; constrained `depth == 2` glass split to strict `<= 4` concurrent descendants; added `SvgfDemod`/`SvgfTemp` & incomplete-record error to `check_ptxas_budget.py`. |
| **Claude (Design / Subtraction)** | `agy-experts` (`claude-opus-5-5-high` & `claude-sonnet-5-5-high`) | **Absent/Incomplete** | Provider returned `"Third-party quota reached"` (no substitution made; recorded honestly as incomplete). |
| **DeepSeek (`pal-ds`)** | Disabled per hard rule | **Not Called** | Account out of balance (hard-denied); counterexample/falsification role covered by GPT channel. |
| **Local Independent Reviewer** | `task-reviewer` (`pro`, `795ff980`) | **Complete** | Corroborated `adj_mov_opq`, `cached_ball_mat_class` bypass on `stage != 2 || live_reset_history`, restored `#if defined(ACG_PACKED_ROOM)` NEON guard on `PackedTable4`, strengthened `W25-1..W25-7` tests, and flagged `glass_split == 3` contract documentation between Wavefront and legacy megakernel. |
| **Gemini (Independent Arbitration)** | Main session (`gemini-4-neon`) | **Complete** | Verified all audit findings against H100 telemetry, proved single-ball `depth == 2` split delivers `+0.09–0.10 dB` at exact iso-FPS while bounding descendants `<= 4`, confirmed legacy megakernel stays untouched for `141/141` `ptxas` compliance, visually verified all renders, and merged PR. |

---

## 5. Archived Visual Deliverables (Outside Git)

Stored locally in `~/work/docs/acg-billiards-rendering/wave25-evidence/` (with user copies on `~/Desktop/`; superseded Wave-24 Desktop copies moved to `~/.Trash/`):
- `ACG_Wave25_S2_PBR_4Glass_4LEDs_720p_H100_RealTime.mp4` (`1.1 MiB`, 240 frames, 720p 30fps H.264 CRF 16, rendered at `62.5 FPS` / `16.01 ms`).
- `ACG_Wave25_Before_vs_After_Quality_Comparison.png` (`2400x1750`, `1.1 MiB`, full frames + three 3× 1:1 nearest-neighbor glass-rim ROIs vs `4096-spp` GT).
- `wave25_video_contact_strip.png` (`1984x820`, 6 keyframes `f000/f048/f096/f144/f192/f239`), `w25_final_report.json`, and `ptxas_summary.json`.
