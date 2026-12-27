# Wave-24: Coherent Multi-Stage Wavefront Path Tracing & Unbiased 4-LED Fast-Paths

**Branch**: `feat/wave24-multistage-wavefront` (base `main @ 4b9b2c7`)  
**Verified Content Digest (H100 `i5`)**: `292ca268bb71ac88` (`scene.h`, `render.cu`, `wavefront_cuda.cuh`, `live_server.py`, `scripts/check_ptxas_budget.py`)  
**Hardware & Build Conditions**:
- **GPU**: `1x NVIDIA H100 PCIe` (Hopper `sm_90`, 114 SMs, 350 W TDP) on cluster node `i5`.
  - Idle telemetry: `345 MHz / 1755 MHz`, `47.88 W`, `31 °C`.
  - Steady-state load telemetry: `1755 MHz / 1755 MHz` (full boost, no thermal/power throttling), `151.14–167.09 W`, `40–42 °C`.
- **CUDA Build Flags**: `nvcc -O3 -std=c++17 -arch=sm_90 --use_fast_math -Xptxas=-v -Xcompiler=-fopenmp,-O3 -DACG_CUDA_MIN_BLOCKS=2 -DACG_CUDA_FAST_MATH=1`
  - `S1` (Canonical): `-DACG_SCENE_LHF=0`
  - `S2` (Final PBR 4-Glass + 4-LED): `-DACG_SCENE_LHF=1`
  - `S3` (Core-Lit Glass + 4-LED): `-DACG_SCENE_LHF=1 -DACG_GLASS_CORE_GAIN=0.22f`
- **Reference GT Caveat**: Real-time PSNRs are measured against finite-sample unbiased CPU/CUDA Monte Carlo references (`gt4096_s42_f60.ppm` at 4096 spp for `S2 s42`, `gt2048_s77_f60.ppm` at 2048 spp for held-out `S2 s77`, and `gt2048_s1_f60.ppm` at 2048 spp for `S1`). At `46–47+ dB`, finite-SPP GT variance contributes a non-trivial noise floor; `er` (mean linear luminance energy ratio vs GT) is reported alongside PSNR to verify unbiased energy conservation.

---

## 1. Root-Cause Bottleneck & Architectural Shift

In Wave-23, the megakernel path (`Pass1`, `P2_Hot`, `P2_Glass`) hit the Hopper `sm_90` hardware wall:
- **Register saturation (`255r/thread`, 12.5% SM occupancy)** with residual local-memory spills (`4–32 B` in RT kernels, `578/496 B` in `C0_Raw`), leaving >85% of SM warp slots idle during BVH/analytic ray-tracing memory latencies.
- **Warp execution divergence** across depth-0 Felt/Timber/Cushion/Floor rays, Glass dielectric refraction/TIR chains, opaque ball clearcoat bounces, and 4 physical cylindrical edge LEDs (`S2`/`S3`).
- **Secondary bottlenecks in `S2` 4-LED direct lighting**: redundant per-sample cylinder projection math, unspecialized shadow tests against overhead-only room slabs for low-elevation LED rays, and non-normal-weighted 1-of-4 LED selection at bounce vertices.

**Wave-24 Architecture ([wavefront_cuda.cuh](file:///Users/yyyyxh/study/acg-billiards-rendering/wavefront_cuda.cuh), [scene.h](file:///Users/yyyyxh/study/acg-billiards-rendering/scene.h), [render.cu](file:///Users/yyyyxh/study/acg-billiards-rendering/render.cu))**:
1. **13 Specialized SoA Wavefront Kernels (`0/0` register spill across `S1`/`S2`/`S3`)**:
   - Single contiguous 256-byte-aligned device slab (`CudaWavefrontState`) with ping-pong SoA ray pools (`pool[0]`, `pool[1]`), coherent 4-way depth-0 shading queues (`glass_hits`, `fast_d0_hits`, `pen_d0_hits`, `opaque_hits`), and dual compacted shadow queues (`edge_shadows`, `ovh_shadows`).
   - Zero-host-sync device-side bounce loop (`wf_reset_frame_kernel`, `wf_prep_bounce_kernel`) across `depth = 0..ACG_MAX_HITS-1`, dual-stream depth-0 overlap (`FastD0` + `PenumbraD0` + `GlassD0` on `stream_glass` concurrently with `HeavyD0` on stream 0), and pinned asynchronous `overflow_mask` readback (`cudaHostAlloc` + `cudaMemcpyAsync`).
   - **Auto-batching capacity safety**: computes an exact per-frame `wf_spp_hint` upper bound covering `spp`, `rt_ball_spp`, `rt_glass_spp`, `rt_static_ball_spp`, `rt_wake_spp`, `cuda_rt_ball_spp_table[0..15]`, and Neyman ceilings; automatically splits Raw MC (`fp.gbuf == nullptr`) and ultra-high-res / high-`spp_override` RT frames (`spp * px > 85% * ray_cap`, e.g. `1080p HQ`, `4K`, or `spp_override=16`) into exact zero-truncation, zero-overflow batches while keeping `720p HQ` (`80%` base ratio, `~78%` actual rays) single-batch at peak FPS.
   - **Coherent warp atomic compaction**: `wf_warp_reserve_one` partitions active lanes by target queue pointer via `__match_any_sync` (preventing Hopper Independent Thread Scheduling reconvergence across divergent queue pointers when outlined).
2. **Unbiased `S2` 4-LED Fast-Paths ([scene.h](file:///Users/yyyyxh/study/acg-billiards-rendering/scene.h))**:
   - **Fast-Path C (`visibility_to_edge_lamp_inline`)**: mathematically proven ceiling/grille/sidewall skip for shadow segments staying below `edge_light_y + edge_lamp_r + 1e-4`, verified `0` mismatches across 4,000 randomized 5-band trials (`W24-2`).
   - **Decoupled Normal-Weighted 1-of-4 Bounce LED MIS (`edge_bounce_pn`)**: samples the 4 cylindrical LEDs with a floored normal-cosine weight (`max(0.05, cos)`) while evaluating MIS against position-only `eval_edge_lamp_pmf` so `w_nee + w_bsdf === 1` remains strictly unbiased even at grazing/back-facing normals (`W24-4`).
   - **Hoisted Equiangular Cylinder Invariants** inside depth-0 multi-sample LED loops.
3. **SPP Reinvestment in Built-in Presets ([live_server.py](file:///Users/yyyyxh/study/acg-billiards-rendering/live_server.py))**:
   - Enabled `ACG_WAVEFRONT=1` and `ACG_LED_SEAM_RELAX=1` in `PT_COMMON_ENV` (and `ACG_WAVEFRONT=1` in `PT_RAW_MC_ENV`, stripped automatically on non-CUDA builds via `PT_CUDA_ONLY_ENV_KEYS`).
   - Reinvested the `4.5×` Wavefront kernel speedup directly into real-time SPP & caustic quality:
     - `fast`: `2 / 16 / 12` (`st6 / w4 / a4 / 512K caustics`) — **~97–145 FPS**
     - `balanced` (default, `PT_DEFAULT_SPP=4`): `4 / 40 / 32` (`st16 / w8 / a3 / 1M caustics`) — **~62–103 FPS** (`2×` base/glass/ball SPP vs Wave-23 Balanced, **2.4× faster AND +0.79 dB sharper**)
     - `hq`: `8 / 64 / 48` (`st16 / w12 / a0 / 1M caustics`, zero amortization) — **~34–51 FPS** (`4×` base, `3.2×` glass, `3×` ball SPP vs Wave-23 Balanced, **+1.08 dB sharper**)

---

## 2. Gate 1: Strict `ptxas` Register & Spill Budget (`S1`, `S2`, `S3`)

All 132/132 kernel checks across `S1`, `S2`, and `S3` pass `scripts/check_ptxas_budget.py --strict-unbudgeted`. Every one of the 13 Wavefront kernels achieves **`0/0` register spill** across all 3 scenes:

| Kernel | Reg Cap | `S1` (regs / stk / spill) | `S2` (regs / stk / spill) | `S3` (regs / stk / spill) | Shared Mem |
| --- | ---: | --- | --- | --- | ---: |
| `WfReset` | 32 | `6r / 0B / 0/0` | `6r / 0B / 0/0` | `6r / 0B / 0/0` | 0 B |
| `WfPrep` | 32 | `10r / 0B / 0/0` | `10r / 0B / 0/0` | `10r / 0B / 0/0` | 0 B |
| `WfClamp` | 32 | `15r / 0B / 0/0` | `15r / 0B / 0/0` | `15r / 0B / 0/0` | 0 B |
| `WfGen` | 96 | `64r / 0B / 0/0` | `64r / 0B / 0/0` | `64r / 0B / 0/0` | 0 B |
| `WfGlass` | 128 | `94r / 0B / 0/0` | `94r / 0B / 0/0` | `94r / 0B / 0/0` | 0 B |
| `WfShEdge` | 128 | `125r / 48B / 0/0` | `119r / 72B / 0/0` | `119r / 72B / 0/0` | 1264 B |
| `WfShOvh` | 128 | `124r / 96B / 0/0` | `124r / 96B / 0/0` | `108r / 96B / 0/0` | 1264 B |
| `WfIsD0` | 168 | `148r / 96B / 0/0` | `148r / 96B / 0/0` | `148r / 96B / 0/0` | 1264 B |
| `WfIsBnc` | 168 | `152r / 72B / 0/0` | `148r / 72B / 0/0` | `148r / 72B / 0/0` | 1264 B |
| `WfFastD0` | 168 | `147r / 304B / 0/0` | `147r / 304B / 0/0` | `167r / 304B / 0/0` | 1264 B |
| `WfPenD0` | 168 | `152r / 488B / 0/0` | `152r / 488B / 0/0` | `150r / 488B / 0/0` | 1264 B |
| `WfOpqD0` | 168 | `152r / 512B / 0/0` | `151r / 512B / 0/0` | `151r / 512B / 0/0` | 1264 B |
| `WfOpqBnc` | 168 | `154r / 256B / 0/0` | `158r / 256B / 0/0` | `108r / 256B / 0/0` | 1264 B |

*(Contrast with legacy megakernel: `Pass1`/`P2_Glass`/`PcaFb` saturate at `255r` with `4–32 B` spill; `C0_Raw` spills `578/496 B` on `S2`.)*

---

## 3. Unbiasedness & Exact Iso-SPP Parity (`1280x720`, H100 `i5`)

### 3.1 Gate 3: 64-spp Raw Monte Carlo Unbiasedness (`S2 s42 f60` vs `gt4096`)

| Mode | Wall (ms) | Kernel (ms) | Kernel Speedup | PSNR (dB) | Energy Ratio (`er`) | `Δer` | `ov` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Raw64_Mega_RR0` | 1512.51 | 1151.35 | 1.00× | 35.1929 | 0.994293 | — | 0 |
| `Raw64_WF_RR0` | **741.93** | **465.72** | **2.47×** | 35.1758 | 0.994308 | **+15 ppm** | 0 |
| `Raw64_Mega_RR3` | 2320.26 | 2050.14 | 1.00× | 36.8646 | 0.996725 | — | 0 |
| `Raw64_WF_RR3` | **846.08** | **575.52** | **3.56×** | **36.8677** | 0.996715 | **-10 ppm** | 0 |

### 3.2 Gate 4: Exact Iso-SPP RT Parity (Wave-23 Megakernel vs Wave-24 Wavefront)

| Config (`1280x720`, 61f break-shot, `f60` scored) | Wall (ms) | p95 (ms) | FPS | Kernel (ms) | Kernel Speedup | PSNR (dB) | `er` (`Δer`) | `ov` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `S2 s42` Wave-23 Mega (`b2`, `Rel=0`) | 38.56 | 41.13 | 25.9 | 35.27 | 1.00× | 46.2012 | 0.998390 | 0 |
| `S2 s42` Wave-24 WF (`b2`, `Rel=0`) | **11.09** | **11.45** | **90.2** | **7.93** | **4.45×** | 46.1696 | 0.998389 (-1 ppm) | 0 |
| `S2 s42` Wave-23 Mega (`b2`, `Rel=1`) | 38.02 | 40.38 | 26.3 | 34.73 | 1.00× | 46.3008 | 0.998392 | 0 |
| `S2 s42` Wave-24 WF (`b2`, `Rel=1`) | **10.84** | **11.36** | **92.3** | **7.70** | **4.51×** | 46.2682 | 0.998390 (-2 ppm) | 0 |
| `S2 s77` (held-out) Wave-23 Mega (`b2`) | 36.04 | 38.82 | 27.7 | 32.77 | 1.00× | 41.8403 | 0.998596 | 0 |
| `S2 s77` (held-out) Wave-24 WF (`b2Rel`) | **10.32** | **10.68** | **96.9** | **7.13** | **4.60×** | **41.8504** | 0.998611 (+15 ppm) | 0 |
| `S1` (Canonical) Wave-23 Mega (`b2`) | 15.32 | 15.90 | 65.3 | 12.22 | 1.00× | 39.2694 | 1.000837 | 0 |
| `S1` (Canonical) Wave-24 WF (`b2`) | **7.13** | **7.23** | **140.3** | **4.13** | **2.96×** | 39.2610 | 1.000837 (0 ppm) | 0 |
| `S3` (Core-Lit) Wave-23 Mega (`b2`) | 44.53 | 46.69 | 22.5 | 41.03 | 1.00× | — | — | 0 |
| `S3` (Core-Lit) Wave-24 WF (`b2Rel`) | **12.12** | **12.15** | **82.5** | **8.74** | **4.69×** | — | — | 0 |

*Stage-level `WF_TIMING=1` breakdown on `S42_W24_WF_b2Seq` (`sum=6.68 ms` kernel GPU): `gen=0.39`, `is0=0.24`, `gl0=0.02`, `fast0=0.89`, `pen0=0.11`, `op0=0.70`, `sh0=0.34`, `b_is=1.59`, `b_gl=0.12`, `b_op=1.06`, `b_sh=1.20` ms.*

---

## 4. Gate 5 & Gate 7: Zero-Override Built-in Presets & 240-Frame Steady-State Video

Measured directly via `live_server.build_pt_launch_env(preset=...)` with zero manual env overrides:

| Preset / Run (`1280x720`) | SPP (`base/gl/ball/st/w`) | Amort / Caustics | Wall (ms) | p95 (ms) | **FPS** | GPU (ms) | Kern (ms) | SVGF (ms) | **PSNR (dB)** | `Δ` vs W23 Bal | `ov` |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| *Wave-23 Balanced (ref, S2 s42)* | `2/20/16/6/4` | `a4 / 512K` | 38.56 | 41.13 | 25.9 | 36.92 | 35.27 | 1.35 | 46.2012 | `0.00` | 0 |
| `BuiltIn_S42_fast` | `2/16/12/6/4` | `a4 / 512K` | 10.29 | 10.66 | **97.2** | 8.76 | 7.11 | 1.35 | 46.1229 | `-0.08` | 0 |
| `BuiltIn_S77_fast` | `2/16/12/6/4` | `a4 / 512K` | 9.90 | 10.27 | **101.0** | 8.41 | 6.77 | 1.35 | 41.7842 | `-0.06` | 0 |
| `BuiltIn_S1_fast` | `2/16/12/6/4` | `a4 / 512K` | 6.90 | 7.02 | **144.9** | 5.42 | 3.89 | 1.35 | 39.2570 | `-0.01` | 0 |
| **`BuiltIn_S42_balanced` (Default)** | **`4/40/32/16/8`** | **`a3 / 1M`** | **16.10** | **17.59** | **62.1** | **14.55** | **12.94** | **1.35** | **46.9902** | **`+0.79 dB`** | **0** |
| **`BuiltIn_S77_balanced` (Held-out)** | **`4/40/32/16/8`** | **`a3 / 1M`** | **15.52** | **16.31** | **64.4** | **13.98** | **12.34** | **1.34** | **42.0403** | **`+0.20 dB`** | **0** |
| `BuiltIn_S1_balanced` | `4/40/32/16/8` | `a3 / 1M` | 9.69 | 10.00 | **103.2** | 8.19 | 6.66 | 1.35 | 39.2990 | `+0.03 dB` | 0 |
| `BuiltIn_S3_balanced` | `4/40/32/16/8` | `a3 / 1M` | 18.54 | 19.07 | **53.9** | 16.81 | 15.14 | 1.35 | — | — | 0 |
| **`BuiltIn_S42_hq`** | **`8/64/48/16/12`** | **`a0 / 1M`** | **29.68** | **30.52** | **33.7** | **28.07** | **26.43** | **1.33** | **47.2770** | **`+1.08 dB`** | **0** |
| **`BuiltIn_S77_hq` (Held-out)** | **`8/64/48/16/12`** | **`a0 / 1M`** | **28.94** | **30.07** | **34.6** | **27.36** | **25.72** | **1.33** | **42.1385** | **`+0.30 dB`** | **0** |
| `BuiltIn_S1_hq` | `8/64/48/16/12` | `a0 / 1M` | 19.62 | 20.06 | **51.0** | 18.15 | 16.63 | 1.34 | 39.3200 | `+0.05 dB` | 0 |
| **`Video240_S2_BuiltInBal` (240f)** | **`4/40/32/16/8`** | **`a3 / 1M`** | **15.84** | **17.10** | **63.1** | **14.34** | **12.73** | **1.34** | — | — | **0** |

---

## 5. Verification Gates, Bug Fixes & Consultation Receipt

### 5.1 Key Engineering Bugs Caught & Resolved Before Shipping
1. **Hopper ITS Warp Reconvergence (`wf_warp_reserve_one`)**: Outlined `__noinline__ wf_push_opaque_hit_cold` allowed divergent queue pointers in the same warp to share an atomic counter via `__activemask()`. Fixed by partitioning lanes with `__match_any_sync(active, reinterpret_cast<std::uintptr_t>(counter))`.
2. **`pi`-Shadowing Bug in `wf_shade_opaque_bnc_kernel`**: Local `const std::uint32_t pi = src.pixel_idx[ridx]` shadowed `acg_scene_detail::pi`, silently corrupting secondary Felt caustic attenuation (`1/pi`), S3 core-light bounce irradiance, and Ceiling/Wall bounce fast paths (`-0.18 dB` on `S2`). Renamed to `pix` and explicitly qualified `acg_scene_detail::pi`, restoring `1–2 ppm` iso-SPP parity across `S1`/`S2`.
3. **Audit-Driven Hardening & Auto-Batch Truncation Fix**:
   - Eliminated synchronous per-frame `cudaMemcpy` of `overflow_mask` (replaced with pinned `cudaHostAlloc` + `cudaMemcpyAsync`).
   - Made `CudaWavefrontState` non-copyable, preserved timing events across slab reallocations (`spp_override` growth), added `check_cuda` error checking, guarded `wf_finalize_clamp_kernel` against `0.0f` vs `-1.0f` sentinel collision and symmetric CV transfer, guarded `Lamp` MIS `d2 > 1e-12f`, fixed `wf_shade_opaque_bnc_kernel` `point_light_position.y > pt_vis1_min_y` and `ACG_NO_REFRACTION` / `glass_split == 4` / `ACG_FELT_GLASS_HITS` parity, and guarded offline region-SPP & CPU `ACG_WAVEFRONT=1` combinations.
   - Caught and fixed multi-batch truncation on `rt_ball_spp_table` (fast-moving balls up to 128 spp) by including all adaptive SPP ceilings in `wf_spp_hint` and raising RT auto-batch trigger from `75%` to `85%`, restoring `720p HQ` to single-batch `33.7 FPS / 47.28 dB` while `1080p HQ` (`rc=0, ov=0`) and `DynSppOverride 4->8->16` (`rc=0, ov=0, wf_timing_lines=3`) pass cleanly.

### 5.2 Gate Verification Matrix
- **H100 `i5` (`digest=292ca268bb71ac88`)**:
  - Gate 1 (`check_ptxas_budget.py --strict-unbudgeted`, `S1`/`S2`/`S3`): **PASS** (132/132 `[OK]`, `0/0` spill on all 13 WF kernels)
  - Gate 2 (CUDA `test_live_physics.py`): **PASS** (`50 tests OK, skipped=1`)
  - Gate 3 (64-spp Raw MC `RR0` + `RR3` unbiasedness): **PASS** (`10–15 ppm` `Δer`, `2.47–3.56×` speedup)
  - Gate 4 (Iso-SPP RT parity `S2 s42`, `S2 s77`, `S1`, `S3`): **PASS** (`0–15 ppm` `Δer`, `2.96–4.69×` kernel speedup)
  - Gate 5 (Zero-override built-in `fast`/`balanced`/`hq`): **PASS** (`ov=0`, `97.2 / 62.1 / 33.7 FPS` on `S2 s42`)
  - Gate 6 (`1080p_HQ_5f` auto-batch + `DynSppOverride_4_8_16` w/ `WF_TIMING=1`): **PASS** (`rc=0, ov=0, wf_timing_lines=3`)
  - Gate 7 (240f 720p `S2` steady-state break-shot video): **PASS** (`63.1 FPS`, `15.84 ms` med, `p95=17.10 ms`, `ov=0`)
- **macOS (`arm64`)**:
  - `git diff --check`, `DEBUG-` hygiene, `py_compile`: **PASS**
  - `check_soft_intervals.cpp` (`-DACG_CUDA_EMU=1`, `S1`, `S2`, `S2 ASan+UBSan`, covering `W24-1..W24-4`): **PASS** *(re-verified post-final edit)*
  - CPU OpenMP builds (`canonical` + `lhf`) & `unittest test_live_physics.py`: **PASS** (`50 tests OK, skipped=1`)

### 5.3 Consultation Receipt Table (Tri-Model Audit)

| Perspective | Channel & Model | Status | Key Confirmed Findings Actioned |
| --- | --- | --- | --- |
| **GPT (Defensive / Edge Cases)** | `pal-gpt` (`gpt-6.3-astra`, `thinking_mode="max"`) | **Complete** | Auto-batch capacity safety (`1080p`/`4K`/`spp_override`), `CudaWavefrontState` non-copyable + event preservation on `ensure()`, unchecked CUDA calls, `wf_finalize_clamp_kernel` sentinel/CV transfer, `uint32_t` overflow guard, `Lamp` MIS `d2` guard; independently confirmed `WfFlagOps` packing, 496 warp accumulators, and dual-stream fork/join sound. |
| **Claude (Design / Subtraction)** | `agy-experts` (`claude-opus-5-5-high`) | **Absent/Incomplete** | Provider returned `"Third-party quota reached"` (no fallback invoked per hard rule; recorded honestly as incomplete). |
| **Local Independent Reviewer** | `task-reviewer` (`pro`, `6b5746fa`) | **Complete** | Two-axis audit of all 8 files: async pinned `overflow_mask` readback, `wf_shade_opaque_bnc_kernel` `point_light_position.y > pt_vis1_min_y` + room macro guards, `ACG_NO_REFRACTION`/`glass_split==4`/`ACG_FELT_GLASS_HITS` parity, offline region-SPP & CPU `ACG_WAVEFRONT=1` guards, `W24-4` grazing test & monotonicity assertions. |
| **Gemini (Independent Arbitration)** | Main session (`gemini-4-neon`) | **Complete** | Verified all confirmed findings against source & H100 telemetry, applied minimal fixes, caught & resolved the `rt_ball_spp_table` auto-batch truncation bug, and verified all 7 H100 + macOS gates cleanly. |

---

## 6. Archived Visual Deliverables (Outside Git)

Stored locally in `~/work/docs/acg-billiards-rendering/wave24-evidence/` (with user copies on `~/Desktop/`):
- `ACG_Wave24_S2_PBR_4Glass_4LEDs_720p_H100_RealTime.mp4` — 240-frame 720p 30fps steady-state break-shot video captured at `63.1 FPS` (`15.84 ms`) with built-in `balanced` preset (`4/40/32 spp`, `1M` caustics).
- `ACG_Wave24_Before_vs_After_Quality_Comparison.png` — Side-by-side full-frame + 3× 1:1 nearest-neighbor crops comparing Wave-23 Balanced (`25.9 FPS`, `46.20 dB`) vs Wave-24 Balanced (`62.1 FPS`, `46.99 dB`) vs Wave-24 HQ (`33.7 FPS`, `47.28 dB`) vs 4096-spp unbiased GT.
- `w24_final_report.json`, `ptxas_summary.json`, `wave24_video_contact_strip.png` — Raw telemetry & 4-frame video inspection sheet (`f0/f60/f120/f200`).
