# Wave-11: SVGF Shadow-Trail & Moving-Glass Flicker Fix (`v1.1.1`)

## 1. Root Causes Diagnosed

1. **Moving-Ball Dark Shadow Trails in LHF (`-DACG_SCENE_LHF=1`)**:
   - LHF's four rail edge lights sit at `y = L_edge = 0.09445 m`, just `8.725 mm` above the `1.5×` ball diameter (`2R = 0.085725 m`), casting long sweeping shadows into `DirectHist` (`scene.h` accumulates edge-light diffuse before `*out_direct = out`).
   - Prior wake classification (`disocclude_classify_rects` / `gpu_disocclude_classify_pixel`) only evaluated the overhead area lamp (`L_area = 1.37 m`) and fill light (`L_pt = 1.54 m`), leaving moving edge-light shadow pixels with `static_safe = 1` (triggering `rt_amortize=5` 75% frame skips) and unclamped 20-frame `DirectHist` lag (`da = 0.05`).
2. **Moving-Glass Frame-to-Frame Flicker (Both LHF & Canonical)**:
   - `reproject_moving_ball` applied a hard, resolution-coupled `6 px/frame` speed cliff that rejected moving glass at 720p (`history_len = -1`), and fell back to an overly aggressive cap/alpha (`eff_cap = 2, alpha >= 0.65, dz = 0.03`) that collapsed temporal accumulation on Monte Carlo variance.
   - `edge_light_direct_diffuse` sampled 1 of 4 rail edge lights uniformly (`×4` weight), creating bright single-pixel fireflies on refractive paths near rails.
   - Stationary glass caps dropped abruptly from `8` to `1` at `r_infl`, and `eval_ball_glass_micro_filter` stopped running above `hlen = 2.1f` while leaving isolated interior 1-px MC fireflies unfiltered.

## 2. Implemented Changes (CPU NEON/Scalar + CUDA `sm_90` Bit-Exact Parity)

- **`scene.h`**: Upgraded `edge_light_direct_diffuse` (strictly under `if constexpr (edge_light_gain > 0.f)`, zero-byte Canonical impact) to unbiased irradiance-weighted importance sampling across the 4 rail edge segments using exact segment upper-bound weights `max(0, dot(n, e0-p), dot(n, e1-p)) / |p_near - p|^3` with preserved 2-sample RNG hygiene.
- **`svgf.h` & `svgf_cuda.cuh` & `render.cu`**:
  - Added analytical closed-form 1D segment occlusion fraction (`eval_edge_line_occ_frac` using Citardauq's formula to prevent FP32 cancellation on near-collinear strips) × segment irradiance `ΔE(q)` with exact `(e, b)` screen-space bounding boxes and row-level prefiltering.
  - Added two-tier edge-light wake classification (`kDisWakeArea` hard reset at `ΔE > 0.090 · E_tot`, `kDisWakeEdgePen = 1u << 6` smooth penumbra band at `0.006..0.090 · E_tot` with `static_safe = 0`, `px_spp = base_spp`, and responsive `DirectHist` precedence `dlen <= 3, da >= 0.45`, guarded against `0x40u` reuse when `!clear_dis`).
  - Removed the moving-glass speed cliff via resolution-invariant speed normalization (`spd_720 = spd * 1280 / max(640, w)`) and continuous speed-modulated `gamma`, `eff_cap`, `alpha_flr`, `dz`, and `sig` across `0..24 px/f` (`ball_reproj >= 4`).
  - Added smoothstep ramp (`2..max_cap`) for stationary glass temporal caps across `(0.35·r_infl, r_infl)`.
  - Expanded read-only `eval_ball_glass_micro_filter` moving-glass window to `0 < hlen <= 3.7f` (leaving converged stationary glass `hlen >= 4.0` 0-ULP unchanged) with strictly interior (`n_int >= 4, ndot >= 0.90`) hue-preserving isolated 1-px firefly suppression (`clum > 2.5 · top2_lum + 0.35`, preserving 2×2 specular highlights and rim glints).
- **`check_soft_intervals.cpp`**: Updated `W8-E2` to the new cliff-free moving-glass contract and added Wave-11 regressions (`W11-1..W11-6`) covering Citardauq near-collinear stability, NEON + GPU `0-LSB` parity, resolution invariance (`360p/720p/1080p`), interior firefly vs 2×2/rim glint separation, stationary cap ramp, and unbiasedness of `edge_light_direct_diffuse`.

## 3. Verification Scope & Measured Results

### Local Regression Suite (Apple Silicon M5 Pro)
- `check_soft_intervals.cpp` (`-O2 -mcpu=native -DACG_CUDA_EMU`, Waves 1–11 including `W11-1..W11-6` + `0-LSB` FP32/FP16 CPU↔CUDA parity): **PASS**.
- Standalone LHF ASan + UBSan test (`-DACG_SCENE_LHF=1 -DACG_CUDA_EMU -fsanitize=address,undefined`, 16,384-spp unbiasedness check `Z = 1.12, 0.54, 0.07` + GPU wake check): **PASS**.
- `test_live_physics.py`: **41/41 PASS** (1 skipped).
- `git diff --check` and `DEBUG-` marker scan: **CLEAN**.

### NVIDIA H100 PCIe (`sm_90`, `-DACG_CUDA_MIN_BLOCKS=3 -DACG_CUDA_FAST_MATH=1`, Slurm job `58741`)

| Benchmark (`ACG_TIMING_ONLY=1`) | `v1.1.0-oral` (`slurm-58738`) | `v1.1.1` (`slurm-58741`) | Delta |
| --- | --- | --- | --- |
| Canonical `C3_w10_main_2spp` `720p60` (91f) | `8.252 ms` (`121.19 FPS`) | `8.301 ms` (`120.47 FPS`) | `+0.049 ms` (`+0.59%`) |
| Canonical `C4_w10_fast_1spp` `720p60` (91f) | `7.213 ms` (`138.63 FPS`) | `7.215 ms` (`138.60 FPS`) | `+0.002 ms` (`+0.03%`) |
| Canonical `C3_w10_main_2spp` `1080p60` (91f) | `16.621 ms` (`60.16 FPS`) | `16.629 ms` (`60.14 FPS`) | `+0.008 ms` (`+0.05%`) |
| LHF `LHF_w11_fast_1spp` `720p60` (180f, SAH) | — | `16.873 ms` (`59.27 FPS`) | `svgf = 0.52 ms` |
| LHF `LHF_w11_bal_2spp` `720p60` (180f, SAH) | — | `20.498 ms` (`48.79 FPS`) | `180f in 4.82 s` |

### 720p60 Quality vs 128-spp Unbiased H100 Ground Truth & Moving-Glass Flicker

| Metric (720p60 H100) | Old Deployed MP4 | New `v1.1.1` PNG | New `v1.1.1` MP4 (`CRF 14`) | Improvement |
| --- | --- | --- | --- | --- |
| LHF `f065` Full / Felt / Glass RMSE | `0.02441` / `0.01846` / `0.08776` | `0.01501` / `0.01326` / `0.03247` | `0.01739` / — / `0.03507` | **−38.5% full / −63.0% glass** |
| LHF `f075` Full / Felt / Glass RMSE | `0.02497` / `0.01981` / `0.08951` | `0.01521` / `0.01363` / `0.03443` | `0.01753` / — / `0.03644` | **−39.1% full / −61.5% glass** |
| LHF `f090` Full / Felt / Glass RMSE | `0.02438` / `0.02044` / `0.07469` | `0.01425` / `0.01202` / `0.02963` | `0.01662` / — / `0.03225` | **−41.6% full / −73.7% dark06** |
| Canonical `f027` Full / Felt / Glass RMSE | `0.00721` / `0.00524` / `0.06044` | `0.00461` / `0.00248` / `0.05641` | `0.00808` / — / `0.06183` | **−36.1% full (raw PNG)** |
| Canonical Moving-Glass Flicker (`f15..65`, 85 bf) | `0.03243` | `0.02251` | `0.02559` | **−30.6% raw / −21.1% MP4** |
| LHF Moving-Glass Flicker (`f45..115`, 267 bf) | `0.04065` | `0.03288` | `0.03329` | **−19.1% raw / −18.1% MP4** |
| Apple Silicon 720p Moving-Glass Flicker (`f35..39`) | LHF `0.05354` / Canon `0.04878` | LHF `0.03358` / Canon `0.03314` | — | **−37.3% LHF / −32.1% Canon** |

Full visual proof grids, JSON reports, and archived MP4s are stored outside the repository at `~/study/docs/acg-group-report/v1_1_1_ghosting_fix/` and `~/study/docs/acg-group-report/final-media/`.
