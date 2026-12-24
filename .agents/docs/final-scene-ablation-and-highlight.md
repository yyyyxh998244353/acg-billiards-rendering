# Final Scene (4 Glass Balls + 4 Edge Lights) Complete H100 Ablation & Web Learning Submission Package

## 1. Final Scene Definition & Experimental Protocol

- **Final Scene (`S2`, `-DACG_SCENE_LHF=1`)**: 9-ft overhead tilted-camera (`12°`) billiards scene with 16 multi-material balls at `1.5×` radius (`R = 0.0428625 m`, copper/chrome/steel/brass/anodized/wood/stone/lacquer finishes), **4 refractive glass balls** (`{1, 6, 9, 14}`: 2 crystal-clear `ior=1.45` + emerald/amber), high-frequency diagonal woven felt normals, **4 short-line mid-rail edge spotlights** (`0.24 m`, `gain = 1.50`, full BRDF primary NEE + diffuse bounce NEE), and overhead area softbox (`gain = 0.21`).
- **Hardware & Toolchain**: `i5` NVIDIA H100 PCIe (`sm_90`, 114 SMs @ 1755 MHz, 0 RT Cores, driver `580.178.04`, 16 CPU cores), `nvcc 12.8.93 -O3 -std=c++17 -arch=sm_90 --use_fast_math -DACG_CUDA_FAST_MATH=1 -DACG_SCENE_LHF=1`.
- **Code revisions**:
  - `main @ d7af091` (Wave-15 full-stack H100 infra + CTA-parallel Online Local-Light PCA)
  - 3-way infra baseline revisions: `9b62644` (pre-Wave-14/15 infra baseline) and `6751720` (Wave-14 register/infra governance)
- **Measurement protocol**:
  - Dynamic break sequence (`Simulation(seed=42, ball_scale=1.5, table_mode="box")` with `trigger_break()`, 30 FPS step): 60 active frames (`15` warmup + `45` measured steady-state frames) via `--live-pipe` with `ACG_CUDA_TIMING=1`.
  - Quality ground truth: `256-spp` unbiased path tracing (`SVGF=0`, `PCA=0`, `BVH=auto SAH=1`) evaluated on 3 high-motion keyframes (`f = 20, 35, 50`) for real-time suites and 5 keyframes (`f = 10, 20, 35, 50, 70`) for 32-spp offline scaling. Metrics computed in sRGB `[0, 1]`: `Full RMSE`, `PSNR (dB)`, `Felt RMSE` (interior felt box), `Glass RMSE` (projected union of all 4 glass balls `+ 6 px` halo), and `Seam Ratio` (gradient ratio across `tile_px=40` boundaries vs interior neighbors).
  - PCA basis cache (`T=40` @ 720p, `T=60` @ 1080p) pre-warmed on disk (`1.2 s` / `2.0 s` warm load; one-time cold build `69.7 s` @ 720p, `154.7 s` @ 1080p, excluded from steady-state FPS).
- **Raw archived evidence** (outside Git): `~/work/docs/acg-billiards-rendering/final-scene-ablation/` (`s2_final_ablation_h100.json`, 180-frame H.264 MP4, `1920×1080` hero PNGs, and `s2_ablation_2x2_f35.png`).

---

## 2. Suite 1: Cumulative Optimization Ladder (`1280×720`, H100 PCIe)

| Stage / Arm | Wall p50 / p95 (ms) | Render FPS | `--live-pipe` FPS | PSNR (dB) | Full RMSE | Felt RMSE | Glass RMSE | Seam Ratio | Speedup vs `C0` (`2spp`) / `M0` (`32spp` iso-quality) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `C0_BarePT_2spp` (naive CUDA PT) | `52.83 / 54.67` | `18.9` | `18.5` | `28.11` | `0.03930` | `0.03508` | `0.11299` | `0.988` | `1.00×` / — |
| `C1_Transport_CV_2spp` (+Analytic/STBN/CV/RR4/UnoccNEE) | `33.09 / 34.02` | `30.2` | `29.1` | `26.39` | `0.04793` | `0.03604` | `0.06985` | `0.981` | `1.60×` (glass `-38.2%` err) |
| `C2_SVGF_RTAdapt_Split` (+GPU SVGF2/Wake/Split/Infra, scan) | `33.56 / 34.72` | `29.8` | `28.8` | `37.87` | `0.01279` | `0.01099` | `0.01904` | `0.963` | `1.57×` (`+9.76 dB`) |
| `C3_Plus_BVH_SAH` (+`BVH=auto SAH=1`, `PCA=0`) | `30.01 / 31.00` | `33.3` | `32.0` | `37.87` | `0.01279` | `0.01099` | `0.01905` | `0.963` | `1.76×` / `36.0×` |
| **`C4_Full_Bal_2spp_PCA1` (Final Balanced Full)** | **`26.54 / 28.01`** | **`37.7`** | **`36.1`** | **`37.76`** | **`0.01295`** | **`0.01133`** | **`0.01904`** | **`0.970`** | **`1.99×` (`+9.65 dB`) / `40.7×` (`+1.37 dB` vs 32spp)** |
| **`C5_Full_Fast_1spp_PCA1` (Final Fast Full)** | **`20.58 / 21.85`** | **`48.6`** | **`46.0`** | **`37.28`** | **`0.01368`** | **`0.01231`** | **`0.01953`** | **`0.973`** | **`2.57×` (`+9.17 dB`) / `52.5×` (`+0.89 dB` vs 32spp)** |
| `C6_Full_NoAmort_2spp_PCA1` (`Amort=0` control) | `26.60 / 27.77` | `37.6` | `36.0` | `37.89` | `0.01275` | `0.01121` | `0.01904` | `0.971` | `1.99×` (all 16 balls moving) |

*(Full 180-frame 6.0 s showcase video on `C4_Full_Bal_2spp_PCA1`, including deceleration frames `60..179`, measured **`25.65 ms` p50 / `27.69 ms` p95 = `39.0 FPS`** render, `37.3 FPS` `--live-pipe`. Full `1920×1080` real-time `2spp + SVGF + SAH + PCA1 (T=60)` measured `54.48 ms` = `18.4 FPS`.)*

---

## 3. Suite 2: Leave-One-Out (LOO) Ablation from `C4_Full_Bal_2spp_PCA1`

| Removed Component | Wall p50 / p95 (ms) | Render FPS | Time Delta vs `C4` | PSNR (dB) | Felt RMSE | Glass RMSE | Key Diagnostic Takeaway |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **`C4_Full_Bal_2spp_PCA1` (Reference)** | **`26.54 / 28.01`** | **`37.7`** | `0.0%` | **`37.76`** | **`0.01133`** | **`0.01904`** | All modules active (`seam = 0.970`) |
| `LOO_NoSampleSplit` | `40.36 / 51.33` | `24.8` | **`+52.1%` (`+13.82 ms`)** | `37.76` | `0.01133` | `0.01902` | Largest speed contributor (`1.52×`); removing breaks 30 FPS (`p95 = 51.3 ms`) |
| `LOO_NoPCA` | `30.05 / 30.97` | `33.3` | **`+13.2%` (`+3.51 ms`)** | `37.87` | `0.01099` | `0.01905` | Online PCA cuts `3.51 ms` at only `-0.11 dB` / `+0.00001` glass RMSE |
| `LOO_NoBVH_SAH` | `29.47 / 31.34` | `33.9` | **`+11.0%` (`+2.93 ms`)** | `37.76` | `0.01133` | `0.01904` | Pure lossless `-10%` frame-time reduction (`0.00 dB` drift) |
| `LOO_NoRtAdaptive` | `27.80 / 28.68` | `36.0` | `+4.7%` (`+1.26 ms`) | `37.70` | `0.01237` | **`0.03486`** | Glass error jumps **`+83.1%`** AND frame gets slower |
| `LOO_NoDirectSplit` | `25.85 / 27.36` | `38.7` | `-2.6%` (`-0.69 ms`) | **`34.71`** | **`0.01857`** | `0.02520` | Largest quality contributor: `-3.05 dB` PSNR, `+63.9%` felt error |
| `LOO_NoEdgeWake` | `18.40 / 19.12` | `54.3` | `-30.7%` (`-8.14 ms`) | **`35.81`** | **`0.01752`** | `0.02537` | Removing causes visible dark shadow trails (`-1.95 dB`, `+54.6%` felt error) |
| `LOO_NoGlassGuard` | `25.30 / 26.15` | `39.5` | `-4.7%` (`-1.24 ms`) | **`37.11`** | `0.01310` | **`0.03256`** | Glass error jumps **`+71.0%`** (moving glass flicker/smear returns) |
| `LOO_NoAnalytic` | `26.37 / 27.74` | `37.9` | `-0.6%` (`-0.17 ms`) | `37.75` | `0.01136` | `0.02121` | Glass error rises `+11.4%`; modest on S2 because 4 edge lights dominate the `0.21` top lamp |

---

## 4. Suite 3: 3-Way H100 Infra Governance A/B (`9b62644` vs `6751720` vs `d7af091`)

Measured identically on the same 60-frame S2 sequence on `i5` H100 PCIe (`1280×720`, `BVH=auto SAH=1`):

| Revision | `Bal_2spp_PCA0` (`wall / gpu / p1 / p2`, ms) | `Bal_2spp_PCA1` (`wall / gpu / p1 / p2`, ms) | `Fast_1spp_PCA1` (`wall / gpu / p1 / p2`, ms) |
| --- | --- | --- | --- |
| `base_9b62644` (Pre-Infra) | `34.58 / 31.70 / 22.28 / 8.71` (`28.9 FPS`) | `32.30 / 29.37 / 17.49 / 11.16` (`31.0 FPS`) | `25.52 / 22.64 / 8.72 / 13.08` (`39.2 FPS`) |
| `wave14_6751720` (Reg/GPU-Pen) | **`29.65 / 29.56 / 21.14 / 7.59`** (`33.7 FPS`) | `27.32 / 27.23 / 16.33 / 10.24` (`36.6 FPS`) | `21.42 / 21.34 / 8.49 / 12.45` (`46.7 FPS`) |
| **`wave15_d7af091` (Full+ParPCA)** | `29.99 / 29.89 / 21.24 / 7.94` (`33.3 FPS`) | **`26.59 / 26.48 / 16.54 / 9.35`** (`37.6 FPS`, `slv=0.504`) | **`20.64 / 20.53 / 8.52 / 11.38`** (`48.5 FPS`, `slv=0.497`) |
| **Total Infra Speedup (`d7af091` vs `9b62644`)** | `-13.3%` (`+4.4 FPS`) | **`-17.7%` (`+6.6 FPS`, `p2 -16.2%`, `host_gap 2.93 -> 0.11 ms`)** | **`-19.1%` (`+9.3 FPS`, `p2 -13.0%`)** |

*(Honest note: on `PCA=0`, Wave-15 warp-ticket work-stealing adds `+0.34 ms` (`+1.1%`) vs Wave-14 static grid-stride on S2 because S2 already saturates all 114 SMs; on the target full-stack `PCA=1` path, Wave-15's 128-thread CTA-parallel `PcaSolve` + coalesced `V_full` + `P2_Glass`/PCA stream overlap cuts Pass 2 by `-0.89 to -1.07 ms` (`-8.6% to -8.7%`) and total wall time by `-0.73 to -0.78 ms`.)*

---

## 5. Suite 4: High-SPP Unbiased Scaling (`32 spp`, `SVGF=0`, `1280×720`, 5 Keyframes)

| Arm | Wall p50 (ms) | FPS | Speedup vs `M0` | PSNR (dB) | Full RMSE | Felt RMSE | Seam Ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `M0_BarePT_32spp` | `1079.55` | `0.90` | `1.00×` | `36.39` | `0.01515` | `0.01201` | `0.980` |
| `M1_Mainline_32spp_PCA0` | `583.92` | `1.70` | `1.85×` | `36.31` | `0.01529` | `0.01122` | `0.980` |
| **`M2_Mainline_32spp_PCA1_T3`** | **`494.09`** | **`2.00`** | **`2.18×` (`1.18×` vs `M1`)** | **`36.40`** | **`0.01514`** | **`0.01083`** | **`1.001`** |
| `M3_PCA_ForceReject_Parity` (`force_mode=1`) | `621.71` | `1.60` | parity check | `36.31` | `0.01529` | `0.01123` | `0.980` |

*(Note: `M3` matches `M1` to 5 decimal places in RMSE/PSNR; 1-LSB FMA differences arise because `render_pca_fallback_pixels` uses compile-time `kSplitStage=2` while `M1` runs monolithic `render_pixels`.)*

---

## 6. Web Learning Submission Materials (Due Monday, Dec. 28, 23:59)

### Representative Image
- **Desktop file**: `~/Desktop/ACG_Representative_Image_FinalScene_1080p.png` (`1920×1080`, 16:9, 2.5 MB lossless PNG, rendered with the full real-time pipeline `SVGF=2 + BVH SAH + Wave-14/15 Infra + Online Local-Light PCA T=60` on the S2 4-glass + 4-edge-light dynamic break scene).
- **Showcase Video**: `~/Desktop/ACG_FinalScene_4Glass_4EdgeLights_720p_30fps_FullOpt_H100_39fps.mp4` (`1280×720`, 30 fps, 6.0 s / 180 frames, 16 Mbps H.264, `39.0 FPS` median / `27.69 ms` p95 on H100 PCIe).
- **Visual Ablation Figure**: `~/Desktop/ACG_FinalScene_Ablation_2x2_720p.png` (2×2 visual comparison: Bare PT 2spp vs Transport+CV 2spp vs Final Full RT+PCA vs 256-spp GT).

### Project Highlight (English — Ready to Paste)

**Real-Time CUDA Path Tracing for Multi-Glass Billiards with Online Local-Light PCA and Hopper GPU Co-Design**

We built a from-scratch CUDA/C++17 path tracer for an interactive 16-ball billiards scene lit by four short-line mid-rail spotlights and an overhead softbox, featuring four refractive glass balls, metallic and lacquer finishes, and high-frequency diagonal woven felt. On a single NVIDIA H100 PCIe (0 RT Cores), our full system reaches **37.7–39.0 FPS at 1280×720** (`25.65–26.54 ms` median, `27.69–28.01 ms` p95, **37.76 dB PSNR** against 256-spp ground truth) in balanced 2-spp mode, and **48.6 FPS** (`20.58 ms`, **37.28 dB**) in 1-spp fast mode. Compared to a 32-spp naive CUDA path tracer (`1079.6 ms`, `36.39 dB`), the full pipeline runs **40.7× faster** while improving PSNR by **+1.37 dB**.

Three engineering components drive the speedup and visual stability:
1. **Strict Online Local-Light PCA on GPU**: Each `40×40` interior felt tile builds a per-channel low-rank basis over 413 enumerated local and edge light positions. At runtime, a 128-thread CTA-parallel Trim-3 Ridge/Cholesky solver with LOO-PRESS gating (`88 regs, 0B stack, 0 spills`) fits coefficients from just 56 anchors (`3.5%` of pixels), reconstructs accepted tiles through coalesced basis reads (`0.50 ms`), and overlaps with refractive glass tracing on a separate CUDA stream. Across the 4-glass 4-edge-light scene, online PCA cuts frame time by `13.2%` in real-time mode and `18.1%` at 32 spp with no visible tile seams (`seam ratio 0.970`).
2. **Shadow-Wake Disocclusion and Glass Anti-Flicker SVGF**: Moving balls under four edge spotlights create fast multi-directional shadows that naive temporal filters smear into dark trails. We combine closed-form 3D edge-light shadow-wake classification, direct/indirect split filtering, velocity-adaptive glass/ball temporal reprojection, and a two-pass sample-split dispatcher that separates high-spp refractive glass rays from opaque surface rays. Leave-one-out ablations show sample splitting gives a `1.52×` speedup, direct/indirect splitting adds `+3.05 dB`, 3D wake disocclusion adds `+1.95 dB`, and glass temporal guards cut glass-region RMSE by `41.5%`.
3. **Hopper `sm_90` Register Governance and Scheduling**: Profiling exposed severe local-memory spilling (`496–546 B`) and host penumbra sync gaps (`2.93 ms`). Moving per-sample lookup live ranges, governing per-kernel register caps (`255r` split / `168r` monolithic) with `MaxL1` carveouts, offloading penumbra updates to GPU, and adding SAH BallBVH reduced `Pass1` spills by `96%–98%`, cut `P2_Hot` spills to `0 B`, lowered host overhead to `0.11 ms`, and accelerated full-stack 4-glass rendering by `17.7%–19.1%` over our pre-infra CUDA baseline.

### Project Highlight (中文版 — 可直接提交)

**面向多玻璃球台球场景的 H100 实时路径追踪：严格在线局部光源 PCA 与 Hopper GPU 协同优化**

本项目从零实现了一套基于 CUDA/C++17 的实时物理路径追踪器。最终场景包含 16 颗多材质台球（其中 4 颗高透明/翡翠/琥珀折射玻璃球及多颗金属、木纹、石纹球）、高频斜向编织台布、四条库边中点短线聚光灯与顶面柔光主灯。在单张无 RT Core 的 NVIDIA H100 PCIe 上，最终全优化系统在 `1280×720` 动态开球场景下实现 **37.7–39.0 FPS**（Balanced 2spp 中位 `25.65–26.54 ms`，p95 `27.69–28.01 ms`，对比 256-spp 参考图 **PSNR 37.76 dB**），Fast 1spp 档位达 **48.6 FPS**（`20.58 ms`，**37.28 dB**）。相比同画质水准的 32-spp 朴素 CUDA 路径追踪（`1079.6 ms`，`36.39 dB`），端到端提速 **40.7 倍**且 PSNR 反超 **+1.37 dB**。

核心技术与完整消融结论如下：
1. **GPU 端严格在线局部光源 PCA 加速**：为每个 `40×40` 桌内台布瓦片基于 413 个局部与边灯位置离线构建逐通道低秩基；运行时仅追踪 56 个均匀锚点（占 3.5% 像素），通过 128 线程 CTA 并行 Trim-3 岭回归与 LOO-PRESS 残差门控（`88` 寄存器、`0 B` 栈帧、`0` 溢出）在线求系数并合并访存重建（求解耗时 `0.50 ms`），同时与玻璃折射队列跨流并发重叠。在最终场景中，在线 PCA 在实时档位净提速 `13.2%`，在 32 spp 无降噪档位净提速 `18.1%`，且瓦片边界无可见接缝（接缝梯度比 `0.970`）。
2. **四边灯 3D 阴影尾迹去鬼影与玻璃防闪烁 SVGF**：四向边灯下高速移动球体易引发暗影拖尾与玻璃闪烁。我们结合闭式 3D 边灯阴影尾迹检测、直接/间接光拆分滤波、速度自适应球体/玻璃时间重投影与两阶段样本拆分（将高 spp 玻璃射线与不透明表面解耦）。逐模块留一法（LOO）消融证实：两阶段样本拆分贡献 `1.52×` 提速，直接/间接拆分提升 `+3.05 dB` PSNR，3D 尾迹检测提升 `+1.95 dB` 并根除黑影拖尾，玻璃时间保护与自适应预算使玻璃区 RMSE 降低 `41.5%–45.4%`。
3. **Hopper `sm_90` 寄存器治理与全栈 Infra 优化**：针对 profiling 定位的寄存器溢出（`496–546 B`）与宿主机半影同步缺口（`2.93 ms`），通过收窄 `Pass1` 活跃区间、按内核定制寄存器上限与 `MaxL1` 配置、GPU 化半影网格更新及 SAH `BallBVH`，将 `Pass1` 溢出削减 `96%–98%`、`P2_Hot` 溢出清零、宿主机缺口压至 `0.11 ms`，在同序列三方对照中比优化前 CUDA 基线再提速 `17.7%–19.1%`。
