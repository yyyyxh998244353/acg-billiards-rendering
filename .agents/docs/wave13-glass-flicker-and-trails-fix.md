# Wave-13: 玻璃球防闪烁与运动球/发光球拖尾修复报告 (`v1.2.0`)

- **分支**：`fix/glass-flicker-and-trails-v2`（基于 `main @ bf1d21e`）
- **改动文件**：`scene.h`、`svgf.h`、`svgf_cuda.cuh`、`render.cu`、`check_soft_intervals.cpp`
- **目标**：消除 `v1.1.1` 实时视频（`S1 Canonical`、`S2 LHF 4玻璃4边灯`、`S3 LHF 发光玻璃球`）中的玻璃球高频闪烁与运动球/发光球黑影及亮影拖尾，同时保证玻璃不发暗（`|Δμ|/μ <= 2%`）、折射不糊（`gl_grad_rat >= baseline`）且 CPU（scalar + NEON）↔ CUDA（`sm_90`/`sm_80`）SVGF `0-LSB` 一致。

## 1. 四个根因与对应改动

1. **G1 — 时域前玻璃 Firefly 保护 + `d_comb = dev_m` 修正 + 微滤波减法**（`svgf.h`、`svgf_cuda.cuh`）
   - 原问题：玻璃球单帧蒙特卡洛焦散火点（Firefly）直接拉高 `d_comb = 0.5*(dev_c + dev_m)` 导致 `alpha -> 1.0` 清空历史，并把极端尖峰写入 `next_hist` 引发跨帧闪白点；同时后置微滤波 Pass-A 存在冗余上限保护。
   - 修复：将 8 邻域 + 时域历史支撑的保色相 RGB 上限（`ff_cap = 2.0 * max(spatial_ref, hist_lum) + 0.04`）前移至运动玻璃 `reproject_moving_ball` / `gpu_reproject_moving_ball` 与静止玻璃 `clamp_glass_cur_3x3`，并在写入历史与计算 `d_comb` 前执行；将运动玻璃 `d_comb` 改为 `dev_m`，移除微滤波冗余 Pass-A 循环并将双边衰减收紧至 `hlen <= 2.5`。
2. **T3 — 无偏 Equiangular + 4× 偏移网格分层边灯采样**（`scene.h`，严格受 `edge_light_gain > 0.f` 编译期保护）
   - 在 `edge_light_direct` / `edge_light_direct_diffuse` 中采用精确 Kulla–Fajardo (2012) 等角采样（`t = h * tan(theta0 + u * dt)`），利用 `PathControl` 空闲 2-bit（`edge_wake_strat`，保持 `sizeof(PathControl) == 8`）在运动球尾迹像素上执行 `N=4` 无偏偏移网格分层采样 `U_k = (k+u)/4`（0 额外 RNG 消耗）。
   - 16,384 样本 Z 检验：`m_uni=1.027315`、`m_eq=1.026569 (Z=0.90)`、`m_st4=1.026261 (Z=1.17)`，方差由 `0.010107` 降至 `0.001108`（9.1×，0 额外光线）和尾迹处 `0.000020`（505×）。
3. **T2 — 3D 法线感知四边灯尾迹 + 消除谐波冻结 + Pass 2B 对齐**（`svgf.h`、`svgf_cuda.cuh`、`render.cu`）
   - 引入球半径感知 3D 锥段遮挡 `eval_edge_line_occ_frac_3d` 与法线感知 `init_edge_light_wake_eval`，避免内向 `CushionCloth` 被背面边灯淹没；将边灯尾迹覆盖至 `Felt`、`CushionCloth` 和 `Timber_Top`（`ny > 0.99`）。
   - 移除 `kDisWakeEdgePen` 的 `da=0.45, dlen<=3` 谐波冻结，改为干净 `DirectHist` 重置（`dlen=1`）+ `IndirectHist`（`hist_cap=4, alpha_floor=0.35`）；同步修复 Pass 2B Loop 2 回写与首帧 `has_prev` 对齐，实现 CPU↔CUDA `0-LSB` 一致。
4. **T1 + T1b — 发光玻璃球心点光直光解耦 + 库边 1-bounce 间接光失效环**（`scene.h`、`svgf.h`、`svgf_cuda.cuh`、`render.cu`，严格 `if constexpr (glass_core_light_enabled)`）
   - 共享静态拆分谓词 `is_direct_split_static_hit` / `is_direct_split_static_mesh_id`，将深度 0 发光球心点光推迟至当前帧 `additive_rgb`（`eval_glass_core_direct_static_pixel` / `eval_glass_core_direct_kernel`），不进入时域累积；`out_direct == nullptr`（128-spp GT / Raw MC）保持 0-LSB 不变。
   - 新增单源辅助 `moving_ball_static_safe_dilate_px`，仅在 `glass_core_light_enabled && stage == 2` 时将发光球移动失效环拓宽至 `0.35 m`，消除发光球撞击库边后 1-bounce 间接光被 75% 跳帧 `rt_amortize=5` + `alpha=0.05` 冻结导致的半圆残影（对 `S1`/`S2` 零指令、0-LSB 无影响）。

## 2. 构建选项与测量条件

- **实时参数**：与 `v1.1.1` 实时配置完全一致（`1280x720`/`1920x1080`, `2 spp`, `ACG_SVGF=2`, `LEVELS=2`, `FP16=1`, `DIRECT_SPLIT=4`, `STATIC_PENUMBRA=4`, `ADAPTIVE_LEVELS=5`, `BALL_REPROJ=5`, `RT_AMORTIZE=5`, `RT_DISOCCLUDE=2`, `GLASS_SPLIT=3`, `ANALYTIC_MODE=hybrid`, `STBN=1`, `RR_MODE=4`）。
- **CUDA 编译校验（`i1`）**：`nvcc -O3 -std=c++17 -gencode arch=compute_90,code=sm_90 -gencode arch=compute_80,code=sm_80 --use_fast_math -Xcompiler -fopenmp -DACG_CUDA_MIN_BLOCKS=3 -DACG_CUDA_FAST_MATH=1`（`S1` / `S2 -DACG_SCENE_LHF=1` / `S3 -DACG_SCENE_LHF=1 -DACG_GLASS_CORE_GAIN=0.22f` 均编译链接通过）。
- **全序列实渲条件**：因实测窗口 `i5`（H100×2）被队列占用、`i3`（H100×1）处于 `CG` 且账户 QOS `u10023` 限制 `gres/gpu:a100=0`，四支全序列实时视频在 `i4` 空闲 128 核 Xeon 8358 上以严格 IEEE-safe 编译选项（`g++ -O3 -std=c++17 -fopenmp -march=native`，不启用 `-ffast-math`）运行完全相同的 34 项实时参数生成，并以 PyAV `libx264` CRF 14 BT.709 `yuv420p +faststart` 封装；全部像素与 128-spp GT 及 `v1.1.1` 基线对照，证据归档于 `~/study/docs/acg-group-report/final-desktop-v1.2.0/v1_2_0_evidence/`。
- **未运行项（如实记录）**：`i5` H100 稳态 FPS 实测受集群队列占用暂未采集，待 H100 空闲后可复用 `h100_verify_and_render.py` 补测。

## 3. 定量对照结果（全序列 1280×720 2 spp vs 128-spp GT）

| 场景（代表帧） | 版本 | `ff15/f`（玻璃强闪烁） | `ff08/f` | `movGlFl` | `full RMSE` | `felt RMSE` | `cush RMSE` | `glass RMSE (bias / grad)` | `coh d04`（暗拖尾） | `coh b04`（亮拖尾） |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| **S1 Canonical** (`f27`, 91f) | `v1.1.1` | 3.6 | 14.3 | 0.02590 | 0.0052 | 0.0034 | 0.0049 | 0.0423 (`-2.0% / 0.84`) | 37 | 16 |
| **S1 Canonical** (`f27`, 91f) | **`v1.2.0`** | **1.7 (-53%)** | **10.4** | **0.02264 (-12.6%)** | **0.0050** | **0.0032** | **0.0047** | **0.0404 (`-2.1% / 0.85`)** | **32** | **13** |
| **S2 LHF 4玻璃4边灯** (`f65`, 180f) | `v1.1.1` | 11.0 | 21.8 | 0.03128 | 0.0196 | 0.0147 | 0.0213 | 0.0303 (`-1.0% / 0.77`) | 515 | 277 |
| **S2 LHF 4玻璃4边灯** (`f65`, 180f) | **`v1.2.0`** | **0.2 (-98.2%)** | **7.2 (-67%)** | **0.02558 (-18.2%)** | **0.0145 (-26.0%)** | **0.0109 (-25.9%)** | **0.0140 (-34.3%)** | **0.0286 (`-0.1% / 0.85 +10.4%`)** | **0 (-100.0%)** | **61 (-78.0%)** |
| **S3 LHF 发光玻璃球** (`f112`, 180f) | `v1.1.1` | 11.4 | 15.5 | 0.02526 | 0.0222 | 0.0204 | 0.0222 | 0.0244 (`-0.8% / 0.71`) | 5495 | 10984 |
| **S3 LHF 发光玻璃球** (`f112`, 180f) | **`v1.2.0`** | **0.0 (-100.0%)** | **2.0 (-87%)** | **0.01901 (-24.7%)** | **0.0148 (-33.3%)** | **0.0112 (-45.1%)** | **0.0152 (-31.5%)** | **0.0217 (`-0.8% / 0.77 +8.5%`)** | **0 (-100.0%)** | **63 (-99.4%)** |

128 核 Xeon (`i4`) 渲染耗时（IEEE-safe，仅作 CPU 渲染参考，不代表 H100）：`02a` 720p 91f 稳态 `17.26 ms/f`（总计 2.09s）、`02b` 1080p 91f 稳态 `36.85 ms/f`（4.27s）、`03` 720p 180f 稳态 `53.51 ms/f`（9.66s）、`04` 720p 180f 稳态 `64.37 ms/f`（11.49s）。

## 4. 验证范围

- `check_soft_intervals.cpp`（`-O2 -DACG_CUDA_EMU`，含 `W11-1..W11-6` 与新增 `W13-1..W13-4`）：全部通过，CPU↔CUDA SVGF `0-LSB` 对齐（覆盖 `sp=3|4`、`lvl=0|2`、空间变化 `CushionCloth`/`Felt`、静止玻璃、`additive_rgb`）。
- LHF 与 LHF+Glow 独立回归（ASan + UBSan）：`W13-2` 等角/分层无偏 Z 检验通过、`W13-4` 跨 618 静态 + 12 球体射线 `< 1e-4` 能量守恒且 `0` RNG 漂移。
- `test_live_physics.py`：41 passed（1 skipped）。
- 实封装 MP4 逐帧解码目检：全部 4 支视频前后 3× 放大 5 帧对比条与全盘误差图确认无残留火点与暗/亮拖尾。
