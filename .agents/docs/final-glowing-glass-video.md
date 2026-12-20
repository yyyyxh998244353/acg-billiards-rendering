# 移动发光透明球场景：鲁棒 Trim-3 严格在线 PCA 46 帧视频

- 日期：2026-12-19
- 分支：`feat/4k-static-precision`（起始提交 `4c49504`）
- 产物目录：`outputs/final-glowing-glass-video/`（同步交付至 `pca_online/results/`）
- 结论：在 1 号高透明玻璃球中心放置移动点光源（`gain=0.22`，暖白发光核半径 `0.22 R`）并补全玻璃折射路径 `trace_bounce_loop` 的边光/中心光漫反射 NEE；完整复用已有的 308 个局部枚举光源 PCA 基（未重训），采用**鲁棒去极值 Trim-3 严格在线 PCA**（`k=20`，56 个 8×7 含边均匀采样点，剔除残差最大的 3 个 firefly 异常点后用 53 个内点重解，Ridge `λ=2e-3`，`th=0.040`，无去块滤波，跳过贴库边外圈与含球格）处理全部 46 帧（640×360、30 FPS、32 spp）。

## 46 帧汇总指标

| 指标 | 直接路径追踪 | 鲁棒 Trim-3 严格在线 PCA |
|---|---:|---:|
| 桌内候选瓦片总数（46 帧） | 9,434 | 9,434 |
| 桌内 PCA 通过率 | — | **62.91%**（5,935 / 9,434） |
| 通过格真实显示 relL2 | 0%（参考） | **3.038%** |
| 桌内台布射线节省 | — | **54.10%** |
| 桌内台布平均耗时 / 加速比 | 64.55 s/帧 | **29.63 s/帧（2.18× 加速）** |
| 整帧综合加速比 | 1.00× | **1.24×** |

## 交付

- `pca_online/results/pca-glowing-glass.webp`（46 帧鲁棒 Trim-3 严格在线 PCA 视频）
- `pca_online/results/source-glowing-glass.webp`（46 帧直接路径追踪源视频）
- `pca_online/results/efficiency-glowing-glass.png`（46 帧效率对比图）
- `scene.h`（已同步 v17 透明球中心点光源与玻璃折射路径边光 NEE）
- `pca_online/fit_glowing_glass.py`
