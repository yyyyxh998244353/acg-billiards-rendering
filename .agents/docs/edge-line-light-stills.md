# 四边线光源单帧试验（1.5× 球径，无球自发光）

- 日期：2026-12-17
- 分支：`feat/4k-static-precision`（起始提交 `65e4c53`）
- 产物目录：`outputs/edge-line-light/`（`outputs/` 被忽略，未提交）
- 结论：将四条库边上的 4 个点光源改为 4 条沿库边延伸的线光源（短边 `z ∈ [-0.58, 0.58] m`，长边 `x ∈ [-1.18, 1.18] m`，高度 `rail_top + 0.05 m`，每条线总强度保持 `gain = 0.75`）。1280×720、32 spp 第 30 帧平均亮度由 49.93 升至 63.06/255；四条木轨均匀照亮，台面硬长阴影变为柔和半影，金属球边缘出现连续的环形反光高光带。

## 1. 实现

- 渲染器：`outputs/_msvc_src_v14/render_live_v14_linelight.exe`（基于 v13 1.5× 球径版本修改 `scene.h`，MSVC `/O2 /std:c++17 /EHsc /utf-8 /TP /DACG_EDGE_LIGHT_GAIN=0.75f`）。
- `edge_line_sample(i, rng.next())` 在每条线光源上均匀采样，主表面用完整 BRDF NEE，二次反弹用漫反射 NEE。
- 渲染：1280×720、32 spp、第 30 帧（`frame30-ball150-relaxed-snapshot.txt`）、种子 1675113877，耗时 378.17 s。

## 2. 交付

- `outputs/edge-line-light/edge-line-light-frame30.png`（1280×720，32 spp）
- `outputs/edge-line-light/compare-point-vs-line.png`（四边点光源 vs 四边线光源上下对照）
