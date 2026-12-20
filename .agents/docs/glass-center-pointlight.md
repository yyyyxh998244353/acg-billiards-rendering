# 透明玻璃球中心点光源效果试验（单帧 1280×720）

- 日期：2026-12-18
- 分支：`feat/4k-static-precision`（起始提交 `573edda`）
- 产物目录：`outputs/glass-center-pointlight/`（`outputs/` 被忽略，未提交）
- 结论：在高透明玻璃球（1 号球，`ior=1.45`，低吸收）正中心放置点光源（暖白 `(1.0, 0.92, 0.72)`，`gain=0.22`）及可见小发光核心（半径 `0.22 R`），同时在玻璃折射路径 `trace_bounce_loop` 中补上边光与中心点光的二次漫反射 NEE。1280×720、32 spp 效果图清晰呈现出透明球内部折射的中心发光核心、柔和自然的台面放射状照明与旁侧白球阴影；且其余三颗玻璃球（6/9/14 号）也因折射路径补上边光 NEE 而变得通透明亮。

## 实现与交付

- 渲染器：`outputs/_msvc_src_v17/render_live_v17_glasscore.exe`（MSVC `/O2 /std:c++17 /EHsc /utf-8 /TP /DACG_EDGE_LIGHT_GAIN=1.50f /DACG_MAIN_LIGHT_GAIN=0.21f /DACG_GLASS_CORE_SLOT=1 /DACG_GLASS_CORE_GAIN=0.22f`）。
- 渲染耗时：715.90 s（1280×720，32 spp，种子 1675113877），平均亮度 78.81/255。
- 交付：`outputs/glass-center-pointlight/glass1-pointlight-1280x720-32spp.png`（全图）、`glass1-pointlight-closeup.png`（局部放大）。

## 发光球周围 PCA 泛化测试（复用原基，未重训）

- 在 640×360、32 spp 源帧上直接复用已有的 308 个局部枚举光源 PCA 基（`outputs/final-pca-video/bases/`，完全未针对新发光球重训），运行严格在线重建（`k=20`，56 点，`th=0.06`，`Ridge=2e-3`，无去块）：
  - **全桌桌内通过率**：**134 / 205（65.37%）**，通过格显示 relL2 **2.843%**；
  - **发光球周围 ±3 格（共 22 个候选格）**：**7 / 22（31.8%）** 通过 PCA（发光球正下方光晕最亮的 `(20,13),(21,13),(22,13)` 全部通过，真实误差 2.77%–4.02%），而白球后方的锐利放射阴影格与最陡 `1/r²` 梯度边界格自动回退光追，4× 局部放大对照几乎与直接光追无肉眼差异。
- 交付：`outputs/glass-center-pointlight/pca-map-1280x720.png`、`compare-glowing-ball-zoom.png`、`pca-online-k20-s56.png`。
