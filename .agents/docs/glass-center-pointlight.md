# 透明玻璃球中心点光源效果试验（单帧 1280×720）

- 日期：2026-12-18
- 分支：`feat/4k-static-precision`（起始提交 `573edda`）
- 产物目录：`outputs/glass-center-pointlight/`（`outputs/` 被忽略，未提交）
- 结论：在高透明玻璃球（1 号球，`ior=1.45`，低吸收）正中心放置点光源（暖白 `(1.0, 0.92, 0.72)`，`gain=0.22`）及可见小发光核心（半径 `0.22 R`），同时在玻璃折射路径 `trace_bounce_loop` 中补上边光与中心点光的二次漫反射 NEE。1280×720、32 spp 效果图清晰呈现出透明球内部折射的中心发光核心、柔和自然的台面放射状照明与旁侧白球阴影；且其余三颗玻璃球（6/9/14 号）也因折射路径补上边光 NEE 而变得通透明亮。

## 实现与交付

- 渲染器：`outputs/_msvc_src_v17/render_live_v17_glasscore.exe`（MSVC `/O2 /std:c++17 /EHsc /utf-8 /TP /DACG_EDGE_LIGHT_GAIN=1.50f /DACG_MAIN_LIGHT_GAIN=0.21f /DACG_GLASS_CORE_SLOT=1 /DACG_GLASS_CORE_GAIN=0.22f`）。
- 渲染耗时：715.90 s（1280×720，32 spp，种子 1675113877），平均亮度 78.81/255。
- 交付：`outputs/glass-center-pointlight/glass1-pointlight-1280x720-32spp.png`（全图）、`glass1-pointlight-closeup.png`（局部放大）。
