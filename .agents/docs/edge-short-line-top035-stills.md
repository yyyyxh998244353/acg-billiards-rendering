# 四边短线光源 + 较弱顶面主光单帧试验（1.5× 球径）

- 日期：2026-12-17
- 分支：`feat/4k-static-precision`（起始提交 `ea6bb26`）
- 产物目录：`outputs/edge-short-line-top035/`（`outputs/` 被忽略，未提交）
- 结论：在四边短线光源（0.24 m，`ACG_EDGE_LIGHT_GAIN=0.75`）基础上开启较弱的顶面主面光（`ACG_MAIN_LIGHT_GAIN=0.35`）。1280×720、32 spp 第 30 帧平均亮度由 51.67 升至 67.19/255（顶光贡献约 +15.5，弱于四边短线光主导）；四边中点短灯管氛围保留，同时金属球（铜/铬/钢/黄铜/蓝铝）表面出现清晰的大面积顶灯倒影与金属质感。

## 1. 实现与交付

- 渲染器：`outputs/_msvc_src_v15/render_live_v15_shortline_top035.exe`（MSVC `/O2 /std:c++17 /EHsc /utf-8 /TP /DACG_EDGE_LIGHT_GAIN=0.75f /DACG_MAIN_LIGHT_GAIN=0.35f`）。
- 渲染耗时：312.53 s（1280×720，32 spp，种子 1675113877）。
- 交付：`outputs/edge-short-line-top035/edge-short-line-top035-frame30.png`。
