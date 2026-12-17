# 四边短线光源单帧试验（长度 0.24 m ≈ 2× 球洞直径）

- 日期：2026-12-17
- 分支：`feat/4k-static-precision`（起始提交 `44f2208`）
- 产物目录：`outputs/edge-short-line-light/`（`outputs/` 被忽略，未提交）
- 结论：将四边线光源缩短为位于四条库边中点的短线光源（半长 `0.12 m`，总长 `0.24 m` ≈ 2× 球洞直径；球洞 `pocket_throat=0.056 m`、`side_mouth_half=0.064 m`）。1280×720、32 spp 第 30 帧平均亮度 51.67/255（与点光源版 49.93 接近）；保留了四边中点聚光氛围，同时把锐利硬阴影柔化为自然半影，木轨与金属球上呈现短灯管状高光。

## 1. 实现与交付

- 渲染器：`outputs/_msvc_src_v15/render_live_v15_shortline.exe`（`edge_line_half_x = edge_line_half_z = 0.12f`，`gain = 0.75`，1.5× 球径，无球自发光）。
- 渲染耗时：352.51 s（1280×720，32 spp，种子 1675113877）。
- 交付：`outputs/edge-short-line-light/edge-short-line-light-frame30.png`。
