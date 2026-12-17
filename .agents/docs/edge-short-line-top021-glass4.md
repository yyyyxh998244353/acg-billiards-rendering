# 四边短线光 + 顶光 60%（gain=0.21）+ 额外两颗高透明玻璃球与 PCA 测试

- 日期：2026-12-17
- 分支：`feat/4k-static-precision`（起始提交 `c756713`）
- 产物目录：`outputs/edge-short-line-top021-glass4/`（`outputs/` 被忽略，未提交）
- 结论：在 v15 基础上将普通球 1 号和 14 号改为高透明玻璃球（`ior=1.45`、低吸收 `glass_absorption={0.06, 0.04, 0.06}`），并将顶面主光降为上一版的 60%（`ACG_MAIN_LIGHT_GAIN=0.21`，四边短线光保持 `0.75`）。1280×720、32 spp 第 30 帧平均亮度 61.69/255（上一版顶光 0.35 为 67.19）。复用逐格局部枚举光源 PCA 基做纯 `k+8` 采样判定（无深影掩码，阈值 0.10）：`k=20` 通过 **85.13%**（229/269），`k=40` 通过 **94.80%**（255/269，relL2 6.497%），`k=80` 通过 **98.88%**（266/269）。

## 1. 渲染与 PCA 结果

- 渲染器：`outputs/_msvc_src_v16/render_live_v16_glass4_top021.exe`（MSVC `/O2 /std:c++17 /EHsc /utf-8 /TP /DACG_EDGE_LIGHT_GAIN=0.75f /DACG_MAIN_LIGHT_GAIN=0.21f`）。
- 渲染耗时：1280×720（32 spp）370.56 s；640×360（32 spp）157.86 s。
- PCA 结果（269 候选瓦片，39 含球瓦片）：

| k | 通过 | 回退 | 通过率 | 通过格显示 relL2 |
|---:|---:|---:|---:|---:|
| 10 | 180 | 89 | 66.91% | 5.213% |
| 20 | 229 | 40 | 85.13% | 6.532% |
| 40 | 255 | 14 | 94.80% | 6.497% |
| 80 | 266 | 3 | 98.88% | 6.330% |

## 2. 交付

- `outputs/edge-short-line-top021-glass4/frame30-1280x720-32spp.png`
- `outputs/edge-short-line-top021-glass4/pca-fallback-map-k040-1280x720.png`
- `outputs/edge-short-line-top021-glass4/frame30-pca-k040-compare.png`
- `outputs/edge-short-line-top021-glass4/pca_results.json`
