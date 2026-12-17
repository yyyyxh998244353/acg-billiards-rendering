# 四边短线光 200%（gain=1.50）+ 顶光 0.21 + 4 玻璃球与 PCA（k=40, 60 采样点）

- 日期：2026-12-17
- 分支：`feat/4k-static-precision`（起始提交 `f9172ec`）
- 产物目录：`outputs/edge150-top021-glass4/`（`outputs/` 被忽略，未提交）
- 结论：将四边短线光强度调至原来的 200%（`ACG_EDGE_LIGHT_GAIN=1.50`，顶光保持 `0.21`，1.5× 球径，4 颗玻璃球 1/6/9/14），渲染直接光线追踪图（1280×720 与 640×360，32 spp，平均亮度 75.91/255）。在 640×360 源上使用局部枚举光源 PCA 基，按 `k=40`、每格采样 `60` 个点（阈值 0.08，无深影强制掩码）处理：118/269（43.87%）候选格通过 PCA，151 格回退路径追踪，通过格 relL2 4.788%，无明显波纹伪影，库边与阴影边界被正确拦截回退。

## 交付

- 直接光线追踪图：`outputs/edge150-top021-glass4/frame30-1280x720-32spp.png`（1280×720，32 spp）与 `source-640x360-32spp.png`（640×360，32 spp）
- PCA 处理后图：`outputs/edge150-top021-glass4/frame30-pca-k040-s60.png`（640×360）
- 成功/失败分布图：`outputs/edge150-top021-glass4/pca-fallback-map-k040-s60.png`
- 左右对照图：`outputs/edge150-top021-glass4/compare-rt-vs-pca-k040-s60.png`
