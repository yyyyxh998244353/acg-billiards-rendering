# 四边短线光源场景：局部枚举光源 PCA 结果（大球第 30 帧）

- 日期：2026-12-17
- 分支：`feat/4k-static-precision`（起始提交 `c724979`）
- 产物目录：`outputs/edge-short-line-pca/`（`outputs/` 被忽略，未提交）
- 结论：复用逐格局部枚举光源 PCA 基（`outputs/ball150-pca-local/bases/`，308 格 × 405 局部单点光源，逐通道 SVD），在四边短线光源（0.24 m）大球第 30 帧（640×360、32 spp）上做纯 `k+8` 采样判定（无深影掩码，阈值 0.10）：`k=20` 通过 157/269（58.36%），`k=40` 通过 **217/269（80.67%）**（高于点光源版的 77.70%），`k=80` 通过 **259/269（96.28%）**；整格深影通过 2/2（100%）。短线光源柔化了阴影边界，进一步提高了 PCA 覆盖率。

## 1. 结果（269 候选瓦片，39 含球瓦片）

| k | 通过 | 回退 | 通过率 | 通过格显示 relL2 | 整格深影通过 |
|---:|---:|---:|---:|---:|---:|
| 10 | 84 | 185 | 31.23% | 7.023% | 0/2 |
| 20 | 157 | 112 | 58.36% | 9.251% | 2/2 (100%) |
| 40 | 217 | 52 | 80.67% | 9.594% | 2/2 (100%) |
| 80 | 259 | 10 | 96.28% | 9.564% | 2/2 (100%) |

## 2. 交付

- `outputs/edge-short-line-pca/pca-fallback-map-shortline-k040-1280x720.png`
- `outputs/edge-short-line-pca/frame30-shortline-pca-k040-compare.png`
- `outputs/edge-short-line-pca/pca-fallback-map-shortline-4k.png`
- `outputs/edge-short-line-pca/pca_shortline_results.json`
