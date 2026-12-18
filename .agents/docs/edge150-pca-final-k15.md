# 最终严格在线 PCA 方案（k=15，30 采样点，跳过贴库边外圈）

- 日期：2026-12-18
- 分支：`feat/4k-static-precision`（起始提交 `07b6775`）
- 产物目录：`outputs/edge150-pca-final-k15/`（`outputs/` 被忽略，未提交）
- 结论：采用边灯加权（边灯 4×、其余局部光 0.5×，去顶灯）+ 2×2 Box AA + 静态遮挡 + 精确倾斜相机射线对齐的局部枚举光源 PCA 基；跳过最外圈贴库边的 64 个瓦片与 39 个含球瓦片，仅在桌内 205 个候选瓦片上运行**严格在线 PCA**（`k=15`，6×5 含边均匀 **30 个采样点**，岭回归 `λ=1e-4`，2 px 接缝去块，阈值 `0.08`）。结果：**189/205（92.20%）** 通过 PCA（仅光追 7.5% 像素），16 格回退，通过格真实显示 relL2 仅 **3.423%**，实际效果图干净无库边伪影。

## 交付

- `outputs/edge150-pca-final-k15/pca-map-k15-interior-1280x720.png`（成功/失败/外圈/含球分布图）
- `outputs/edge150-pca-final-k15/frame30-k15-interior-strict-online.png`（严格在线 PCA 实际效果图）
- `outputs/edge150-pca-final-k15/compare-rt-vs-k15-interior.png`（直接光追 vs 严格在线 PCA 左右对照）
- `outputs/edge150-pca-final-k15/stats.json`
