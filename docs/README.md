# 实验配图与报告索引

本目录收录 PCA 加速项目完整演进报告所用的 12 张关键阶段实验图。完整文字报告见：

- **[完整技术报告与实验演进全记录](../.agents/docs/pca-complete-journey-report.md)**（推荐先读）
- 70 采样点边界加权改进报告：[pca-s70-border-sampling-report.md](../.agents/docs/pca-s70-border-sampling-report.md)
- 24×24 重叠 + 羽化 + k=28 改进报告：[pca-24x24-overlap-k28-report.md](../.agents/docs/pca-24x24-overlap-k28-report.md)
- 24×24 下不同采样布局对比报告：[pca-24x24-sampling-layouts-report.md](../.agents/docs/pca-24x24-sampling-layouts-report.md)
- **项目经历（含 PCA 前后对比图）**：[project-experience-pca.md](../.agents/docs/project-experience-pca.md)
- **实现级技术报告**（可复现的完整实现细节、公式、参数与排错）：[pca-final-implementation-report.md](../.agents/docs/pca-final-implementation-report.md)
- 46 帧视频最终报告：[final-pca-video-report.md](../.agents/docs/final-pca-video-report.md)
- 移动发光透明球 46 帧视频报告：[final-glowing-glass-video.md](../.agents/docs/final-glowing-glass-video.md)
- 透明球中心点光源试验：[glass-center-pointlight.md](../.agents/docs/glass-center-pointlight.md)

## 配图清单

| 编号 | 文件 | 对应阶段 |
|---|---|---|
| 01 | `figures/01-v1-vs-clean-fallback-map.png` | 阶段一：清洁均值重标定后的回退分布图 |
| 02 | `figures/02-metal-reflection-diagram.png` | 阶段二：金属球可见盘面反射去向解析 |
| 03 | `figures/03-metal-edge-vs-overhead.png` | 阶段二：边光 vs 加顶光的金属球反光对照 |
| 04 | `figures/04-ball150-shortline-top021-glass4.png` | 阶段二：1.5× 球径 + 短线光 + 4 玻璃球效果图 |
| 05 | `figures/05-aa-quadtree-compare-2x2.png` | 阶段四：5 种抗锯齿/遮挡模式四叉树对比 |
| 06 | `figures/06-camray-fix-98pct-map.png` | 阶段四：修复倾斜相机射线后的 98.98% 覆盖图 |
| 07 | `figures/07-strict-online-k40-vs-k15.png` | 阶段四：严格在线 k=40 震荡 vs k=15 稳定 |
| 08 | `figures/08-weighted-k20-s56-final.png` | 阶段四：边灯加权 k=20/56 点最终效果图 |
| 09 | `figures/09-glass1-pointlight-closeup.png` | 阶段五：透明球中心点光源局部放大 |
| 10 | `figures/10-robust-trim3-th040-grid.png` | 阶段五：鲁棒 Trim-3 th=0.040 网格分布 |
| 11 | `figures/11-efficiency-no-glow.png` | 最终：无发光球 46 帧效率对比图 |
| 12 | `figures/12-efficiency-glowing-glass.png` | 最终：移动发光球 46 帧效率对比图 |
| 13 | `figures/13-main-old56-vs-new70-full.png` | 70 点改进：默认角 旧 56 点 vs 新 70 点全图对比 |
| 14 | `figures/14-main-old56-vs-new70-zoom4x.png` | 70 点改进：默认角 4× 局部放大对比 |
| 15 | `figures/15-glow-old56-vs-new70-full.png` | 70 点改进：发光球 旧 56 点 vs 新 70 点全图对比 |
| 16 | `figures/16-glow-old56-vs-new70-zoom4x.png` | 70 点改进：发光球 4× 局部放大对比 |
| 17 | `figures/17-main-residual-x8-old-vs-new.png` | 70 点改进：默认角残差放大图（×8） |
| 18 | `figures/18-glow-residual-x8-old-vs-new.png` | 70 点改进：发光球残差放大图（×8） |
| 19 | `figures/19-s70-efficiency-main.png` | 70 点改进：默认角 46 帧效率图 |
| 20 | `figures/20-s70-efficiency-glow.png` | 70 点改进：发光球 46 帧效率图 |
| 21 | `figures/21-border-error-old-vs-new.png` | 70 点改进：四组视频边界误差对比柱状图 |
| 22 | `figures/22-main-s70-f30-grid.png` | 70 点改进：默认角第 30 帧 PCA 成功/失败网格图 |
| 23 | `figures/23-glow-s70-f30-grid.png` | 70 点改进：发光球第 30 帧 PCA 成功/失败网格图 |
| 24 | `figures/24-main-24x24-k28-full.png` | 24×24 重叠+k=28：默认角全图对比（RT / s70 / 新方案） |
| 25 | `figures/25-main-24x24-k28-zoom4x.png` | 24×24 重叠+k=28：默认角 4× 局部放大 |
| 26 | `figures/26-glow-24x24-k28-full.png` | 24×24 重叠+k=28：发光球全图对比 |
| 27 | `figures/27-glow-24x24-k28-zoom4x.png` | 24×24 重叠+k=28：发光球 4× 局部放大 |
| 28 | `figures/28-main-24x24-k28-grid.png` | 24×24 重叠+k=28：默认角第 30 帧网格图 |
| 29 | `figures/29-glow-24x24-k28-grid.png` | 24×24 重叠+k=28：发光球第 30 帧网格图 |
| 30 | `figures/30-seam-metrics-k28.png` | 24×24 重叠+k=28：接缝指标（接缝梯度误差/通过率/relL2）对比 |
| 31 | `figures/31-layout-compare-main-zoom.png` | 采样布局对比：默认角 9 宫格 3× 放大 |
| 32 | `figures/32-layout-compare-glow-zoom.png` | 采样布局对比：发光球 9 宫格 3× 放大 |
| 33 | `figures/33-layout-compare-main-full.png` | 采样布局对比：默认角全图 |
| 34 | `figures/34-layout-compare-glow-full.png` | 采样布局对比：发光球全图 |
| 35 | `figures/35-layout-metrics.png` | 采样布局对比：通过率/relL2/AA 梯度误差/加速比 |
| 36 | `figures/36-before-after-pca.png` | **PCA 前后对比图**（左：直接路径追踪；右：严格在线 PCA + 24×24 重叠羽化；含 4× 放大） |
