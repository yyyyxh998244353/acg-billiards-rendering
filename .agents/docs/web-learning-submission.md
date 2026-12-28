# Web Learning Submission & Spotlight Showcase Package

- **Course**: Tsinghua Advanced Computer Graphics (ACG 2026)
- **Authors**: 杨鑫和 (Xinhe Yang) & 刘海峰 (Haifeng Liu)
- **Deadline**: Monday, Dec. 28, 23:59 (one `.zip` per team containing 1 SIGGRAPH-style landscape Representative Image + 1 Project Highlight text file `<= 100 words`)

---

## 1. Representative Image Candidates (Clean, Zero Text Overlays)

1. **Minimal 2-Panel SIGGRAPH Teaser (`3200×1200`, classic 8:3 landscape)** — uncut 4K 4-glass + 4-LED table on the left paired with a 4K Cauchy rainbow-dispersion glass macro on the right, separated by one clean white seam:
   - Desktop: `~/Desktop/ACG_Representative_Image_SIGGRAPH_Teaser.png`
   - Demo archive: `~/work/docs/acg-billiards-rendering/spotlight-demo/representative_image_siggraph.png`
2. **Pure 4K Single-Frame Hero (`3840×2160`, 4096-spp unbiased reference)**:
   - Desktop: `~/Desktop/ACG_Wave23_Representative_Image_PBR_4K.png`

---

## 2. Project Highlight (`<= 100 words`, Official Web Learning `.txt`)

### English (92 words — verified under 100-word limit, zero internal jargon)

```text
We built a zero-mesh C++/CUDA billiards path tracer with 16 procedural balls, 4 glass balls, woven felt, and 4 edge LEDs. On one NVIDIA H100 at 720p, our real-time wavefront engine runs at 62.5 FPS (47.20 dB vs 4096-spp reference), 92.2 FPS fast, and 152.0 FPS overhead-lit: 67x faster than unoptimized 32-spp GPU (3.3x to 4.9x over 2-spp). Core techniques combine Arvo control variates, penumbra gating, variance adaptive sampling, 1.12 ms neural and SVGF denoising, online 24x24 feathered PCA (2.67x felt speedup at 32 spp), dispersion, subsurface scattering, volumes, and CCD physics.
```

### 中文对应版（供课堂 Spotlight 展示参考）

我们从零手写了一套零外部网格、零外部贴图的 C++/CUDA 物理台球路径追踪器，包含 16 颗程序化多材质球、4 颗折射玻璃球、斜向编织台布与 4 条物理边灯。在单卡 NVIDIA H100 上，720p 实时波前光追引擎默认平衡档达 **62.5 FPS**（对比 4096-spp 参考图 47.20 dB），极速档 **92.2 FPS**，经典顶光场景 **152.0 FPS**，较未优化 32-spp GPU 提速 **67×**（较未优化 2-spp GPU 快 3.3–4.9×）。核心方法融合了 Arvo 控制变量、半影门控软阴影、方差自适应采样、1.12 ms 抗拖影时空与轻量神经降噪、32-spp 严格在线 24×24 重叠羽化 PCA（台布提速 2.67×，移动发光球零重训提速 2.41×），以及光谱色散、分通道次表面散射、体积烟雾与连续碰撞物理仿真。

---

## 3. Verified Public Metrics (Apples-to-Apples, Separate Scopes Kept Explicit)

| Track | Scene & Hardware | Baseline | Final Result | Key Evidence |
|---|---|---|---|---|
| **Real-Time Path Tracing** | 4-Glass + 4-LED · 720p · Single H100 (0 RT Cores) | Unoptimized GPU: `0.90 FPS` (32 spp) / `18.9 FPS` (2 spp) | **62.5 FPS** balanced (`16.0 ms`, `47.20 dB`) · **92.2 FPS** fast (`10.8 ms`) | 13 zero-spill wavefront kernels + dual streams + 1.12 ms anti-trail SVGF/neural denoiser (`ACG_Wave25_S2_PBR_4Glass_4LEDs_720p_H100_RealTime.mp4`) |
| **Real-Time Path Tracing** | Classic Overhead-Lit · 720p · Single H100 | Initial 8-core CPU `0.8 FPS` (2 spp) / Initial GPU `34.2 FPS` (2 spp) | **111.6 – 152.0 FPS** | 200×+ over initial CPU, 3.3–4.4× over initial GPU |
| **Strict Online 24×24 PCA** | 46-frame 32-spp dynamic break (`640×360`, `pca_online/`) | Full 400 px/tile × 32 spp (`12,800` paths/tile) | **2.67×** felt ray speedup (`80.70%` accept, `2.671%` relL2, `0.611/255` AA seam grad) | `24×24` halo + `k=28` + `new90_24` (90 px/tile, `-77.5%` rays) + Trim-3 + `Ridge=2e-4` + `2 px` feather; moving glowing glass ball zero-retrain: **2.41×** felt (`75.46%` accept, `2.839%` relL2) |
| **Variance Adaptive & Penumbra** | 16-spp equal-time ablation (`adaptive_sampling.h`, `penumbra_grid.h`) | Uniform 16-spp allocation | Dark-edge RMSE **-29.1%** (ball rim **-25.0%**, full **-10.8%**) · **51.4%** tiles skip shadow rays | Falsified luminance-guided allocation (worsens dark edges **+29.2%**) |

---

## 4. Plain-Language Technical Highlights (Both Teammates Unified)

1. **先用公式算大头 + 永远晒得到的区域免查影子**：矩形顶灯先假设反光与角度无关积出大头，再用随机采样补小残差（Arvo 控制变量，台布噪点降 8 倍、完全无偏）；木轨离线证明零遮挡免查影子，台面用半影门控 8×8 凸包跳过 51.4% 阴影射线并用 1D 区间算软半影。
2. **先探方差再砸光线（并证伪按亮度分配）**：平坦台布不需要和阴影边缘发一样多的光线。先用 2 spp 探针算方差，把预算按标准差集中到球边与暗影，等耗时下暗边误差降 29.1%；同时对照实验证伪了“越亮越多分”的直觉（暗边反而恶化 29.2%）。
3. **32-spp 严格在线 24×24 重叠羽化 PCA（绿台布省掉 77.5% 光线）**：离线在 24×24 重叠窗口用 413 个局部光练出 28 维低秩基；在线每块只追 90 点（48 边界 + 42 内部），剔除 3 个萤火虫极值后以 `Ridge=2e-4` 重建，相邻块靠 2 像素重叠渐隐无缝拼接。台布提速 2.67 倍（移动发光球零重训提速 2.41 倍），保住斜向织纹且接缝肉眼难辨。
4. **紧盒子原地更新 + 玻璃球不赌 4% 抽签**：16 颗球散开后按包围盒表面积精切，94% 帧原地更新不重建，省掉 99% 多余撞球测试；玻璃球进出界面固定拆成最多 4 条路一起算，彻底消灭小概率抽签导致的白点闪烁。
5. **GPU 零溢出按活拆小队 + 双流并行**：把撑爆寄存器的大函数拆成 13 个轻量小函数并双流并行（边灯着色、焦散追踪与主光线重叠），彻底消除显存溢出，将 4 玻璃 + 4 边灯 720p 推至 62.5–92.2 FPS。
6. **高速滚球零黑尾 + 微秒级零穿模仿真**：几何解析算出 4 条边灯影子扫过区并清空旧历史，配合 1.12 ms 轻量神经网络降噪消除拖影；开球碰撞解二次方程精确到微秒级接触瞬间，高速零穿模。
7. **物理光学全家桶 + 实时交互**：3D 随机游走分通道次表面散射（象牙暖红、翡翠翠绿）、柯西波长彩虹色散、Woodcock 无偏非均匀巧克粉体积烟雾、三阶半透明雕花影、薄透镜景深、Sobel 卡通描边，以及双引擎交互展示。

---

## 5. Clean Showcase Assets

- Page-1 ultra-minimal editorial chart: `~/Desktop/ACG_Spotlight_Page1_Overview.png`
- Interactive local webpage demo: `~/work/docs/acg-billiards-rendering/spotlight-demo/index.html`
- Real-time H100 62.5 FPS video: `~/Desktop/ACG_Wave25_S2_PBR_4Glass_4LEDs_720p_H100_RealTime.mp4`
