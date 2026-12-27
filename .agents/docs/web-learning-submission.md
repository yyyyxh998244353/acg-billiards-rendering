# Web Learning Submission Package: Representative Image & Project Highlight

Deadline: Monday, Dec. 28, 23:59 (one submission per team).

## 1. Representative Image

- Primary upload (4K lossless master, `3840x2160`, `5.2 MiB`):
  - Desktop copy: `~/Desktop/ACG_Wave23_Representative_Image_PBR_4K.png`
  - Archive copy: `~/work/docs/acg-billiards-rendering/web-learning-submission/Representative_Image_4K.png`
- Compact fallback if Web Learning caps image size under `5 MB` (`1920x1080`, `1.7 MiB`):
  - Archive copy: `~/work/docs/acg-billiards-rendering/web-learning-submission/Representative_Image_1080p.png`
- Rendering specification (Final PBR Scene `S2`): `4096-spp` unbiased studio path-traced still (`16 x 256-spp` float32 linear-HDR passes fused with multi-pass outlier rejection, `64M` effective caustic photons, energy ratio `0.999690`, zero spatial blur). Shows all 16 multi-material balls (`1.5x` physical radius: copper, chrome, steel, brass, wood, stone, lacquer, plus 4 refractive glass balls in crystal-clear, emerald, and amber), diagonal woven felt relief normals, and 4 physical mid-rail short-line LEDs plus the overhead softbox.

---

## 2. Project Highlight (English, Standard Version, Ready to Paste)

**Real-Time Multi-Glass Billiards Path Tracing: Hopper Wavefront Co-Design, Neural+SVGF Denoising, and Strict Online Local-Light PCA**

We built a from-scratch C++17/CUDA physically based path tracer and interactive rigid-body billiards studio for a demanding multi-material table scene: 16 balls (`1.5x` radius, including 4 refractive glass balls and metallic/lacquer/wood/stone finishes), high-frequency diagonal woven felt, 4 physical mid-rail short-line LED spotlights, an overhead softbox, and a moving luminous-core glass ball variant.

On a single NVIDIA H100 PCIe (`sm_90`, 0 RT Cores) at `1280x720`, our frozen Wave-25 real-time engine runs at **61.3-62.5 FPS** (`16.01-16.31 ms` median, `p95 = 17.19-17.29 ms`, **47.20 dB PSNR** vs 4096-spp unbiased reference) in default `balanced` mode (`4` base / `56` glass / `32` ball spp, `1M` caustic photons), **92.2 FPS** (`10.84 ms`, **46.59 dB**) in `fast` mode, and **34.2 FPS** (`29.23 ms`, **47.56 dB**) in `hq` mode (`8` base / `160` glass / `48` ball spp). On canonical lighting (`S1`), the same engine reaches **111.6 FPS** (`balanced`) and **152.0 FPS** (`fast`). Compared to our earlier 255-register megakernel on 64-spp raw unbiased Monte Carlo (`2050 ms`), the wavefront kernel executes **4.48x faster** (`457 ms`) while matching unbiased energy conservation.

Our team combined four complementary algorithmic and systems contributions:

1. **Strict Online Local-Light PCA with 24x24 Overlapping Halo Bases (`pca_online/`)**: For each of 308 interior `20x20` felt tiles, we train a per-channel low-rank SVD basis (`k = 28`, `57 MiB` total) on a `24x24` overlapping halo window (`2 px` halo) using 413 physically aligned local and edge light positions (12 edge-lamp points weighted `4.0x`, 1 fill light and 400 7-shell clamped local lights weighted `0.5x`) with `2x2` Box AA and exact tilted-camera (`camera_receiver`) alignment. At runtime in inverse-Reinhard linear space, each candidate tile traces only **90 sampled pixels** (`new90_24`: 48 border + 42 interior, saving `77.5%` of rays on accepted tiles), fits coefficients with **Trim-3 robust ridge regression** (`lambda = 2e-4`, eliminating firefly rejections and `-0.7/255` ridge dark-bias) under a strict online residual gate (`srel <= 0.047`), and blends predictions across the `4 px` overlap strip via separable `2 px` feathering (`alpha = [0, 0.5, 1..1, 0.5, 0]`) so diagonal felt weave stays sharp without deblock blur. Across 46 dynamic break frames (`640x360`, 32 spp, zero retraining across three break angles and the moving luminous glass ball), online PCA achieves **80.70% acceptance / 2.671% relL2 / 2.67x felt ray speedup** (`1.29x` full-frame) on the main scene and **75.46% / 2.839% / 2.41x felt** (`1.26x` full-frame) on the glowing-glass scene, with `0.601-0.688 / 255` AA tile-boundary gradient error. We also implemented an opt-in 128-thread CTA-parallel GPU Trim-3 Cholesky/LOO-PRESS solver (`80` registers, `0` spill, `0.50 ms`).
2. **Zero-Spill 13-Kernel Hopper `sm_90` Wavefront Path Tracer**: To overcome 255-register megakernel occupancy limits (`12.5%` occupancy with local-memory spills), we split transport into 13 specialized Structure-of-Arrays wavefront kernels (`WfGenIsD0` fused primary gen+isect, `WfFastFelt 80-84r`, `WfGlass 96r`, `WfShEdge/WfShOvh 96r`, `WfOpqBnc 114-128r`, `WfIsBnc 151r`, all **0/0 bytes spill** across `S1`/`S2`/`S3`). Device-side bounce scheduling eliminates host syncs, warp-matched atomic compaction (`__match_any_sync`) prevents Hopper ITS divergence, and dual-stream execution overlaps analytic/baked 4-LED direct shading, 7D Owen-Sobol `1M`-photon primary/secondary caustics, and depth-0 path tracing.
3. **Unbiased Multi-Glass and Four-LED Light Transport**: We pair analytic + MIS 4D-DoF baked 4-LED direct illumination, ceiling/grille-skipping inline edge-lamp visibility, decoupled normal-weighted 1-of-4 bounce LED MIS with Owen-Sobol QMC, and Wavefront-native single-ball `depth = 2` deterministic glass splitting (strictly `<= 4` concurrent descendants per primary sample, zero extra spills).
4. **Zero-Trail SVGF, `sm_90` KPCN2++ Neural Denoiser, and Live Streaming**: Closed-form 3D four-LED shadow-wake disocclusion removes dark trails behind fast-moving balls, while moving-glass edge-aware reprojection and 1-px AA silhouette firefly/cap guards stabilize refractive rims. A 9-plane SoA `sm_90` multi-scale KPCN2++ kernel-predicting denoiser (`93r`/`64r`, `0/0` spill, `0.85 ms` GPU; full SVGF+KPCN2 `1.12 ms`) pairs with amortize-aligned Online Neyman sampling and a `--live-pipe` POSIX shared-memory server streaming interactive H100 path tracing directly to a web UI.

---

## 3. Project Highlight (中文版，标准完整版，可直接粘贴)

**面向多玻璃球台球场景的实时路径追踪：Hopper Wavefront 协同设计、神经+SVGF 降噪与严格在线局部光源 PCA**

我们从零构建了一套基于 C++17/CUDA 的物理路径追踪渲染器与实时交互台球引擎。最终场景采用 `1.5x` 物理球径的 16 颗多材质台球（含 4 颗高透明/翡翠/琥珀折射玻璃球，以及紫铜、镀铬、拉丝钢、黄铜、木纹、石纹与烤漆球）、高频斜向编织台布微法线、四条库边中点短线物理 LED 聚光灯、顶面柔光箱，以及移动发光核心玻璃球变体场景。

在单张无 RT Core 的 NVIDIA H100 PCIe（`sm_90`）上，最终冻结的 Wave-25 实时引擎在 `1280x720` 动态开球场景实现：默认 `balanced` 档位（`4` 基础 / `56` 玻璃 / `32` 球体 spp、`1M` 焦散光子）达到 **61.3–62.5 FPS**（中位 `16.01–16.31 ms`，p95 `17.19–17.29 ms`，对比 4096-spp 无偏参考图 **PSNR 47.20 dB**）；`fast` 档位达到 **92.2 FPS**（`10.84 ms`，**46.59 dB**）；`hq` 档位（`8` 基础 / `160` 玻璃 / `48` 球体 spp）达到 **34.2 FPS**（`29.23 ms`，**47.56 dB**）。在经典顶光场景（`S1`）下，`balanced` 达到 **111.6 FPS**，`fast` 达到 **152.0 FPS**。在 64-spp 无降噪无偏蒙特卡洛基准上，Wavefront 内核相对旧版 255 寄存器巨核提速 **4.48 倍**（`2050 ms -> 457 ms`）且严格保持能量守恒。

全队融合了四条互补的算法与系统主线：

1. **24x24 重叠 Halo 严格在线局部光源 PCA 加速（`pca_online/`）**：针对 308 个 `20x20` 桌内台布核心格，在 `24x24` 重叠窗口（含 `2 px` halo）上枚举 413 个局部与边灯位置（12 个边灯点 `4.0x` 加权、1 个补光与 400 个 7 层台面内钳位环灯 `0.5x` 加权），结合 `2x2` Box AA 与精确 `camera_receiver` 12° 倾斜相机对齐，离线训练逐通道 SVD 低秩基（`k = 28`，总计 `57 MiB`）。在线阶段在去 Reinhard 线性域仅追踪每格 **90 个像素**（`new90_24`：48 边界 + 42 内部，通过格射线节省 `77.5%`），用 **Trim-3 鲁棒岭回归**（`lambda = 2e-4`，剔除 3 个萤火虫离群点并消除 `-0.7/255` 岭回归暗偏置）和严格在线残差门控（`srel <= 0.047`）求解，再经 `2 px` 可分离羽化权重（`alpha = [0, 0.5, 1..1, 0.5, 0]`）在 `4 px` 重叠带融合两份完整预测，在不抹平高频斜向织纹的前提下把 AA 接缝梯度误差压到 `0.601–0.688 / 255`。在 46 帧 `640x360` 32-spp 动态序列（跨 3 组开球角及移动发光球免重训）中，默认角取得 **80.70% 通过率 / 2.671% relL2 / 台布 2.67x 加速**（整帧 `1.29x`），移动发光球取得 **75.46% / 2.839% / 台布 2.41x**（整帧 `1.26x`）。GPU 端同时集成了可选的 128 线程 CTA 并行 Trim-3 Cholesky/LOO-PRESS 求解核（`80` 寄存器、`0` 溢出、`0.50 ms`）。
2. **零溢出 13 内核 Hopper `sm_90` Wavefront 路径追踪架构**：针对传统 255 寄存器巨核占用率仅 `12.5%` 且存在局部内存溢出的瓶颈，将光线追踪拆分为 13 个面向结构的专用 Wavefront 内核（融合主光线生成与求交 `WfGenIsD0`，以及 `WfFastFelt 80–84r`、`WfGlass 96r`、`WfShEdge/WfShOvh 96r`、`WfOpqBnc 114–128r`、`WfIsBnc 151r`，三套场景全量 **`0/0` 寄存器溢出**），配合设备端零宿主机同步弹射循环、`__match_any_sync` 束级压缩队列，以及双 CUDA 流将四边灯解析着色、`1M` 光子 7D Owen-Sobol 焦散与主光线追踪并行重叠。
3. **无偏多玻璃球与四边灯传输优化**：结合 4D 景深静态烘焙 + 解析 MIS 四边灯直接光、跳过顶棚/格栅的内联边灯可见性测试、解耦法线加权 1-of-4 弹射边灯 MIS + Owen-Sobol 准蒙特卡洛，以及 Wavefront 原生单球 `depth = 2` 玻璃确定性分裂（每主样本严格 `<= 4` 并发子光线，无溢出地再提 `~0.10 dB` 同帧率画质）。
4. **无拖影 SVGF、`sm_90` KPCN2++ 神经降噪与低延迟实时推流**：利用闭式 3D 四边灯阴影尾迹检测和短历史保护根除高速运动球的暗影拖尾，用移动玻璃边缘感知重投影与 1 像素 AA 轮廓防闪烁保护稳住玻璃边缘；9 平面 SoA 排布的 `sm_90` 多尺度 KPCN2++ 核预测神经降噪器（`93r`/`64r`、`0/0` 溢出、`0.85 ms` GPU，整套 SVGF+KPCN2 仅 `1.12 ms`）配合与摊销对齐的在线 Neyman 采样预算，通过 `--live-pipe` POSIX 共享内存零拷贝环流直接驱动浏览器实时交互展示。

---

## 4. Compact Brief Version (If Web Learning Has a Short Word Limit)

### English (~165 words)
We built a C++17/CUDA physically based path tracer and interactive studio for a 16-ball (`1.5x` radius) multi-material billiards scene featuring 4 refractive glass balls, diagonal woven felt, 4 physical mid-rail short-line LEDs, an overhead softbox, and a moving luminous-core glass ball variant.

On one NVIDIA H100 PCIe (0 RT Cores) at `1280x720`, our 13-kernel **zero-spill Hopper `sm_90` Wavefront path tracer** runs at **61.3-62.5 FPS** (`16.0-16.3 ms`, **47.20 dB PSNR** vs 4096-spp GT) in default `balanced` mode (`4/56/32` spp, `1M` caustic photons), **92.2 FPS** in `fast` mode, and **34.2 FPS** (**47.56 dB**) in `hq` mode (`8/160/48` spp), achieving **4.48x** raw unbiased speedup over our 255-register megakernel. Quality and speed combine unbiased 4-LED MIS/analytic lighting, single-ball `depth = 2` glass splitting, 3D shadow-wake disocclusion, and a `0.85 ms` 9-plane SoA `sm_90` KPCN2++ neural denoiser (`1.12 ms` total SVGF+KPCN2).

In parallel, our **strict online local-light PCA** pipeline trains `24x24` overlapping-halo per-channel SVD bases (`k = 28`, 413 local/edge lights, `2x2` AA, tilted-camera alignment) and reconstructs felt tiles from 90 pixels via Trim-3 ridge regression (`lambda = 2e-4`) with `2 px` halo feathering, achieving **80.70% acceptance / 2.671% relL2 / 2.67x felt ray speedup** (`75.46% / 2.41x` with the moving glowing glass ball) and `0.601-0.688 / 255` seam gradient error across 46 dynamic frames.

### 中文（精简版，约 280 字）
我们从零实现了面向 16 颗多材质台球（含 4 颗折射玻璃球、高频斜向编织台布、4 条物理短线边灯、顶光及移动发光玻璃球变体）的 C++17/CUDA 实时物理路径追踪系统。

在单张无 RT Core 的 NVIDIA H100 PCIe 上，`1280x720` 动态开球场景通过 **13 内核零溢出 Hopper `sm_90` Wavefront 架构**实现默认 `balanced` 档 **61.3–62.5 FPS**（`4/56/32` spp、`1M` 焦散，对比 4096-spp 参考图 **47.20 dB PSNR**）、`fast` 档 **92.2 FPS**、`hq` 档 **34.2 FPS（47.56 dB）**，64-spp 无偏蒙特卡洛较 255 寄存器巨核提速 **4.48x**。画质端融合无偏四边灯解析/烘焙 MIS、单球 `depth=2` 玻璃分裂、闭式 3D 阴影尾迹去鬼影与 `0.85 ms` 的 9 平面 SoA `sm_90` KPCN2++ 神经降噪（整套 SVGF+KPCN2 仅 `1.12 ms`）。

算法端配套实现了 **24x24 重叠 halo 严格在线局部光源 PCA**（413 局部/边灯、`k=28` 逐通道 SVD、90 点 `new90_24` 采样、Trim-3 岭回归 `lambda=2e-4` 与 `2 px` 羽化），在 46 帧 32-spp 动态序列上达到 **80.70% 通过率 / 2.671% relL2 / 台布 2.67x 加速**（移动发光球 **75.46% / 2.41x**），AA 接缝梯度误差仅 `0.601–0.688 / 255`。
