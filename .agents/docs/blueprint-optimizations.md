# 中期报告蓝图算法优化与消融实验记录

本文对应中期报告（`ACG Midterm Report - Yang and Liu - v8.pdf` / `acg-midterm-plan.tex`）第三、四节的五项算法蓝图：自适应 BVH 重建、半影门控解析面光源软阴影、独立 Pilot 驱动的均值亮度与方差自适应采样、基于球体运动包络的跨帧阴影复用，以及 SVGF 时域方差引导降噪与移动阴影拖影检测。

所有实验在同一冻结的 180 帧开球轨迹（`physics.py --seed 42 --fps 30 --frames 0..179`）、同一曝光（unit exposure + Reinhard + sRGB）和同一渲染器二进制下完成。默认不传环境变量时，渲染输出与基线提交 `70593b1` 逐字节一致。

## 构建与测量环境

- **本机 CPU 平台**：Apple M5 Pro（15 核，macOS arm64），Apple Clang 21.0.0，`-O3 -std=c++17 -mcpu=apple-m5` + OpenMP 15 线程（`libomp` 23.1.6）。
- **跨平台 Linux 验证**：`i1` 登录节点（x86-64），GCC 14.3.1，`-O2 -std=c++17 -fopenmp`，编译 `render.cu`（默认与 `-DACG_ANALYTIC_SHADOW`）并通过 `check_soft_intervals.cpp` 全部 10 组单元测试。
- **CUDA 与 H100 平台边界**：本机 macOS 与 `i1` 登录节点当前均未安装 `nvcc`，且 `i1` 集群 GPU 配额（`QOSGrpGRESMinutes`）为 60/60 分钟、`NoDecay`。本文对 CUDA 路径完成了源码级一致性修复与只读审查，未在 H100 上执行设备端构建或实卡计时；未提交、修改或取消任何 Slurm 作业。

---

## 1. 空间遍历：兄弟包围盒重叠度自适应 BVH 重建（`ACG_BVH=auto`）

### 算法与开关

开球后 16 颗球快速散开，沿用第 0 帧球阵拓扑做 `refit` 会让左右兄弟子树的包围盒大面积交叉。`ball_bvh.h` 新增 `bvh_sibling_overlap()`，计算全部 15 个内部节点兄弟包围盒交集表面积之和与根节点表面积之比：

$$r_{\text{overlap}} = \frac{\sum_{i \in \text{internal}} \mathrm{SA}(B_{L(i)} \cap B_{R(i)})}{\mathrm{SA}(B_0)}$$

在 SAH 模型下，$r_{\text{overlap}}$ 对应射线命中根盒后期望额外触发的兄弟双路重叠测试次数。启用 `ACG_BVH=auto` 后，后续帧先执行 `refit_ball_bvh()`，仅当 $r_{\text{overlap}} > \tau$（`ACG_BVH_OVERLAP_THRESHOLD`，默认 `0.30`）时触发全量重建。

### 实测结果

在全部 180 帧（`160×90`，2 spp，`ACG_COUNT_TRAVERSAL` 精确遍历计数）上的结果：

| 模式 | 180 帧重建次数 | 全序列 boxes/ray | spheres/ray | 球阵 (0..8) | 撞击 (9..30) | 散开 (31..179) | 中位准备耗时 (µs) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `scan` | 0 | 1.0000 | 0.0089 | 1.0000 | 1.0000 | 1.0000 | 0.79 |
| `rebuild` | 180 | 2.1331 | 0.0124 | 1.1817 | 1.5797 | 2.2723 | 1.33 |
| `refit` | 1 | 2.6754 | 0.0124 | 1.1823 | 1.6710 | 2.9139 | 0.75 |
| `auto` ($\tau=0.15$) | 22 | 2.1532 | 0.0124 | 1.1817 | 1.5804 | 2.2966 | 0.96 |
| `auto` ($\tau=0.30$) | 10 | 2.2120 | 0.0124 | 1.1817 | 1.6025 | 2.3642 | 0.96 |
| `auto` ($\tau=0.50$) | 5 | 2.2516 | 0.0124 | 1.1823 | 1.6710 | 2.4019 | 0.92 |
| `auto` ($\tau=0.80$) | 2 | 2.4128 | 0.0124 | 1.1823 | 1.6710 | 2.5967 | 0.96 |

- `refit` 在散开阶段使每条射线的包围盒测试数比 `rebuild` 恶化 **+28.2%**（`2.2723 → 2.9139`）。
- `auto`（$\tau=0.30$）在 180 帧中只触发 **10 次重建（5.6% 帧）**，将散开阶段退化削减 **85.5%**（`2.9139 → 2.3642`）；$\tau=0.15$ 触发 22 次即可恢复 96.3%。单帧重叠度决策中位开销仅 **0.21–0.29 µs**。
- 在 M5 Pro 720p 15 线程墙钟实测中（32 帧、3 轮交错），因 Apple ARM64 `ACG_PACKED_ROOM` 为 `scan` 启用了 NEON 4-wide SIMD 球体粗筛，`scan`（268.2 ms）略快于 BVH（`auto` 271.9 ms / `rebuild` 272.0 ms / `refit` 272.1 ms）。按照 `PLAN.md` 约定，本报告如实保留这一 CPU 平台结论，不在 16 球 NEON CPU 上宣称 BVH 加速。
- 抽查帧 `0, 14, 45, 90, 150`（`320×180`，4 spp）下，`scan`、`rebuild`、`refit`、`auto` 输出 PPM 逐字节一致。

---

## 2. 面光源可见性：半影门控解析软阴影与微凹凸控制变量（`ACG_ANALYTIC_MODE`）

### 问题与改进

原有 `-DACG_ANALYTIC_SHADOW` 存在两个瓶颈：第一，`soft_eligible()` 强制要求着色法线 `n == (0,1,0)`，导致默认开启台布织纹凹凸法线（`surface_relief_enabled=true`）时解析软阴影在 720p/1080p 几乎全部回退；第二，即使在占台布约 90% 的无遮挡区域，每个样本仍会遍历静态房间 BVH 与全部 16 颗球做区间投影。

本次改进分两步：
1. **微凹凸无偏控制变量**：保留平面台布几何前提（`hit.normal == (0,1,0)`、`|p.y| <= 0.25*eps`），对倾斜角受控的着色法线（`n.y >= 0.7`）取控制变量 $C = \frac{n_y}{\pi} m_{\text{diffuse}}$，残差保留精确余弦比：
   $$E_{\text{slice}} = L_e \frac{2 h_z}{N} \left[ C \cdot I_{\text{geom}} + 2 h_x V(x, z) \left( \mathbf{1}_{n \cdot \omega_i > 0} f(\omega_i) w_L \frac{(n \cdot \omega_i) \omega_{i,y}}{d^2} - C \frac{\omega_{i,y}^2}{d^2} \right) \right]$$
   残差永不截断负值，在给定切片 $z$ 条件下期望严格等于原始 MIS-NEE 积分，0 偏差。
2. **8×8 光栅凸包半影网格（`penumbra_grid.h`）**：对每个 8×8 像素单元计算台布平面上的保守落点矩形 $R$（覆盖子像素抖动与光圈余量），按分辨率一次性检验 $R \to \text{Lamp}$ 3D 凸包是否与静态房间 BVH 零重叠；每帧以 `ball_surface_radius` 保守更新 16-bit `blocker_mask` 与 `contact_mask`，并在 `soft_slice` 中通过位集（`__builtin_ctz`/`__ffs`）仅遍历候选遮挡球。

运行时通过 `ACG_ANALYTIC_MODE=off|all|penumbra|hybrid` 切换四档（`ACG_PENUMBRA_GRID` 默认 8 像素）：
- `penumbra`：仅在 `blocker_mask != 0` 的半影单元启用解析软阴影，其余走常规阴影射线；
- `hybrid`：静态认证且 `blocker_mask == 0 && contact_mask == 0` 的无遮挡单元直接认证 `V ≡ 1` 跳过面灯阴影射线，半影单元走位集裁剪的解析软阴影。

### 实测结果

720p 默认织布凹凸场景，评测帧 `0, 14, 45, 90, 150`（种子 `6035729`，参考为独立 128 spp 种子 `20261126`），15 线程预热后 4 轮对称 ABBA 计时：

| spp | 模式 | 全图 RMSE | 球周 ROI RMSE | ROI 变化 | 分类单元数 (半影 / 无遮挡 / 回退) | 中位墙钟 (ms) | 墙钟变化 | 进程 CPU (s) | CPU 变化 |
|---:|---|---:|---:|---:|---|---:|---:|---:|---:|
| 4 | `baseline` | 0.01413 | 0.02948 | +0.00% | 0 / 0 / 0 | 317.49 | +0.00% | 23.24 | +0.00% |
| 4 | `analytic-all` | 0.01356 | 0.02840 | −3.69% | 622 / 7399 / 6378 | 327.83 | +3.26% | 23.40 | +0.71% |
| 4 | `analytic-penumbra` | 0.01399 | 0.02868 | −2.72% | 622 / 7399 / 6378 | 327.07 | +3.02% | 22.93 | −1.35% |
| 4 | `analytic-hybrid` | 0.01399 | 0.02868 | −2.72% | 622 / 7399 / 6378 | **314.39** | **−0.98%** | **22.29** | **−4.10%** |
| 8 | `baseline` | 0.01072 | 0.02475 | +0.00% | 0 / 0 / 0 | 591.14 | +0.00% | 44.75 | +0.00% |
| 8 | `analytic-all` | 0.01021 | 0.02400 | −3.02% | 622 / 7399 / 6378 | 601.12 | +1.69% | 45.17 | +0.93% |
| 8 | `analytic-penumbra` | 0.01063 | 0.02423 | −2.10% | 622 / 7399 / 6378 | 598.45 | +1.24% | 44.87 | +0.25% |
| 8 | `analytic-hybrid` | 0.01063 | 0.02423 | −2.10% | 622 / 7399 / 6378 | 594.32 | +0.54% | **43.65** | **−2.47%** |

- 全图 14,400 个 8×8 单元中，仅 **622 个（4.3%）** 位于球体半影，**7,399 个（51.4%）** 被凸包认证为全亮无遮挡；每帧球体分类耗时约 0.64–0.94 ms。
- `analytic-hybrid` 与 `analytic-penumbra` 画面误差完全一致（证明 7,399 个 `V ≡ 1` 认证单元无漏阴影），同时将球周 ROI 误差降低 **2.1%–2.7%** 并降低进程 CPU 时间 **2.5%–4.1%**。
- 单元测试暴力预言机在 `320×180` 与非整除 `317×179` 上抽检 1200 条随机抖动/光圈射线 × 32 个面灯点，确认 0 次 `V ≡ 1` 漏影、0 次 `blocker_mask` 漏球；倾斜法线（0°/5°/25°）32,768 次蒙特卡洛均值与基线在 4.5σ 内无偏一致。

---

## 3. 光栅引导与自适应采样：独立 Pilot 均值亮度 vs 方差分配（`ACG_ADAPTIVE_MODE`）

### 算法与开关

`adaptive_sampling.h` 实现两阶段 tile 级（默认 16×16 像素）自适应采样：
1. **独立 Pilot**：使用与主渲染独立的种子 `pilot_seed = mix_bits(frame_seed ^ 0x51a7c3d9u)` 渲染 `pilot_spp`（默认 2）样本，以 Welford 在线算法累计每个 tile 的显示域均值亮度 $M_T$ 与像素内显示 RGB 样本方差均值 $V_T$（避免将干净纹理边界误判为噪声，同时自然匹配 Reinhard+sRGB 感知误差权重）。
2. **预算守恒分配**：以总平均采样数 `target_spp` 包含 `pilot_spp` 为硬约束，将剩余 `(target_spp - pilot_spp) * W * H` 样本通过二分水位填充 + 最大余数法精确分配：
   - `ACG_ADAPTIVE_MODE=luminance`：$n_T \propto M_T$；
   - `ACG_ADAPTIVE_MODE=variance`：Neyman 最优分配 $n_T \propto \sqrt{V_T}$。

### 实测结果

720p，评测帧 `0, 14, 45, 90, 150` 对照 128 spp 独立参考。按每帧 pilot 统计客观圈出均值亮度位于后 35% 且标准差位于前 15% 的**暗部高噪声阴影边缘 tile**（5 帧共 1,222 个 tile）：

| 总平均 spp（含 2 spp pilot） | 模式 | 全图 RMSE | 相对均匀 | 球周 ROI RMSE | 相对均匀 | 暗部阴影边缘 RMSE | 相对均匀 | 暗部阴影中位分配 |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 8 | `uniform` | 0.01072 | +0.00% | 0.02475 | +0.00% | 0.02343 | +0.00% | 8.0 spp |
| 8 | `pilot-luminance` | 0.01414 | +31.91% | 0.02886 | +16.60% | 0.03148 | +34.34% | — |
| 8 | `pilot-variance` | 0.01072 | −0.00% | **0.01978** | **−20.08%** | **0.01810** | **−22.75%** | — |
| 16 | `uniform` | 0.00841 | +0.00% | 0.02013 | +0.00% | 0.01907 | +0.00% | 16.0 spp |
| 16 | `pilot-luminance` | 0.01114 | +32.51% | 0.02344 | +16.43% | 0.02463 | +29.16% | **11.0 spp（饿死）** |
| 16 | `pilot-variance` | **0.00750** | **−10.81%** | **0.01509** | **−25.04%** | **0.01351** | **−29.14%** | **22.0 spp** |

16 spp 预热对称 ABBA 计时（**全部含 pilot 与分配开销**）：

| 模式 | 总墙钟中位数 (ms) | 相对均匀 | Pilot 耗时 (ms) | 分配耗时 (ms) | 进程 CPU (s) | CPU 变化 |
|---|---:|---:|---:|---:|---:|---:|
| `uniform` | 1038.22 | +0.00% | 0.00 | 0.000 | 78.85 | +0.00% |
| `pilot-luminance` | 997.23 | −3.95% | 130.94 | 0.345 | 76.75 | −2.66% |
| `pilot-variance` | 1044.78 | +0.63% | 130.56 | 0.366 | 79.50 | +0.82% |

- 实验直接证实了中期报告的判断：按均值亮度分配会严重饿死低亮度、高方差的阴影边缘 tile（中位仅 11 spp），使暗部阴影边缘误差恶化 **+29.16%**、全图误差恶化 **+32.51%**。
- 按独立 pilot 显示域方差分配在总时间仅增加 **+0.63%**（几乎完全等耗时，已计入 `130.6 ms` pilot 成本）的前提下，将全图 RMSE 降低 **10.81%**、球周 ROI 降低 **25.04%**、暗部阴影边缘降低 **29.14%**。

---

## 4. 跨帧复用：保守球运动包络的直接阴影可见性复用（`ACG_TEMPORAL_SHADOW_WINDOW`）

### 算法演进（先 Profile、再归因、再优化）

相机、球桌与灯光均固定，每 epoch 首帧（`frame % W == 0`）缓存台布首交像素直接光阴影可见性；后续帧追踪自首帧以来所有移动球的保守运动包络 `swept[i]`（半径加 `2*eps` 余量）。若阴影线段未碰任何动球包络，直接复用缓存可见性，球面、新暴露台布和半透明格栅射线均重新求交。

- **初版（v1）归因**：初版以 `float` 存储每样本 3 盏灯可见性（720p 4 spp 达 **44.2 MB**），且每条射线重复做 `sqrtf`/`invdir` 并标量扫描全部动球包络。尽管复用命中率高达 89%–98%，但 L2 缓存抖动与每射线盒扫描反而让 CPU 时间增加 **+1.2% 至 +12.4%**。
- **优化版（v2，`temporal_shadow.h`）**：
  1. 改为 **2-bit/光** 紧凑位打包（`0=未缓存`, `1=0.0`, `2=1.0`, `3=半透明格栅重算`），每样本 3 盏灯占 1 字节，720p 4 spp 缓存体积从 44.2 MB 压缩 12× 至 **3.68 MB**；
  2. 叠加 **8×8 单元动球凸包粗筛**（`TemporalCellMask`）：每帧更新每个单元到点光/面灯凸包与动球包络的交集位集 `point_dirty_mask`/`area_dirty_mask`。洁净单元在 O(1) 内确认复用，零射线构造、零包围盒测试。

### 实测结果

**逐字节正确性**：固定 `sample_seed=6035729` 在连续 16 帧撞击+散开序列（`frames 10..25`，`320×180`，4 spp）上，`W=1 (off)`、`W=4`、`W=8`、`W=8 (batch)` 输出 PPM **全部 16 帧逐字节一致**。

**窗口与批次扫描（v2，1280×720，4 spp，15 线程预热对称 ABBA）**：

| 阶段 | 配置 | 阴影复用命中率 | 中位墙钟 (ms) | 相对关闭 | Epoch 首帧 (ms) | 复用帧 (ms) | 进程 CPU (s) | CPU 变化 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 撞击 (10..25) | `W=1 (off)` | 0.00% | 297.61 | +0.00% | 297.61 | 297.61 | 57.90 | +0.00% |
| 撞击 (10..25) | `W=4` | 94.70% | 292.95 | −1.57% | 297.96 | 282.42 | 56.41 | −2.57% |
| 撞击 (10..25) | `W=8` | 89.43% | 288.70 | −3.00% | 293.48 | 287.26 | 56.19 | −2.96% |
| 撞击 (10..25) | `W=16` | 79.94% | 291.73 | −1.98% | 287.87 | 298.32 | 56.26 | −2.83% |
| 撞击 (10..25) | `W=8 (batch)` | 81.79% | 285.33 | −4.13% | 283.24 | 280.85 | 56.26 | −2.83% |
| 散开 (45..60) | `W=1 (off)` | 0.00% | 343.50 | +0.00% | 343.50 | 343.50 | 63.80 | +0.00% |
| 散开 (45..60) | `W=4` | 95.74% | 319.04 | −7.12% | 320.52 | 304.64 | 62.26 | −2.40% |
| 散开 (45..60) | `W=8` | 91.94% | **318.39** | **−7.31%** | 317.96 | 313.16 | **61.95** | **−2.89%** |
| 散开 (45..60) | `W=16` | 81.96% | 324.97 | −5.39% | 313.69 | 322.57 | 62.11 | −2.64% |
| 散开 (45..60) | `W=8 (batch)` | 85.99% | 327.47 | −4.66% | 333.37 | 332.68 | 62.24 | −2.44% |
| 后期 (120..135) | `W=1 (off)` | 0.00% | 390.00 | +0.00% | 390.00 | 390.00 | 71.71 | +0.00% |
| 后期 (120..135) | `W=2` | 97.92% | 370.08 | −5.11% | 372.32 | 355.46 | **69.54** | **−3.02%** |
| 后期 (120..135) | `W=8 (batch)` | 93.78% | **362.88** | **−6.96%** | 370.47 | 359.56 | 70.72 | −1.37% |

- 窗口甜点在 `W=4..8`；拉长到 `W=16` 后累积运动包络扩张，命中率跌至 ~80%，收益收窄。`batch` 模式在 epoch 首帧增加约 `0.33–0.39 ms` 预读快照和预建整窗包络的延迟，且因提前并入窗尾球位，复用命中率较同窗在线模式低 2–7 个百分点。

**持久噪声（Persistent Noise）量化（`320×180`，4 spp，连续 8 帧 `45..52` 对照 64 spp 参考）**：

| 模式 | 单帧 RMSE | 相邻帧残差相关 `corr` | 相邻帧残差差分 RMS | 8 帧时域平均 RMSE |
|---|---:|---:|---:|---:|
| `W=1, rotate=1`（逐帧独立噪声） | 0.01488 | +0.0722 | 0.02027 | **0.00640** |
| `W=4, rotate=1`（每 4 帧复用） | 0.01491 | +0.6984 | 0.01161 | 0.01013 |
| `W=8, rotate=1`（每 8 帧复用） | 0.01488 | +0.7947 | 0.00955 | 0.01334 |
| `W=8, rotate=0`（全局固定种子） | 0.01487 | +0.8112 | 0.00914 | 0.01345 |

复用固定样本虽压低了相邻帧差分，但将相邻帧残差相关性从 `+0.072` 推高到 `+0.795`，8 帧时间平均误差从 `0.00640` 恶化 2.08× 至 `0.01334`，定量证实了重复样本的持久屏幕颗粒噪声效应。

---

## 5. 降噪对照：SVGF 与移动阴影拖影检测（`ACG_SVGF=1|2`）

### 算法与开关

`svgf.h` 在线性 HDR 空间实现 Schied et al. (2017) SVGF：对漫反射表面做反照率解调（保留台布织纹与木纹），固定相机下对球体按解析位移 `(ball_dx, ball_dy)` 反投影，执行历史累积、亮度一二阶矩估计、短历史 3×3 空间矩初始化、4 级方差引导 à-trous 小波滤波（合并深度/亮度指数项并设早停阈值，第 1 级输出回写历史），玻璃球与不同 `mesh_id` 边界严格隔离。

- `ACG_SVGF=1`：标准几何接受 SVGF；
- `ACG_SVGF=2`：增加 3×3 同材质邻域方差盒裁剪（$\gamma=1.5$）并在裁剪触发时收紧有效历史长度上限至 4，用于抑制移动阴影拖影。

### 实测结果

720p 高速移动连续帧 `18..27`（逐帧独立种子 `ACG_TEMPORAL_SEED_ROTATE=1`，评测稳态帧 `22..27` 对照 64 spp 独立参考）。客观以两帧参考亮度差 `> 0.035` 且排除球体圆盘的纯台布区域定义**移动阴影掩膜**（每帧均值 2,790 像素）：

| 配置 | 全图 RMSE | 球周 ROI RMSE | 移动阴影区 Ghost RMSE | 残差闪烁 | 渲染 (ms) | G-Buffer + SVGF (ms) | 总耗时 (ms) | 接受率 / 裁剪率 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `raw 2 spp` | 0.02209 | 0.03508 | 0.03989 | 0.04533 | 147.8 | 0.0 | 147.8 | — |
| `SVGF std 2 spp` | 0.01428 (−35.4%) | 0.03531 (+0.7%) | **0.06944 (+74.1%!)** | 0.03982 | 138.3 | 85.5 (优化后 70.9) | 224.4 (203.7) | 99.6% / 0.0% |
| `SVGF clamp 2 spp` | **0.01292 (−41.5%)** | **0.02853 (−18.7%)** | **0.03484 (−49.8% vs std)** | **0.03248 (−28.3%)** | 144.1 | 88.5 | **236.1** | 99.6% / 2.7% |
| `raw 4 spp`（等时间对照） | 0.01405 | 0.02718 | 0.02633 | 0.03485 | 272.6 | 0.0 | 272.6 | — |
| `SVGF std 4 spp` | 0.01386 | 0.03395 (+24.9%) | **0.06928 (+163.1%!)** | 0.03824 | 270.1 | 85.2 | 356.2 | 99.6% / 0.0% |
| `SVGF clamp 4 spp` | 0.01239 (−11.8%) | 0.02659 (−2.2%) | 0.02776 (−59.9% vs std) | 0.03022 (−13.3%) | 271.4 | 86.0 | 357.8 | 99.6% / 3.1% |
| `raw 8 spp` | 0.01070 | 0.02285 | 0.02184 | 0.02912 | 544.7 | 0.0 | 544.8 | — |

- 标准 SVGF 在静态台布移动阴影处因几何 G-buffer 不变而产生严重拖影（`ghost_rmse` 较未降噪飙升 **+74.1%** @2 spp、**+163.1%** @4 spp）。
- 3×3 同材质方差裁剪仅修改 **2.7%–3.1%** 的已接受像素，便将移动阴影拖影误差砍去 **50%–60%**，同时使 `SVGF clamp 2 spp` 以 **236.1 ms** 的更低总耗时在全图 RMSE（`0.01292` vs `0.01405`）和残差闪烁（`0.03248` vs `0.03485`）上同时超越 `raw 4 spp`（`272.6 ms`）。

---

## 6. 全组合与逐项关闭（Leave-One-Out）消融

按照中期报告第四节要求，在 720p、16 spp、连续 8 帧（`frames 20..27` 对照 64 spp 参考）上先分别开启各项优化，再全量组合并逐项关闭，检验不同优化之间是否重复节省同一部分射线：

| 变体 | 全图 RMSE | 相对基线 | 球周 ROI RMSE | 相对基线 | 进程 CPU (s) | 跨帧阴影复用命中数 | 命中率 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `baseline (refit)` | 0.00859 | +0.00% | 0.01946 | +0.00% | 104.85 | 0 | 0.00% |
| `+ bvh_auto` | 0.00859 | +0.00% | 0.01946 | +0.00% | 103.82 (−0.98%) | 0 | 0.00% |
| `+ analytic_hybrid` | 0.00853 | −0.66% | 0.01917 | −1.50% | 102.34 (−2.40%) | 0 | 0.00% |
| `+ pilot_variance` | 0.00784 | −8.74% | 0.01536 | −21.09% | 108.58 (+3.56%) | 0 | 0.00% |
| `+ temporal_W8` | 0.00859 | +0.00% | 0.01946 | +0.00% | 106.70 (+1.76%) | 163,757,952 | 90.40% |
| **`ALL_COMBINED`** | **0.00784** | **−8.73%** | **0.01566** | **−19.52%** | **108.05 (+3.05%)** | **44,910,635** | **90.58%** |
| `ALL − bvh_auto` | 0.00784 | −8.73% | 0.01566 | −19.52% | 108.47 (+3.45%) | 44,910,635 | 90.58% |
| `ALL − analytic_hybrid` | 0.00784 | −8.74% | 0.01536 | −21.09% | 110.87 (+5.74%) | 117,811,965 | 89.66% |
| `ALL − pilot_variance` | 0.00853 | −0.66% | 0.01917 | −1.50% | 116.01 (+10.64%) | 61,526,127 | 90.85% |
| `ALL − temporal_W8` | 0.00784 | −8.73% | 0.01566 | −19.52% | 120.71 (+15.13%) | 0 | 0.00% |

### 射线重叠归因

对比 `ALL_no_analytic` 与 `ALL_COMBINED` 可直接量化两个优化的射线重叠度：
- 关闭 `analytic_hybrid` 时，`temporal_W8` 复用了 **1.178 亿条**阴影射线；
- 同时开启 `analytic_hybrid` 后，`temporal_W8` 复用命中数降至 **4,491 万条（减少 61.9%，约 7,290 万条射线）**。
- 原因是 `analytic_hybrid` 已通过凸包认证跳过了开阔台布上每样本 2 条面光源阴影射线，并将半影区面光源替换为解析积分；因此两者在开阔台布的面光源直接阴影上存在约 **62% 的工作重叠**，而 `temporal_W8` 仍独立节省了剩余约 4,491 万条点光源（fill light）及靠库边台布的阴影射线。

---

## 独立审计与验证记录

- **本机严格内存与未定义行为验证**：`clang++ -O1 -g -std=c++17 -fsanitize=address,undefined -fno-sanitize-recover=all check_soft_intervals.cpp` 全部 10 组单元测试通过（覆盖自适应 BVH、半影凸包预言机、微凹凸控制变量无偏性、异构边缘 tile 预算守恒、2-bit 时域打包与单元粗筛预言机、非整除分辨率移动球 SVGF 重投影/玻璃保护/移动阴影裁剪）。
- **跨平台 Linux 验证**：`i1` 登录节点 `g++ 14.3.1 -O2 -std=c++17 -fopenmp` 构建 `check_soft_intervals.cpp` 与 `render.cu`（默认与 `-DACG_ANALYTIC_SHADOW`）并通过全部 10 组单元测试。
- **独立只读审计**：正交架构顾问（`claude-sonnet-5-5-high`）完成第 2 阶段控制变量与凸包保守性盲审；独立 `task-reviewer` 审查 `70593b1..6fd153d` 全部 diff，定位并复核关闭 1 项 Critical（CUDA 下 `ACG_SVGF` + `ACG_BVH!=scan` 主机指针污染）、2 项 Important（`ACG_TEMPORAL_SHADOW_WINDOW` 与随球位动态切换 Sobol 互斥、CUDA `-DACG_ANALYTIC_SHADOW` 下运行时 `ACG_ANALYTIC_MODE=off` 生效）与 2 项 Minor（`ACG_ADAPTIVE_MODE` 拒绝 `ACG_RAIL_SOBOL` 及单元测试盲区）。
- **可视化对比产物**（位于项目外 `~/study/docs/acg-group-report/`，不随代码仓库分发）：
  - `blueprint-svgf-ghosting-720p-f27.png`（第 27 帧 2 spp Raw / SVGF std / SVGF clamp / 64 spp 参考与 8× 误差热力图）
  - `blueprint-adaptive-16spp-720p-f45.png`（第 45 帧 16 spp Uniform / Pilot-Luminance / Pilot-Variance / 128 spp 参考与 10× 误差热力图）
  - `rt-pareto-720p-f27-r21.png`（R21 实时帕累托对比，暴露玻璃球 2 spp 噪点主导 `BallROI` MSE）
  - `rt-pareto-720p-f27-r27.png`（R27 第 27 帧四联图：`def_k5_L4` 8.3 FPS / `R22A` 41.2 FPS / `R27 FULL` 57.3 FPS / 1024 spp A/B 参考与 8× 绝对误差热力图）

---

## 7. 实时路径追踪全栈演进（Rounds 7–27：8.3 FPS → 57.3 FPS @ 720p 15 核 CPU）

在完成第 1–6 节基础蓝图验证后，Rounds 7–27 围绕两条主线推进：**（A）0 字节精确 CPU 微架构与遍历热路径优化**（服务全部离线与实时路径），以及 **（B）面向 60 FPS 的实时 SVGF / 采样 / 玻璃光学全栈协同优化**（所有新策略严格 opt-in，关闭时 40/40 图像 0 字节逐位一致，随机估计器均经 16,384 样本蒙特卡洛 4.5σ 无偏检验）。

### 7.1 关键里程碑摘要（Rounds 7–27）

| 轮次 / 提交 | 核心改动 | 关键收益与验证结论 |
|---|---|---|
| R7–R14 (`8fa4d12`..`b7f0d2b`) | `svgf.h` 单 OpenMP 并行区、4-wide NEON Pass 1/2/4 向量化、`O(1)` 历史指针交换、`fast_exp2`、编译期房间几何分解与 `above_all_balls` 阴影旁路、`Cody-Waite` 内联 `sincos` | 15t 720p SVGF `88.5 ms → ~6.3 ms`；主路径渲染与遍历大幅降噪减压，全部经 4 轮独立 `task-reviewer` 审计关闭 |
| R15–R20 (`d9a4c11`..`9d11fc8`) | `ACG_RR_START=0..3`、`ACG_INDIRECT_NEE=1|2`、`ACG_PRIMARY_NEE=1|2`、`ShadePoint` const& 打包降溢出、`ACG_SVGF_KERNEL=3` / `ACG_SVGF_LEVELS=3` | 720p 15t 实时路径突破 30+ FPS，离线与默认模式零回归 |
| R21 (`185a3b4`) | `ACG_NOINLINE render_row_fast`（8 px `PenumbraHint` 提升）、`ACG_RT_ADAPTIVE=1|2`、结构体填充位 1 字节 `Balls::inside_room` | `1t_rt_720_p1` **−2.55% wall / −2.02% CPU**，默认 `1t_def_640_4s` +0.06%（零开销）；视觉复核定位玻璃球占 `BallROI` MSE >50% |
| R22A (`feb7b66`) | `ACG_RT_GLASS_SPP`（玻璃球独立 Sobol + `PathControl{3,0,0}`）+ `schedule(dynamic, 2)` 消除玻璃行尾拖滞 + R21 审计修复（`CushionCloth` `mesh_id=12`、`run.slurm` 38/38 `env -u` 对齐） | 720p 15t `rta2 + hybrid + g32` 达 **39.4–41.2 FPS**，全面压制 `def_k5_L4`（8.3 FPS） |
| R23 (`54766fa`) | `downward_hits_clear_slate` NEON 单调平板旁路（跳过 20.1% `intersect_table_static`）+ `trace_felt_pass` 深度 0 / `trace_primary_continue` / `trace_primary_glass` / `trace_bounce_loop` 拆分（代码体积 −40.7%、栈溢出 −60.8%） | 100% 0-byte 等价；`1t_rt_720_p1` **−4.91%**、`15t_8spp_reb` **−4.58%**、`15t_8spp_scan` **−3.03%**、`1t_def_640_4s` **−1.16%** |
| R24 (`41f5173`) | 严格无偏 `ACG_GLASS_SPLIT=1|2`（depth 0 入射 + depth 1 内反射确定性 Fresnel 分裂）+ `ACG_RT_GLASS_HALO=1|2`（M0 玻璃边缘膨胀隔离）+ R22A 审计 Minor #1 修复 | `15t g16 h2 sp2`（20.44 ms）快于 `g32 h0 sp0`（21.69 ms），玻璃 RMSE 较 `g16 h0 sp0` 暴降 **−44%**（1024-spp 参考下 `0.09261 → 0.05148`） |
| R25 (`bb08d03`) | `ACG_STBN=1`（1 KB L1 驻留 32×32 Void-and-Cluster 蓝噪声 LUT + 9 通道解耦 + 无理数时域 Cranley-Patterson 移位，保持 `sizeof(FirstSample)==16`） | 100% 0-byte（关闭时）、无偏（多样本与时域双 16,384 样本验证）、零运行开销（`stbn=1` 反而略快），全图与闪烁误差双降 |
| R26 (`dc2b3db`) | `ACG_SVGF_FP16=1`（8 B `AtrousColor16`/`Albedo16` 减半 DRAM 流量）、L1 环形缓冲 `ACG_SVGF_SEPARABLE=1`、`ACG_SVGF_STEP_BASE=3`（`L2 step=(1,3)` 无空洞 9×9 覆盖） | 15t `svgf_ms` 从 **`9.71 ms → 4.44 ms`（−54.3%，2.18× 加速）**（FP16 单独在 15t 带宽墙上即提速 −35.8%）；默认 `L3 k3 FP32 2D` 亦提速 −4.67% |
| R27 (`ce0e213`) | `ACG_SVGF_STATIC_CAP=1`（预计算静态安全掩码 + ±36 px 扫掠剔除：跳过误裁剪、`history_cap=64`、`alpha_min=0.05`、取消 lvl-0 历史模糊回写、精确有限 $L$ EMA 方差缩放）+ `ACG_RT_AMORTIZE=1`（收敛静态像素棋盘格跳帧，`-1.f` 哨兵逐位保历史），与 R26 FP16/Separable 全组合 | 误裁剪率 `4.78% → 0.65%`（−86%），`avg_spp 1.143 → 0.740`（−35.3%），冷却 15t 全栈达 **`17.47 ms = 57.3 FPS`**，零棋盘格闪烁 |

*(注：本轮研发中同样通过实测与证伪否决了若干负收益方向并立即回退，包括：全 SoA SVGF（23 路并发流打爆 L1D/DTLB，+80%..+106% 退化）、3 行 36 寄存器 NEON 滑动窗口（+14.7% 溢栈）、`material()` Felt `bw==0&&bf==0`（仅 0.19% 命中且膨胀 +292 B）、`rail_grain()` `warp` 跳过（0% 可跳）、IGN 蓝噪声（在曲面球与玻璃上混叠劣于 VAC32）。)*

### 7.2 1024 spp A/B 分裂参考去噪底帕累托与 Leave-One-Out（720p，稳态帧 22–27，Apple M5 Pro 15 核）

为消除旧 64 spp 参考在玻璃球随机 Fresnel 上约 `0.047` 的参考噪声底，使用两个独立种子（`A=20261126`、`B=20261210`）各渲染 512 spp 暴力无偏路径追踪（`ACG_SVGF=0`、`ACG_PRIMARY_NEE=0`、`ACG_RR_START=3`、`ACG_GLASS_SPLIT=0`）合成 **1024 spp A/B 分裂参考** $\bar{R}=(R_A+R_B)/2$（缓存于仓库外 `~/study/docs/acg-group-report/ref_1024_ab/`），按精确去噪底公式 $\widehat{\text{RMSE}}=\sqrt{\max(0,\text{MSE}(I,\bar{R})-\frac{1}{4}\text{MSE}(R_A,R_B))}$ 评测。参考噪声底 $\sigma_{\text{ref}}$：`Full=0.00111`、`BallROI=0.00245`、`Glass(+2px)=0.01325`、`Ghost=0.00255`。

| 配置 | 冷却耗时 / FPS (15t `TIMING_ONLY`) | avgSPP | **Full RMSE** | **BallROI** | **Glass(+2px)** | **Ghost** | **Flicker** |
|---|---:|---:|---:|---:|---:|---:|---:|
| `def_k5_L4_2spp`（原基线） | ~120 ms / **8.3 FPS** | 2.000 | `0.01255` | `0.02787` | `0.16475` | `0.03049` | `0.00987` |
| `R22A_g32_L3_FP32` | 24.25 ms / **41.2 FPS** | 1.153 | `0.01167` | `0.01997` | `0.06683` | `0.02067` | `0.00660` |
| `R27_no_amort`（`am=0`） | 23.49 ms / **42.6 FPS** | 1.143 | **`0.00939`** | `0.01878` | `0.05148` | `0.01924` | `0.00598` |
| **`R27_FULL_g16`（推荐 60-FPS 档）** | **17.47 ms / 57.3 FPS** | **0.740** | **`0.00961`** | **`0.01879`** | **`0.05148`** | **`0.01924`** | **`0.00595`** |
| **`R27_FULL_g32`（高质玻璃档）** | **~18.5 ms / ~54 FPS** | **0.762** | **`0.00956`** | **`0.01843`** | **`0.04316`** | **`0.01879`** | **`0.00577`** |
| LOO：`R27_FULL_g16 − W1 (glass split+halo)` | — | 0.735 | `0.01004` | `0.02129` | `0.09261` (+80%) | `0.02238` | `0.00708` |
| LOO：`R27_FULL_g16 − W5 (STBN)` | — | 0.742 | `0.00987` | `0.01905` | `0.05185` | `0.01951` | `0.00613` |
| LOO：`R27_FULL_g16 − W2+W5 (StaticCap+Amort)` | — | 1.143 | `0.01104` (+15%) | `0.01881` | `0.05148` | `0.01926` | `0.00645` |

与原基线 `def_k5_L4_2spp` 相比，`R27_FULL_g16` 实现 **6.88× 帧率提升（8.3 → 57.3 FPS）** 且五项质量指标全部严格领先：**Full −23.4%、BallROI −32.6%、Glass −68.8%（`g32` −73.8%）、Ghost −36.9%、Flicker −39.7%**。

### 7.3 Rounds 23–27 跨平台验证、多代理审计与 Consultation Receipt

- **本地 & 跨平台测试矩阵**：Rounds 23–27 逐轮通过 40/40 0-byte 回归、本地 macOS ARM64 ASan/UBSan（覆盖 `def`、`ACG_NO_FAST_HOTPATH`、`ACG_NO_FAST_ROOM`、`ACG_NO_REFRACTION`、`ACG_GLASS_EXIT`、`ACG_SOBOL_PREFIX`、`ACG_COUNT_TRAVERSAL`、`ACG_BSDF_LUT`、`FP16+OpenMP`、`-march=armv8-a` 非 FP16 回退及 16 帧全栈端到端渲染）、以及 `i1` Linux x86-64 GCC 14.3.1 全套单测与 `render.cu` 编译。
- **独立双盲审计（`feb7b66..ce0e213`）**：
  - 本地独立只读 `task-reviewer`（`pro`）：审查全量 diff + 6 组 ASan/UBSan/OpenMP 跨特性矩阵与 `x86_64` 交叉编译，结论 **0 Critical、0 Important、1 Minor**（`bench_replay.py` 环境变量白名单滞后于 `run.slurm` 46/46 清单，已改为通配清理 `ACG_*` 仅保留 `ACG_GPU_ALLOCATION_APPROVED`）。
  - 云端正交盲审（`claude-opus-5-5-medium`）：独立核查跨特性交互（FP16 溢出截断、`static_safe` 与 `-1.f` 哨兵顺序、2-pass 全局回退同步、Sobol 首两点与玻璃无偏性），经源码逐条核验均已满足安全不变量。

#### Consultation Receipt Table (Waves 1–2)

| 顾问 / 代理 | 模型与池 | 职责范围 | 采纳与核验结论 |
|---|---|---|---|
| Wave-1 架构与优化顾问 ×4 | `claude-opus-5-5-high`, `claude-opus-5-5-medium`, `claude-sonnet-5-5-high` (`agy-experts`) | R23 遍历/拆分、自适应/静态稳态、SVGF FP16/Separable、1024-spp 评测协议 | 5 条并行工作树实现（W1–W5）5/5 验真合并为 R23–R27；PMU 证伪并剔除 Felt `bw==0&&bf==0` 与 `rail_grain` `warp` |
| R23–R27 独立代码审计 | `task-reviewer` (`pro`, 本地只读) | `feb7b66..ce0e213` 跨特性、无偏性、CI 就绪度与 ASan/UBSan 矩阵 | 0 Critical / 0 Important / 1 Minor（已修复 `bench_replay.py`） |
| R23–R27 正交盲审 | `claude-opus-5-5-medium` (`agy-experts`) | 跨特性边缘条件与数学无偏性盲审 | 全部 C1/C2/I2/M4–M9 逐条对照源码证实安全 |
| Wave-2 理论与架构顾问 ×5 | `claude-opus-5-5-high`, `claude-opus-5-5-medium` (×2), `claude-sonnet-5-5-high` (×2) (`agy-experts`) | W2-A 去遮挡/非对称钳制、W2-B 8×8 Tile 球掩码与 Felt 格点复用、W2-C 玻璃时域累积、W2-D CUDA H100 8×4 瓦片与 GPU-SVGF、W2-E 2×1 X 轴面光分层与流量 MIS | 采纳 5 条高 ROI 路线并启动 5 路隔离工作树 `implementer`；提前从理论上否决 `camera4`、Ureña 立体角采样与对称 `(1-u,1-v)` 采样 |

---

## 8. Wave 2 突破 60+ FPS 与全链路画质跃升（Rounds 28–32：8.1 FPS → 63.9–69.2 FPS @ 720p 15 核 CPU）

Wave 2 由 5 路隔离工作树 `implementer` 并行实现并经 5 方独立正交盲审与多平台复验后依次落地（`e3be476`..`9447286`），在保持关闭新开关时 40/40 图像 0 字节逐位一致的前提下，全面突破 60 FPS 并将玻璃噪点与移动阴影拖尾同步压低一个量级。

### 8.1 Rounds 28–32 里程碑摘要

| 轮次 / 提交 | 核心改动 | 关键收益与验证结论 |
|---|---|---|
| R28 (`e3be476`, W2-B) | 精确正交+景深 8×8 屏幕空间主光线球掩码（打包入既有 `PenumbraHint` 填充位，`sizeof==28` 不变，剔除 98.4% 瓦片，构建 `<0.002 ms`）+ 0 栈帧 `intersect_primary_static_fast`；`material*` 改传 `const Hit&`；0-ULP 4-lane NEON `eval_felt_slate4` 与 `camera_stage2_batch4` 批处理（覆盖 1-spp 与 ≥4-spp） | **100% 0-byte 精确加速**：`1t_def_640_4s` **−5.05%**、`1t_rt_720_p1` render **−7.07%**、`15t_8spp_scan` **−2.37%**、`15t_8spp_reb` **−2.91%**、`15t_R27_FULL_g16` render **−5.67%**（将 R27 预设单靠微架构直接推至 **62.7 FPS**） |
| R29 (`c6f49ea`, W2-E + sB) | 压缩 `PathControl` 至 6 B（`int8_t`）；新增严格无偏 `ACG_AREA_STRATIFY=1`（24-bit 对称自适应 2×1 反偶配对）、`ACG_FLUX_NEE=1`（四角面光有效判定 + 灯罩遮挡 + 通量比例选光并同步至 `next_area_scale` 保证 BSDF→灯 MIS 无偏）及 **`ACG_GLASS_SPLIT=3`**（在 `delta==true` 玻璃出射弹跳上跳过 `depth>=3` RR，0 ms 额外开销） | 16,384 样本无偏检验全部 `≤4.5σ`；**`ACG_GLASS_SPLIT=3` 将移动 720p `Glass(+2px)` RMSE 暴降 −39.7%（`0.05327 → 0.03212`）**；离线/raw 2–8 spp 下 `ACG_AREA_STRATIFY=1` 降 MSE 35%–74%；同步补齐 `trace_primary_felt_precomputed` 透传与 `run.slurm` 48/48 对齐 |
| R30 (`01580c5`, W2-A) | 新增 `ACG_RT_DISOCCLUDE=1|2`：零额外 pass 几何去遮挡（`disocclude_restore_rects` / `disocclude_classify_rects` 位标记）、闭式凹二次曲面阴影尾迹判定（`eval_area_shadow_rect` + `eval_area_shadow_nearest_q`）、确定性 `≤0.03·W·H` 额外采样预算阶梯（保留 `render_row_fast` 4-lane NEON 批处理）及 SVGF Pass 2 非对称钳制（`LIGHTEN`/`DARKEN`/`AMBIG` + `static_safe` 优先） | 15t 720p 仅增 **`+0.25 ms` 总耗时**（`gbuffer_ms +0.24 ms`，`render/svgf ≈ 0 ms`），移动球尾迹 `Ghost` RMSE 下降 **−20.0%（`0.01358 → 0.01085`）**、第 27 帧热力图弧形拖尾彻底消除；16 帧奇尺寸 `191×107` ASan/UBSan 全栈通过 |
| R31 (`364d545`, W2-C) | 新增 `ACG_SVGF_GLASS_TEMPORAL=0|1`：复用既有 `prev_hist_` 以负 `history_len = -n` 哨兵实现零额外显存/内存的玻璃速度自适应时域累积（全 FP32 精度、零空间模糊、与非玻璃/阴影尾迹完全隔离，`R_infl=10·R` 扫掠邻球失效） | 静止开球球架（`f0`）配合 `glass_split=3` 将 `Glass(+2px)` RMSE 从 **`0.07337 → 0.05000`（−31.9%）**；运动玻璃帧（`f22..27`）自动退回 `cap=1` 实现 **0.000 拖影**；`run.slurm` 50/50 对齐 |
| R32 (`f9c055b`, W2-D) | 新增 `launch_map.h`（128 线程 4-warp → 8×4 相干瓦片、按 NVCC≥11.7 守卫 `ACG_GRID_CONSTANT`、`ACG_LAUNCH_BOUNDS(128,4)`、`CudaFrameParams`）与 `svgf_cuda.cuh`（GPU 驻留 FP16/FP32 分离式 SVGF + `-DACG_CUDA_EMU` CPU 对拍）及 `ACG_CUDA_TIMING=1`；同步更新 `run.slurm` 源码表与 51/51 `env -u` | CPU 侧 40/40 0-byte 完全一致且二进制体积严格不变（`760,192 B`）；本机与 `i1` GCC 14 `-DACG_CUDA_EMU` 全通过；`task-reviewer` mock `__CUDACC__` 主机+`sm_90` 设备语法检查通过 |
| Audit Fix (`9447286`) | 落定 5 方盲审全部 4 项边角加固：`ACG_AREA_STRATIFY` 改为精确 23-bit 整数拼装消除 `u==1.0f` 舍入边界；`DisoccludeDirtyRects` 扩容 64 槽并加溢出全清兜底；`render_row_fast` 跳过 `is_glass` 去遮挡加采样守住 3% 预算；修正 `-DACG_NO_FAST_ROOM`/`-DACG_COUNT_TRAVERSAL` 单测期望区间 | 40/40 0-byte 回归、4 模式本机 ASan/UBSan（含 `NO_FAST_ROOM`/`COUNT_TRAVERSAL`/`CUDA_EMU`）与 3 模式 `i1` GCC 14 全通过 |

### 8.2 Wave 2 1024-spp A/B 去噪底帕累托与 Leave-One-Out（720p，稳态帧 22–27，`ACG_TEMPORAL_SEED_ROTATE=1`，Apple M5 Pro 15 核）

所有实时档位均使用 R27 同款核心路径参数（`ACG_BVH=rebuild`、`ACG_ANALYTIC_MODE=hybrid`、`ACG_PRIMARY_NEE=2`、`ACG_INDIRECT_NEE=2`、`ACG_RR_START=0`、`ACG_RT_ADAPTIVE=2`、`ACG_RT_GLASS_HALO=2`、`ACG_STBN=1`、`ACG_SVGF=2`、`L2 k3 step_base=3 FP16 Separable StaticCap Amortize`）；`R32_60_*` 叠加 Wave 2 全套开关（`ACG_GLASS_SPLIT=3`、`ACG_RT_DISOCCLUDE=2`、`ACG_SVGF_GLASS_TEMPORAL=1`、`ACG_AREA_STRATIFY=1`、`ACG_FLUX_NEE=1`）。

| 配置 | 冷却耗时 / **FPS** (15t `TIMING_ONLY`) | `ren` / `svgf` / `gbuf` (ms) | avgSPP | **Full RMSE** | **BallROI** | **Glass(+2px)** | **Ghost** | **Flicker** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `def_k5_L4_2spp`（原基线） | 123.50 ms / **8.1 FPS** | 94.74 / 28.33 / 0.16 | 2.000 | `0.01255` | `0.03851` | `0.17028` | `0.01401` | `0.01005` |
| `R27_60_g16`（R27 预设跑在 R32 二进制） | 15.94 ms / **62.7 FPS** | 11.68 / 3.78 / 0.25 | 0.705 | `0.00963` | `0.02485` | `0.05324` | `0.01359` | `0.00624` |
| **`R32_60_1spp_g8`（极速 69-FPS 档）** | **14.46 ms / 69.2 FPS** | 9.59 / 4.13 / 0.49 | **0.632** | `0.00931` | `0.02216` | `0.04340` | `0.01096` | `0.00545` |
| **`R32_60_g8`（推荐 64-FPS 均衡档）** | **15.65 ms / 63.9 FPS** | 10.95 / 4.00 / 0.48 | **0.705** | **`0.00919`** | **`0.02173`** | **`0.04340`** | **`0.01087`** | **`0.00539`** |
| **`R32_60_g16`（59-FPS 高质玻璃档）** | **17.05 ms / 58.6 FPS** | 12.34 / 3.99 / 0.49 | **0.716** | **`0.00913`** | **`0.02107`** | **`0.03212`** | **`0.01085`** | **`0.00519`** |
| **`R32_60_g32`（电影级玻璃 48-FPS 档）** | **20.76 ms / 48.2 FPS** | 15.37 / 4.50 / 0.50 | **0.737** | **`0.00909`** | **`0.02071`** | **`0.02401`** | **`0.01083`** | **`0.00508`** |
| LOO：`R32_60_g16 − disocclude` | — | — | 0.705 | `0.00944` (+3.4%) | `0.02331` (+10.6%) | `0.03212` | `0.01358` (+25.2%) | `0.00576` (+11.0%) |
| LOO：`R32_60_g16 − glass_split=3` | — | — | 0.716 | `0.00926` (+1.4%) | `0.02241` (+6.4%) | `0.05327` (+65.8%) | `0.01086` | `0.00560` (+7.9%) |
| LOO：`R32_60_g16 − W2-E (strat+flux)` | — | — | 0.716 | `0.00919` | `0.02144` | `0.03224` | `0.01091` | `0.00531` |

- **静止开球球架（`frame_000000`，10 帧稳态 vs 128 spp 无偏参考）**：`Glass(+2px)` RMSE 由 R27（`sp2, gt=0`）`0.07337` → `sp3, gt=0` `0.06609` → **`sp3, gt=1` `0.05000`（−31.9%）**，运动帧无拖影。
- **综合帕累托跃升**：相较原基线 `def_k5_L4_2spp`（8.1 FPS），`R32_60_g8` 实现 **7.9× 加速（63.9 FPS）** 且五项指标全面领先（`Full −26.8%`、`BallROI −43.6%`、`Glass −74.5%`、`Ghost −22.4%`、`Flicker −46.4%`）；`R32_60_1spp_g8` 更达 **69.2 FPS（8.5× 加速）** 同时五项指标仍严格优于 R27；`R32_60_g16` 将 `Glass(+2px)` 压至 `0.03212`（较基线 **−81.1%**，较 R27 **−39.7%**）。
- **可视化验证产物**（仓库外 `~/study/docs/acg-group-report/rt-pareto-720p-f27-r32.png`）：四联图 + 8× 误差热力图直观证实左中琥珀玻璃球高亮热点与移动球弧形拖尾已被几乎完全消除，残余误差收敛至移动不透明球高光/边缘与上下木质库边（为 Wave 3 优化提供直接靶点）。

### 8.3 Rounds 28–32 五方独立盲审 Consultation Receipt Table

| 顾问 / 代理 | 模型与池 | 职责范围 | 独立发现与采纳裁决 |
|---|---|---|---|
| 本地独立代码审计 | `task-reviewer` (`pro`, 本地只读) | `7f98264..f9c055b` 全量 diff、11×2 宏组合编译、mock `__CUDACC__` (`sm_90`)、奇尺寸 `1x1..157x89` ASan/UBSan、`run.slurm` 51/51 | **0 Critical / 0 Important / 3 Minor**；采纳修复 #1（`ind_felt_lamp_occ` 宏守卫）与 #2（`!gb.is_glass` 预算对齐）并复验通过 |
| SVGF 去遮挡与玻璃时域盲审 | `claude-opus-5-5-medium` (`agy-experts`) | R30–R31 `svgf.h` 凹二次曲面边界、脏矩形、负 `history_len` 隔离与 NEON/标量对称性 | 数学验证 `eval_area_shadow_rect` 全部奇点安全；采纳 C1 建议将 `DisoccludeDirtyRects` 扩容至 64 槽并加溢出全清兜底；其余 C2/I1/I2/I4/I5 对照源码逐项证实安全 |
| 场景遍历与无偏 MC 数学盲审 | `claude-sonnet-5-5-high` (`agy-experts`) | R28–R29 `scene.h` 8×8 Tile 景深界、4-lane NEON、`ACG_AREA_STRATIFY`/`ACG_FLUX_NEE` 无偏性与 `ACG_GLASS_SPLIT=3` | 独立发现 `ACG_AREA_STRATIFY` `u==1.0f` IEEE-754 舍入边界并采纳 23-bit 整数拼装修复；核实 `ACG_GLASS_SPLIT=3` 严格无偏且 `camera_screen_z` 垂直投影界严密 |
| CUDA H100 与 NVCC 盲审 | `claude-opus-5-5-high` (`agy-experts`) | R32 `launch_map.h`、`svgf_cuda.cuh`、`__grid_constant__`/`__launch_bounds__`、同步与 FP16 溢出检查点 | 确认 `const __grid_constant__` 传 `const&` 合法且 `svgf_cuda.cuh` 零 `__syncthreads()` 死锁风险，记录真机 H100 `compute-sanitizer` 验收清单 |
| 外部跨组件契约盲审 ×2 | `gpt-6.2-sol` (`pal-gpt`) | R28–R29 `scene.h` 与 R32 CUDA 独立边界审计 | 独立定位并复现 `ACG_AREA_STRATIFY` `u=(half+jx)*.5f` 在 `half=1, jx=1-2^-24` 舍入至 `1.0f` 的端点缺陷（已采纳修复） |

---

## 9. Wave 3 降噪减半、70+ FPS 实时引擎与总 MSE 再降 −48.3%（Rounds 33–37 + 8 路盲审加固）

Wave 3 由 5 路隔离工作树 `implementer` 并行实现并依次合入（`96ee5f4`..`c79230f`），随后经 **8 路独立正交盲审**（1 本地 `task-reviewer` `pro` + 5 路 Claude Sonnet/Opus + 2 路 GPT-6.2-Sol）完成全量边角加固（`a26a80b`）。在关闭新增开关时继续保持 40/40 图像 0 字节逐位一致；开启 Wave 3 全套开关后，**720p 15 核纯 CPU 达到 65.8–72.3 FPS，同时将 1024-spp 去噪底总 NF-RMSE 由 R32 的 `0.00919` 骤降至 `0.00661`（−28.1% RMSE / −48.3% 总 MSE，较原基线 −72.3% 总 MSE）**。

### 9.1 Rounds 33–37 与加固里程碑摘要

| 轮次 / 提交 | 核心改动 | 关键收益与验证结论 |
|---|---|---|
| R33 (`96ee5f4`, W3-B) | 0 栈帧尾调用叶函数 `visibility_with_inverse` / `visibility_interior_objects` 与无阴影射线 `direct_sample_sp_area_vis1`；编译期认证十字型净台面 `primary_slate_cross_clear` / `clears_table_cross`、4 条平面木质库边解析直击 `downward_hits_clear_timber_top` 及 `PackedTable4::slate_by` 向上台板早退 | **100% 0-byte 精确加速**：独占 ABBA `15t_R32_60_g8` render **−13.24%** / total **−10.65%**；3 模式本地 ASan/UBSan + 3 模式 `i1` GCC 14 全通过 |
| R34 (`fe9b942`, W3-A) | 增量静态 G-buffer（仅脏矩形更新 `Pass 1A`，绕开 98%+ 静态像素重打包）、融合 Pass 1+2 消除 `irrad_` DRAM 往返、原位 `prev_hist_` 更新（脏矩形快照写入 `next_hist_` 零冲突）、`process_to_rgb8` 融合重调制与 16-bit 精确 LUT 色调映射 | **100% 0-byte 精确加速**：独占 ABBA `15t_R32_60_g8` `svgf_ms`（含色调映射）由 **`4.75 → 2.60 ms`（−45.3%）**，total **−17.64%**；将 R32 预设纯靠引擎推进至 **72.2 FPS** |
| R35 (`053eee6`, W3-C) | 新增 `ACG_SVGF_BALL_TEMPORAL=0|1`（零额外标志位、速度自适应不透明球时域累积 + 空间滤波旁路，复用 `read_prev_hist` 兼容原位历史）与 `ACG_RT_BALL_SPP` / `ACG_RT_BALL_HALO`；修复 `i1` GCC 14 x86-64 `-mfma` `luma()` 跨分支 1-ULP 收缩差异（显式 `std::fmaf`） | 不透明球 1024-spp NF-RMSE 由 `0.04115` 骤降至 **`0.02326`（−43.5% RMSE / −68.1% MSE）**，`BallROI` −23.3%，静止开球球架全部 14 颗不透明球平滑时域累积；`run.slurm` 54/54 对齐 |
| R36 (`c74d729`, W3-D) | 新增严格无偏零阴影射线 `ACG_UNOCC_AREA_SPP=0|2|4`（2×1 反偶 / 2×2+4×1+1×4 多重抖动面光分层并同步 `out_nee_scale`）、`ACG_SVGF_ADAPTIVE_LEVELS=0|1|2`（收敛静态台呢/库边跳过粗尺度 L1/L0 滤波 + `bool HasSkip` 编译期特化实现关闭时零开销）与 `ACG_SVGF_SPEC_DEMOD=0|1|2`（高光安全去调制） | **画质与速度双赢**：`Felt` NF-RMSE −35.6%、`Cushion` −19.4%、`Timber` −9.9%、`Ghost` −16.6%；`svgf_ms` 进一步降至 **2.02–2.39 ms**；`HasSkip` 消除关闭时 +5.6%..+8.0% 回归；`run.slurm` 57/57 对齐 |
| R37 (`c79230f`, W3-E) | 接通 `ACG_CUDA_SVGF=0|1` GPU 驻留全链路：`DirtyRectPlan` 仅上传球脏矩形 `cudaMemcpy2DAsync`、GPU 融合 `gpu_display_byte` RGB8 色调映射、RAII `CudaEventGuard`/`CudaBuffer<T>`、`ACG_CUDA_TIMING=1` 逐阶段计时拆解、透传 `svgf_spec_demod` 并校验 CPU 专属开关互斥 | CPU 二进制体积与 R36 逐字节相等（`970,960 B`），40/40 0-byte 一致；mock-NVCC `sm_90` 主机/设备编译 0 错误；本机与 `i1` GCC 14 `-DACG_CUDA_EMU` 全通过；`run.slurm` 58/58 对齐 |
| Audit Fix (`a26a80b`) | 落定 8 路盲审全部证实发现：`svgf.h` Pass 2 跨行 `flags_` 改用零开销 relaxed 原子加载/存储并补全 `self_ok` `+Inf` 法线防护；`scene.h` `eval_unocc_area_sp` 模板化 `FeltPass` + 强化 45° 木边斜接与板宽编译期认证 + `clears_table_*` 自保护；`render.cu` 修复玻璃光晕下不透明球 `rt_ball_spp` 优先级、透传 `unocc_area_spp`、拒绝 `ACG_CUDA_SVGF=1` + 显式 `ACG_SVGF_SEPARABLE=0`、补齐 `pilot_gpu_ms` D2H 计时；`svgf_cuda.cuh` 增加跨流 `cudaStreamWaitEvent` 同步 | 40/40 0-byte 回归、3 模式本机 ASan/UBSan（`FP16+OMP+CUDA_EMU`/`NO_FP16`/`NO_FAST_HOTPATH`）、`i1` GCC 14 双模式、mock-NVCC `sm_90` 与独占 6 组 ABBA 全零退化通过 |

### 9.2 Wave 3 1024-spp A/B 去噪底帕累托与 Leave-One-Out（720p，稳态帧 22–27，`ACG_TEMPORAL_SEED_ROTATE=1`，Apple M5 Pro 15 核，`HEAD=a26a80b`）

所有 `R37_*` 档位在 `R32_60` 核心配置上叠加 Wave 3 默认组合（`ACG_SVGF_BALL_TEMPORAL=1`、`ACG_RT_BALL_SPP=8`、`ACG_UNOCC_AREA_SPP=2`、`ACG_SVGF_ADAPTIVE_LEVELS=1`、`ACG_SVGF_SPEC_DEMOD=2`）；独占零干扰 3 轮中位数 `ACG_TIMING_ONLY=1`。

| 配置 | 稳态耗时 / **FPS** | `ren` / `svgf` / `gbuf` (ms) | **Full RMSE** | **BallROI** | **Glass(+2px)** | **Ghost** | **Flicker** |
|---|---:|---:|---:|---:|---:|---:|---:|
| `def_k5_L4_2spp`（原基线） | 110.78 ms / **9.0 FPS** | 83.25 / 27.08 / 0.17 | `0.01255` | `0.03851` | `0.17028` | `0.01401` | `0.01005` |
| `R27_FULL_g16`（R27 预设） | 17.07 ms / **58.6 FPS** | 13.75 / 2.50 / 0.50 | `0.00915` | `0.02179` | `0.05324` | `0.01068` | `0.00554` |
| `R32_60_g8_s2`（Wave 2 跑在 R37 引擎） | 13.85 ms / **72.2 FPS** | 10.51 / 2.52 / 0.53 | `0.00919` | `0.02173` | `0.04340` | `0.01087` | `0.00539` |
| `R32_60_g16_s2`（Wave 2 高质玻璃） | 15.17 ms / **65.9 FPS** | 11.92 / 2.60 / 0.49 | `0.00913` | `0.02107` | `0.03212` | `0.01085` | `0.00519` |
| **`R37_FAST_g8_s1`（70-FPS 极速档）** | **14.31 ms / 69.9 FPS** | **11.13 / 2.36 / 0.49** | **`0.00671`** | **`0.01686`** | **`0.04340`** | **`0.00920`** | **`0.00465`** |
| **`R37_60_g8_s2`（推荐 66-FPS 均衡档）** | **15.19 ms / 65.8 FPS** | **12.15 / 2.39 / 0.50** | **`0.00661`** | **`0.01667`** | **`0.04340`** | **`0.00907`** | **`0.00452`** |
| **`R37_HQ_g16_b12_s2`（54-FPS 电影档）** | **18.55 ms / 53.9 FPS** | **15.29 / 2.44 / 0.49** | **`0.00639`** | **`0.01485`** | **`0.03212`** | **`0.00901`** | **`0.00405`** |
| LOO：`R37_60_g8_s2 − adaptive_levels` | 15.96 ms / 62.7 FPS | 12.68 / 2.48 / 0.55 | `0.00754` (+14.1%) | `0.01688` | `0.04340` | `0.00978` (+7.8%) | `0.00432` |
| LOO：`R37_60_g8_s2 − rt_ball_spp` | 13.85 ms / 72.2 FPS | 10.70 / 2.37 / 0.52 | `0.00775` (+17.2%) | `0.02605` (+56.3%) | `0.04340` | `0.00967` | `0.00693` (+53.3%) |
| LOO：`R37_60_g8_s2 − ball_temporal` | 17.25 ms / 58.0 FPS | 13.72 / 2.73 / 0.52 | `0.00706` (+6.8%) | `0.02073` (+24.4%) | `0.04340` | `0.00902` | `0.00556` (+23.0%) |
| LOO：`R37_60_g8_s2 − spec_demod` | 15.62 ms / 64.0 FPS | 12.46 / 2.36 / 0.53 | `0.00705` (+6.7%) | `0.01692` | `0.04340` | `0.00971` (+7.1%) | `0.00454` |
| LOO：`R37_60_g8_s2 − unocc_area_spp` | 16.06 ms / 62.3 FPS | 12.82 / 2.43 / 0.55 | `0.00685` (+3.6%) | `0.01673` | `0.04340` | `0.00926` (+2.1%) | `0.00465` |

- **静止开球球架（`frame_000000`，16 帧稳态 `f10..15`）**：`R37_f0_rack_s1` 达 **`13.84 ms`（72.3 FPS，`svgf=2.02 ms`）**，`R37_f0_rack_s2` 达 **`14.99 ms`（66.7 FPS，`svgf=2.09 ms`）**，`glass_temp=8,8`、`ball_temp=14`（全部 14 颗不透明球平滑时域累积）。
- **逐材质 Frame 27 1024-spp 去噪底 MSE 剖析（指导 Wave 4 靶点）**：

| 材质 | 面积占比 | `R32_60_g8_s2` NF-RMSE (MSE 占比) | **`R37_60_g8_s2` NF-RMSE (MSE 占比)** | **`R37_HQ_g16_b12_s2` NF-RMSE** | Wave 3 降幅 |
|---|---:|---:|---:|---:|---:|
| **Felt（台呢）** | 58.5% | `0.00928` (60.4%) | **`0.00598` (49.8%)** | **`0.00584`** | **−35.6%** |
| **Timber（木质库边）** | 21.9% | `0.00740` (14.4%) | **`0.00667` (23.2%)** | **`0.00667`** | **−9.9%** |
| **BallOpaque（不透明球）** | 0.7% | `0.04115` (13.7%) | **`0.02326` (8.7%)** | **`0.01923`** | **−43.5%** |
| **Cushion（橡胶库边布）** | 6.7% | `0.00840` (5.6%) | **`0.00677` (7.3%)** | **`0.00677`** | **−19.4%** |
| **Floor（地板）** | 10.7% | `0.00523` (3.5%) | **`0.00496` (6.3%)** | **`0.00496`** | **−5.2%** |
| **BallGlass（玻璃球）** | 0.1% | `0.03613` (1.5%) | **`0.03613` (3.0%)** | **`0.02529`** | 0.0%（`g16` −30.0%） |
| **Other（袋口/屏/灯）** | 1.5% | `0.00700` (0.9%) | **`0.00693` (1.7%)** | **`0.00693`** | **−1.0%** |
| **All（全帧）** | 100.0% | `0.00913` | **`0.00648`** | **`0.00626`** | **−29.0% RMSE (−49.6% MSE)** |

- **可视化热力图验真**（仓库外 `~/study/docs/acg-group-report/rt-pareto-720p-f27-r37.png`）：四联图（`def_k5_L4_2spp` | `R32_60_g8_s2` | `R37_60_g8_s2` | `1024-spp Ref`）与 8× 误差热力图显示，Wave 3 使左半场无遮挡台呢接近全黑参考噪声底、不透明球橙白亮点几乎消失，并清晰暴露出 Wave 4 三大高 ROI 靶点：（1）上部木质库边（`Timber` 占残余 MSE **23.2%**，木纹与清漆高光仍受 SVGF L1 模糊）；（2）右侧球后 V 型 `fallback_cells` 半影/尾迹区（`Felt` 占残余 MSE **49.8%**）；（3）渲染阶段 `render_ms = 11.1–12.2 ms`（占全帧 78%）。

### 9.3 Rounds 33–37 八路独立盲审 Consultation Receipt Table

| 顾问 / 代理 | 模型与池 | 职责范围 | 独立发现与采纳裁决 |
|---|---|---|---|
| 本地独立代码与 CI 审计 | `task-reviewer` (`pro`, 本地只读) | `47a3bd3..c79230f` 全量 diff、11 组宏矩阵、24/24 ASan/UBSan、16 帧端到端烟测、`run.slurm` 58/58 + 17/17 | **0 Critical / 0 Important / 3 Minor**；全部 3 项（`eval_unocc_area_sp` 未用参数、`PathControl` 透传 `unocc_area_spp`、`ACG_CUDA_SVGF` + `ACG_SVGF_SEPARABLE=0` 显式校验）已采纳修复 |
| `scene.h` 几何与可见性盲审 | `claude-sonnet-5-5-high` (`agy-experts`) | R33 十字净台面、4 条木边解析直击、`slate_by` 早退与 0 栈帧 `visibility_with_inverse` | 0 Critical；采纳强化 `certify_timber_top` 45° 斜接边证明、`certify_primary_slate_cross` 板宽证明与 `clears_table_*` `inverse.y > 0` 防护；其余 A1/B2 对照源码证实已有上层守卫 |
| `scene.h` 无偏分层与 MIS 盲审 | `claude-sonnet-5-5-high` (`agy-experts`) | R36 `eval_unocc_area_sp`（2×1 / 2×2+4×1+1×4）无偏数学证明、MIS 对称性与 `direct_sample_sp_area_vis1` | 数学证真 2×1 与 2×2+4×1+1×4 边缘严格均匀无偏；**捕获 `eval_unocc_area_sp` 硬编码 `FeltPass::Full` 模板参数缺陷**，已采纳模板化并补增 Basis+Residual=Full 单测 |
| `svgf.h` Pass 1A/1B 盲审 | `claude-sonnet-5-5-high` (`agy-experts`) | R34 增量静态 G-buffer、原位历史快照与脏矩形合并 | 0 Critical / 0 Important；采纳 `self_ok` 增加 `std::isfinite(n2)` 防止 `+Inf` 法线误放行并补增单测 |
| `svgf.h` Pass 2 并发与 NEON 盲审 | `claude-opus-5-5-medium` (`agy-experts`) | R34–R36 Pass 2 融合去调制、NEON Path A/B、`ball_temporal` 与 `adaptive_levels` | **捕获 Pass 2 跨行 `flags_` 读写形式数据竞争（I-2）**，已采纳零开销 relaxed 原子加载/存储修复；核验 I-1 原位历史跳过语义一致并补注释 |
| `svgf.h` Pass 3/4 模板特化盲审 | `claude-sonnet-5-5-high` (`agy-experts`) | R34–R36 `HasSkip` 特化、分离式环形缓冲与 `Rgb8RemodSink` | 0 Critical / 0 Important；逐项确认 `levels==1` 历史写入、线程私有 `prev_y1`、行缓冲尺寸与跨行守卫完备 |
| CUDA SVGF 与 `run.slurm` 契约盲审 | `gpt-6.2-sol` (`pal-gpt`) | R37 `svgf_cuda.cuh`、`DirtyRectPlan`、融合 RGB8、`ACG_CUDA_TIMING` 与 `run.slurm` | 0 Critical / **2 Important / 1 Minor**；全部采纳修复：`ACG_CUDA_SVGF=1` 拒绝显式 `ACG_SVGF_SEPARABLE=0`、`CudaSvgfState` 增加非阻塞跨流 `cudaStreamWaitEvent` 同步、将 pilot D2H 纳入 `pilot_gpu_ms` |
| `render.cu` CPU 热路径与 LUT 盲审 | `gpt-6.2-sol` (`pal-gpt`) | R34–R36 `display_byte_lut` IEEE-754 精确性、`render_row_fast`、`stamp_svgf_balls` 与 `spec_demod` | 0 Critical / **1 Important / 1 Minor**；验证 LUT 全浮点数精确一致；采纳修复玻璃光晕下不透明球 `rt_ball_spp` 优先级冲突与 `PathControl` 透传 `unocc_area_spp` |

---

## 10. Wave 4 75–88 FPS 引擎、木边/半影误差再降与 GPU 驻留全齐平（Rounds 38–42 + 6 路盲审加固）

Wave 4 由 5 路隔离工作树 `implementer` 并行实现并依次合入（`a898b55`..`03c0ffc`），随后经 **6 路独立只读盲审**（1 本地 `task-reviewer` `pro` + 5 路 `agy-experts` Claude Opus/Sonnet；`pal-gpt` Sub2API 本轮持续 6m0s 超时已如实记入凭据表）完成全量竞态、NaN 对称性与编译期几何守卫加固（`89e744f`）。在关闭新增开关时继续保持 **40/40 图像 0 字节逐位一致**；在完全同口径的 Section 9.2 基准下，**720p 15 核纯 CPU 达 73.8–80.0 FPS（静止开球球架 79.9–87.8 FPS，`svgf_ms` 首次压破 2.0 ms 下探 `1.76 ms`），64.4 FPS 电影高质档将总 NF-RMSE 压至 `0.00582`（F27 `0.00565`，较原基线 −79.8% 总 MSE），150 帧稳态开启 `static_alpha_min=0.01` 达 `0.00389`**。

### 10.1 Rounds 38–42 与加固里程碑摘要

| 轮次 / 提交 | 核心改动 | 关键收益与验证结论 |
|---|---|---|
| R38 (`a898b55`, W4-C) | 无分支房间/屏风/光源解析交点、0 栈帧弹跳与面光可见性叶函数、球井提前剔除、4-lane NEON BRDF 评估 | **100% 0-byte 精确加速**：与 W4-D 共同驱动同配置 `W3_R37_60_g8_s2 → W4_R37_60_g8_s2` 独占提速 **−7.22%**（`14.83 → 13.76 ms`），40/40 0-byte 与双平台验证全通过 |
| R39 (`ae30e3d`, W4-D) | 7 KB IEEE-754 精确色调映射 LUT + 8-wide NEON 色调映射、融合 CPU 增量 G-buffer（消除二次遍历）、环形 `smooth_var` 行缓冲与内联 `soft_atan2_pos` | **100% 0-byte 精确加速**：`gbuffer_ms` 腰斩 **−47.8%（`0.46 → 0.24 ms`）**，`svgf_ms` 降至 **`1.76–2.07 ms`**，40/40 0-byte 逐位一致 |
| R40 (`675e1b5`, W4-A) | 编译期认证平面木质库边（`timber_top_lamp_unoccluded`）并新增 `ACG_UNOCC_TIMBER=0\|1\|2`（模式 1 跳过无遮挡木边面光阴影射线；模式 2 复用无偏 2×1/4× 多重抖动面光分层 `ACG_UNOCC_AREA_SPP`） | **无偏降噪**：F27 `Timber` NF-RMSE 由 `0.00667` 降至 **`0.00534`（−19.9% RMSE / −35.9% MSE）**，LOO 全帧 RMSE 贡献 −5.0% 且额外耗时仅 `+0.05 ms` |
| R41 (`6211316`, W4-B) | 新增 `ACG_PENUMBRA_CLIP=0\|1`（裁切矩形精准判定内部无遮挡区，消除台呢外圈 `fallback_cells` 伪影并省去多余阴影射线）、`ACG_ANALYTIC_STRATIFY=0\|1`（解析直照 $z$ 切片精确分层，不改动 MC 期望）及 `ACG_SVGF_STATIC_ALPHA_MIN`（可配置静态极限学习率，默认 `0.05`，支持 `0.01`） | **画质速度双赢**：`ACG_PENUMBRA_CLIP=1` 单独省 **`−0.78 ms`（−5.4%）** 并彻底抹平热力图台呢四周外框误差；`ACG_ANALYTIC_STRATIFY=1` 将 `Ghost` 由 `0.00920` 压至 `0.00896`；150 帧稳态 `static_alpha_min=0.01` 将 `Full` 从 **`0.00457 → 0.00389`（−14.9% RMSE / −27.5% MSE，0 ms 开销）** |
| R42 (`03c0ffc`, W4-E) | CUDA 侧全面追平 Wave 3/4：`svgf_cuda.cuh` 补齐 `ball_temporal`、高光安全去调制、`adaptive_levels`、可配置 `static_alpha_min`（`s_hist_cap` 自动放宽）、GPU 逐像素 RT 自适应预算 `gpu_rt_adaptive_budget`（同步透传 `unocc_timber`、`analytic_stratify`、`!ph.clipped_cell`）；同步更新 `run.slurm` 62/62 环境变量与 16/16 源码核查 | CPU 侧 40/40 0-byte 严格一致；2 模式本地 ASan/UBSan（含 `-DACG_CUDA_EMU`）与 `i1` GCC 14 全通过；mock-NVCC `clang++ -x cuda --cuda-gpu-arch=sm_90` 主机+设备 **0 错误** |
| Audit Fix (`89e744f`) | 落定 6 路盲审全部证实与预防性发现：`svgf.h` 引入只读 `in_flags_` 拆分 Pass 2 跨行读写彻底根除 C++17 形式数据竞争（顺带再降 `svgf_ms` **−2.69%**）、`eval_irrad_pixel`/`eval_irrad_4` 统一要求 `(f_loc & 0x20u)`、补全 `m1 && !m0` / `kDisWakeMask` / `skip_mask != 0u` 防护；修复 `eval_area_shadow_rect` 在 arm64 NEON（`vmaxnmvq_f32`）与 x86-64 标量路径上的 NaN 对称性；`scene.h` 增加 `pocket_top >= table_box.b.y` 编译期 `static_assert`；`render.cu` 在 `!do_static_safe` 时置 `GbufferCpuScratch::safe_valid = false`；补增 `(H1)` 回归单测 | 40/40 0-byte 回归、ASan/UBSan（含 `-DACG_CUDA_EMU`）、`i1` x86-64 GCC 14、mock-NVCC `sm_90`（0 错误）与独占 ABBA（全帧再快 **−2.80%**）全通过 |

### 10.2 Wave 4 1024-spp A/B 去噪底帕累托、Leave-One-Out 与 150 帧稳态（720p，稳态帧 22–27，同口径 Section 9.2，Apple M5 Pro 15 核，`HEAD=89e744f`）

为保证与 Section 9.2 严格同口径可比，所有 `R42_*` 档位均在 Section 9.2 `R37_60_g8_s2` 全量参数（`ACG_BVH=rebuild`、`ACG_ANALYTIC_MODE=hybrid`、`ACG_PRIMARY_NEE=2`、`ACG_INDIRECT_NEE=2`、`ACG_RR_START=0`、`ACG_GLASS_SPLIT=3`、`ACG_AREA_STRATIFY=1`、`ACG_FLUX_NEE=1`、`ACG_RT_ADAPTIVE=2`、`ACG_RT_GLASS_SPP=8`、`ACG_RT_GLASS_HALO=2`、`ACG_RT_BALL_SPP=8`、`ACG_RT_DISOCCLUDE=2`、`ACG_STBN=1`、`ACG_SVGF=2` `L2 k3 step_base=3 FP16 Separable StaticCap Amortize GlassTemporal BallTemporal SpecDemod=2 UnoccArea=2`）之上叠加 Wave 4 开关（`ACG_UNOCC_TIMBER=2`、`ACG_PENUMBRA_CLIP=1`、`ACG_ANALYTIC_STRATIFY=1`）；耗时为同会话冷却交错 3 轮中位数 `ACG_TIMING_ONLY=1`（同时复测已编译 Wave 3 `HEAD=022e787` 作为直接参照）。

| 配置 | 稳态耗时 / **FPS** | `ren` / `svgf` / `gbuf` (ms) | **Full RMSE** | **BallROI** | **Glass(+2px)** | **Ghost** | **Flicker** |
|---|---:|---:|---:|---:|---:|---:|---:|
| `def_k5_L4_2spp`（原基线） | 110.78 ms / **9.0 FPS** | 83.25 / 27.08 / 0.17 | `0.01255` | `0.03851` | `0.17028` | `0.01401` | `0.01005` |
| `W3_R37_60_g8_s2`（Wave 3 `022e787`） | 14.83 ms / **67.4 FPS** | 11.83 / 2.29 / 0.46 | `0.00661` | `0.01667` | `0.04340` | `0.00907` | `0.00452` |
| `W4_R37_60_g8_s2`（Wave 4 `89e744f` 同配置 0-byte） | 13.76 ms / **72.7 FPS** | 11.14 / 2.16 / 0.24 | `0.00661` | `0.01667` | `0.04340` | `0.00907` | `0.00452` |
| **`R42_FAST_g8_s1`（80-FPS 极速档，1 spp）** | **12.49 ms / 80.0 FPS** | **9.98 / 1.98 / 0.24** | **`0.00629`** | **`0.01688`** | **`0.04340`** | **`0.00901`** | **`0.00484`** |
| **`R42_60_g8_s2`（推荐 75-FPS 均衡档，`al=1`）** | **13.32 ms / 75.1 FPS** | **10.77 / 2.07 / 0.23** | **`0.00611`** | **`0.01648`** | **`0.04340`** | **`0.00886`** | **`0.00444`** |
| **`R42_60_al2_s2`（74-FPS 细化档，`al=2`）** | **13.55 ms / 73.8 FPS** | **11.04 / 2.02 / 0.24** | **`0.00610`** | **`0.01673`** | **`0.04340`** | **`0.00896`** | **`0.00477`** |
| **`R42_HQ_g16_b12`（64-FPS 电影档，`g16 b12 u4`）** | **15.53 ms / 64.4 FPS** | **13.04 / 2.00 / 0.24** | **`0.00582`** | **`0.01489`** | **`0.03212`** | **`0.00881`** | **`0.00429`** |
| LOO：`R42_60_al2_s2 − unocc_timber` | 13.50 ms / 74.1 FPS | 10.97 / 2.04 / 0.25 | `0.00642` (+5.2%) | `0.01673` | `0.04340` | `0.00896` | `0.00479` |
| LOO：`R42_60_al2_s2 − penumbra_clip` | 14.33 ms / 69.8 FPS | 11.74 / 2.09 / 0.24 | `0.00625` (+2.5%) | `0.01675` | `0.04340` | `0.00898` | `0.00492` |
| LOO：`R42_60_al2_s2 − analytic_stratify` | 13.35 ms / 74.9 FPS | 10.81 / 2.04 / 0.24 | `0.00614` (+0.7%) | `0.01694` | `0.04340` | `0.00920` (+2.7%) | `0.00481` |

- **静止开球球架（`frame_000000`，28 帧稳态 `f12..27`）**：`R42_FAST_f0` 达 **`11.39 ms`（87.8 FPS，`ren=9.21 ms`、`svgf=1.76 ms`、`gbuf=0.19 ms`）**，`R42_60_al2_f0` 达 **`12.51 ms`（79.9 FPS，`ren=10.30 ms`、`svgf=1.79 ms`、`gbuf=0.19 ms`）**。
- **150 帧长稳态收敛（`frame_000027` 重复 150 帧，`R42_60_al2_s2`，第 149 帧 1024-spp A/B）**：`ACG_SVGF_STATIC_ALPHA_MIN=0.05`（默认）得 `Full=0.00457` / `BallROI=0.01146` / `Glass=0.01308` / `Ghost=0.00820`；设为 **`0.01`** 后 0 ms 成本降至 **`Full=0.00389`（−14.9% RMSE / −27.5% MSE）**、`BallROI=0.01100`、`Glass=0.01308`、`Ghost=0.00759`。
- **逐材质 Frame 27 1024-spp 去噪底 MSE 剖析（指导 Wave 5 靶点）**：

| 材质 | 面积占比 | `W4_R37_60_g8_s2` NF-RMSE (MSE 占比) | **`R42_60_g8_s2` NF-RMSE (MSE 占比)** | **`R42_60_al2_s2` NF-RMSE (MSE 占比)** | **`R42_HQ_g16_b12` NF-RMSE** | Wave 4 降幅（`al2` vs `R37`） |
|---|---:|---:|---:|---:|---:|---:|
| **Felt（台呢）** | 58.5% | `0.00598` (49.8%) | `0.00563` (51.9%) | **`0.00553` (51.0%)** | **`0.00532`** | **−7.5%** |
| **Timber（木质库边）** | 21.9% | `0.00667` (23.2%) | `0.00534` (17.5%) | **`0.00534` (17.8%)** | **`0.00534`** | **−19.9% (−35.9% MSE)** |
| **BallOpaque（不透明球）** | 0.7% | `0.02326` (8.7%) | `0.02327` (10.2%) | **`0.02327` (10.4%)** | **`0.01924`** | 0.0%（`b12` −17.3%） |
| **Cushion（橡胶库边布）** | 6.7% | `0.00677` (7.3%) | `0.00633` (7.5%) | **`0.00633` (7.6%)** | **`0.00633`** | **−6.5%** |
| **Floor（地板）** | 10.7% | `0.00496` (6.3%) | `0.00496` (7.4%) | **`0.00496` (7.5%)** | **`0.00496`** | 0.0% |
| **BallGlass（玻璃球）** | 0.1% | `0.03613` (3.0%) | `0.03613` (3.5%) | **`0.03613` (3.6%)** | **`0.02529`** | 0.0%（`g16` −30.0%） |
| **Other（袋口/屏/灯）** | 1.5% | `0.00693` (1.7%) | `0.00686` (1.9%) | **`0.00686` (2.0%)** | **`0.00686`** | **−1.0%** |
| **All（全帧）** | 100.0% | `0.00648` | `0.00597` | **`0.00592`** | **`0.00565`** | **−8.6% RMSE (−16.5% MSE)** |

- **可视化热力图验真**（仓库外 `~/study/docs/acg-group-report/rt-pareto-720p-f27-r42.png`）：四联图（`def_k5_L4_2spp` | `W4_R37_60_g8_s2` | `R42_60_al2_s2` | `1024-spp Ref`）与 8× 误差热力图直观证实：（1）R37 台呢四周及中袋边亮紫色 `Felt_FB_Edge` 轮廓线已被 `ACG_PENUMBRA_CLIP=1` 彻底消除；（2）木质库边绝大部分亮紫条纹已大幅暗化，仅在东北角悬空屏风（`Screen`/`Grille`）正下方残留一块清晰矩形亮斑（因 `timber_top_lamp_unoccluded` 保守避让了屏风 AABB）；（3）右侧运动球后 V 形阴影尾迹（`Felt` 仍占 51.0% 残余 MSE）与运动中退回 `cap=1` 的不透明/玻璃球（合占 14.0% MSE 于 0.8% 面积）成为 Wave 5 最直接的高 ROI 画质靶点，而 `render_ms = 10.0–11.0 ms`（占全帧 81%）则是冲刺 90+ FPS 的核心速度靶点。

### 10.3 Rounds 38–42 六路独立盲审 Consultation Receipt Table

| 顾问 / 代理 | 模型与池 | 职责范围 | 独立发现与采纳裁决 |
|---|---|---|---|
| 本地独立代码与 CI 审计 | `task-reviewer` (`pro`, 本地只读) | `022e787..03c0ffc` 全量 diff、21 组宏编译矩阵、ASan/UBSan、mock-NVCC `sm_90`、`run.slurm` 62/62 + 16/16 | **0 P0 / 2 P1**；全部采纳修复：Pass 2 `in_flags_` 只读副本彻底消除跨行竞争、`eval_irrad_pixel`/`eval_irrad_4` 统一强制 `(f_loc & 0x20u)` 守卫并补增回归单测 |
| `scene.h`/`ball_bvh.h` W4-C 盲审 | `claude-opus-5-5-medium` (`agy-experts`) | R38 无分支房间/屏风/光源、0 栈帧弹跳与球井剔除（3m0s 部分返回） | 采纳 `pocket_top >= table_box.b.y` 编译期 `static_assert` 强化几何前提 |
| W4-A/B 木边认证、裁切与解析分层盲审 | `claude-opus-5-5-medium` (`agy-experts`) | R40–R41 `timber_top_lamp_unoccluded`、`penumbra_grid.h` 裁切矩形与 `analytic_stratify` 无偏性 | 验证 `clip_rect_static_clear` 与对合性质；所提 MIS 部分回退（对照 `soft_intervals.h:133` 证实失败与 `q.z` 无关）与 2 角 vs 4 角风险（主相机严格正交）均证伪 |
| W4-D/B `svgf.h` 与 `soft_intervals.h` 盲审 | `claude-sonnet-5-5-high` (`agy-experts`) | R39/R41 `smooth_var` 环缓冲、`soft_atan2_pos`、NEON `eval_area_shadow_rect` 与去遮挡掩码 | 独立复核 Pass 2 `flags_` 竞态并捕获 NEON `vmaxnmvq_f32` 与 x86 标量 `std::max` NaN 不对称；连同 `m1 && !m0`、`kDisWakeMask`、`skip_mask != 0u` 防护全部采纳修复 |
| W4-D/B `render.cu` LUT 与融合 G-buffer 盲审 | `claude-opus-5-5-medium` (`agy-experts`) | R39 7 KB 精确 LUT、8-wide NEON 色调映射、`fill_safe_span` 与 `GbufferCpuScratch` 生命周期 | 核实 `fill_safe_span` `mode==1` 回绕与 Phase-2 顺序正确；采纳在 `!do_static_safe` 时显式置 `safe_valid = false` 防止跨模式脏缓存 |
| W4-E CUDA `svgf_cuda.cuh`/`launch_map.h` 盲审 | `claude-opus-5-5-medium` (`agy-experts`) | R42 GPU 驻留 SVGF 追平、`gpu_rt_adaptive_budget` 与 `render.cu` CUDA 接缝 | 所提历史写入/标志位与 `rt_disocclude` 风险经对照完整源码逐项证伪（Pass 2 写 `next_hist`、Pass 1 每帧覆写 `flags`、`__CUDACC__` 已显式拒绝 `rt_disocclude`） |
| 外部跨组件契约盲审（未达成） | `gpt-6.2-sol` (`pal-gpt`) | Wave 4 跨组件契约与边界复核 | Sub2API 通道全部 4 次尝试均于 6m0s 超时未返回，本轮审计结论以上述 6 路独立完成审计与实测验证为准 |

---

## 11. Wave 5 98-FPS 静止 / 81-FPS 运动突破、无偏深层降噪与全量 CUDA 尾迹齐平（Rounds 43–47 + 6 路盲审加固）

Wave 5 针对 Wave 4 8-seed `Bias²/Var` 剖析、16 子区域误差热力图与 15 核 `sample` CPU 热点暴露的五大瓶颈（13.9% OpenMP 尾行等待与 2-spp 未进 NEON 批处理、平面木边 79.7% 过模糊偏差、静止半影 55.2% 暗化偏差与尾迹 0 额外 SPP、屏风下方木边 1-spp 亮斑与弹跳白噪声、depth-1 RR 方差级联与运动球缺失重投影、CUDA 侧缺失 GPU 驻留阴影尾迹），由 **5 路 `Workspace: "share"` `implementer` 并行研发并依次合入（`27865a8`..`7ced4e5`）**，随后经 **6 路独立只读盲审**（1 本地 `task-reviewer` `pro` + 5 路 `agy-experts` Claude Opus/Sonnet；Gemini-4 Carbon/Neon 本轮因长思考超时未返回，改由同级独立 Claude 视角补齐全部 6 个切片，均如实记入凭据表）完成全部证实与预防性发现加固（`139add2`）。在关闭新增开关时继续保持 **40/40 图像 0 字节逐位一致**；在严格同口径 Section 9.2 基准下，**720p 15 核纯 CPU 静止开球球架冲上 `10.19 ms`（98.1 FPS，`ren=7.98 ms`、`svgf=1.77 ms`），2-spp 静止档达 `11.10 ms`（90.1 FPS）；运动开球 1-spp 极速档达 `12.32 ms`（81.2 FPS）且以 `Full=0.00606` 反超 Wave 4 2-spp 均衡档；64.6 FPS 档将总 NF-RMSE 压至 `0.00549`（同帧率下远超 Wave 4 电影档 `0.00582`）；56.7 FPS 电影档压至 `0.00522`（F27 `0.00510`，较原基线 −83.5% 总 MSE）；150 帧稳态 `static_alpha_min=0.01` 降至 `0.00323`（`BallROI=0.00682`，较 Wave 4 再降 −38.0% RMSE / −61.6% MSE）**。

### 11.1 Rounds 43–47 与加固里程碑摘要

| 轮次 / 提交 | 核心改动 | 关键收益与验证结论 |
|---|---|---|
| R43 (`27865a8`, W5-C) | LPT 自适应行调度（`schedule(dynamic,1)` + 5 行滑动峰值与球/尾迹权重）、缓冲 `cerr_line`、统一 1/2/4-spp NEON `render_row_fast` 与去球掩码依赖的 `camera_stage2_batch4`、0 溢栈 4-lane/2-lane NEON `eval_unocc_area_sp` & `direct_sample_sp_area_vis1_pair2`、`timber_top_lamp_unoccluded` 快速放行、NEON `rail_grain`/`clip_table_part` 与 112 字节 `PrimaryPrefix16` Sobol 查找表 | **100% 0-byte 精确加速**：`render_rows` 尾栅栏等待 −55%，独占 ABBA 较 Wave 4 HEAD 提速 −7.3%~−8.4%（`R42_60_al2` 最低下探 `12.46 ms / 80.3 FPS`），40/40 + 9/9 0-byte 逐位一致 |
| R44 (`b96fd29`, W5-A) | 新增 `ACG_SVGF_ADAPTIVE_LEVELS=3`（方差门控平面 `Timber` `mid==2 && ny>0.99 && ovar<=0.02*(olum²+1e-4)` 跳过 L1，保护 `Floor`/`Timber_Side` 零退化）、`ACG_SVGF_STATIC_PENUMBRA=0\|1`（静态半影单元格标记 `static_safe=2u`，跳过 3×3 夹紧并禁止分摊跳帧）、`ACG_RT_WAKE_SPP=0..16`（阴影尾迹可配置 SPP 覆盖与平滑阶梯预算） | **偏差与尾迹双杀**：`Timber_Top_Unocc` −8.2% RMSE、`Felt_Penumbra_Static` 0 额外射线 −11.6% RMSE / −21.8% MSE、`Felt_Wake` 配合 `w4/w6` 降 −6.6%~−19.3% RMSE（`Ghost` −4.5%~−14.5%） |
| R45 (`d910d0e`, `993f8e4`, W5-D) | 屏风感知木边 4× 无偏面光分层 `ACG_UNOCC_TIMBER=3`（`timber_top_lamp_status` 三态 + 精确 `visibility_screen_only` 保留格栅透射 `{0, 0.35, 1}`，10 万射线 0-ULP 校验）与无偏一次弹跳时空蓝噪声 `ACG_BOUNCE_STBN=0\|1`（扩展 `StbnChannels=16` 为 7 个一次弹跳独立通道，16,384 样本无偏校验） | **定向消除东北角亮斑与间接噪点**：`Timber_Top_ScreenBlk` 暴降 **−28.0% RMSE / −48.2% MSE**（`0.00749 → 0.00539`），静态不透明球与台呢间接入射方差同步收敛 |
| R46 (`b6727c3`, W5-B) | 严格无偏深层俄罗斯轮盘 `ACG_RR_MODE=0..3`（保持 `sizeof(PathControl)==8`：`1` 跳过主球 d0/1 RR、`2` 全局跳过 d1 RR、`3` d0/1 平方根 RR）、Karis/Reinhard 压缩空间运动球双线性重投影与 3×3 同球方差夹紧 `ACG_SVGF_BALL_REPROJ=0..2`、静止不透明球预算重分配 `ACG_RT_STATIC_BALL_SPP=0..16` | **画质与速度兼得**：`ACG_RT_STATIC_BALL_SPP=4` 单独省 **`−0.92 ms`（−6.3%）** 同时静态球仍由 `0.02171 → 0.01650`（**−24.0% RMSE**）；`ACG_SVGF_BALL_REPROJ=2` 0 ms 成本再降 `BallROI` −3.3%、`Glass` −3.0%、`Flicker` −5.2%；`ACG_RR_MODE=2/3` 消除 d1 12.5× 萤火虫级联，总 RMSE 再降 −3.1%~−6.5% |
| R47 (`7ced4e5`, W5-E) | CUDA 侧全面追平 Wave 5：`svgf_cuda.cuh` 新增 GPU 驻留阴影尾迹分类核函数 `gpu_disocclude_classify_kernel`（128 线程共享内存规约 + 8 字节计数回传）、惰性缓冲管理、GPU 端 `ACG_RT_DISOCCLUDE=1\|2` + `ACG_RT_WAKE_SPP` + 方差门控 `ACG_SVGF_ADAPTIVE_LEVELS=3`；同步更新 `run.slurm` 68/68 环境变量与非 EMU 单测构建 | CPU 40/40 0-byte 严格一致；ASan/UBSan（EMU + 非 EMU）、mock-NVCC `sm_90` **0 错误**、`run.slurm` 68/68 零遗漏、`i1` Linux x86-64 GCC 14 全通过 |
| Audit Fix (`139add2`) | 落定 6 路盲审全部证实与预防性发现：`svgf.h` 修复 `reproject_moving_ball` 均匀 3×3 块 `std::clamp` UB 及 NaN/负值防护，收紧 `compute_disocclude_budget` 预算抬升条件并改为 O(1) 闭式降档；`svgf_cuda.cuh` 对齐 `gpu_rt_adaptive_budget` 独立 `if` 优先级与 `gpu_svgf_temporal_pixel` `static_safe==0u` 的 `allow_adapt` 语义，`gpu_atomic_add_u32` 优先守卫 `__CUDA_ARCH__` 并加 `static_assert(kTileBlockThreads==128)`；`scene.h` 将 `kBallClearPad` 改为编译期解析推导；`primary_sampling.h` 将 `bounce_dir_r2` 替换为代数独立的 `sqrt(23), sqrt(73)` 二维 Kronecker 步长（4D 最小间距 +27%）；`render.cu` 保护去遮挡静止球 SPP、强化 mode-3 遮挡掩码相等校验、强制 `ACG_BOUNCE_STBN=1` 要求 `ACG_STBN=1`、CUDA 日志补齐 `rt_wake_spp`；`check_soft_intervals.cpp` 补增 6 项专项回归（含 10 万点 `timber_top_lamp_status` fuzz） | 40/40 0-byte、5 模式本机 ASan/UBSan + `191×107` 全开关 6 帧端到端冒烟、负例 CLI、mock-NVCC `sm_90`（0 错误）、`run.slurm` 68/68 与 `i1` GCC 14 全通过 |

### 11.2 Wave 5 1024-spp A/B 去噪底帕累托、Leave-One-Out 与 150 帧稳态（720p，稳态帧 22–27，同口径 Section 9.2，Apple M5 Pro 15 核，`HEAD=139add2`）

所有 `R47_*` 档位均在 Section 10.2 `R42_60_al2` 全量参数之上叠加 Wave 5 开关（`R47_60_BAL` = `+ al=3 sp=1 ut=3 bstbn=1 ball_reproj=2 rr_mode=1 rt_static_ball_spp=4`；`R47_60_W4` = `BAL + wake_spp=4 rr_mode=2`；`R47_60_W4_RR3` = `BAL + wake_spp=4 rr_mode=3`；`R47_HQ_g16_b12` = `BAL + g16 b12 sb4 w6 rr_mode=3 u4`）；耗时为同会话冷却交错 3 轮中位数 `ACG_TIMING_ONLY=1`（同时复测 Wave 4 `HEAD=89e744f` 作为同会话直接参照）。

| 配置 | 稳态耗时 / **FPS** | `ren` / `svgf` / `gbuf` (ms) | **Full RMSE** | **BallROI** | **Glass(+2px)** | **Ghost** | **Flicker** |
|---|---:|---:|---:|---:|---:|---:|---:|
| `def_k5_L4_2spp`（原基线） | 110.78 ms / **9.0 FPS** | 83.25 / 27.08 / 0.17 | `0.01255` | `0.03851` | `0.17028` | `0.01401` | `0.01005` |
| `W4_R42_60_al2`（Wave 4 `89e744f`） | 13.06 ms / **76.6 FPS** | 10.63 / 1.96 / 0.23 | `0.00610` | `0.01673` | `0.04340` | `0.00896` | `0.00477` |
| `W5_R42_60_al2`（Wave 5 `139add2` 同配置 0-byte） | 13.29 ms / **75.2 FPS** (min `12.49`) | 10.66 / 2.14 / 0.25 | `0.00610` | `0.01673` | `0.04340` | `0.00896` | `0.00477` |
| **`R47_FAST_g8_s1`（81-FPS 极速档，1 spp）** | **12.32 ms / 81.2 FPS** | **9.78 / 2.06 / 0.24** | **`0.00606`** | **`0.01582`** | **`0.04217`** | **`0.00891`** | **`0.00449`** |
| **`R47_60_BAL`（79-FPS 均衡档，2 spp）** | **12.74 ms / 78.5 FPS** | **10.31 / 2.04 / 0.25** | **`0.00588`** | **`0.01564`** | **`0.04217`** | **`0.00892`** | **`0.00444`** |
| **`R47_60_W4`（推荐 73-FPS 综合甜点档）** | **13.76 ms / 72.7 FPS** | **11.27 / 2.01 / 0.25** | **`0.00569`** | **`0.01528`** | **`0.04217`** | **`0.00851`** | **`0.00434`** |
| **`R47_60_W4_RR3`（65-FPS 精修档，`rr_mode=3`）** | **15.49 ms / 64.6 FPS** | **13.01 / 2.01 / 0.25** | **`0.00549`** | **`0.01500`** | **`0.04217`** | **`0.00799`** | **`0.00418`** |
| **`R47_HQ_g16_b12`（57-FPS 电影档，`g16 b12 w6 u4`）** | **17.63 ms / 56.7 FPS** | **15.16 / 2.05 / 0.25** | **`0.00522`** | **`0.01341`** | **`0.03247`** | **`0.00766`** | **`0.00375`** |
| LOO：`R47_60_W4 − adaptive_levels=3` | 13.84 ms / 72.2 FPS | 11.33 / 2.03 / 0.24 | `0.00574` (+0.9%) | `0.01528` | `0.04217` | `0.00851` | `0.00432` |
| LOO：`R47_60_W4 − static_penumbra` | 14.05 ms / 71.2 FPS | 11.47 / 2.06 / 0.25 | `0.00570` (+0.2%) | `0.01534` | `0.04217` | `0.00851` | `0.00436` |
| LOO：`R47_60_W4 − unocc_timber=3` | 13.89 ms / 72.0 FPS | 11.31 / 2.11 / 0.25 | `0.00572` (+0.5%) | `0.01528` | `0.04217` | `0.00851` | `0.00434` |
| LOO：`R47_60_W4 − bounce_stbn` | 13.83 ms / 72.3 FPS | 11.31 / 2.05 / 0.25 | `0.00570` (+0.2%) | `0.01534` | `0.04212` | `0.00842` | `0.00433` |
| LOO：`R47_60_W4 − ball_reproj` | 13.78 ms / 72.6 FPS | 11.26 / 2.06 / 0.24 | `0.00575` (+1.1%) | `0.01580` (+3.4%) | `0.04346` (+3.1%) | `0.00858` | `0.00458` (+5.5%) |
| LOO：`R47_60_W4 − rr_mode` | 12.83 ms / 78.0 FPS | 10.31 / 2.04 / 0.25 | `0.00587` (+3.2%) | `0.01556` (+1.8%) | `0.04217` | `0.00858` | `0.00439` |
| LOO：`R47_60_W4 − wake_spp=4` | 13.53 ms / 73.9 FPS | 10.95 / 2.07 / 0.25 | `0.00573` (+0.7%) | `0.01561` (+2.2%) | `0.04217` | `0.00882` (+3.6%) | `0.00442` |
| LOO：`R47_60_W4 − static_ball_spp=4` | 14.68 ms / 68.1 FPS | 12.03 / 2.17 / 0.25 | `0.00568` (−0.2%) | `0.01519` | `0.04217` | `0.00851` | `0.00434` |

- **静止开球球架（`frame_000000`，28 帧稳态 `f12..27`）**：`R47_FAST_f0` 达 **`10.19 ms`（98.1 FPS，`ren=7.98 ms`、`svgf=1.77 ms`、`gbuf=0.20 ms`）**，`R47_60_BAL_f0` 达 **`11.10 ms`（90.1 FPS）**，`R47_60_W4_f0` 达 **`11.66 ms`（85.8 FPS）**。
- **150 帧长稳态收敛（`frame_000027` 重复 150 帧，`R47_60_W4`，第 149 帧 1024-spp A/B）**：`static_alpha_min=0.05` 得 **`Full=0.00396`**（较 Wave 4 `0.00457` **−13.3%**）、**`BallROI=0.00779`**（−32.0%）、`Ghost=0.00602`（−26.6%）；设为 **`0.01`** 后 0 ms 成本再压至 **`Full=0.00323`**（较 Wave 4 `0.00389` **−17.0% RMSE / −31.1% MSE**）、**`BallROI=0.00682`**（−38.0% RMSE / −61.6% MSE）、`Ghost=0.00490`（−35.4%）。
- **逐子区域 Frame 27 1024-spp 去噪底 MSE 剖析（指导 Wave 6 靶点）**：

| 细分子区域 | 面积占比 | `W5_R42_60_al2` NF-RMSE (MSE%) | **`R47_60_W4` NF-RMSE (MSE%)** | **`R47_HQ_g16_b12` NF-RMSE (MSE%)** | Wave 5 降幅（`W4` / `HQ`） |
|---|---:|---:|---:|---:|---:|
| **`Felt_Unocc_Static`** | 53.3% | `0.00473` (34.1%) | **`0.00450` (35.4%)** | **`0.00416` (35.6%)** | **−4.9% / −12.1%** |
| **`Timber_Top_Unocc`** | 17.8% | `0.00535` (14.5%) | **`0.00491` (14.1%)** | **`0.00463` (14.7%)** | **−8.2% / −13.5%** |
| **`Floor`** | 10.7% | `0.00496` (7.5%) | **`0.00475` (7.9%)** | **`0.00452` (8.4%)** | **−4.2% / −8.9%** |
| **`Felt_Wake`** | 1.5% | `0.01340` (7.5%) | **`0.01251` (7.5%)** | **`0.01082` (6.6%)** | **−6.6% / −19.3%** |
| **`BallOpaque_Moving`** | 0.4% | `0.02438` (6.5%) | **`0.02359` (7.0%)** | **`0.01976` (5.8%)** | **−3.2% / −18.9%** |
| **`Cushion_Static`** | 5.7% | `0.00583` (5.5%) | **`0.00577` (6.2%)** | **`0.00547` (6.5%)** | **−1.0% / −6.2%** |
| **`Felt_Penumbra_Static`** | 2.6% | `0.00968` (6.8%) | **`0.00856` (6.2%)** | **`0.00831` (6.8%)** | **−11.6% / −14.2%** |
| **`BallGlass_Moving`** | 0.1% | `0.03613` (3.6%) | `0.03726` (4.4%) | **`0.02905` (3.1%)** | +3.1% / **−19.6%** |
| **`Felt_Fallback_Static`** | 1.1% | `0.00888` (2.6%) | **`0.00837` (2.6%)** | **`0.00796` (2.8%)** | **−5.7% / −10.4%** |
| **`BallOpaque_Static`** | 0.3% | `0.02171` (3.9%) | **`0.01650` (2.6%)** | **`0.01629` (3.0%)** | **−24.0% / −25.0%** |
| **`Cushion_NearMoving`** | 1.0% | `0.00862` (2.1%) | **`0.00737` (1.8%)** | **`0.00725` (2.0%)** | **−14.5% / −15.9%** |
| **`Other (Pocket/Screen/Lamp)`** | 1.5% | `0.00686` (2.0%) | **`0.00609` (1.8%)** | **`0.00587` (1.9%)** | **−11.2% / −14.4%** |
| **`Timber_Side/NonTop`** | 3.2% | `0.00453` (1.9%) | **`0.00399` (1.7%)** | **`0.00388` (1.9%)** | **−11.9% / −14.3%** |
| **`Timber_Top_ScreenBlk`** | 0.9% | `0.00749` (1.4%) | **`0.00539` (0.9%)** | **`0.00506` (0.9%)** | **−28.0% / −32.4%** |
| **All（全帧 F27）** | 100.0% | `0.00592` | **`0.00552`** | **`0.00510`** | **−6.8% / −13.9% RMSE (−25.8% MSE)** |

- **可视化热力图验真**（仓库外 `~/study/docs/acg-group-report/rt-pareto-720p-f27-r47.png`）：四联图（`def_k5_L4_2spp` | `W5_R42_60_al2` | `R47_60_W4` | `1024-spp Ref`）与 8× 误差热力图直观证实：（1）东北角悬空屏风下方 `Timber_Top_ScreenBlk` 矩形亮斑被 `ACG_UNOCC_TIMBER=3` 彻底抹平（−48.2% MSE）；（2）整个顶部木边与静止半影球簇明显暗化；（3）右半场运动球 V 形阴影尾迹与静止球高光噪点大幅消退，同时清晰标出 Wave 6 高 ROI 靶点：`Felt_Unocc_Static`（35.4% MSE，需 `Bias²/Var` 定位分摊/去噪底与 1-spp 间接方差）、`Timber_Top_Unocc`（14.1%）+ `Floor`/`Cushion_Static`（14.1%）、`Felt_Wake`（7.5%）与运动球（11.4%）以及冲刺 100+ FPS 实时引擎的热路径再瘦身。

### 11.3 Rounds 43–47 六路独立盲审 Consultation Receipt Table

| 顾问 / 代理 | 模型与池 | 职责范围 | 独立发现与采纳裁决 |
|---|---|---|---|
| 本地独立代码与 CI 审计 | `task-reviewer` (`pro`, 本地只读) | `13daae1..7ced4e5` 全量 diff、13 组宏编译矩阵、3 模式 ASan/UBSan、`191×107`/`7×5`/`1×1` 端到端冒烟、mock-NVCC `sm_90`、`run.slurm` 68/68 | **0 P0 / 2 P1 / 3 P2**；全部采纳修复：`gpu_rt_adaptive_budget` 改为独立 `if`、`gpu_svgf_temporal_pixel` `allow_adapt` 对齐 `ss != 2u`、CUDA 日志补齐 `rt_wake_spp`、`rt_static_ball_spp` 保护去遮挡像素、`ACG_BOUNCE_STBN=1` 校验 `ACG_STBN=1` |
| Track-C NEON 与 LPT 调度盲审 | `claude-opus-5-5-medium` (`agy-experts`) | R43 `PrimaryPrefix16`、统一 1/2/4-spp NEON `render_row_fast`、LPT 行调度、NEON `eval_unocc_area_sp` / `pair2` / `clip_table_part` / `wood_band`（原 `gemini-4-carbon-high` 4m 超时后独立重派） | **0 P0**；数学证真 Gray-code 前缀表、低 24 位断言、`clip_table_part` 严格等价与 LPT 无数据竞争；其余 P1 候选项（4-lane 求和顺序、`vdiv`/`vsqrt`、默认 `nee_scale`）对照源码全部证伪 |
| `svgf.h` 运动球重投影与预算盲审 | `claude-sonnet-5-5-high` (`agy-experts`) | R44/R46 `reproject_moving_ball`、`in_place_hist`、`compute_disocclude_budget` 与 `adaptive_levels=3` | **捕获 P0-1**：均匀 3×3 块下 `reproject_moving_ball` 的 `std::clamp` 存在 `lo > hi` C++17 UB 且缺 NaN 防护；**捕获 P1-4** `compute_disocclude_budget` 在 `override=1`/`wake_only=0` 时误抬 8% 预算；全部采纳修复并补增回归单测 |
| `scene.h` 与 `primary_sampling.h` 盲审 | `claude-opus-5-5-medium` (`agy-experts`) | R45/R46 `timber_top_lamp_status`、`visibility_screen_only`、`bounce_stbn` 与 `ACG_RR_MODE=1..3` | **捕获 P0-2** 硬编码 `kBallClearPad=0.032f` 在自定义灯宽下存在边界风险（已改为编译期解析推导并跑 10 万点 fuzz 0 反例）；**捕获 P1-5** `bounce_dir_r2` 与 `bounce_light_r2` 步长 90° 相关（已换为代数独立 `sqrt(23), sqrt(73)` 步长）；其余 P0-3/P0-4/P1-2/P1-3/P1-4 对照源码证伪 |
| `svgf_cuda.cuh` 与 `launch_map.h` 盲审 | `claude-opus-5-5-medium` (`agy-experts`) | R47 GPU 驻留尾迹分类、块规约、`gpu_rt_adaptive_budget` 与 `gpu_svgf_temporal_pixel` | 独立复核并确认 `gpu_rt_adaptive_budget` `else if` 分歧与 `allow_adapt` 语义分歧；采纳 `gpu_atomic_add_u32` 优先 `__CUDA_ARCH__` 与 `static_assert(kTileBlockThreads==128)`；`gpu_eval_area_shadow_rect` 凹函数角点判定与 `kDisGeoUncover` `static_safe` 对齐经源码与 `W5-E3` 核实 |
| `render.cu` CLI/G-buffer/CUDA 生命周期盲审 | `claude-sonnet-5-5-high` (`agy-experts`) | Wave 5 全部 CLI 组合、`GbufferCpuScratch` 静态半影状态机与 CUDA 事件生命周期（原 `gemini-4-neon-high` 3m 超时后独立重派） | 独立复核 `rt_static_ball_spp` 覆写去遮挡像素与 `ACG_BOUNCE_STBN` 缺 `ACG_STBN` 校验并采纳；采纳强化 mode-3 `blocker_mask == prev_blocker_mask`；`fill_safe_span` mode 3 与帧 0 CUDA 事件对照 `build_svgf_static_base_safe` 及 `classify_disocclude` 源码证伪 |

---

## 12. Wave 6 偏置粉碎（Bias² 40.3% → 33.9%）、0.00461 HQ 突破与 CUDA H100 全量齐平（Rounds 48–52 + 6 路盲审加固）

Wave 6 先对 Wave 5 终点（`c412cd9`）执行 **8 种子精确 `Bias² / Var` 分解**、12 项证伪探针与 `sample` 热点剖析：定位出残余 MSE 中 **40.3% 来自系统偏置**（`Cushion_NearMoving` 71.0%、`Floor` 63.9%、`Felt_Penumbra_Static` 62.0%、`Timber_Top_Unocc` 53.6%、静止球 3/5/13 与慢速球 6/10/14 高达 55–86% 偏置），同时证明 Cauchy-Schwarz 选择性 RR（$q \propto \sqrt{\text{refl}}$）严格支配均匀 `rr_mode=3`。随后通过 **5 路并行独立 `Workspace: "share"` 工程轨** 串行集成并经 **6 路独立多模型盲审** 加固（`fd453f6`）。

### 12.1 Rounds 48–52 与加固里程碑摘要

| Round | Commit | 主题 | 核心改动与严格门禁 |
|---:|---|---|---|
| **48** | `9f40654` | **W6-C：零字节 CPU 弹射/NEE 瘦身与 4-lane Screen NEON** | 清理错误分支提示；`eval_unocc_area_sp<Full, true>` 4-lane NEON 屏风透射率（加速 `ACG_UNOCC_TIMBER=3`）；`vdiv_f32`/`vsqrt_f32` 成对打包；消除 `intersect_table_static`/`visibility_table_dispatch` 双重 `ACG_NOINLINE` 分派；内联 `trace_primary_felt_precomputed` 未遮挡毡面快路径；天花板上方点光直接 `vis=1`；冷路径外提 `direct_sample_sp_pt_ready_cold`/`lighting_sp_bounce_cold` 与寄存器紧凑 `sample_direction_sp`。硬件计数器 **−3.2% 退休指令 / −3.3% 周期**，安静 15t ABBA **−2.70% tot / −3.01% ren**，**40/40 0-byte 完全一致**。 |
| **49** | `0955088` | **W6-A：`adaptive_levels=4`、成对帧分摊 `amortize=2` 与 SVGF NEON** | `ACG_SVGF_ADAPTIVE_LEVELS=4`（直射平地板 `Floor` `olum>0.06 && ovar<=0.10*(olum²+1e-4)` 跳 L1 消除 81.4% 地板偏置；平顶 `Timber` L0 边缘停止收紧 2×）；`ACG_RT_AMORTIZE=2`（周期-4 成对帧 `(frame>>1)&1` 消除 R2 拍频混叠，稳态射线数不变，Full RMSE −4.4%）；0-byte SVGF Pass 2/4 NEON（`pack_mask4_u8`、SWAR `all_static_safe`、`vld3q_f32(&alb32)`、`kMaxSepRingRows=33`、16-wide skip 与 8-wide FP16 `vld4q_f16` 跳帧重调，SVGF −1.9%..−10.2%）。 |
| **50** | `6738504` | **W6-B：抗偏置 `ball_reproj=3` 与 `static_penumbra=2`** | `ACG_SVGF_BALL_REPROJ=3`（`r_reflect=6R` 邻近运动球平滑降 cap、静止不透明球 3×3 Karis 光泽反射夹取 `gamma=2.2`、滚动球 `cap=4/(1+0.5·spd)` 与玻璃球 `eff_cap=2, gamma=0.60`，Ball 3 −27.0% / Ball 13 −25.9% / Ball 14 −20.8% / Ball 6 −14.4%）；`ACG_SVGF_STATIC_PENUMBRA=2`（支持 `penumbra_clip` 与 `do_wake` 静态半影认证、仅清除运动球光晕、不透明运动球 `6px` 内环清零 + `6..36px` 外环仅将未遮挡毡面 `1u→2u` 保留 `CushionCloth`/`Timber`），**`Cushion_NearMoving` −44.6% RMSE / −69.3% MSE**、`Ghost` −5.2%、`Flicker` −3.5%，**0.00 ms 额外开销**。 |
| **51** | `d8e0581` | **W6-D：编译期认证未遮挡库边 NEE（`ACG_UNOCC_CUSHION`）与 Cauchy-Schwarz `ACG_RR_MODE=4\|5`** | `PathControl` 重排保持 `static_assert(sizeof==8)`；`certify_cushion_lamp`/`cushion_lamp_unoccluded` 覆盖 92.86% 库边布、**0 / 2.44M 误报**、**−3.33% 射线**、**`Cushion_Static` −11.4% RMSE**；`ACG_RR_MODE=4\|5` 在全指标帕累托支配 `rr_mode=3`；`run.slurm` 69/69 环境变量全量同步。 |
| **52** | `c10f497` | **W6-E：CUDA H100 Wave-5 100% 齐平** | GPU `gpu_reproject_moving_ball`（`ACG_SVGF_BALL_REPROJ=1\|2`）、`CudaFrameParams::rt_static_ball_spp/mask` + `gpu_rt_adaptive_budget`（同步 `unocc_cushion`）、`build_svgf_static_safe` mode-3 `2u` + `gpu_svgf_demod_pixel` `==1u` + `gpu_disocclude_classify_pixel` `2u→0u`（`ACG_SVGF_STATIC_PENUMBRA=1`）与完整 CUDA CLI 守卫。 |
| **加固** | `fd453f6` | **6 路盲审对抗加固与 4 项定向回归单测** | 修复混合 CUDA-RT + CPU-SVGF 漏传 `r_reflect`；`intersect_table_static` 跨非 packed/x86-64/CUDA 统一执行 `downward_hits_clear_timber_top` 并严格返回 `timber_t < t1`；`fast_unocc_felt` 为 `occluded_by_lamp_fast` 补齐 `!ACG_NO_FAST_ROOM && !ACG_NO_ANY_HIT_SHADOW` 守卫；消除 `-DACG_NO_FAST_HOTPATH` 下 4 条 `scene.h` 警告；`certify_cushion_lamp` 排斥非库边 `CushionCloth`；`wake_on_table_mask` 移至视锥裁剪之后并在 `wake_mov` 中排除折射玻璃球；`safe_can_inc` 仅在 `sp>=2` 检查 `prev_do_wake`；`ACG_RT_STATIC_BALL_SPP` 禁止大于 `rt_ball_spp` 且不低于基础 `spp`；`svgf.h` Path A 补齐陈旧 `0x90` 清理与 `vgated_mesh` 独立门控；`svgf_prev_blocker_mask` 写边界防护。 |

### 12.2 Wave 6 1024-spp A/B 去噪底帕累托、Leave-One-Out 与 150 帧稳态（720p，同口径 Section 9.2，Apple M5 Pro 15 核，`HEAD=fd453f6`）

所有 `R52_*` 档位在 Wave 5 `R47_*` 之上叠加 Wave 6 五项特性（`al=4, amort=2, br=3, sp=2, uc=1`；`R52_60_RR4` 另启 `rr_mode=4`；`R52_HQ_g16_b12` 另启 `g16, b12, sb4, w6, u4, rr_mode=5`）。因 `ACG_RT_AMORTIZE=2` 将分摊起跳阈值从 `h>=12` 推迟至 `h>=20`，`f12..19` 仍处预热期；下表同时给出 **Section-9.2 统一窗口 `f12..27`** 与 **后预热真稳态 `f20..27`**（均为同会话交错 3 轮中位数 `ACG_TIMING_ONLY=1`，与同会话重测的 Wave 5 `HEAD=c412cd9` 直接对齐）。

| 配置 | 真稳态 `f20..27` / **FPS**（`ren`/`svgf`） | Section-9.2 `f12..27` / FPS | **Full RMSE** | **BallROI** | **Glass(+2px)** | **Ghost** | **Flicker** |
|---|---:|---:|---:|---:|---:|---:|---:|
| `def_k5_L4_2spp`（原基线） | 110.78 ms / **9.0 FPS** | 110.78 ms / 9.0 FPS | `0.01255` | `0.03851` | `0.17028` | `0.01401` | `0.01005` |
| `W5_FAST_s1`（Wave 5 `c412cd9` 1 spp） | 13.41 ms / **74.6 FPS** (`10.60/2.33`) | 13.30 ms / 75.2 FPS | `0.00606` | `0.01582` | `0.04217` | `0.00891` | `0.00449` |
| **`R52_FAST_s1_a1`（1 spp + `amort=1`）** | **12.72 ms / 78.6 FPS** (`10.00/2.18`) | **12.85 ms / 77.8 FPS** | **`0.00582`** | **`0.01527`** | **`0.04152`** | **`0.00842`** | **`0.00433`** |
| **`R52_FAST_s1_a2`（1 spp 极速甜点档）** | **12.73 ms / 78.5 FPS** (`9.97/2.22`) | 15.04 ms / 66.5 FPS | **`0.00560`** | **`0.01526`** | **`0.04152`** | **`0.00839`** | **`0.00432`** |
| `W5_R47_60_W4`（Wave 5 `c412cd9` 推荐档） | 14.78 ms / **67.6 FPS** (`11.95/2.31`) | 14.49 ms / 69.0 FPS | `0.00569` | `0.01528` | `0.04217` | `0.00851` | `0.00434` |
| `W6_R47_60_W4`（Wave 6 同配置 **0-byte**） | **14.37 ms / 69.6 FPS** (`11.66/2.26`) | **14.10 ms / 70.9 FPS** | `0.00569` | `0.01528` | `0.04217` | `0.00851` | `0.00434` |
| **`R52_60_W4_a1`（2 spp 无预热惩罚）** | **14.57 ms / 68.6 FPS** (`11.78/2.23`) | **14.59 ms / 68.6 FPS** | **`0.00545`** | **`0.01482`** | **`0.04152`** | **`0.00805`** | **`0.00420`** |
| **`R52_60_W4_a2`（推荐 69-FPS 综合甜点档）** | **14.51 ms / 68.9 FPS** (`11.77/2.22`) | 17.51 ms / 57.1 FPS | **`0.00527`** | **`0.01482`** | **`0.04152`** | **`0.00802`** | **`0.00419`** |
| **`R52_60_RR4_a1`（58-FPS 精修档 `amort=1`）** | **17.21 ms / 58.1 FPS** (`14.42/2.25`) | 17.25 ms / 58.0 FPS | **`0.00521`** | **`0.01442`** | **`0.04152`** | **`0.00747`** | **`0.00405`** |
| **`R52_60_RR4_a2`（57-FPS 精修档 `rr_mode=4`）** | **17.47 ms / 57.3 FPS** (`14.76/2.28`) | 19.89 ms / 50.3 FPS | **`0.00504`** | **`0.01442`** | **`0.04152`** | **`0.00745`** | **`0.00405`** |
| **`R52_HQ_g16_b12`（电影级 HQ 档 `rr_mode=5`）** | **20.91 ms / 47.8 FPS** (`18.23/2.16`) | 24.42 ms / 40.9 FPS | **`0.00461`** | **`0.01251`** | **`0.03120`** | **`0.00696`** | **`0.00355`** |
| LOO：`R52_60_RR4 − al=4` (`al=3`) | — | 20.77 ms (+0.88 ms) | `0.00515` (+2.2%) | `0.01442` | `0.04152` | `0.00745` | `0.00403` |
| LOO：`R52_60_RR4 − amort=2` (`amort=1`) | 17.21 ms | 16.45 ms (−3.44 ms) | `0.00521` (+3.4%) | `0.01442` | `0.04152` | `0.00747` | `0.00405` |
| LOO：`R52_60_RR4 − ball_reproj=3` (`br=2`) | — | 20.04 ms | `0.00507` (+0.6%) | `0.01464` (+1.5%) | `0.04217` (+1.6%) | `0.00746` | `0.00399` |
| LOO：`R52_60_RR4 − static_penumbra=2` (`sp=1`) | — | 20.25 ms | `0.00518` (+2.8%) | `0.01465` (+1.6%) | `0.04152` | `0.00779` (+4.6%) | `0.00421` (+4.0%) |
| LOO：`R52_60_RR4 − unocc_cushion=1` (`uc=0`) | — | 20.17 ms (+0.28 ms) | `0.00509` (+1.0%) | `0.01442` | `0.04152` | `0.00746` | `0.00406` |
| LOO：`R52_60_RR4` 换 `rr_mode=3` | — | 19.47 ms | `0.00501` | `0.01455` (+0.9%) | `0.04152` | `0.00760` (+2.0%) | `0.00407` |

- **关键帕累托跨越**：（1）`R52_FAST_s1_a2` 在 **1 spp** 下比 Wave 5 `W5_FAST_s1` 快 **5.1%**（`13.41→12.73 ms`），画质（`0.00560`）已**反超 Wave 5 2-spp 推荐档 `R47_60_W4`（`0.00569`）**；（2）`R52_60_W4_a2` 比 `W5_R47_60_W4` 更快（`14.78→14.51 ms`），而 `Full RMSE` 直降 **−7.4%（−14.2% MSE，接近 Wave 5 HQ `0.00522`）**；（3）`R52_HQ_g16_b12` 将 720p 2-spp 实时去噪质量压至 **`0.00461`（F27 `0.00450`，较 `def_k5_L4_2spp` −86.5% MSE）**。
- **150 帧长稳态收敛（`frame_000027` 重复 150 帧，第 149 帧 1024-spp A/B）**：`R52_60_W4` 达 `0.00382`（`a=0.05`）/ **`0.00302`**（`a=0.01`，较 Wave 5 `0.00323` −6.5%）；`R52_60_RR4` 进一步压至 `0.00354`（`a=0.05`）/ **`0.00278`**（`a=0.01`，较 Wave 5 **−13.9% RMSE / −25.9% MSE**，`BallROI=0.00608`、`Ghost=0.00415`）。
- **逐子区域 Frame 27 1024-spp 去噪底 MSE 与 8 种子 `Bias² / Var` 分解（指导 Wave 7 靶点）**：

| 细分子区域 | 面积 | `W6_R47_60_W4` NF-RMSE | **`R52_60_RR4` NF-RMSE (MSE%)** | **`R52_HQ` NF-RMSE** | `RR4` 8-seed **Bias%** | Wave 6 降幅（`RR4`/`HQ`） |
|---|---:|---:|---:|---:|---:|---:|
| **`Felt_Unocc_Static`** | 53.3% | `0.00450` | **`0.00408` (37.1%)** | **`0.00375`** | 36.7%（63.3% Var） | **−9.3% / −16.7%** |
| **`Timber_Top_Unocc`** | 17.8% | `0.00491` | **`0.00405` (12.2%)** | **`0.00393`** | 34.6%（↓自 53.6%） | **−17.5% / −20.0%** |
| **`Felt_Wake`** | 1.5% | `0.01251` | **`0.01222` (9.1%)** | **`0.01045`** | **54.7% Bias** | −2.3% / **−16.5%** |
| **`BallOpaque_Moving`** | 0.4% | `0.02359` | **`0.02196` (7.8%)** | **`0.01829`** | 12.5%（**87.5% Var**） | **−6.9% / −22.5%** |
| **`Felt_Penumbra_Static`** | 2.6% | `0.00856` | **`0.00821` (7.2%)** | **`0.00807`** | **60.0% Bias** (`ME=-1.19e-3`) | −4.1% / −5.7% |
| **`Floor`** | 10.7% | `0.00475` | **`0.00381` (6.5%)** | **`0.00338`** | **19.2%**（↓自 63.9%） | **−19.8% / −28.8%** |
| **`BallGlass_Moving`** | 0.1% | `0.03726` | **`0.03487` (4.9%)** | **`0.02558`** | 21.5%（**78.5% Var**） | **−6.4% / −31.3%** |
| **`Cushion_Static`** | 5.7% | `0.00577` | **`0.00451` (4.8%)** | **`0.00439`** | 36.4% | **−21.8% / −23.9%** |
| **`BallOpaque_Static`** | 0.3% | `0.01650` | **`0.01514` (2.8%)** | **`0.01570`** | **13.0%**（Ball 5→0%、Ball 13→1.5%） | **−8.2%** |
| **`Felt_Fallback_Static`** | 1.1% | `0.00837` | **`0.00715` (2.5%)** | **`0.00712`** | 14.3%（**85.7% Var**） | **−14.6% / −14.9%** |
| **`Other (Pocket/Screen/Lamp)`** | 1.5% | `0.00609` | **`0.00568` (2.0%)** | **`0.00544`** | 25.6% | **−6.7% / −10.7%** |
| **`Timber_Side/NonTop`** | 3.2% | `0.00399` | **`0.00358` (1.7%)** | **`0.00350`** | 24.8% | **−10.3% / −12.3%** |
| **`Timber_Top_ScreenBlk`** | 0.9% | `0.00539` | **`0.00489` (0.9%)** | **`0.00489`** | 24.4% | **−9.3% / −9.3%** |
| **`Cushion_NearMoving`** | 1.0% | `0.00737` | **`0.00402` (0.7%)** | **`0.00386`** | 55.8%（↓自 71.0%） | **−45.5% / −47.6%** |
| **All（全帧 F27）** | 100.0% | `0.00552` | **`0.00489`** | **`0.00450`** | **33.9%**（↓自 40.3%） | **−11.4% / −18.5% RMSE (−33.5% MSE)** |

- **可视化热力图验真**（仓库外 `~/study/docs/acg-group-report/rt-pareto-720p-f27-r52.png`）：四联图（`def_k5_L4_2spp` | `W6_R47_60_W4` | `R52_60_RR4` | `1024-spp Ref`）与 8× 误差热力图直观证实：（1）上下木质库边、四面橡胶库边布与地板几乎完全暗化为近纯黑；（2）右半场球簇周边及右库边（`Cushion_NearMoving` −45.5%）亮紫色偏置圈已彻底消除；（3）画面中仅剩四块高 ROI 靶点清晰指向 **Wave 7**：① `Felt_Unocc_Static`（37.1% MSE，63.3% 方差 — 静态场景无偏控制变量 / 间接光代理）、② `Felt_Wake` + `Felt_Penumbra_Static`（16.3% MSE，55–60% 偏置 — 解析直射阴影比值 / 拆分去噪解耦尾迹滞后与暗化偏置）、③ 快速运动球 `Ball 2/15/9`（12.7% MSE，87–97% 方差）、④ `ACG_RT_AMORTIZE=2` 消除 `h>=20` 预热惩罚并再压 CPU 热路径 + CUDA H100 Wave-6 齐平。

### 12.3 Rounds 48–52 六路独立盲审 Consultation Receipt Table

| 顾问 / 代理 | 模型与池 | 职责范围 | 独立发现与采纳裁决 |
|---|---|---|---|
| 本地独立代码与 CI 审计 | `task-reviewer` (`pro`, 本地只读) | `c412cd9..c10f497` 全量 diff、13 组宏编译矩阵、3 模式 ASan/UBSan、`191×107`/`7×5`/`1×1` 端到端冒烟、mock-NVCC `sm_90`、`run.slurm` 69/69 | **0 P0 / 1 P1 / 2 P2**；全部采纳修复：混合 CUDA-RT+CPU-SVGF 补传 `r_reflect`；`ACG_RT_STATIC_BALL_SPP` 校验 `<= rt_ball_spp` 且保留基础 `spp` 下限；消除 `-DACG_NO_FAST_HOTPATH` 下 4 条 `scene.h` `-Wunused-but-set-variable` 警告 |
| W6-C 场景热路径与 NEON 盲审 | `claude-opus-5-5-medium` (`agy-experts`) | R48 `scene.h` 零字节求交/可见性/4-lane Screen NEON/`fast_unocc_felt`/冷路径外提 | **捕获真实 P1-1/P1-2/P1-3**：非 `ACG_PACKED_ROOM` 下 `intersect_bounce_stage2` 漏走 `downward_hits_clear_timber_top`、`intersect_table_static` 应返回 `timber_t < t1`、`fast_unocc_felt` 的 `occluded_by_lamp_fast` 缺 `!ACG_NO_FAST_ROOM && !ACG_NO_ANY_HIT_SHADOW` 守卫（全部采纳修复）；P0-A/P0-B/P1-4/P1-5/P1-6 对照 `analyze_room`、`eval_unocc_area_sp` 与 `primary_sobol` 全量源码证伪（4m 截断于 P1-7，关键条目均已核实） |
| W6-A SVGF 自适应与 NEON 盲审 | `claude-sonnet-5-5-high` (`agy-experts`) | R49 `svgf.h` + `render.cu` `adaptive_levels=4`、`rt_amortize=2`、`pack_mask4_u8`、16-wide skip 与 FP16 `vld4q_f16` | **0 P0**；P1-1..P1-4 对照全量源码（Path B `s4==0u` 入口、`flgs_r==flags_.data()`、`Albedo32` 12B 断言与非 demod 写 1、`lvl_ring_rows <= kMaxSepRingRows` 回退）全部证伪；采纳 P2-1/P2-2 防御加固（Path A 独立 `m1`/`m0` 门控与陈旧 `0x90` 清理） |
| W6-B 运动球与静态半影盲审 | `claude-sonnet-5-5-high` (`agy-experts`) | R50 `svgf.h` + `render.cu` `ball_reproj=3`（`r_reflect` + 静止球 Karis 反射夹取）与 `static_penumbra=2` | **捕获真实 P1-2/P1-3/P2-1**：`wake_on_table_mask` 置位于视锥剔除之前、`wake_mov` 未排除折射玻璃球、`safe_can_inc` 在 `sp<=1` 冗余检查 `prev_do_wake`（全部采纳修复）；P1-1/P1-4 对照 `eval_cell_mode` 全格重算与 `prev_safe_rects` 复原逻辑证实安全 |
| W6-D 库边认证与选择性 RR 盲审 | `claude-opus-5-5-medium` (`agy-experts`) | R51 `scene.h` + `render.cu` + `run.slurm` `certify_cushion_lamp`/`cushion_lamp_unoccluded`、`PathControl` 8B 重排与 `ACG_RR_MODE=4\|5` | **0 P0**；证真 RR 无偏性与静态几何排除；采纳 P0-1 语义明晰化（显式 `cush_n=(unocc_area_spp>=4)?4:2` 并增补 `uas=0` 16,384 样本无偏回归测试）与 P1-1（`certify_cushion_lamp` 排斥非库边 `CushionCloth`）；其余 P0-2/P1-2/P1-3 对照源码证伪 |
| W6-E CUDA H100 齐平盲审 | `claude-opus-5-5-medium` (`agy-experts`) | R52 `launch_map.h` + `render.cu` + `svgf_cuda.cuh` GPU `ball_reproj=1\|2`、`rt_static_ball_spp` 与 `static_penumbra=1` | 审查截断 patch 提出之 P0-1/P0-2/P1-1/P1-2 对照全量源码均证伪（`ball_dx/dy` 按值拷贝进 `CudaSvgfParams`、`rt_static_ball_mask` 在 `make_cuda_frame_params` 前计算并传入、`gpu_svgf_temporal_pixel`/`gpu_svgf_atrous` 完整实现三态 `static_safe`）；采纳 P0-3 `svgf_prev_blocker_mask` 写前长度守卫 |

---

## 13. Wave 7 直/间接拆解、分层解析间接光控制变量、速度分级球预算与 60-FPS 0.00421 / 38-FPS 0.00371 突破（Rounds 53–57 + 6 路盲审与 Seam-2 加固）

Wave 7 紧扣 Wave 6 的 8 种子 `Bias² / Var` 靶点图（`Felt_Unocc_Static` 37.1% MSE、`Felt_Wake` + `Felt_Penumbra_Static` 16.3% MSE / 55–60% Bias、快动不透明/玻璃球 12.7% MSE / 79–88% Var，以及 `amort=2` `h>=20` 预热滞后），通过 **5 路并行独立 `Workspace: "share"` 工程轨** 串行集成、经 **6 路独立多模型盲审** 并以实测证真并零代价修复跨轨 Seam-2 能量守恒缺陷（`ae3a538`）。

### 13.1 Rounds 53–57 与加固里程碑摘要

| Round | Commit | 主题 | 核心改动与严格门禁 |
|---:|---|---|---|
| **53** | `ed12ca7` | **W7-D：CPU 热路径 8 项 0-byte 瘦身 + 无预热微瓦片分摊 `ACG_RT_AMORTIZE=3\|4`** | `trace_bounce_loop_dry` 精简干弹射循环；2-lane NEON `eval_sincos_quadrant` / `emitter_hit` / `screen`；瘦身 `lighting_indirect_nee_sp` + `direct_sample_sp_pt_vis1_leaf`；4-lane NEON `rail_grain`/`material_floor`；`camera_stage2_batch4_slate` + `build_camera_slate4`；新增 `ACG_RT_AMORTIZE=3`（`4×1` 微瓦片交错 `h>=12` + 逐像素渲染计数 `amort_qmc_cnt` QMC）与 `4`（Tier-2 相对方差门控 75% 跳过）。**40/40 0-byte 完全一致**。 |
| **54** | `76f8674` | **W7-A：分层解析间接光控制变量（`indirect_cv.h` + `ACG_INDIRECT_CV=1\|2`）** | 深度 0 $K=16$ 等余弦分箱控制变量 + 深度 $\ge 1$ 天花板/墙面解析 Arvo/Stokes 多边形轮廓形态因子与精确月牙恒等式 $F_{\text{up}}=(1+n_y)/2$ + 残差俄罗斯轮盘（`cv=2`），`PathControl` 严守 `8 B`；冷路径 `trace_bounce_loop_cv_cold<FixedStage>` 保持 `cv=0` 零额外寄存器压力。16,384 样本 MC 无偏检验证真 $\le 4.5\sigma$，单独开启时将 `OpenFelt` NF-RMSE 降低 **−9.6%**。 |
| **55** | `f2e3a22` | **W7-B：毡面直射/间接拆解去噪（`ACG_SVGF_DIRECT_SPLIT=1\|2`）+ `adaptive_levels=5`** | 在深度 0 毡面进入 `indirect_cv` 之前提取严格直射项 `out_direct` 交由无空间模糊、尾迹瞬时复位的 `DirectHist` 独立时域累积，让 A-Trous 专攻平滑间接光并通过 `DirectAddRemodSink` 合并回总辐照度；`ACG_SVGF_ADAPTIVE_LEVELS=5` 在无 `direct_split` 时对已收敛 `ss==2u` 静态半影跳过 L1 并收紧 2× L0 边停。单独将全帧 `Full RMSE` 压降 **−13.0%**、`Ghost` 骤降 **−34.9%**！ |
| **56** | `a238a87` | **W7-C：速度分级球 SPP 重分配（`ACG_RT_BALL_ADAPT=1\|2`）+ `ball_reproj=4`** | `compute_rt_ball_spp_table` 按屏空间速度分档动态调整不透明/玻璃球 SPP（静态/慢动减半、快动 1.5–2.5×）并联动 LPT 行权重；`ACG_SVGF_BALL_REPROJ=4` 扩展中高速不透明球（$\le 20\text{px}$）死区高斯置信拒绝、抬升慢玻璃 $\alpha \ge 0.65$ 并增加只读 3×3 运动玻璃 Karis 微滤。联手将 `Glass` 压降 **−22.4%**、`BallROI` 压降 **−18.4%**。 |
| **57** | `4fbccb2` | **W7-E：CUDA H100 (`sm_90`) Wave-6 100% 特性齐平** | GPU 完整落地 `al=4`（直射平地板 L1 跳过 + 平顶木边 2× L0 边停）、`br=3`（邻居运动降 cap + 静止球 Karis 反射夹取 + 滚动/玻璃降滞后）、`sp=2`（`build_static_safe_host` + `gpu_svgf_smooth_var_pixel` 存 `inv_phi_l`），`run.slurm` 72/72 环境变量与 18/18 源文件同步，mock-NVCC `sm_90` device+host 0 错误。 |
| **加固** | `ae3a538` | **6 路盲审对抗加固、Seam-2 零代价能量守恒修复与 `W7-H1..H5` 回归单测** | **实测证真并根治跨轨 Seam-2**：`ds=2` 与 `cv=1\|2` 叠加时负间接 CV 残差被 `max(0, r-dr)` 截断引入 `+0.00029..+0.00040` 正偏置，通过在毡面负间接分支将负残差转入 `direct_out`（严格保持 `dd+ind == max(0, r)` 且 `dd,ind >= 0`），**零成本彻底清零正偏置**并将 `R52_RR4+ds2+cv1` F27 压至 `0.00397`；修复 `rt_amortize` mode-4 NaN 跳过、`Options::disocclude_has_wake` 保护 `disocclude=1`、`compute_rt_ball_spp_table` 去静默上限与可配 `glass_ball_mask`、`ball_reproj=4` NaN 防护、`build_static_safe_host` / CPU `update_svgf_gbuffer_cpu` NaN 运动判据、`scene.h` 消除 CUDA `d1_cid` 警告与 NaN 安全比较、`indirect_cv.h` 矩形包含 `static_assert`、`cuda_svgf` 补 `sp>2` 守卫。40/40 0-byte、5 模式 ASan/UBSan、3 组全特性冒烟、mock-NVCC `sm_90` 与 `i1` Linux GCC 14.3.1 全绿。 |

### 13.2 Wave 7 1024-spp A/B 去噪底帕累托、Leave-One-Out 与 150 帧稳态（720p，同口径 Section 9.2，Apple M5 Pro 15 核，`HEAD=ae3a538`）

冷机同会话交错 3 轮中位数 `ACG_TIMING_ONLY=1`（运动序列 `f12..27` 与后预热 `f20..27` 同列；`nocv` 为 `al=5, ds=2, br=4, ba=1, cv=0`，`cv1` 另启 `ACG_INDIRECT_CV=1`）：

| 配置 | Section-9.2 `f12..27` / **FPS**（`ren`/`svgf`） | 后预热 `f20..27` / FPS | 静止 `f0` `f12..27` / FPS | **Full RMSE** | **BallROI** | **Glass(+2px)** | **Ghost** | **Flicker** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `def_k5_L4_2spp`（原基线） | 110.78 ms / **9.0 FPS** | 110.78 ms / 9.0 | — | `0.01255` | `0.03851` | `0.17028` | `0.01401` | `0.01005` |
| `W6_R52_FAST_s1`（Wave 6 `7c5c319`） | 14.03 ms / **71.3 FPS** (`11.53/2.03`) | 11.97 ms / 83.6 | 12.75 ms / 78.4 | `0.00560` | `0.01526` | `0.04152` | `0.00839` | `0.00432` |
| `W6_R52_60_W4`（Wave 6 `7c5c319`） | 16.29 ms / **61.4 FPS** (`13.78/1.99`) | 13.52 ms / 73.9 | — | `0.00527` | `0.01482` | `0.04152` | `0.00802` | `0.00419` |
| `W6_R52_60_RR4`（Wave 6 `7c5c319`） | 19.03 ms / **52.5 FPS** (`16.56/1.99`) | 15.68 ms / 63.8 | — | `0.00504` | `0.01442` | `0.04152` | `0.00745` | `0.00405` |
| `W6_R52_HQ`（Wave 6 `7c5c319`） | 25.02 ms / 40.0 FPS* | 21.13 ms / 47.3* | — | `0.00461` | `0.01251` | `0.03120` | `0.00696` | `0.00355` |
| **`R57_FAST_a4_nocv`（1 spp 极速档）** | **12.82 ms / 78.0 FPS** (`9.88/2.45`) | **12.16 ms / 82.2** | **10.67 ms / 93.7** (`f20: 99.6`) | **`0.00466`** | **`0.01284`** | **`0.03220`** | **`0.00577`** | **`0.00362`** |
| **`R57_W4_a4_nocv`（70-FPS 平衡甜点档）** | **14.34 ms / 69.7 FPS** (`11.46/2.39`) | **14.15 ms / 70.7** | **11.79 ms / 84.8** (`f20: 88.0`) | **`0.00432`** | **`0.01199`** | **`0.03220`** | **`0.00478`** | **`0.00342`** |
| **`R57_RR4_a4_nocv`（61-FPS 精修皇冠档）** | **16.48 ms / 60.7 FPS** (`13.65/2.39`) | **16.22 ms / 61.7** | **12.73 ms / 78.5** (`f20: 82.3`) | **`0.00421`** | **`0.01177`** | **`0.03220`** | **`0.00451`** | **`0.00336`** |
| **`R57_RR4_a4_cv1`（56-FPS + 间接 CV）** | **17.79 ms / 56.2 FPS** (`15.00/2.28`) | **17.25 ms / 58.0** | — | **`0.00416`** | **`0.01177`** | **`0.03225`** | **`0.00458`** | **`0.00334`** |
| **`R57_HQ_a3_nocv`（46-FPS 电影级 HQ）** | **21.59 ms / 46.3 FPS** (`18.75/2.33`) | **21.51 ms / 46.5** | **15.36 ms / 65.1** | **`0.00376`** | **`0.01031`** | **`0.02416`** | **`0.00374`** | **`0.00295`** |
| **`R57_HQ_a3_cv1`（41-FPS 极致 HQ）** | **24.28 ms / 41.2 FPS** (`21.41/2.35`) | **23.85 ms / 41.9** | — | **`0.00371`** | **`0.01028`** | **`0.02409`** | **`0.00378`** | **`0.00293`** |

*\*注：`W6_R52_HQ` 取自同配置温机全量表，其余全部取自同会话冰冷交错 3 轮中位数。`W7_R52_60_W4` 与 `W6_R52_60_W4` 在 F27 上 0-byte 完全一致，但冷机复测显示 Wave 7 关闭新特性时存在 `+0.47..+1.21 ms`（`+3.0%..+7.4%`）离线路径退化与 `+540 KB`（`1.05→1.59 MB`）`__TEXT` 模板实例化膨胀（源于 `DirectAddRemodSink` 使 `process_impl` 翻倍、`SplitDirect` 使 `render_row_fast` 翻倍），已直接列为 Wave 8 首要剖析与削减靶点。*

- **Leave-One-Out 消融（基于 `R57_RR4_a4_cv1`，温机全量会话）**：
  - `−ds=2`（关闭 `ACG_SVGF_DIRECT_SPLIT`）：`Full 0.00416 → 0.00478`（**+14.9% 恶化**）、`Ghost 0.00458 → 0.00703`（**+53.5% 恶化**），省 `1.42 ms`（`svgf −0.44 ms`）→ **本轮头号画质突破**；
  - `−ba=1`（关闭 `ACG_RT_BALL_ADAPT`）：`BallROI 0.01177 → 0.01299`（**+10.4%**）、`Glass 0.03225 → 0.03794`（**+17.6%**）、`Flicker 0.00334 → 0.00369`（**+10.5%**），省 `1.64 ms`；
  - `−br=4`（退回 `ball_reproj=3`）：`Glass 0.03225 → 0.03567`（**+10.6%**）、`BallROI 0.01177 → 0.01212`（**+3.0%**）；
  - `−am=4`（退回 `amort=2`）：耗时 **`19.79 → 23.25 ms`（+17.5% 变慢）**，`Full 0.00416 → 0.00395`；
  - `−cv=1`（关闭 `ACG_INDIRECT_CV`）：在 `ds=2` 已开启前提下，`Full` 仅 `+0.00005`（`0.00416 → 0.00421`），却立省 **`1.31–2.23 ms`**（冷机 `17.79→16.48 ms`），使 `R57_RR4_a4_nocv` 直接跨过 **60.7 FPS 实时红线**！`sample` 剖析实证根因：`cv=1` 令射线退回非干弹射 `trace_bounce_loop_cv_cold` 且 `indirect_cv_room_prepare` 独占 ~10% CPU 采样——Wave 8 可将其内嵌回干循环并缓存/近似天花板形态因子把开销压低 5–10×；
  - `−al=5`：与 `ds=2` 同开时 `al=5` 仅在 `!direct_rgb` 时触发，因此 `ds=2` 档下与 `al=4` 0 差异（在 `ds=0/1` 档位独立生效）。
- **150 帧长稳态收敛（`frame_000027` 重复 150 帧，第 149 帧 1024-spp A/B）**：`R57_W4_a4` 达 `0.00275`（`a=0.05`）/ **`0.00225`**（`a=0.01`）；`R57_RR4_a4` 进一步压至 `0.00262`（`a=0.05`）/ **`0.00215`**（`a=0.01`，较 Wave 6 `0.00278` **−22.7% RMSE / −40.2% MSE**，`BallROI=0.00468`、`Glass=0.01301`、`Ghost=0.00187`）。

### 13.3 Frame-27 16-子区域 MSE、8 种子 `Bias² / Var` 分解与 CPU Profile（直接锁定 Wave 8 五大靶点）

| 细分子区域 | 面积 | `W6_R52_RR4` | **`R57_RR4_a4` (MSE%)** | **`R57_HQ` (MSE%)** | `R57_RR4` **Bias%** | Wave 7 降幅 (`RR4`/`HQ`) |
|---|---:|---:|---:|---:|---:|---:|
| **`Timber_Top_Unocc`** | 17.8% | `0.00405` | **`0.00431` (20.4%)** | **`0.00409` (22.9%)** | **38.1% Bias** | 新晋 **#1 MSE 大户**（无 `direct_split`） |
| **`Felt_Unocc_Static`** | 53.3% | `0.00408` | **`0.00234` (18.1%)** | **`0.00175` (12.6%)** | **13.1%**（↓自 36.7%） | **−42.6% / −57.1%（−81.6% MSE！）** |
| **`Felt_Wake`** | 1.5% | `0.01222` | **`0.01149` (11.9%)** | **`0.00911` (9.4%)** | **37.3% Bias**（↓自 54.7%） | **−6.0% / −25.4%** |
| **`Floor`** | 10.7% | `0.00381` | **`0.00386` (9.8%)** | **`0.00354` (10.4%)** | 18.4%（81.6% Var） | 跃升至 9.8% MSE（可享 `direct_split`） |
| **`Cushion_Static`** | 5.7% | `0.00451` | **`0.00473` (7.8%)** | **`0.00449` (8.8%)** | **39.9% Bias** | 跃升至 7.8% MSE（可享 `direct_split`） |
| **`BallOpaque_Moving`** | 0.4% | `0.02196` | **`0.01776` (7.5%)** | **`0.01561` (7.3%)** | 14.1%（**85.9% Var**） | **−19.1% / −28.9%** |
| **`Felt_Penumbra_Static`** | 2.6% | `0.00821` | **`0.00613` (5.9%)** | **`0.00595` (7.0%)** | **65.5% Bias** (`ME=-0.76e-3`) | **−25.3% / −27.5%** |
| **`BallOpaque_Static`** | 0.3% | `0.01514` | **`0.01581` (4.5%)** | **`0.01666` (6.2%)** | 14.9%（Ball 3 38.5% Bias） | 静止球簇光泽反射方差仍占 4.5–6.2% |
| **`Other (Pocket/Screen/Lamp)`** | 1.5% | `0.00568` | **`0.00618` (3.4%)** | **`0.00593` (4.0%)** | 25.4% | 袋口/屏风次级靶点 |
| **`Felt_Fallback_Static`** | 1.1% | `0.00715` | **`0.00685` (3.3%)** | **`0.00681` (4.1%)** | 21.1%（78.9% Var） | **−4.2% / −4.8%** |
| **`BallGlass_Moving`** | 0.1% | `0.03487` | **`0.02270` (3.1%)** | **`0.01647` (2.0%)** | 25.8%（Ball 6 47.3% Bias） | **−34.9% / −52.8%（−77.7% MSE！）** |
| **`Timber_Side/NonTop`** | 3.2% | `0.00358` | **`0.00331` (2.2%)** | **`0.00332` (2.7%)** | 32.6% | **−7.5%** |
| **`Timber_Top_ScreenBlk`** | 0.9% | `0.00489` | **`0.00480` (1.3%)** | **`0.00483` (1.6%)** | 30.3% | **−1.8%** |
| **`Cushion_NearMoving`** | 1.0% | `0.00402` | **`0.00397` (1.0%)** | **`0.00380` (1.1%)** | **57.2% Bias** | **−1.2% / −5.5%** |
| **All（全帧 F27）** | 100.0% | `0.00489` | **`0.00403`（8-seed `0.00400`）** | **`0.00360`** | **28.8%**（↓自 33.9%） | **−17.6% / −26.4% RMSE (−45.8% MSE)** |

- **可视化热力图与 CPU Profile 联合诊断**（仓库外 `~/study/docs/acg-group-report/rt-pareto-720p-f27-r57.png`）：四联图与 8× 误差热力图直观证实整个台呢绿底已被压至与 1024-spp 参考近乎无差别的纯黑；画面与 profile 清晰暴露 **Wave 8 五条高 ROI 靶点**：
  1. **全静态表面直/间接拆解扩展（`Timber_Top_Unocc` 20.4% + `Floor` 9.8% + `Cushion_Static` 7.8% = 38.0% 剩余 MSE！）**：当前 `ACG_SVGF_DIRECT_SPLIT` 仅作用于 `mesh_id==0`（Felt），将直/间接拆解扩展至所有静态漫反射/微粗糙表面（Timber、Cushion、Floor），并用运行时分支替代 `DirectAddRemodSink` 模板翻倍同时砍掉 **−350 KB `__TEXT` 膨胀**！
  2. **去模板膨胀 + 根治 `__psynch_cvwait`（占 15% 采样）+ 零字节热路径再榨取**：消除 Wave 7 的 `+3–7%` 离线退化与 `+540 KB` `__TEXT` 膨胀；优化 LPT 行粒度/任务拆分（从行级 `dynamic,1` 改瓦片级或预估开销重排，消除 OpenMP 尾核等待）；重构 `indirect_cv` 内联进 `trace_bounce_loop_dry` 并将 `indirect_cv_room_prepare` 改为轻量查找表（从 `+2.2 ms` 降至 `<0.3 ms`）！
  3. **`Felt_Penumbra_Static`（65.5% Bias，`ME=-0.76e-3`）+ `Felt_Wake`（37.3% Bias）+ `Felt_Fallback` 精细化**：剖析 `DirectHist` / 解析半影与尾迹残余暗化偏置的精确物理来源并消除之，冲击 `Full < 0.0036` @ 60 FPS！
  4. **高方差运动球与静止球簇再降噪（Ball 15 `0.03235`、Ball 11 `0.02579`、Ball 2 `0.02419`、Ball 3 `0.02327`、Ball 6 47.3% Bias）**：高光泽球直/间接或菲涅尔分离滤波 + 球面微法线旋转感知重投影（解决 Ball 3/6/10 38–52% 偏置与 Ball 2/11/15 86–96% 方差）。
  5. **CUDA H100 Wave-7 100% 特性齐平**：将 `ACG_SVGF_DIRECT_SPLIT=1|2`、`ACG_SVGF_ADAPTIVE_LEVELS=5`、`ACG_SVGF_BALL_REPROJ=4`、`ACG_RT_BALL_ADAPT=1|2` 全量移植至 `svgf_cuda.cuh` + `launch_map.h` + `render.cu`（0-error `sm_90` device+host 与 `EmuSvgfState` 逐像素对齐）。

### 13.4 Rounds 53–57 六路独立盲审 Consultation Receipt Table

| 顾问 / 代理 | 模型与池 | 职责范围 | 独立发现与采纳裁决 |
|---|---|---|---|
| 本地独立代码与 CI 审计 | `task-reviewer` (`pro`, 本地只读) | `7c5c319..4fbccb2` 全量 diff、14 组宏编译矩阵、6 组 `-c`、3 组 mock-NVCC `sm_90` host+device、19 组 CLI 负测、9 组跨轨运行冒烟 | **0 P0 / 0 P1 / 1 P2**；采纳修复 `scene.h:6709` `d1_cid` 移入 `#if !defined(__CUDA_ARCH__)` 消除 CUDA 设备端 `-Wunused-variable` 告警 |
| W7-D CPU 瘦身与 `amortize=3\|4` 盲审 | `claude-opus-5-5-medium` (`agy-experts`) | R53 `scene.h` + `render.cu` 干弹射循环、2/4-lane NEON、`build_camera_slate4` 与 `rt_amortize_should_skip` mode 3/4 | **捕获真实 P1-A**：`rt_amortize_should_skip` mode 4 中 `hp.history_len < 12.f` 放行 NaN 像素（已改为 `!(hp.history_len >= 12.f)`） |
| W7-A 分层解析间接 CV 盲审 | `claude-opus-5-5-medium` (`agy-experts`) | R54 `indirect_cv.h` + `scene.h` 深度 0 等余弦分箱、深度 $\ge 1$ Arvo/Stokes 多边形与月牙公式、NEON 精度与残差 RR | 数学证真 NEON `vmaxnmq_f32(..., 0.5f)` 永不截断（$\max\ge 0.7071$）与月牙恒等式 $F_{\text{up}}=(1+n_y)/2$ 精确性；采纳 `table_nose <= ext` `static_assert` 与 3 处 CV 减法 NaN 安全比较 `!(c>0.f)`/`!(prev_pdf>0.f)`；独立指出负 CV 残差截断偏置（由 Seam-2 实测并根治） |
| W7-B 直/间接拆解与 `al=5` 盲审 | `claude-sonnet-5-5-high` (`agy-experts`) | R55 `svgf.h` + `render.cu` `DirectHist`、`DirectAddRemodSink`、`adaptive_levels=5` 与 NEON/标量路径一致性 | **捕获真实 P1-F1**：`ACG_RT_DISOCCLUDE=1` 下若直接传入无尾迹位 `disocclude` 指针，`DirectHist` 会误用 `s_hist_cap/s_alpha_min`（已增 `Options::disocclude_has_wake` 并在 NEON Path B 与标量 Pass 2 统一校验）；复核 `DirectAddRemodSink` 后乘反照率、`simple_budget` 与 `levels==0` 屏障均安全 |
| W7-C 球速分级预算与 `br=4` 盲审 | `claude-sonnet-5-5-high` (`agy-experts`) | R56 `svgf.h` + `render.cu` `compute_rt_ball_spp_table`、LPT 权重与 `ball_reproj=4` 死区拒绝/玻璃微滤 | **捕获真实 P1-1/P1-2/P1-3**：去除 `rt_ball_spp>64`/`rt_glass_spp>256` 静默截断；新增可配 `glass_ball_mask` 并在 `render_row_fast` 校验 `tbl>0` 避免非折射槽饿死；`ball_reproj=4` 补齐 `d_ok` 全有限性守卫（NaN 时退回 `alpha=1.f`） |
| W7-E CUDA 齐平与跨轨接缝双路盲审 | `claude-opus-5-5-medium` + `claude-sonnet-5-5-high` (`agy-experts`) | R57 `svgf_cuda.cuh` + `render.cu` GPU Wave-6 齐平与 5 轨全局跨接缝交互（`ds × cv × al × br × ba × amort`） | **捕获真实 W7-E F2/F3**：`build_static_safe_host` NaN `ball_dx/dy` 误判静止（已于 CUDA 与 CPU 双端修复）、`if(cuda_svgf)` 补 `sp>2` 守卫；**数学推导并由实测证真跨轨 Seam-2**（`ds=2` + `cv=1\|2` 负残差截断偏置），已以零代价能量守恒转入 `direct_out` 彻底修复 |


---

## 14. Wave 8（Rounds 58–62 + 6 路盲审加固）：认证台面直/间接拆解 + 2D Strip LPT + 预计算 Stokes 房间 CV + 共移间接环 + 球面微滤波 + CUDA H100 Wave-7 100% 齐平

### 14.1 五轨并行架构与关键改动（Commits `b0f6b57..69cf03f`）

Wave 8 基于 Section 13.3 的 16-子区域 `Bias² / Var` 分解与 CPU `sample` 剖析，组织 5 路独立 `Workspace: "share"` 并行实现并按顺序合入与跨轨和解，随后执行 6 路独立盲审加固：

| 轮次 / Commit | 并行轨与文件 | 核心算法与工程改动 | 关键验证结果 |
|---|---|---|---|
| **R58** (`b0f6b57`) | **W8-D**：CPU 热路径瘦身 + 2D Strip LPT + 预计算 `RoomAnalyticCell` CV（`indirect_cv.h`, `scene.h`, `render.cu`） | ① 移除 `FixedAnalytic` 4× 模板展开并用 `RenderRowCtx` 瘦身 `render_row_fast`；② 2D 水平 Strip LPT 拆分重球/玻璃行（边界对齐 `lcm(8, penumbra.cell_px)`，`wt128_g32_4c`），消减渲染阶段 `__psynch_cvwait` **−30.9%..−36.1%**；③ 预计算 `32×32` 天花板 + `4×6×12` 墙面共 **1,312 个**双精度 Stokes/Arvo 矢量形态因子单元（`~110 KB` 按需堆分配，解析误差 `7.45e-09`，将 `indirect_cv_room_prepare` 从 `1,298→0` 样本清零）+ 后 RR 精简 `trace_primary_continue_cv1_cold<2>`（`cv=1` 指令开销降 **5.5×**、周期开销降 **7.4×**） | 40/40 0-byte 一致；`1t == 15t` 逐字节一致；16,384 样本无偏 `max\|Z\| = 1.18 (cv1) / 1.48 (cv2)`；`W8_R52_60_W4` 反超 Wave 6 |
| **R59** (`64ffa69`) | **W8-A**：认证台面直/间接拆解 `ds=3\|4` + SVGF Sink 去膨胀（`svgf.h`, `scene.h`, `render.cu`） | ① 将 `DirectHist*` 折叠进 `LinearRemodSink` / `Rgb8RemodSink` 删除 `DirectAddRemodSink` 模板翻倍，**`__TEXT` 较 Wave 7 暴降 −557 KB（`1,589 KB → 1,032 KB`，比 Wave 6 还精简 −16 KB！）**；② `ACG_SVGF_DIRECT_SPLIT=3` 扩展直/间接拆解至全部认证台面表面（`Felt=0`、`CushionCloth=12`、平顶 `Timber: mid==2 && ny>0.99`，同时保留无分层 `Floor`/`Timber_Side` 走 SVGF，并对 `mid>0 && static_safe==0` 强制 `dcap=8` 防拖影）；③ `ds=4` 追加尾迹安全 L2 间接滤波（自动将 `levels==2` 升为 3 并在 `lvl>=2` 跳过 `static_safe==0`） | 独立使 `Timber_Top_Unocc` 降 **−15.2%**、`Cushion_Static` 降 **−33.1%**；150 帧长稳态直破 `0.0020` |
| **R60** (`9f0973a`) | **W8-B**：运动球共移台呢间接环 + 尾迹 5-tap DirectHist 双边（`sp=3`）+ 表面感知分摊（`am=5`）（`svgf.h`, `render.cu`） | ① `ACG_SVGF_STATIC_PENUMBRA=3`：围绕桌上运动球构建刚性共移台呢间接环（`r_sil=r+2.5px`、`r_out=r+5.0px`，`r_cap=6`，在 `in_place_hist` 下于 `#pragma omp single` 拷贝 `prev_hist_`→`next_hist_` 保持严格无竞态，跳过 L1/L2 并抑制 L0 回写）+ 对新鲜尾迹/去遮挡 `DirectHist`（`len<=1.5`）施加 5-tap 交叉双边滤波（$\sigma_l=0.08$）；② `ACG_RT_AMORTIZE=5`：将 `rt_amortize_should_skip` 迁入 `acg_svgf`，区分无遮挡台呢（`h>=14 & rvar<=0.15*m1²+0.005` 75% 跳帧）、截断台呢与非台呢表面（`h>=15` 50%、`h>=20 & rel_var<=0.05` 75%） | `Felt_Penumbra_Static` **−12.5%**、`Felt_Wake` **−12.8%**（`ME` 逼近 0）、`BallROI` **−5.5%**；`am=5` 再省 4% SPP 且降 RMSE |
| **R61** (`d2f0a06`) | **W8-C**：粗糙度缩放不透明球只读微滤波（`br=5`）+ `8R` 反射帽 + 感知上限球速分配（`ba=3`）（`svgf.h`, `render.cu`） | ① `ACG_SVGF_BALL_REPROJ=5`：在 G-buffer 写入不透明球反照率（`ar/ag/ab`），终层只读 3×3 同球反照率去调线性微滤波 `eval_ball_opaque_micro_filter`（平滑导体 `0.25×`、粗糙导体 `0.80×`、介电 `1.0×`，随 `hlen→8` 平滑衰减至 0）并将 3 处 `compute_ball_temporal_caps` 反射邻域帽扩至 `8R`；② `ACG_RT_BALL_ADAPT=3`：按球时域上限与球速四档分级分配不透明/玻璃球 SPP | `BallOpaque_Static` **−25.4%**、`BallOpaque_Moving` **−14.5%**、`HQ BallROI` **首次跌破 `0.010`（`0.00919`）** |
| **R62** (`1ebe569`) | **W8-E**：CUDA H100 (`sm_90`) Wave-7 100% 齐平（`launch_map.h`, `render.cu`, `svgf_cuda.cuh`） | 在 GPU 管线完整落地 `al=5`（`ss==2` 半影 L1 跳过与 Felt L0 2× 边缘收紧）、`br=4`（`<=20px` 死区置信度与只读 3×3 运动玻璃 Karis 微滤波）、`ba=1\|2`（`CudaFrameParams::rt_ball_spp_table`）与 `ds=1\|2`（`device_direct_hdr` + `DirectHist` + `disocclude_has_wake`）；同步更新 `__CUDACC__` CLI 守卫（放行 `al<=5, br<=4, ba<=2, ds<=2, sp<=2`，拒绝 CPU 专属 Wave-8 模式） | `sm_90` mock-NVCC device+host 0 错误；`EmuSvgfState` 对拍 `FP32 0 LSB (max_lin 3.34e-06) / FP16 <=1 LSB`；`run.slurm` 72/72 同步 |
| **Hardening** (`69cf03f`) | **Wave-8 6 路盲审加固**（`render.cu`, `svgf.h`, `scene.h`, `check_soft_intervals.cpp`） | 修复 6 路盲审确认的 6 处真实缺陷：① 慢路径 `render_pixel` 仅在 `dir_row != nullptr` 时读取 `svgf_gbuf`；② 玻璃槽位 `ball_micro_scale[b] = -1.f` 显式禁用且以 6 轴均粗糙度 `<0.20f` 消除 Ball 10（`rough∈[0.24,0.32]`）随滚动在 `0.25/0.80` 间跳变；③ `glass_step` 向上取整为 `strip_align` 整数倍（修复 `cell_px∈{3,6,12,24}` 对齐破坏）；④ `use_wake_dir_bilat` 门控 `mid==0 && len∈(0,1.5]`；⑤ `DirectHist` 编译期 `offsetof` 16B `static_assert`、`prev_ring_rect_count_` 越界夹紧与 Pass-B `g_ny[mid]`；⑥ 新增 `W8-H1..H4` 回归与跨平台 x86-64/ARM64 FP32 `<=2e-5f` 线性对齐断言 | 40/40 0-byte（vs W6 & W7）；5 模式 ASan/UBSan + 3 组奇分辨率全开关冒烟；`sm_90` device+host 0 错误；`i1` Linux x86-64 GCC 14.3.1（`render_def`/`render_ana`/`chk_gcc14`）全通过 |

### 14.2 冷却独占 15t 720p Section-9.2 帕累托、LOO 消融与 150 帧长稳态（`69cf03f`）

构建口径：Apple M5 Pro 15 核 `clang++ -std=c++17 -O3 -mcpu=native`（无 `-ffast-math`，`__TEXT = 1,032,192 B`）。质量口径：1024-spp A/B 分裂去噪底（`f22..27`）。主表耗时采用**冷机 7 档独占 3 轮交替中位数**（`ACG_TIMING_ONLY=1`，消除 69 连续跑的热漂移）；同时列出 23 档全套 LOO 相对增量与静止 `frame_000000` 帧率：

| 预设 / 版本 | 冷机 `f12..27` (`f20..27`) | `ren` / `svgf` (ms) | **Full RMSE** | 较原基线 MSE | **BallROI** | **Glass (+2px)** | **Ghost** | **Flicker** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 原基线 `def_k5_L4_2spp` | 110.78 ms / **9.0 FPS** | 83.3 / 27.1 | `0.01255` | 基准 (0%) | `0.03851` | `0.17028` | `0.01401` | `0.01005` |
| `W6_R52_60_W4` (Wave 6 甜点) | 16.90 ms / **59.2 FPS** (`70.9`) | 14.23 / 2.11 | `0.00527` | −82.4% | `0.01482` | `0.04152` | `0.00802` | `0.00419` |
| `W8_R52_60_W4` (关新开关 0-byte 对照) | **16.81 ms / 59.5 FPS** (`70.9`) | 14.19 / 2.09 | **`0.00527`** | −82.4% | `0.01482` | `0.04152` | `0.00802` | `0.00419` |
| `W7_R57_RR4` (Wave 7 60-FPS 标杆) | 15.69 ms / **63.8 FPS** (`65.3`) | 12.94 / 2.27 | `0.00421` | −88.7% | `0.01177` | `0.03220` | `0.00451` | `0.00336` |
| `W7_R57_HQ` (Wave 7 电影 HQ) | 24.81 ms / **40.3 FPS** (`40.3`) | 21.97 / 2.39 | `0.00371` | −91.3% | `0.01028` | `0.02409` | `0.00378` | `0.00293` |
| **`R62_FAST_cv1` (1 spp, `ds=4 sp=3 br=5 ba=3 am=5 cv=1`)** | **15.30 ms / 65.4 FPS** (**`71.1`**) | 10.78 / 3.95 | **`0.00405`** | **−89.6%** | **`0.01172`** | `0.03274` | `0.00546` | **`0.00335`** |
| **`R62_W4_ds3_nocv` (2 spp, `ds=3`, 64+ FPS 破 0.004)** | **15.52 ms / 64.4 FPS** (**`67.3`**) | 12.08 / 2.91 | **`0.00396`** | **−90.0%** | **`0.01095`** | `0.03282` | `0.00467` | **`0.00321`** |
| **`R62_W4_ds4_nocv` (2 spp, `ds=4`, 61+ FPS 旗舰)** | **16.24 ms / 61.6 FPS** (**`63.9`**) | 11.93 / 3.81 | **`0.00379`** | **−90.9%** | **`0.01094`** | `0.03282` | **`0.00458`** | **`0.00318`** |
| **`R62_RR4_ds3_nocv` (2 spp, `ds=3`, 高帧精修)** | **17.59 ms / 56.8 FPS** (**`59.5`**) | 14.26 / 2.90 | **`0.00388`** | **−90.4%** | **`0.01054`** | `0.03258` | **`0.00416`** | **`0.00311`** |
| **`R62_RR4_ds4_cv1` (2 spp, `ds=4`, 精修旗舰)** | **18.19 ms / 55.0 FPS** (**`58.1`**) | 13.91 / 3.77 | **`0.00373`** | **−91.2%** | **`0.01053`** | `0.03262` | **`0.00415`** | **`0.00308`** |
| **`R62_HQ_ds4_cv1` (2 spp, 电影 HQ 旗舰)** | **23.16 ms / 43.2 FPS** (**`43.0`**) | 18.72 / 3.93 | **`0.00337`** | **−92.8%** | **`0.00919`** | **`0.02461`** | **`0.00346`** | **`0.00269`** |

- **静止开球球架（`frame_000000`, `f12..27` / `f20..27`）**：`R62_FAST_nocv` 达 **`12.76 ms (78.4 FPS)` / `12.03 ms (83.1 FPS)`**（`avg_spp = 0.49`）；`R62_W4_ds4_cv1` **`13.95 ms (71.7 FPS)` / `13.02 ms (76.8 FPS)`**；`R62_RR4_ds4_cv1` **`16.80 ms (59.5 FPS)` / `15.39 ms (65.0 FPS)`**；`R62_HQ_ds4_cv1` **`19.32 ms (51.8 FPS)` / `18.69 ms (53.5 FPS)`**。
- **核心里程碑**：
  - **1 spp 极速档超越旧 2 spp 精修档**：`R62_FAST_cv1`（1 spp, `65.4 FPS / 71.1 FPS`）的 `Full=0.00405`、`BallROI=0.01172`、`Flicker=0.00335` 全面超越 Wave 7 2 spp 标杆 `W7_R57_RR4`（`0.00421 / 0.01177 / 0.00336`）且帧率更高！
  - **61.6 FPS 逼近 Wave 7 40-FPS 电影 HQ**：`R62_W4_ds4_nocv` 在 **61.6 FPS（`f20..27` 63.9 FPS）** 下压出 **`0.00379`** 全图 RMSE（较原始 9.0 FPS 基线 **−90.9% 总 MSE**，较 Wave 6 60-FPS 甜点 **−48.3% MSE**）！
  - **电影 HQ 首次跌破 `BallROI < 0.010`**：`R62_HQ_ds4_cv1` 在 **43.2 FPS** 下取得 **`Full = 0.00337`（F27 `0.00321`，总 MSE −92.8%）**、**`BallROI = 0.00919`**、**`Ghost = 0.00346`**、**`Flicker = 0.00269`**！
  - **150 帧长稳态首次双破纪录（`frame_000027` × 150，`a=0.01`）**：`R62_RR4_ds4_s150_a01` 达 **`Full = 0.00182`**（首次跌破 `0.0020`，较 Wave 7 `0.00215` 再降 **−28.3% MSE**！）、**`BallROI = 0.00476`**（首次跌破 `0.0050`！）、**`Ghost = 0.00166`**、**`Flicker = 0.00000`**；`a=0.05` 下为 `0.00238` / `0.00522`。
- **Leave-One-Out 消融（基于 `R62_RR4_ds4_cv1`，热态 23 档同批次 `21.01 ms` / `Full=0.00373` / `BallROI=0.01053` / `Ghost=0.00415`）**：
  - `−ds4→2`（关闭认证台面扩展与 L2）：`Full 0.00373 → 0.00397`（**+6.4% RMSE / +13.3% MSE 恶化**）、`Ghost 0.00415 → 0.00429`，省 `svgf −1.23 ms` → **本轮头号全图画质贡献**；
  - `−L2`（`ds=4 → ds=3`）：`Full 0.00373 → 0.00386`（**+3.5% RMSE**），省 **`svgf −1.27 ms`**（根因实锤：`lvl=2, step=9` 需 `19` 环行超过 `kMaxSepRingRows`，退回全局全帧 H→V 与额外 `smooth_var` 屏障——**Wave 9 头号免费提速靶点！**）；
  - `−sp3`（退回 `sp=2`）：`Full 0.00373 → 0.00380`、**`BallROI 0.01053 → 0.01114`（+5.8% 恶化）**、**`Ghost 0.00415 → 0.00438`（+5.5% 恶化）**、**`Flicker 0.00308 → 0.00323`（+4.9% 恶化）**，仅增 `+0.09 ms`；
  - `−br5`（退回 `br=4`）：`Full 0.00373 → 0.00376`、`BallROI 0.01053 → 0.01075`、`Flicker 0.00308 → 0.00312`；
  - `−ba3`（退回 `ba=1`）：`Full 0.00373 → 0.00377`、`BallROI 0.01053 → 0.01085`、`Flicker 0.00308 → 0.00315`，但省 `ren −1.37 ms`（快球 `>20px` 2.5× 采样在 2D strip 中形成尾长条——Wave 9 可对单球高 spp 条带进一步细切或优化预算上限）；
  - `−am5`（退回 `am=4`）：`Full 0.00373 → 0.00378`、`avg_spp 0.72 → 0.75`（`am=5` 既省 4% SPP 又降 RMSE！）；
  - `−cv1`（关闭 `RoomAnalyticCell` CV）：`Timber_Side` 升 `+12.2%`（`0.00262 → 0.00294`）、`Floor` 升 `+4.6%`（`0.00327 → 0.00342`），在 `R62_FAST` 上零耗时开销（`16.34` vs `16.39 ms`）并降 `0.00407 → 0.00405`。

### 14.3 Frame-27 16-子区域 MSE、8 种子 `Bias² / Var` 分解与 CPU Profile（锁定 Wave 9 靶点）

| 细分子区域 | 面积 | `W7_R57_RR4` | **`R62_RR4_ds4_cv1` (MSE%)** | **`R62_HQ_ds4_cv1` (MSE%)** | `R62_RR4` **Bias%** | Wave 8 降幅 (`RR4`/`HQ` vs W7 `RR4`) |
|---|---:|---:|---:|---:|---:|---:|
| **`Felt_Unocc_Static`** | 53.3% | `0.00229` | **`0.00234` (23.0%)** | **`0.00155` (12.5%)** | **12.5%**（87.5% Var） | 成为 #1 MSE 大户（`DirectHist` 无空滤 + 75% 分摊方差底） |
| **`Timber_Top_Unocc`** | 17.8% | `0.00441` | **`0.00378` (20.1%)** | **`0.00394` (26.8%)** | **6.8%**（**93.2% Var!**） | **−14.3%**（Bias% 从 38.1% 暴跌至 6.8%！） |
| **`Felt_Wake`** | 1.5% | `0.01127` | **`0.00990` (11.3%)** | **`0.00769` (8.4%)** | **32.5%**（`ME=-0.018e-3`） | **−12.2% / −31.8%**（均值暗偏基本归零！） |
| **`Floor`** | 10.7% | `0.00413` | **`0.00327` (9.1%)** | **`0.00330` (11.3%)** | **25.9%**（74.1% Var） | **−20.8%**（无分层 1-ray 面光仍是 Wave 9 靶点） |
| **`BallOpaque_Moving`** | 0.4% | `0.01769` | **`0.01512` (7.0%)** | **`0.01443` (7.8%)** | **28.9%**（Ball 15 `0.0288`, Ball 2 `0.0204`） | **−14.5% / −18.4%** |
| **`Felt_Penumbra_Static`** | 2.6% | `0.00610` | **`0.00534` (5.8%)** | **`0.00513` (6.5%)** | **59.2%**（`ME=-0.60e-3`） | **−12.5% / −15.9%** |
| **`Cushion_Static`** | 5.7% | `0.00484` | **`0.00325` (4.7%)** | **`0.00310` (5.3%)** | **8.0%**（**92.0% Var!**） | **−32.9% / −36.0%（−55% MSE！）** |
| **`Other (Pocket/Screen/Lamp)`** | 1.5% | `0.00624` | **`0.00594` (4.0%)** | **`0.00592` (4.9%)** | 37.8% | **−4.8%** |
| **`BallGlass_Moving`** | 0.1% | `0.02264` | **`0.02268` (3.9%)** | **`0.01719` (2.8%)** | 25.7%（Ball 6 `47.1%` Bias） | 维持 W7 水平（Ball 6 折射偏置待攻克） |
| **`Felt_Fallback_Static`** | 1.1% | `0.00690` | **`0.00608` (3.3%)** | **`0.00605` (4.1%)** | **4.1%**（95.9% Var） | **−11.9%** |
| **`BallOpaque_Static`** | 0.3% | `0.01589` | **`0.01186` (3.2%)** | **`0.01191` (4.0%)** | **26.4%**（Ball 3 `52.6%` Bias） | **−25.4%（−44.3% MSE！）** |
| **`Timber_Top_ScreenBlk`** | 0.9% | `0.00488` | **`0.00538` (2.0%)** | **`0.00555` (2.7%)** | 28.2% | 屏风后木框直射未分层（Wave 9 可加微双边或跳过拆解） |
| **`Timber_Side/NonTop`** | 3.2% | `0.00380` | **`0.00262` (1.7%)** | **`0.00270` (2.3%)** | 46.1% | **−31.1%** |
| **`Cushion_NearMoving`** | 1.0% | `0.00420` | **`0.00319` (0.8%)** | **`0.00280` (0.8%)** | **15.3%**（↓自 57.2%！） | **−24.0% / −33.3%** |
| **All（全帧 F27）** | 100.0% | `0.00407` | **`0.00356`（8-seed `0.00358`）** | **`0.00321`** | **21.1%**（↓自 28.8%） | **−12.5% / −21.1% RMSE（−37.8% MSE）** |

- **8× 误差热力图与 CPU `sample` 剖析共同锁定的 Wave 9 五大靶点**（热力图落于仓库外 `~/study/docs/acg-group-report/rt-pareto-720p-f27-r62.png`）：
  1. **SVGF 加速与 `ds=4` L2 融环（`svgf_ms: 3.8–4.3 ms → ~2.0 ms`，预计立省 ~1.8–2.2 ms / +8–12 FPS！）**：扩充 `kMaxSepRingRows`（`19+` 行）使 `lvl=2, step=9` 重新命中每线程 L1D/L2 融环并消除 `ds=4` 的全帧 `flags_` 改写遍历、削减 `__psynch_cvwait`（当前 `2,832` 样本居总榜 #1）与 `compute_smooth_var_row`；并将 `rt_amortize_should_skip` 改为 `ACG_ALWAYS_INLINE` + 4×1 微瓦片整块判定（消除 353 样本）。
  2. **静态认证表面直射方差再压缩（`Felt_Unocc_Static` 23.0% + `Timber_Top_Unocc` 20.1% + `Cushion_Static` 4.7% = 47.8% MSE 且 88%–93% 为纯方差！）**：探索更低 `static_alpha_min` 渐进衰减 / `DirectHist` 静止高历史自适应微降噪或未遮挡 `Timber_Top` 2×2/双点面光分层（在 `Timber_Top_ScreenBlk` 剔除屏风遮挡区或免拆解）。
  3. **`Floor`（9.1% MSE，74.1% Var）+ `Felt_Fallback`（3.3%，95.9% Var）无偏低方差**：对静态未遮挡 `Floor` 实施编译期/格子级面光分层与低代价解析阴影控制变量，同时对 `Felt_Fallback_Static` 放宽或细分 `PenumbraGrid` 单元尺寸。
  4. **高方差金属/玻璃球与静止球反射偏置（`Ball 15 = 0.0288`、`Ball 2 = 0.0204`、`Ball 3 = 0.0191 / 52.6% Bias`、`Ball 6 = 0.0249 / 47.1% Bias`）**：针对光滑金属球引入高频光泽重投影/镜面引导微滤波，并细化 `ba=3` 2D strip 切片以消除高 spp 快球尾长条。
  5. **CUDA H100 (`sm_90`) Wave-8 100% 齐平**：将 `ds=3|4`、`sp=3`（共移间接环 + 5-tap 尾迹 DirectHist 双边）、`br=5`（不透明球反照率微滤波 + 8R 帽）与 `ba=3` 全量移植至 `svgf_cuda.cuh` + `render.cu`。

### 14.4 Rounds 58–62 六路独立盲审 Consultation Receipt Table

| 顾问 / 代理 | 模型与池 | 职责范围 | 独立发现与采纳裁决 |
|---|---|---|---|
| 本地独立代码与 CI 审计 | `task-reviewer` (`pro`, 本地只读) | `d3d5d06..1ebe569` 全量 diff、13 组宏编译矩阵、mock-NVCC `sm_90` host+device、26 组 CLI 负测、15 组奇分辨率冒烟、0 字节对拍、24 帧动态切换与 `run.slurm` 72/72 对账 | **0 P0 / 0 P1 / 0 P2**（全数验证通过，明确标注本机无真卡 `nvcc` 边界） |
| W8-A & W8-C 独立盲审 | `claude-opus-5-5-medium` (`agy-experts`) | R59（`ds=3\|4` + `RemodSink` 去膨胀）与 R61（`br=5` 不透明球微滤波 + `ba=3`）逐 hunk 审查 | **捕获 3 项真实加固点**：① 慢路径 `render_pixel` 无条件读 `svgf_gbuf`（F10，已门控 `if (dir_row)`）；② 玻璃槽位 `ball_micro_scale` 设为 `1.f`（F1，已改为 `-1.f`）且单点法线查 `material_ball` 致 Ball 10 在 `[0.24,0.32]` 跨 `0.25` 旋转跳变（F14，已改为 6 轴均值 `<0.20f`）；③ `DirectHist` 补齐 `offsetof` 16B `static_assert` 与 Pass-B `g_ny[mid]`（F3/F7）；F2/F4/F5/F6/F11 经源码复核否决 |
| W8-B 独立盲审 | `claude-sonnet-5-5-high` (`agy-experts`) | R60（`sp=3` 共移台呢环 + 尾迹 5-tap DirectHist 双边 + `am=5` 表面感知分摊）OpenMP 竞态与边界审查 | 核对 `in_place_hist` 下 `hist_out_all == prev_hist_` 与 `snap_h == next_hist_` 严格互斥（否决 P0-2）；**采纳 2 项真实加固**：`prev_ring_rect_count_` 尺寸不符重置与坐标夹紧（P0-1）、Pass-A/Scalar `use_wake_dir_bilat` 门控 `mid==0 && len∈(0,1.5]` 与 Pass 2B `len>0` 守卫（P1-2/P1-3） |
| W8-D Stokes 数学无偏盲审 | `claude-opus-5-5-medium` (`agy-experts`) | R58 `indirect_cv.h` `RoomAnalyticCell` 双精度 Stokes 矢量形态因子、墙面凹凸法线半球积分与 `cos_thresh` 球面几何充分性 | **严格数学证真**墙面凹凸法线 $F_+(n)=(1+n_y)/2$ 精确线性、`cos_thresh = 1 - \frac{1}{2}m^2$ 严格充分、`p_c` 求值与预计算自洽无偏、`wi.y` 次正规数无 NaN 污染 |
| W8-D 2D Strip LPT 与 Bounce CV 盲审 | `claude-opus-5-5-medium` (`agy-experts`) | R58 `render.cu` 2D 水平 Strip LPT 与 `scene.h` `trace_bounce_loop_dry_cv` / `cv1_cold` / `cv_tail_cold` 竞态与 RR 配对审查 | 证真 RR 先加后杀配对无偏性与 LPT 切分无竞态；**捕获真实 P2-1**：`strip_align == 24`（`cell_px∈{3,6,12,24}`）时 `glass_step=32` 非 `strip_align` 倍数（已改为向上取整倍数）；为 `AllowCv2` 下 `!kRoomOnlyFast` 补注说明（P2-2） |
| W8-E CUDA 齐平盲审 | `claude-sonnet-5-5-high` (`agy-experts`) | R62 `launch_map.h` + `render.cu` + `svgf_cuda.cuh` GPU `al=5, br=4, ba=1\|2, ds=1\|2` 齐平与缓冲区生命周期审查 | **0 证实 P0/P1/P2**；逐项复核 13 条待核对风险（`device_gbuf` 本帧先写、`render_pixel` 能量守恒负残差转移、`use_gpu_rt_adaptive` 覆盖 `ba>0`、`tighten_timber_l0` 为 `uint8_t`、`direct_hist` 终层互斥）全部源码证真；另尝试调用 `pal-gpt`（`gpt-6.2-sol` / `gpt-6.3-astra`）均因上游 Sub2API `#2 OpenAI` 6 分钟超时记为 `TIMEOUT` |

---

## 15. Rounds 63–67（Wave 9 收敛：零冗余 L2 SVGF、无偏解析面光源 Stokes CV、认证地板神谕、玻璃光晕共移重投影、Neyman 材质球预算与 CUDA H100 Wave-8 100% 齐平）

> **收敛定位**：本轮依据 Section 14.3 的五大瓶颈清单组织 5 路并行实现（W9-A..E），逐路合并后执行六路独立盲审（5 路 `agy-experts` Claude Opus/Sonnet 云端盲审 + 1 路本地只读 `task-reviewer` `pro`）并完成全平台验证门禁，作为中期报告的最终收敛优化基线（分支 `feat/4k-static-precision`）。全轮 100% 保持既有开关关闭路径 **40/40 零字节一致**，且 `W6==W9 R52_60_W4` 与 `W8==W9 R62_RR4_ds4_cv1` 均在 720p F27 上 0 字节完全一致。

### 15.1 五路增量改动总览（Commits `97b63d0` → `6758f3c`）

| 轮次 / 轨道 | Commit | 核心改动 | 独立测试与主要收益 |
|---|---|---|---|
| **R63 (W9-A)** | `97b63d0` | `svgf.h` 零冗余 L2 SVGF：`kMaxSepRingRadStep=4`（大步长 `lvl=2, step=9` 走 2-pass 全局 H→V 且 H 内联 `compute_smooth_var_row`，消除独立全帧 `smooth_var` 屏障与条带预热）；`l2_flags_` 在 Pass 2 内联生成（消除 921K 像素 `flags_` 改写遍历 + 屏障）；Pass 2B 与 Pass 3 融合为单动态循环单屏障，且 `levels>=2` 回拷 `nowait` 重叠 L0；`Rgb8RemodSink` 内联 `DirectHist` 叠加；拆分 `stamp_moving_ring_tags` / `snap_moving_ring_hist` 与 128B 缓存行对齐 | `svgf_ms` 由 `4.40 ms` 压降至 **`3.35–3.51 ms`**（**−20%～−24%**）；40/40 0-byte 精确对齐 |
| **R64 (W9-D)** | `262c2dc` | `svgf.h` + `scene.h` + `render.cu`：`ACG_ALWAYS_INLINE rt_amortize_should_skip` + 4×1 对齐微瓦片 `rt_amortize_tile4_state`（消除 `sample` 榜 353 热点样本）；热不透明球 2D Strip LPT 细切（`>=16/24/32 spp`，`cuts[64]`）；寄存器驻留 `intersect_bounce_stage2` + 2-lane NEON `clears_table_cross` + 提升 `pt_vis1_min_y`；Neyman 材质感知球预算 **`ACG_RT_BALL_ADAPT=4`**（高方差拉丝金属球 `1.5×`、光泽球 `1.25×`，重分配低方差哑光/纯色球） | `Ball 15` −33.1% MSE、`Ball 2` −30.9% MSE、`BallOpaque_Moving` −16.4% MSE；LPT 尾长条与分摊开销显著收窄 |
| **R65 (W9-B)** | `9ef6990` | `scene.h` + `indirect_cv.h` + `render.cu` + `run.slurm`：严格无偏解析 Stokes 面光源控制变量 **`ACG_ANALYTIC_AREA_CV=1\|2`**（`wi` 无关闭式系数 $c_d L_e$ 配对精确 4 边 Stokes 形态因子 $F$，`mode=2` 叠加未遮挡台面确定性点光源补光）；4×2 / 4×4 拉丁超立方多层棋盘反相分层 **`ACG_UNOCC_TIMBER=4..6`** 与 **`ACG_UNOCC_CUSHION=2`**；DRY 抽取 Stokes 辅助至 `scene.h` | `W9-B1` 16,384 样本无偏校验 `max\|Z\|=2.79`（Felt 方差缩减 `1188×`、Cushion `116.5×`、Timber `3.4×`）；`Felt_Unocc_Static` **−57.2% MSE**、`Timber_Top_Unocc` **−70.9% MSE**、`Timber_Top_ScreenBlk` **−49.8% MSE** |
| **R66 (W9-C)** | `896997a` | `scene.h` + `svgf.h` + `render.cu` + `run.slurm`：编译期认证地板本影 / 未遮挡 / `-Z` 台边倒角 1D 解析裁剪神谕 **`ACG_UNOCC_FLOOR=1\|2`**（0 漏光，11M 光线全覆盖）；统一 8 字节 `PathControl` 同时编码 `analytic_area_cv:2` 与 `unocc_floor:2`；**`ACG_SVGF_STATIC_PENUMBRA=4`**（移动玻璃球台呢光晕 Karis 双线性共移重投影 + 3×3 台呢 Karis 钳制、尾迹 `len<=2.5` + 玻璃光晕 5-tap DirectHist 双边、移动球外圈间接尾迹衰减 `0x80u`、球体接触 AO 领圈 L0/L1 2× 边缘收紧与静止领圈 L2 跳过） | `Floor` **−37.3% MSE**（HQ **−48.8% MSE**）；`Felt_Wake` **−52.3% MSE**、`Glass` `0.03262 → 0.02428`（**−44.6% MSE**，HQ **`0.01912`**）、`BallROI` `0.01053 → 0.00938` |
| **R67 (W9-E)** | `ea060c5` | `launch_map.h` + `svgf_cuda.cuh` + `render.cu` + `check_soft_intervals.cpp`：CUDA H100 `sm_90` 全量齐平 Wave 8（`ds=3\|4`、`sp=3`、`br=5`、`ba=3`），复用 `svgf_ball_micro_scale`，`sizeof(CudaFrameParams)=752`、`CudaSvgfParams=528`、`GpuMovingRings=1168`（总 `__grid_constant__ = 1696 ≤ 4096 B`） | `sm_90` device+host 0 错误；`EmuSvgfState` 全四组测试 `FP32 max_lin <= 4.46e-6 / 0 LSB`，`FP16 0 LSB`；`run.slurm` 74/74 环境变量同步 |
| **W9-H (加固)** | `6758f3c` | 依据六路盲审修复 1 项 P0 与 4 项 P1/P2：① `svgf_cuda.cuh` `gpu_rt_adaptive_budget` 补齐 `analytic_area_cv` / `unocc_floor` 传递（P0）并升级 `W9-E4A` 整结构体 `memcmp`；② `svgf.h` `sp=4` 移动玻璃光晕 Karis 路径增补 `std::isfinite` 写回守卫（P1）及 `stamp_moving_ring_tags` / `make_rc` 坐标夹紧（P2）；③ `scene.h` 抽取共享 `rail_outer_bevel=.009f` 绑定 `floor_rail_outer_top`、强化 `certify_floor_table_slab()` 全内腔图元边界拒绝、补齐 `intersect_bounce_stage2` `!defined(ACG_NO_FAST_HOTPATH)` 门控、`eval_unocc_area_cv_coeff` 有限性守卫与 `static_assert(!(TestScreen && ReturnSumCInvLp))` | 新增 `W9-H1..H3` 回归测试；全平台门禁 100% 通过（40/40 0-byte vs W8 & W6、`emu` ASan+UBSan、191×107 12 帧全 Wave-9 ASan+UBSan、4 宏组合 `-O2`、mock-NVCC `sm_90`、`i1` Linux GCC 14.3.1） |

### 15.2 最终冰冷独占 15t 720p Section-9.2 Grand Pareto（M5 Pro, `f12..27` 3-rep 中位数 & `f22..27` 1024-spp A/B 无噪 RMSE）

> **Wave-9 核心标志组合 (`W9_CORE`)**：`W8_CORE` + `ACG_SVGF_STATIC_PENUMBRA=4` + `ACG_RT_BALL_ADAPT=4` + `ACG_ANALYTIC_AREA_CV=2` + `ACG_UNOCC_TIMBER=6` + `ACG_UNOCC_FLOOR=2`。对比图与 8× 误差热图归档于仓库外文档目录 `../docs/acg-group-report/rt-pareto-720p-f27-r67.png`。

| 档位 / 版本 | 冰冷独占 15t 720p (`f12..27` / `f20..27`) | `ren / svgf` (ms) | `Full` NF-RMSE | 相对基线 MSE | `BallROI` | `Glass` | `Ghost` | `Flicker` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 原基线 `def_k5_L4_2spp` | 110.78 ms / **9.0 FPS** | 83.3 / 27.1 | `0.01255` | 基准 (0%) | `0.03851` | `0.17028` | `0.01401` | `0.01005` |
| `W6_R52_60_W4` (Wave 6 甜点) | 17.51 ms / **57.1 FPS** (`65.6`) | 14.93 / 2.14 | `0.00527` | −82.4% | `0.01482` | `0.04152` | `0.00802` | `0.00419` |
| `W8_R62_RR4_ds4_cv1` (Wave 8 旗舰) | 21.54 ms / **46.4 FPS** (`48.0`) | 16.55 / 4.40 | `0.00373` | −91.2% | `0.01053` | `0.03262` | `0.00415` | `0.00308` |
| `W9_R62_RR4_ds4_cv1` (W9 二进制跑 W8 配置, 0-byte) | 21.67 ms / **46.1 FPS** (`47.1`) | 17.18 / **3.91** | **`0.00373`** | −91.2% | `0.01053` | `0.03262` | `0.00415` | `0.00308` |
| **`R67_FAST_nocv` (1 spp, 62+ FPS 极速档)** | **16.06 ms / 62.3 FPS** (`61.6`) | 12.06 / 3.46 | **`0.00330`** | **−93.1%** | `0.01058` | **`0.02447`** | `0.00483` | **`0.00292`** |
| **`R67_FAST_cv1` (1 spp, 60+ FPS 极速档)** | **16.53 ms / 60.5 FPS** (**`63.2`**) | 12.41 / 3.70 | **`0.00328`** | **−93.2%** | `0.01058` | **`0.02442`** | `0.00489` | **`0.00292`** |
| **`R67_W4_ds3_cv1` (2 spp, 58+ FPS 平衡档)** | **17.11 ms / 58.4 FPS** (**`61.5`**) | 13.94 / **2.64** | **`0.00315`** | **−93.7%** | **`0.00981`** | **`0.02431`** | `0.00418` | **`0.00276`** |
| **`R67_W4_ds4_cv1` (2 spp, 56+ FPS 破 0.003)** | **17.69 ms / 56.5 FPS** (**`57.8`**) | 13.74 / 3.41 | **`0.00295`** | **−94.5%** | **`0.00978`** | **`0.02431`** | `0.00407` | **`0.00273`** |
| **`R67_RR4_ds4_nocv` (2 spp, 51+ FPS 精修推荐)** | **19.57 ms / 51.1 FPS** (**`53.7`**) | 15.59 / 3.44 | **`0.00290`** | **−94.7%** | **`0.00937`** | **`0.02419`** | **`0.00357`** | **`0.00263`** |
| **`R67_RR4_ds4_cv1` (2 spp, 50 FPS 全特性精修)** | **20.16 ms / 49.6 FPS** (**`52.0`**) | 16.04 / 3.51 | **`0.00290`** | **−94.7%** | **`0.00938`** | **`0.02428`** | **`0.00361`** | **`0.00263`** |
| **`R67_HQ_ds4_cv1` (2 spp, 42 FPS 电影 HQ 旗舰)** | **23.83 ms / 42.0 FPS** (**`42.4`**) | 19.96 / **3.35** | **`0.00275`** | **−95.2%** | **`0.00849`** | **`0.01912`** | **`0.00337`** | **`0.00243`** |

- **静止开球球架（`frame_000000`, `f12..27` / `f20..27`）**：`R67_FAST_cv1` 达 **`12.28 ms (81.4 FPS)` / `11.12 ms (89.9 FPS)`**（`avg_spp=0.49`）；`R67_RR4_ds4_cv1` **`14.44 ms (69.3 FPS)` / `13.06 ms (76.6 FPS)`**；`R67_HQ_ds4_cv1` **`17.90 ms (55.9 FPS)` / `17.22 ms (58.1 FPS)`**。
- **150 帧长稳态（`frame_000027` × 150）**：
  - `R67_RR4_ds4_cv1`：`a=0.05` → `Full=0.00190 / BallROI=0.00477 / Glass=0.01308 / Ghost=0.00196`；**`a=0.01` → `Full=0.00158 / BallROI=0.00428 / Glass=0.01308 / Ghost=0.00154`**（`Flicker=0.00000`）。
  - `R67_HQ_ds4_cv1`：`a=0.05` → `Full=0.00182 / BallROI=0.00456 / Glass=0.01119`；**`a=0.01` → `Full=0.00149 / BallROI=0.00407 / Glass=0.01119 / Ghost=0.00148`**。
- **Wave-9 Leave-One-Out 消融（基于 `R67_RR4_ds4_cv1`, `Full=0.00290 / BallROI=0.00938 / Glass=0.02428 / Ghost=0.00361 / Flicker=0.00263`）**：
  - `−aacv`（`aacv=0`）：`Full 0.00290 → 0.00321`（**+10.7% RMSE / +22.5% MSE 恶化**）、`Ghost 0.00361 → 0.00395` → **本轮全图头号贡献**；`aacv=1` 为 `0.00291`；
  - `−utim6→3`：`Full 0.00290 → 0.00318`（**+9.7% RMSE / +20.2% MSE 恶化**）；`utim=5` 为 `0.00295`；
  - `−ds4→3`：`Full 0.00290 → 0.00308`（+6.2% RMSE 恶化）；
  - `−sp4→3`：`Full 0.00290 → 0.00300`、**`BallROI 0.00938 → 0.01026`（+9.4%）**、**`Glass 0.02428 → 0.03262`（+34.3% RMSE / +80.5% MSE 恶化）**、`Flicker 0.00263 → 0.00284` → **本轮玻璃球与移动区头号贡献**；
  - `−uflr`（`uflr=0`）：`Full 0.00290 → 0.00299`（+3.1% RMSE）且更慢；`uflr=1` 达 `0.00290`；
  - `−ba4→3`：`Full 0.00290 → 0.00292`、`BallROI 0.00938 → 0.00957`、`Flicker 0.00263 → 0.00268`；
  - `−cv1`（`cv=0`）：在 `RR4` 档下与 `cv=1` 持平（`Full=0.00290 / BallROI=0.00937 / Glass=0.02419 / Ghost=0.00357`）且快 `0.6 ms`（51.1 FPS vs 49.6 FPS），因为 `aacv=2 + utim=6 + uflr=2 + ds=4` 已吸收绝大部分台面方差；但在 1 spp `FAST` 档 `cv=1` 仍有净收益（`0.00330 → 0.00328`）。

### 15.3 16 分区 F27 MSE 演进与 8 种子精确 `Bias² / Var` 分解（`R67_RR4_ds4_cv1`）

- **F27 全图汇总**：`R67_RR4_ds4_cv1` F27 单帧 `NF-RMSE = 0.00275`（8 种子均方根 **`0.00280`**，`BiasRMS = 0.00158`、`VarRMS = 0.00230`、`Bias% = 32.0%`，较 Wave 6 `BiasRMS = 0.00406` 实现 **2.57× 偏置压缩 / 6.6× `Bias²` 下降**）；`R67_HQ_ds4_cv1` F27 达 **`0.00264`**。
- **分区对比（`W8_R62_RR4_ds4_cv1` → `W9 R67_RR4_ds4_cv1` / `R67_HQ_ds4_cv1`）**：
  - `Felt_Unocc_Static`（53.3% 面积）：`0.00234 → 0.00153`（**−57.2% MSE**，`BiasRMS=0.00079`）/ HQ **`0.00147`**；
  - `Timber_Top_Unocc`（17.8%）：`0.00378 → 0.00204`（**−70.9% MSE**）/ HQ `0.00210`；
  - `Timber_Top_ScreenBlk`（0.9%）：`0.00538 → 0.00381`（**−49.8% MSE**）；
  - `Felt_Wake`（1.5%）：`0.00990 → 0.00684`（**−52.3% MSE**）/ HQ **`0.00626`**；
  - `Floor`（10.7%）：`0.00327 → 0.00259`（**−37.3% MSE**）/ HQ **`0.00234`**（**−48.8% MSE**）；
  - `Cushion_Static`（5.7%）：`0.00325 → 0.00278`（**−26.8% MSE**）；
  - `BallOpaque_Moving`（0.4%）：`0.01512 → 0.01468` / HQ **`0.01384`**；`BallGlass_Moving`（0.1%）：HQ **`0.01719`**（较 W8 `0.02268` **−42.6% MSE**）。

### 15.4 Rounds 63–67 六路独立盲审 Consultation Receipt Table

| 顾问 / 代理 | 模型与池 | 职责范围 | 独立发现与采纳裁决 |
|---|---|---|---|
| 本地独立代码与 CI 审计 | `task-reviewer` (`pro`, 本地只读) | `92a014a..ea060c5` 全量 diff、宏编译矩阵、mock-NVCC `sm_90` host+device、16 组 CLI 负测与 `run.slurm` 74/74 对账 | **捕获 1 项真实 P0 + 1 项真实 P2**：① `svgf_cuda.cuh:1218-1236` (`gpu_rt_adaptive_budget`) 两处 13 参 `PathControl` 静默丢弃 `analytic_area_cv` / `unocc_floor`（已修复并加固 `W9-E4A` 整结构 `memcmp`）；② `scene.h:3084` (`intersect_bounce_stage2`) 补齐 `!defined(ACG_NO_FAST_HOTPATH)` 门控 |
| W9-A + W9-C SVGF 盲审 | `claude-opus-5-5-medium` (`agy-experts`) | R63（L2 2-pass H→V、inline `l2_flags_`、Pass 2B+3 融合、`Rgb8RemodSink`）与 R66（`sp=4` 玻璃光晕 Karis 重投影与领圈收紧） | **采纳 1 项真实 P1 + 1 项防御加固**：`sp=4` 移动玻璃光晕 Karis 写回增补 `std::isfinite` 守卫防 NaN 锁死负 `history_len`（P1-4，配 `W9-H1`）；`stamp_moving_ring_tags` 清除循环补齐 `[0,w-1]×[0,h-1]` 夹紧（P0-1 防御，配 `W9-H3`）。其余 P0-2..4 / P1-1..3 / P1-5..7 / P2-1..3 逐行核对全量源码后均证伪（`in_place_hist` 在 `full_refresh`/`inc_fallback` 恒为假、`all_static_safe` SWAR 保证全 4 lane 非零、Pass 2 末尾有显式 `omp barrier`、`DirectHist` 已具备 16B `static_assert`） |
| W9-B 解析面光源 CV 盲审 | `claude-opus-5-5-medium` (`agy-experts`) | R65 无偏 Stokes 面光源控制变量与 4×2 / 4×4 拉丁超立方多抖动采样 | 数学证明控制变量无需 MIS 权重 $w_k$ 仍 100% 严格无偏，且 4×2 / 4×4 LHS 边缘分布精确均匀；**采纳 2 项防御加固**：`eval_unocc_area_cv_coeff` 增加 `out_cd_e` 有限性守卫（P2-8，配 `W9-H2`）与 `static_assert(!(TestScreen && ReturnSumCInvLp))`（P2-7）。P0-1/P0-2/P1-4/P1-5/P1-6 逐行源码证伪（`eval_batch4` 仅在成功时累加 `sum_cil`、`loop_cv` 仅 `!eligible` 启用、`PathControl` 全无符号位域、逐像素 `dd0+in0=max(0,r*inv)` 严格守恒） |
| W9-C 地板神谕盲审 | `claude-sonnet-5-5-high` (`agy-experts`) | R66 `certify_floor_table_slab`、`floor_lamp_classify` 与 `-Z` 倒角裁剪神谕 | **采纳 3 项加固（P1-1 / P1-2 / P2-2）**：抽取共享常量 `rail_outer_bevel=.009f` 统一绑定 `Rail` 裁剪、`timber_rx_z1` 与 `floor_rail_outer_top`（配 `static_assert`），并强化 `certify_floor_table_slab()` 验证 `pocket_top==rail_top` 与全部内腔非 Screen 图元包络且拒绝未知形状 |
| W9-D CPU / LPT / Ball 盲审 | `claude-sonnet-5-5-high` (`agy-experts`) | R64 `rt_amortize_tile4_state`、2D Strip LPT、寄存器驻留 `intersect_bounce_stage2`、`clears_table_cross` 与 `ba=4` | 核对全量源码确认 `inside_room_point` 与 `vclt_f32` 保证 `0×Inf=NaN` 不可达、`rt_amortize_tile4_state` 全通道有限性与 `cuts[64]` 上界安全 |
| W9-E CUDA 真实 diff 盲审 | `claude-opus-5-5-medium` (`agy-experts`) | R67 `launch_map.h` + `svgf_cuda.cuh` + `render.cu` Wave-8 齐平真实 `-U0` diff | 核验 `mrings[16]` 上界、`DirectHist` 双缓冲对称性与非原地 `next_hist_` 更新；**采纳 2 项防御加固**：增补 `static_assert(1 + int(Timber) == 2)` 与 `make_rc` 浮点坐标 `[-1e6, 1e6]` 夹紧防极端值 `float→int` UB（P2-3） |


---

## 16. Wave-10：H100 双流样本拆分、GPU 驻留 G-Buffer/StaticSafe、Warp 聚合无锁队列、双引擎真路径追踪直播流与 Topic-1 视觉抛光

### 16.1 构建与测量口径
- **NVIDIA H100 PCIe (`sm_90`)**：`i1` 登录节点编译、`i5` 实卡独占（`srun -p compute -w i5 -n1 -c16 --gres=gpu:h100:1 -t 00:02:00`，`OMP_NUM_THREADS=16`），官方 NVIDIA CUDA 12.8.93 (`nvcc -O3 -std=c++17 -arch=sm_90 --use_fast_math -Xcompiler -fopenmp`) + GCC 14.3.1。
- **Apple M5 Pro 15-core CPU（零 GPU）**：macOS `clang++ -O3 -std=c++17 -mcpu=native -Xpreprocessor -fopenmp`。
- **同口径质量评分**：`traj30`（28 帧）`f22..27` 严格对照 `ref_1024_ab/{A,B}` 无偏交叉项估算器（`NF-RMSE = sqrt(max(0, mean((C-A)*(C-B))))` 与同口径去噪底 `Flicker`）。所有新增开关（`ACG_CUDA_SAMPLE_SPLIT`、`ACG_MOTION_INTERP`）默认关闭，相对基线 `6df8f49` 5/5 逐字节 SHA-256 完全一致。

### 16.2 核心架构迭代与实卡根因归因

| 迭代阶段 | 关键改动与根因 | H100 `sm_90` 实测效果 |
|---|---|---|
| **W10-1 双流样本拆分 + 4-Phase Warp 分摊** | `render.cu` / `launch_map.h`：`ACG_CUDA_SAMPLE_SPLIT=1` 将首 Pass（`AllowPrimaryGlass=false`，剔除折射寄存器压力）与 Pass 2（`render_hot_samples<true, false>` 常规热/尾迹像素在 stream 0 + `render_hot_samples<true, true>` 纯玻璃像素在非阻塞 `stream_glass` 并发执行）拆分；`acg_tile_grid_amort` / `acg_tile_pixel_amort` 把 16×16 宏瓦片按 4-phase 双射映射到 32-lane Warp，使分摊跳过掩码在整条 Warp 内 100% 收敛 | 消除单 Pass 中 1–2 spp 静态台面与 8–16 spp 玻璃/移动球同 Warp 的长尾拖累，50–75% 静态 Warp 整条提前退休 |
| **W10-2 GPU 驻留 G-Buffer & StaticSafe + 零同步 Disocclusion** | `svgf_cuda.cuh` / `render.cu`：新增 `gpu_stamp_gbuf_kernel`（56 regs / 0 B spill，含落袋球 `c.y + r_surf <= 0` 守卫）、`gpu_build_static_safe_kernel`（21 regs / 0 B spill）与 `gpu_compute_disocclude_budget_kernel`（26 regs / 0 B spill） | Host 侧 `gbuffer_ms`（准备与异步启动）由 `1.41 ms (720p)` / `3.01 ms (1080p)` 降至 **`0.003 ms`**（静态 98.6% 球桌常驻显存，GPU 增量脏框核函数开销计入整帧 GPU 耗时）；PCIe 上传减半至 `0.09 ms (720p)` / `0.16 ms (1080p)`；消除帧间 `cudaMemcpy` 同步停顿 |
| **W10-3 寄存器压力与热叶内联 (`mb=3`)** | `scene.h` / `render.cu`：对 9 个极小热点 CUDA 叶子函数引入 `ACG_CPU_NOINLINE`（保留大型 BVH/材质函数 `ACG_NOINLINE` 避免 `ptxas` 编译爆炸），启用 `ACG_BVH=scan` 路径 `SharedPose=true`，并经 `mb=2/3/4` 实卡扫描选定 `ACG_CUDA_MIN_BLOCKS=3`（168 regs/thread，H100 理论占用率 18.75%，以更低溢出胜过 `mb=4` 的 25% 占用率） | Pass-1 `spill loads` 由 `4,916 B` 降 **−89.7%** 至 **`508 B`**（Pass-2 仅 `180–196 B`）；`nvcc` 全量编译仅 1m41s |
| **W10-4 实卡 Profile 捕获 `atomicCAS` 争用塌陷 → Warp 聚合 64-bit 无自旋队列 + CV 对冲** | 审计加固首版引入 `atomicCAS` 自旋预留导致 H100 114 SM 并发入队发生严重 L2 原子争用串行化塌陷（720p 动态帧 `9.62 → 44.27 ms`，退化 **4.60×**；1080p `18.17 → 111.06 ms`）；改用 **`device_warp_atomic_add_u64`**（每活跃 Warp 聚合为 1 次硬件 64 位 `atomicAdd`，消除 CAS 重试与 32-bit 回绕，跨界单线程将 `[base, cap)` 尾槽写 `total_spp=0` 哨兵并内联回退），并追加 0-spill `finalize_hot_samples_cv`（25 regs）在 Pass 2 末尾精确完成与 `render_pixel` 等价的负残差 CV 对冲与非负钳位（防止负 CV 碰撞 SVGF `raw_r < 0.f` 哨兵）；补齐 `svgf_cuda.cuh` `sp=4` 移动玻璃与尾迹双边对齐 | `traj30` 动态帧耗时由 `44.27 → 7.32 ms`（提速 **6.05×** / **−83.5%**）；`traj60` Fast 达 **6.94 ms (144.1 FPS)**、1080p60 破 **61.7–70.9 FPS**；Cinema HQ `NF-RMSE` 刷新至 **`0.00260`**（`Flicker = 0.00232`） |
| **W10-5 双引擎常驻 `--live-pipe` 直播流** | `render.cu` / `live_server.py` / `live.html` / `live.js`：220 B 请求 / 36 B 响应二进制协议，支持 3D 球坐标（含落袋球）、`reset_history`、零重启档位切换、严格 `stage==2 / spp<=256 / isfinite` 协议校验，以及 CUDA 构建下 `--live-pipe` 自动启用 `cuda_svgf=1` + `cuda_sample_split=1` | M5 Pro 纯 CPU（零 GPU）：540p fast **`86.6 FPS` (`11.75 ms`)**、720p bal **`49.5 FPS`**；H100 实卡（零手动 `ACG_CUDA_*`）：720p fast **`110.1 FPS` (`9.09 ms`)**、720p bal **`97.1 FPS`**、1080p fast **`53.1 FPS`** |
| **W10-6 Topic-1 选做视觉抛光** | `topic1_extras.h` / `render.cu`：无偏出射 NEE + 吞吐量加权 Hero-Channel MIS 3D 随机游走 SSS（峰值权重由 `77.56 → 2.92`，RR 截断率 `<0.5%`）、域扭曲 3 倍频 fBM 非均匀烟雾（`kInhomoSigmaMax=0.88f`）、9 号琥珀球卡通修正 + Sobel 天空边界防泄漏 + depth-0 `capture_toon_gbuf` 接线、HDR 地板地平线裁剪、连续快门运动模糊 `ACG_MOTION_INTERP=1` | 全部 7 组答辩视觉图（`01/03/05/08/09/10/11`）重新渲染并人工视觉核验通过；SSS 象牙母球与翡翠球平滑无萤火虫噪点 |

### 16.3 最终实卡基准汇总（NVIDIA H100 PCIe `sm_90` Wave-10 vs Wave-9 vs CPU）

| 档位 / 分辨率 | `traj30` (28f, p50) | `traj60` (91f, p50 / p95) | 静态球阵 | `svgf / gbuf` (ms) | `NF-RMSE` (`f22..27`) | `Flicker` | 相对原 2spp MSE | 相对 W9 H100 提速 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **CPU 初版基线 (720p 2spp)** | 110.78 ms (9.0 FPS) | — | — | 88.50 / — | `0.01255` | — | — | — |
| **H100 原基线 raw / +SVGF (720p)** | 36.54 / 37.12 ms (27.4 / 26.9 FPS) | 36.79 ms (27.2 FPS) | — | 0.62 / 1.41 | `0.02191` / `0.01253` | `0.03064` / `0.01010` | 基线 | — |
| **CPU M5 Pro 15核 Wave-9 (720p)** | 16.05–20.16 ms (49.6–62.3 FPS) | — | — | 3.35 / — | `0.00286`–`0.00330` | `0.00270`–`0.00305` | −97.7% ~ −98.3% | — |
| **H100 Wave-9 (720p 1spp / 2spp / HQ)** | 21.94 / 23.21 / 30.84 ms (45.6 / 43.1 / 32.4 FPS) | 21.10 / 22.22 / 29.63 ms (47.4 / 45.0 / 33.7 FPS) | — | 0.51 / 1.41 | `0.00305` / `0.00290` / `0.00270` | `0.00293` / `0.00286` / `0.00253` | −98.1% ~ −98.5% | `1.00×` |
| **H100 Wave-10 Fast 540p (1spp)** | — | **4.46 ms (224.2 FPS)** / p95 5.39 ms | — | **0.30 / 0.00** | — | — | — | — |
| **H100 Wave-10 Fast 720p (1spp)** | **7.32 ms (136.6 FPS)** | **6.94 ms (144.1 FPS)** / p95 7.82 ms | **6.13 ms (163.0 FPS)** | **0.51 / 0.00** | **`0.00334`** | **`0.00268`** | **−97.7%** | **3.04×**（较 CPU 初版 **16.0×**） |
| **H100 Wave-10 Balanced 720p (2spp)** | **8.54 ms (117.1 FPS)** | **8.06 ms (124.1 FPS)** / p95 9.09 ms | **6.95 ms (143.9 FPS)** | **0.51 / 0.00** | **`0.00301`** | **`0.00248`** | **−98.1%** | **2.76×**（较 CPU 初版 **13.8×**） |
| **H100 Wave-10 No-Amort 720p (2spp)** | **10.06 ms (99.4 FPS)** | — | — | **0.51 / 0.00** | **`0.00274`** | **`0.00257`** | **−98.4%** | — |
| **H100 Wave-10 Cinema HQ 720p (2spp)** | **11.44 ms (87.4 FPS)** | **10.84 ms (92.3 FPS)** / p95 11.10 ms | — | **0.51 / 0.00** | **`0.00260` (新纪录)** | **`0.00232` (新纪录)** | **−98.6%** | **2.74×**（胜 W9 4spp HQ） |
| **H100 Wave-10 Fast 1080p (1spp)** | — | **14.10 ms (70.9 FPS)** / p95 15.12 ms | — | **1.05 / 0.00** | — | — | — | — |
| **H100 Wave-10 Balanced 1080p (2spp)** | — | **16.21 ms (61.7 FPS)** / p95 17.24 ms | — | **1.04 / 0.00** | — | — | — | **2.59×**（突破 1080p60!） |
| **H100 Wave-10 Cinema HQ 1080p (2spp)** | — | **23.20 ms (43.1 FPS)** / p95 23.76 ms | — | **1.03 / 0.00** | — | — | — | **2.48×** |
| **H100 `--live-pipe` E2E（自动 CUDA）** | 720p fast **9.09 ms (110.1 FPS)** · 720p bal **10.30 ms (97.1 FPS)** · 1080p fast **18.82 ms (53.1 FPS)** | — | — | 0.51 / 0.00 | — | — | — | — |

### 16.4 Wave-10 三路独立盲审与复核 Consultation Receipt Table

| 顾问 / 代理 | 模型与池 | 职责范围 | 独立发现与实证裁决 |
|---|---|---|---|
| 本地只读代码与 CI 审计（三轮） | `task-reviewer` (`pro`, 本地只读) | 全量 diff 审查、宏编译矩阵、CLI/`--live-pipe` 边界负测、`run.slurm` 95/95 环境变量对账、加固后与 Warp 聚合增量复核 | **初轮捕获 1 P0 + 7 P1 + 4 P2**：队列越界/尾槽风险、CUDA `--live-pipe` 未自动开 `cuda_svgf`、落袋球 false halo、`reset_history` 残留、`stage`/`NaN` 未校验、`ACG_RT_GLASS_HALO=0` 玻璃路由、`sp=4` GPU 对齐、`amort_qmc_cnt` 漂移等；**二轮捕获 `svgf_cuda.cuh` `use_sp4` 编译错与负 CV `-1.f` 哨兵冲突**（用 `finalize_hot_samples_cv` 根治）；**三轮对 `device_warp_atomic_add_u64` + 64-bit 尾槽清零给出最终 PASS** |
| 外部契约与架构盲审 | `gpt-6.2-sol` (`pal-gpt`) | `launch_map.h` + `render.cu` + `svgf_cuda.cuh` CUDA 双流拆分、16-bit 编码上界与 `--live-pipe` 契约 | 独立交叉确认有界队列预留、16-bit 坐标/SPP 守卫（`<=65535`）、`amort_qmc_cnt` 计数一致与 `--live-pipe` 输入校验（全部采纳修复） |
| 内部正交数学与脚本盲审 | `claude-opus-5-5-medium` (`agy-experts`) | `topic1_extras.h`（SSS Hero-Channel MIS + exit-NEE、fBM 烟雾、卡通/HDR）与 `live_server.py` 并发/协议健壮性 | 数学验证 3D 随机游走 SSS Hero-Channel MIS 与出射 NEE MIS 严格无偏；采纳 `resp_frame_id`/尺寸校验、`_state_lock` 读保护、`proc.kill()` 兜底与 `st[]` 钳位统一（全部采纳并补齐单测） |

### 16.5 最终验证门禁实测记录
- **ASan + UBSan + `-DACG_CUDA_EMU` 全套 C++ 回归**：`clang++ -O2 -std=c++17 -mcpu=native -fsanitize=address,undefined -DACG_CUDA_EMU check_soft_intervals.cpp` — **PASS（0 错误）**，涵盖 `W10` 落袋球 Halo、SSS exit-NEE MIS、Warp 分摊双射与全部 Wave 1–9 回归。
- **0 字节基线兼容（vs `6df8f49`）**：`still.ppm`、`mb.ppm`、`seq/f00`、`seq/f15`、`seq/f27`（全 Wave-9 SVGF）— **5/5 SHA-256 逐字节完全一致**。
- **宏编译与脚本对账**：`-DACG_NO_FAST_HOTPATH`、`-DACG_NO_REFRACTION`、`-DACG_CUDA_EMU` 全部编过；`92ed6c9` 时 `test_live_physics.py` **26/26 OK** & `run.slurm` 95/95 静态 `env -u` 同步，后续工程加固（`e1aebd7`）已扩充至 **30/30 OK**（含真实 `--live-pipe` 协议验证）并升级为动态 `"${!ACG_@}"` 变量清理；`git diff --check` 0 告警。
- **H100 `sm_90` 实卡终验**：`nvcc 12.8.93` 0 错误编译，全部 13 组 `traj30`/`traj60`/`static` 档位 + 3 组自动 CUDA `--live-pipe` + 2 组异常协议负测 + 1024-spp A/B `NF-RMSE`/`Flicker` 实测通过；证据图与 JSON 归档于仓库外文档目录 `../docs/acg-group-report/oral-figures/`（`14_h100_final_benchmark.png`、`17_live_simulator_showcase.png`、`20_oral_executive_dashboard.png`、`h100_wave10_metrics.json`）。


---

## 17. 最终报告主 Checkpoint (`92ed6c9`) 完整控制变量消融实验（NVIDIA H100 `sm_90`）

### 17.1 实验口径与构建参数
- **受测二进制**：提交 `92ed6c9`（`feat/4k-static-precision`），`i1` 登录节点编译 `nvcc 12.8.93 -O3 -std=c++17 -arch=sm_90 --use_fast_math -Xcompiler -fopenmp`，`i5` NVIDIA H100 PCIe 独占运行（`OMP_NUM_THREADS=16`）。
- **主锚点（Main Checkpoint `C3_w10_main_2spp`）**：720p 2-spp Balanced 全量 Wave-10 配置（`ACG_CUDA_SVGF=1`, `ACG_CUDA_SAMPLE_SPLIT=1`, `ACG_SVGF=2`, `ds=4`, `sp=4`, `br=5`, `ba=4`, `rt_adapt=2`, `amort=5`, `aacv=2`, `utim=6`, `uflr=2`, `ucush=2`, `glass_split=3`, `stbn=1`, `bounce_stbn=1`, `rr0/rrm4`, `analytic=hybrid`, `bvh=scan`）。
- **双轨测量**：
  - 速度：`traj60`（91 帧，`--seed 42`，`ACG_TIMING_ONLY=1` 零磁盘 I/O，取 `f01..90` 中位数 `p50` 与 `p95`）与 `traj30`（28 帧 `f12..27`）。
  - 画质：`traj30` `f22..27` 严格对照 `ref_1024_ab/{A,B}` 1024-spp 独立双分真值计算无偏交叉项 `NF-RMSE`、`Flicker` 以及 `f27` 四分区（台布 / 木轨 / 地板 / 球与玻璃区）RMSE。

### 17.2 19 组完整消融实测表（渐进阶梯 `C0–C5` + 14 组留一法 `L01–L14`）

| 配置 / 消融项 | `t60` p50 (ms) | `t60` FPS | 相对 `C3` Δ耗时 | `NF-RMSE` (`f22..27`) | 相对 `C3` ΔRMSE / ΔMSE | `Flicker` | `f27` 四分区 RMSE (`×1e-3`: Felt / Timb / Flr / Ball) | 核心归因结论 |
|---|---:|---:|---:|---:|---:|---:|---|---|
| `C0_raw_2spp` | 29.21 | 34.2 | +258.4% | `0.02186` | +627.0% / +5185% | `0.01095` | `16.13 / 26.35 / 20.54 / 27.11` | 原基线无降噪（已含 `92ed6c9` 内联优化） |
| `C1_def_svgf_2spp` | 29.89 | 33.5 | +266.6% | `0.01795` | +496.9% / +3463% | `0.01005` | `13.74 / 20.90 / 15.46 / 22.14` | 仅开默认 GPU-SVGF，缺乏降方差前端 |
| **`C3_w10_main_2spp`** | **8.15** | **122.7** | **0.0%（基准）** | **`0.00301`** | **0.0% / 0.0%（基准）** | **`0.00248`** | **`1.86 / 2.85 / 2.71 / 4.98`** | **主 Checkpoint（较 Raw 降 MSE −98.1%）** |
| `C4_w10_fast_1spp` | 7.03 | 142.2 | −13.7% | `0.00334` | +10.9% / +23.0% | `0.00268` | `2.34 / 3.03 / 2.71 / 5.39` | 极限吞吐档（142.2 FPS，较初版 CPU 16×） |
| `C5_w10_hq_2spp` | 10.93 | 91.5 | +34.0% | **`0.00260`** | **−13.4% / −25.1%** | **`0.00232`** | **`1.44 / 2.41 / 2.45 / 4.38`** | 极限画质档（较 Raw 降 MSE **−98.6%**） |
| `L01_no_sample_split` | 13.57 | 73.7 | **+66.5%** | `0.00301` | **−0.005% / −0.01%** | `0.00248` | `1.86 / 2.85 / 2.71 / 4.98` | **Wave-10 双流拆分+Warp 聚合队列统计等价提速 +66.5%** |
| `L02_no_amortize` | 9.78 | 102.3 | +20.0% | `0.00274` | −9.0% / −17.2% | `0.00257` | `1.44 / 2.42 / 2.45 / 4.94` | 4-Phase Warp 分摊：以少量静态误差换 +20% 速度 |
| `L03_no_rt_adaptive` | 14.24 | 70.2 | **+74.7%** | `0.00437` | **+45.5% / +111.6%** | `0.00539` | `1.33 / 2.12 / 2.00 / 9.50` | **双赢头号功臣**：兼顾 +74.7% 提速与球区保护 |
| `L04_sah_bvh` | **7.88** | **127.0** | **−3.4%** | `0.00301` | **+0.0% / +0.0%** | `0.00248` | `1.86 / 2.85 / 2.71 / 4.98` | **新发现**：自适应 SAH BVH 在满速 W10 上再提速 3.4% |
| `L05_no_analytic_penumbra` | 8.39 | 119.2 | +2.9% | `0.00334` | +11.2% / +23.7% | `0.00317` | `1.71 / 2.84 / 2.71 / 6.53` | 双赢模块：同时提速 2.9% 并压低球周半影与闪烁 |
| `L06_no_selective_rr` | 11.80 | 84.7 | **+44.8%** | `0.00279` | −7.3% / −14.0% | `0.00239` | `1.82 / 2.52 / 1.92 / 4.80` | Cauchy-Schwarz 选择性 RR 显著压缩长路径开销 |
| `L07_no_direct_split` | 7.66 | 130.6 | −6.1% | `0.00461` | **+53.3% / +134.9%** | `0.00317` | `3.80 / 4.09 / 3.35 / 7.33` | 仅增 0.22 ms SVGF 即砍掉全图 57% MSE（台布减半） |
| `L08_no_glass_split` | 7.69 | 130.0 | −5.6% | `0.00433` | **+43.9% / +107.0%** | **`0.00499`** | `1.86 / 2.85 / 2.73 / 8.41` | 仅 0.46 ms 消除球区 +185% MSE 与 **+101% 闪烁** |
| `L09_no_oracles` | 7.99 | 125.2 | −2.0% | `0.00482` | **+60.3% / +157.1%** | `0.00270` | `2.06 / 7.02 / 3.26 / 5.12` | 仅 0.16 ms 消除木轨 **+506% MSE**（`2.85→7.02`） |
| `L10_no_area_cv` | 8.04 | 124.4 | −1.4% | `0.00342` | **+13.7% / +29.3%** | `0.00263` | `2.66 / 3.02 / 2.71 / 5.35` | 仅 0.11 ms 消除台布 **+104% MSE**（`1.86→2.66`） |
| `L11_no_stbn` | 7.97 | 125.5 | −2.2% | `0.00345` | **+14.8% / +31.8%** | `0.00252` | `2.27 / 3.64 / 3.11 / 5.21` | 蓝噪声将低采样误差推向 SVGF 阻带，三静态区普降 |
| `L12_no_sp4` | 8.10 | 123.5 | −0.7% | `0.00321` | +6.8% / +14.2% | `0.00287` | `1.86 / 2.92 / 2.71 / 5.61` | 仅 0.05 ms 稳定移动玻璃光晕并降闪烁 15.7% |
| `L13_no_ball_reproj` | 8.12 | 123.2 | −0.4% | `0.00322` | +6.9% / +14.4% | `0.00296` | `1.86 / 2.85 / 2.71 / 5.51` | 仅 0.03 ms 压低移动球闪烁 19.4% |
| `L14_no_svgf` | 14.30 | 69.9 | **+75.4%** | `0.01638` | **+444.9% / +2869%** | `0.02293` | `11.55 / 17.68 / 25.98 / 17.80` | 关 SVGF 连带拆除依赖 `prev_hist` 的整套时域骨架（RT-adaptive + 分摊） |

- **证据归档（仓库外文档目录 `../docs/acg-group-report/`）**：完整 JSON `oral-figures/final_ckpt_ablation_metrics.json`、双联消融柱状图 `oral-figures/21_final_ckpt_ablation_overview.png`、8 组 10× 误差放大图 `oral-figures/22_final_ckpt_loo_visual_crops.png`，以及基于官方 Claude `pptx` skill (`pptxgenjs` + `apply_theme.js` + `validate.py`) 生成的 13 页结构化展示 PPT `oral-slides/ACG2026_最终报告主Ckpt消融与成果展示.pptx`（附同版 PDF）。
