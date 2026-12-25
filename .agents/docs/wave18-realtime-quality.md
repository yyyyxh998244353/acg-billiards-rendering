# Wave-18：实时画质优先（Real-Time Visual Quality First）工程与消融报告

## 1. 目标与核心结论

针对 S2 PBR Final 最终场景（4 颗物理玻璃球 + 4 根实体圆柱 LED 边灯 + 平面焦散光子图 + GPU 常驻 SVGF + 在线局部光源 PCA + SAH BVH + POSIX SHM 零拷贝管线）实时路径追踪画质偏糊、颗粒感与亮斑明显的问题，Wave-18 以 **H100 720p `>= 30 FPS` 实时交互预算** 为硬约束，对实时采样预算、火蝇抑制、直接光照双边滤波与预设配置进行了系统性诊断与升级。

核心实测结果（NVIDIA H100 80GB SXM5，`1280×720` S2 PBR Final，开球第 60 帧对照 256-spp + 1M 焦散无偏物理 GT）：

| 方案 / 预设 | 帧时中位 (ms) | 帧率 (FPS) | 全图 PSNR (dB) | Felt RMSE (blobs) | Rail RMSE (LED-Rail) | Floor RMSE | Opaque Ball RMSE | Glass Core / Halo RMSE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 旧实时默认（`live_server` 旧 `balanced`, scan, PCA off） | 23.71 | 42.2 | 37.313 | 0.01298 (1566) | 0.01222 (0.01824) | 0.01144 | 0.05007 | 0.06510 / 0.02880 |
| Wave-17 `balanced`（SAH + PCA） | 20.56 | 48.6 | 37.632 | 0.01206 (1527) | 0.01222 (0.01824) | 0.01144 | 0.05007 | 0.06510 / 0.02880 |
| Wave-18 算法单独生效（旧 `balanced` 环境） | 20.90 | 47.9 | 38.002 (`+0.370`) | 0.01167 (1392) | 0.01223 (0.01827) | 0.01144 | 0.03602 (`-28.1%`) | 0.06507 / 0.02687 |
| **Wave-18 `balanced`（终版，240 帧开球序列中位）** | **31.50** | **31.7** | **39.498 (`+2.185`)** | **0.00950 (983)** | **0.01010 (0.01426)** | **0.01080** | **0.03507 (`-30.0%`)** | **0.06021 / 0.02600** |
| Wave-18 `fast`（1 spp, `rta=2`, `am=5`） | 19.26 | 51.9 | 37.275 | 0.01276 (1862) | 0.01373 (0.02327) | 0.01083 | 0.03722 | 0.06402 / 0.02753 |
| Wave-18 `hq`（3 spp, `rta=3`, `am=1`, `1M` 焦散） | 51.67 | 19.4 | **39.968 (`+2.655`)** | **0.00883 (796)** | **0.00956 (0.01267)** | 0.01082 | **0.03464** | **0.05845 / 0.02784** |
| 32-spp SVGF 偏置下界参考（非实时） | — | — | 40.837 | 0.00751 | 0.00805 | 0.01035 | 0.04101 | 0.06098 / 0.02574 |

注：`FINAL_S2_720p_balanced` 在开球高速散开阶段（帧 5–64，尾流覆盖面积峰值）中位帧时为 `33.90 ms (29.5 FPS)`，在完整 8 秒 240 帧开球滚停序列（帧 5–239）中位帧时为 **`31.50 ms (31.7 FPS)`**，相比旧实时默认将全图 PSNR 提升 **`+2.185 dB`**，Felt 噪点斑块减少 **`-37.2%`**（`1566 -> 983`），不透明/金属球 RMSE 下降 **`-30.0%`**，LED 邻近木框与库边 RMSE 下降 **`-21.8%`**，玻璃球晕 RMSE（`0.02600`）已逼近 32-spp SVGF 下界（`0.02574`）。

---

## 2. 根因诊断与四项核心改动

通过 Probe #1 对 256-spp 无偏 GT 与 32-spp SVGF 下界的逐区域误差热图与 4× 放大切片分析，定位了实时画面难看的四个具体根因并逐一修复：

1. **修复 `edge_wake_strat = 3u` 非水平面 MIS 方差爆炸 + 新增质量优先模式 `ACG_RT_ADAPTIVE=3`**（`svgf_cuda.cuh`、`render.cu`）
   - **根因**：旧版在 `ACG_PBR_FINAL=1` 下对非尾流像素（含所有不透明球体、垂直库边布 `CushionCloth`、倒角木框）一律启用仅按位置定权的 1-of-4 LED MIS（`edge_wake_strat = 3u`）。当最近 LED 位于表面法线背面（`ny <= 0.99`）时，`1/pmf` 引起 10–30× 方差爆炸，同时 `rta=2` 将库边与木框强行压到 `1 spp`，造成四条库边出现刺眼的橙色高频噪声带与球面斑驳。
   - **改动**：
     - 将 `allow_1of4_pbr`（`edge_wake_strat = 3u`）在 `rt_adaptive <= 2` 下严格限制到平面朝上静态表面（`mid == 0 || (mid > 0 && mid < 100 && !gb.is_glass && gb.ny > 0.99f)`），并同时覆盖顶灯单侧尾流分支（`edge_wmask & 0x10 && wm == 0`），彻底杜绝非平面或 `rta=3` 泄漏 `strat=3u`。
     - 新增 `ACG_RT_ADAPTIVE=3`：深度 0 全局保持可见地平线裁剪 LED 全采样（`edge_wake_strat = 0u`，阴影尾流仍保留 `2u` 4× 分层）；Felt、Timber、CushionCloth 维持完整 `base_spp`，仅将暗部桌底地板（`Floor`，占屏 30%）保持 `1 spp`。
2. **修复 `direct_split_mode=5` 被钳死为 4 的死代码 + Felt 专属 3×3 邻域与历史支撑间接光火蝇抑制**（`svgf_cuda.cuh`、`svgf.h`）
   - **根因**：`CudaSvgfState`、`EmuSvgfState`、`gpu_svgf_temporal_pixel` 与 CPU `svgf.h` 均存在 `direct_split_mode >= 4 ? 4 : ...` 钳制，导致模式 5 实际未激活；且若在 Pass-1 使用全局固定 `0.85` 截断，会削暗深色 Floor/Timber 的俄罗斯轮盘（RR `1/q`）合法高权存活样本（引入 Floor 偏置 `0.0114 -> 0.0225`）。
   - **改动**：解除 `>= 5` 钳制；改为 Pass-2 仅针对台泥（`mid == 0`）的快速路径 3×3 同材质邻域次大值（`nn >= 4 ? t2 : t1`）与时域历史亮度的联合支撑上限 `ff_cap = max(3.5 * max(spatial_ref, hist_lum) + 0.15, 0.35)`（仅对峰值 `> 0.35` 触发，留足台泥 RR 存活 `1/0.45 = 2.22×` 余量），并实现 CPU 标量 / NEON / CUDA-Emu / CUDA **0-LSB 严格对齐**；同时将解调阶段非有限值清洗（`!isfinite -> 0`）改为无条件执行。
3. **`static_penumbra_mode >= 4` 尺度不变 3×3 新鲜 `DirectHist` 联合双边滤波**（`svgf_cuda.cuh`、`svgf.h`）
   - **根因**：旧版 5-tap 固定 `sigma = 0.08` 阈值在 4 根高亮 LED 邻近台泥、平面木框与库边（亮度 `~1.0–3.0`）上过窄，邻域权重近乎归零，无法平滑新鲜/尾流 `DirectHist` 颗粒。
   - **改动**：在 `use_wake_taper = (sp >= 4 && has_prev)` 下升级为 9-tap 3×3 尺度不变双边滤波 `sigma = max(0.08, 0.13 * max(0, cl))`（十字权重 `0.20 / 0.08`，对角半权），覆盖 Felt（`mid == 0`）、CushionCloth（`mid == 12`）与平面木框（`mid == 2 && ny > 0.99`，邻域同样校验 `ny > 0.99` 防倒角渗色，并修复 NEON 4-lane 外门禁仅查 lane 0 的边界漏洞）。第 0 帧因 `has_prev == false` 保持与 `sp=3` 逐位一致。
4. **Pass-1 `split_thresh` 与实时预设/启动器升级**（`render.cu`、`live_server.py`、`scripts/run_live_pt.sh`）
   - 将 `render.cu` 的 `split_thresh` 从 `(spp <= 1) ? 1 : 2` 升级为 `std::min(spp, 4)`，使 `hq`（3 spp）静态像素在 Pass-1 寄存器内连贯追踪，避免全屏像素溢入 Pass-2 原子 `hot_samples` 队列（节省 `~10–15 ms`）。
   - `live_server.py`：`PT_COMMON_ENV` 升级为 `k=5 / sb=2 / L=3 / rta=3 / rr=6 / gs=3 / caustics=524288 / static_ball=6`；`PT_PRESETS` 形成单调质量阶梯（`fast`: `1 spp, rta=2, g8/b6, am=5, 256K`；`balanced`: `2 spp, rta=3, g20/b12, am=3, 512K`；`hq`: `3 spp, rta=3, g24/b16, stat=8, wake=6, am=1, 1M`），且 `balanced` 与 `PT_COMMON_ENV` 零键冲突。
   - `scripts/run_live_pt.sh`：新增 `--pca on|off` 选项与全量选项缺参 `exit 2` 校验；`h100` 目标默认开启 `--bvh sah --pca on`（`mac` 保持 `--bvh scan --pca off`），一行命令即得完整 Wave-18 H100 实时栈。

---

## 3. H100 完整消融与多场景/分辨率实测

### 3.1 Leave-One-Out 单因素消融（v2 同基准 65 帧协议，S2 720p vs 256-spp GT）

| 配置 | 帧时中位 (ms) | FPS | PSNR (dB) | ΔPSNR vs Full | 关键变化说明 |
| --- | ---: | ---: | ---: | ---: | --- |
| Full Reference（`V2_05`: `rta=3, ds=5, sp=4, k=5/sb=2/L=3, am=1, g20/b12, PCA=1`） | 32.56 | 30.7 | 39.389 | — | 全栈基线 |
| `V2_07`（Wave-18 `balanced` 参数: `am=3, g20/b12`） | 30.36 | 32.9 | 39.393 | `+0.004` | `am=3` 省 `2.20 ms` 且 PSNR 无损 |
| `V2_LOO_RTA2`（去掉 `rta=3`，退回 `rta=2`） | 25.99 | 38.5 | 38.177 | **`-1.212`** | 仅退回 `rta=2` 即损失 `1.21 dB`（最大单点画质贡献） |
| `V2_LOO_DS4_NoFFClamp`（去掉 `ds=5` Felt 3×3 火蝇抑制） | 32.62 | 30.7 | 39.302 | **`-0.087`** | 0.00 ms 成本换 `+0.087 dB` 且 Felt blobs 降 46 |
| `V2_LOO_NoPCA`（关闭在线局部光源 PCA） | 37.19 | 26.9 | 39.505 | `+0.116` | 开 PCA 节省 **`-4.63 ms`**（保住 `>30 FPS` 的关键加速支柱） |
| P1 顶灯尾流修复叠加（终版 `FINAL_S2_720p_balanced_240f`） | 31.50 | 31.7 | **39.498** | **`+0.105`** | 修复 `svgf_cuda.cuh:1915` 后 PSNR 再升 `+0.105 dB`，Glass Halo 降至 `0.02600` |

### 3.2 三场景与 1080p 终版实测（H100 `balanced` + SAH + PCA + SHM）

| 场景 / 分辨率 | 构建宏 | 帧时中位 (ms) | p95 (ms) | FPS | GPU 帧时 (ms) |
| --- | --- | ---: | ---: | ---: | ---: |
| S1 Canonical 720p (`1280×720`) | `-DACG_SCENE_LHF=0` | 12.86 | 13.28 | **77.8** | 12.81 |
| S2 PBR Final 720p (`1280×720`, 240 帧开球) | `-DACG_SCENE_LHF=1 -DACG_PBR_FINAL=1` | 31.50 | 36.84 | **31.7** | 31.44 |
| S3 Neon/Core 720p (`1280×720`) | `-DACG_SCENE_LHF=1 -DACG_EDGE_LIGHT_GAIN=2.5f -DACG_GLASS_CORE_LIGHT=1` | 34.45 | 38.04 | **29.0** | 34.39 |
| S2 PBR Final 1080p (`1920×1080`) | `-DACG_SCENE_LHF=1 -DACG_PBR_FINAL=1` | 70.18 | 76.18 | **14.2** | 70.11 |

---

## 4. `ptxas` 寄存器与溢出预算门禁（`51/51 [OK]`）

编译选项：`nvcc -O3 -std=c++17 -arch=sm_90 --use_fast_math -Xcompiler -fopenmp -Xptxas -v -DACG_CUDA_MIN_BLOCKS=2 -DACG_CUDA_FAST_MATH=1`

| 场景 | Pass1 (`cap 64/80`) | Pass1_PCA (`cap 64/80`) | P2_Glass (`cap 48/64`) | P2_Hot (`cap 8/8`) | PcaFb (`cap 80/80`) | 全部 17 内核状态 |
| --- | --- | --- | --- | --- | --- | --- |
| **S1** | `255r, 1040B, 12/16` | `255r, 1040B, 4/4` | `255r, 1072B, 18/20` | `254r, 1024B, 0/0` | `255r, 1072B, 48/48` | **17/17 [OK]** |
| **S2** | `255r, 1088B, 12/28` | `255r, 1088B, 12/28` | `255r, 1136B, 26/28` | `254r, 1072B, 0/0` | `255r, 1104B, 24/24` | **17/17 [OK]** |
| **S3** | `255r, 1088B, 12/28` | `255r, 1088B, 12/28` | `255r, 1136B, 26/28` | `254r, 1072B, 0/0` | `255r, 1104B, 24/24` | **17/17 [OK]** |

全部 51 项（S1/S2/S3 × 17 内核）由 `scripts/check_ptxas_budget.py` 校验 `51/51 [OK]`，`P2_Hot` 维持 `0/0` 零溢出，`P2_Glass` 相比 Wave-17 的 `48/64` 更优（`26/28`）。

---

## 5. 验证矩阵与三 AI 盲审回执

### 5.1 本地与 H100 全量验证记录

- **H100 51/51 `ptxas` 预算门禁**：S1/S2/S3 并行编译通过，`scripts/check_ptxas_budget.py` 输出 `51/51 [OK]`。
- **H100 真机 Python 联调**：`ACG_LIVE_PT_BIN=.../render_s2 python3 -W error -m unittest -v test_live_physics.py` — **`50/50 OK`（0 skipped）**，实测覆盖 SHM 零拷贝、实时降噪开关以及 `balanced -> hq -> fast` 预设切换。
- **本地 9 组 `-Wall -Wextra` 编测矩阵 + `ASan/UBSan`**：
  - `S1_EMU` / `S1_CPU` / `S2_EMU` / `S2_CPU` / `S3_EMU` / `S3_CPU` / `S2_ASAN` 全部通过（含 `W18-1..W18-3`、`W17-1..W17-4`、`W16-1..W16-9`、0-LSB CPU vs CUDA-Emu 对齐及 NEON lane-0 倒角边界回归）。
  - `RENDER_S1_CPU`、`RENDER_S2_CPU`（`-O2 -std=c++17 -Wall -Wextra`）编译通过，新增代码零告警。
  - `bash -n scripts/run_live_pt.sh` 与本地 `python3 -W error -m unittest -v test_live_physics.py`（49 pass + 1 skip `ACG_LIVE_PT_BIN`）通过。
  - `git diff --check` 零空白错误，无 `DEBUG-` 残留。

### 5.2 Consultation Receipt Table（三 AI 交叉审阅回执）

| 视角 | 实际通道 / 模型与档位 | 审阅包 | 关键发现与处置 | 状态 |
| --- | --- | --- | --- | --- |
| **GPT（防御/边界）** | MCP `pal-gpt` / `gpt-6.3-astra` (`thinking_mode: "max"`) | 冻结 `cuda_svgf.diff`（66.9 KB）+ `live_scripts.diff` & 完整上下文 | CUDA 侧 0 P0，指出 `edge_wake_strat` 尾流分支顺序，顺藤定位 **`svgf_cuda.cuh:1915` 顶灯单侧尾流泄漏 `strat=3u` 真实 P1 Bug** 并修复；Python/Shell 侧 **0 P0/P1**，修复 `scripts/run_live_pt.sh` 缺参 `shift 2`（exit 2 保护）并补单测。 | Completed |
| **Claude（设计/减法）** | MCP `agy-experts` / `claude-opus-5-5-high` | 完整生产 `prod_only.diff` | 独立复核确认 **`svgf_cuda.cuh:1915` P1 泄漏**，并触发对 `svgf.h` NEON 4-lane Timber `ny > 0.99` 外门禁、非有限清洗、`low_var` 简化及全部 `[C]` 项（`--pt-pca`/`--bvh` 优先级、`caustics` 走 `additive_rgb`、amortized 邻域读 `prev_hist`）逐条核实与修复。 | Completed |
| **Gemini（独立裁决与唯一写者）** | 主会话 `gemini-4-neon` | 全仓 + H100 实测与视觉热图 | 发现并修复 `svgf.h` NEON 4-lane lane-0 截断漏洞与 `eval_irrad_4` 非有限清洗；剔除仅对 `mid==0` 以外表面的火蝇截断偏置；完成全量重验与交付。 | Completed |

注：`pal-ds` 按全局规则处于停用状态，未调用。
