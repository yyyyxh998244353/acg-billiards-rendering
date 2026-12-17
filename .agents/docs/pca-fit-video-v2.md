# 开球视频逐格 PCA 基训练与拟合（v2）

- 日期：2026-12-17
- 分支 / HEAD：`feat/4k-static-precision` / `e1aebd7`
- 产物目录：`outputs/pca-fit-video-v2/`（`outputs/` 已由 `.gitignore` 忽略，未提交）
- 结论：按 640×360 的 20×20 台布格子逐格重训 PCA 基（308 格、4800 个主面光点光源、RGB 联合 1200 维、保存前 200 个特征向量），并拟合 46 帧开球视频，生成 k=20/50/100/200 四个动画 WebP。四个视频均为 46 帧、640×360、30 FPS。

## 1. 构建

CPU 渲染器与基采样器均使用 MSVC 2026（`vcvars64.bat`）构建，工作副本放在被忽略的 `outputs/_msvc_src/`，未改动仓库跟踪的源码：

```text
cl /nologo /O2 /std:c++17 /EHsc /utf-8 /TP /I outputs\_msvc_src ^
   outputs\_msvc_src\render.cu /Fe:outputs\_msvc_src\render_live.exe

cl /nologo /O2 /std:c++17 /EHsc /utf-8 /TP /I outputs\_msvc_src ^
   outputs\pca-fit-video-v2\scripts\pca_tiles.cpp /Fe:outputs\_msvc_src\pca_tiles.exe
```

- 未启用 OpenMP：MSVC `/openmp`（含 `/openmp:llvm`）不能解析源码中的 GCC 风格 `#pragma omp declare reduction` 与 lambda 内 reduction 捕获，最终使用默认 CPU 串行路径；基采样的并行由 8 个独立进程完成。
- MSVC 兼容补丁（不改变算法语义）：
  - `scene.h`：`box_overlaps_rect` 内未捕获局部 `constexpr pad`，改为字面量 `0.0005f`；
  - `far_rail_filter.h`：`close` 内未捕获 `constexpr edge`，改为 `12`；
  - `render.cu`：`encode` 内未捕获 `constexpr area`，改为 `(2*Radius+1)*(2*Radius+1)`。
- 运行环境：DSH Python 3.12.14、numpy 2.3.5、Pillow 12.3.0；无 ffmpeg。
- 构建日志：`outputs/_msvc_src/build-render.log`、`build-pca-tiles.log`。

## 2. 源视频（测量条件）

```text
python physics.py outputs/pca-fit-video-v2/source/snapshots --seed 42 --fps 30 --frames 0 ... 45
outputs\_msvc_src\render_live.exe 2 640 360 4 --sequence 0 outputs\pca-fit-video-v2\source\frames.txt
```

- 物理：`--seed 42`、30 FPS、帧 0..45（46 帧）。
- 渲染：stage 2、640×360、4 spp、序列模式；确定性 base seed = `1675113877`（`0x63d83595`），未设置任何 `ACG_*` 环境变量。
- 实测渲染耗时 311.6 s（46 帧，平均 6.77 s/帧）；Pillow 编码 `replay.webp` 耗时 1.90 s。
- 源 WebP：46 帧、640×360、ANMF 时长和 1533 ms、33/34 ms、`loop=0`、`quality=85`。
- 源 PPM 帧与快照均保留在 `source/`。

## 3. 基训练

- 格子：640×360 下 20×20 非重叠网格，仅整块位于
  `|x| ≤ 1.26`、`|z| ≤ 0.625` 且不在六个半径 0.100 m 袋口圆内；共 **308 格**。
- 每个格子单独训练：
  - 主面光矩形 `x∈[-0.79,0.79]`、`z∈[-0.82,-0.22]`、`y=1.37` 上 80×60 = 4800 个均匀点光源（含端点）。
  - 调用项目自身的 `material(Felt, stage 2, footprint=pitch)`、`prepare_brdf_view`、
    `direct_sample(..., area=false, cached=1.0f, compete=false)`；`cached=1` 表示跳过可见性，无球、无遮挡、无间接光。
  - 贡献再乘 `emission * wi.y * light_area`，`emission=(6.7,6.1,5.3)`、`light_area=0.948 m²`；`pitch=0.0048125 m/px`。
  - 特征：RGB 联合 1200 维；均值 + 前 200 个特征向量（float32 保存）。
- 耗时：采样 wall 57.12 s；PCA wall 442.66 s；合计 **499.78 s = 8.33 min**（8 进程并行，接近“约 10 分钟”的预算，未人为拉长）。
- 谱统计（308 格）：数值秩（`λ>1e-6·λ_max`）最小 3、中位 4、最大 5；第一特征向量方差占比 98.40%–99.98%（中位 99.89%）；前 20/50/100/200 个特征向量解释方差均 >99.9999999999%；自重建相对 L2 中位数约 `3.9e-7`–`2.4e-7`。
- 基均值自检（仅主面光，第 0 帧 290 个干净格）：均值图显示 sRGB 与源帧逐格相对 L2 中位 **3.69%**、范围 1.10%–8.08%；差异来自补光点光与间接光，边缘格子更高。
- 4800×400×3 的临时样本约 7.1 GB，训练后已删除；最终 308 个 `.npz` 基文件约 298 MB。

## 4. 拟合与结果

- 源帧从 `source/replay.webp` 解码；按 `source/snapshots/frame_XXXXXX.txt` 逐帧计算干净掩码：台布几何、排除六个袋口、球体圆盘、主面光阴影并集、补光点光阴影。
- 只替换整块都干净的 20×20 格子；每格在显示 sRGB → 线性 `L=t/(1-t)` 上做
  `x̂ = μ + V_k V_kᵀ(x−μ)`，再 `x̂/(1+x̂)` → sRGB → 8 位写回。
- 46 帧中平均干净像素 57.02%（56.87%–57.50%），平均完整干净格 274.52/576（265–292）。
- 拟合耗时 65.26 s，四个 WebP 编码合计 12.49 s，合计 77.75 s。

### 误差（干净像素、显示 sRGB、编码前 8 位帧）

| k | 平均每帧 relL2 | 平均每帧 RMSE (/255) | 合并 relL2 | 合并 RMSE (/255) | 文件 |
|---:|---:|---:|---:|---:|---|
| 20 | 2.795% | 1.900 | 2.796% | 1.900 | `fit-video-k020.webp` |
| 50 | 2.714% | 1.845 | 2.715% | 1.845 | `fit-video-k050.webp` |
| 100 | 2.580% | 1.754 | 2.582% | 1.754 | `fit-video-k100.webp` |
| 200 | 2.280% | 1.549 | 2.281% | 1.550 | `fit-video-k200.webp` |

逐帧数据见 `outputs/pca-fit-video-v2/fit_per_frame.csv`。

### 与验收建议的偏差

验收建议为干净区 relL2 约 1–2% 或更低量级；实际为 2.28%–2.80%，略高于该区间但同为百分数 2% 量级。原因是任务约定基只由主面光直接光训练，而源视频是完整渲染（主面光 + 补光点光 + 间接光）；新项目的渲染/材质与旧项目 640 回放不同，这一模型残差更大。k=200 比 k=20 略低，来自 1200 维协方差中数值上近零的额外方向；训练秩仍只有 3–5。未通过加入补光、改变公式或跳过干净像素来修饰数字。四个 k 的局部视觉对比几乎无差别（`frame20-crops.png`），未改到球/阴影/木轨区域（`mask-frame20.png`）。

## 5. 验证范围

- 5 个 WebP（源 + 4 个 k）：46 帧、640×360；Pillow 解码帧数与 ANMF 块数均为 46；ANMF 时长和均为 1533 ms；`loop=0`。
- 源 PPM 依次为 46 帧；源物理元数据 seed=42、fps=30、frames 0..45；渲染 CSV 为 frame 0..45、4 spp。
- 旧项目 `../outputs/`（相对新项目）共 256 个文件，最新修改时间为 2026-12-17 11:24:39，早于本次工作开始（11:39）；本次工作后修改时间晚于 11:39 的文件数为 0。旧目录中的 `pca-fit`、`pca-fit-video`、`pca-light`、`replay-640` 均未写入。
- 新项目工作区开始时没有 `outputs/`，因此没有覆盖既有输出；仓库原有跟踪文件未改动，原先未跟踪的 `a.txt` 保持原样。
- 校验产物：`outputs/pca-fit-video-v2/verify.json`（含 5 个 WebP 的 SHA-256、帧数、尺寸、ANMF 时长和，以及旧项目输出时间戳检查）。源 WebP 的 SHA-256 为 `71c18d72395cd98555d91d9f6b4138fb7e3788f3969d40716ae99c4812dcc04f`。
- 未验证范围：未对 GPU/CUDA 路径、SVGF、其他分辨率或旧 1080p 基做任何新的验证；未测试浏览器播放器兼容性，只验证 WebP 容器与 Pillow 解码。

## 6. 复现入口

脚本位于 `outputs/pca-fit-video-v2/scripts/`：

- `pca_tiles.cpp`：逐格点光源直接光采样（调用项目 `scene.h`）；
- `train_pca.py`：生成格子清单、并行采样、逐格 PCA 与基摘要；
- `fit_video.py`：逐帧掩码、k=20/50/100/200 投影、WebP 编码与误差统计；
- `encode_source.py`：源 PPM → `replay.webp`；
- `verify_outputs.py`：WebP 帧数/尺寸/ANMF 时长校验与哈希记录。

完整设置、耗时、误差表与文件清单见 `outputs/pca-fit-video-v2/README.md`。
