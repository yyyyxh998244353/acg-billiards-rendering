# 开球视频 v3：台布背景提亮与自发光母球

- 日期：2026-12-17
- 分支：`feat/4k-static-precision`（基于 v2 报告提交 `2cfa184`）
- 产物目录：`outputs/pca-fit-video-v3-bright-glow/`（`outputs/` 被 `.gitignore` 忽略，未提交）
- 结论：按原 640×360、46 帧、30 FPS、seed 42 的流水线重新渲染源视频、重新训练逐格 PCA 基并生成 k=20/50/100/200 四个拟合视频；台布提亮 2.0×，母球加入自发光和暖白 bloom。v2 目录保留不动。

## 1. 构建与改动

CPU 渲染器与基采样器继续使用 MSVC 2026：

```text
cl /nologo /O2 /std:c++17 /EHsc /utf-8 /TP /I outputs\_msvc_src_v3 ^
   outputs\_msvc_src_v3\render.cu /Fe:outputs\_msvc_src_v3\render_live_v3.exe

cl /nologo /O2 /std:c++17 /EHsc /utf-8 /TP /I outputs\_msvc_src_v3 ^
   outputs\pca-fit-video-v2\scripts\pca_tiles.cpp /Fe:outputs\_msvc_src_v3\pca_tiles_v3.exe
```

- 未启用 OpenMP（原因同 v2：MSVC `/openmp` 不能解析仓库里的 GCC 风格 OpenMP 指令）；CPU 串行路径。
- 沿用 v2 的 MSVC 兼容补丁（`scene.h` 的 `pad`、`far_rail_filter.h` 的 `edge`、`render.cu` 的 `area`），源码只在被忽略的 `outputs/_msvc_src_v3/` 副本中修改。
- 新增外观改动：
  - **台布提亮**：`scene.h` 定义 `felt_background_gain=2.0f`，对 Felt 的漫反射基色与 f0 同步 ×2；只影响台布，不改球、木轨、球袋和光源。快路径中原写死的 Felt 材质常量也同步乘该 gain。
  - **母球自发光**：`Material` 增加 `emission` 字段；`material_ball()` 对 `num==0` 设置 `emission = enamel(0,n,base) * 6.0`（保留母球红点）；主射线命中时把 emission 加到像素 radiance。没有把母球作为 NEE 光源照到台布，也没有把 emission 加入二次弹射路径，以避免台布出现随母球移动的动态光、破坏干净台布假设。
  - **母球 bloom**：`scripts/apply_cue_glow.py` 在源帧上以可见母球亮像素为种子，在场景线性辐亮度中加高斯光晕（sigma=7 px、strength=2.5、颜色 1.0/0.93/0.78），再反演/应用显示变换。参数记录在 `source/glow.json`。
- 源渲染 spp 从 v2 的 4 提高到 **8**：台布 ×2 后 4 spp 的镜面 speckle 更明显，8 spp 在可接受时间内显著降低噪声；v3 的源、基、拟合全部使用同一 8 spp 源。

## 2. 测量条件

- 物理：`--seed 42`、30 FPS、帧 0..45，快照与 v2 相同的确定性布局。
- 渲染：stage 2、640×360、**8 spp**、序列模式；渲染器 base seed 为 `1675113877`，未设置 `ACG_*` 环境变量。
- 源 base 帧渲染 456.92 s（46 帧，平均 9.75 s/帧）；加 bloom 后编码源 WebP 1.46 s。
- 源 WebP：46 帧、640×360、ANMF 时长和 1533 ms、`loop=0`、`quality=85`。
- 基训练：308 个 20×20 台布格；主面光 80×60=4800 点光源；每格用项目 `material(Felt, stage 2)` + `prepare_brdf_view` + `direct_sample(..., area=false, cached=1.0f, compete=false)`，贡献再乘 `emission*wi.y*light_area`；RGB 联合 1200 维，保存均值与前 200 个特征向量。
- 基训练时间：采样 wall 47.83 s；PCA wall 398.65 s；合计 446.47 s = 7.44 min（8 进程采样、单进程串行 PCA）。
- 拟合：干净掩码中额外排除了母球周围半径 0.16 m 的 bloom 区；只替换整块干净的格子；线性反色调映射后逐格投影 `μ+V_kV_kᵀ(x−μ)`，再色调映射回 sRGB、量化 8 位；源帧从最终 `replay.webp` 解码。
- 拟合：46 帧；平均干净像素 55.70%（55.48%–56.21%）；平均完整干净格 263.96/576（253–282）；拟合 45.04 s，四个 WebP 编码合计 5.69 s。

## 3. 结果

### 外观

- 干净台布 sRGB 平均亮度（同一 v3 干净掩码、第 0 帧）：v2 63.6/255 → v3 86.1/255；线性辐亮度约 ×1.964。
- 整幅画面平均亮度：约 53.7/255 → 67.4/255。
- 母球（第 0 帧中心像素）：渲染器的 emission 已生效、未加 bloom 的 base 帧约 (239,237,234)，加 bloom 后 WebP 中约 (244,243,234)，周围出现可见暖白光晕；最终 46 帧 bloom 均有非空种子像素。

### 误差（干净像素、显示 sRGB、编码前 8 位帧）

| k | 平均每帧 relL2 | 平均每帧 RMSE (/255) | 合并 relL2 | 合并 RMSE (/255) |
|---:|---:|---:|---:|---:|
| 20 | 2.328% | 2.117 | 2.328% | 2.117 |
| 50 | 2.263% | 2.058 | 2.264% | 2.059 |
| 100 | 2.153% | 1.958 | 2.154% | 1.958 |
| 200 | 1.906% | 1.733 | 1.907% | 1.734 |

- 逐帧数据在 `fit_per_frame.csv`；定义与 v2 相同。
- v3 的误差较 v2 略低（k=200 从 2.28% 降至 1.91%），主要来自 8 spp 源帧噪声降低，同时干净掩码因 bloom 排除了更小的区域。
- 特征谱：数值秩 3–5（中位 4）；第一特征向量解释方差 98.40%–99.98%（中位 99.89%）；前 20/50/100/200 特征向量解释方差均 >99.9999999999%；自重建相对 L2 中位约 3.9e-7–2.4e-7。
- 基均值自检（第 0 帧、278 个干净格）：均值图与源帧逐格相对 L2 中位 3.20%、范围 0.86%–6.69%；差异来自补光与间接光。

## 4. 验证范围

- 5 个 WebP（源 + 4 个 k）均为 46 帧、640×360；Pillow 解码帧数与 ANMF 块数均为 46；ANMF 时长和均为 1533 ms；循环 `loop=0`。
- 源 PPM 为 46 帧、base 帧 46 帧；源渲染 CSV 为 frame 0..45、8 spp；物理元数据 seed=42、fps=30、frames 0..45。
- 旧项目 `../outputs/` 共 256 个文件，最新修改时间 2026-12-17 11:24:39，均早于本次工作；本次之后修改时间更新的文件数为 0。
- v2 目录 `outputs/pca-fit-video-v2/` 在本轮中未作为写入目标；v2 的 5 个 WebP SHA-256 与 v2 自己的 `verify.json` 完全一致，v3 全部写在新目录 `outputs/pca-fit-video-v3-bright-glow/`。
- 轨迹验证：5 个 WebP 的 SHA-256、ANMF 时长与旧项目输出检查记录在 `outputs/pca-fit-video-v3-bright-glow/verify.json`。
- 未验证：GPU/CUDA 路径、SVGF、其他分辨率、浏览器播放器兼容性；母球没有真正的光照传播（只做直接可见自发光 + 屏幕 bloom），也没有验证自发光在镜面反射中的表现。

## 5. 复现

```text
python physics.py outputs/pca-fit-video-v3-bright-glow/source/snapshots --seed 42 --fps 30 --frames 0 ... 45
python outputs/pca-fit-video-v3-bright-glow/scripts/train_pca.py
outputs\_msvc_src_v3\render_live_v3.exe 2 640 360 8 --sequence 0 ^
    outputs\pca-fit-video-v3-bright-glow\source\base\frames.txt
python outputs/pca-fit-video-v3-bright-glow/scripts/apply_cue_glow.py
python outputs/pca-fit-video-v3-bright-glow/scripts/encode_source.py
python outputs/pca-fit-video-v3-bright-glow/scripts/fit_video.py
python outputs/pca-fit-video-v3-bright-glow/scripts/verify_outputs.py
```

完整说明、设置与文件清单见 `outputs/pca-fit-video-v3-bright-glow/README.md`。
