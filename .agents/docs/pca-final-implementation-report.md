# 技术报告：台球场景局部光源 PCA 严格在线加速的最终实现

> **目的**：让读者仅凭本报告 + 仓库内的 `scene.h` / `pca_online/` 代码，就能复现出几乎相同的实现与结果。
> **最终配置**：24×24 重叠 halo 基（20×20 核心 + 2 px halo）、413 个局部光源、逐通道 SVD `k=28`、每格 90 采样像素（48 边界 + 42 内部，32 spp）、鲁棒 Trim-3、`Ridge=2e-4`、`th=0.047`、2 px 羽化。
> **对应代码**：仓库提交 `59f4e99` 的 `scene.h`、`pca_online/`；配图索引见 [`docs/README.md`](../../docs/README.md)。

---

## 0. 快速结果与复现入口

最终 24×24 方案在 46 帧（640×360，32 spp）上的结果：

| 场景 | 桌内 PCA 通过率 | 通过格 relL2 | 台布射线节省 | 台布加速* | 整帧加速* |
|---|---:|---:|---:|---:|---:|
| 默认开球角 | **80.70%** | **2.671%** | 62.54% | **2.67×** | **1.29×** |
| 移动发光透明球 | **75.46%** | **2.839%** | 58.48% | **2.41×** | **1.26×** |

\* 按路径采样量折算（通过格 90 px × 32 spp，回退格 400 px × 32 spp；未计调度等额外开销）。

最短复现路径（Windows/MSVC 已验证，Linux/macOS 按根目录 README 的 CPU 构建方式加同样的宏）：

```bash
# 1) 编译 24x24 halo 采样器
cl /nologo /O2 /std:c++17 /EHsc /utf-8 /TP /I . /DACG_EDGE_LIGHT_GAIN=1.50f \
   pca_online\pca_tiles_local_24.cpp /Fe:pca_online\pca_tiles_local_24.exe
# 2) 训练 24x24 基（k=28）
python pca_online/train_bases_24.py --k 28 --out outputs/pca24-s28/bases24
# 3) 单帧静帧 + 网格 + 接缝指标（默认 f30；可 --frames 15,30,35,42）
python pca_online/fit_overlap.py --source outputs/final-pca-video/source \
    --out outputs/pca24-s28/main --tag main --frames 30
# 4) 7 种采样布局对比
python pca_online/compare_layouts.py --frames 15,30,35,42
```

第 3 步需要已渲染好的源帧（见 §2 与 §10）。**验证点**：`fit_overlap.py --frames 30` 在主场景应输出 `accepted=159, cand=204, accept_rate_pct=77.94, accepted_core_relL2_pct=2.644`（AA 梯度误差 0.601）；发光球场景应输出 `accepted=155, cand=204, accept_rate_pct=75.98, accepted_core_relL2_pct=2.798`（AA 梯度误差 0.679）。若你的数字与这两个检查点接近，说明实现与光照/相机/基训练全部对齐。

---

## 1. 总体数据流

```mermaid
flowchart LR
  S[scene.h 场景<br/>四边短线光 + 顶光<br/>1.5× 球径 + 4 玻璃球] --> B[离线：24×24 halo 窗口<br/>413 个局部点光源 × 2×2 AA<br/>+ 静态库边遮挡]
  B --> C[离线：逐 R/G/B 归一化<br/>边灯 4× / 局部光 0.5× 加权 SVD<br/>每格 k=28]
  D[在线：每格 90 采样像素<br/>48 边界 + 42 内部，32 spp] --> E[鲁棒 Trim-3 岭回归<br/>Ridge=2e-4]
  C --> E
  E -->|srel ≤ 0.047| F[24×24 重建]
  E -->|srel > 0.047| G[整格 400 px 光追回退]
  F --> H[2 px 羽化合成<br/>α=[0,0.5,1…1,0.5,0]]
  G --> H
  H --> I[输出帧]
```

两个关键概念：
- **离线基**：每个 20×20 台布格在 24×24 窗口上有一组基，学习“任意遮挡子集 + 任意局部间接光”在该格内的空间响应；
- **严格在线**：每格只允许使用实际采样的 90 个像素（外加回退时补追的像素）；重建与判定都不使用未采样像素。本仓库的 `fit_overlap.py` 用预先渲染好的 32 spp 源帧来**离线模拟**这一在线过程；真正部署时把读取源帧替换为按需追踪这 90 个像素即可，数学完全一致。

---

## 2. 前置：场景、渲染器与源帧

### 2.1 场景关键参数（`scene.h`，当前根目录版本）

| 参数 | 值 / 说明 |
|---|---|
| 分辨率 / 相机 | 640×360；12° 俯视：`camera_sin=0.207911691f`，`camera_cos=0.978147601f` |
| 像素世界尺寸 | `camera_half_height(aspect)=hi(0.865, 1.54/aspect)`；`pitch=2*camera_half_height(W/H)/H`，640×360 时 `pitch=0.0048125 m/px` |
| 台面 | `table_nose_x=1.270f`，`table_nose_z=0.635f` |
| 球半径 | `nominal_radius=0.028575f`；`radius=1.5×nominal=0.0428625 m` |
| 四边短线光 | 位于 `x=±rail_x`（`rail_x=1.388 m`）或 `z=±rail_z`（`rail_z=0.753 m`），`y=rail_top+0.05=0.09445 m`；半长 `0.12 m`（总长 0.24 m）；颜色 `(1,0.93,0.82)·1.50`（`ACG_EDGE_LIGHT_GAIN=1.50f`） |
| 顶面主光 | 矩形 `y=1.37`，`x∈[-0.79,0.79]`，`z∈[-0.82,-0.22]`；发光 `{6.7,6.1,5.3}·ACG_MAIN_LIGHT_GAIN`（`=0.21f`） |
| 玻璃球 | slots `1,6,9,14`；1/14 为高透明玻璃（`ior=1.45`，吸收 `{0.06,0.04,0.06}`）；6/9 为原玻璃球 |
| 发光球核心（仅发光球场景） | 1 号球中心，`ACG_GLASS_CORE_SLOT=1`，`ACG_GLASS_CORE_GAIN=0.22f`，暖白 `(1,0.92,0.72)`，可见核心半径 `0.22R`，发光强度 24× |

编译宏（务必显式传入；默认值不同会改变光照）：
```bash
# 主场景：46 帧源帧使用 commit 4c49504 的 scene.h（v16：无发光核心/玻璃折射路径边光漫反射 NEE）
git show 4c49504:scene.h > scene.h        # 或临时 worktree/检出该版本
cl /nologo /O2 /std:c++17 /EHsc /utf-8 /TP /I . \
   /DACG_EDGE_LIGHT_GAIN=1.50f /DACG_MAIN_LIGHT_GAIN=0.21f \
   render.cu /Fe:render_live.exe
# 发光球场景：使用当前 scene.h（a0fd7ef 及之后，含中心点光源 + 玻璃折射路径边光漫反射 NEE）
git checkout -- scene.h
cl /nologo /O2 /std:c++17 /EHsc /utf-8 /TP /I . \
   /DACG_EDGE_LIGHT_GAIN=1.50f /DACG_MAIN_LIGHT_GAIN=0.21f \
   /DACG_GLASS_CORE_SLOT=1 /DACG_GLASS_CORE_GAIN=0.22f \
   render.cu /Fe:render_live_glow.exe
```
> 注意：**当前根目录的 `scene.h` 已包含发光核心代码**，其 `ACG_GLASS_CORE_GAIN` 默认为 0.22f。若用当前 `scene.h` 重渲主场景，必须显式加 `/DACG_GLASS_CORE_GAIN=0.0f`，否则主场景也会出现发光球核心；另外主场景玻璃球会因缺少/多出玻璃路径 NEE 略有色差，但球格不参与 PCA，对指标影响很小。

> 源帧版本：主场景 46 帧源帧由 `scene.h@4c49504` 渲染，发光球场景由 `scene.h@a0fd7ef`（当前版本）渲染；两者共用同一组 46 帧球位快照（seed=42）。

### 2.2 源帧生成

- `pca_online/physics_ball150.py`：1.5× 球径物理模拟；参数 `--seed 42 --fps 30 --frames 0..45`，输出 `snapshots/frame_XXXXXX.txt`（16 行 `x z` 米制坐标）。
- `pca_online/render_source.py`：8 进程并行渲染 46 帧（640×360，32 spp），自动生成快照/分块 manifest，输出 `frames/frame-XXXX.ppm`、`render-timings.csv`、`render-summary.json`。
  ```bash
  # 主场景（用主场景 exe；需要先编译好）
  python pca_online/render_source.py --exe render_live.exe --out outputs/final-pca-video/source
  # 发光球场景（用发光球 exe；共享同一 seed=42 快照序列）
  python pca_online/render_source.py --exe render_live_glow.exe --out outputs/final-glowing-glass-video/source
  ```
- **源帧格式**：P6 PPM，RGB 8-bit；快照为 16 行浮点文本。`fit_overlap.py` 通过 `PIL` 读图、`np.loadtxt` 读快照。

---

## 3. 台布划分与 24×24 窗口

`pca_online/tiles.txt` 给出 **308 个 20×20 核心格** 的 `tx ty`（`tx=3..28`，`ty=3..14`，去掉四个角袋 `(3,3),(3,14),(28,3),(28,14)`；共 26×12−4=308）。
- 核心像素范围：`x∈[tx*20, tx*20+19]`，`y∈[ty*20, ty*20+19]`；
- 24×24 窗口：`x0=tx*20-2`，`y0=ty*20-2`，即核心外加 2 px halo（左/右/上/下各 2 px）；
- 所有窗口都落在 640×360 画面内（`tx=3→x0=58`；`tx=28→x0=558`，`+23=581<640`；`ty=3→58`；`ty=14→278`，`+23=301<360`）。

**有效像素掩码**：对窗口内像素 `(xx,yy)`，计算其所属 20×20 核心 tile `gx=(x0+xx)//20`，`gy=(y0+yy)//20`；当且仅当 `(gx,gy)` 在 `tiles.txt` 中时有效。这样靠近角袋的窗口角落（例如 tile `(4,4)` 的左上 2×2 像素落在缺失角袋 tile `(3,3)`）被排除：`tile (4,4)` 有效像素 572/576，其余多数 576/576。采样、SVD 训练和在线拟合都只使用有效像素。

---

## 4. 离线阶段 A：训练图像生成（`pca_online/pca_tiles_local_24.cpp`）

### 4.1 相机与抗锯齿

对每个 tile `(tx,ty)`、窗口像素 `(xx,yy)`、2×2 Box AA 子样本 `(dx,dy)`：
- 子样本偏移：`(0.25,0.25),(0.75,0.25),(0.25,0.75),(0.75,0.75)`，权重均 0.25；
- 世界坐标：先构造 `camera_plane(x0+xx+dx, y0+yy+dy, W, H, pitch)`，再经 `camera_guide(..., 2)` → `camera_receiver(...)` 得到台面交点 `p`，并强制 `p.y=0`；
- **必须使用 `camera_receiver`**（12° 倾斜相机），不能直接用焦平面坐标；否则台布高频织纹会与真实渲染错位约 2 px，导致大量格子不可重建（曾经的 Bug）；
- BRDF 视角：`wo={0,camera_cos,camera_sin}`，几何法线 `geometric={0,1,0}`；材质与织纹法线：
  ```cpp
  Hit hit{0.f, geometric, Felt, -1};
  Material m = material(hit, p, balls, 0.0f, 2, footprint);
  Vec n = surface_relief_enabled ? relief_normal(geometric, wo, m.gradient, true) : geometric;
  BrdfView view = prepare_brdf_view(m, n, wo);
  ```
  其中 `footprint = 0.5f * pitch / camera_cos`，`Balls balls{}` 为空（基训练不包含球体；球的遮挡由局部光源 + 遮挡子集隐式覆盖）。
- 每个像素的 4 个子样本的材质/法线/BRDF 预先算好并复用（每个 tile 共 `576×4` 组）。

### 4.2 413 个训练光源（顺序固定，影响权重下标）

1. **12 个边灯点**：`for i in 0..3: for u in {0.15,0.50,0.85}: edge_line_sample(i, u)`；`edge_line_sample` 的几何见 `scene.h`（四条 rail 中点、y=`rail_top+0.05`、半长 0.12 m）；
2. **1 个补光点**：`point_light_position = {-0.73,1.54,-0.46}`；
3. **400 个局部环光源**：以窗口中心 `cx,cz` 为圆心，按以下 7 层 shell 枚举（`r`、每层角度数 `n_ang`、高度列表 `ys`）：

| r (m) | n_ang | ys (m) | 点数 |
|---:|---:|---|---:|
| 0.06 | 16 | 0.015, 0.043, 0.075 | 48 |
| 0.11 | 20 | 0.015, 0.043, 0.075 | 60 |
| 0.18 | 24 | 0.020, 0.050, 0.085 | 72 |
| 0.30 | 24 | 0.025, 0.060, 0.100 | 72 |
| 0.50 | 24 | 0.030, 0.075, 0.150 | 72 |
| 0.85 | 20 | 0.050, 0.150, 0.350 | 60 |
| 1.50 | 8 | 0.600, 1.400 | 16 |

合计 `12+1+400=413`。位置：
```
lx = cx + r*cos(2π*ai/n_ang)
lz = cz + r*sin(2π*ai/n_ang)
if y < 0.25: lx = clamp(lx, ±(table_nose_x-0.02)); lz = clamp(lz, ±(table_nose_z-0.02))
```
**钳位非常重要**：低高度局部光源不能跑进木轨；否则库边遮挡会产生虚假的硬阴影阶跃（曾在右侧 `x=546,547` 造成竖暗线）。

`cx,cz` 由窗口首/末像素的第一个子样本坐标取中点：`cx=0.5*(sp[0].x + sp[(ROP-1)*ns].x)`，`cz=0.5*(sp[0].z + sp[(ROP-1)*ns].z)`（`ROP=576`，`ns=4`；即窗口几何中心，带 0.25 px 的 AA 子样本偏移）。`sp`/`sm`/`sn`/`sv` 在枚举前已按像素/子样本预计算。

### 4.3 单光源图像与遮挡

对每个光源 `L`、每个像素 `i`：
- `org = p + geometric*eps`；`delta = L - p`；`dist = |delta|`；`limit = dist - 2*eps`；
- 静态库边/球台遮挡：`vis = visibility_with_inverse(Ray{org, delta/dist}, invdir(ray.d), limit, balls, 2, false, false, false, true)`；`vis==0` 则跳过；
- 直接光贡献：`direct_sample(p, n, wo, org, L, unit_white, false, m, view, balls, 2, vis, false, geometric)`；按 4 个 AA 子样本权重 0.25 求和；
- 注意：训练时所有 413 个光源都用**单位白**辐射（`unit_white`）；逐光源图像在 SVD 前做单位归一化，故颜色/强度不影响基，颜色与增益由在线拟合系数吸收；
- 输出文件 `tile_XX_YY.bin`：float32，顺序为 `li=0..412` → `pixel i=0..575` → `(R,G,B)`，形状 `(413,576,3)`；无效像素写 0。

---

## 5. 离线阶段 B：加权逐通道 SVD（`pca_online/train_bases_24.py`）

对每个 tile：
1. 读 `tile_XX_YY.bin` 为 `(413,576,3)`；按 §3 计算有效像素掩码 `valid_mask`（576 维 bool）；
2. 构造权重向量 `w`：前 12 个边灯点 `w=4.0`，其余 401 个光源（补光 + 局部环）`w=0.5`；
3. 对每个通道 `ch ∈ {R,G,B}`：
   ```
   ac = images[:, valid_mask, ch]          # (413, n_valid)
   ac /= ||ac||_2  (逐行归一化；零范数行跳过)
   ac *= w
   U, S, Vt = SVD(ac, full_matrices=False)
   V[ch, valid_mask, :] = Vt[:28].T        # (n_valid, 28)
   V[ch, ~valid_mask, :] = 0
   ```
   - 不做减均值；逐光源归一化的作用是消除“边灯/补光/局部光”强度与色温差异，使基张成空间响应而非亮度；
   - 每个通道独立基，所以 R/G/B 可以有不同的空间基（例如彩色球漫反射与暖色边灯造成的色比空间变化）；
   - 保留 `k=28` 列；
4. 保存 `(3,576,28)` float32 的 `eigenvectors_rgb` 与 `(576,)` bool 的 `valid_mask` 到 `tile_XX_YY.npz`；复制 `tiles.txt`；写 `training_summary.json`。

**实测参考**：308 tiles、413 lights、`k=28`、`roi=24`、`core=20`、`halo=2`、`valid_pixels_per_tile=572`（示例 tile）、采样 24.25 s + SVD 191.97 s = **216.22 s**（8 进程，本机）。基文件总计约 57 MiB（约 60 MB）。

> 为什么选 `k=28`：局部光源基的数值秩约 36–38；早先 `k=40` 配 60 采样点在严格在线外推时条件数爆炸（relL2 12.96%）；`k=28` 配 90 点时过采样 3.2×，条件稳定，同时覆盖率比 `k=20` 高约 9–13 pt（详见 §8 消融）。

---

## 6. 在线阶段：采样、拟合、判定

### 6.1 候选格与球掩码

- 像素世界坐标网格：`xs=(arange(W)+0.5-W/2)*pitch`，`zs=(arange(H)+0.5-H/2)*pitch`，`X,Z=meshgrid`；
- 对每帧快照的 16 个球位 `(bx,bz)`，球掩码 `(X-bx)^2 + (Z-bz)^2 ≤ (R+0.002)^2`，`R=0.0428625`；
- 候选格 `cand`：`tiles` 中满足步 1）20×20 核心内没有任何球掩码像素；步 2）不是最外圈（`tx != tx_min/tx_max` 且 `ty != ty_min/ty_max`；由 tiles.txt 得 `tx_min=3,tx_max=28,ty_min=3,ty_max=14`）。其余 tile（含球格、最外圈）不参与 PCA，整格直接光追；但它们的非球/合法像素仍可接收相邻通过格 halo 的羽化贡献（见 §7）。

### 6.2 采样布局 `new90_24`（默认）

在 24×24 窗口局部坐标 `(x,y)∈[0,23]^2` 上，共 **90 点**：
- **48 个边界点**：每条边取 13 个位置 `[0,2,4,6,8,10,12,13,15,17,19,21,23]`（含四角），去重后 `13×4−4=48`；
- **42 个内部点**：`x∈{2,5,8,12,15,18,21}` × `y∈{2,6,10,13,17,21}`（7×6），全部避开边界行/列；
- 索引：`idx = y*24 + x`；**在拟合前按该 tile 的 `valid_mask` 过滤**（角袋附近会少 1–4 个点，例如 89/90）。

其他比较过的布局（`pca_online/sampling.py`）：`uniform90_24`（10×9 均匀，边角 34/90）、`edge60_24`（60 边界 + 30 内部）、`edge72_24`（72 边界 + 18 内部）、`halton90_24`（4 角 + Halton(2,3) 去重，边角 15/90）、`stagger90_24`、`new120_24`（120 点）。默认 `new90_24` 是 90 点布局中 AA 接缝梯度误差最低的；详见 `pca-24x24-sampling-layouts-report.md`。

### 6.3 线性域与颜色空间（关键，容易做错）

输入 PPM 是显示域 sRGB 8-bit。所有拟合与重建在**线性化并去掉 Reinhard 色调映射的域**进行：

```python
# 显示 sRGB [0,1] -> 线性域 l
t = where(s <= 0.04045, s/12.92, ((s+0.055)/1.055)**2.4)
l = t / max(1-t, 1e-6)
# 线性域 l -> 显示 sRGB
t = clip(l,0,inf)/(1+clip(l,0,inf))
d = clip(where(t <= 0.0031308, 12.92*t, 1.055*t**(1/2.4)-0.055), 0, 1)
# 量化
u8 = floor(clip(d,0,1)*255 + 0.5)
```

PCA 的 patch、系数、重建、羽化都在 `l` 域；只有最终输出与指标在显示域（`d`）计算。如果你直接把 8-bit sRGB 值做线性 PCA，亮度和颜色都会错。

### 6.4 拟合与 Trim-3（每格、每通道）

对候选格 `(tx,ty)`：
1. 取 24×24 patch `lin[y0:y0+24, x0:x0+24]`，`y0=ty*20-2`，`x0=tx*20-2`，展平为 `(576,3)`；
2. 取基 `V = npz["eigenvectors_rgb"][:, :, :28]`（三个通道的 `(576,28)`）；有效采样索引 `idx = layout[valid_mask[layout]]`；
3. **初拟合**（所有有效采样点，逐通道）：
   ```
   A = V[ch, idx, :]           # (n, 28)
   b = patch[idx, ch]          # (n,)
   c0 = solve(A^T A + ridge I, A^T b)     # ridge=2e-4
   ```
   逐采样点残差 `e_i = Σ_ch (b_i - A_i c0_ch)^2`；
4. **Trim-3**：丢弃 `e_i` 最大的 3 个点（`n=90` 时剩 87；若过滤后 n 更少则仍丢 3 个），得到 `use_idx`；
5. **重拟合**：在 `use_idx` 上逐通道解 `c_ch = solve(A^T A + ridge I, A^T b)`；
6. **判定**：
   ```
   r2 = Σ_ch ||b_use - A_use c_ch||^2
   b2 = Σ_ch ||b_use||^2
   srel = sqrt(r2 / max(b2, 1e-30))
   accept  ⇔  srel <= 0.047
   ```
7. 若通过，重建整 24×24 patch：`pred[p,ch] = V[ch,p,:] @ c_ch`（`p=0..575`）。

> Trim-3 的动机：32 spp 间接光偶发萤火虫/异常亮点会以 L2 残差形式放大，单个噪点可把整格判成失败，或污染系数。剔除 3 个最大残差点后，用 87 个内点重拟合，在“只留 1 号发光球”测试中把通过率从 71.6% 提升到 98.7%（56 点版本），且不增加任何射线。当前最终方案中 `Trim=3` 是默认值。

### 6.5 回退

判定失败（`srel > 0.047`）的候选格不做 PCA 重建：整格 400 像素仍以 32 spp 光追（在线实现中，90 个已采样点可复用，只需再补追 310 个像素；总唯一像素仍为 400）。回退像素不做额外滤波。

---

## 7. 24×24 重叠 + 2 px 羽化合成

### 7.1 为什么需要

- 20×20 独立瓦片即使通过，边界仍是外推；且每格独立系数含有噪声，会留下 20 px 周期的细微分界线；
- 不能对单幅 PCA 图做跨边界像素平均（会抹平台布高频斜向织纹，曾在 `x % 20 == 0` 处产生竖向模糊带）；
- 正确做法：**每个通过格预测 24×24（覆盖核心 + 2 px halo），相邻格在 4 px 重叠带融合两份完整预测**，边界像素位于各自拟合区域内部，且融合的是两份完整织纹预测。

### 7.2 权重与合成公式

可分离 1D 权重（24 点）：
```
α1D = [0, 0.5, 1, 1, ..., 1, 1, 0.5, 0]   # 索引 0 和 23 为 0；1 和 22 为 0.5；2..21 为 1
α(x,y) = α1D[x] * α1D[y]    # 局部 24×24 坐标
```
对每个通过格 `(tx,ty)`，窗口原点 `(x0,y0)=(tx*20-2, ty*20-2)`，对窗口内每个像素：
- 若 `eligible[gy,gx]`（定义见下）为真，且 `α>0`：
  ```
  S[gy,gx] += α * pred[yy,xx]
  W[gy,gx] += α
  ```
- `eligible = pixel_valid & ~ball_mask`，其中 `pixel_valid` 是所有 308 个核心 tile 的并集（含外圈与含球格，但不含缺失的角袋 tile）；`ball_mask` 是 §6.1 的球圆掩码；
- 合成（线性域）：
  ```
  if W > 0:  out = (S + max(0, 1-W) * lin) / max(1, W)
  else:      out = lin
  ```
  含义：`W≥1` 时是已通过预测的归一化加权平均；`W<1` 时（如通过格 halo 进入回退/外圈/含球格区域）按权重与真实 RT 像素 `lin` 混合。**只对 W<1 的像素使用源帧 RT**；这些像素本来就会在回退格/非候选格中被光追，在线实现不需要额外射线。
- 最后 `out` → `l2d` → 8-bit。

**保护与边界**：
- 球像素（圆掩码内）永不被 PCA 覆盖；角袋缺失 tile 的像素不在 `pixel_valid` 中，保持 RT；
- 含球格与非候选外圈格不参与 PCA 拟合，但它们的非球/合法像素可能收到相邻通过格 halo 的 α<1 部分混合；回退格的像素也按 W<1 部分混合，因此 PCA↔回退边界同样在 2 px 内渐隐；
- 候选格核心不含球且不在最外圈；其 24×24 窗口可能包含相邻 tile 的台布/球像素：球像素会被 `eligible` 掩码排除；最外圈窗口仍全部落在 `tiles.txt` 覆盖的台布范围内（不含木轨），halo 中的非球合法像素按 W<1 与 RT 混合。

### 7.3 在线成本核算

- **通过格**：90 像素 × 32 spp = **2,880 次路径采样**（整格 400×32=12,800 的 22.5%，节省 77.5%）；平均每个输出像素 7.2 次采样；
- **回退格**：整格 400 像素 × 32 spp = 12,800 次（其中 90 个已采，补追 310 个）；
- **非候选格**（含球格、外圈）：整格光追；
- 逐帧总采样量：`Σ_候选格 [accept*90 + (1-accept)*400] + 非候选格*400`；整帧 = `640×360×32 spp − 通过格数 × (400−90) 像素 × 32 spp`。`full46_metrics.py` 按此公式计算，不做跨格采样去重（保守估计；实际在线若共享重叠采样点还可略省）。

---

## 8. 参数选择与消融（照着调参即可）

### 8.1 最终参数表

| 参数 | 值 | 说明 |
|---|---:|---|
| 核心格 / 窗口 / halo | 20 / 24 / 2 px | halo 2 px 才能覆盖 4 px 重叠带 |
| 每格采样点数 | 90 | 48 边界 + 42 内部；有效像素过滤后 86–90 |
| 训练光源数 | 413 | 12 边灯点 + 1 补光 + 400 局部环 |
| 边灯 / 其余光权重 | 4.0 / 0.5 | 逐光源单位归一化后乘权重 |
| 基维度 k | 28 | 数值秩 36–38；3.2× 过采样（90/28） |
| Trim 点数 | 3 | 90 点 → 87 内点 |
| Ridge λ | 2e-4 | **不是** 2e-3；见 §8.2 |
| 接受阈值 th | 0.047 | 内点相对残差；见 §8.3 |
| 羽化 α | [0,0.5,1…1,0.5,0] | 2 px halo / 4 px overlap |
| 球掩码半径 | R+0.002 m | R=0.0428625 |
| 排除区域 | 含球格 + 最外圈 | 最外圈 = tx∈{3,28} 或 ty∈{3,14} |

### 8.2 关键消融结果

**Ridge 2e-3 → 2e-4（24×24, k=28, th=0.047, 4 帧均值）**：

| 场景 | Ridge | 通过率 | relL2 | AA 梯度误差 | AA 缝带误差 | AA 偏置 `/255` |
|---|---:|---:|---:|---:|---:|---:|
| 默认角 | 2e-3 | 74.10% | 2.881% | 0.604 | 1.534 | -0.667 |
| 默认角 | **2e-4** | **79.45%** | **2.653%** | 0.603 | 1.503 | **-0.089** |
| 发光球 | 2e-3 | 69.99% | 3.010% | 0.672 | 1.589 | -0.720 |
| 发光球 | **2e-4** | **73.97%** | **2.798%** | 0.674 | 1.556 | **-0.137** |

Ridge 过大使低阶系数被系统性压低，表现为边界处约 `-0.7/255` 的偏暗；降到 2e-4 即消除，且通过率、relL2 同时改善。**这是接缝质量的关键参数，不要沿用旧的 2e-3。**

**k 的影响（f30，th=0.045，ridge=2e-3，24×24+羽化）**：

| k | 默认角 通过率 / relL2 / AA 梯度 | 发光球 通过率 / relL2 / AA 梯度 |
|---:|---|---|
| 20 | 61.8% / 2.758% / 0.588 | 54.4% / 2.836% / 0.617 |
| 24 | 67.2% / 2.791% / 0.599 | 62.3% / 2.900% / 0.631 |
| 28 | 70.1% / 2.852% / 0.590 | 67.6% / 2.986% / 0.641 |

`k=28` 显著提高覆盖率；relL2 略升（因为更多边界格被接纳），AA 梯度误差基本持平。若把 `k` 升到 40 需同时增加采样点并验证条件数（早期 40/60 点曾出现 12.96% 震荡）。

**阈值 th 的选择（24×24, k=28, Ridge=2e-4, 4 帧均值）**：

| th | 默认角 通过率 / relL2 | 发光球 通过率 / relL2 |
|---:|---|---|
| 0.042 | 69.36% / 2.598% | 64.01% / 2.720% |
| **0.047** | **79.45% / 2.653%** | **73.97% / 2.798%** |
| 0.050 | 84.31% / 2.704% | 80.20% / 2.858% |

阈值越高覆盖率越高、误差略升；`0.047` 是综合平衡点。

**相较旧 70 点方案（4 帧均值）**：

| 场景 | 通过率 | relL2 | AA 梯度误差 | AF / FA 梯度误差 |
|---|---:|---:|---:|---:|
| 默认角 旧 70 点 → 最终 | 73.85% → **79.45%** | 2.770% → **2.653%** | 0.713 → **0.603 (-15.4%)** | 0.711/0.814 → **0.465/0.529** |
| 发光球 旧 70 点 → 最终 | 70.11% → **73.97%** | 2.889% → **2.798%** | 0.767 → **0.674 (-12.1%)** | 0.840/0.846 → **0.630/0.602** |

**采样布局对比（4 帧均值，摘要）**：`new90_24`（48 边 + 42 内）在 90 点布局中 AA 梯度误差最低（0.603/0.674）；`uniform90_24` 更快但接缝更明显（0.677/0.773）；`halton90_24` 最快（2.81×/2.62×）但接缝略逊；`new120_24` 画质最好（relL2 2.538%/2.651%）但速度降到 2.00×/1.86×。完整表见 `pca-24x24-sampling-layouts-report.md`。

### 8.3 必须避开的坑（按重要性排序）

1. **相机射线必须走 `camera_receiver(camera_guide(...,2))` 且 `footprint=0.5*pitch/camera_cos`**：否则织纹相位错位约 2 px，通过率从 95.9% 掉到 45.7%。
2. **低高度局部光源必须钳位在台面内**（`y<0.25` 时 `|lx|≤1.25, |lz|≤0.615`）：否则光源穿进木轨，被库边遮挡后产生虚假尖峰模态，在采样网格空隙处画出竖暗线（特征值尖峰 0.275，暗线误差 -12.4 灰阶）。
3. **不要做跨瓦片像素平均/去块滤波**：会抹平台布高频织纹；要平滑只能通过“24×24 重叠预测 + 羽化”或在低频分量上处理。
4. **Ridge 用 2e-4，不要用 2e-3**：否则边界偏置约 -0.7/255，接缝与误差均变差。
5. **严格在线验证**：不能用全 400 像素正交投影来评估；必须只用采样点解系数、再重建整格。否则 `k=40/60` 的病态会被掩盖（离线投影 3%，严格在线 12.96%）。
6. **颜色域**：拟合/重建在去 Reinhard 的线性域，输出/指标在 sRGB 显示域；每通道独立拟合。
7. **Trim-3**：32 spp 的萤火虫会误杀干净格；先全点初拟合→剔 3 个最大残差→重解→用内点判定。
8. **有效像素掩码**：角袋附近窗口角落无 tile，必须过滤，否则 SVD 和拟合会被非台布像素污染。
9. **球格与最外圈排除**：保留回退；含球格的光影变化不在基的表达范围内。
10. **源帧与编译宏一致**：四边灯 `1.50`、顶光 `0.21`、球径 1.5×、玻璃球/发光核心配置与训练基的渲染器一致；否则基与源帧失配，通过率会显著下降。

---

## 9. 评测指标与口径

所有指标在 **显示域 sRGB [0,1]** 计算（与肉眼一致）：

- **接受率**：`accepted / candidate`（候选格 = 非球格的桌内格，按帧累计）。
- **通过格 relL2**：对每帧、所有被接受格的 20×20 核心：
  ```
  relL2_frame = 100 * sqrt( Σ_{accepted px} ||pred - src||^2 / Σ_{accepted px} ||src||^2 )
  ```
  报告值为 46 帧逐帧 relL2 的算术平均（4 帧指标同理）。注意先算每帧再平均；不是把所有帧像素拼起来。
- **接缝指标**（对每一条候选格之间的边界）：
  - 锚定两条边界列 `x0+19`（左格末列）与 `x0+20`（右格首列），或两行 `y0+19/y0+20`；
  - `grad_err = mean_{rows,RGB} | (pred[col+1]-pred[col]) - (src[col+1]-src[col]) |`，即“跨边界梯度跳变误差”；
  - `seam_abs = mean |pred - src|`（2 px 带内）；
  - `bias = mean(pred - src)`（2 px 带内，有符号）；
  - 按边界两侧状态分类：`AA`（都通过）、`AF`（左通过右回退）、`FA`、`FF`；只统计两侧均为候选格的内部边界；
  - 最终方案 AA 类样本最多（占绝大多数）；`grad_err` 是最直接对应“肉眼看到的格子线”的指标。4 帧对比中的 AA 梯度误差见 §8.2；46 帧值：默认角 0.611、发光球 0.688 `/255`。
- **采样量 / 加速**：见 §7.3；46 帧结果：默认角 interior 节省 62.54%、2.67×；整帧节省 22.27%、1.29×；发光球 58.48%、2.41×；整帧 20.82%、1.26×。

---

## 10. 仓库结构与完整复现步骤

### 10.1 关键文件

| 文件 | 作用 |
|---|---|
| `scene.h` | 场景/光照/玻璃球/发光核心、相机与采样器共用的函数 |
| `render.cu` | 路径追踪渲染器（生成源帧） |
| `pca_online/tiles.txt` | 308 个核心 tile 列表 |
| `pca_online/pca_tiles_local_24.cpp` | 24×24 halo 窗口、413 局部光源、2×2 AA、静态遮挡采样器（**本报告核心**） |
| `pca_online/train_bases_24.py` | 加权逐通道 SVD 训练（k 可配，默认 28） |
| `pca_online/sampling.py` | 7 种 24×24 采样布局；默认 `new90_24` |
| `pca_online/fit_overlap.py` | 严格在线拟合、Trim-3、24×24 羽化合成、接缝指标、静帧/网格 PNG |
| `pca_online/compare_layouts.py` | 批量比较采样布局 |
| `pca_online/render_source.py` / `physics_ball150.py` | 46 帧源帧与 1.5× 球径物理 |
| `outputs/pca24-s28/` | 基、训练中间产物、静帧、指标（`outputs/` 被 gitignore） |

旧版 20×20（`pca_tiles_local_aa.cpp`、`train_bases.py`、`fit_s70.py`、`fit_glowing_glass.py` 等）保留在仓库中用于历史对比；本报告的实现只需 24×24 这一套。

### 10.2 从零复现（按顺序）

1. **编译采样器**（§0 命令）；确认生成 `pca_online/pca_tiles_local_24.exe`；
2. **训练 24×24 基**：
   ```bash
   python pca_online/train_bases_24.py --k 28 --out outputs/pca24-s28/bases24
   ```
   期望输出 `tile_count=308, lights_per_tile=413, k=28, roi=24, core=20, halo=2`；生成 308 个 `tile_XX_YY.npz` 与 `training_summary.json`；耗时本机约 216 s；
3. **渲染源帧**（若已有源帧可跳过；注意 §2 的版本与宏）：
   ```bash
   python pca_online/render_source.py --exe render_live.exe --out outputs/final-pca-video/source
   python pca_online/render_source.py --exe render_live_glow.exe --out outputs/final-glowing-glass-video/source
   ```
   每目录应有 46 个 `frames/frame-XXXX.ppm` 与 `snapshots/frame_XXXXXX.txt`；
4. **单帧验证**（最快验证实现是否正确）：
   ```bash
   python pca_online/fit_overlap.py --source outputs/final-pca-video/source \
       --out outputs/pca24-s28/main --tag main --frames 30
   python pca_online/fit_overlap.py --source outputs/final-glowing-glass-video/source \
       --out outputs/pca24-s28/glow --tag glow --frames 30
   ```
   检查 `fit_stats.json` 的 `accepted_total / interior_cand_total`、`accepted_core_relL2_pct`、`seam.AA` 是否与 §0 检查点一致（主：159/204, 2.644%, AA grad 0.601；发光球：155/204, 2.798%, AA grad 0.679）；
5. **完整 46 帧评估**（会输出每帧 PNG 与网格图；`fit_stats.json` 给出 46 帧汇总）：
   ```bash
   # Linux / macOS
   python pca_online/fit_overlap.py --source outputs/final-pca-video/source \
       --out outputs/pca24-s28/main46 --tag main --frames "$(seq -s, 0 45)"
   # Windows PowerShell
   $frames = (0..45) -join ','
   python pca_online/fit_overlap.py --source outputs/final-pca-video/source `
       --out outputs/pca24-s28/main46 --tag main --frames $frames
   ```
   也可以直接用 `compare_layouts.py` 跑 4 帧多布局；46 帧汇总的参考数字见 §0 与 §9；
6. **可选**：`python pca_online/compare_layouts.py --frames 15,30,35,42` 复现采样布局对比（输出 JSON）；`docs/figures/` 下为报告配图。

### 10.3 预期检查点

| 检查项 | 期望 |
|---|---|
| `tiles.txt` | 308 行；`tx∈[3,28]`、`ty∈[3,14]`，缺 4 个角袋 |
| `new90_24` | 90 个唯一点；边界 48（边角占比 53.3%） |
| 基 npz | `eigenvectors_rgb`: `(3,576,28)` float32；`valid_mask`: 576 bool；`tile (4,4)` 有效 572 |
| 主场景 f30 | accepted 159 / cand 204；relL2 2.644%；AA grad 0.601 `/255` |
| 发光球 f30 | accepted 155 / cand 204；relL2 2.798%；AA grad 0.679 `/255` |
| 46 帧 主场景 | 通过率 80.70%；relL2 2.671%；台布 2.67×；整帧 1.29× |
| 46 帧 发光球 | 通过率 75.46%；relL2 2.839%；台布 2.41×；整帧 1.26× |
| 文件大小 | 308 个基约 57 MiB（约 60 MB） |

### 10.4 故障排查

| 症状 | 最可能原因 | 检查/修复 |
|---|---|---|
| 通过率远低于 70% | 相机射线/AA/光照宏与基不匹配；SVD 归一化或权重错；有效掩码错 | 核对 §4.1/§5/§2 宏；先跑 f30 检查点；检查 `pitch`、`camera_receiver`、`footprint` |
| 图像有 20 px 周期细线 | Ridge 过大、未做重叠羽化、或误用像素平均 | Ridge=2e-4；确认重叠+α；确认没有跨边界平均；查 AA 梯度误差 |
| 右侧/某列竖暗线 | 局部光源越界；样本网格漏采异常模态 | 局部光源钳位；检查 `mode 17/19` 类尖峰；增加边界采样/密度 |
| 大块区域发白/发黑/花斑 | 严格在线条件数问题；`k` 过大或采样过少 | 降 k 到 20–28、增加采样点；检查 90/28 过采样；用 Trim-3 |
| 通过率忽高忽低、边界很脏 | 32 spp 萤火虫未剔除 | 打开 Trim-3；检查 `e2` 计算是否按 RGB 累计；必要时提高源 spp |
| PCA↔回退处硬切 | 羽化未覆盖或 alpha 写错 | 检查 α1D 长度 24、halo=2、`eligible` 定义与合成公式 |
| 颜色偏色/亮度不对 | 在 sRGB 域做了线性 PCA，或通道串了 | 用 §6.3 的 `d2l/l2d`；逐通道独立拟合并正确保存 3 通道 |
| 重建整格误差高但样本残差低 | 采样点外推/基不含该格空间 | 确认 24×24 基覆盖整个窗口、窗口坐标与样本坐标一致、无越界 |

---

## 11. 性能与资源

- **离线**：8 进程采样+SVD 约 216 s（本机）；基占用约 57 MiB；一次性成本。
- **在线（每帧）**：候选格约 201–215 个；通过格 2,880 次路径采样，回退格 12,800 次；默认角 46 帧平均通过 80.70%，折合每候选格约 `0.807×90 + 0.193×400 = 149.8` 像素、每帧台布约 2.67× 加速；整帧 1.29×。发光球 75.46% → 2.41× / 1.26×。
- PCA 线性代数：每格 3 次 `(n×28)` 岭回归（含初拟合与重拟合）+ `576×28` 矩阵乘；在 Python 中 204 格拟合并合成/写出静帧约 1–2.5 s，相对每帧 ~100 s 级光追很小；C++ 在线实现可忽略。
- 采样效率：通过格 90 px = 核心 400 px 的 22.5%；若只按 24×24 窗口计为 15.6%。回退/非候选/球格仍全量。
- 分辨率扩展：本方案按 20×20 核心 + 24×24 窗口设计；换分辨率/缩放时 tile 边长、pitch、采样点坐标与相机都要同比调整并重新训练基。更高分辨率（更大 tile）有更大加速潜力，但需重新验证 `k`/采样点数。

---

## 12. 已知局限与后续方向

1. **高频织纹对比度约 91%**：3×3 高通能量比 PCA/RT 在最终方案中为 0.911（默认角，std 0.078）/0.899（发光球，std 0.086），与 k=20、Ridge 2e-3 时基本一致；这部分来自基截断/局部光源空间与真实光照差异，不是采样或 Ridge 引起的。逐格 ±8% 的对比度波动可能留下很淡的纹理块差。后续可尝试“用已采样本估计逐格高频增益 g，重建做 lowpass+g·highpass 校准”（零额外射线）或继续增大 k + 分模态 Ridge。
2. **球格/外圈/回退区仍全量光追**：覆盖率 80.7%/75.5%，球体附近与移动阴影仍主要靠回退；可通过增加局部光源/基表达或扩大候选范围进一步覆盖，但需权衡精度。
3. **回退格的萤火虫**：当前只对通过格的拟合做 Trim-3；回退格保持 32 spp 原始光追，未做额外 clamp/时域累积。
4. **单帧独立拟合**：视频中各帧独立采样，未做时域缓存/复用；对静态台布可在球影未变化时复用样本/系数，进一步提高速度并减少帧间闪烁。
5. **固定相机与 tile 网格**：基按绝对 tile 位置训练；相机、分辨率或台布区域改变需重训（308 格×413 光×576 像素，一次性 216 s 左右，可接受）。

---

## 13. 参考结果与附件

- **PCA 前后对比图**：[`docs/figures/36-before-after-pca.png`](../../docs/figures/36-before-after-pca.png)（左：直接路径追踪；右：严格在线 PCA + 24×24 重叠羽化；下方 4× 放大）
- 46 帧指标：[`pca_online/results/fit_stats_24x24_k28_46frame.json`](../../pca_online/results/fit_stats_24x24_k28_46frame.json)
- 4 帧指标（含 s70 对比）：[`pca_online/results/fit_stats_24x24_k28_4frame.json`](../../pca_online/results/fit_stats_24x24_k28_4frame.json)
- 布局对比：[`pca_online/results/layout_experiment.json`](../../pca_online/results/layout_experiment.json)
- 相关报告：[`pca-24x24-overlap-k28-report.md`](pca-24x24-overlap-k28-report.md)、[`pca-24x24-sampling-layouts-report.md`](pca-24x24-sampling-layouts-report.md)、[`pca-complete-journey-report.md`](pca-complete-journey-report.md)、[`project-experience-pca.md`](project-experience-pca.md)
- 代码入口：[`pca_online/README.md`](../../pca_online/README.md)

---

## 14. 一页纸速查（Cheat Sheet）

```
窗口: 24×24 = 20 core + 2 halo; 核心 tile 来自 tiles.txt (308 个)
训练灯: 12 边灯点(u=0.15/0.5/0.85) + 1 fill + 400 环灯(7 shells) = 413
训练: 逐光单位归一化 -> 边灯×4.0 / 其他×0.5 -> 逐通道 SVD -> V[3,576,28]
采样: new90_24 = 48 边界(13/side 含角) + 42 内部(7×6); 按 valid_mask 过滤
线性域: d2l = ((sRGB EOTF) / (1 - sRGB EOTF)); l2d = sRGB OETF(l/(1+l))
拟合: c0=(AᵀA+2e-4 I)⁻¹Aᵀb (90 点) -> e_i=Σ_ch 残差² -> 丢最大 3 个
      重解 87 点 -> srel=sqrt(Σ||b-Ac||²/Σ||b||²); 通过 ⇔ srel ≤ 0.047
重建: pred[p,ch] = V[ch,p,:]·c_ch (p=0..575)
羽化: α1D=[0,.5,1,...,1,.5,0]; eligible=pixel_valid & ~ball_mask
      out=(Σα·pred + max(0,1-W)·lin)/max(1,W)  (线性域)
      球/角袋像素保持 RT; 回退格 400×32 光追
成本: 通过格 90×32=2,880 采样; 回退格 400×32=12,800; 默认角 46 帧:
      通过率 80.70%, relL2 2.671%, 台布 2.67×, 整帧 1.29×
```
