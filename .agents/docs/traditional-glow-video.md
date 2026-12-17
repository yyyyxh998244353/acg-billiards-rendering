# 传统路径追踪整段回放：亮台布与物理发光母球

- 日期：2026-12-17
- 分支：`feat/4k-static-precision`（当前提交 `dc740d1`）
- 产物目录：`outputs/traditional-glow-video/`（`outputs/` 已忽略，未提交）
- 结论：按用户选择的“传统路径追踪整段视频”方案，不做 PCA 替换，直接 CPU 路径追踪 46 帧；保留台布 2.0× 提亮；母球采用自发光材质，并用源自母球辐射强度的直接 NEE 点光近似照亮台布和其他球；没有屏幕空间 bloom 或按母球位置绘制的假光晕。

## 1. 构建

```text
cl /nologo /O2 /std:c++17 /EHsc /utf-8 /TP /I outputs\_msvc_src_v4 ^
   /DACG_CUE_EMISSION_GAIN=12.0f ^
   outputs\_msvc_src_v4\render.cu /Fe:outputs\_msvc_src_v4\render_live_v4_e12.exe
```

- MSVC 2026，`/O2 /std:c++17 /EHsc /utf-8 /TP`；未启用 OpenMP（与 v2/v3 相同原因）；CPU 路径，无 CUDA/SVGF。
- 修改只在 `outputs/_msvc_src_v4/` 的被忽略副本中，仓库跟踪的源码未改。
- 基于 v2 的 MSVC 兼容补丁（`pad`、`edge`、`area`）保留。
- 最终渲染器是 `render_live_v4_e12.exe`；`ACG_CUE_EMISSION_GAIN=12.0f` 是最终采用的自发光强度。测试用的 e3/e6 变体不是最终交付。

## 2. 与 v3 的本质区别

v3 的发光效果由“材质只对相机发射 + 屏幕空间高斯光斑”构成：母球不参与照明，台布亮度不因母球移动而变化，因此看起来像贴上去的光斑。

本版：

1. 台布 Felt 的 base 与 f0 同步 ×2.0（与 v3 相同，材质层面的提亮，不是后期调色）；
2. 母球表面保留真正 emission：`emission = enamel(0,n,base) * 12.0`；
3. 在主射线着色时，从母球向接收面加入直接 NEE：
   - 把发光母球视为半径 `R=0.028575 m`、亮度 `Le` 的小球；
   - 以球心为点光，强度 `I=Le·πR²`；这正是均匀发光小球在远场的辐射强度；
   - 阴影射线在到达母球近表面前被截断（`limit=distance−R−3ε`），所以母球不遮自己；其他球和静态场景照常遮挡；
   - 未在二次弹射路径中加入母球 NEE，未把母球加入 fill/main 灯；
4. **没有**屏幕空间 bloom、没有后期 halo、没有逐帧查找母球再画圆。

台布上可见的亮区是实际接收到的母球直接光，随母球位置移动；其他球也会接收这份光并在 GGX 高光中表现出来。

### 近似与限制

- 母球的光照是中心点光 NEE，并非完整球面面积光采样；有限尺寸软阴影和球面自遮挡是近似的。对半径约 2.9 cm 的母球，本场景采用总辐射强度匹配的点光近似。
- 母球发射只对主射线着色提供直接照明；二次弹射中不采样母球作为光源。这避免了在 Monte Carlo 间接光里引入高方差，也意味着母球不会通过多次漫反射二次照亮房间。
- 未验证 GPU/CUDA、SVGF、其他分辨率或浏览器播放器兼容性。

## 3. 测量条件与耗时

- 物理：`--seed 42`、30 FPS、帧 0..45（`physics.py`）。
- 渲染：640×360、stage 2、**16 spp**、序列模式；base seed `1675113877`，未设置 `ACG_*` 环境变量。
- 并行：46 帧拆成 8 个连续 chunk（每块 5–6 帧），每个 chunk 一个 CPU 渲染进程；每个进程仍按序列模式逐帧做独立路径追踪。默认 temporal window=1、SVGF=0，因此各帧不依赖其他帧。
- 渲染 wall time：**209.99 s**；逐帧 `total_wall_ms` 合计 **1,537,074.5 ms**（约 25.6 min 单进程等效），平均 **33.41 s/帧**。
- WebP 编码：**2.25 s**，531,554 字节；`quality=85`、`loop=0`、33/34 ms 每帧，总计 **1533 ms**。
- 无 PCA 基训练与拟合阶段。

## 4. 结果

- `replay.webp`：46 帧、640×360、30 FPS、ANMF 时长和 1533 ms。
- 台布干净区域的平均显示亮度仍为约 86/255（2.0× 提亮）；整幅画面亮度因母球局部照明略高于 v3 的 base 渲染。
- 母球表面（第 0 帧）约 sRGB (246,245,243)，为强自发光；周围台布出现随母球位置移动的真实光照渐变。
- 没有可单独分离的“屏幕光斑”层。

## 5. 验证范围

- 1 个 WebP + 46 个源 PPM；Pillow 解码帧数、ANMF 块数和时长和均通过检查。
- 渲染摘要为 16 spp、46 帧、8 个 chunk；渲染日志覆盖 frame 0..45。
- v2 的 5 个 WebP、v3 的 5 个 WebP 与各自 `verify.json` 中的 SHA-256 全部一致，未被修改。
- 旧项目 `../outputs/` 共 256 个文件，最新修改 2026-12-17 11:24:39，早于原始任务开始，未写入。
- 校验记录：`outputs/traditional-glow-video/verify.json`。

## 6. 复现入口

```text
python outputs/traditional-glow-video/scripts/render_traditional.py
python outputs/traditional-glow-video/scripts/encode_traditional.py
python outputs/traditional-glow-video/scripts/verify_traditional.py
```

完整说明与文件清单见 `outputs/traditional-glow-video/README.md`。
