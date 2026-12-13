# 台球开球 · CUDA 路径追踪

这是一个高等计算机图形学课程项目：用 Python 模拟 16 颗台球从开球到散开的轨迹，再用自己实现的 C++ / CUDA 路径追踪器逐帧生成俯视画面。球、木轨倒角和球袋内衬都用解析几何表示；台布、木纹和球面号码用程序生成，不需要下载模型或贴图。项目做的是**离线渲染和渲染性能实验**，不是交互式台球游戏。

## 不用显卡，先渲染两张图

需要 Python 3 和支持 C++17 的编译器（Linux/macOS）。从仓库根目录运行：

```sh
c++ -O3 -std=c++17 -x c++ render.cu -o render_cpu
python3 physics.py outputs/first-look --seed 42 --fps 60 --frames 0 90
./render_cpu 2 160 90 8 outputs/first-look/before.ppm 0 outputs/first-look/before.txt
./render_cpu 2 160 90 8 outputs/first-look/after.ppm 0 outputs/first-look/after.txt
```

`before.ppm` 是开球前，`after.ppm` 是 1.5 秒后。命令里的 `2` 选择带材质、点光源和矩形面光源的完整渲染路径；`8` 是每像素的采样数（spp）。提高 spp 可以减少颗粒，提高分辨率可以看清更多细节；两者都会增加渲染时间。

台布、库边包布、木轨和袋衬通过随像素足迹衰减的程序高度场改变光照法线。木纹沿板材方向延伸，足迹滤波减弱远景的细木孔和凹凸。

完整场景从俯视偏 12°，镜头对侧的袋口可见内壁。6 号球为透明玻璃，9 号球为琥珀色玻璃，两球使用各自的折射率和体吸收参数。可用 `-DACG_FLAT_SURFACES` 对照凹凸光照，用 `-DACG_NO_REFRACTION` 对照镜面反射。

母球与黑八使用经典球面。其余球材质包括铜、钢、黄铜、阳极氧化铝、镀铬、胡桃木、皮革、瓷釉及不同石材。金属用有色菲涅耳反射，皮革、瓷釉和石材的凹凸随球滚动。

完整材质回放使用原生 1920×1080、30 FPS、180 帧。渲染阶段设置 `ACG_LOCAL_SPP=64 ACG_GLASS_SPP=256 ACG_BACKGROUND_SPP=10 ACG_LOCAL_SOBOL=1 ACG_RAIL_SOBOL=1 ACG_BVH=rebuild ACG_SAMPLE_SEED=6035729`，常规区域使用 24 spp。玻璃的采样预算随球在镜头里的投影移动。

低采样预览可设置 `ACG_PRIMARY_SOBOL=1 ACG_LOCAL_SPP=20`，并给 stage 2 渲染器传入 `12` spp。首跳使用 Sobol 对像素抖动、面灯和采样方向分层，球周仍追踪 20 个样本。`ACG_PRIMARY_SOBOL` 默认关闭，只用于单姿态 stage 2，不能与 `ACG_RANDOM_LIGHT=1` 或 `ACG_FELT_CACHE` 合用。

单姿态 stage 2 可用 `ACG_LOCAL_SPP=12 ACG_LOCAL_CORE_SPP=16` 给近球区域分配两档采样。以像素中心在球心水平面上的投影计算，距最近球心不足 50 mm 用内圈预算，达到 50 mm 且不足 80 mm 用外圈预算。设置内圈预算时必须同时设置 `ACG_LOCAL_SPP`，并满足命令行 spp ≤ 外圈 spp ≤ 内圈 spp。省略内圈选项或将两档设为相同值时，球周使用统一预算。玻璃区仍可按原规则提高采样数。

完整场景的首交会在已验证的中央台布区域跳过房间 BVH，球体仍参与最近交点查询。C++ 或 CUDA 编译时加 `-DACG_NO_PRIMARY_SLATE` 可关闭这条捷径，生成同采样对照。

可用 `-DACG_PRIMARY_ROOT_REJECT` 在已认证的 stage 2 台布首交路径上，依据球体根盒的投影保守排除不会碰到球的主射线。可能命中根盒的射线沿用原求交。该选项默认关闭。

720p 预览可用 `-DACG_MAX_HITS=2 -DACG_AREA_SAMPLES=1 -DACG_PRIMARY_GLASS_HITS=5` 编译。普通路径最多命中两次。stage 2 中相机首交玻璃球时，反射和折射路径最多命中五次，给光线留出穿过两层界面、看到台布的预算。玻璃上限的取值范围为 `ACG_MAX_HITS` 到 `14`，两端均可取。渲染时用 `ACG_PRIMARY_SOBOL=1 ACG_GLASS_SPP=24`，命令行给 8 spp。需要降低中央台布采样时，可再设 `ACG_BED_SPP=4`。

`ACG_RAIL_SPP` 为 stage 2 的上部库边投影带指定采样预算。按球心水平面上的像素投影计算，带宽从库鼻外 35 毫米到约 190 毫米。近侧木轨的下缘在带外。采样数至少为命令行 spp。球周预算优先，玻璃区仍可按原规则提高预算。

`ACG_FAR_RAIL_SPP` 单独指定镜头对侧长库边的预算，需要同时设置 `ACG_RAIL_SPP`，且取值不得低于它。用 `ACG_RAIL_SPP=8 ACG_FAR_RAIL_SPP=16` 可启用分侧采样。
`ACG_FAR_RAIL_FILTER=1` 在认证的远侧长木轨顶面启用三点显示域重建。它要求同时设置 `ACG_RAIL_SPP` 和 `ACG_FAR_RAIL_SPP`，滤波组沿用输入图像的完全相同样本预算。口袋、屏幕、标记、球投影行和区域边界保留原像素。`far_rail_filter_ms` 会写入计时 CSV，且已包含在 `total_wall_ms` 中。

预览可用 `-DACG_SOBOL_PREFIX` 启用 Sobol 查表。索引 0–255 直接查表。从索引 256 起复用同一张表计算低 8 位，仅对剩余的高位逐个异或方向数。采样坐标逐位一致。

支持 binary32 的宿主构建可用 `-DACG_HOST_COLOR_LUT` 启用显示转换查表。该选项覆盖 CPU 像素输出和 CUDA 回读后的台布重建。表的每项占一个字节。低亮度和色阶边界附近的值用公式计算。Apple ARM64 的打包场景构建自动使用查表。

预览构建可用 `-DACG_LENS_LUT`，以 256 段圆周线性插值近似光圈采样的正弦和余弦。此选项默认关闭。

`-DACG_LENS_RADIAL` 用光圈半径和焦距近似相机射线方向的归一化因子，省去归一化时的平方根和除法。预览可与 `-DACG_LENS_LUT` 合用。默认关闭，近似可能改变少量像素。

`-DACG_BSDF_LUT` 将同一圆周查表用于漫反射和 GGX 反弹方向，并修正插值造成的长度收缩。此选项默认关闭。

用 `-DACG_GLASS_EXIT` 构建时，stage 2 会逐姿态识别与球桌及其他球有足够间隙的玻璃球。球内光线可直接计算同一颗球的内壁交点。间隙不足或无法确认有效的内壁交点时，沿用场景求交。该选项适用于启用折射的构建。

`-DACG_GLASS_SHORT_ABSORPTION` 在球内光程不超过 62.5 mm 时，用三次多项式近似透明玻璃的吸收和琥珀玻璃的红光吸收。较长光程和琥珀玻璃的绿、蓝通道沿用指数公式。该选项默认关闭，适合预览对照。

`-DACG_GLASS_LIGHT_SOBOL` 将面光源的 Sobol 采样延续到玻璃路径上的第一个非理想着色表面。它适用于启用折射且采用 Sobol 采样的路径。

用 `-DACG_MAX_HITS=2 -DACG_FELT_GLASS_HITS=5` 构建，可以给直接命中台布表面、随后折射入球的路径增加命中预算，让光线有机会穿过玻璃并命中面灯。这个可选设置用于 stage 2 的完整路径，包括 CUDA 台布缓存的回退像素。启用折射时，`ACG_MAX_HITS` 至少为 2，新增上限介于 `max(4, ACG_MAX_HITS)` 与 14 之间。定义 `ACG_NO_REFRACTION` 时会忽略此设置。

预览构建可在 `ACG_MAX_HITS=2` 和 `ACG_FELT_GLASS_HITS` 的基础上启用 `-DACG_FELT_GLASS_TRANSMISSION`。台布反弹射入玻璃时，以菲涅耳透射率加权追踪入射透射分支，减少随机选择入口分支造成的波动。

`-DACG_SKIP_TERMINAL_GLASS` 在当前路径预算的末次玻璃命中处结束追踪，保留原来的随机数推进。仍可延长的台布入射路径会继续处理。

可用 `-DACG_TIGHT_GLASS_FOOTPRINT` 缩小玻璃球的高采样区。长宽均不超过 8192 时，按相机焦平面和球半径计算光圈余量。用 `ACG_GLASS_SPP=48` 可复现本机的高采样对照。

启用紧掩膜后，可设置 `ACG_GLASS_HALO_SPP=12`，给紧掩膜和原掩膜之间的外圈指定最低采样预算，减轻玻璃球旁台布半影的噪声。外圈预算须在命令行 spp 与 `ACG_GLASS_SPP` 之间，并沿用单姿态 stage 2 的限制。随机灯光关闭时，外圈也使用 Sobol，即使已有像素预算足够。画面任一边超过 8192 像素时，玻璃区使用原掩膜及 `ACG_GLASS_SPP`。

在台布内区，`ACG_FELT_PREVIEW_FILTER=1` 交错使用 2 和 4 spp，并用五点滤波。`2` 交错使用 2 和 3 spp，并用九点滤波。`3` 使用 2 spp，并用 5×5 均值滤波。默认值为 0，关闭滤波。启用滤波需要 `ACG_BED_SPP=4` 和单姿态 stage 2。像素足迹上限为 1 厘米，对应宽度 308–8192、高度 173–8192 的画面。主机滤波耗时计入 `total_wall_ms`，CUDA 的 `render_ms` 记录设备侧耗时。

滤波档 `4` 在台布内区交错使用 1 和 2 spp。它把 9×9 窗口的显示颜色近似还原到线性空间，再求平均并重新进行色调映射。较大的窗口会进一步软化台布纹理。

滤波档 `5` 沿用 9×9 线性窗口。每个 2×2 台布像素块中，一个固定网格位置用 2 spp，其余用 1 spp。重建时这些网格位置权重为 5，其余为 1。窗口跨过掩膜边缘时，也按像素位置加权。

滤波档 `6` 沿用档 5 的稀疏采样和权重。在掩膜内侧一像素宽的过渡带保留 4 spp，将该像素的颜色与 9×9 重建结果在线性空间各取一半。

滤波档 `7` 在两个像素的足迹宽度合计不超过 5 毫米时使用两层过渡带。两层都使用 4 spp，重建值在混合中的权重从外层的约 58% 增至内层的约 82%。像素足迹较大时使用档 6 的单层过渡带。

想看球滚动，可以安装 [Pillow](https://pillow.readthedocs.io/en/stable/installation/basic-installation.html) 后，生成一小段 WebP 动画，在浏览器里打开 `outputs/quick-replay/replay.webp`。每次使用一个新的输出目录。

```sh
python3 preview_replay.py ./render_cpu outputs/quick-replay \
  --width 128 --height 72 --fps 30 --last-frame 45 --spp 2
```

## 用 CUDA 重现 1080p 成片

成片用单张 NVIDIA H100 离线渲染：**1920×1080，48 spp，30 FPS，6 秒**。下面的命令生成 180 张 PPM，再用 FFmpeg 编码为 MP4。`sm_90` 是 H100 的目标架构；其他 GPU 要改为对应的架构。

```sh
nvcc -O3 -std=c++17 -arch=sm_90 --maxrregcount=128 render.cu -o render_gpu
python3 preview_replay.py ./render_gpu outputs/break-1080p --phase prepare \
  --width 1920 --height 1080 --fps 30 --last-frame 179 --spp 48
ACG_BVH=rebuild ACG_SAMPLE_SEED=6035729 \
  python3 preview_replay.py ./render_gpu outputs/break-1080p --phase render \
  --width 1920 --height 1080 --fps 30 --last-frame 179 --spp 48
ffmpeg -framerate 30 -i outputs/break-1080p/frame-%04d.ppm \
  -vf 'scale=in_range=full:out_range=tv:out_color_matrix=bt709:flags=bicubic+accurate_rnd+full_chroma_int' \
  -c:v libx264 -preset medium -crf 12 -pix_fmt yuv420p \
  -color_primaries bt709 -color_trc iec61966-2-1 -colorspace bt709 \
  -movflags +faststart -an outputs/break-1080p.mp4
```

集群上只需在 GPU 作业中运行 `--phase render`；编译、轨迹生成和编码不需要 GPU。脚本不会自行提交 Slurm 作业。`timings.csv` 分别记录场景准备、上传、渲染、回读和写盘时间。

复现 CRF 6 快编码版时，将上面的 `-preset medium -crf 12` 改为 `-preset superfast -crf 6`，并使用下文的 80/192 spp 配置。已有源帧时可直接编码。完整成片对照中，相比 CRF 8 `fast`，编码耗时下降 41.3%，文件从 5.26 MB 增至 14.76 MB。

平面法线对照可用 `-DACG_FLAT_SURFACES` 编译并测试台布分层降噪。在新输出目录里执行 `--phase render`，将采样设为 `--spp 96` 并设置 `ACG_FELT_CACHE=384 ACG_FELT_LOCAL_SPP=24`。该模式只支持 CUDA 单姿态 stage 2，并使用平面台布的低频光照缓存。

复现早期球周采样试验时，用平面法线构建和 `--spp 72`，渲染阶段设置 `ACG_FELT_CACHE=320 ACG_FELT_LOCAL_SPP=20 ACG_LOCAL_SPP=144`。额外样本只分配给球周，默认首交面灯使用低差异序列。

新版轨盖和袋衬参考实物装配；轨口内的包布、石板台阶和袋衬各有真实求交面。复现新版成片时可在上一条配置中加 `ACG_BACKGROUND_SPP=24`，只降低带安全边距的桌外像素预算。

球周仍为 144 spp；在上述成片配置加 `ACG_LOCAL_SOBOL=1`，仅在球周联合分层像素、面灯和首跳方向，不增加路径数。

在同一配置加 `ACG_RAIL_SOBOL=1`，对库边、球袋及紧邻库边的台布也启用联合分层。库边仍使用 72 spp。

在早期 80/192 spp 对照中，常规区域用 `--spp 80`，球周用 `ACG_LOCAL_SPP=192`。新版凹凸场景用完整路径计算台布光照，其他区域的采样设置可沿用。

单张 H100 PCIe 渲染上述 80/192 spp 混合配置时，可将编译命令中的 `--maxrregcount=128` 改为 `--maxrregcount=96`。CUDA 台布缓存和回退路径以 8×16 像素块调度。分块与 96 寄存器上限合用，两组对照的整帧中位耗时比原 128 上限构建下降 10.4% 和 11.8%，八张抽查源帧逐字节一致。

### Apple Silicon 硬件编码

用已有 PPM 打包无损 RGB 素材。素材在集群上时，可将 `source.mkv` 下载到 Mac 后执行第二条命令。需要含 VideoToolbox 和 `hevc_metadata` 的 FFmpeg，以及支持 10 位 HEVC 4:2:2 的编码器和播放器。

```sh
ffmpeg -framerate 30 -i outputs/break-1080p/frame-%04d.ppm -frames:v 180 \
  -c:v libx264rgb -threads 2 -preset ultrafast -crf 0 -pix_fmt rgb24 source.mkv

ffmpeg -threads 4 -i source.mkv -frames:v 180 \
  -vf 'scale=in_range=full:out_range=tv:out_color_matrix=bt709:flags=bicubic+accurate_rnd+full_chroma_int' \
  -filter_threads 4 -c:v hevc_videotoolbox -allow_sw 0 -profile:v main42210 \
  -tag:v hvc1 -q:v 86 -pix_fmt p210le -prio_speed 1 -g 24 \
  -color_range tv -color_primaries bt709 -color_trc iec61966-2-1 -colorspace bt709 \
  -bsf:v 'hevc_metadata=colour_primaries=1:transfer_characteristics=13:matrix_coefficients=1:video_full_range_flag=0' \
  -movflags +faststart+write_colr -an outputs/break-hevc422-1080p.mp4
```

### 串流生成 10 位 HEVC 4:4:4 成片

集群上的 PPM 位于登录目录下的 `outputs/break-1080p/` 时，可通过 SSH 把无损 RGB 素材直接送入本机 FFmpeg。以下命令需要集群 FFmpeg 的 `libx264rgb`、本机 FFmpeg 的 `libx265` 和支持 10 位 HEVC 4:4:4 的播放器。

```sh
set -o pipefail
ssh -T i1 'srun -p compute -N1 -n1 -c2 --mem=2G -t 00:01:00 \
  ffmpeg -v error -xerror -nostdin -framerate 30 -i outputs/break-1080p/frame-%04d.ppm -frames:v 180 \
  -c:v libx264rgb -threads 2 -crf 0 -pix_fmt rgb24 -preset ultrafast -f matroska pipe:1' |
  ffmpeg -v error -xerror -nostdin -threads 4 -i pipe:0 -frames:v 180 \
  -vf 'scale=in_range=full:out_range=tv:out_color_matrix=bt709:flags=bicubic+accurate_rnd+full_chroma_int' \
  -filter_threads 4 -c:v libx265 -threads 4 -profile:v main444-10 -tag:v hvc1 \
  -pix_fmt yuv444p10le -preset ultrafast -crf 0 -g 24 \
  -x265-params 'pools=4:frame-threads=4:log-level=error' \
  -color_range tv -color_primaries bt709 -color_trc iec61966-2-1 -colorspace bt709 \
  -bsf:v 'hevc_metadata=colour_primaries=1:transfer_characteristics=13:matrix_coefficients=1:video_full_range_flag=0' \
  -movflags +faststart+write_colr -an outputs/break-hevc444-encode.mp4

ffmpeg -v error -xerror -nostdin -i outputs/break-hevc444-encode.mp4 \
  -map 0:v:0 -c:v copy -tag:v hvc1 \
  -color_range tv -color_primaries bt709 -color_trc iec61966-2-1 -colorspace bt709 \
  -bsf:v 'hevc_metadata=colour_primaries=1:transfer_characteristics=13:matrix_coefficients=1:video_full_range_flag=0' \
  -movflags +faststart+write_colr outputs/break-hevc444-1080p.mp4
```

## 代码从哪里读

- [`physics.py`](physics.py)：可重复的开球模拟，输出各帧的球心坐标。
- [`scene.h`](scene.h)：球桌、球袋、球体、程序材质、相机和路径积分。渲染器根据球的位置估算纹理转动，并计算镜面反射和阴影。
- [`render.cu`](render.cu) 和 [`ball_bvh.h`](ball_bvh.h)：CPU/CUDA 渲染入口，球体相交加速，以及输出计时。可用 `ACG_BVH=scan|rebuild|refit|auto` 对比线扫、逐帧建树、仅更新包围盒与基于兄弟包围盒重叠度的自适应重建（`ACG_BVH_OVERLAP_THRESHOLD` 默认 `0.30`）。可用 `ACG_ANALYTIC_MODE=off|all|penumbra|hybrid` 对比普通阴影射线、全合格台布解析软阴影、仅半影网格门控解析软阴影与“无遮挡区免阴影射线 + 半影区解析区间”混合模式（`ACG_PENUMBRA_GRID` 默认 `8` 像素）。可用 `ACG_ADAPTIVE_MODE=luminance|variance` 启用独立 pilot 驱动的 tile 级均值亮度/方差自适应采样（`ACG_ADAPTIVE_PILOT_SPP` 默认 `2`，`ACG_ADAPTIVE_TILE` 默认 `16`，总平均采样数包含 pilot 预算）。序列渲染可用 `ACG_TEMPORAL_SHADOW_WINDOW=W`（`W>1`）启用基于保守球运动包络的跨帧台布直接阴影可见性复用（可选 `ACG_TEMPORAL_SHADOW_BATCH=1` 预计算批次包络，`ACG_TEMPORAL_SEED_ROTATE=1` 对照重复样本的持久噪声）。降噪对照可用 `ACG_SVGF=1`（标准 Schied 2017 SVGF）或 `ACG_SVGF=2`（带 3×3 同材质方差裁剪抑制移动阴影拖影），`ACG_SVGF_LEVELS` 默认 `4`，`ACG_SVGF_KERNEL` 可选 `5`（默认 5×5 B3-spline）或 `3`（紧凑 3×3 核，滤波耗时再降约一半且误差更低）。
- [`check_soft_intervals.cpp`](check_soft_intervals.cpp)：几何和光照回归，覆盖袋口、木轨接缝、遮挡和软阴影积分。

## 实测结果

- 上述 **1080p、48 spp 成片**在 H100 上的单帧中位耗时约 **1.19 秒**（含 PPM 写盘，不含编码）。这是离线渲染，不是 30 FPS 实时运行。
- 两帧同场景对照中，48 spp 相比 24 spp 的全图 sRGB RMSE 约低 **21%**，参考为独立随机种子的 128 spp 图像；试过的轻量双边滤波使全图误差略升，未用于成片。
- 在较早的 H100 高采样对照中，逐帧重建球体 BVH 比线扫的配对整帧耗时低约 **9–12%**（1080p、8 spp），两种方法的对照帧逐字节一致。这个对照与成片使用的是不同版本。

详见 [中期蓝图算法优化与消融报告](.agents/docs/blueprint-optimizations.md)、[H100 实验与成片记录](.agents/docs/h100-hybrid-sampling.md)、[早期基线](EXPERIMENTS.md) 和 [项目设计计划](PLAN.md)。实验记录中的 `outputs/` 是本地生成目录，不随仓库分发。

本仓库公开供查看，未附带开源许可证。
