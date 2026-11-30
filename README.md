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

完整材质场景采用随像素足迹衰减的程序高度场。台布和库边包布的交织纹、木轨和地板的木孔、袋衬的颗粒、刷纹金属以及墙面涂层会改变光照法线。球面保留号码与条带，木纹球和编织球的凹凸会随球滚动。近光侧木轨上的两条低托座支撑直径 110 mm 的玻璃镇纸，折射路径落在下面的木轨顶面。

编译时可用 `-DACG_FLAT_SURFACES` 对照凹凸光照，用 `-DACG_NO_REFRACTION` 对照玻璃的镜面反射，用 `-DACG_NO_GLASS` 去掉镇纸。

观察回放材质时用 1280×720、24 spp，渲染阶段设置 `ACG_LOCAL_SPP=64 ACG_BACKGROUND_SPP=10 ACG_LOCAL_SOBOL=1 ACG_RAIL_SOBOL=1 ACG_BVH=rebuild ACG_SAMPLE_SEED=6035729`。拍摄 1080p 细节图时使用 104 spp、球周 144 spp 和桌外 32 spp。凹凸场景通过完整路径计算台布光照。

可在 stage 2 结合 `ACG_GLASS_SPP=352 ACG_RAIL_SOBOL=1` 提高玻璃轮廓和抗锯齿边界的采样预算，并对相机射线的前两次玻璃界面采样分层。木轨使用随板材方向延伸的不规则木纹，并按投影足迹衰减细木孔和凹凸。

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
- [`render.cu`](render.cu) 和 [`ball_bvh.h`](ball_bvh.h)：CPU/CUDA 渲染入口，球体相交加速，以及输出计时。可用 `ACG_BVH=scan|rebuild|refit` 对比线扫、逐帧建树和仅更新包围盒。
- [`check_soft_intervals.cpp`](check_soft_intervals.cpp)：几何和光照回归，覆盖袋口、木轨接缝、遮挡和软阴影积分。

## 实测结果

- 上述 **1080p、48 spp 成片**在 H100 上的单帧中位耗时约 **1.19 秒**（含 PPM 写盘，不含编码）。这是离线渲染，不是 30 FPS 实时运行。
- 两帧同场景对照中，48 spp 相比 24 spp 的全图 sRGB RMSE 约低 **21%**，参考为独立随机种子的 128 spp 图像；试过的轻量双边滤波使全图误差略升，未用于成片。
- 在较早的 H100 高采样对照中，逐帧重建球体 BVH 比线扫的配对整帧耗时低约 **9–12%**（1080p、8 spp），两种方法的对照帧逐字节一致。这个对照与成片使用的是不同版本。

详见 [H100 实验与成片记录](.agents/docs/h100-hybrid-sampling.md)、[早期基线](EXPERIMENTS.md) 和 [项目设计计划](PLAN.md)。实验记录中的 `outputs/` 是本地生成目录，不随仓库分发。

本仓库公开供查看，未附带开源许可证。
