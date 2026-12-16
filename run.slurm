#!/bin/bash -l
#SBATCH --job-name=acg-stages
#SBATCH --partition=compute
#SBATCH --nodelist=i5
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=4G
#SBATCH --time=00:10:00

# Submit from the directory containing render.cu and scene.h. WIDTH, HEIGHT,
# SPP and SCENE_TIME can be changed together for all three comparisons.
set -euo pipefail
if [[ ${ACG_GPU_ALLOCATION_APPROVED:-} != yes ]]; then
    echo 'GPU execution requires explicit allocation approval; compile offline otherwise.' >&2
    exit 2
fi
src=${SLURM_SUBMIT_DIR:?requires Slurm}
job_dir="$src/runs/${SLURM_JOB_ID:?}"
mkdir -p "$src/runs"
mkdir "$job_dir"             # Never overwrite evidence from a previous run.
cd "$job_dir"
exec > >(tee job.log) 2>&1
width=${WIDTH:-960}; height=${HEIGHT:-540}; spp=${SPP:-32}; time=${SCENE_TIME:-0}
printf 'job_dir=%s\njob_id=%s\nnode=%s\nstart_utc=%s\ncuda_visible_devices=%s\n' \
    "$job_dir" "$SLURM_JOB_ID" "$(hostname)" "$(date -u +%FT%TZ)" "${CUDA_VISIBLE_DEVICES:-unset}"
printf 'width=%s height=%s spp=%s scene_time=%s\n' "$width" "$height" "$spp" "$time"
printf '%s\n' 'exposure=1 tonemap=per-channel-Reinhard encoding=sRGB/P6 seed_base=0x63d83595'
sources=(render.cu scene.h ball_finishes.h primary_sampling.h felt_pyramid.h ball_bvh.h sequence.h interpolate.h adaptive_sampling.h temporal_shadow.h svgf.h launch_map.h svgf_cuda.cuh soft_intervals.h penumbra_grid.h far_rail_filter.h indirect_cv.h topic1_extras.h physics.py)
for source in "${sources[@]}"; do cp -- "$src/$source" .; done
cp -- "$0" run.slurm
sha256sum "${sources[@]}" run.slurm > sources.sha256
python3 physics.py . | tee physics.log
sha256sum before.txt after.txt > snapshots.sha256
nvidia-smi --query-gpu=index,name,uuid,driver_version,memory.total --format=csv

# Prefer the chosen module or explicit compiler; many nodes install the
# toolkit under /usr/local without including nvcc on the batch PATH.
if [[ -n ${CUDA_MODULE:-} ]]; then module load "$CUDA_MODULE"; fi
nvcc=${NVCC:-nvcc}
if [[ -z ${NVCC:-} ]] && ! command -v nvcc >/dev/null; then
    for candidate in "${CUDA_HOME:-/usr/local/cuda}/bin/nvcc" /usr/local/cuda/bin/nvcc /usr/local/cuda-*/bin/nvcc /opt/cuda/bin/nvcc; do
        if [[ -x $candidate ]]; then nvcc=$candidate; break; fi
    done
fi
if ! command -v "$nvcc" >/dev/null; then
    echo 'nvcc not found on the allocated node; select a toolkit with CUDA_MODULE or NVCC.' >&2
    exit 1
fi
command -v "$nvcc"
"$nvcc" --version
build=("$nvcc" -O3 -std=c++17 "-arch=${CUDA_ARCH:-sm_90}" render.cu -o render)
printf 'build:'; printf ' %q' "${build[@]}"; printf '\n'
"${build[@]}"

names=(point materials area)
for stage in 0 1 2; do
    for snapshot in before after; do
        stem="stage${stage}_${names[$stage]}_${snapshot}"
        cmd=(env -u ACG_TIMING_ONLY -u ACG_CUDA_TIMING -u ACG_CUDA_SVGF -u ACG_SAMPLE_SEED -u ACG_LOCAL_SPP -u ACG_LOCAL_CORE_SPP -u ACG_GLASS_SPP -u ACG_GLASS_HALO_SPP -u ACG_BACKGROUND_SPP -u ACG_RANDOM_LIGHT -u ACG_LOCAL_SOBOL -u ACG_RAIL_SOBOL -u ACG_BED_SPP -u ACG_FELT_CACHE -u ACG_FELT_LOCAL_SPP -u ACG_INTERPOLATE -u ACG_BVH -u ACG_BVH_SAH -u ACG_PRIMARY_SOBOL -u ACG_FELT_PREVIEW_FILTER -u ACG_RAIL_SPP -u ACG_FAR_RAIL_SPP -u ACG_FAR_RAIL_FILTER -u ACG_BVH_OVERLAP_THRESHOLD -u ACG_ANALYTIC_MODE -u ACG_PENUMBRA_GRID -u ACG_PENUMBRA_CLIP -u ACG_ADAPTIVE_MODE -u ACG_ADAPTIVE_PILOT_SPP -u ACG_ADAPTIVE_TILE -u ACG_ADAPTIVE_DUMP -u ACG_TEMPORAL_SHADOW_WINDOW -u ACG_TEMPORAL_SHADOW_BATCH -u ACG_TEMPORAL_SEED_ROTATE -u ACG_SVGF -u ACG_SVGF_LEVELS -u ACG_SVGF_KERNEL -u ACG_RR_START -u ACG_RR_MODE -u ACG_INDIRECT_NEE -u ACG_PRIMARY_NEE -u ACG_RT_ADAPTIVE -u ACG_RT_GLASS_SPP -u ACG_GLASS_SPLIT -u ACG_RT_GLASS_HALO -u ACG_RT_BALL_SPP -u ACG_RT_BALL_HALO -u ACG_RT_STATIC_BALL_SPP -u ACG_RT_BALL_ADAPT -u ACG_AREA_STRATIFY -u ACG_FLUX_NEE -u ACG_UNOCC_AREA_SPP -u ACG_UNOCC_TIMBER -u ACG_UNOCC_CUSHION -u ACG_UNOCC_FLOOR -u ACG_ANALYTIC_AREA_CV -u ACG_INDIRECT_CV -u ACG_ANALYTIC_STRATIFY -u ACG_STBN -u ACG_BOUNCE_STBN -u ACG_SVGF_FP16 -u ACG_SVGF_SEPARABLE -u ACG_SVGF_STEP_BASE -u ACG_SVGF_STATIC_CAP -u ACG_SVGF_STATIC_PENUMBRA -u ACG_SVGF_STATIC_ALPHA_MIN -u ACG_SVGF_ADAPTIVE_LEVELS -u ACG_SVGF_DIRECT_SPLIT -u ACG_SVGF_SPEC_DEMOD -u ACG_SVGF_GLASS_TEMPORAL -u ACG_SVGF_BALL_TEMPORAL -u ACG_SVGF_BALL_REPROJ -u ACG_RT_AMORTIZE -u ACG_RT_DISOCCLUDE -u ACG_RT_WAKE_SPP -u ACG_CAMERA_VIEW -u ACG_DOF_PINHOLE -u ACG_DOF_APERTURE -u ACG_EXTRAS_NO_AA -u ACG_EXTRAS_OPAQUE_MASK -u ACG_EXTRAS_FLAT -u ACG_EXTRAS_NO_REFRACT -u ACG_LIGHT_MASK -u ACG_PRINCIPLED -u ACG_MIPMAP -u ACG_MIPMAP_L0 -u ACG_MIS_ABLATE -u ACG_VOL_HOMO -u ACG_VOL_INHOMO -u ACG_SSS -u ACG_DISPERSION -u ACG_HDR_ENV -u ACG_TOON -u ACG_MOTION_INTERP -u ACG_CUDA_SAMPLE_SPLIT
             ./render "$stage" "$width" "$height" "$spp" "$stem.ppm" "$time" "$snapshot.txt")
        printf 'render:'; printf ' %q' "${cmd[@]}"; printf '\n'
        "${cmd[@]}" > "$stem.csv"
        cat "$stem.csv"
        [[ -f timings.csv ]] || printf 'snapshot,%s\n' "$(head -n 1 "$stem.csv")" > timings.csv
        printf '%s,%s\n' "$snapshot" "$(tail -n 1 "$stem.csv")" >> timings.csv
        sha256sum "$stem.ppm" >> images.sha256
    done
done
printf 'end_utc=%s\n' "$(date -u +%FT%TZ)"
