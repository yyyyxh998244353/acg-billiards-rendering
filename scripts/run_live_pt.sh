#!/usr/bin/env bash
set -euo pipefail

# One-command real-time Wave-10 path-tracing builder & live server launcher.
# Supports:
#   ./scripts/run_live_pt.sh mac  [--scene canonical|lhf] [--preset fast|balanced|hq] [--res WxH] [--bvh scan|sah] [--pca on|off] [--denoise on|off] [--port N]
#   ./scripts/run_live_pt.sh h100 [--scene canonical|lhf] [--preset fast|balanced|hq] [--res WxH] [--bvh scan|sah] [--pca on|off] [--denoise on|off] [--port N]

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

usage() {
  cat <<'EOF'
Usage: ./scripts/run_live_pt.sh <mac|h100> [options]

Targets:
  mac         Build multi-core CPU OpenMP Wave-10 path tracer (default 960x540; works on macOS & Linux CPU)
  h100        Build CUDA sm_90 path tracer matching benchmark flags (-DACG_CUDA_MIN_BLOCKS=2 -Xcompiler -fopenmp)

Options:
  --scene canonical|lhf     Scene profile (default: canonical; lhf = 4-glass + 4 physical LED rails PBR Final)
  --preset fast|balanced|hq Quality preset (default: balanced)
  --res WxH                 Output resolution (default: 960x540 on mac, 1280x720 on h100)
  --bvh scan|sah            Ball intersection traversal (default: scan on mac, sah on h100)
  --pca on|off              Online local-light PCA sparse felt acceleration (default: off on mac, on on h100)
  --denoise on|off          Initial denoiser state (default: on = SVGF; off = raw MC noise)
  --host ADDR               HTTP bind address (default: 127.0.0.1)
  --port N                  HTTP port (default: 8765)
  --pt-env ACG_KEY=VAL      [debug] Repeatable runtime ACG_* env override forwarded to live_server.py
  --bootstrap-cuda          (h100 only) Auto-download official NVIDIA CUDA 12.8 redist + Pillow JPEG wheel if absent
  --build-only              Compile and verify --print-build-info, then exit without starting HTTP server
  --rebuild                 Force recompilation even if cached binary is up to date
  -h, --help                Show this help message
EOF
}

if [[ $# -lt 1 ]]; then
  usage >&2
  exit 2
fi

TARGET="$1"
shift
if [[ "$TARGET" == "-h" || "$TARGET" == "--help" ]]; then
  usage
  exit 0
fi
if [[ "$TARGET" != "mac" && "$TARGET" != "h100" ]]; then
  echo "ERROR: first argument must be 'mac' or 'h100' (got '$TARGET')" >&2
  usage >&2
  exit 2
fi

SCENE="canonical"
PRESET="balanced"
RES=""
BVH=""
PCA=""
DENOISE="on"
HOST="127.0.0.1"
PORT="8765"
BUILD_ONLY=0
REBUILD=0
BOOTSTRAP_CUDA=0
PT_ENV_ARGS=()

require_opt_arg() {
  if [[ "$2" -lt 2 ]]; then
    echo "ERROR: option '$1' requires an argument" >&2
    usage >&2
    exit 2
  fi
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --scene)
      require_opt_arg "$1" "$#"
      SCENE="$2"
      shift 2
      ;;
    --preset)
      require_opt_arg "$1" "$#"
      PRESET="$2"
      shift 2
      ;;
    --res)
      require_opt_arg "$1" "$#"
      RES="$2"
      shift 2
      ;;
    --bvh)
      require_opt_arg "$1" "$#"
      BVH="$2"
      shift 2
      ;;
    --pca)
      require_opt_arg "$1" "$#"
      PCA="$2"
      shift 2
      ;;
    --denoise)
      require_opt_arg "$1" "$#"
      DENOISE="$2"
      shift 2
      ;;
    --host)
      require_opt_arg "$1" "$#"
      HOST="$2"
      shift 2
      ;;
    --port)
      require_opt_arg "$1" "$#"
      PORT="$2"
      shift 2
      ;;
    --pt-env)
      require_opt_arg "$1" "$#"
      PT_ENV_ARGS+=("--pt-env" "$2")
      shift 2
      ;;
    --bootstrap-cuda)
      BOOTSTRAP_CUDA=1
      shift
      ;;
    --build-only)
      BUILD_ONLY=1
      shift
      ;;
    --rebuild)
      REBUILD=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "ERROR: unknown option '$1'" >&2
      usage >&2
      exit 2
      ;;
  esac
done

case "$SCENE" in
  canonical) LHF_FLAG=0 ;;
  lhf)       LHF_FLAG=1 ;;
  *) echo "ERROR: --scene must be 'canonical' or 'lhf'" >&2; exit 2 ;;
esac
case "$PRESET" in
  fast|balanced|hq) ;;
  *) echo "ERROR: --preset must be 'fast', 'balanced', or 'hq'" >&2; exit 2 ;;
esac
if [[ -z "$BVH" ]]; then
  if [[ "$TARGET" == "h100" ]]; then
    BVH="sah"
  else
    BVH="scan"
  fi
fi
if [[ -z "$PCA" ]]; then
  if [[ "$TARGET" == "h100" ]]; then
    PCA="on"
  else
    PCA="off"
  fi
fi
case "$BVH" in
  scan|sah) ;;
  *) echo "ERROR: --bvh must be 'scan' or 'sah'" >&2; exit 2 ;;
esac
case "$PCA" in
  on|off) ;;
  *) echo "ERROR: --pca must be 'on' or 'off'" >&2; exit 2 ;;
esac
case "$DENOISE" in
  on|off) ;;
  *) echo "ERROR: --denoise must be 'on' or 'off'" >&2; exit 2 ;;
esac

if [[ -z "$RES" ]]; then
  if [[ "$TARGET" == "h100" ]]; then
    RES="1280x720"
  else
    RES="960x540"
  fi
fi
if [[ ! "$RES" =~ ^([0-9]+)x([0-9]+)$ ]]; then
  echo "ERROR: --res must have format WxH (e.g. 960x540 or 1280x720), got '$RES'" >&2
  exit 2
fi
WIDTH="${BASH_REMATCH[1]}"
HEIGHT="${BASH_REMATCH[2]}"

GIT_SHA="$(git -C "$REPO_ROOT" rev-parse --short HEAD 2>/dev/null || echo unknown)"
if git -C "$REPO_ROOT" status --porcelain --untracked-files=no 2>/dev/null | grep -q .; then
  GIT_DIRTY=1
else
  GIT_DIRTY=0
fi

SAFE_USER="$(id -un 2>/dev/null | tr -cd 'A-Za-z0-9_-' || echo user)"
CUDA_ARCH="${ACG_CUDA_ARCH:-sm_90}"
CUDA_MIN_BLOCKS="${ACG_CUDA_MIN_BLOCKS:-2}"
CUDA_CACHE="${ACG_CUDA_CACHE:-${HOME}/.cache/acg-cuda12}"
EXTRA_NVCC_FLAGS=()
EXTRA_NVCC_TAG=""
if [[ -n "${ACG_EXTRA_NVCC_FLAGS:-}" ]]; then
  read -r -a EXTRA_NVCC_FLAGS <<< "${ACG_EXTRA_NVCC_FLAGS}"
  EXTRA_HASH="$(python3 -c 'import hashlib, sys; print(hashlib.sha256(sys.argv[1].encode()).hexdigest()[:8])' "${ACG_EXTRA_NVCC_FLAGS}" 2>/dev/null || printf '%s' "${ACG_EXTRA_NVCC_FLAGS}" | cksum | awk '{print $1}')"
  EXTRA_NVCC_TAG="_xf${EXTRA_HASH}"
fi
PY_TAG="$(python3 -c 'import platform, sys; print(f"cp{sys.version_info.major}{sys.version_info.minor}-{platform.machine().lower()}")' 2>/dev/null || echo py)"
PYDEPS_CACHE="${CUDA_CACHE}/pydeps/${PY_TAG}"
if [[ "$TARGET" == "h100" ]]; then
  CACHE_TAG="${CUDA_ARCH}_mb${CUDA_MIN_BLOCKS}${EXTRA_NVCC_TAG}_${GIT_SHA}_d${GIT_DIRTY}"
  BIN_CACHE_DIR="${CUDA_CACHE}/bin_cache"
  mkdir -p "$BIN_CACHE_DIR"
  BIN_PATH="${BIN_CACHE_DIR}/render_live_${SAFE_USER}_${TARGET}_${SCENE}_${CACHE_TAG}"
else
  HOST_ARCH="$(uname -m | tr -cd 'A-Za-z0-9_-')"
  OMP_PREFIX=""
  OMP_TAG="omp0"
  if [[ "$(uname -s)" == "Darwin" ]]; then
    for cand in /opt/homebrew/opt/libomp /usr/local/opt/libomp; do
      if [[ -f "${cand}/include/omp.h" && -d "${cand}/lib" ]]; then
        OMP_PREFIX="$cand"
        OMP_TAG="omp1"
        break
      fi
    done
  else
    OMP_TAG="omp1"
  fi
  CACHE_TAG="${HOST_ARCH}_${OMP_TAG}_${GIT_SHA}_d${GIT_DIRTY}"
  BIN_PATH="/tmp/render_live_${SAFE_USER}_${TARGET}_${SCENE}_${CACHE_TAG}"
fi

needs_build() {
  if [[ "$REBUILD" -eq 1 || ! -x "$BIN_PATH" ]]; then
    return 0
  fi
  local src
  for src in "${REPO_ROOT}/render.cu" "${REPO_ROOT}"/*.h "${REPO_ROOT}"/*.cuh; do
    if [[ -f "$src" && "$src" -nt "$BIN_PATH" ]]; then
      return 0
    fi
  done
  return 1
}

if needs_build; then
  SAFE_HOST="$(hostname -s 2>/dev/null | tr -cd 'A-Za-z0-9_-' || true)"
  SAFE_HOST="${SAFE_HOST:-host}"
  TMP_BIN="${BIN_PATH}.tmp.${SAFE_HOST}.$$"
  trap 'rm -f "$TMP_BIN"' EXIT
  if [[ "$TARGET" == "mac" ]]; then
    ARCH_FLAGS=()
    OMP_FLAGS=()
    LD_LIBS=()
    CXX_BIN="clang++"
    if [[ "$(uname -s)" == "Darwin" ]]; then
      if [[ "$(uname -m)" == "arm64" ]]; then
        ARCH_FLAGS+=("-mcpu=native")
      else
        ARCH_FLAGS+=("-march=native")
      fi
      if [[ -n "$OMP_PREFIX" ]]; then
        OMP_FLAGS+=("-Xpreprocessor" "-fopenmp" "-I${OMP_PREFIX}/include" "-L${OMP_PREFIX}/lib" "-lomp" "-Wl,-rpath,${OMP_PREFIX}/lib")
        echo "[run_live_pt] Building macOS OpenMP CPU path tracer (scene=${SCENE}, sha=${GIT_SHA}, libomp=${OMP_PREFIX})..."
      else
        echo "[run_live_pt] WARNING: Homebrew libomp not found; building single-threaded CPU binary. Run 'brew install libomp' for multi-core real-time FPS." >&2
      fi
    else
      CXX_BIN="${CXX:-g++}"
      ARCH_FLAGS+=("-march=native")
      OMP_FLAGS+=("-fopenmp")
      LD_LIBS+=("-lrt")
      echo "[run_live_pt] Building Linux OpenMP CPU path tracer (scene=${SCENE}, sha=${GIT_SHA}, cxx=${CXX_BIN})..."
    fi
    "$CXX_BIN" -O3 -std=c++17 "${ARCH_FLAGS[@]}" \
      "-DACG_SCENE_LHF=${LHF_FLAG}" \
      "-DACG_GIT_SHA=\"${GIT_SHA}\"" \
      "-DACG_GIT_DIRTY=${GIT_DIRTY}" \
      ${OMP_FLAGS[@]+"${OMP_FLAGS[@]}"} \
      -x c++ "${REPO_ROOT}/render.cu" -o "$TMP_BIN" \
      ${LD_LIBS[@]+"${LD_LIBS[@]}"}
  else
    NVCC_BIN="${NVCC:-$(command -v nvcc || true)}"
    if [[ -z "$NVCC_BIN" ]]; then
      for cand in \
        "${CUDA_HOME:-/usr/local/cuda}/bin/nvcc" \
        "${CUDA_CACHE}/bin/nvcc" \
        "/tmp/acg-cuda12-${SAFE_USER}/bin/nvcc" \
        /usr/local/cuda/bin/nvcc \
        /usr/local/cuda-*/bin/nvcc \
        /opt/cuda/bin/nvcc; do
        if [[ -x "$cand" ]]; then
          NVCC_BIN="$cand"
          break
        fi
      done
    fi
    if [[ -z "$NVCC_BIN" && "$BOOTSTRAP_CUDA" -eq 1 ]]; then
      echo "[run_live_pt] Bootstrapping official NVIDIA CUDA 12.8.93 redist toolkit into ${CUDA_CACHE}..."
      mkdir -p "$CUDA_CACHE"
      REDIST_BASE="https://developer.download.nvidia.com/compute/cuda/redist"
      for rel in \
        cuda_nvcc/linux-x86_64/cuda_nvcc-linux-x86_64-12.8.93-archive.tar.xz \
        cuda_cudart/linux-x86_64/cuda_cudart-linux-x86_64-12.8.90-archive.tar.xz \
        cuda_cccl/linux-x86_64/cuda_cccl-linux-x86_64-12.8.90-archive.tar.xz; do
        echo "[run_live_pt]   fetching ${rel}..."
        curl -fSL "${REDIST_BASE}/${rel}" | tar -xJf - --strip-components=1 -C "$CUDA_CACHE"
      done
      if [[ -x "${CUDA_CACHE}/bin/nvcc" ]]; then
        NVCC_BIN="${CUDA_CACHE}/bin/nvcc"
      fi
    fi
    if [[ -z "$NVCC_BIN" ]]; then
      echo "ERROR: nvcc not found. Pass --bootstrap-cuda (downloads official CUDA 12.8 into ${CUDA_CACHE}) or set NVCC=/path/to/nvcc." >&2
      exit 1
    fi
    CUDA_ROOT_DIR="$(cd "$(dirname "$NVCC_BIN")/.." && pwd)"
    CUDA_INC_FLAGS=()
    CUDA_LIB_FLAGS=()
    [[ -d "${CUDA_ROOT_DIR}/include" ]] && CUDA_INC_FLAGS+=("-I${CUDA_ROOT_DIR}/include")
    [[ -d "${CUDA_ROOT_DIR}/include/cccl" ]] && CUDA_INC_FLAGS+=("-I${CUDA_ROOT_DIR}/include/cccl")
    [[ -d "${CUDA_ROOT_DIR}/lib64" ]] && CUDA_LIB_FLAGS+=("-L${CUDA_ROOT_DIR}/lib64")
    [[ -d "${CUDA_ROOT_DIR}/lib" ]] && CUDA_LIB_FLAGS+=("-L${CUDA_ROOT_DIR}/lib")
    echo "[run_live_pt] Building CUDA (${CUDA_ARCH}, mb=${CUDA_MIN_BLOCKS}, OpenMP host${ACG_EXTRA_NVCC_FLAGS:+, extra=${ACG_EXTRA_NVCC_FLAGS}}) Wave-10 path tracer (scene=${SCENE}, sha=${GIT_SHA}, nvcc=${NVCC_BIN})..."
    NVCC_CMD=(
      "$NVCC_BIN" -O3 -std=c++17 "-arch=${CUDA_ARCH}" --use_fast_math
      -Xcompiler -fopenmp
    )
    if [[ ${#CUDA_INC_FLAGS[@]} -gt 0 ]]; then
      NVCC_CMD+=("${CUDA_INC_FLAGS[@]}")
    fi
    if [[ ${#CUDA_LIB_FLAGS[@]} -gt 0 ]]; then
      NVCC_CMD+=("${CUDA_LIB_FLAGS[@]}")
    fi
    NVCC_CMD+=(
      "-DACG_CUDA_MIN_BLOCKS=${CUDA_MIN_BLOCKS}"
      "-DACG_CUDA_FAST_MATH=1"
      "-DACG_CUDA_ARCH_STR=\"${CUDA_ARCH}\""
      "-DACG_GIT_SHA=\"${GIT_SHA}\""
      "-DACG_GIT_DIRTY=${GIT_DIRTY}"
      "-DACG_SCENE_LHF=${LHF_FLAG}"
    )
    if [[ ${#EXTRA_NVCC_FLAGS[@]} -gt 0 ]]; then
      NVCC_CMD+=("${EXTRA_NVCC_FLAGS[@]}")
    fi
    NVCC_CMD+=("${REPO_ROOT}/render.cu" -o "$TMP_BIN" -lrt)
    "${NVCC_CMD[@]}"
  fi
  mv -f "$TMP_BIN" "$BIN_PATH"
  trap - EXIT
fi

BUILD_INFO="$("$BIN_PATH" --print-build-info)"
echo "[run_live_pt] Binary ready: ${BIN_PATH}"
echo "[run_live_pt] Build info:   ${BUILD_INFO}"

if [[ "$TARGET" == "h100" && "$BOOTSTRAP_CUDA" -eq 1 ]] && ! python3 -c "from PIL import Image" >/dev/null 2>&1; then
  if [[ ! -d "${PYDEPS_CACHE}/PIL" ]] || ! PYTHONPATH="${PYDEPS_CACHE}${PYTHONPATH:+:${PYTHONPATH}}" python3 -c "from PIL import Image" >/dev/null 2>&1; then
    echo "[run_live_pt] Bootstrapping official Pillow (${PY_TAG}) manylinux wheel into ${PYDEPS_CACHE}..."
    mkdir -p "$(dirname "$PYDEPS_CACHE")"
    if ! python3 - "$PYDEPS_CACHE" <<'PY'
import hashlib, io, json, os, platform, shutil, stat, subprocess, sys, urllib.request, zipfile
from pathlib import Path

target = Path(sys.argv[1])
tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
arch = platform.machine().lower()
data = json.loads(urllib.request.urlopen("https://pypi.org/pypi/pillow/json", timeout=15).read())
cands = [
    u for u in data["urls"]
    if f"{tag}-{tag}-manylinux" in u["filename"] and f"{arch}.whl" in u["filename"]
]
if not cands:
    raise RuntimeError(f"no {tag} {arch} manylinux wheel found for pillow")
# Prefer widest glibc compatibility (manylinux_2_17 / manylinux2014) before newer baselines.
cands.sort(key=lambda u: (0 if ("manylinux_2_17" in u["filename"] or "manylinux2014" in u["filename"]) else 1, u["filename"]))
pick = cands[0]
raw = urllib.request.urlopen(pick["url"], timeout=30).read()
expected_sha = (pick.get("digests") or {}).get("sha256", "")
if expected_sha and hashlib.sha256(raw).hexdigest().lower() != expected_sha.lower():
    raise RuntimeError("pillow wheel sha256 mismatch")

stage = target.parent / f".{target.name}.tmp.{os.getpid()}"
if stage.exists():
    shutil.rmtree(stage)
stage.mkdir(parents=True, exist_ok=True)
try:
    with zipfile.ZipFile(io.BytesIO(raw)) as zf:
        stage_real = stage.resolve()
        for info in zf.infolist():
            mode = (info.external_attr >> 16) & 0o170000
            if mode == stat.S_IFLNK:
                raise RuntimeError(f"refusing symlink entry in wheel: {info.filename}")
            rel = Path(info.filename)
            if rel.is_absolute() or ".." in rel.parts:
                raise RuntimeError(f"unsafe path in wheel: {info.filename}")
            dest = (stage_real / rel).resolve()
            if stage_real != dest and stage_real not in dest.parents:
                raise RuntimeError(f"path escapes staging dir: {info.filename}")
        zf.extractall(stage_real)
    # Verify compiled _imaging extension loads cleanly before atomic publish.
    env = dict(os.environ)
    env["PYTHONPATH"] = str(stage_real) + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    subprocess.run([sys.executable, "-c", "from PIL import Image"], env=env, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if target.exists():
        old = target.parent / f".{target.name}.old.{os.getpid()}"
        if old.exists():
            shutil.rmtree(old)
        try:
            target.rename(old)
            stage.rename(target)
            shutil.rmtree(old, ignore_errors=True)
        except Exception:
            if not target.exists() and old.exists():
                old.rename(target)
            raise
    else:
        stage.rename(target)
finally:
    if stage.exists():
        shutil.rmtree(stage, ignore_errors=True)
PY
    then
      echo "[run_live_pt] WARNING: Pillow bootstrap failed; BMP fallback (~2.7 MB/frame) will be used." >&2
    fi
  fi
fi

if [[ "$BUILD_ONLY" -eq 1 ]]; then
  exit 0
fi

# Ensure Pillow (PIL.Image) is available for ~140 KB JPEG frames instead of 2.7 MB BMP fallback.
PY_RUNNER=(python3)
if python3 -c "from PIL import Image" >/dev/null 2>&1; then
  echo "[run_live_pt] Transport: JPEG (system Pillow)"
elif [[ -d "${PYDEPS_CACHE}/PIL" ]] && PYTHONPATH="${PYDEPS_CACHE}${PYTHONPATH:+:${PYTHONPATH}}" python3 -c "from PIL import Image" >/dev/null 2>&1; then
  export PYTHONPATH="${PYDEPS_CACHE}${PYTHONPATH:+:${PYTHONPATH}}"
  echo "[run_live_pt] Transport: JPEG (cached Pillow in ${PYDEPS_CACHE})"
else
  UV_BIN="$(command -v uv || true)"
  if [[ -z "$UV_BIN" ]]; then
    for cand in /opt/homebrew/bin/uv /usr/local/bin/uv "${HOME}/.local/bin/uv"; do
      if [[ -x "$cand" ]]; then
        UV_BIN="$cand"
        break
      fi
    done
  fi
  if [[ -n "$UV_BIN" ]] && "$UV_BIN" run --no-project --quiet --with pillow python3 -c "from PIL import Image" >/dev/null 2>&1; then
    PY_RUNNER=("$UV_BIN" run --no-project --quiet --with pillow python3)
    echo "[run_live_pt] Transport: JPEG (auto Pillow via ${UV_BIN})"
  else
    echo "[run_live_pt] WARNING: Pillow (PIL.Image) not available; falling back to uncompressed BMP (~2.7 MB/frame at 720p, slow over SSH tunnels)." >&2
    echo "[run_live_pt]          Install pillow (or pass --bootstrap-cuda on h100 / ensure uv online on mac) for ~140 KB JPEG streaming." >&2
  fi
fi

if [[ "$TARGET" == "h100" ]]; then
  export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
  NODE_HOST="$(hostname -s 2>/dev/null || uname -n)"
  LOCAL_TUNNEL_PORT="8766"
  if [[ "$PORT" != "8765" ]]; then
    LOCAL_TUNNEL_PORT="$PORT"
  fi
  echo "[run_live_pt] Tip: allocate --cpus-per-task=8 (e.g. srun --gres=gpu:h100:1 -c 8 -w ${NODE_HOST}) so the 2-stage async JPEG encoder never contends with OpenMP."
  echo "[run_live_pt] H100 SSH tunnel from your MacBook (avoids local Mac :8765 port collision):"
  echo "  ssh -N -J i1 -L ${LOCAL_TUNNEL_PORT}:127.0.0.1:${PORT} ${NODE_HOST}"
  echo "[run_live_pt] Then open: http://127.0.0.1:${LOCAL_TUNNEL_PORT}/"
else
  echo "[run_live_pt] Open in browser: http://${HOST}:${PORT}/"
  echo "[run_live_pt] Tip: press 'D' or click '降噪: Wave-10 SVGF' to toggle Raw MC noise <-> Wave-10 SVGF live."
fi

CMD=(
  "${PY_RUNNER[@]}" "${REPO_ROOT}/live_server.py"
  --engine pt
  --host "$HOST"
  --port "$PORT"
  --pt-bin "$BIN_PATH"
  --pt-preset "$PRESET"
  --pt-width "$WIDTH"
  --pt-height "$HEIGHT"
  --pt-bvh "$BVH"
  --pt-pca "$PCA"
  --pt-denoise "$DENOISE"
)
if [[ ${#PT_ENV_ARGS[@]} -gt 0 ]]; then
  CMD+=("${PT_ENV_ARGS[@]}")
fi
exec "${CMD[@]}"
