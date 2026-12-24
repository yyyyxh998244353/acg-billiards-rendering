#!/usr/bin/env python3
"""
Full 3-Scene H100 (sm_90) + CPU Branch-Switch Ablation Suite for Unified Online Local-Light PCA Mainline.
Zero external Python dependencies (stdlib + self-compiled C++17 `ppm_eval` helper; optional Pillow for PNGs).

Scenes (all 3 mainline paths):
  - S1_Canon : Canonical 9-ft pocketed table (ACG_SCENE_LHF=0)
  - S2_LHF   : LHF 1.5x balls, 4 glass {1,6,9,14}, 4 edge lights (ACG_SCENE_LHF=1)
  - S3_Glow  : S2 + moving glowing glass core light in ball #1 (ACG_GLASS_CORE_SLOT=1, GAIN=0.22f)

Tracks:
  - Track A : Offline / Medium-SPP (SVGF=0, 32 spp, 640x360 T=20 & 1280x720 T=40, 5 keyframes vs 256-spp GT)
  - Track B : Real-Time (SVGF=2, 1280x720, 60-frame continuous break replay: 10 warmup + 50 measured) + LOO ablations
  - Track C : ptxas -v register/spill parity (PcaActive=false vs true), --live-pipe H100 verification on S1/S2/S3,
              and CPU topic1_extras.h branch switches verification.
"""
import argparse
import csv
import glob
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import statistics
import subprocess
import sys
import time

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
# Optional Pillow from cached pydeps for saving compact PNGs instead of large PPMs
for _pd in glob.glob(str(Path.home() / '.cache' / 'acg-cuda12' / 'pydeps' / '*')):
    if os.path.isdir(_pd) and _pd not in sys.path:
        sys.path.append(_pd)
try:
    from PIL import Image, ImageDraw
except ImportError:
    Image = None
    ImageDraw = None

import live_server
from live_physics import Simulation


PPM_EVAL_CPP = r"""
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

struct Img {
    int w = 0, h = 0;
    std::vector<uint8_t> d;
};

bool load_ppm(const std::string& path, Img& out) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    std::string magic;
    in >> magic;
    if (magic != "P6") return false;
    auto skip_ws = [&]() {
        while (in) {
            int c = in.peek();
            if (c == '#') { std::string line; std::getline(in, line); }
            else if (c == ' ' || c == '\t' || c == '\r' || c == '\n') in.get();
            else break;
        }
    };
    skip_ws(); in >> out.w;
    skip_ws(); in >> out.h;
    skip_ws(); int maxv = 0; in >> maxv;
    if (!in || maxv != 255 || out.w <= 0 || out.h <= 0) return false;
    in.get(); // single whitespace byte
    out.d.resize(static_cast<size_t>(out.w) * out.h * 3);
    in.read(reinterpret_cast<char*>(out.d.data()), static_cast<std::streamsize>(out.d.size()));
    return static_cast<bool>(in);
}

bool save_ppm(const std::string& path, const Img& im) {
    std::ofstream out(path, std::ios::binary);
    if (!out) return false;
    out << "P6\n" << im.w << ' ' << im.h << "\n255\n";
    out.write(reinterpret_cast<const char*>(im.d.data()), static_cast<std::streamsize>(im.d.size()));
    return static_cast<bool>(out);
}

int main(int argc, char** argv) {
    if (argc < 2) return 2;
    const std::string mode = argv[1];
    if (mode == "metrics" && argc == 5) {
        Img im, gt;
        if (!load_ppm(argv[2], im) || !load_ppm(argv[3], gt) || im.w != gt.w || im.h != gt.h) return 1;
        const int tpx = std::atoi(argv[4]);
        const int w = im.w, h = im.h;
        const double inv255 = 1.0 / 255.0;
        double full_s2 = 0.0;
        const size_t nch = im.d.size();
        for (size_t i = 0; i < nch; ++i) {
            const double d = (double(im.d[i]) - double(gt.d[i])) * inv255;
            full_s2 += d * d;
        }
        const double full_rmse = std::sqrt(full_s2 / double(nch));

        const int x0 = (int(w * 0.125) / tpx) * tpx;
        const int x1 = (int(w * 0.875) / tpx) * tpx;
        const int y0 = (int(h * 0.16) / tpx) * tpx;
        const int y1 = (int(h * 0.84) / tpx) * tpx;

        double felt_s2 = 0.0;
        size_t felt_n = 0;
        for (int y = y0; y < y1; ++y) {
            const size_t row = static_cast<size_t>(y) * w * 3;
            for (int x = x0; x < x1; ++x) {
                for (int c = 0; c < 3; ++c) {
                    const double d = (double(im.d[row + x * 3 + c]) - double(gt.d[row + x * 3 + c])) * inv255;
                    felt_s2 += d * d;
                    ++felt_n;
                }
            }
        }
        const double felt_rmse = felt_n ? std::sqrt(felt_s2 / double(felt_n)) : 0.0;

        std::vector<double> tile_rmses;
        for (int ty = y0; ty + tpx <= y1; ty += tpx) {
            for (int tx = x0; tx + tpx <= x1; tx += tpx) {
                double ts2 = 0.0;
                for (int yy = 0; yy < tpx; ++yy) {
                    const size_t row = static_cast<size_t>(ty + yy) * w * 3;
                    for (int xx = 0; xx < tpx; ++xx) {
                        for (int c = 0; c < 3; ++c) {
                            const double d = (double(im.d[row + (tx + xx) * 3 + c]) -
                                              double(gt.d[row + (tx + xx) * 3 + c])) * inv255;
                            ts2 += d * d;
                        }
                    }
                }
                tile_rmses.push_back(std::sqrt(ts2 / double(tpx * tpx * 3)));
            }
        }
        std::sort(tile_rmses.begin(), tile_rmses.end());
        const double worst_tile = tile_rmses.empty() ? 0.0 : tile_rmses.back();
        const double p95_tile = tile_rmses.empty() ? 0.0
            : tile_rmses[std::min(tile_rmses.size() - 1, static_cast<size_t>(0.95 * (tile_rmses.size() - 1)))];

        auto err_at = [&](int y, int x, int c) -> double {
            const size_t idx = (static_cast<size_t>(y) * w + x) * 3 + c;
            return (double(im.d[idx]) - double(gt.d[idx])) * inv255;
        };
        double seam_sum = 0.0, inner_sum = 0.0;
        size_t seam_n = 0, inner_n = 0;
        for (int tx = x0 + tpx; tx < x1; tx += tpx) {
            for (int y = y0; y < y1; ++y) {
                for (int c = 0; c < 3; ++c) {
                    seam_sum += std::fabs(err_at(y, tx, c) - err_at(y, tx - 1, c));
                    inner_sum += std::fabs(err_at(y, tx - 2, c) - err_at(y, tx - 3, c));
                    ++seam_n; ++inner_n;
                }
            }
        }
        for (int ty = y0 + tpx; ty < y1; ty += tpx) {
            for (int x = x0; x < x1; ++x) {
                for (int c = 0; c < 3; ++c) {
                    seam_sum += std::fabs(err_at(ty, x, c) - err_at(ty - 1, x, c));
                    inner_sum += std::fabs(err_at(ty - 2, x, c) - err_at(ty - 3, x, c));
                    ++seam_n; ++inner_n;
                }
            }
        }
        const double seam_mean = seam_n ? (seam_sum / double(seam_n)) : 0.0;
        const double inner_mean = std::max(1e-6, inner_n ? (inner_sum / double(inner_n)) : 1e-6);
        const double seam_ratio = seam_mean / inner_mean;
        std::printf("%.8f %.8f %.8f %.8f %.6f %.8f\n",
                    full_rmse, felt_rmse, worst_tile, p95_tile, seam_ratio, seam_mean);
        return 0;
    }
    if (mode == "l1" && argc == 4) {
        Img a, b;
        if (!load_ppm(argv[2], a) || !load_ppm(argv[3], b) || a.w != b.w || a.h != b.h) return 1;
        double s = 0.0;
        for (size_t i = 0; i < a.d.size(); ++i) s += std::fabs(double(a.d[i]) - double(b.d[i]));
        std::printf("%.8f\n", s / (255.0 * double(a.d.size())));
        return 0;
    }
    if (mode == "mean" && argc == 3) {
        Img a;
        if (!load_ppm(argv[2], a)) return 1;
        double s = 0.0;
        for (uint8_t v : a.d) s += double(v);
        std::printf("%.6f\n", s / (255.0 * double(a.d.size())));
        return 0;
    }
    if (mode == "diff8" && argc == 5) {
        Img a, b;
        if (!load_ppm(argv[2], a) || !load_ppm(argv[3], b) || a.w != b.w || a.h != b.h) return 1;
        Img out{a.w, a.h, std::vector<uint8_t>(a.d.size(), 0)};
        for (size_t i = 0; i < a.d.size(); ++i) {
            const int d = std::abs(int(a.d[i]) - int(b.d[i])) * 8;
            out.d[i] = static_cast<uint8_t>(std::min(255, d));
        }
        return save_ppm(argv[4], out) ? 0 : 1;
    }
    return 2;
}
"""


MAINLINE_TRANSPORT_ENV = {
    'ACG_PRIMARY_NEE': '2',
    'ACG_INDIRECT_NEE': '2',
    'ACG_ANALYTIC_MODE': 'hybrid',
    'ACG_PENUMBRA_CLIP': '1',
    'ACG_UNOCC_AREA_SPP': '2',
    'ACG_GLASS_SPLIT': '3',
    'ACG_FLUX_NEE': '1',
    'ACG_AREA_STRATIFY': '1',
    'ACG_ANALYTIC_STRATIFY': '1',
    'ACG_ANALYTIC_AREA_CV': '2',
    'ACG_UNOCC_TIMBER': '6',
    'ACG_UNOCC_CUSHION': '2',
    'ACG_UNOCC_FLOOR': '2',
    'ACG_STBN': '1',
    'ACG_BOUNCE_STBN': '1',
    'ACG_RR_START': '0',
    'ACG_RR_MODE': '4',
    'ACG_BVH': 'scan',
}

BARE_PT_ENV = {
    'ACG_PRIMARY_NEE': '0',
    'ACG_INDIRECT_NEE': '0',
    'ACG_ANALYTIC_MODE': 'off',
    'ACG_PENUMBRA_CLIP': '0',
    'ACG_UNOCC_AREA_SPP': '0',
    'ACG_GLASS_SPLIT': '0',
    'ACG_FLUX_NEE': '0',
    'ACG_AREA_STRATIFY': '0',
    'ACG_ANALYTIC_STRATIFY': '0',
    'ACG_ANALYTIC_AREA_CV': '0',
    'ACG_UNOCC_TIMBER': '0',
    'ACG_UNOCC_CUSHION': '0',
    'ACG_UNOCC_FLOOR': '0',
    'ACG_STBN': '0',
    'ACG_BOUNCE_STBN': '0',
    'ACG_RR_START': '3',
    'ACG_RR_MODE': '0',
    'ACG_BVH': 'scan',
}

WAVE11_CUDA_BASE_ENV = {
    **live_server.PT_COMMON_ENV,
    **live_server.PT_PRESETS['balanced']['env'],
    'ACG_CUDA_SVGF': '1',
    'ACG_CUDA_SAMPLE_SPLIT': '1',
}

SCENES = [
    {
        'id': 'S1_Canon',
        'label': 'Canonical (Pocketed, 2-Glass)',
        'macros': [],
        'ball_scale': 1.0,
        'table_mode': 'pocketed',
        'glass_slots': (6, 9),
    },
    {
        'id': 'S2_LHF',
        'label': 'LHF (Box 1.5x, 4-Glass, 4-Edge)',
        'macros': ['-DACG_SCENE_LHF=1'],
        'ball_scale': 1.5,
        'table_mode': 'box',
        'glass_slots': (1, 6, 9, 14),
    },
    {
        'id': 'S3_Glow',
        'label': 'LHF Glowing Glass (S2 + Core Light #1)',
        'macros': ['-DACG_SCENE_LHF=1', '-DACG_GLASS_CORE_SLOT=1', '-DACG_GLASS_CORE_GAIN=0.22f'],
        'ball_scale': 1.5,
        'table_mode': 'box',
        'glass_slots': (1, 6, 9, 14),
    },
]


def percentile(vals, pct):
    if not vals:
        return 0.0
    s = sorted(vals)
    pos = (len(s) - 1) * (pct / 100.0)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return s[lo]
    w = pos - lo
    return s[lo] * (1.0 - w) + s[hi] * w


def run_cmd(cmd, env=None, cwd=None, check=True):
    full_env = os.environ.copy()
    if env:
        full_env.update({k: str(v) for k, v in env.items()})
    t0 = time.monotonic()
    p = subprocess.run(
        cmd,
        env=full_env,
        cwd=str(cwd) if cwd else None,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    wall = (time.monotonic() - t0) * 1000.0
    if check and p.returncode != 0:
        raise RuntimeError(
            f'Command failed (rc={p.returncode}): {" ".join(map(str, cmd))}\n'
            f'STDOUT:\n{p.stdout[-1500:]}\nSTDERR:\n{p.stderr[-1500:]}'
        )
    return p.stdout, p.stderr, wall, p.returncode


def find_nvcc():
    candidates = [
        os.environ.get('NVCC'),
        shutil.which('nvcc'),
        str(Path.home() / '.cache' / 'acg-cuda12' / 'bin' / 'nvcc'),
        str(Path(os.environ.get('CUDA_HOME', '/usr/local/cuda')) / 'bin' / 'nvcc'),
        '/usr/local/cuda/bin/nvcc',
        '/opt/cuda/bin/nvcc',
    ]
    candidates.extend(sorted(glob.glob('/usr/local/cuda-*/bin/nvcc'), reverse=True))
    for c in candidates:
        if c and os.path.isfile(c) and os.access(c, os.X_OK):
            return str(Path(c).resolve())
    raise RuntimeError('nvcc not found; install CUDA or set NVCC=/path/to/nvcc')


def parse_ptxas_resources(stderr):
    """Extract per-kernel register, stack frame, spill, and smem counts from `nvcc --ptxas-options=-v`."""
    res = {}
    cur = None
    for line in stderr.splitlines():
        m = re.search(r"Compiling entry function '([^']+)'", line)
        if m:
            cur = m.group(1)
            continue
        if cur and any(k in cur for k in ('render_pixels', 'render_pca_fallback', 'gpu_pca_')):
            if 'Used ' in line and 'registers' in line:
                res.setdefault(cur, {})['regs'] = line.strip()
            elif 'stack frame' in line or 'spill' in line:
                res.setdefault(cur, {})['spills'] = line.strip()
    return res


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while True:
            b = f.read(1 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def parse_render_csv(stdout):
    rows = []
    header = None
    for line in stdout.splitlines():
        if line.startswith('backend,'):
            header = line.split(',')
        elif header and (line.startswith('cuda,') or line.startswith('cpu,')):
            vals = line.split(',')
            if len(vals) == len(header):
                d = dict(zip(header, vals))
                rows.append({
                    'frame': int(d['frame']),
                    'render_ms': float(d['render_ms']),
                    'd2h_ms': float(d['d2h_wall_ms']),
                    'total_ms': float(d['total_wall_ms']),
                    'prepare_ms': float(d['prepare_ms']),
                    'upload_ms': float(d['upload_ms']),
                })
    return rows


def parse_pca_stderr(stderr):
    stats = []
    basis_info = {}
    for line in stderr.splitlines():
        if line.startswith('pca_basis=1'):
            for tok in line.split():
                if '=' in tok:
                    k, v = tok.split('=', 1)
                    basis_info[k] = v
        elif line.startswith('pca_online=1'):
            d = {}
            for tok in line.split():
                if '=' in tok:
                    k, v = tok.split('=', 1)
                    d[k] = v
            stats.append(d)
    return basis_info, stats


def parse_svgf_ms_stderr(stderr):
    vals = []
    for line in stderr.splitlines():
        m = re.search(r'svgf_ms=([0-9.]+)', line)
        if m:
            vals.append(float(m.group(1)))
    return vals


def eval_ppm_metrics(ppm_eval_bin, img_path, gt_path, tile_px):
    out, _, _, _ = run_cmd([str(ppm_eval_bin), 'metrics', str(img_path), str(gt_path), str(tile_px)])
    parts = [float(x) for x in out.strip().split()]
    return {
        'full_rmse': parts[0],
        'felt_rmse': parts[1],
        'worst_tile_rmse': parts[2],
        'p95_tile_rmse': parts[3],
        'seam_ratio': parts[4],
        'seam_jump': parts[5],
    }


def eval_ppm_l1(ppm_eval_bin, a_path, b_path):
    out, _, _, _ = run_cmd([str(ppm_eval_bin), 'l1', str(a_path), str(b_path)])
    return float(out.strip())


def eval_ppm_mean(ppm_eval_bin, a_path):
    out, _, _, _ = run_cmd([str(ppm_eval_bin), 'mean', str(a_path)])
    return float(out.strip())


def save_comparison_grid(out_png, panel_specs):
    """Save 2x2 annotated PNG comparison grid from list of (title, ppm_path)."""
    if Image is None:
        return False
    imgs = [Image.open(str(p)).convert('RGB') for _, p in panel_specs]
    w, h = imgs[0].size
    pad = 24
    cols = 2
    rows = (len(imgs) + 1) // 2
    canvas = Image.new('RGB', (cols * w, rows * (h + pad)), (20, 20, 24))
    draw = ImageDraw.Draw(canvas)
    for idx, ((title, _), im) in enumerate(zip(panel_specs, imgs)):
        r, c = divmod(idx, cols)
        x0, y0 = c * w, r * (h + pad)
        draw.rectangle([x0, y0, x0 + w, y0 + pad], fill=(28, 30, 36))
        draw.text((x0 + 8, y0 + 5), title, fill=(235, 240, 248))
        canvas.paste(im, (x0, y0 + pad))
    canvas.save(str(out_png))
    return True


def generate_sequences(work_dir):
    seq_dir = work_dir / 'sequences'
    seq_dir.mkdir(parents=True, exist_ok=True)
    info = {}
    for key, scale, mode in [('pocketed', 1.0, 'pocketed'), ('box15', 1.5, 'box')]:
        sdir = seq_dir / key
        sdir.mkdir(exist_ok=True)
        sim = Simulation(seed=42, mode='break_replay', ball_scale=scale, table_mode=mode)
        snap_paths = []
        for fi in range(60):
            for _ in range(4):
                sim.advance(1.0 / 240.0)
            snap = sim.snapshot()
            coords = [(0.0, -5.0)] * 16
            for row in snap['balls']:
                idx = int(row[0])
                if 0 <= idx < 16:
                    coords[idx] = (float(row[1]), float(row[2]))
            sp = sdir / f'f_{fi:03d}.txt'
            with open(sp, 'w') as f:
                for x, z in coords:
                    f.write(f'{x:.7f} {z:.7f}\n')
            snap_paths.append(sp)
        info[key] = {'snaps': snap_paths}
    return info


def write_manifest(path, snap_paths, out_paths):
    with open(path, 'w') as f:
        for sp, op in zip(snap_paths, out_paths):
            f.write(f'{sp} {op}\n')


def build_binaries(work_dir, skip_build=False):
    bin_dir = work_dir / 'bin'
    bin_dir.mkdir(parents=True, exist_ok=True)
    bins = {}
    ptxas_file = bin_dir / 'ptxas_resources.json'
    ptxas_info = json.loads(ptxas_file.read_text()) if (skip_build and ptxas_file.exists()) else {}

    nvcc_bin = None
    cuda_flags = []

    for sc in SCENES:
        out_bin = bin_dir / f'render_{sc["id"]}_sm90'
        bins[sc['id']] = out_bin
        if skip_build and out_bin.exists():
            continue
        if nvcc_bin is None:
            nvcc_bin = find_nvcc()
            cuda_root = Path(nvcc_bin).parent.parent
            for inc in (cuda_root / 'include', cuda_root / 'include' / 'cccl'):
                if inc.is_dir():
                    cuda_flags.append(f'-I{inc}')
            for lib in (cuda_root / 'lib64', cuda_root / 'lib'):
                if lib.is_dir():
                    cuda_flags.append(f'-L{lib}')
        cmd = [
            nvcc_bin, '-O3', '-std=c++17', '-arch=sm_90', '--use_fast_math',
            '--ptxas-options=-v',
            '-Xcompiler', '-fopenmp',
            *cuda_flags,
            '-DACG_CUDA_MIN_BLOCKS=2',
            '-DACG_CUDA_ARCH_STR="sm_90"',
            '-DACG_CUDA_FAST_MATH=1',
            *sc['macros'],
            str(REPO_ROOT / 'render.cu'),
            '-o', str(out_bin),
        ]
        print(f'[BUILD] {sc["id"]} CUDA sm_90 ({nvcc_bin}) ...', flush=True)
        _, err, wall, _ = run_cmd(cmd)
        ptxas_info[sc['id']] = parse_ptxas_resources(err)
        print(f'  built {out_bin.name} in {wall/1000:.1f}s', flush=True)
        for k, v in sorted(ptxas_info[sc['id']].items()):
            print(f'    [ptxas] {k}: {v}', flush=True)

    ptxas_file.write_text(json.dumps(ptxas_info, indent=2))

    cpu_bin = bin_dir / 'render_S1_cpu'
    bins['S1_cpu'] = cpu_bin
    if not (skip_build and cpu_bin.exists()):
        extra_cpu = ['-DACG_PACKED_ROOM'] if platform.machine().lower() in ('arm64', 'aarch64') else []
        cmd = [
            'g++', '-O3', '-std=c++17', '-fopenmp', *extra_cpu,
            '-x', 'c++', str(REPO_ROOT / 'render.cu'), '-o', str(cpu_bin),
        ]
        print('[BUILD] S1 CPU (OpenMP, for topic1_extras branch switches) ...', flush=True)
        _, _, wall, _ = run_cmd(cmd)
        print(f'  built {cpu_bin.name} in {wall/1000:.1f}s', flush=True)

    eval_bin = bin_dir / 'ppm_eval'
    bins['ppm_eval'] = eval_bin
    if not (skip_build and eval_bin.exists()):
        src = bin_dir / 'ppm_eval.cpp'
        src.write_text(PPM_EVAL_CPP)
        run_cmd(['g++', '-O3', '-std=c++17', str(src), '-o', str(eval_bin)])
        print('[BUILD] ppm_eval helper OK', flush=True)

    return bins, ptxas_info


def run_track_a(bins, seqs, work_dir, out_dir):
    print('\n================ TRACK A: OFFLINE / MEDIUM-SPP (SVGF=0, 32 spp) ================', flush=True)
    cache_dir = str(work_dir / 'pca_cache')
    ppm_eval = bins['ppm_eval']
    key_indices = [3, 18, 30, 44, 55]
    track_a_rows = []
    parity_checks = {}

    for sc in SCENES:
        sid = sc['id']
        bin_path = bins[sid]
        snaps = seqs['pocketed' if sc['table_mode'] == 'pocketed' else 'box15']['snaps']
        kf_snaps = [snaps[i] for i in key_indices]

        for w, h, tpx in [(640, 360, 20), (1280, 720, 40)]:
            res_tag = f'{w}x{h}'
            res_dir = work_dir / 'track_a' / sid / res_tag
            res_dir.mkdir(parents=True, exist_ok=True)
            print(f'\n--- Track A: {sid} @ {res_tag} (T={tpx}) ---', flush=True)

            # 1) Ground Truth (256 spp unbiased mainline)
            gt_paths = [res_dir / f'gt256_k{i}.ppm' for i in range(len(kf_snaps))]
            gt_man = res_dir / 'gt_manifest.txt'
            write_manifest(gt_man, kf_snaps, gt_paths)
            if not all(p.exists() for p in gt_paths):
                _, _, wall, _ = run_cmd(
                    [str(bin_path), '2', str(w), str(h), '256', '--sequence', str(gt_man)],
                    env={**MAINLINE_TRANSPORT_ENV, 'ACG_PCA_ONLINE': '0'},
                )
                print(f'  GT 256spp ({len(kf_snaps)} frames): wall={wall/1000:.1f}s', flush=True)

            # Warm up PCA basis cache for K in {8, 12, 20} (measured separately as one-time setup)
            for k_val in (8, 12, 20):
                _, err, _, _ = run_cmd(
                    [str(bin_path), '2', str(w), str(h), '2', str(res_dir / f'warm_k{k_val}.ppm'), '0', str(kf_snaps[0])],
                    env={
                        **MAINLINE_TRANSPORT_ENV,
                        'ACG_TIMING_ONLY': '1',
                        'ACG_PCA_ONLINE': '1',
                        'ACG_PCA_K': str(k_val),
                        'ACG_PCA_TILE_PX': str(tpx),
                        'ACG_PCA_CACHE_DIR': cache_dir,
                    },
                )
                binfo, _ = parse_pca_stderr(err)
                print(f'  Basis K={k_val} T={tpx}: tiles={binfo.get("tiles")} cache_hit={binfo.get("cache_hit")} basis_ms={binfo.get("basis_ms")}', flush=True)

            arms = [
                ('A0_BarePT', 32, {**BARE_PT_ENV, 'ACG_PCA_ONLINE': '0'}),
                ('A1_Mainline_PCA0', 32, {**MAINLINE_TRANSPORT_ENV, 'ACG_PCA_ONLINE': '0'}),
                ('A2_PCA_P0_ForceReject', 32, {
                    **MAINLINE_TRANSPORT_ENV, 'ACG_PCA_ONLINE': '1', 'ACG_PCA_K': '12',
                    'ACG_PCA_TILE_PX': str(tpx), 'ACG_PCA_FORCE_MODE': '1', 'ACG_PCA_CACHE_DIR': cache_dir,
                }),
                ('A3_PCA_K12_PRESS_T0', 32, {
                    **MAINLINE_TRANSPORT_ENV, 'ACG_PCA_ONLINE': '1', 'ACG_PCA_K': '12',
                    'ACG_PCA_TILE_PX': str(tpx), 'ACG_PCA_TRIM': '0', 'ACG_PCA_GATE': 'press',
                    'ACG_PCA_GUARD': '1', 'ACG_PCA_TH': '0.065', 'ACG_PCA_CACHE_DIR': cache_dir,
                }),
                ('A4_PCA_K12_PRESS_T3_065', 32, {
                    **MAINLINE_TRANSPORT_ENV, 'ACG_PCA_ONLINE': '1', 'ACG_PCA_K': '12',
                    'ACG_PCA_TILE_PX': str(tpx), 'ACG_PCA_TRIM': '3', 'ACG_PCA_GATE': 'press',
                    'ACG_PCA_GUARD': '1', 'ACG_PCA_TH': '0.065', 'ACG_PCA_CACHE_DIR': cache_dir,
                }),
                ('A5_PCA_K12_PRESS_T3_085', 32, {
                    **MAINLINE_TRANSPORT_ENV, 'ACG_PCA_ONLINE': '1', 'ACG_PCA_K': '12',
                    'ACG_PCA_TILE_PX': str(tpx), 'ACG_PCA_TRIM': '3', 'ACG_PCA_GATE': 'press',
                    'ACG_PCA_GUARD': '1', 'ACG_PCA_TH': '0.085', 'ACG_PCA_CACHE_DIR': cache_dir,
                }),
                ('A6_PCA_Haifeng_K20_InS_G0_T3', 32, {
                    **MAINLINE_TRANSPORT_ENV, 'ACG_PCA_ONLINE': '1', 'ACG_PCA_K': '20',
                    'ACG_PCA_TILE_PX': str(tpx), 'ACG_PCA_TRIM': '3', 'ACG_PCA_GATE': 'insample',
                    'ACG_PCA_GUARD': '0', 'ACG_PCA_TH': '0.060', 'ACG_PCA_CACHE_DIR': cache_dir,
                }),
                ('A7_PCA_K8_PRESS_T3_085', 32, {
                    **MAINLINE_TRANSPORT_ENV, 'ACG_PCA_ONLINE': '1', 'ACG_PCA_K': '8',
                    'ACG_PCA_TILE_PX': str(tpx), 'ACG_PCA_TRIM': '3', 'ACG_PCA_GATE': 'press',
                    'ACG_PCA_GUARD': '1', 'ACG_PCA_TH': '0.085', 'ACG_PCA_CACHE_DIR': cache_dir,
                }),
                ('A8_PCA_K20_PRESS_T3_085', 32, {
                    **MAINLINE_TRANSPORT_ENV, 'ACG_PCA_ONLINE': '1', 'ACG_PCA_K': '20',
                    'ACG_PCA_TILE_PX': str(tpx), 'ACG_PCA_TRIM': '3', 'ACG_PCA_GATE': 'press',
                    'ACG_PCA_GUARD': '1', 'ACG_PCA_TH': '0.085', 'ACG_PCA_CACHE_DIR': cache_dir,
                }),
            ]

            arm_results = {}
            a1_hashes = []
            a2_hashes = []
            keep_ppms = {}

            def run_arm(arm_name, spp_val, env_dict):
                tim_snaps = [kf_snaps[0], kf_snaps[0]] + kf_snaps
                tim_man = res_dir / f'{arm_name}_tim.txt'
                write_manifest(tim_man, tim_snaps, [res_dir / 'dummy.ppm'] * len(tim_snaps))
                out_t, err_t, _, _ = run_cmd(
                    [str(bin_path), '2', str(w), str(h), str(spp_val), '--sequence', str(tim_man)],
                    env={**env_dict, 'ACG_TIMING_ONLY': '1'},
                )
                t_rows = parse_render_csv(out_t)[2:]
                med_ms = statistics.median(r['render_ms'] for r in t_rows)
                mean_ms = statistics.mean(r['render_ms'] for r in t_rows)
                _, pstats = parse_pca_stderr(err_t)
                pstats = pstats[2:] if len(pstats) >= 7 else pstats
                acc_rate = statistics.mean(float(d['acc_rate']) for d in pstats) if pstats else 0.0
                cand_avg = statistics.mean(int(d['cand']) for d in pstats) if pstats else 0.0
                fb_px_avg = statistics.mean(int(d['fb_px']) for d in pstats) if pstats else 0.0

                img_paths = [res_dir / f'{arm_name}_k{i}.ppm' for i in range(len(kf_snaps))]
                img_man = res_dir / f'{arm_name}_img.txt'
                write_manifest(img_man, kf_snaps, img_paths)
                run_cmd(
                    [str(bin_path), '2', str(w), str(h), str(spp_val), '--sequence', str(img_man)],
                    env={**env_dict, 'ACG_TIMING_ONLY': '0'},
                )
                metrics_list = []
                hashes = []
                for idx_k, ip in enumerate(img_paths):
                    metrics_list.append(eval_ppm_metrics(ppm_eval, ip, gt_paths[idx_k], tpx))
                    if arm_name in ('A1_Mainline_PCA0', 'A2_PCA_P0_ForceReject'):
                        hashes.append(sha256_file(ip))
                    if idx_k == 2 and w == 1280 and arm_name in ('A1_Mainline_PCA0', 'A5_PCA_K12_PRESS_T3_085'):
                        keep_ppms[arm_name] = ip
                    else:
                        ip.unlink(missing_ok=True)
                rec = {
                    'scene': sid,
                    'res': res_tag,
                    'tile_px': tpx,
                    'arm': arm_name,
                    'spp': spp_val,
                    'render_ms_med': round(med_ms, 3),
                    'render_ms_mean': round(mean_ms, 3),
                    'full_rmse': round(statistics.mean(m['full_rmse'] for m in metrics_list), 5),
                    'felt_rmse': round(statistics.mean(m['felt_rmse'] for m in metrics_list), 5),
                    'worst_tile_rmse': round(max(m['worst_tile_rmse'] for m in metrics_list), 5),
                    'p95_tile_rmse': round(statistics.mean(m['p95_tile_rmse'] for m in metrics_list), 5),
                    'seam_ratio': round(statistics.mean(m['seam_ratio'] for m in metrics_list), 4),
                    'acc_rate': round(acc_rate, 4),
                    'cand_tiles': round(cand_avg, 1),
                    'fb_px': round(fb_px_avg, 1),
                }
                return rec, hashes

            for arm_name, spp_val, env_dict in arms:
                rec, hashes = run_arm(arm_name, spp_val, env_dict)
                arm_results[arm_name] = rec
                if arm_name == 'A1_Mainline_PCA0':
                    a1_hashes = hashes
                elif arm_name == 'A2_PCA_P0_ForceReject':
                    a2_hashes = hashes
                print(
                    f'  {arm_name:30s} spp={spp_val:2d} ms={rec["render_ms_med"]:7.2f} '
                    f'full_rmse={rec["full_rmse"]:.5f} felt_rmse={rec["felt_rmse"]:.5f} '
                    f'worst={rec["worst_tile_rmse"]:.4f} seam={rec["seam_ratio"]:.3f} acc={rec["acc_rate"]:.3f}',
                    flush=True,
                )

            a1_ms = arm_results['A1_Mainline_PCA0']['render_ms_med']
            a5_ms = arm_results['A5_PCA_K12_PRESS_T3_085']['render_ms_med']
            eq_spp = max(4, min(32, int(round(32.0 * (a5_ms / max(a1_ms, 1e-3))))))
            eq_rec, _ = run_arm('A9_EqualTime_PCA0', eq_spp, {**MAINLINE_TRANSPORT_ENV, 'ACG_PCA_ONLINE': '0'})
            arm_results['A9_EqualTime_PCA0'] = eq_rec
            print(
                f'  {"A9_EqualTime_PCA0":30s} spp={eq_spp:2d} ms={eq_rec["render_ms_med"]:7.2f} '
                f'full_rmse={eq_rec["full_rmse"]:.5f} felt_rmse={eq_rec["felt_rmse"]:.5f}',
                flush=True,
            )

            a0_ms = arm_results['A0_BarePT']['render_ms_med']
            for rec in arm_results.values():
                rec['speedup_vs_A1'] = round(a1_ms / max(rec['render_ms_med'], 1e-6), 3)
                rec['speedup_vs_A0'] = round(a0_ms / max(rec['render_ms_med'], 1e-6), 3)
                track_a_rows.append(rec)

            exact_parity = (len(a1_hashes) == len(a2_hashes) and a1_hashes == a2_hashes)
            parity_checks[f'{sid}_{res_tag}'] = {
                'exact_0byte_parity': exact_parity,
                'a1_sha0': a1_hashes[0] if a1_hashes else '',
                'a2_sha0': a2_hashes[0] if a2_hashes else '',
            }
            print(f'  [PARITY] A1 (PCA=0) vs A2 (P0 force_reject): exact_0byte={exact_parity}', flush=True)

            if w == 1280 and 'A1_Mainline_PCA0' in keep_ppms and 'A5_PCA_K12_PRESS_T3_085' in keep_ppms:
                diff_ppm = res_dir / 'diff8_a5_gt.ppm'
                run_cmd([str(ppm_eval), 'diff8', str(keep_ppms['A5_PCA_K12_PRESS_T3_085']), str(gt_paths[2]), str(diff_ppm)])
                vis_dir = out_dir / 'visuals'
                vis_dir.mkdir(parents=True, exist_ok=True)
                ok_png = save_comparison_grid(
                    vis_dir / f'trackA_{sid}_720p_32spp.png',
                    [
                        (f'{sid} 720p GT (256 spp)', gt_paths[2]),
                        (f'A1 PCA=0 (32spp, {a1_ms:.2f}ms, RMSE={arm_results["A1_Mainline_PCA0"]["full_rmse"]:.5f})', keep_ppms['A1_Mainline_PCA0']),
                        (f'A5 Online PCA K12 T3 ({a5_ms:.2f}ms, {a1_ms/a5_ms:.2f}x, RMSE={arm_results["A5_PCA_K12_PRESS_T3_085"]["full_rmse"]:.5f})', keep_ppms['A5_PCA_K12_PRESS_T3_085']),
                        (f'8x |A5 - GT| Error (acc={arm_results["A5_PCA_K12_PRESS_T3_085"]["acc_rate"]:.1%}, seam={arm_results["A5_PCA_K12_PRESS_T3_085"]["seam_ratio"]:.2f})', diff_ppm),
                    ],
                )
                print(f'  [VISUAL] trackA_{sid}_720p_32spp.png saved={ok_png}', flush=True)
                diff_ppm.unlink(missing_ok=True)
                for p in keep_ppms.values():
                    p.unlink(missing_ok=True)
            for gp in gt_paths:
                gp.unlink(missing_ok=True)
    return track_a_rows, parity_checks


def run_track_b(bins, seqs, work_dir, out_dir):
    print('\n================ TRACK B: REAL-TIME SVGF=2 (1280x720, 60 frames) ================', flush=True)
    cache_dir = str(work_dir / 'pca_cache')
    ppm_eval = bins['ppm_eval']
    w, h, tpx = 1280, 720, 40
    gt_frames = [15, 30, 45]
    track_b_rows = []

    for sc in SCENES:
        sid = sc['id']
        bin_path = bins[sid]
        seq_key = 'pocketed' if sc['table_mode'] == 'pocketed' else 'box15'
        snaps = seqs[seq_key]['snaps']
        bdir = work_dir / 'track_b' / sid
        bdir.mkdir(parents=True, exist_ok=True)
        print(f'\n--- Track B: {sid} @ 1280x720 (60 frames: 10 warmup + 50 measured) ---', flush=True)

        gt_paths = [bdir / f'gt256_f{fi}.ppm' for fi in gt_frames]
        gt_man = bdir / 'gt_manifest.txt'
        write_manifest(gt_man, [snaps[i] for i in gt_frames], gt_paths)
        if not all(p.exists() for p in gt_paths):
            run_cmd(
                [str(bin_path), '2', str(w), str(h), '256', '--sequence', str(gt_man)],
                env={**MAINLINE_TRANSPORT_ENV, 'ACG_PCA_ONLINE': '0'},
            )
        gt_map = dict(zip(gt_frames, gt_paths))

        arms = [
            ('B0_RawMC_2spp', 2, {**live_server.PT_RAW_MC_ENV, 'ACG_PCA_ONLINE': '0'}),
            ('B1_Wave11_Bal_PCA0', 2, {**WAVE11_CUDA_BASE_ENV, 'ACG_PCA_ONLINE': '0'}),
            ('B2_Wave11_NoAmort_PCA0', 2, {**WAVE11_CUDA_BASE_ENV, 'ACG_RT_AMORTIZE': '0', 'ACG_PCA_ONLINE': '0'}),
            ('B3_Wave11_PCA_Anc4_Am5', 2, {
                **WAVE11_CUDA_BASE_ENV, 'ACG_PCA_ONLINE': '1', 'ACG_PCA_K': '12',
                'ACG_PCA_TILE_PX': str(tpx), 'ACG_PCA_TRIM': '3', 'ACG_PCA_GATE': 'press',
                'ACG_PCA_GUARD': '1', 'ACG_PCA_TH': '0.14', 'ACG_PCA_ANCHOR_SPP': '4',
                'ACG_PCA_CACHE_DIR': cache_dir,
            }),
            ('B4_Wave11_PCA_Anc4_Am0', 2, {
                **WAVE11_CUDA_BASE_ENV, 'ACG_RT_AMORTIZE': '0', 'ACG_PCA_ONLINE': '1', 'ACG_PCA_K': '12',
                'ACG_PCA_TILE_PX': str(tpx), 'ACG_PCA_TRIM': '3', 'ACG_PCA_GATE': 'press',
                'ACG_PCA_GUARD': '1', 'ACG_PCA_TH': '0.14', 'ACG_PCA_ANCHOR_SPP': '4',
                'ACG_PCA_CACHE_DIR': cache_dir,
            }),
            ('B5_Wave11_PCA_Anc8_Am5', 2, {
                **WAVE11_CUDA_BASE_ENV, 'ACG_PCA_ONLINE': '1', 'ACG_PCA_K': '12',
                'ACG_PCA_TILE_PX': str(tpx), 'ACG_PCA_TRIM': '3', 'ACG_PCA_GATE': 'press',
                'ACG_PCA_GUARD': '1', 'ACG_PCA_TH': '0.12', 'ACG_PCA_ANCHOR_SPP': '8',
                'ACG_PCA_CACHE_DIR': cache_dir,
            }),
            ('B6_Wave11_Fast_1spp_PCA0', 1, {
                **WAVE11_CUDA_BASE_ENV, **live_server.PT_PRESETS['fast']['env'], 'ACG_PCA_ONLINE': '0',
            }),
            ('B7_Wave11_Fast_1spp_PCA1', 1, {
                **WAVE11_CUDA_BASE_ENV, **live_server.PT_PRESETS['fast']['env'],
                'ACG_PCA_ONLINE': '1', 'ACG_PCA_K': '12', 'ACG_PCA_TILE_PX': str(tpx),
                'ACG_PCA_TRIM': '3', 'ACG_PCA_GATE': 'press', 'ACG_PCA_GUARD': '1',
                'ACG_PCA_TH': '0.14', 'ACG_PCA_ANCHOR_SPP': '4', 'ACG_PCA_CACHE_DIR': cache_dir,
            }),
            ('LOO_NoSampleSplit', 2, {**WAVE11_CUDA_BASE_ENV, 'ACG_CUDA_SAMPLE_SPLIT': '0', 'ACG_PCA_ONLINE': '0'}),
            ('LOO_NoRtAdaptive', 2, {
                **WAVE11_CUDA_BASE_ENV, 'ACG_RT_ADAPTIVE': '0', 'ACG_RT_AMORTIZE': '0', 'ACG_PCA_ONLINE': '0',
            }),
            ('LOO_NoEdgeWake', 2, {
                **WAVE11_CUDA_BASE_ENV, 'ACG_RT_DISOCCLUDE': '0', 'ACG_PCA_ONLINE': '0',
            }),
            ('LOO_NoDirectSplit', 2, {**WAVE11_CUDA_BASE_ENV, 'ACG_SVGF_DIRECT_SPLIT': '0', 'ACG_PCA_ONLINE': '0'}),
            ('LOO_NoAnalytic', 2, {
                **WAVE11_CUDA_BASE_ENV, 'ACG_ANALYTIC_MODE': 'off', 'ACG_ANALYTIC_AREA_CV': '0',
                'ACG_ANALYTIC_STRATIFY': '0', 'ACG_PCA_ONLINE': '0',
            }),
            ('LOO_NoSelectiveRR', 2, {
                **WAVE11_CUDA_BASE_ENV, 'ACG_RR_START': '3', 'ACG_RR_MODE': '0', 'ACG_PCA_ONLINE': '0',
            }),
            ('LOO_NoSTBN', 2, {
                **WAVE11_CUDA_BASE_ENV, 'ACG_STBN': '0', 'ACG_BOUNCE_STBN': '0', 'ACG_PCA_ONLINE': '0',
            }),
            ('OPT_SAH_BVH', 2, {
                **WAVE11_CUDA_BASE_ENV, 'ACG_BVH': 'auto', 'ACG_BVH_SAH': '1', 'ACG_PCA_ONLINE': '0',
            }),
        ]

        def sanitize_env(d):
            e = dict(d)
            if e.get('ACG_RT_ADAPTIVE') == '0':
                for k in ('ACG_RT_GLASS_SPP', 'ACG_RT_BALL_SPP', 'ACG_RT_GLASS_HALO',
                          'ACG_RT_STATIC_BALL_SPP', 'ACG_RT_BALL_ADAPT', 'ACG_RT_AMORTIZE'):
                    e.pop(k, None)
            if e.get('ACG_RT_DISOCCLUDE') == '0':
                e.pop('ACG_RT_WAKE_SPP', None)
            return e

        b1_p50 = None
        keep_b_ppms = {}

        for arm_name, spp_val, raw_env in arms:
            env_d = sanitize_env(raw_env)
            tim_man = bdir / f'{arm_name}_tim.txt'
            write_manifest(tim_man, snaps, [bdir / 'dummy.ppm'] * len(snaps))
            out_t, err_t, _, _ = run_cmd(
                [str(bin_path), '2', str(w), str(h), str(spp_val), '--sequence', str(tim_man)],
                env={**env_d, 'ACG_TIMING_ONLY': '1'},
            )
            rows = parse_render_csv(out_t)[10:]
            r_ms = [r['render_ms'] for r in rows]
            p50 = percentile(r_ms, 50)
            p95 = percentile(r_ms, 95)
            mean_ms = statistics.mean(r_ms)
            svgf_vals = parse_svgf_ms_stderr(err_t)[10:]
            svgf_p50 = percentile(svgf_vals, 50) if svgf_vals else 0.0
            _, pstats = parse_pca_stderr(err_t)
            pstats = pstats[10:] if len(pstats) > 10 else pstats
            acc_rate = statistics.mean(float(d['acc_rate']) for d in pstats) if pstats else 0.0

            need_img = arm_name.startswith('B') or arm_name in ('LOO_NoEdgeWake', 'LOO_NoDirectSplit', 'LOO_NoSTBN')
            full_rmse = felt_rmse = worst_tile = seam_ratio = temp_l1 = None
            if need_img:
                img_dir = bdir / f'img_{arm_name}'
                img_dir.mkdir(exist_ok=True)
                img_outs = [img_dir / f'f{i:02d}.ppm' for i in range(46)]
                img_man = bdir / f'{arm_name}_img.txt'
                write_manifest(img_man, snaps[:46], img_outs)
                run_cmd(
                    [str(bin_path), '2', str(w), str(h), str(spp_val), '--sequence', str(img_man)],
                    env={**env_d, 'ACG_TIMING_ONLY': '0'},
                )
                ms = [eval_ppm_metrics(ppm_eval, img_outs[fi], gt_map[fi], tpx) for fi in gt_frames]
                full_rmse = round(statistics.mean(m['full_rmse'] for m in ms), 5)
                felt_rmse = round(statistics.mean(m['felt_rmse'] for m in ms), 5)
                worst_tile = round(max(m['worst_tile_rmse'] for m in ms), 5)
                seam_ratio = round(statistics.mean(m['seam_ratio'] for m in ms), 4)
                temp_l1 = round(eval_ppm_l1(ppm_eval, img_outs[29], img_outs[30]), 5)
                if arm_name in ('B0_RawMC_2spp', 'B1_Wave11_Bal_PCA0', 'B3_Wave11_PCA_Anc4_Am5'):
                    keep_p = bdir / f'vis_{arm_name}_f30.ppm'
                    shutil.copy2(img_outs[30], keep_p)
                    keep_b_ppms[arm_name] = keep_p
                for p in img_outs:
                    p.unlink(missing_ok=True)

            if arm_name == 'B1_Wave11_Bal_PCA0':
                b1_p50 = p50
            rec = {
                'scene': sid,
                'arm': arm_name,
                'spp': spp_val,
                'p50_ms': round(p50, 3),
                'p95_ms': round(p95, 3),
                'mean_ms': round(mean_ms, 3),
                'fps_p50': round(1000.0 / max(p50, 1e-6), 1),
                'svgf_p50_ms': round(svgf_p50, 3),
                'delta_vs_B1_pct': round(((p50 - b1_p50) / b1_p50) * 100.0, 2) if b1_p50 else 0.0,
                'acc_rate': round(acc_rate, 4),
                'full_rmse': full_rmse,
                'felt_rmse': felt_rmse,
                'worst_tile_rmse': worst_tile,
                'seam_ratio': seam_ratio,
                'temp_l1_f29_30': temp_l1,
            }
            track_b_rows.append(rec)
            print(
                f'  {arm_name:26s} p50={p50:6.2f}ms ({rec["fps_p50"]:5.1f} FPS) p95={p95:6.2f}ms '
                f'svgf={svgf_p50:4.2f}ms dB1={rec["delta_vs_B1_pct"]:+6.2f}% '
                f'acc={acc_rate:.3f} rmse={rec["full_rmse"]}',
                flush=True,
            )

        for rec in track_b_rows:
            if rec['scene'] == sid and b1_p50:
                rec['delta_vs_B1_pct'] = round(((rec['p50_ms'] - b1_p50) / b1_p50) * 100.0, 2)

        if 'B1_Wave11_Bal_PCA0' in keep_b_ppms and 'B3_Wave11_PCA_Anc4_Am5' in keep_b_ppms:
            vis_dir = out_dir / 'visuals'
            vis_dir.mkdir(parents=True, exist_ok=True)
            b0_r = next(r for r in track_b_rows if r['scene'] == sid and r['arm'] == 'B0_RawMC_2spp')
            b1_r = next(r for r in track_b_rows if r['scene'] == sid and r['arm'] == 'B1_Wave11_Bal_PCA0')
            b3_r = next(r for r in track_b_rows if r['scene'] == sid and r['arm'] == 'B3_Wave11_PCA_Anc4_Am5')
            ok_png = save_comparison_grid(
                vis_dir / f'trackB_{sid}_720p_2spp.png',
                [
                    (f'{sid} 720p GT (256 spp, f=30)', gt_map[30]),
                    (f'B0 Raw 2spp MC ({b0_r["p50_ms"]:.2f}ms, RMSE={b0_r["full_rmse"]:.5f})', keep_b_ppms['B0_RawMC_2spp']),
                    (f'B1 Wave-11 PCA=0 ({b1_r["p50_ms"]:.2f}ms / {b1_r["fps_p50"]:.0f}FPS, RMSE={b1_r["full_rmse"]:.5f})', keep_b_ppms['B1_Wave11_Bal_PCA0']),
                    (f'B3 Wave-11 + PCA ({b3_r["p50_ms"]:.2f}ms / {b3_r["fps_p50"]:.0f}FPS, acc={b3_r["acc_rate"]:.0%}, RMSE={b3_r["full_rmse"]:.5f})', keep_b_ppms['B3_Wave11_PCA_Anc4_Am5']),
                ],
            )
            print(f'  [VISUAL] trackB_{sid}_720p_2spp.png saved={ok_png}', flush=True)
            for p in keep_b_ppms.values():
                p.unlink(missing_ok=True)
        for gp in gt_paths:
            gp.unlink(missing_ok=True)
    return track_b_rows


def run_track_c(bins, ptxas_info, seqs, work_dir):
    print('\n================ TRACK C: REGISTERS, LIVE-PIPE, & BRANCH SWITCHES ================', flush=True)
    cache_dir = str(work_dir / 'pca_cache')
    ppm_eval = bins['ppm_eval']
    results = {'ptxas_resources': ptxas_info, 'live_pipe': [], 'branch_switches': []}

    for sc in SCENES:
        sid = sc['id']
        sim = Simulation(seed=42, mode='break_replay', ball_scale=sc['ball_scale'], table_mode=sc['table_mode'])
        frames_xyz = []
        for _ in range(20):
            for _ in range(4):
                sim.advance(1.0 / 240.0)
            frames_xyz.append(live_server.pack_pt_balls(sim.snapshot()))
        for pca_on in ('0', '1'):
            env = os.environ.copy()
            env.update(WAVE11_CUDA_BASE_ENV)
            env['ACG_PCA_ONLINE'] = pca_on
            env['ACG_PCA_TRIM'] = '3'
            env['ACG_PCA_TH'] = '0.14'
            env['ACG_PCA_ANCHOR_SPP'] = '4'
            env['ACG_PCA_CACHE_DIR'] = cache_dir
            proc = subprocess.Popen(
                [str(bins[sid]), '--live-pipe', '1280', '720', '2'],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env,
            )
            r_list, t_list = [], []
            for fid, coords in enumerate(frames_xyz):
                flags = (live_server.PT_FLAG_RESET_HISTORY if fid == 0 else 0) | live_server.PT_FLAG_HAS_3D_XYZ
                req = live_server.PT_REQ_STRUCT.pack(live_server.PT_REQ_MAGIC, fid, flags, 0, 2, 0, *coords)
                proc.stdin.write(req)
                proc.stdin.flush()
                hdr = proc.stdout.read(36)
                assert len(hdr) == 36
                magic, rfid, rw, rh, _, rms, sms, tms = live_server.PT_RESP_STRUCT.unpack(hdr)
                assert magic == live_server.PT_RESP_MAGIC and rfid == fid and rw == 1280 and rh == 720
                rgb = proc.stdout.read(rw * rh * 3)
                assert len(rgb) == rw * rh * 3
                if fid >= 5:
                    r_list.append(rms + sms)
                    t_list.append(tms)
            proc.stdin.close()
            err_txt = proc.stderr.read().decode('utf-8', errors='replace')
            rc = proc.wait(timeout=15)
            assert rc == 0, f'live-pipe {sid} pca={pca_on} failed rc={rc}: {err_txt}'
            rec = {
                'scene': sid, 'pca': int(pca_on), 'frames': 20,
                'gpu_p50_ms': round(statistics.median(r_list), 3),
                'total_p50_ms': round(statistics.median(t_list), 3),
                'fps_p50': round(1000.0 / max(statistics.median(t_list), 1e-6), 1),
            }
            results['live_pipe'].append(rec)
            print(f'  [live-pipe {sid} PCA={pca_on}] total_p50={rec["total_p50_ms"]:.2f}ms ({rec["fps_p50"]:.1f} FPS) OK', flush=True)

    snap_s1 = seqs['pocketed']['snaps'][18]
    sw_dir = work_dir / 'branch_switches'
    sw_dir.mkdir(exist_ok=True)
    switches = [
        ('CAMERA_VIEW_1', {'ACG_CAMERA_VIEW': '1'}),
        ('PRINCIPLED', {'ACG_PRINCIPLED': '1'}),
        ('DISPERSION', {'ACG_DISPERSION': '1'}),
        ('HDR_ENV_1', {'ACG_HDR_ENV': '1'}),
        ('TOON', {'ACG_TOON': '1'}),
        ('VOL_HOMO', {'ACG_VOL_HOMO': '1'}),
        ('VOL_INHOMO', {'ACG_VOL_INHOMO': '1'}),
        ('SSS_RGB', {'ACG_SSS': '1'}),
        ('MIPMAP_TRILINEAR', {'ACG_MIPMAP': '1'}),
        ('DOF_APERTURE_004', {'ACG_DOF_APERTURE': '0.04'}),
        ('MIS_BSDF_ONLY', {'ACG_MIS_ABLATE': '1'}),
        ('MIS_NEE_ONLY', {'ACG_MIS_ABLATE': '2'}),
    ]
    for name, senv in switches:
        op = sw_dir / f'{name}.ppm'
        out, _, wall, rc = run_cmd(
            [str(bins['S1_cpu']), '2', '320', '180', '4', str(op), '0', str(snap_s1)],
            env=senv,
        )
        rows = parse_render_csv(out)
        r_ms = rows[0]['render_ms'] if rows else wall
        ml = eval_ppm_mean(ppm_eval, op)
        results['branch_switches'].append({
            'switch': name, 'rc': rc, 'render_ms': round(r_ms, 2),
            'mean_luma': round(ml, 4),
            'sha256_prefix': sha256_file(op)[:12],
        })
        op.unlink(missing_ok=True)
        print(f'  [branch switch {name:18s}] OK render_ms={r_ms:.1f}ms mean={ml:.4f}', flush=True)
    return results


def write_csv(path, rows):
    if not rows:
        return
    keys = list(rows[0].keys())
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--work-dir', default='/tmp/acg_unified_pca_work')
    ap.add_argument('--out-dir', default='/tmp/acg_unified_pca_results')
    ap.add_argument('--build-only', action='store_true')
    ap.add_argument('--skip-build', action='store_true')
    args = ap.parse_args()

    work_dir = Path(args.work_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.monotonic()
    bins, ptxas_info = build_binaries(work_dir, skip_build=args.skip_build)
    if args.build_only:
        print(f'=== BUILD-ONLY COMPLETE in {time.monotonic()-t0:.1f}s ===', flush=True)
        return
    seqs = generate_sequences(work_dir)
    track_a, parity = run_track_a(bins, seqs, work_dir, out_dir)
    track_b = run_track_b(bins, seqs, work_dir, out_dir)
    track_c = run_track_c(bins, ptxas_info, seqs, work_dir)

    write_csv(out_dir / 'track_a_ablation.csv', track_a)
    write_csv(out_dir / 'track_b_ablation.csv', track_b)
    summary = {
        'elapsed_s': round(time.monotonic() - t0, 1),
        'parity_checks': parity,
        'track_a': track_a,
        'track_b': track_b,
        'track_c': track_c,
    }
    with open(out_dir / 'ablation_summary.json', 'w') as f:
        json.dump(summary, f, indent=2)
    print(f'\n=== ABLATION SUITE COMPLETE in {summary["elapsed_s"]}s -> {out_dir} ===', flush=True)


if __name__ == '__main__':
    main()
