"""Train 24x24 overlapping-halo local-light PCA bases (20x20 core + 2-px halo, k configurable).

Requires compiling pca_online/pca_tiles_local_24.cpp first.

Usage:
  python pca_online/train_bases_24.py --k 28 --out outputs/pca24-s28/bases24
"""
import argparse
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PCA_DIR = ROOT / "pca_online"
TILES_TXT = PCA_DIR / "tiles.txt"
NLIGHTS = 413
ROI = 24
HALO = 2
CORE = 20
ROP = ROI * ROI
K_DEFAULT = 28


def tile_valid_mask(tx, ty, tiles_set):
    x0 = tx * CORE - HALO
    y0 = ty * CORE - HALO
    mask = np.zeros((ROI, ROI), dtype=bool)
    for yy in range(ROI):
        for xx in range(ROI):
            gx = (x0 + xx) // CORE
            gy = (y0 + yy) // CORE
            mask[yy, xx] = (gx, gy) in tiles_set
    return mask.reshape(-1)


def sample_all_tiles(exe: Path, mode: int, raw_dir: Path, workers: int):
    tiles = [tuple(map(int, l.split())) for l in TILES_TXT.read_text().splitlines() if l.strip()]
    n = len(tiles)
    raw_dir.mkdir(parents=True, exist_ok=True)
    log_dir = raw_dir.parent / "sample_logs_24"
    log_dir.mkdir(parents=True, exist_ok=True)
    chunk = (n + workers - 1) // workers
    procs = []
    for w in range(workers):
        s = w * chunk
        e = min(n, s + chunk)
        if s >= e:
            continue
        fo = (log_dir / f"w{w}.out").open("wb")
        fe = (log_dir / f"w{w}.err").open("wb")
        p = subprocess.Popen([str(exe), str(mode), str(TILES_TXT), str(raw_dir), str(s), str(e)], stdout=fo, stderr=fe)
        procs.append((p, fo, fe, w))
    for p, fo, fe, w in procs:
        rc = p.wait()
        fo.close()
        fe.close()
        if rc != 0:
            raise RuntimeError(f"sampler worker {w} failed with exit code {rc}")
    return tiles


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    default_exe = PCA_DIR / ("pca_tiles_local_24.exe" if os.name == "nt" else "pca_tiles_local_24")
    ap.add_argument("--exe", type=Path, default=default_exe)
    ap.add_argument("--out", type=Path, default=ROOT / "outputs" / "pca24-s28" / "bases24")
    ap.add_argument("--mode", type=int, default=2)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--k", type=int, default=K_DEFAULT)
    args = ap.parse_args()

    if not args.exe.exists():
        raise SystemExit(f"missing sampler binary: {args.exe} (compile pca_online/pca_tiles_local_24.cpp first)")
    exe = args.exe.resolve()

    bases_dir = args.out.resolve()
    bases_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = bases_dir.parent / "_raw_m2_24"
    tiles = [tuple(map(int, l.split())) for l in TILES_TXT.read_text().splitlines() if l.strip()]
    tiles_set = set(tiles)

    t0 = time.perf_counter()
    sample_all_tiles(exe, args.mode, raw_dir, args.workers)
    t_samp = time.perf_counter() - t0
    shutil.copyfile(TILES_TXT, bases_dir / "tiles.txt")

    weights = np.full((NLIGHTS, 1), 0.5, dtype=np.float64)
    weights[:12, 0] = 4.0

    t1 = time.perf_counter()
    for tx, ty in tiles:
        a = np.fromfile(raw_dir / f"tile_{tx:02d}_{ty:02d}.bin", dtype=np.float32).reshape(NLIGHTS, ROP, 3).astype(np.float64)
        vmask = tile_valid_mask(tx, ty, tiles_set)
        V = np.zeros((3, ROP, args.k), dtype=np.float32)
        for ch in range(3):
            ac = a[:, vmask, ch]
            nrm = np.linalg.norm(ac, axis=1, keepdims=True)
            v = nrm[:, 0] > 1e-12
            ac = (ac[v] / nrm[v]) * weights[v]
            _, _, Vt = np.linalg.svd(ac, full_matrices=False)
            V[ch, vmask, :] = Vt[:args.k, :].T.astype(np.float32)
        np.savez(bases_dir / f"tile_{tx:02d}_{ty:02d}.npz", eigenvectors_rgb=V, valid_mask=vmask)
    t_pca = time.perf_counter() - t1
    shutil.rmtree(raw_dir, ignore_errors=True)

    summary = {
        "tile_count": len(tiles), "lights_per_tile": NLIGHTS, "k": args.k,
        "roi": ROI, "core": CORE, "halo": HALO, "valid_pixels_per_tile": int(tile_valid_mask(4, 4, tiles_set).sum()),
        "training": "24x24 halo window, 413 local lights, 2x2 Box AA + static rail occlusion, edge-light 4x weight, per-channel unit-normalized SVD",
        "timing_seconds": {"sampling": round(t_samp, 2), "svd": round(t_pca, 2), "total": round(t_samp + t_pca, 2)},
    }
    (bases_dir / "training_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
