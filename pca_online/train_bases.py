"""Standalone trainer for the 308 per-tile edge-weighted local-light PCA bases (k=20).

Requires compiling pca_online/pca_tiles_local_aa.cpp first (see pca_online/README.md).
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
ROI = 20
K = 20


def sample_all_tiles(exe: Path, mode: int, raw_dir: Path, workers: int):
    tiles = [tuple(map(int, l.split())) for l in TILES_TXT.read_text().splitlines() if l.strip()]
    n = len(tiles)
    raw_dir.mkdir(parents=True, exist_ok=True)
    log_dir = raw_dir.parent / "sample_logs"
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
        p = subprocess.Popen(
            [str(exe), str(mode), str(TILES_TXT), str(raw_dir), str(s), str(e)],
            stdout=fo, stderr=fe,
        )
        procs.append((p, fo, fe, w))
    for p, fo, fe, w in procs:
        rc = p.wait()
        fo.close()
        fe.close()
        if rc != 0:
            raise RuntimeError(f"sampler worker {w} failed with exit code {rc}")
    return tiles


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    default_exe = PCA_DIR / ("pca_tiles_local_aa.exe" if os.name == "nt" else "pca_tiles_local_aa")
    ap.add_argument("--exe", type=Path, default=default_exe, help="Compiled pca_tiles_local_aa binary")
    ap.add_argument("--out", type=Path, default=ROOT / "outputs" / "final-pca-video" / "bases",
                    help="Output directory for 308 tile_XX_YY.npz bases")
    ap.add_argument("--mode", type=int, default=2, help="AA mode (2 = 2x2 Box AA + static rail occlusion)")
    ap.add_argument("--workers", type=int, default=8, help="Parallel sampler processes")
    args = ap.parse_args()

    if not args.exe.exists():
        raise SystemExit(f"missing sampler binary: {args.exe} (compile pca_online/pca_tiles_local_aa.cpp first)")

    bases_dir = args.out.resolve()
    bases_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = bases_dir.parent / "_raw_m2"

    t0 = time.perf_counter()
    tiles = sample_all_tiles(args.exe, args.mode, raw_dir, args.workers)
    t_samp = time.perf_counter() - t0
    shutil.copyfile(TILES_TXT, bases_dir / "tiles.txt")

    weights = np.full((NLIGHTS, 1), 0.5, dtype=np.float64)
    weights[:12, 0] = 4.0

    t1 = time.perf_counter()
    for tx, ty in tiles:
        a = np.fromfile(raw_dir / f"tile_{tx:02d}_{ty:02d}.bin", dtype=np.float32).reshape(NLIGHTS, ROI * ROI, 3).astype(np.float64)
        V = np.zeros((3, ROI * ROI, K), dtype=np.float32)
        for ch in range(3):
            ac = a[:, :, ch]
            nrm = np.linalg.norm(ac, axis=1, keepdims=True)
            v = nrm[:, 0] > 1e-12
            ac = (ac[v] / nrm[v]) * weights[v]
            _, _, Vt = np.linalg.svd(ac, full_matrices=False)
            V[ch] = Vt[:K, :].T.astype(np.float32)
        np.savez(bases_dir / f"tile_{tx:02d}_{ty:02d}.npz", eigenvectors_rgb=V)
    t_pca = time.perf_counter() - t1
    shutil.rmtree(raw_dir, ignore_errors=True)

    summary = {
        "tile_count": len(tiles), "lights_per_tile": NLIGHTS, "k": K,
        "aa_mode": f"mode {args.mode} (2x2 Box AA + static rail occlusion + exact camera_receiver(camera_guide) + in-bounds local lights)",
        "weights": {"edge_12_points": 4.0, "other_401_local_lights": 0.5},
        "timing_seconds": {"sampling": round(t_samp, 2), "svd": round(t_pca, 2), "total": round(t_samp + t_pca, 2)},
    }
    (bases_dir / "training_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
