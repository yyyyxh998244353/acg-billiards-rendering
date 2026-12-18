"""Train and persist the 308 M2-fixed edge-weighted PCA bases (k=20) for the 46-frame video."""
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path("outputs/edge150-pca-aa/scripts").resolve()))
import make_aa_maps as m

OUT = Path("outputs/final-pca-video").resolve()
BASES = OUT / "bases"
BASES.mkdir(parents=True, exist_ok=True)
K = 20


def main():
    t0 = time.perf_counter()
    raw_dir = OUT / "_raw_m2"
    m.sample_all_tiles(2, raw_dir)
    t_samp = time.perf_counter() - t0

    tiles = [tuple(map(int, l.split())) for l in m.TILES_TXT.read_text().splitlines() if l.strip()]
    shutil.copyfile(m.TILES_TXT, BASES / "tiles.txt")

    weights = np.full((m.NLIGHTS, 1), 0.5, dtype=np.float64)
    weights[:12, 0] = 4.0

    t1 = time.perf_counter()
    for tx, ty in tiles:
        a = np.fromfile(raw_dir / f"tile_{tx:02d}_{ty:02d}.bin", dtype=np.float32).reshape(m.NLIGHTS, 400, 3).astype(np.float64)
        V = np.zeros((3, 400, K), dtype=np.float32)
        for ch in range(3):
            ac = a[:, :, ch]
            nrm = np.linalg.norm(ac, axis=1, keepdims=True)
            v = nrm[:, 0] > 1e-12
            ac = (ac[v] / nrm[v]) * weights[v]
            _, _, Vt = np.linalg.svd(ac, full_matrices=False)
            V[ch] = Vt[:K, :].T.astype(np.float32)
        np.savez(BASES / f"tile_{tx:02d}_{ty:02d}.npz", eigenvectors_rgb=V)
    t_pca = time.perf_counter() - t1
    shutil.rmtree(raw_dir, ignore_errors=True)

    summary = {
        "tile_count": len(tiles), "lights_per_tile": m.NLIGHTS, "k": K,
        "aa_mode": "2x2 Box AA + static rail occlusion + exact camera_receiver(camera_guide) + footprint=0.5*pitch/camera_cos",
        "weights": {"edge_12_points": 4.0, "other_401_local_lights": 0.5},
        "timing_seconds": {"sampling": round(t_samp, 2), "svd": round(t_pca, 2), "total": round(t_samp + t_pca, 2)},
    }
    (BASES / "training_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
