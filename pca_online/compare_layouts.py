"""Compare 24x24 sampling layouts (k=28, Trim-3, ridge=2e-4, th=0.047, feather).

Defaults run the 7 layouts used in the comparison report on 4 frames for two clips.
Requires 24x24 bases trained by `train_bases_24.py` (default: outputs/pca24-s28/bases24).
"""
import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import fit_overlap as FO  # noqa: E402
from sampling import get_layout  # noqa: E402

LAYOUTS_DEFAULT = "new90_24,uniform90_24,edge60_24,edge72_24,halton90_24,stagger90_24,new120_24"
CLIPS_DEFAULT = (
    "main=outputs/final-pca-video/source,"
    "glow=outputs/final-glowing-glass-video/source"
)


def aggregate(clip_dir, fi_list, name, assets, fit_args):
    lay = get_layout(name)
    tiles, tiles_set, bases, pv, X, Z = assets
    rows = []
    for fi in fi_list:
        r = FO.fit_frame(clip_dir, fi, lay, assets, fit_args)
        rows.append(FO.metrics_frame(r, tiles_set))
    acc = sum(x["accepted"] for x in rows)
    cand = sum(x["cand"] for x in rows)
    seam = {}
    for kind in ("AA", "AF", "FA"):
        vals = [x["seam"][kind] for x in rows if kind in x["seam"]]
        if vals:
            seam[kind] = {
                "n": sum(v["n"] for v in vals),
                "grad_err_255": round(float(np.mean([v["grad_err_255"] for v in vals])), 3),
                "seam_abs_255": round(float(np.mean([v["seam_abs_255"] for v in vals])), 3),
                "bias_255": round(float(np.mean([v["bias_255"] for v in vals])), 3),
            }
    n = len(lay)
    per = int(sum(1 for i in lay if (i // 24) in (0, 23) or (i % 24) in (0, 23)))
    acc_rate = acc / max(cand, 1)
    avg_px = acc_rate * n + (1.0 - acc_rate) * 400.0
    return {
        "layout": name, "samples": n, "perimeter": per, "perimeter_pct": round(100.0 * per / n, 1),
        "interior_cand_total": cand, "accepted_total": acc,
        "accept_pct": round(100.0 * acc_rate, 2),
        "relL2_pct": round(float(np.mean([x["accepted_core_relL2_pct"] for x in rows])), 3),
        "interior_speedup_x": round(400.0 / avg_px, 2),
        "seam": seam,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bases", type=Path, default=ROOT / "outputs" / "pca24-s28" / "bases24")
    ap.add_argument("--tiles", type=Path, default=ROOT / "pca_online" / "tiles.txt")
    ap.add_argument("--frames", default="15,30,35,42")
    ap.add_argument("--layouts", default=LAYOUTS_DEFAULT)
    ap.add_argument("--clips", default=CLIPS_DEFAULT, help="comma list name=source_dir")
    ap.add_argument("--k", type=int, default=28)
    ap.add_argument("--trim", type=int, default=3)
    ap.add_argument("--ridge", type=float, default=2e-4)
    ap.add_argument("--threshold", type=float, default=0.047)
    ap.add_argument("--out", type=Path, default=ROOT / "outputs" / "pca24-s28" / "layouts" / "layout_experiment_repo.json")
    args = ap.parse_args()

    fo_args = SimpleNamespace(bases=args.bases, tiles=args.tiles, k=args.k, trim=args.trim,
                              ridge=args.ridge, threshold=args.threshold)
    assets = FO.load_assets(fo_args)
    fi_list = [int(x) for x in args.frames.split(",") if x.strip()]
    layouts = [x.strip() for x in args.layouts.split(",") if x.strip()]
    clips = []
    for item in args.clips.split(","):
        name, path = item.split("=", 1)
        clips.append((name.strip(), (ROOT / path.strip()).resolve()))

    out = {}
    for clip_name, clip_dir in clips:
        rows = []
        for name in layouts:
            m = aggregate(clip_dir, fi_list, name, assets, fo_args)
            rows.append(m)
            aa = m["seam"].get("AA", {})
            print(f"{clip_name:5s} {name:14s} rim={m['perimeter']:3d} accept={m['accept_pct']:5.2f}% "
                  f"relL2={m['relL2_pct']:.3f}% AA_grad={aa.get('grad_err_255',0):.3f} "
                  f"AA_abs={aa.get('seam_abs_255',0):.3f} speedup={m['interior_speedup_x']:.2f}x", flush=True)
        out[clip_name] = rows
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
