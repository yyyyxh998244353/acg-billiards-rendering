"""24x24 overlapping-halo strict online PCA with 2-px feather blending.

Each 20x20 tile is predicted on a 24x24 window (core + 2-px halo on every side)
using 24x24 bases trained by `train_bases_24.py`, then adjacent predictions are
cross-faded in the 4-px overlap band with a separable window (alpha = 0, 0.5, 1...1,
0.5, 0). Pixels belonging to ball tiles / pockets / balls stay direct path tracing.

Defaults match the final experiment: 90 samples (48 perimeter + 42 interior),
k=28, Robust Trim-3, Ridge=2e-4, threshold=0.047. Still PNGs + grid overlays +
stats are written to `--out`; pass `--frames 0,1,...,45` to evaluate a full clip.
"""
import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from sampling import get_layout  # noqa: E402

W, H = 640, 360
R = 0.0428625
ALPHA = np.ones(24, dtype=np.float64)
ALPHA[0] = 0.0
ALPHA[1] = 0.5
ALPHA[22] = 0.5
ALPHA[23] = 0.0


def d2l(s):
    t = np.where(s <= 0.04045, s / 12.92, ((s + 0.055) / 1.055) ** 2.4)
    return t / np.maximum(1.0 - t, 1e-6)


def l2d(l):
    l = np.clip(l, 0.0, None)
    t = l / (1.0 + l)
    return np.clip(np.where(t <= 0.0031308, 12.92 * t, 1.055 * np.power(t, 1.0 / 2.4) - 0.055), 0.0, 1.0)


def quantize(a):
    return np.floor(np.clip(a, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


def load_assets(args):
    tiles = [tuple(map(int, l.split())) for l in args.tiles.read_text().splitlines() if l.strip()]
    tiles_set = set(tiles)
    bases = {t: np.load(args.bases / f"tile_{t[0]:02d}_{t[1]:02d}.npz") for t in tiles}
    pv = np.zeros((H, W), dtype=bool)
    for (tx, ty) in tiles_set:
        pv[ty * 20:(ty + 1) * 20, tx * 20:(tx + 1) * 20] = True
    pitch = 2.0 * max(0.865, 1.54 / (W / H)) / H
    xs = (np.arange(W) + 0.5 - W / 2.0) * pitch
    zs = (np.arange(H) + 0.5 - H / 2.0) * pitch
    X, Z = np.meshgrid(xs, zs)
    return tiles, tiles_set, bases, pv, X, Z


def fit_frame(scene_dir, fi, layout, assets, args):
    tiles, tiles_set, bases, pv, X, Z = assets
    k, trim, ridge, th = args.k, args.trim, args.ridge, args.threshold
    src_im = Image.open(scene_dir / "frames" / f"frame-{fi:04d}.ppm").convert("RGB")
    src = np.asarray(src_im, dtype=np.float64) / 255.0
    lin = d2l(src)
    pos = np.loadtxt(scene_dir / "snapshots" / f"frame_{fi:06d}.txt")
    ballm = np.zeros((H, W), dtype=bool)
    for bx, bz in pos:
        ballm |= (X - bx) ** 2 + (Z - bz) ** 2 <= (R + 0.002) ** 2
    tx_min, tx_max = min(t[0] for t in tiles), max(t[0] for t in tiles)
    ty_min, ty_max = min(t[1] for t in tiles), max(t[1] for t in tiles)
    cand = [t for t in tiles
            if not ballm[t[1] * 20:(t[1] + 1) * 20, t[0] * 20:(t[0] + 1) * 20].any()
            and t[0] not in (tx_min, tx_max) and t[1] not in (ty_min, ty_max)]
    I_k = np.eye(k)
    fits = {}
    for tx, ty in cand:
        y0, x0 = ty * 20 - 2, tx * 20 - 2
        patch = lin[y0:y0 + 24, x0:x0 + 24].reshape(576, 3)
        V = bases[(tx, ty)]["eigenvectors_rgb"].astype(np.float64)[:, :, :k]
        vmask = bases[(tx, ty)]["valid_mask"].astype(bool)
        idx = layout[vmask[layout]]
        if trim > 0:
            e2 = np.zeros(len(idx))
            for ch in range(3):
                A = V[ch, idx, :]
                bc = patch[idx, ch]
                c0 = np.linalg.solve(A.T @ A + ridge * I_k, A.T @ bc)
                e2 += (bc - A @ c0) ** 2
            use_idx = idx[np.argsort(e2)[:-trim]]
        else:
            use_idx = idx
        r2 = b2 = 0.0
        coeffs = []
        for ch in range(3):
            A = V[ch, use_idx, :]
            bc = patch[use_idx, ch]
            c = np.linalg.solve(A.T @ A + ridge * I_k, A.T @ bc)
            rc = bc - A @ c
            r2 += float(np.dot(rc, rc)); b2 += float(np.dot(bc, bc))
            coeffs.append(c)
        srel = math.sqrt(r2 / max(b2, 1e-30))
        pred = np.zeros((576, 3), dtype=np.float64)
        for ch in range(3):
            pred[:, ch] = V[ch] @ coeffs[ch]
        fits[(tx, ty)] = (srel, pred.reshape(24, 24, 3))

    accepted = [t for t in cand if fits[t][0] <= th]
    eligible = pv & (~ballm)
    acc_sum = np.zeros((H, W, 3), dtype=np.float64)
    acc_w = np.zeros((H, W), dtype=np.float64)
    for tx, ty in accepted:
        pred = fits[(tx, ty)][1]
        x0, y0 = tx * 20 - 2, ty * 20 - 2
        for yy in range(y0, y0 + 24):
            for xx in range(x0, x0 + 24):
                if not (0 <= yy < H and 0 <= xx < W) or not eligible[yy, xx]:
                    continue
                a = ALPHA[yy - y0] * ALPHA[xx - x0]
                if a <= 0:
                    continue
                acc_sum[yy, xx] += a * pred[yy - y0, xx - x0]
                acc_w[yy, xx] += a
    out_lin = lin.copy()
    m = acc_w > 0
    w = acc_w[m][:, None]
    out_lin[m] = (acc_sum[m] + np.maximum(0.0, 1.0 - w) * lin[m]) / np.maximum(1.0, w)
    pred_disp = l2d(out_lin)
    return {
        "src_im": src_im, "src": src, "lin": lin, "pred_disp": pred_disp,
        "cand": cand, "accepted": accepted, "acc_set": set(accepted),
        "ballm": ballm, "fits": fits,
    }


def metrics_frame(r, tiles_set):
    src = r["src"]; pred = r["pred_disp"]
    accepted = r["accepted"]; cand = r["cand"]; ballm = r["ballm"]
    cand_set = set(cand); acc_set = r["acc_set"]
    d2 = f2 = 0.0
    for tx, ty in accepted:
        y0, x0 = ty * 20, tx * 20
        diff = pred[y0:y0 + 20, x0:x0 + 20] - src[y0:y0 + 20, x0:x0 + 20]
        d2 += float((diff ** 2).sum()); f2 += float((src[y0:y0 + 20, x0:x0 + 20] ** 2).sum())
    stats = {}

    def add(kind, jump_err, abs_err, bias):
        s = stats.setdefault(kind, {"n": 0, "jump_sq": 0.0, "abs": 0.0, "bias": 0.0})
        s["n"] += 1; s["jump_sq"] += jump_err ** 2; s["abs"] += abs_err; s["bias"] += bias

    for tx, ty in cand:
        y0, x0 = ty * 20, tx * 20
        if (tx + 1, ty) in tiles_set and (tx + 1, ty) in cand_set and not ballm[y0:y0 + 20, (tx + 1) * 20:(tx + 2) * 20].any():
            a, b = (tx, ty) in acc_set, (tx + 1, ty) in acc_set
            kind = "AA" if a and b else ("AF" if a else ("FA" if b else "FF"))
            jp = pred[y0:y0 + 20, x0 + 20, :].mean(axis=0) - pred[y0:y0 + 20, x0 + 19, :].mean(axis=0)
            jr = src[y0:y0 + 20, x0 + 20, :].mean(axis=0) - src[y0:y0 + 20, x0 + 19, :].mean(axis=0)
            add(kind, float(np.abs(jp - jr).mean()),
                float(np.abs(pred[y0:y0 + 20, x0 + 19:x0 + 21, :] - src[y0:y0 + 20, x0 + 19:x0 + 21, :]).mean()),
                float((pred[y0:y0 + 20, x0 + 19:x0 + 21, :] - src[y0:y0 + 20, x0 + 19:x0 + 21, :]).mean()))
        if (tx, ty + 1) in tiles_set and (tx, ty + 1) in cand_set and not ballm[(ty + 1) * 20:(ty + 2) * 20, x0:x0 + 20].any():
            a, b = (tx, ty) in acc_set, (tx, ty + 1) in acc_set
            kind = "AA" if a and b else ("AF" if a else ("FA" if b else "FF"))
            jp = pred[y0 + 20, x0:x0 + 20, :].mean(axis=0) - pred[y0 + 19, x0:x0 + 20, :].mean(axis=0)
            jr = src[y0 + 20, x0:x0 + 20, :].mean(axis=0) - src[y0 + 19, x0:x0 + 20, :].mean(axis=0)
            add(kind, float(np.abs(jp - jr).mean()),
                float(np.abs(pred[y0 + 19:y0 + 21, x0:x0 + 20, :] - src[y0 + 19:y0 + 21, x0:x0 + 20, :]).mean()),
                float((pred[y0 + 19:y0 + 21, x0:x0 + 20, :] - src[y0 + 19:y0 + 21, x0:x0 + 20, :]).mean()))
    seam = {}
    for kind, s in stats.items():
        n = max(s["n"], 1)
        seam[kind] = {
            "n": s["n"],
            "grad_err_255": round(255 * math.sqrt(s["jump_sq"] / n), 3),
            "seam_abs_255": round(255 * s["abs"] / n, 3),
            "bias_255": round(255 * s["bias"] / n, 3),
        }
    return {
        "accepted": len(accepted), "cand": len(cand),
        "accept_rate_pct": round(100.0 * len(accepted) / max(len(cand), 1), 2),
        "accepted_core_relL2_pct": round(100.0 * math.sqrt(d2 / max(f2, 1e-30)), 3),
        "seam": seam,
    }


def grid_overlay(im, r, tiles, title, out_path):
    bg = im.resize((1280, 720), Image.Resampling.LANCZOS).convert("RGBA")
    ov = Image.new("RGBA", (1280, 720), (0, 0, 0, 0))
    dr = ImageDraw.Draw(ov)
    acc = set(r["accepted"]); cand = set(r["cand"]); ballm = r["ballm"]
    for tx, ty in tiles:
        box = [tx * 40 + 1, ty * 40 + 1, tx * 40 + 39, ty * 40 + 39]
        if (tx, ty) in acc:
            dr.rectangle(box, fill=(40, 220, 100, 26), outline=(60, 240, 120, 200), width=1)
        elif (tx, ty) in cand:
            dr.rectangle(box, fill=(240, 60, 50, 52), outline=(255, 80, 70, 235), width=2)
        elif ballm[ty * 20:(ty + 1) * 20, tx * 20:(tx + 1) * 20].any():
            dr.rectangle(box, outline=(100, 180, 255, 220), width=2)
        else:
            dr.rectangle(box, outline=(210, 195, 145, 150), width=1)
    dr.rectangle([8, 8, 1180, 38], fill=(12, 14, 18, 215))
    dr.text((14, 14), title, fill=(245, 245, 245, 255))
    Image.alpha_composite(bg, ov).convert("RGB").save(out_path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tag", default="main")
    ap.add_argument("--frames", default="30")
    ap.add_argument("--bases", type=Path, default=ROOT / "outputs" / "pca24-s28" / "bases24")
    ap.add_argument("--tiles", type=Path, default=ROOT / "pca_online" / "tiles.txt")
    ap.add_argument("--layout", default="new90_24")
    ap.add_argument("--k", type=int, default=28)
    ap.add_argument("--trim", type=int, default=3)
    ap.add_argument("--ridge", type=float, default=2e-4)
    ap.add_argument("--threshold", type=float, default=0.047)
    args = ap.parse_args()

    scene_dir = args.source.resolve()
    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    tiles, tiles_set, bases, pv, X, Z = load_assets(args)
    layout = get_layout(args.layout)
    frames = [int(x) for x in args.frames.split(",") if x.strip()]

    rows = []
    t0 = time.perf_counter()
    for fi in frames:
        r = fit_frame(scene_dir, fi, layout, (tiles, tiles_set, bases, pv, X, Z), args)
        im = Image.fromarray(quantize(r["pred_disp"]), "RGB")
        im.save(out_dir / f"pca-{args.tag}-f{fi:04d}.png")
        grid_overlay(im, r, tiles,
                     f"{args.tag} f{fi} 24x24 halo k={args.k} ridge={args.ridge:g} th={args.threshold:g}: green=PCA {len(r['accepted'])}/{len(r['cand'])}, red=fallback",
                     out_dir / f"pca-{args.tag}-f{fi:04d}-grid.png")
        m = metrics_frame(r, tiles_set)
        m["frame"] = fi
        rows.append(m)
        print(json.dumps(m), flush=True)
    elapsed = time.perf_counter() - t0

    acc = sum(x["accepted"] for x in rows); cand = sum(x["cand"] for x in rows)
    seam = {}
    for kind in ("AA", "AF", "FA", "FF"):
        vals = [x["seam"][kind] for x in rows if kind in x["seam"]]
        if vals:
            seam[kind] = {
                "n": sum(v["n"] for v in vals),
                "grad_err_255": round(float(np.mean([v["grad_err_255"] for v in vals])), 3),
                "seam_abs_255": round(float(np.mean([v["seam_abs_255"] for v in vals])), 3),
                "bias_255": round(float(np.mean([v["bias_255"] for v in vals])), 3),
            }
    summary = {
        "tag": args.tag, "frames": frames, "resolution": [W, H],
        "window": {"roi": 24, "core": 20, "halo": 2}, "layout": args.layout,
        "samples_per_tile": int(len(layout)),
        "perimeter_samples": int(sum(1 for i in layout if (i // 24) in (0, 23) or (i % 24) in (0, 23))),
        "k": args.k, "trim_outliers": args.trim, "ridge_lambda": args.ridge, "threshold": args.threshold,
        "alpha_window": "1D [0, 0.5, 1..1, 0.5, 0] (separable, 2-px halo)",
        "interior_cand_total": cand, "accepted_total": acc, "fallback_total": cand - acc,
        "mean_accept_rate_pct": round(100.0 * acc / max(cand, 1), 2),
        "accepted_core_relL2_pct": round(float(np.mean([x["accepted_core_relL2_pct"] for x in rows])), 3),
        "seam": seam,
        "elapsed_seconds": round(elapsed, 2),
    }
    (out_dir / "fit_stats.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    with (out_dir / "fit_per_frame.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["frame", "accepted", "cand", "accept_rate_pct", "accepted_core_relL2_pct"])
        w.writeheader()
        for x in rows:
            w.writerow({k: x[k] for k in w.fieldnames})
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
