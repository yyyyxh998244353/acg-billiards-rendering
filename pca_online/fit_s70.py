"""Strict online PCA fit for a 46-frame 640x360 clip using the new 70-sample
border-weighted layout (40 edge/corner + 30 interior) and Robust Trim-3.
Writes still PNG frames (default: frame 30), per-frame CSV, stats JSON and an
efficiency chart; pass --save-video if WebP videos are also wanted.

Usage examples:
  # default break-angle clip
  python pca_online/fit_s70.py --source outputs/final-pca-video/source \
      --out outputs/final-pca-video-s70 --tag main
  # moving glowing glass ball clip
  python pca_online/fit_s70.py --source outputs/final-glowing-glass-video/source \
      --out outputs/final-glowing-glass-video-s70 --tag glow

`--source` must contain `frames/frame-XXXX.ppm` and `snapshots/frame_XXXXXX.txt`
(produced by `render_source.py`). Optional `render-timings.csv` provides real RT ms.
"""
import argparse
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from sampling import get_layout

ROOT = Path(__file__).resolve().parents[1]
W, H, ROI, FRAMES, FPS = 640, 360, 20, 46, 30
R = 0.0428625


def d2l(s):
    t = np.where(s <= 0.04045, s / 12.92, ((s + 0.055) / 1.055) ** 2.4)
    return t / np.maximum(1.0 - t, 1e-6)


def l2d(l):
    l = np.clip(l, 0.0, None)
    t = l / (1.0 + l)
    return np.clip(np.where(t <= 0.0031308, 12.92 * t, 1.055 * np.power(t, 1.0 / 2.4) - 0.055), 0.0, 1.0)


def quantize(a):
    return np.floor(np.clip(a, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


def draw_chart(per_frame, summary, out_path, title):
    CW, CH = 1280, 640
    im = Image.new("RGB", (CW, CH), (22, 24, 30))
    dr = ImageDraw.Draw(im)
    dr.text((24, 16), title, fill=(240, 242, 248))

    px0, py0, pw, ph = 70, 75, 760, 470
    dr.rectangle([px0, py0, px0 + pw, py0 + ph], fill=(30, 33, 41), outline=(70, 76, 90))
    dr.text((px0 + 10, py0 - 22), "Per-Frame Traced Pixels on Interior Felt Tiles (Lower = Faster)", fill=(210, 215, 225))
    max_y = max(r["interior_rt_pixels"] for r in per_frame) * 1.12
    for gi in range(5):
        val = max_y * gi / 4.0
        yy = int(py0 + ph - (val / max_y) * ph)
        dr.line([px0, yy, px0 + pw, yy], fill=(48, 52, 64), width=1)
        dr.text((10, yy - 6), f"{int(val/1000)}k px", fill=(160, 168, 182))
    pts_rt, pts_pca = [], []
    for r in per_frame:
        xx = int(px0 + (r["frame"] / (FRAMES - 1)) * pw)
        pts_rt.append((xx, int(py0 + ph - (r["interior_rt_pixels"] / max_y) * ph)))
        pts_pca.append((xx, int(py0 + ph - (r["interior_pca_pixels"] / max_y) * ph)))
    dr.line(pts_rt, fill=(235, 95, 85), width=3)
    dr.line(pts_pca, fill=(55, 210, 125), width=3)
    for fi in (0, 10, 20, 30, 40, 45):
        xx = int(px0 + (fi / (FRAMES - 1)) * pw)
        dr.text((xx - 10, py0 + ph + 8), f"f{fi}", fill=(165, 172, 186))
    dr.text((px0 + pw // 2 - 40, py0 + ph + 28), "Frame Index (0..45)", fill=(185, 192, 205))
    lx, ly = px0 + pw - 305, py0 + 16
    dr.rectangle([lx, ly, lx + 290, ly + 62], fill=(22, 24, 30), outline=(75, 82, 96))
    dr.line([lx + 12, ly + 20, lx + 42, ly + 20], fill=(235, 95, 85), width=3)
    dr.text((lx + 50, ly + 14), "Direct Path Tracing (400 px/tile)", fill=(235, 235, 235))
    dr.line([lx + 12, ly + 44, lx + 42, ly + 44], fill=(55, 210, 125), width=3)
    dr.text((lx + 50, ly + 38), f"Trim-3 PCA ({summary['samples_per_tile']} px, {summary['perimeter_samples']} edge)", fill=(235, 235, 235))

    bx0, by0, bw, bh = 875, 75, 375, 470
    dr.rectangle([bx0, by0, bx0 + bw, by0 + bh], fill=(30, 33, 41), outline=(70, 76, 90))
    dr.text((bx0 + 10, by0 - 22), "46-Frame Average Cost & Speedup", fill=(210, 215, 225))
    rt_ms = summary["mean_interior_rt_ms"]; pca_ms = summary["mean_interior_pca_ms"]
    if rt_ms > 0:
        bar_max = rt_ms * 1.15
        bar_h_rt = int((rt_ms / bar_max) * 240); bar_h_pca = int((pca_ms / bar_max) * 240)
        base_y = by0 + 285
        dr.rectangle([bx0 + 55, base_y - bar_h_rt, bx0 + 155, base_y], fill=(235, 95, 85))
        dr.rectangle([bx0 + 215, base_y - bar_h_pca, bx0 + 315, base_y], fill=(55, 210, 125))
        dr.text((bx0 + 62, base_y - bar_h_rt - 18), f"{rt_ms/1000:.1f} s/fr", fill=(245, 220, 220))
        dr.text((bx0 + 225, base_y - bar_h_pca - 18), f"{pca_ms/1000:.1f} s/fr", fill=(215, 248, 228))
        dr.text((bx0 + 68, base_y + 8), "Direct RT", fill=(210, 215, 225))
        dr.text((bx0 + 208, base_y + 8), "Trim-3 PCA", fill=(210, 215, 225))
        dr.text((bx0 + 55, base_y + 24), "(Interior Felt)", fill=(150, 158, 172))
        dr.text((bx0 + 205, base_y + 24), f"({summary['samples_per_tile']} px, th={summary['threshold']})", fill=(150, 158, 172))

    my = by0 + 335
    dr.rectangle([bx0 + 16, my, bx0 + bw - 16, by0 + bh - 16], fill=(22, 24, 30), outline=(75, 82, 96))
    lines = [
        f"Interior Accept Rate:  {summary['mean_interior_accept_rate_percent']:.2f}%",
        f"Interior Ray Savings:  {summary['interior_ray_savings_percent']:.2f}%",
        f"Interior Felt Speedup: {summary['interior_speedup_x']:.2f}x",
        f"Whole-Frame Speedup:   {summary['whole_frame_speedup_x']:.2f}x",
        f"Accepted relL2 Error:  {summary['accepted_disp_relL2_percent']:.3f}%",
        f"Tile Border Error:     {summary['border_mean_abs_diff_255']:.3f} /255",
    ]
    for i, txt in enumerate(lines):
        dr.text((bx0 + 28, my + 12 + i * 18), txt, fill=(230, 236, 245))
    im.save(out_path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", type=Path, required=True, help="Dir with frames/ and snapshots/")
    ap.add_argument("--out", type=Path, required=True, help="Output dir")
    ap.add_argument("--tag", default="main", help="File tag (e.g. main, glow, angle-up)")
    ap.add_argument("--bases", type=Path, default=ROOT / "outputs" / "final-pca-video" / "bases")
    ap.add_argument("--tiles", type=Path, default=ROOT / "pca_online" / "tiles.txt")
    ap.add_argument("--layout", choices=["old56", "new70"], default="new70")
    ap.add_argument("--trim", type=int, default=3, help="Drop top-N residual outliers before refit (0 = off)")
    ap.add_argument("--threshold", type=float, default=0.045)
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--ridge", type=float, default=2e-3)
    ap.add_argument("--no-chart", action="store_true")
    ap.add_argument("--save-video", action="store_true", help="Also encode 46-frame WebP videos (off by default; still images are saved)")
    ap.add_argument("--stills", default="30", help="Comma-separated frame indices to save as still PNGs")
    args = ap.parse_args()

    src_dir = args.source.resolve()
    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    tiles = [tuple(map(int, l.split())) for l in args.tiles.read_text().splitlines() if l.strip()]
    tiles_set = set(tiles)
    tx_min, tx_max = min(t[0] for t in tiles), max(t[0] for t in tiles)
    ty_min, ty_max = min(t[1] for t in tiles), max(t[1] for t in tiles)
    Vs = {t: np.load(args.bases / f"tile_{t[0]:02d}_{t[1]:02d}.npz")["eigenvectors_rgb"].astype(np.float64) for t in tiles}
    layout_idx = get_layout(args.layout)
    perim = int(sum(1 for i in layout_idx if (i // 20) in (0, 19) or (i % 20) in (0, 19)))
    K, trim, th, LAM = args.k, args.trim, args.threshold, args.ridge
    I_k = np.eye(K)

    pitch = 2.0 * max(0.865, 1.54 / (W / H)) / H
    xs = (np.arange(W) + 0.5 - W / 2.0) * pitch
    zs = (np.arange(H) + 0.5 - H / 2.0) * pitch
    X, Z = np.meshgrid(xs, zs)

    rt_timings = {}
    tp = src_dir / "render-timings.csv"
    if tp.exists():
        with tp.open(encoding="utf-8") as f:
            for row in csv.DictReader(f):
                rt_timings[int(row["frame"])] = float(row["render_ms"])

    src_pils, pca_pils, per_frame = [], [], []
    tot_acc_d2 = tot_acc_f2 = 0.0
    tot_cand = tot_acc = 0
    tot_int_rt = tot_int_pca = 0
    border_abs = border_cnt = inner_abs = inner_cnt = 0.0
    seam_p, seam_r = [], []

    t0 = time.perf_counter()
    for fi in range(FRAMES):
        src_im = Image.open(src_dir / "frames" / f"frame-{fi:04d}.ppm").convert("RGB")
        src_pils.append(src_im)
        src = np.asarray(src_im, dtype=np.float64) / 255.0
        lin = d2l(src)
        pos = np.loadtxt(src_dir / "snapshots" / f"frame_{fi:06d}.txt")
        bm = np.zeros((H, W), dtype=bool)
        for bx, bz in pos:
            bm |= (X - bx) ** 2 + (Z - bz) ** 2 <= (R + 0.002) ** 2
        cand = [t for t in tiles
                if not bm[t[1] * 20:(t[1] + 1) * 20, t[0] * 20:(t[0] + 1) * 20].any()
                and t[0] not in (tx_min, tx_max) and t[1] not in (ty_min, ty_max)]
        accepted = []
        out_lin = lin.copy()
        for tx, ty in cand:
            y0, x0 = ty * 20, tx * 20
            xt = lin[y0:y0 + 20, x0:x0 + 20].reshape(400, 3)
            V = Vs[(tx, ty)]
            if trim > 0:
                e2 = np.zeros(len(layout_idx))
                for ch in range(3):
                    A = V[ch, layout_idx, :]; bc = xt[layout_idx, ch]
                    c0 = np.linalg.solve(A.T @ A + LAM * I_k, A.T @ bc)
                    e2 += (bc - A @ c0) ** 2
                use_idx = layout_idx[np.argsort(e2)[:-trim]]
            else:
                use_idx = layout_idx
            r2 = b2 = 0.0
            coeffs = []
            for ch in range(3):
                A = V[ch, use_idx, :]; bc = xt[use_idx, ch]
                c = np.linalg.solve(A.T @ A + LAM * I_k, A.T @ bc)
                rc = bc - A @ c
                r2 += float(np.dot(rc, rc)); b2 += float(np.dot(bc, bc)); coeffs.append(c)
            if math.sqrt(r2 / max(b2, 1e-30)) <= th:
                accepted.append((tx, ty))
                rec = np.zeros((400, 3))
                for ch in range(3):
                    rec[:, ch] = V[ch] @ coeffs[ch]
                out_lin[y0:y0 + 20, x0:x0 + 20] = rec.reshape(20, 20, 3)

        pred_disp = l2d(out_lin)
        d2 = f2 = 0.0
        for tx, ty in accepted:
            y0, x0 = ty * 20, tx * 20
            diff = pred_disp[y0:y0 + 20, x0:x0 + 20] - src[y0:y0 + 20, x0:x0 + 20]
            d2 += float((diff ** 2).sum()); f2 += float((src[y0:y0 + 20, x0:x0 + 20] ** 2).sum())
            ad = np.abs(diff).mean(axis=2)
            border = np.concatenate([ad[0, :], ad[19, :], ad[1:19, 0], ad[1:19, 19]])
            inner = ad[1:19, 1:19]
            border_abs += float(border.sum()); border_cnt += border.size
            inner_abs += float(inner.sum()); inner_cnt += inner.size
            if (tx + 1, ty) in tiles_set and not bm[y0:y0 + 20, (tx + 1) * 20:(tx + 2) * 20].any():
                seam_p.extend(np.abs(pred_disp[y0:y0 + 20, x0 + 19, 1] - pred_disp[y0:y0 + 20, x0 + 20, 1]).tolist())
                seam_r.extend(np.abs(src[y0:y0 + 20, x0 + 19, 1] - src[y0:y0 + 20, x0 + 20, 1]).tolist())
            if (tx, ty + 1) in tiles_set and not bm[(ty + 1) * 20:(ty + 2) * 20, x0:x0 + 20].any():
                seam_p.extend(np.abs(pred_disp[y0 + 19, x0:x0 + 20, 1] - pred_disp[y0 + 20, x0:x0 + 20, 1]).tolist())
                seam_r.extend(np.abs(src[y0 + 19, x0:x0 + 20, 1] - src[y0 + 20, x0:x0 + 20, 1]).tolist())

        tot_acc_d2 += d2; tot_acc_f2 += f2
        pca_pils.append(Image.fromarray(quantize(pred_disp), "RGB"))
        n_c, n_a = len(cand), len(accepted); n_f = n_c - n_a
        tot_cand += n_c; tot_acc += n_a
        tot_int_rt += n_c * 400
        tot_int_pca += n_a * len(layout_idx) + n_f * 400
        per_frame.append({
            "frame": fi, "interior_cand": n_c, "accepted": n_a, "fallback": n_f,
            "accept_rate_pct": round(100.0 * n_a / max(n_c, 1), 2),
            "accepted_relL2_pct": round(100.0 * math.sqrt(d2 / max(f2, 1e-30)), 3),
            "interior_rt_pixels": n_c * 400,
            "interior_pca_pixels": n_a * len(layout_idx) + n_f * 400,
            "interior_speedup_x": round((n_c * 400) / max(n_a * len(layout_idx) + n_f * 400, 1), 2),
            "whole_frame_speedup_x": round((W * H) / max(W * H - n_a * (400 - len(layout_idx)), 1), 2),
            "rt_render_ms": rt_timings.get(fi, 0.0),
        })
    t_fit = time.perf_counter() - t0

    durations = [round((i + 1) * 1000 / FPS) - round(i * 1000 / FPS) for i in range(FRAMES)]
    for fi in [int(x) for x in args.stills.split(",") if x.strip()]:
        if 0 <= fi < FRAMES:
            pca_pils[fi].save(out_dir / f"pca-{args.tag}-f{fi:04d}.png")
            src_pils[fi].save(out_dir / f"source-{args.tag}-f{fi:04d}.png")
    if args.save_video:
        pca_pils[0].save(out_dir / f"pca-{args.tag}-s70.webp", save_all=True, append_images=pca_pils[1:], duration=durations, loop=0, quality=85)
        src_pils[0].save(out_dir / f"source-{args.tag}.webp", save_all=True, append_images=src_pils[1:], duration=durations, loop=0, quality=85)
    with (out_dir / "fit_per_frame.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(per_frame[0].keys())); w.writeheader(); w.writerows(per_frame)

    mean_rt_ms = sum(r["rt_render_ms"] for r in per_frame) / FRAMES
    mean_int_rt_ms = mean_rt_ms * (tot_int_rt / (W * H * FRAMES))
    int_speedup = tot_int_rt / max(tot_int_pca, 1)
    whole_speedup = (W * H * FRAMES) / max(W * H * FRAMES - tot_acc * (400 - len(layout_idx)), 1)
    summary = {
        "tag": args.tag, "frames": FRAMES, "resolution": [W, H], "fps": FPS,
        "layout": args.layout, "samples_per_tile": len(layout_idx), "perimeter_samples": perim,
        "trim_outliers": trim, "threshold": th, "ridge_lambda": LAM, "k": K,
        "interior_cand_total": tot_cand, "accepted_total": tot_acc, "fallback_total": tot_cand - tot_acc,
        "mean_interior_accept_rate_percent": round(100.0 * tot_acc / max(tot_cand, 1), 2),
        "accepted_disp_relL2_percent": round(100.0 * math.sqrt(tot_acc_d2 / max(tot_acc_f2, 1e-30)), 3),
        "interior_ray_savings_percent": round(100.0 * (1.0 - tot_int_pca / max(tot_int_rt, 1)), 2),
        "interior_speedup_x": round(int_speedup, 2),
        "whole_frame_speedup_x": round(whole_speedup, 2),
        "mean_interior_rt_ms": round(mean_int_rt_ms, 2),
        "mean_interior_pca_ms": round(mean_int_rt_ms / max(int_speedup, 1e-9), 2),
        "border_mean_abs_diff_255": round(border_abs / max(border_cnt, 1) * 255.0, 3),
        "interior_mean_abs_diff_255": round(inner_abs / max(inner_cnt, 1) * 255.0, 3),
        "seam_gradient_pca": round(float(np.mean(seam_p)), 4),
        "seam_gradient_rt": round(float(np.mean(seam_r)), 4),
        "offline_fit_seconds": round(t_fit, 2),
    }
    (out_dir / "fit_stats.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if not args.no_chart:
        draw_chart(per_frame, summary, out_dir / "efficiency-s70.png",
                   f"Robust Trim-3 Strict Online PCA ({args.layout}, {len(layout_idx)} samples, th={th}) — 46-Frame Efficiency (640x360, 32 spp)")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
