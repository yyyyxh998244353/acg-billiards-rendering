"""Standalone 8-worker parallel 46-frame source renderer (640x360, 32 spp).

Automatically generates the 46-frame 1.5x-ball snapshots and manifests if missing.
"""
import argparse
import csv
import io
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PCA_DIR = ROOT / "pca_online"
FRAMES = 46
WIDTH, HEIGHT = 640, 360


def read_rows(path: Path):
    raw = path.read_bytes()
    text = raw.decode("utf-16") if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else raw.decode("utf-8-sig")
    return list(csv.DictReader(io.StringIO(text)))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    default_exe = ROOT / ("render_live.exe" if os.name == "nt" else "render_live")
    ap.add_argument("--exe", type=Path, default=default_exe, help="Compiled render.cu binary")
    ap.add_argument("--out", type=Path, default=ROOT / "outputs" / "final-glowing-glass-video" / "source",
                    help="Output directory for snapshots, frames, and timings")
    ap.add_argument("--spp", type=int, default=32)
    ap.add_argument("--seed", type=int, default=42, help="Physics break seed")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    if not args.exe.exists():
        raise SystemExit(f"missing renderer binary: {args.exe} (compile render.cu first; see pca_online/README.md)")
    exe = args.exe.resolve()

    out_dir = args.out.resolve()
    for sub in ("snapshots", "frames", "manifests", "logs"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    # Generate 46-frame 1.5x-ball snapshots if not already present
    if not (out_dir / "snapshots" / "frame_000045.txt").exists():
        cmd = [sys.executable, str(PCA_DIR / "physics_ball150.py"), str(out_dir / "snapshots"),
               "--seed", str(args.seed), "--fps", "30", "--frames"] + [str(i) for i in range(FRAMES)]
        subprocess.run(cmd, check=True)

    # Create chunk manifests
    n_w = min(args.workers, FRAMES)
    step = (FRAMES + n_w - 1) // n_w
    chunks = []
    for i in range(n_w):
        s = i * step
        e = min(FRAMES, s + step)
        if s >= e:
            continue
        chunks.append((i, s, e))
        lines = [f"../snapshots/frame_{fi:06d}.txt ../frames/frame-{fi:04d}.ppm" for fi in range(s, e)]
        (out_dir / "manifests" / f"chunk-{i}.txt").write_text("\n".join(lines) + "\n", encoding="ascii")
    (out_dir / "chunks.json").write_text(
        json.dumps({"frames": FRAMES, "spp": args.spp, "width": WIDTH, "height": HEIGHT,
                    "chunks": [[s, e] for _, s, e in chunks]}, indent=2) + "\n", encoding="utf-8")

    def run_chunk(item):
        i, s, e = item
        manifest = out_dir / "manifests" / f"chunk-{i}.txt"
        log_csv = out_dir / "logs" / f"chunk-{i}.csv"
        log_txt = out_dir / "logs" / f"chunk-{i}.log"
        env = {k: v for k, v in os.environ.items() if not k.startswith("ACG_")}
        cmd = [str(exe), "2", str(WIDTH), str(HEIGHT), str(args.spp), "--sequence", "0", str(manifest)]
        t0 = time.perf_counter()
        with log_csv.open("wb") as fo, log_txt.open("wb") as fe:
            subprocess.run(cmd, stdout=fo, stderr=fe, env=env, check=True)
        return i, e - s, time.perf_counter() - t0

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=len(chunks)) as pool:
        for i, count, sec in sorted(pool.map(run_chunk, chunks)):
            print(f"chunk {i}: {count} frames in {sec:.1f}s", flush=True)
    wall = time.perf_counter() - t0

    combined = []
    for i, s, e in chunks:
        rows = read_rows(out_dir / "logs" / f"chunk-{i}.csv")
        for off, row in enumerate(rows):
            combined.append({
                "frame": s + off, "chunk": i, "spp": int(row["spp"]),
                "render_ms": float(row["render_ms"]), "total_wall_ms": float(row["total_wall_ms"]),
            })
    combined.sort(key=lambda r: r["frame"])
    with (out_dir / "render-timings.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["frame", "chunk", "spp", "render_ms", "total_wall_ms"])
        w.writeheader()
        w.writerows(combined)
    summary = {
        "frames": len(combined), "spp": args.spp, "resolution": [WIDTH, HEIGHT],
        "render_wall_seconds": round(wall, 2),
        "mean_render_ms_per_frame": round(sum(r["render_ms"] for r in combined) / len(combined), 2),
        "renderer": str(exe),
    }
    (out_dir / "render-summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
