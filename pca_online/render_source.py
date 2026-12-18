"""Render 46 frames (640x360, 32 spp) with render_live_v16_edge150_top021.exe in 8 parallel chunks."""
import csv
import io
import json
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "outputs" / "final-pca-video" / "source"
EXE = ROOT / "outputs" / "_msvc_src_v16" / "render_live_v16_edge150_top021.exe"
SPP = 32
WIDTH, HEIGHT = 640, 360


def run_chunk(args):
    i, start, end = args
    manifest = OUT / "manifests" / f"chunk-{i}.txt"
    log_csv = OUT / "logs" / f"chunk-{i}.csv"
    log_txt = OUT / "logs" / f"chunk-{i}.log"
    env = {k: v for k, v in os.environ.items() if not k.startswith("ACG_")}
    cmd = [str(EXE), "2", str(WIDTH), str(HEIGHT), str(SPP), "--sequence", "0", str(manifest)]
    t0 = time.perf_counter()
    with log_csv.open("wb") as out, log_txt.open("wb") as err:
        subprocess.run(cmd, stdout=out, stderr=err, env=env, check=True)
    return i, end - start, time.perf_counter() - t0


def read_rows(path):
    raw = path.read_bytes()
    text = raw.decode("utf-16") if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else raw.decode("utf-8-sig")
    return list(csv.DictReader(io.StringIO(text)))


def main():
    meta = json.loads((OUT / "chunks.json").read_text(encoding="utf-8"))
    chunks = [(i, s, e) for i, (s, e) in enumerate(meta["chunks"])]
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=len(chunks)) as pool:
        for i, count, sec in sorted(pool.map(run_chunk, chunks)):
            print(f"chunk {i}: {count} frames in {sec:.1f}s", flush=True)
    wall = time.perf_counter() - t0

    combined = []
    for i, s, e in chunks:
        rows = read_rows(OUT / "logs" / f"chunk-{i}.csv")
        for off, row in enumerate(rows):
            combined.append({
                "frame": s + off, "chunk": i, "spp": int(row["spp"]),
                "render_ms": float(row["render_ms"]), "total_wall_ms": float(row["total_wall_ms"]),
            })
    combined.sort(key=lambda r: r["frame"])
    with (OUT / "render-timings.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["frame", "chunk", "spp", "render_ms", "total_wall_ms"])
        w.writeheader()
        w.writerows(combined)
    summary = {
        "frames": len(combined), "spp": SPP, "resolution": [WIDTH, HEIGHT],
        "render_wall_seconds": round(wall, 2),
        "mean_render_ms_per_frame": round(sum(r["render_ms"] for r in combined) / len(combined), 2),
        "renderer": "outputs/_msvc_src_v16/render_live_v16_edge150_top021.exe",
        "edge_light_gain": 1.50, "main_light_gain": 0.21, "ball_radius_m": 0.0428625,
        "glass_ball_slots": [1, 6, 9, 14],
    }
    (OUT / "render-summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
