"""Sampling layouts over a 20x20 tile used for the strict online PCA fit.

- old56: uniform 8x7 border-inclusive grid (56 points, 26 on tile border).
- new70: 40 perimeter points (11 evenly spaced per side, corners included) + 30 interior
  points (6x5 grid strictly inside). 57% of samples lie on tile edges/corners, which
  strongly constrains per-tile border error and reduces visible 20x20 tile seams.
- new90_24: 90 samples on a 24x24 overlapping window (20x20 core + 2-px halo):
  48 perimeter points (13 per side incl. corners) + 42 interior points (7x6).
"""
import numpy as np


def old56():
    gy, gx = np.meshgrid(
        np.linspace(0, 19, 7).round().astype(int),
        np.linspace(0, 19, 8).round().astype(int),
        indexing="ij",
    )
    return (gy * 20 + gx).reshape(-1)


def new70():
    side = np.round(np.linspace(0, 19, 11)).astype(int)
    pts = set()
    for t in side:
        pts.add((0, int(t)))
        pts.add((19, int(t)))
        pts.add((int(t), 0))
        pts.add((int(t), 19))
    xi = np.round(np.linspace(2, 17, 6)).astype(int)
    yi = np.round(np.linspace(2, 17, 5)).astype(int)
    for y in yi:
        for x in xi:
            pts.add((int(x), int(y)))
    pts = sorted(pts)
    idx = np.array([y * 20 + x for x, y in pts], dtype=int)
    assert len(idx) == 70 and len(set(idx.tolist())) == 70, len(idx)
    return idx


def new90_24():
    """90 samples on a 24x24 window (20x20 core + 2-px halo): 48 perimeter + 42 interior."""
    side = np.round(np.linspace(0, 23, 13)).astype(int)  # 13 per side incl corners -> 48 unique
    pts = set()
    for t in side:
        pts.add((0, int(t)))
        pts.add((23, int(t)))
        pts.add((int(t), 0))
        pts.add((int(t), 23))
    xi = np.round(np.linspace(2, 21, 7)).astype(int)
    yi = np.round(np.linspace(2, 21, 6)).astype(int)
    for y in yi:
        for x in xi:
            pts.add((int(x), int(y)))
    pts = sorted(pts)
    idx = np.array([y * 24 + x for x, y in pts], dtype=int)
    assert len(idx) == 90 and len(set(idx.tolist())) == 90, len(idx)
    return idx


LAYOUTS = {"old56": old56, "new70": new70, "new90_24": new90_24}


def get_layout(name: str):
    if name not in LAYOUTS:
        raise ValueError(f"unknown layout {name!r}; choose from {sorted(LAYOUTS)}")
    return LAYOUTS[name]()
