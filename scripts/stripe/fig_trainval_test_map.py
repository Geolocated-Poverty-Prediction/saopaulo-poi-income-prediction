#!/usr/bin/env python3
"""Map of the stripe modelling roles: train / val / test / buffer.

Combines the held-out file (test stripes + 3 km buffer) with the single
80/20 train/val split (trainval) to show every sector's role:
  * test   — held-out stripes (idx 3 & 11)
  * buffer — non-held-out sectors within 3 km of the test stripes
  * val    — one contiguous validation stripe (~20% of the pool), the
             most income-representative of five candidate stripes
             (make_trainval_split.py); no buffer separates it from train
  * train  — the remaining ~80% of the pool
Legend counts are computed from the split files (held_out.csv + the
trainval fold column), not hard-coded; every split sector must have a
census geometry, or the script stops rather than map/count a subset.

Output:
  figures/stripe/trainval_test_map.png   (on-screen preview)
  figures/stripe/trainval_test_map.tiff  (submission TIFF)

The TIFF is written LZW-compressed, RGB, at 600 dpi — the T&F minimum
for combination art (map tone + legend text).

Run from repo root:  python scripts/stripe/fig_trainval_test_map.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
import pandas as pd  # noqa: E402
from shapely import wkt  # noqa: E402

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))
from scripts.config import CENSUS_CSV, FIGURES_DIR, SPATIAL_DIR  # noqa: E402

SPLIT_DIR = SPATIAL_DIR / "trainval"
OUT = FIGURES_DIR / "stripe" / "trainval_test_map.png"
OUT_TIFF = OUT.with_suffix(".tiff")
TIFF_DPI = 600   # T&F minimum for combination art (map tone + legend text)

CRS_GEO = "EPSG:4674"
CRS_METRIC = "EPSG:31983"
COLOURS = {"train": "#4477AA", "val": "#EE6677",
           "test": "#AA3377", "buffer": "#CCCCCC"}
ORDER = ["buffer", "train", "val", "test"]   # draw order (test on top)


def main() -> int:
    held = pd.read_csv(SPLIT_DIR / "held_out.csv", dtype={"CD_SETOR": str})
    folds = pd.read_csv(SPLIT_DIR / "folds_rotated_blocks.csv",
                        dtype={"CD_SETOR": str})
    fold_of = dict(zip(folds["CD_SETOR"], folds["fold_rot0"]))

    def role(r):
        if r["is_held_out"]:
            return "test"
        if r["is_buffer_zone"]:
            return "buffer"
        f = fold_of.get(r["CD_SETOR"])
        if f is None:
            # A pool sector absent from the trainval folds file means the two
            # split files are out of step; don't silently count it as train.
            raise SystemExit(f"pool sector {r['CD_SETOR']} has no fold_rot0 in "
                             f"{SPLIT_DIR / 'folds_rotated_blocks.csv'}; rerun "
                             f"make_trainval_split.py")
        return "val" if f == 0 else "train"

    held["role"] = held.apply(role, axis=1)

    geo = pd.read_csv(CENSUS_CSV, dtype={"CD_SETOR": str},
                      usecols=["CD_SETOR", "geometry"])
    geo["CD_SETOR"] = geo["CD_SETOR"].str.lstrip("S")
    m = geo.merge(held[["CD_SETOR", "role"]], on="CD_SETOR", how="inner")
    missing = set(held["CD_SETOR"]) - set(m["CD_SETOR"])
    if missing:
        raise SystemExit(f"{len(missing)} split sector(s) have no census "
                         f"geometry (e.g. {sorted(missing)[:5]}); the map and "
                         f"legend counts would silently omit them.")
    m["geometry"] = m["geometry"].apply(wkt.loads)
    g = gpd.GeoDataFrame(m, geometry="geometry", crs=CRS_GEO).to_crs(CRS_METRIC)

    counts = held["role"].value_counts().to_dict()
    fig, ax = plt.subplots(figsize=(8, 8))
    for r in ORDER:
        sub = g[g["role"] == r]
        if not sub.empty:
            sub.plot(ax=ax, color=COLOURS[r], linewidth=0, aspect=None)
    ax.set_aspect("equal")
    ax.axis("off")
    LEGEND_NAMES = {
        "buffer": "Buffer zone sectors",
        "train": "Train sectors",
        "val": "Validation sectors",
        "test": "Held-out sectors",
    }
    handles = [Patch(facecolor=COLOURS[r],
                     label=f"{LEGEND_NAMES[r]} (n={counts.get(r, 0):,})")
               for r in ORDER]
    ax.legend(handles=handles, loc="upper left",
              bbox_to_anchor=(1.02, 1.0), fontsize=11, frameon=True,
              borderaxespad=0.0)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=170, bbox_inches="tight")
    # JHDC / T&F submission TIFF: high-res, LZW-compressed.
    fig.savefig(OUT_TIFF, dpi=TIFF_DPI, bbox_inches="tight",
                facecolor="white", pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)

    # Flatten to RGB on white — T&F production discourages an alpha channel.
    from PIL import Image
    with Image.open(OUT_TIFF) as im:
        if im.mode in ("RGBA", "LA", "P"):
            rgba = im.convert("RGBA")
            bg = Image.new("RGB", rgba.size, "white")
            bg.paste(rgba, mask=rgba.split()[-1])
            bg.save(OUT_TIFF, compression="tiff_lzw", dpi=(TIFF_DPI, TIFF_DPI))

    print(f"wrote {OUT} and {OUT_TIFF}  roles: {counts}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
