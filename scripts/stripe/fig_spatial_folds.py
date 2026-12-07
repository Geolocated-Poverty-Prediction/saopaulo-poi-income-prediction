#!/usr/bin/env python3
"""Rotated-block CV design on the holdout split: maps of the 20 spatial folds.

The training pool is tiled with 6 km × 6 km blocks at four rotation angles
(0°, 22.5°, 45°, 67.5°); at each angle the blocks are snake-drafted into
five folds (assign_spatial_folds.py), giving 4 × 5 = 20 folds. This is the
cross-validation design, not the held-out test stripes. The figure draws
one map per rotation, colouring each census sector by its fold (0–4).

Geometry is stored in SIRGAS 2000 (EPSG:4674) and projected to UTM 23S
(EPSG:31983) before plotting, so the city's shape is not stretched.

Inputs:
  data/processed/spatial/holdout/folds_rotated_blocks.csv  (CD_SETOR → fold per rotation)
  data/income_sp_census_2022.csv  (CD_SETOR, WKT geometry; via config.CENSUS_CSV)
The two key formats differ by a leading 'S' on the geometry file.

Output: figures/stripe/spatial_folds.png
Run from repo root:  python scripts/stripe/fig_spatial_folds.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
import geopandas as gpd  # noqa: E402
import pandas as pd  # noqa: E402
from shapely import wkt  # noqa: E402

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))
from scripts.config import CENSUS_CSV, FIGURES_DIR, SPATIAL_DIR  # noqa: E402

FOLDS = SPATIAL_DIR / "holdout" / "folds_rotated_blocks.csv"
GEO = CENSUS_CSV
OUT = FIGURES_DIR / "stripe" / "spatial_folds.png"

# fold column suffix -> actual angle (columns are named by truncated angle)
ROTATIONS = {0: "0°", 22: "22.5°", 45: "45°", 67: "67.5°"}
CRS_GEO = "EPSG:4674"      # SIRGAS 2000, as stored in the census file
CRS_METRIC = "EPSG:31983"  # SIRGAS 2000 / UTM 23S, for undistorted maps
# Five well-separated, colour-blind-friendly hues for the folds.
STRIPE_COLOURS = ["#4477AA", "#EE6677", "#228833", "#CCBB44", "#AA3377"]


def main() -> int:
    folds = pd.read_csv(FOLDS, dtype={"CD_SETOR": str})

    geo = pd.read_csv(GEO, dtype={"CD_SETOR": str}, usecols=["CD_SETOR", "geometry"])
    geo["key"] = geo["CD_SETOR"].str.lstrip("S")
    geo = geo[geo["key"].isin(set(folds["CD_SETOR"]))].copy()
    geo["geometry"] = geo["geometry"].apply(wkt.loads)
    gdf = gpd.GeoDataFrame(geo, geometry="geometry", crs=CRS_GEO).to_crs(CRS_METRIC)

    gdf = gdf.merge(folds, left_on="key", right_on="CD_SETOR", how="left")

    cmap = matplotlib.colors.ListedColormap(STRIPE_COLOURS)
    norm = matplotlib.colors.BoundaryNorm(range(6), cmap.N)

    fig, axes = plt.subplots(2, 2, figsize=(11, 11))
    for ax, (rot, rot_label) in zip(axes.ravel(), ROTATIONS.items()):
        col = f"fold_rot{rot}"
        gdf.plot(column=col, ax=ax, cmap=cmap, norm=norm,
                 linewidth=0, antialiased=False)
        ax.set_title(f"Block rotation {rot_label}  (folds 0–4)", fontsize=13)
        ax.set_aspect("equal")
        ax.axis("off")

    handles = [Patch(facecolor=STRIPE_COLOURS[i], label=f"fold {i}")
               for i in range(5)]
    fig.legend(handles=handles, loc="lower center", ncol=5, fontsize=11,
               frameon=False, bbox_to_anchor=(0.5, 0.02))
    fig.suptitle("Rotated-block spatial CV: the 20 folds "
                 "(4 rotations × 5 folds of 6 km blocks)", fontsize=15, y=0.97)
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=170, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
