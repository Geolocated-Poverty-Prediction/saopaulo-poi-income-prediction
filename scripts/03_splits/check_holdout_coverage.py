#!/usr/bin/env python3
"""Geographic coverage of the held-out set (split diagnostic; Table S7).

The stripe-and-buffer splits are accepted on income-quantile balance.
That test is necessary but not sufficient: a split can be balanced on
the income margin and still miss whole parts of the city, because the
held-out stripes are contiguous bands and the city is not a rectangle.

This script asks the complementary question. For each stratum — latitude
band, distance-from-centre ring, income quintile, POI-count quintile — it
reports the share of sectors assigned to held out, buffer and train/CV,
against the citywide held-out rate. A stratum at 0% is a region the
held-out set never tests.

Latitude bands are equal-width in projected northing, not equal-count.
That is deliberate: the far south is thinly settled, so quantile bands
would average it into denser ground and hide what the check is for.

Needs geopandas — runs in your local env, not the sandbox.

Outputs:
  data/processed/spatial/<split>/holdout_coverage_table.csv
  data/processed/spatial/<split>/holdout_coverage_summary.md
  figures/stage03/fig_holdout_coverage_<split>.png

Run from repo root:  python scripts/03_splits/check_holdout_coverage.py
                     python scripts/03_splits/check_holdout_coverage.py --split holdout
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import geopandas as gpd
import matplotlib
import numpy as np
import pandas as pd

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))
from scripts.config import (  # noqa: E402
    CENSUS_CSV,
    CENSUS_MUNI_CODE,
    FEATURES_DIR,
    FIGURES_STAGE03_DIR,
    SPATIAL_DIR,
    normalize_cd_setor,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# São Paulo city centre, Praça da Sé (WGS84).
CENTRE_LON, CENTRE_LAT = -46.6333, -23.5505

# SIRGAS 2000 / UTM zone 23S — the standard projected CRS for São Paulo.
PROJ_CRS = "EPSG:31983"

# Equal-width latitude bands, north to south.
N_BANDS = 10

# Strata reported, in order: (column, printed label).
STRATA = [
    ("lat_band", "Latitude band (1 = north, 10 = far south)"),
    ("dist_ring", "Distance-from-centre quintile (1 = innermost)"),
    ("income_q", "Income quintile (1 = poorest)"),
    ("poi_q", "POI-count quintile (1 = fewest)"),
]


def load(split: str) -> gpd.GeoDataFrame:
    """Join census geometry, the split's held-out/buffer flags and POI totals."""
    census = pd.read_csv(CENSUS_CSV)
    census = census[census["code_muni"] == CENSUS_MUNI_CODE].copy()
    census["CD_SETOR"] = normalize_cd_setor(census["CD_SETOR"])

    gdf = gpd.GeoDataFrame(
        census.drop(columns="geometry"),
        geometry=gpd.GeoSeries.from_wkt(census["geometry"]),
        crs="EPSG:4674",  # SIRGAS 2000, as in every other stage
    ).to_crs(PROJ_CRS)

    holdout = pd.read_csv(
        SPATIAL_DIR / split / "held_out.csv",
        dtype={"CD_SETOR": str},
    )
    for col in ("is_held_out", "is_buffer_zone"):
        if holdout[col].dtype == object:
            holdout[col] = holdout[col].astype(str).str.lower().eq("true")
    gdf = gdf.merge(holdout, on="CD_SETOR", how="inner", validate="one_to_one")

    # `n_pois` is the precomputed row total; the 386 type columns sum to it
    # exactly, so read the column rather than re-summing (which double-counts).
    pois = pd.read_csv(
        FEATURES_DIR / "sector_poi_type_counts.csv",
        usecols=["CD_SETOR", "n_pois"],
        dtype={"CD_SETOR": str},
    )
    pois["CD_SETOR"] = normalize_cd_setor(pois["CD_SETOR"])
    gdf = gdf.merge(
        pois.rename(columns={"n_pois": "poi_total"}),
        on="CD_SETOR",
        how="left",
        validate="one_to_one",
    )
    gdf["poi_total"] = gdf["poi_total"].fillna(0)

    gdf["assignment"] = np.where(
        gdf["is_held_out"],
        "held_out",
        np.where(gdf["is_buffer_zone"], "buffer", "train_cv"),
    )
    return gdf


def add_strata(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Attach the geographic and distributional strata to compare across."""
    cent = gdf.geometry.centroid
    gdf["x_m"], gdf["y_m"] = cent.x, cent.y

    centre = (
        gpd.GeoSeries.from_xy([CENTRE_LON], [CENTRE_LAT], crs="EPSG:4326")
        .to_crs(PROJ_CRS)
        .iloc[0]
    )
    gdf["dist_centre_km"] = (
        np.hypot(gdf["x_m"] - centre.x, gdf["y_m"] - centre.y) / 1000.0
    )

    edges = np.linspace(gdf["y_m"].min(), gdf["y_m"].max(), N_BANDS + 1)
    band = np.digitize(gdf["y_m"], edges[1:-1], right=True)
    gdf["lat_band"] = (N_BANDS - 1 - band) + 1  # 1 = northernmost

    gdf["dist_ring"] = (
        pd.qcut(gdf["dist_centre_km"], 5, labels=False, duplicates="drop") + 1
    )
    gdf["income_q"] = (
        pd.qcut(gdf["income_pc"], 5, labels=False, duplicates="drop") + 1
    )
    # Rank first: POI totals are tightly clustered, so raw qcut hits
    # duplicate bin edges and silently returns fewer than five bins.
    gdf["poi_q"] = (
        pd.qcut(gdf["poi_total"].rank(method="first"), 5, labels=False) + 1
    )
    return gdf


def coverage(gdf: gpd.GeoDataFrame, by: str, label: str) -> pd.DataFrame:
    """Assignment shares within each level of ``by``."""
    g = gdf.groupby(by, dropna=False)
    out = pd.DataFrame(
        {
            "stratum": label,
            "level": g.size().index.astype(str),
            "n_sectors": g.size().to_numpy(),
            "n_held_out": g["is_held_out"].sum().to_numpy(),
            "pct_held_out": (g["is_held_out"].mean() * 100).to_numpy(),
            "pct_buffer": (g["is_buffer_zone"].mean() * 100).to_numpy(),
            "median_income_pc": g["income_pc"].median().to_numpy(),
            "median_poi_total": g["poi_total"].median().to_numpy(),
        }
    )
    out["pct_train_cv"] = 100 - out["pct_held_out"] - out["pct_buffer"]
    return out.reset_index(drop=True)


def make_figure(
    gdf: gpd.GeoDataFrame, lat_tab: pd.DataFrame, path: Path, split: str
) -> None:
    """Greyscale map of the split, plus held-out share by latitude band.

    Greyscale throughout: EPB charges for colour in print, and these have
    to stay readable without it.
    """
    fig, axes = plt.subplots(1, 2, figsize=(11, 6), width_ratios=[1.25, 1])

    ax = axes[0]
    shades = {"train_cv": "0.80", "buffer": "0.93", "held_out": "0.25"}
    for name, colour in shades.items():
        sub = gdf[gdf["assignment"] == name]
        if len(sub):
            sub.plot(ax=ax, color=colour, linewidth=0, edgecolor="none")
    ax.set_title(f"Split {split}: assignment by sector", fontsize=11)
    ax.set_axis_off()
    handles = [
        plt.Rectangle((0, 0), 1, 1, facecolor=shades[k], edgecolor="0.4", lw=0.5)
        for k in ("held_out", "buffer", "train_cv")
    ]
    ax.legend(
        handles,
        ["Held out", "Buffer (dropped)", "Train / CV"],
        loc="lower left",
        frameon=False,
        fontsize=9,
    )

    ax = axes[1]
    rate = gdf["is_held_out"].mean() * 100
    y = lat_tab["level"].astype(int)
    ax.barh(y, lat_tab["pct_held_out"], color="0.35", height=0.75)
    ax.axvline(rate, color="black", linestyle="--", linewidth=1)
    ax.text(rate, 0.3, f"  citywide {rate:.1f}%", fontsize=8, va="bottom")
    ax.invert_yaxis()
    ax.set_yticks(y)
    ax.set_yticklabels([str(b) for b in y], fontsize=9)
    ax.set_ylabel("Latitude band (1 = north, 10 = far south)", fontsize=9)
    ax.set_xlabel("Share of sectors held out (%)", fontsize=9)
    ax.set_title("Held-out coverage north to south", fontsize=11)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def write_summary(
    gdf: gpd.GeoDataFrame, tabs: dict[str, pd.DataFrame], path: Path, split: str
) -> str:
    """Markdown summary with the per-stratum tables and the headline counts."""
    rate = gdf["is_held_out"].mean() * 100
    held = int(gdf["is_held_out"].sum())
    lat = tabs["lat_band"]
    empty = lat[lat["n_held_out"] == 0]["level"].tolist()
    south = lat[lat["level"].astype(int) >= 7]

    lines = [
        f"# Held-out coverage check — split {split}",
        "",
        f"- Sectors: {len(gdf):,}. Held out: {held:,} ({rate:.2f}%). "
        f"Buffer: {int(gdf['is_buffer_zone'].sum()):,}. "
        f"Train/CV: {int((gdf['assignment'] == 'train_cv').sum()):,}.",
        f"- Latitude bands with no held-out sectors: "
        f"{', '.join(empty) if empty else 'none'}.",
        f"- Southern bands 7-10 hold {int(south['n_held_out'].sum()):,} of "
        f"{held:,} held-out sectors, on {int(south['n_sectors'].sum()):,} of "
        f"{len(gdf):,} sectors "
        f"({south['n_sectors'].sum() / len(gdf) * 100:.1f}% of the city).",
        "",
    ]
    for _, label in STRATA:
        tab = tabs[next(k for k, v in STRATA if v == label)]
        lines += [
            f"## {label}",
            "",
            "| Level | Sectors | Held out | % held out | % buffer | "
            "% train/CV | Median income | Median POIs |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for _, r in tab.iterrows():
            lines.append(
                f"| {r['level']} | {r['n_sectors']:,} | {int(r['n_held_out']):,} | "
                f"{r['pct_held_out']:.1f} | {r['pct_buffer']:.1f} | "
                f"{r['pct_train_cv']:.1f} | {r['median_income_pc']:,.0f} | "
                f"{r['median_poi_total']:,.0f} |"
            )
        lines.append("")

    text = "\n".join(lines)
    path.write_text(text)
    return text


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--split",
        default="holdout",
        help="Split directory under data/processed/spatial (default: holdout).",
    )
    args = p.parse_args()

    gdf = add_strata(load(args.split))

    tabs = {col: coverage(gdf, col, label) for col, label in STRATA}

    out_dir = SPATIAL_DIR / args.split
    out_dir.mkdir(parents=True, exist_ok=True)
    FIGURES_STAGE03_DIR.mkdir(parents=True, exist_ok=True)

    pd.concat(tabs.values(), ignore_index=True).to_csv(
        out_dir / "holdout_coverage_table.csv", index=False
    )
    make_figure(
        gdf,
        tabs["lat_band"],
        FIGURES_STAGE03_DIR / f"fig_holdout_coverage_{args.split}.png",
        args.split,
    )
    print(
        write_summary(
            gdf, tabs, out_dir / "holdout_coverage_summary.md", args.split
        )
    )


if __name__ == "__main__":
    main()
