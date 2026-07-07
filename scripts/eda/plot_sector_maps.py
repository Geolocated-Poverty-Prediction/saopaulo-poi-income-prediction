#!/usr/bin/env python3
"""
EDA maps for São Paulo city at the census-sector level.

Produces four PNGs:

  figures/overview/map_income_pc.png
      Choropleth of income per census sector.

  figures/overview/map_poi_count.png
      Choropleth of per-sector POI retrieval counts (n_pois,
      capped at the per-sector target of 60). Shows that the
      Stage 01 extraction covered the city; saturation at 60 is
      expected and discussed in the caption / methodology.

  figures/overview/map_poi_vs_income.png
      The POI-count and income panels composed side by side
      (POI count left, income right) for at-a-glance comparison
      of the centre–periphery POI and income gradients.

  figures/overview/map_poi_coverage.png
      Binary map of which sectors have ≥1 POI after Stage 01.
      Post-recovery (2026-04-30) this is degenerate — every
      sector has ≥1 POI — but the function is retained so the
      coverage check can be re-run if the extraction is ever
      rebuilt from scratch.

Usage:
  python scripts/eda/plot_sector_maps.py

  # Custom inputs or outputs:
  python scripts/eda/plot_sector_maps.py \\
      --census data/income_metropolis_sp_census_2022_final_clean_filtered.csv \\
      --poi-counts data/processed/features/sector_poi_type_counts.csv \\
      --out-dir figures

Dependencies: geopandas, shapely, matplotlib, pandas.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap, LogNorm
from shapely import wkt

# Make `scripts.config` importable when invoked as a script
# (the intermediate directory `eda` shadows no import path, but we
# insert the repo root onto sys.path for consistency with the rest
# of the pipeline).
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.config import (  # noqa: E402  (import-after-sys.path)
    CENSUS_CSV,
    CENSUS_MUNI_CODE,
    FEATURES_DIR,
    FIGURES_OVERVIEW_DIR,
    normalize_cd_setor,
)

DEFAULT_CENSUS = CENSUS_CSV
DEFAULT_POI_COUNTS = FEATURES_DIR / "sector_poi_type_counts.csv"
DEFAULT_OUT_DIR = FIGURES_OVERVIEW_DIR


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_sp_sectors(census_path: Path) -> gpd.GeoDataFrame:
    """Load SP city sectors from the census CSV, parse WKT, return a GeoDataFrame."""
    df = pd.read_csv(
        census_path,
        dtype={"CD_SETOR": str},
        usecols=["CD_SETOR", "code_muni", "income_pc", "geometry"],
    )
    sp = df[df["code_muni"] == CENSUS_MUNI_CODE].copy()
    if sp.empty:
        raise RuntimeError(f"No sectors with code_muni={CENSUS_MUNI_CODE} in {census_path}")

    # Strip the leading 'S' to match POI `sector_id` format.
    sp["CD_SETOR_key"] = normalize_cd_setor(sp["CD_SETOR"])

    sp["geometry"] = sp["geometry"].apply(wkt.loads)
    # CRS per docs/data_dictionary.md: EPSG:4674 (SIRGAS 2000, geographic)
    # — IBGE's canonical publication CRS for census sectors. For area or
    # distance calculations, reproject to EPSG:31983 (SIRGAS 2000 / UTM 23S).
    gdf = gpd.GeoDataFrame(sp, geometry="geometry", crs="EPSG:4674")
    return gdf


def load_poi_counts(counts_path: Path) -> pd.DataFrame:
    """Load the per-sector POI count table produced by build_naive_embeddings.py."""
    df = pd.read_csv(counts_path, dtype={"CD_SETOR": str}, usecols=["CD_SETOR", "n_pois"])
    return df


# ---------------------------------------------------------------------------
# Plot helpers
# ---------------------------------------------------------------------------

def _style_axes(ax: plt.Axes, title: str) -> None:
    ax.set_title(title, fontsize=18, pad=10)
    ax.set_axis_off()
    ax.set_aspect("equal")


def plot_income_choropleth(gdf: gpd.GeoDataFrame, out_path: Path) -> None:
    """Income choropleth for SP city.

    Color is mapped on a log scale (via matplotlib's LogNorm) so the
    centre–periphery gradient is visually legible despite the >300×
    spread in raw R$. The colorbar is labelled in R$ values at
    log-spaced tick positions, so readers see real currency units
    rather than `log(R$)` numbers. Plotting log(income_pc) on a linear
    colorbar would force readers to mental-exponentiate; plotting raw
    income_pc on a linear colorbar squashes 99% of sectors into the
    same dark colour because of the long upper tail (R$140k+
    outliers).
    """
    fig, ax = plt.subplots(figsize=(10, 10), dpi=150)

    gdf = gdf.copy()
    valid = gdf["income_pc"].notna() & (gdf["income_pc"] > 0)
    # LogNorm can't handle <=0; render those as missing so the
    # colormap is well-defined on the input column.
    gdf.loc[~valid, "income_pc"] = np.nan

    # Color-scale bounds. Round R$ values chosen to sit near the 1st
    # and 99th percentiles of the SP-city income distribution — outliers
    # at either end saturate to the corresponding colour. Matches the
    # display range of the legacy `map_poi_vs_income.png` figure
    # (log 7.5 ≈ R$1,800 to log 10 ≈ R$22,000), rounded for clean
    # colorbar ticks. `clip=True` keeps the LogNorm well-defined for
    # out-of-range values; `extend="both"` puts arrows on the colorbar
    # so readers see that the scale is clipped.
    VMIN_DISPLAY = 1_000.0    # ≈ 0.4th percentile (lowest ~100 sectors saturate)
    VMAX_DISPLAY = 25_000.0   # ≈ 99.3rd percentile (top ~190 sectors saturate)

    gdf.plot(
        column="income_pc",
        ax=ax,
        cmap="cividis",
        norm=LogNorm(vmin=VMIN_DISPLAY, vmax=VMAX_DISPLAY, clip=True),
        linewidth=0,  # 26k tiny polygons — edges would just smear to black
        legend=True,
        legend_kwds={
            "label": "income (R$, log scale)",
            "shrink": 0.55,
            "aspect": 30,
            "extend": "both",
            "pad": 0.02,
        },
        missing_kwds={"color": "lightgrey", "label": "no data"},
    )

    # Override the colorbar ticks to land on human-readable R$ values
    # at log-spaced positions inside the display range.
    cbar_ax = fig.axes[-1]  # geopandas appends the colorbar axes last
    tick_values = [1_000, 2_500, 5_000, 10_000, 25_000]
    cbar_ax.set_yticks(tick_values)
    cbar_ax.set_yticklabels([f"R${v:,}" for v in tick_values])
    cbar_ax.tick_params(labelsize=20)
    cbar_ax.yaxis.label.set_fontsize(20)
    cbar_ax.yaxis.labelpad = 15

    n_valid = int(valid.sum())
    median_income = float(gdf.loc[valid, "income_pc"].median())
    ax.set_title(
        "Monthly income by census sector",
        fontsize=22, pad=45,
    )
    ax.text(
        0.5, 1.005,
        f"n: {n_valid:,} | median: R${median_income:,.0f}",
        transform=ax.transAxes, ha="center", va="bottom", fontsize=20,
    )
    ax.set_axis_off()
    ax.set_aspect("equal")

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, facecolor="white")
    plt.close(fig)
    print(f"  Wrote {out_path}")


def plot_poi_count(gdf: gpd.GeoDataFrame, out_path: Path) -> None:
    """Per-sector POI retrieval count choropleth for SP city.

    Counts are capped at the per-sector target of 60 by the Stage 01
    extraction design (see methodology.md §"Stage 01 parameters"),
    so saturation at the upper end of the colorbar is expected and
    is the data-coverage signal this figure is meant to convey.
    The cap context should be noted in the manuscript caption.
    """
    fig, ax = plt.subplots(figsize=(10, 10), dpi=150)

    gdf = gdf.copy()
    n_pois = gdf["n_pois"].fillna(0)

    gdf.plot(
        column="n_pois",
        ax=ax,
        cmap="cividis",
        linewidth=0,
        legend=True,
        legend_kwds={
            "label": "POIs retrieved per sector",
            "shrink": 0.55,
            "aspect": 30,
            "pad": 0.02,
        },
        vmin=0,
        vmax=60,
        missing_kwds={"color": "lightgrey", "label": "no data"},
    )

    cbar_ax = fig.axes[-1]
    cbar_ax.tick_params(labelsize=20)
    cbar_ax.yaxis.label.set_fontsize(20)
    cbar_ax.yaxis.labelpad = 15

    median_count = int(n_pois.median())
    ax.set_title(
        "POIs retrieved per census sector",
        fontsize=22, pad=45,
    )
    ax.text(
        0.5, 1.005,
        f"n: {len(gdf):,} | median: {median_count}",
        transform=ax.transAxes, ha="center", va="bottom", fontsize=20,
    )
    ax.set_axis_off()
    ax.set_aspect("equal")

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, facecolor="white")
    plt.close(fig)
    print(f"  Wrote {out_path}")


def combine_poi_vs_income(poi_path: Path, income_path: Path, out_path: Path) -> None:
    """Compose `map_poi_count.png` and `map_income_pc.png` side by side.

    Reads the two already-rendered panels and lays them out left
    (POI count) / right (income) in a single figure. Compositing the
    saved PNGs — rather than re-plotting — guarantees the combined
    figure is pixel-identical to the standalone panels, including
    their colorbars and titles.
    """
    poi_img = plt.imread(poi_path)
    income_img = plt.imread(income_path)

    fig, axes = plt.subplots(1, 2, figsize=(20, 10), dpi=150)
    for ax, img in zip(axes, (poi_img, income_img)):
        ax.imshow(img)
        ax.set_axis_off()

    fig.subplots_adjust(left=0, right=1, top=1, bottom=0, wspace=0.02)
    fig.savefig(out_path, dpi=300, facecolor="white")
    plt.close(fig)
    print(f"  Wrote {out_path}")


def plot_poi_coverage(gdf: gpd.GeoDataFrame, out_path: Path) -> None:
    """
    Binary coverage map: sectors with ≥1 POI vs sectors with 0.
    """
    fig, ax = plt.subplots(figsize=(10, 10), dpi=150)

    has_poi = gdf["n_pois"].fillna(0) > 0
    gdf = gdf.copy()
    gdf["has_poi"] = has_poi

    # Two-category categorical plot: red for missing, teal for covered.
    cmap = ListedColormap(["#d62728", "#2aa198"])  # [no, yes]
    gdf.plot(
        column="has_poi",
        ax=ax,
        categorical=True,
        cmap=cmap,
        linewidth=0,
        legend=True,
        legend_kwds={
            "loc": "lower right",
            "frameon": True,
            "title": "POI coverage",
        },
    )

    # Relabel the legend so it reads "has POIs" / "no POIs" with counts.
    n_yes = int(has_poi.sum())
    n_no = int((~has_poi).sum())
    handles = ax.get_legend().legend_handles if hasattr(ax.get_legend(), "legend_handles") \
        else ax.get_legend().legendHandles
    if len(handles) >= 2:
        # Legend entries come out in categorical order: False, True
        handles[0].set_label(f"no POIs  (n={n_no:,})")
        handles[1].set_label(f"≥1 POI   (n={n_yes:,})")
        ax.legend(
            handles=handles,
            loc="lower right",
            frameon=True,
            title="POI coverage (Stage 01)",
        )

    _style_axes(
        ax,
        f"São Paulo city — sector POI coverage after Stage 01\n"
        f"{n_yes:,} / {len(gdf):,} sectors covered  "
        f"({n_yes / len(gdf) * 100:.1f}%); {n_no:,} gaps",
    )

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  Wrote {out_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--census", type=Path, default=DEFAULT_CENSUS)
    parser.add_argument("--poi-counts", type=Path, default=DEFAULT_POI_COUNTS)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading sectors from {args.census}...")
    gdf = load_sp_sectors(args.census)
    print(f"  Loaded {len(gdf):,} SP city sectors.")

    print(f"Loading POI counts from {args.poi_counts}...")
    counts = load_poi_counts(args.poi_counts)
    print(f"  Loaded counts for {len(counts):,} sectors.")

    # Join POI counts onto the geometry on the stripped key.
    gdf = gdf.merge(
        counts,
        left_on="CD_SETOR_key",
        right_on="CD_SETOR",
        suffixes=(
            "",
            "_poi"),
        how="left")

    print("\nPlotting income choropleth...")
    plot_income_choropleth(gdf, args.out_dir / "map_income_pc.png")

    print("Plotting POI-count map...")
    plot_poi_count(gdf, args.out_dir / "map_poi_count.png")

    print("Composing combined POI-vs-income figure...")
    combine_poi_vs_income(
        args.out_dir / "map_poi_count.png",
        args.out_dir / "map_income_pc.png",
        args.out_dir / "map_poi_vs_income.png",
    )

    print("Plotting POI-coverage map...")
    plot_poi_coverage(gdf, args.out_dir / "map_poi_coverage.png")

    print("\nDone.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
