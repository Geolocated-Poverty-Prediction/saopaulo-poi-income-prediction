#!/usr/bin/env python3
"""Held-out panels (Figure 5) as FOUR separate images, for LaTeX assembly.

Emitting them separately lets the manuscript
assemble the grid with subcaption, so the panel labels are typeset in the
document font and can be cross-referenced individually as Figure N(a),
N(b) and so on.

  _a  observed   income on the training pool (alpha=0.5) + held-out set
  _b  predicted  income on the held-out set, same LogNorm scale as _a
  _c  rel_err    |income - pred| / income on the held-out set
  _d  lisa       residual cluster class on the held-out set

All four are saved at an IDENTICAL figure size with the map axes at an
identical fixed position, and with bbox_inches left at its default rather
than "tight". That matters: a tight bbox crops each panel to its own
content, so the four images would come out at different sizes and the
city would not register across the grid. Panels without a colourbar
simply leave that slot empty, which keeps the maps the same width.

Panel titles are deliberately absent — they belong in the LaTeX
subcaptions.

Needs the predictions from dump_predictions.py AND the classification
from lisa_residuals.py. Needs geopandas — runs in your local env, not
the sandbox.

Output: figures/stripe/<prefix>_{a,b,c,d}.png
Run from repo root, after both inputs exist:
    ST_PRED=stage05_holdout_predictions_trainval.csv \
    ST_HELD=stage05_holdout_results_trainval.csv \
    ST_LISA=stage05_lisa_residuals_trainval.csv \
    ST_SPLITDIR=holdout \
    ST_FIG_PREFIX=obs_pred_error_lisa_trainval \
    python scripts/stripe/obs_pred_error_lisa_panels.py
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import shapely.wkt as swkt  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))
from scripts.config import (  # noqa: E402
    CENSUS_CSV,
    CENSUS_MUNI_CODE,
    FIGURES_DIR,
    PROCESSED_DIR,
    SPATIAL_DIR,
    normalize_cd_setor,
)

MODELS_DIR = PROCESSED_DIR / "models"
PRED = MODELS_DIR / os.environ.get("ST_PRED", "stage05_holdout_predictions_stripe.csv")
HELD = MODELS_DIR / os.environ.get("ST_HELD", "stage05_holdout_results_stripe.csv")
LISA = MODELS_DIR / os.environ.get("ST_LISA", "stage05_lisa_residuals_stripe.csv")
SPLIT = SPATIAL_DIR / os.environ.get("ST_SPLITDIR", "holdout") / "held_out.csv"
PREFIX = os.environ.get("ST_FIG_PREFIX", "obs_pred_error_lisa")
OUT_DIR = FIGURES_DIR / "stripe"

VMIN_DISPLAY, VMAX_DISPLAY = 1_000.0, 25_000.0

# Serif to match the sagej document font, so the tick labels, colourbar
# labels and legend sit alongside LaTeX subcaptions without a typeface clash.
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Nimbus Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
})

# Fixed geometry, shared by all four panels. Each image is placed at the
# same \linewidth in the document, so identical geometry here means the
# maps line up across the printed grid.
# The colourbar slot sits well left of the frame so that the widest tick
# labels ("R$25,000") AND the rotated axis label both fit inside the
# figure. Because these are saved without a tight bbox, anything that
# overruns the right edge is clipped rather than expanding the canvas.
# Each panel is drawn at FIGSIZE then placed at ~0.48\textwidth, i.e. about
# 3.3 in, so everything shrinks by roughly 0.59 on the page. Font sizes here
# are chosen so the rendered result lands near the 9-10 pt body text: 18 pt
# -> ~10.6, 16 pt -> ~9.5. Bigger type needs more room to the right of the
# bar, hence the narrower map.
FIGSIZE = (5.6, 6.0)
MAP_AXES = [0.010, 0.010, 0.655, 0.980]
CBAR_AXES = [0.690, 0.160, 0.040, 0.680]
LABEL_FS, TICK_FS, LEGEND_FS = 18, 16, 16

# Top edge of panel (d)'s legend, in figure coordinates. Measured
# constraint: for x >= 0.40 the municipality reaches down to y=0.551,
# so 0.53 is the highest the legend can sit and still clear the
# outline. Re-measure if the map extent or MAP_AXES changes.
LEGEND_TOP = 0.53

LISA_STYLE = {
    "HH over-prediction cluster": ("Over-prediction cluster", "#ca0020"),
    "LL under-prediction cluster": ("Under-prediction cluster", "#0571b0"),
    "HL over-prediction outlier": ("Over-prediction outlier", "#f4a582"),
    "LH under-prediction outlier": ("Under-prediction outlier", "#92c5de"),
    "not significant": ("Not significant", "#e6e6e6"),
}
CITY_FILL = "#eeeeee"


def pick(args) -> tuple[str, int, str]:
    if args.method and args.k and args.model:
        return args.method, int(args.k), args.model
    held = pd.read_csv(HELD)
    held = held[held["split"] == "holdout"]
    if args.method:
        held = held[held["method"] == args.method]
    top = held.sort_values("holdout_r2", ascending=False).iloc[0]
    return str(top["method"]), int(top["k"]), str(top["model"])


def new_panel(extent) -> tuple[plt.Figure, plt.Axes, plt.Axes]:
    """A figure with the map axes and colourbar slot at fixed positions."""
    fig = plt.figure(figsize=FIGSIZE)
    ax = fig.add_axes(MAP_AXES)
    cax = fig.add_axes(CBAR_AXES)
    cax.set_axis_off()
    ax.set_axis_off()
    ax.set_aspect("equal")
    ax.set_xlim(extent[0], extent[2])
    ax.set_ylim(extent[1], extent[3])
    return fig, ax, cax


def save(fig, suffix: str) -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"{PREFIX}_{suffix}.png"
    # NOT bbox_inches="tight": every panel must keep the same dimensions.
    fig.savefig(path, dpi=300)
    plt.close(fig)
    print(f"  wrote {path.name}")
    return path


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--method", default=None)
    ap.add_argument("--k", type=int, default=None)
    ap.add_argument("--model", default=None)
    args = ap.parse_args()

    for path, who in ((PRED, "dump_predictions.py"), (LISA, "lisa_residuals.py")):
        if not path.exists():
            raise FileNotFoundError(f"missing {path} — run {who} first.")

    pred = pd.read_csv(PRED, dtype={"CD_SETOR": str})
    method, k, model = pick(args)
    sub = pred[(pred["method"] == method) & (pred["k"] == k)
               & (pred["model"] == model)].copy()
    if sub.empty:
        raise SystemExit(f"no predictions for holdout/{method}/K={k}/{model}")
    sub["key"] = normalize_cd_setor(sub["CD_SETOR"])
    sub["observed"] = np.exp(sub["y_true_log"])
    sub["predicted"] = np.exp(sub["y_pred_log"])
    sub["rel_err"] = (sub["observed"] - sub["predicted"]).abs() / sub["observed"]

    lisa = pd.read_csv(LISA, dtype={"CD_SETOR": str})
    lisa["key"] = normalize_cd_setor(lisa["CD_SETOR"])
    pred_df = sub[["key", "observed", "predicted", "rel_err"]].merge(
        lisa[["key", "lisa_class"]], on="key", how="left")
    if int(pred_df["lisa_class"].isna().sum()):
        print(f"  warning: {int(pred_df['lisa_class'].isna().sum())} "
              f"held-out sectors have no LISA class")

    split = pd.read_csv(SPLIT, dtype={"CD_SETOR": str})
    split["key"] = normalize_cd_setor(split["CD_SETOR"])
    pool_keys = set(split[(~split["is_held_out"]) & (~split["is_buffer_zone"])]["key"])
    income = pd.read_csv(CENSUS_CSV, dtype={"CD_SETOR": str},
                         usecols=["CD_SETOR", "code_muni", "income_pc"])
    income = income[income["code_muni"] == CENSUS_MUNI_CODE].copy()
    income["key"] = normalize_cd_setor(income["CD_SETOR"])
    pool_df = income[income["key"].isin(pool_keys)][["key", "income_pc"]].rename(
        columns={"income_pc": "observed"})

    geo = pd.read_csv(CENSUS_CSV, dtype={"CD_SETOR": str},
                      usecols=["CD_SETOR", "code_muni", "geometry"])
    geo = geo[geo["code_muni"] == CENSUS_MUNI_CODE].copy()
    geo["key"] = normalize_cd_setor(geo["CD_SETOR"])
    geo["geometry"] = geo["geometry"].apply(swkt.loads)
    gdf = gpd.GeoDataFrame(geo, geometry="geometry",
                           crs="EPSG:4674").to_crs("EPSG:31983")

    held_g = gdf.merge(pred_df, on="key", how="inner")
    pool_g = gdf.merge(pool_df, on="key", how="inner")
    print(f"  held-out mapped: {len(held_g):,}; pool mapped: {len(pool_g):,}")

    # One extent for every panel, padded so nothing touches the frame.
    x0, y0, x1, y1 = gdf.total_bounds
    pad = 0.02 * max(x1 - x0, y1 - y0)
    extent = (x0 - pad, y0 - pad, x1 + pad, y1 + pad)

    income_norm = LogNorm(vmin=VMIN_DISPLAY, vmax=VMAX_DISPLAY, clip=True)
    emax = float(np.percentile(held_g["rel_err"], 95))
    income_ticks = [1_000, 2_500, 5_000, 10_000, 25_000]

    def add_cbar(fig, cax, mappable, label, ticks=None, ticklabels=None,
                 extend="neither"):
        cax.set_axis_on()
        cb = fig.colorbar(mappable, cax=cax, extend=extend)
        cb.set_label(label, fontsize=LABEL_FS)
        cax.tick_params(labelsize=TICK_FS)
        if ticks is not None:
            cb.set_ticks(ticks)
            if ticklabels is not None:
                cb.set_ticklabels(ticklabels)

    # (a) observed — no colourbar; the subcaption says the scale is (b)'s.
    fig, ax, cax = new_panel(extent)
    gdf.plot(ax=ax, color=CITY_FILL, linewidth=0)
    pool_g.plot(column="observed", ax=ax, cmap="viridis", norm=income_norm,
                linewidth=0, alpha=0.5)
    held_g.plot(column="observed", ax=ax, cmap="viridis", norm=income_norm,
                linewidth=0)
    save(fig, "a")

    # (b) predicted — carries the shared income colourbar.
    fig, ax, cax = new_panel(extent)
    gdf.plot(ax=ax, color=CITY_FILL, linewidth=0)
    held_g.plot(column="predicted", ax=ax, cmap="viridis", norm=income_norm,
                linewidth=0)
    add_cbar(fig, cax,
             plt.cm.ScalarMappable(norm=income_norm, cmap="viridis"),
             "income (R$, log scale)", income_ticks,
             # No "R$" per tick: the axis label carries the unit, and the
             # shorter labels keep the rotated label inside the figure.
             [f"{v:,}" for v in income_ticks], extend="both")
    save(fig, "b")

    # (c) absolute relative error.
    fig, ax, cax = new_panel(extent)
    err_norm = matplotlib.colors.Normalize(vmin=0.0, vmax=emax)
    gdf.plot(ax=ax, color=CITY_FILL, linewidth=0)
    held_g.plot(column="rel_err", ax=ax, cmap="magma", norm=err_norm, linewidth=0)
    add_cbar(fig, cax, plt.cm.ScalarMappable(norm=err_norm, cmap="magma"),
             "relative error", extend="max")
    save(fig, "c")

    # (d) LISA classes. The legend sits right and well up the panel so it
    # does not run toward the bottom edge. Below y=0.55 the municipality
    # never reaches past x=0.36 while the legend's left edge is near
    # x=0.45, so the full labels clear the outline at this height.
    fig, ax, cax = new_panel(extent)
    gdf.plot(ax=ax, color=CITY_FILL, linewidth=0)
    for cls, (_lbl, fill) in LISA_STYLE.items():
        part = held_g[held_g["lisa_class"] == cls]
        if not part.empty:
            part.plot(ax=ax, color=fill, linewidth=0.0, edgecolor="none")
    leg = ax.legend(
        handles=[Patch(facecolor=f, edgecolor="0.35", linewidth=0.4, label=lbl)
                 for lbl, f in LISA_STYLE.values()],
        loc="lower right", bbox_to_anchor=(0.985, 0.0),
        bbox_transform=fig.transFigure,
        frameon=False, fontsize=LEGEND_FS, borderaxespad=0.0,
    )
    # Anchor the legend by its TOP edge, not its bottom: the height depends
    # on LEGEND_FS and on how many classes are present, so a fixed bottom
    # anchor silently pushes the top into the map when either changes.
    # Measuring after a draw and re-anchoring keeps the top at LEGEND_TOP
    # whatever the font size.
    fig.canvas.draw()
    leg_h = leg.get_window_extent().height / fig.bbox.height
    leg.set_bbox_to_anchor((0.985, LEGEND_TOP - leg_h), transform=fig.transFigure)
    save(fig, "d")

    print(f"[stripe] holdout/{method}/K={k}/{model}: 4 panels written to {OUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
