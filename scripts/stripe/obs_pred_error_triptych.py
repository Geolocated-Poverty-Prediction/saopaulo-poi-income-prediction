#!/usr/bin/env python3
"""Observed / predicted / ARE choropleth triptych.

Three maps for the held-out top finalist:
  observed  — income on the full train pool + held-out set
              (pool overlaid at alpha=0.5 for spatial context);
  predicted — predicted income on the held-out set;
  rel_err   — absolute relative error |income - pred| / income, held-out.

Held-out observed/predicted come from the EXACT dumped predictions
(stage05_holdout_predictions_stripe.csv) — no refit. Pool observed
income is read straight from the census (no prediction needed; the pool
overlay is the observed panel only).
Colour scales, LogNorm bounds (R$1k–25k), magma error map, and the
2-row mosaic match the old figure so it reads identically.

Needs geopandas — runs in your local env, not the sandbox.

By default uses the top held-out finalist; override with --method/--k/--model.

Output: figures/stripe/obs_pred_error_triptych.png
Run from repo root:  python scripts/stripe/obs_pred_error_triptych.py
"""
from __future__ import annotations

import argparse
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

import os  # noqa: E402
MODELS_DIR = PROCESSED_DIR / "models"
PRED = MODELS_DIR / os.environ.get("ST_PRED", "stage05_holdout_predictions_stripe.csv")
HELD = MODELS_DIR / os.environ.get("ST_HELD", "stage05_holdout_results_stripe.csv")
SPLIT = SPATIAL_DIR / os.environ.get("ST_SPLITDIR", "holdout") / "held_out.csv"
OUT = FIGURES_DIR / "stripe" / os.environ.get("ST_FIG_OUT", "obs_pred_error_triptych.png")

VMIN_DISPLAY, VMAX_DISPLAY = 1_000.0, 25_000.0


def _pick(pred, args):
    if args.method and args.k and args.model:
        return args.method, int(args.k), args.model
    # Narrow the finalists by every selector given (not just --method), and
    # refuse rather than silently plot a model that wasn't asked for.
    held = pd.read_csv(HELD)
    held = held[held["split"] == "holdout"]
    if args.method:
        held = held[held["method"] == args.method]
    if args.k:
        held = held[held["k"].astype(int) == int(args.k)]
    if args.model:
        held = held[held["model"].astype(str) == args.model]
    if held.empty:
        raise SystemExit(f"no held-out finalist matches method={args.method} "
                         f"k={args.k} model={args.model} in {HELD.name}")
    top = held.sort_values("holdout_r2", ascending=False).iloc[0]
    return str(top["method"]), int(top["k"]), str(top["model"])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--method", default=None)
    ap.add_argument("--k", type=int, default=None)
    ap.add_argument("--model", default=None)
    args = ap.parse_args()

    if not PRED.exists():
        raise FileNotFoundError(f"missing {PRED} — run dump_predictions.py first.")
    pred = pd.read_csv(PRED, dtype={"CD_SETOR": str})
    method, k, model = _pick(pred, args)
    sub = pred[(pred["method"] == method) & (pred["k"] == k)
               & (pred["model"] == model)].copy()
    if sub.empty:
        raise SystemExit(f"no predictions for holdout/{method}/K={k}/{model}")
    sub["key"] = normalize_cd_setor(sub["CD_SETOR"])
    sub["observed"] = np.exp(sub["y_true_log"])
    sub["predicted"] = np.exp(sub["y_pred_log"])
    sub["rel_err"] = (sub["observed"] - sub["predicted"]).abs() / sub["observed"]
    pred_df = sub[["key", "observed", "predicted", "rel_err"]]

    # Pool observed income (no prediction needed) for the observed-panel overlay.
    split = pd.read_csv(SPLIT, dtype={"CD_SETOR": str})
    split["key"] = normalize_cd_setor(split["CD_SETOR"])
    pool_keys = set(split[(~split["is_held_out"]) & (~split["is_buffer_zone"])]["key"])
    income = pd.read_csv(CENSUS_CSV, dtype={"CD_SETOR": str},
                         usecols=["CD_SETOR", "code_muni", "income_pc"])
    income = income[income["code_muni"] == CENSUS_MUNI_CODE].copy()
    income["key"] = normalize_cd_setor(income["CD_SETOR"])
    pool_df = income[income["key"].isin(pool_keys)][["key", "income_pc"]].rename(
        columns={"income_pc": "observed"})

    # Geometry.
    geo = pd.read_csv(CENSUS_CSV, dtype={"CD_SETOR": str},
                      usecols=["CD_SETOR", "code_muni", "geometry"])
    geo = geo[geo["code_muni"] == CENSUS_MUNI_CODE].copy()
    geo["key"] = normalize_cd_setor(geo["CD_SETOR"])
    geo["geometry"] = geo["geometry"].apply(swkt.loads)
    gdf = gpd.GeoDataFrame(geo, geometry="geometry", crs="EPSG:4674").to_crs("EPSG:31983")

    held = gdf.merge(pred_df, on="key", how="inner")
    pool = gdf.merge(pool_df, on="key", how="inner")
    print(f"  held-out mapped: {len(held):,}; pool mapped: {len(pool):,}")
    emax = float(np.percentile(held["rel_err"], 95))

    income_norm = LogNorm(vmin=VMIN_DISPLAY, vmax=VMAX_DISPLAY, clip=True)
    fig, ax_dict = plt.subplot_mosaic(
        [[".", "observed", "observed", "."],
         ["predicted", "predicted", "rel_err", "rel_err"]],
        figsize=(15, 15),
        gridspec_kw={"wspace": 0.05, "hspace": 0.05},
    )
    cbar_income_label = "income (R$, log scale)"
    panel_specs = [
        ("observed", "Observed income\n on full training and held-out set\n (buffered sectors excluded)",
         "viridis", {"norm": income_norm}, cbar_income_label, "both"),
        ("predicted", "Predicted income\non held-out set",
         "viridis", {"norm": LogNorm(vmin=VMIN_DISPLAY, vmax=VMAX_DISPLAY, clip=True)},
         cbar_income_label, "both"),
        ("rel_err", "Absolute relative error\non held-out set",
         "magma", {"vmin": 0.0, "vmax": emax}, "relative error", "max"),
    ]
    for col, title, cmap, kw, cbar_label, cbar_extend in panel_specs:
        ax = ax_dict[col]
        gdf.plot(ax=ax, color="#eeeeee", linewidth=0)
        if col == "observed":
            pool.plot(column=col, ax=ax, cmap=cmap, **kw, linewidth=0,
                      legend=False, alpha=0.5)
        axes_before = list(fig.axes)
        held.plot(column=col, ax=ax, cmap=cmap, **kw, linewidth=0, legend=True,
                  alpha=1.0,
                  legend_kwds={"label": cbar_label, "shrink": 0.55, "pad": 0.02,
                               "aspect": 28, "extend": cbar_extend})
        new_axes = [a for a in fig.axes if a not in axes_before]
        if new_axes:
            cax = new_axes[-1]
            cax.yaxis.label.set_fontsize(20)
            cax.tick_params(labelsize=17)
            if col in ("observed", "predicted"):
                ticks = [1_000, 2_500, 5_000, 10_000, 25_000]
                cax.set_yticks(ticks)
                cax.set_yticklabels([f"R${v:,}" for v in ticks])
        ax.set_axis_off()
        ax.set_aspect("equal")
        ax.set_title(title, fontsize=20)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[stripe] holdout/{method}/K={k}/{model}: wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
