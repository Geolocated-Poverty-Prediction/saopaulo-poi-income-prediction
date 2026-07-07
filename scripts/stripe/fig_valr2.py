#!/usr/bin/env python3
"""Validation R² by method and K for the single train/val split (the held-out split).

With one 80/20 split (not CV) there is a single val R² per (method, K), so
this is a line plot. Both tree estimators are shown explicitly: GBR (solid,
circles) and ETR (dashed, squares), with method encoded by colour (PCA blue,
NMF green) and the raw 386-feature model as two horizontal baselines (one per
estimator, red). Showing each estimator as its own line keeps every K sweep
within a single estimator, so the curves isolate the effect of K instead of
hiding a change of estimator. Reads the split summary produced by
aggregate_stripecv.py --tag trainval.

Env overrides:
  VALR2_SUMMARY  summary CSV name under models/ (default stage05_cv_summary_trainval.csv)
  VALR2_OUT      output PNG name under figures/stripe/ (default valr2.png)

Run from repo root:  python scripts/stripe/fig_valr2.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))
from scripts.config import FIGURES_DIR, PROCESSED_DIR  # noqa: E402

MODELS_DIR = PROCESSED_DIR / "models"
SUMMARY = MODELS_DIR / os.environ.get("VALR2_SUMMARY",
                                      "stage05_cv_summary_trainval.csv")
OUT = FIGURES_DIR / "stripe" / os.environ.get("VALR2_OUT", "valr2.png")

METHOD_COLOURS = {"raw": "#d62728", "pca": "#1f77b4", "nmf": "#2ca02c"}
METHOD_LABEL = {"raw": "Raw (386 features)", "pca": "PCA", "nmf": "NMF"}
# Estimator encoded by line/marker style; GBR solid circles, ETR dashed squares.
MODEL_STYLE = {
    "gbr": dict(label="GBR", linestyle="-", marker="o"),
    "et": dict(label="ETR", linestyle="--", marker="s"),
}


def main() -> int:
    cv = pd.read_csv(SUMMARY)
    cv = cv[cv["split"] == "holdout"]

    ks = sorted(cv.loc[cv["method"] != "raw", "k"].unique())
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), sharey=True,
                             gridspec_kw={"wspace": 0.06})

    for ax, m in zip(axes, ("pca", "nmf")):
        for mod in ("gbr", "et"):
            rows = (cv[(cv["method"] == m) & (cv["model"] == mod)]
                    .sort_values("k"))
            if rows.empty:
                continue
            st = MODEL_STYLE[mod]
            ax.plot(rows["k"], rows["cv_r2_mean"], marker=st["marker"],
                    markersize=7, linewidth=1.8, color=METHOD_COLOURS[m],
                    linestyle=st["linestyle"], label=st["label"])

        # Raw 386-feature baselines, one horizontal line per estimator.
        for mod in ("gbr", "et"):
            raw = cv[(cv["method"] == "raw") & (cv["model"] == mod)]
            if raw.empty:
                continue
            rm = float(raw["cv_r2_mean"].iloc[0])
            ax.axhline(rm, color=METHOD_COLOURS["raw"], linewidth=1.6,
                       linestyle=MODEL_STYLE[mod]["linestyle"],
                       label=f"Raw 386, {MODEL_STYLE[mod]['label']}")

        ax.set_xlabel("Number of components K", fontsize=12)
        ax.set_title(METHOD_LABEL[m], fontsize=13, color="black")
        ax.set_xticks(ks)
        ax.grid(True, alpha=0.25, linewidth=0.5)
        ax.set_axisbelow(True)
        ax.legend(fontsize=9, loc="lower right")

    axes[0].set_ylabel("Validation R$^2$", fontsize=12)
    fig.suptitle("Validation on top-performing models by $K$",
                 fontsize=13, y=1.00)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
