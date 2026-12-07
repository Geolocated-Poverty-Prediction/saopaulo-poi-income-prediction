#!/usr/bin/env python3
"""Held-out absolute relative error (ARE) per finalist.

Single-panel figure. For each
finalist it shows the distribution of per-sector ARE,

    ARE = |income - exp(y_pred_log)| / income,

on the held-out test set, as a horizontal box. Whiskers at the 5th/95th
percentile; outliers suppressed (the right tail of ARE is heavy by
construction). x-axis clipped at 1.0 (100% relative error); an
annotation reports the fraction of held-out sectors beyond the clip.

Reads the exact dumped predictions (stage05_holdout_predictions_stripe.csv)
— no refit, only numpy/pandas/matplotlib. Box colours / edge convention
(raw = red with black edge) match the old paper.

Output: figures/stripe/holdout_are_boxplot.png
Run from repo root:  python scripts/stripe/holdout_are_boxplot.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))
from scripts.config import FIGURES_DIR, MODEL_LABEL, PROCESSED_DIR  # noqa: E402

import os  # noqa: E402
MODELS_DIR = PROCESSED_DIR / "models"
PRED = MODELS_DIR / os.environ.get("ST_PRED", "stage05_holdout_predictions_stripe.csv")
HELD = MODELS_DIR / os.environ.get("ST_HELD", "stage05_holdout_results_stripe.csv")
OUT = FIGURES_DIR / "stripe" / os.environ.get("ST_FIG_OUT", "holdout_are_boxplot.png")

METHOD_COLOURS = {"raw": "#d62728", "pca": "#1f77b4", "nmf": "#2ca02c"}
METHOD_LABEL = {"raw": "Raw", "pca": "PCA", "nmf": "NMF"}
X_CLIP = 1.0
WHISKER_LO, WHISKER_HI = 5, 95


def _whisker_stats(values: np.ndarray) -> dict:
    return {
        "med": float(np.median(values)),
        "q1": float(np.percentile(values, 25)),
        "q3": float(np.percentile(values, 75)),
        "whislo": float(np.percentile(values, WHISKER_LO)),
        "whishi": float(np.percentile(values, WHISKER_HI)),
        "fliers": [],
        "mean": float(np.mean(values)),
    }


def _row_label(r) -> str:
    m = r["method"]
    ml = MODEL_LABEL.get(str(r["model"]), str(r["model"]))
    return (f"{METHOD_LABEL[m]} ({ml})" if m == "raw"
            else f"{METHOD_LABEL[m]}, K={int(r['k'])} ({ml})")


def main() -> int:
    if not PRED.exists():
        raise FileNotFoundError(f"missing {PRED} — run dump_predictions.py first.")
    if not HELD.exists():
        raise FileNotFoundError(f"missing {HELD} — run final_holdout.py first.")
    preds = pd.read_csv(PRED, dtype={"CD_SETOR": str})
    preds["income"] = np.exp(preds["y_true_log"])
    preds["income_pred"] = np.exp(preds["y_pred_log"])
    preds["are"] = (preds["income"] - preds["income_pred"]).abs() / preds["income"]

    held = pd.read_csv(HELD)
    held = held[held["split"] == "holdout"].sort_values("holdout_r2", ascending=True)

    labels, colours, edges, ewidths, stats, clip_fracs = [], [], [], [], [], []
    for _, row in held.iterrows():
        grp = preds[(preds["method"] == row["method"]) & (preds["k"] == row["k"])
                    & (preds["model"] == row["model"])]
        if grp.empty:
            raise RuntimeError(f"no predictions for holdout/{row['method']}/K={row['k']}/{row['model']}")
        are = grp["are"].to_numpy()
        stats.append(_whisker_stats(are))
        clip_fracs.append(float(np.mean(are > X_CLIP)))
        labels.append(_row_label(row))
        colours.append(METHOD_COLOURS[row["method"]])
        if row["method"] == "raw":
            edges.append("black"); ewidths.append(1.3)
        else:
            edges.append("white"); ewidths.append(0.6)

    positions = list(range(len(stats)))
    fig, ax = plt.subplots(figsize=(8.2, 0.7 * len(stats) + 2.0))
    bp = ax.bxp(stats, positions=positions, vert=False, showfliers=False,
                patch_artist=True, widths=0.62,
                medianprops=dict(color="black", linewidth=1.2),
                whiskerprops=dict(color="black", linewidth=0.9),
                capprops=dict(color="black", linewidth=0.9),
                boxprops=dict(linewidth=0.6))
    for patch, c, ec, ew in zip(bp["boxes"], colours, edges, ewidths):
        patch.set_facecolor(c); patch.set_alpha(0.88)
        patch.set_edgecolor(ec); patch.set_linewidth(ew)

    ax.set_yticks(positions)
    ax.set_yticklabels(labels, fontsize=12)
    ax.set_ylim(-0.6, len(stats) - 0.5 + 0.9)
    ax.set_xlim(0, X_CLIP)
    ax.set_xlabel("Absolute relative error", fontsize=12)
    ax.tick_params(axis="x", labelsize=12)
    ax.set_title("the held-out split held-out absolute relative error per finalist",
                 fontsize=14)
    ax.grid(True, axis="x", alpha=0.25, linestyle="-", linewidth=0.5)
    ax.set_axisbelow(True)
    ax.text(0.98, 0.96, f"{float(np.mean(clip_fracs)):.1%} of sectors $> 1.0$ not shown",
            transform=ax.transAxes, ha="right", va="top", fontsize=9, alpha=0.75,
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white",
                      edgecolor="none", alpha=0.75))

    legend_handles = [
        Patch(facecolor=METHOD_COLOURS["raw"], edgecolor="black", linewidth=1.3,
              label="Raw (POI count vector, K=386)"),
        Patch(facecolor=METHOD_COLOURS["pca"], label="PCA"),
        Patch(facecolor=METHOD_COLOURS["nmf"], label="NMF"),
    ]
    ax.legend(handles=legend_handles, loc="lower right", fontsize=11, frameon=False)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"[stripe] wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
