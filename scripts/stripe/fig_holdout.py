#!/usr/bin/env python3
"""stripe held-out R² per finalist (methods-paper headline figure).

Reads stage05_holdout_results_stripe.csv (best raw + best PCA/NMF, plus
K=5 references). Horizontal bars of held-out R², coloured by method. If
stage05_marginal_ci_stripe.csv exists (from bootstrap_ci.py), draws
95% bootstrap error bars and annotates [lo, hi]; otherwise labels bars
"(no CI)" so the figure is still produced before the bootstrap runs.

Output: figures/stripe/holdout.png
Run from repo root:  python scripts/stripe/fig_holdout.py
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
from scripts.config import FIGURES_DIR, MODEL_LABEL, PROCESSED_DIR  # noqa: E402

MODELS_DIR = PROCESSED_DIR / "models"
# Defaults = block-CV stripe. Override via env for the train/val variant:
# HOLDOUT_RESULTS, HOLDOUT_CI, HOLDOUT_OUT.
RESULTS = MODELS_DIR / os.environ.get("HOLDOUT_RESULTS",
                                      "stage05_holdout_results_stripe.csv")
CI_FILE = MODELS_DIR / os.environ.get("HOLDOUT_CI",
                                      "stage05_marginal_ci_stripe.csv")
OUT = FIGURES_DIR / "stripe" / os.environ.get("HOLDOUT_OUT", "holdout.png")

METHOD_COLOURS = {"raw": "#d62728", "pca": "#1f77b4", "nmf": "#2ca02c"}
METHOD_LABEL = {"raw": "Raw", "pca": "PCA", "nmf": "NMF"}


def _ci_lookup(boot, method, k, model):
    if boot is None:
        return None
    sub = boot[(boot["split"] == "holdout") & (boot["method"] == method)
               & (boot["k"].astype(int) == int(k))
               & (boot["model"].astype(str) == str(model))]
    if sub.empty:
        return None
    r = sub.iloc[0]
    return float(r["r2_lo95"]), float(r["r2_hi95"])


def main() -> int:
    held = pd.read_csv(RESULTS)
    held = held[held["split"] == "holdout"].sort_values("holdout_r2")  # low→high (bottom→top)

    boot = pd.read_csv(CI_FILE) if CI_FILE.exists() else None

    labels, vals, colours, los, his, hascis = [], [], [], [], [], []
    for _, r in held.iterrows():
        m = r["method"]
        ml = MODEL_LABEL.get(str(r["model"]), str(r["model"]))
        lab = (f"{METHOD_LABEL[m]} ({ml})" if m == "raw"
               else f"{METHOD_LABEL[m]}, K={int(r['k'])} ({ml})")
        labels.append(lab)
        vals.append(float(r["holdout_r2"]))
        colours.append(METHOD_COLOURS[m])
        ci = _ci_lookup(boot, m, r["k"], r["model"])
        if ci:
            los.append(ci[0]); his.append(ci[1]); hascis.append(True)
        else:
            los.append(r["holdout_r2"]); his.append(r["holdout_r2"]); hascis.append(False)

    y = list(range(len(labels)))
    fig, ax = plt.subplots(figsize=(8.2, 0.7 * len(labels) + 1.8))
    ax.barh(y, vals, color=colours, alpha=0.85, edgecolor="white", linewidth=0.8)
    for yi, v, lo, hi, hc in zip(y, vals, los, his, hascis):
        if hc:
            ax.errorbar(v, yi, xerr=[[v - lo], [hi - v]], fmt="none",
                        color="black", capsize=4, elinewidth=1.2, alpha=0.75)
        txt = f"{v:.3f} [{lo:.3f}, {hi:.3f}]" if hc else f"{v:.3f} (no CI)"
        ax.text((hi if hc else v) + 0.003, yi, txt, va="center", fontsize=12)

    ax.set_yticks(y); ax.set_yticklabels(labels, fontsize=12)
    ax.set_xlabel("Held-out R²", fontsize=12)
    xmax = max(his) + 0.06
    ax.set_xlim(min(los) - 0.03, xmax)   # lower CI bounds, not just the bars
    ax.set_title("the held-out split (stripe CV): held-out R², best model per method",
                 fontsize=14)
    ax.grid(True, axis="x", alpha=0.25, linestyle="-", linewidth=0.5)
    ax.set_axisbelow(True)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {OUT}  (CIs: {'yes' if boot is not None else 'pending bootstrap'})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
