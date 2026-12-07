#!/usr/bin/env python3
"""Combined stripe held-out figure: R² bars + ARE boxplot, shared axis.

Re-plots the two stripe held-out views as a single two-panel figure
with one shared y-axis of finalists:

  left  — held-out R² per finalist (bars + 95% bootstrap CIs), the
          headline figure from fig_holdout.py;
  right — held-out absolute relative error (ARE) per finalist (horizontal
          boxes, 5th/95th whiskers, x clipped at 1.0), from
          holdout_are_boxplot.py.

Both panels read the same finalist table (stage05_holdout_results_stripe.csv,
sorted ascending by holdout_r2), so the rows line up exactly and the
finalist labels are drawn once, on the left. This script re-derives both
panels from the CSV outputs — it does not read the standalone PNGs, and the
per-figure scripts (fig_holdout.py / holdout_are_boxplot.py) are left
untouched. Pure numpy/pandas/matplotlib; no refit.

Output: figures/stripe/holdout_combined.png
Run from repo root:  python scripts/stripe/combine_holdout_figs.py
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
HELD = MODELS_DIR / os.environ.get("ST_HELD", "stage05_holdout_results_stripe.csv")
PRED = MODELS_DIR / os.environ.get("ST_PRED", "stage05_holdout_predictions_stripe.csv")
CI = MODELS_DIR / os.environ.get("ST_CI", "stage05_marginal_ci_stripe.csv")
OUT = FIGURES_DIR / "stripe" / os.environ.get("ST_FIG_OUT", "holdout_combined.png")
OUT_TIFF = OUT.with_suffix(".tiff")
TIFF_DPI = 600   # T&F minimum for combination art (bars/boxes + text)

METHOD_COLOURS = {"raw": "#d62728", "pca": "#1f77b4", "nmf": "#2ca02c"}
METHOD_LABEL = {"raw": "Raw", "pca": "PCA", "nmf": "NMF"}
# Same abbreviations as the manuscript's Modelling and Evaluation section,
# so any finalist (not just GBR/ETR) gets a readable label.
X_CLIP = 1.0
WHISKER_LO, WHISKER_HI = 5, 95


def _model_label(model) -> str:
    return MODEL_LABEL.get(str(model), str(model))


def _row_label(r) -> str:
    m = r["method"]
    ml = _model_label(r["model"])
    return (f"{METHOD_LABEL[m]} ({ml})" if m == "raw"
            else f"{METHOD_LABEL[m]}, K={int(r['k'])} ({ml})")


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


def main() -> int:
    if not HELD.exists():
        raise FileNotFoundError(f"missing {HELD} — run final_holdout.py first.")
    if not PRED.exists():
        raise FileNotFoundError(f"missing {PRED} — run dump_predictions.py first.")

    held = pd.read_csv(HELD)
    held = held[held["split"] == "holdout"].sort_values("holdout_r2", ascending=True)

    boot = pd.read_csv(CI) if CI.exists() else None

    preds = pd.read_csv(PRED, dtype={"CD_SETOR": str})
    preds["income"] = np.exp(preds["y_true_log"])
    preds["income_pred"] = np.exp(preds["y_pred_log"])
    preds["are"] = (preds["income"] - preds["income_pred"]).abs() / preds["income"]

    # Walk the shared (sorted) finalist table once; both panels stay in lockstep.
    labels, colours, edges, ewidths = [], [], [], []
    r2_vals, los, his, hascis = [], [], [], []
    are_stats, clip_fracs = [], []
    for _, row in held.iterrows():
        m = row["method"]
        labels.append(_row_label(row))
        colours.append(METHOD_COLOURS[m])
        edges.append("black" if m == "raw" else "white")
        ewidths.append(1.3 if m == "raw" else 0.6)

        v = float(row["holdout_r2"])
        r2_vals.append(v)
        ci = _ci_lookup(boot, m, row["k"], row["model"])
        if ci:
            los.append(ci[0]); his.append(ci[1]); hascis.append(True)
        else:
            los.append(v); his.append(v); hascis.append(False)

        grp = preds[(preds["method"] == m) & (preds["k"] == row["k"])
                    & (preds["model"] == row["model"])]
        if grp.empty:
            raise RuntimeError(f"no predictions for holdout/{m}/K={row['k']}/{row['model']}")
        are = grp["are"].to_numpy()
        are_stats.append(_whisker_stats(are))
        clip_fracs.append(float(np.mean(are > X_CLIP)))

    y = list(range(len(labels)))
    fig, (ax_r2, ax_are) = plt.subplots(
        1, 2, figsize=(13.5, 0.7 * len(labels) + 2.2), sharey=True,
        gridspec_kw={"wspace": 0.10},
    )

    # ---- left panel: held-out R² bars + bootstrap CIs ----
    ax_r2.barh(y, r2_vals, height=0.62, color=colours, alpha=0.85,
               edgecolor="white", linewidth=0.8)
    for yi, v, lo, hi, hc in zip(y, r2_vals, los, his, hascis):
        if hc:
            ax_r2.errorbar(v, yi, xerr=[[v - lo], [hi - v]], fmt="none",
                           color="black", capsize=4, elinewidth=1.2, alpha=0.75)
        txt = f"{v:.3f} [{lo:.3f}, {hi:.3f}]" if hc else f"{v:.3f} (no CI)"
        ax_r2.text((hi if hc else v) + 0.003, yi, txt, va="center", fontsize=13)
    ax_r2.set_xlabel("Held-out R²", fontsize=15)
    ax_r2.tick_params(axis="x", labelsize=15)
    # 0.5-0.8 is the paper's range; widen only if a bar, CI or its [lo, hi]
    # annotation (~0.12 of axis) would otherwise be clipped.
    ax_r2.set_xlim(min(0.5, min(los) - 0.02), max(0.8, max(his) + 0.12))
    ax_r2.set_title("Held-out R²", fontsize=16)
    ax_r2.grid(True, axis="x", alpha=0.25, linestyle="-", linewidth=0.5)
    ax_r2.set_axisbelow(True)

    # ---- right panel: held-out ARE boxplot ----
    bp = ax_are.bxp(are_stats, positions=y, vert=False, showfliers=False,
                    patch_artist=True, widths=0.62,
                    medianprops=dict(color="black", linewidth=1.2),
                    whiskerprops=dict(color="black", linewidth=0.9),
                    capprops=dict(color="black", linewidth=0.9),
                    boxprops=dict(linewidth=0.6))
    for patch, c, ec, ew in zip(bp["boxes"], colours, edges, ewidths):
        patch.set_facecolor(c); patch.set_alpha(0.88)
        patch.set_edgecolor(ec); patch.set_linewidth(ew)
    ax_are.set_xlim(0, X_CLIP)
    ax_are.set_xlabel("Absolute relative error", fontsize=15)
    ax_are.tick_params(axis="x", labelsize=15)
    ax_are.set_title("Held-out absolute relative error", fontsize=16)
    ax_are.grid(True, axis="x", alpha=0.25, linestyle="-", linewidth=0.5)
    ax_are.set_axisbelow(True)
    ax_are.text(0.98, 0.02, f"({float(np.mean(clip_fracs)):.1%} of sectors $> 1.0$ not shown)",
                transform=ax_are.transAxes, ha="right", va="bottom", fontsize=12, alpha=0.75,
                bbox=dict(boxstyle="round,pad=0.25", facecolor="white",
                          edgecolor="none", alpha=0.75))
    # Set the shared finalist labels last: ax.bxp(positions=...) above resets
    # the (shared) y ticks, so labels applied before it would be overwritten.
    ax_r2.set_yticks(y)
    ax_r2.set_yticklabels(labels, fontsize=15)
    ax_r2.set_ylim(-0.85, len(labels) - 0.4)
    fig.suptitle("Performance for top-performing models", fontsize=18, y=0.99)

    # One shared method legend, centred beneath both panels.
    legend_handles = [
        Patch(facecolor=METHOD_COLOURS["raw"], edgecolor="black", linewidth=1.3,
              label="Raw (POI count vector, K=386)"),
        Patch(facecolor=METHOD_COLOURS["pca"], label="PCA"),
        Patch(facecolor=METHOD_COLOURS["nmf"], label="NMF"),
    ]
    fig.legend(handles=legend_handles, loc="lower center", ncol=3, fontsize=14,
               frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.subplots_adjust(bottom=0.21)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=180, bbox_inches="tight")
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

    print(f"[stripe] wrote {OUT} and {OUT_TIFF}  "
          f"(CIs: {'yes' if boot is not None else 'pending bootstrap'})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
