#!/usr/bin/env python3
"""Predicted-vs-actual + residual histogram for the held-out top finalist.

Two-panel held-out diagnostic:
  (left)  predicted vs. actual log(income) with the y=x diagonal;
  (right) held-out residual histogram (predicted - actual).

Uses the EXACT dumped held-out predictions
(stage05_holdout_predictions_stripe.csv) — no refit, so the points are
the true tuned-finalist predictions (numpy/pandas/matplotlib only).
The held-out points are the honest test-set view. If ST_POOL names the
training-pool predictions (dump_predictions.py --pool-out), those are
overlaid too, labelled in-sample: they are the refit model's predictions
on the very sectors it was fit on, so they sit closer to y = x than any
out-of-sample prediction would.

By default uses the top held-out finalist; override with --method/--k/--model.

Output: figures/stripe/pred_residual_panel.png
Run from repo root:  python scripts/stripe/pred_residual_panel.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))
from scripts.config import FIGURES_DIR, MODEL_LABEL, PROCESSED_DIR  # noqa: E402

import os  # noqa: E402
MODELS_DIR = PROCESSED_DIR / "models"
PRED = MODELS_DIR / os.environ.get("ST_PRED", "stage05_holdout_predictions_stripe.csv")
HELD = MODELS_DIR / os.environ.get("ST_HELD", "stage05_holdout_results_stripe.csv")
# Optional training-pool predictions (from dump_predictions.py --pool-out).
# If set and present, the in-sample training cloud is overlaid on the
# predicted-vs-actual panel.
POOL = MODELS_DIR / os.environ.get("ST_POOL", "__nopool__.csv")
OUT = FIGURES_DIR / "stripe" / os.environ.get("ST_FIG_OUT", "pred_residual_panel.png")
OUT_TIFF = OUT.with_suffix(".tiff")
TIFF_DPI = 600   # T&F minimum for combination art (scatter/hist + text)

METHOD_LABEL = {"raw": "Raw, K=386", "pca": "PCA", "nmf": "NMF"}


def _r2(yt, yp):
    ss_tot = float(np.sum((yt - yt.mean()) ** 2))
    return float("nan") if ss_tot <= 0 else 1 - float(np.sum((yp - yt) ** 2)) / ss_tot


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
    sub = pred[(pred["method"] == method) & (pred["k"] == k) & (pred["model"] == model)]
    if sub.empty:
        raise SystemExit(f"no predictions for holdout/{method}/K={k}/{model}")

    y_held = sub["y_true_log"].to_numpy(dtype=float)
    yp_held = sub["y_pred_log"].to_numpy(dtype=float)
    resid = yp_held - y_held
    r2_held = _r2(y_held, yp_held)
    mean_r = float(np.mean(resid))

    # Optional in-sample training-pool predictions for the same finalist.
    y_train = yp_train = None
    if POOL.exists():
        pool = pd.read_csv(POOL, dtype={"CD_SETOR": str})
        psub = pool[(pool["method"] == method) & (pool["k"] == k)
                    & (pool["model"] == model)]
        if "subset" in psub.columns:
            psub = psub[psub["subset"] == "train"]
        if not psub.empty:
            y_train = psub["y_true_log"].to_numpy(dtype=float)
            yp_train = psub["y_pred_log"].to_numpy(dtype=float)

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(13.0, 6.0))

    # Left: predicted vs actual. Training pool (in-sample) drawn first/faint
    # so the held-out points read on top.
    if y_train is not None:
        ax_l.scatter(y_train, yp_train, s=8, alpha=0.18, color="#1f77b4",
                     edgecolor="none", rasterized=True, zorder=1)
    ax_l.scatter(y_held, yp_held, s=14, alpha=0.55, color="#d62728",
                 edgecolor="white", linewidth=0.3, rasterized=True, zorder=2)
    _all_y = [y_held, yp_held] + ([y_train, yp_train] if y_train is not None else [])
    lo = float(min(a.min() for a in _all_y))
    hi = float(max(a.max() for a in _all_y))
    ax_l.plot([lo, hi], [lo, hi], color="#444", linewidth=1.0, linestyle="--",
              alpha=0.7)
    ax_l.set_xlim(lo, hi); ax_l.set_ylim(lo, hi); ax_l.set_aspect("equal")
    ax_l.set_xlabel("Actual log income", fontsize=16)
    ax_l.set_ylabel("Predicted log income", fontsize=16)
    ax_l.tick_params(labelsize=15)
    ax_l.set_title("Predicted vs. actual log income", fontsize=18)
    ax_l.grid(True, alpha=0.25, linestyle="-", linewidth=0.5)
    from matplotlib.lines import Line2D
    handles = []
    if y_train is not None:
        r2_train = _r2(y_train, yp_train)
        handles.append(
            Line2D([], [], marker="o", linestyle="None", color="#1f77b4",
                   markersize=9, alpha=0.6, markeredgecolor="none",
                   label=f"Training, in-sample\n(n={len(y_train):,}, "
                         f"$R^2$={r2_train:+.3f})"))
    handles += [
        Line2D([], [], marker="o", linestyle="None", color="#d62728",
               markersize=9, alpha=0.8, markeredgecolor="white", markeredgewidth=0.3,
               label=f"Held-out  (n={len(y_held):,}, $R^2$={r2_held:+.3f})"),
        Line2D([], [], color="#444", linewidth=1.0, linestyle="--", alpha=0.7,
               label="y = x"),
    ]
    ax_l.legend(handles=handles, loc="upper left", fontsize=15, framealpha=0.92)

    # Right: held-out residual histogram.
    ax_r.hist(resid, bins=60, color="#d62728", alpha=0.78, edgecolor="white",
              linewidth=0.6)
    ax_r.axvline(0, color="#444", linewidth=1.1, linestyle="--", alpha=0.85)
    ax_r.axvline(mean_r, color="#1f77b4", linewidth=1.2, alpha=0.85,
                 label=f"mean = {mean_r:+.3f}")
    ax_r.set_xlabel("Held-out residual (predicted − actual, log income)", fontsize=14)
    ax_r.set_ylabel("Number of sectors", fontsize=16)
    ax_r.tick_params(labelsize=15)
    ax_r.set_title("Residuals for held-out set", fontsize=18)
    ax_r.grid(True, alpha=0.25, linestyle="-", linewidth=0.5)
    # Headroom so the tallest bars and the legend don't collide with the top.
    ax_r.set_ylim(top=ax_r.get_ylim()[1] * 1.15)
    ax_r.legend(loc="upper right", fontsize=15, framealpha=0.92)

    mlabel = METHOD_LABEL.get(method, method)
    # METHOD_LABEL["raw"] already carries its K, so only add K for PCA/NMF.
    kpart = "" if method == "raw" else f", $K={k}$"
    fig.suptitle(
        f"Held-out diagnostics ({mlabel}{kpart}, {MODEL_LABEL.get(model, model)})",
        fontsize=18, y=1.0)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=300, bbox_inches="tight", pad_inches=0.3)
    # JHDC / T&F submission TIFF: high-res, LZW-compressed.
    fig.savefig(OUT_TIFF, dpi=TIFF_DPI, bbox_inches="tight", pad_inches=0.3,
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

    print(f"[stripe] holdout/{method}/K={k}/{model}: held-out R2={r2_held:.4f} "
          f"resid mean={mean_r:+.4f}")
    print(f"[stripe] wrote {OUT} and {OUT_TIFF}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
