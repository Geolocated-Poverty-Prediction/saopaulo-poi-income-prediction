#!/usr/bin/env python3
"""Marginal bootstrap CIs from per-sector held-out predictions.

Reads stage05_holdout_predictions_stripe.csv (from dump_predictions.py)
and bootstraps the held-out indices for each finalist to get a 95% R² CI.
Pure resampling — no model refit here, so it needs only numpy/pandas and
uses the EXACT tuned-finalist predictions. Writes
stage05_marginal_ci_stripe.csv.

Run from repo root:  python scripts/stripe/bootstrap_ci.py --n-boot 2000
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))
from scripts.config import PROCESSED_DIR, SEED  # noqa: E402

MODELS_DIR = PROCESSED_DIR / "models"
# Defaults = block-CV stripe; override via env (ST_PRED/ST_HELD/ST_CI_OUT).
PRED = MODELS_DIR / os.environ.get("ST_PRED", "stage05_holdout_predictions_stripe.csv")
HELD = MODELS_DIR / os.environ.get("ST_HELD", "stage05_holdout_results_stripe.csv")
OUT = MODELS_DIR / os.environ.get("ST_CI_OUT", "stage05_marginal_ci_stripe.csv")


def r2(yt: np.ndarray, yp: np.ndarray) -> float:
    sst = float(np.sum((yt - yt.mean()) ** 2))
    return float("nan") if sst <= 0 else 1.0 - float(np.sum((yp - yt) ** 2)) / sst


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-boot", type=int, default=2000,
                    help="bootstrap replicates per finalist (default 2000)")
    args = ap.parse_args()

    if not PRED.exists():
        raise FileNotFoundError(f"missing {PRED} — run dump_predictions.py first")
    pred = pd.read_csv(PRED, dtype={"CD_SETOR": str})

    # Observed (tuned) held-out R² for reporting alongside the boot mean.
    obs = None
    if HELD.exists():
        h = pd.read_csv(HELD)
        obs = h.set_index(["method", "k", "model"])["holdout_r2"].to_dict()

    rng = np.random.default_rng(SEED + 1)
    keys = pred.drop_duplicates(["method", "k", "model"])[["method", "k", "model"]]
    print(f"=== stripe marginal CIs ({len(keys)} finalists, "
          f"n_boot={args.n_boot}) ===")
    rows = []
    for _, key in keys.iterrows():
        m, k, model = key["method"], int(key["k"]), key["model"]
        sub = pred[(pred["method"] == m) & (pred["k"] == k) & (pred["model"] == model)]
        yt = sub["y_true_log"].to_numpy()
        yp = sub["y_pred_log"].to_numpy()
        n = len(yt)
        vals = np.empty(args.n_boot)
        for i in range(args.n_boot):
            idx = rng.integers(0, n, size=n)
            vals[i] = r2(yt[idx], yp[idx])
        lo, hi, mean = (float(np.percentile(vals, 2.5)),
                        float(np.percentile(vals, 97.5)), float(np.mean(vals)))
        r2obs = float(obs.get((m, k, model), r2(yt, yp))) if obs else r2(yt, yp)
        print(f"  [{m}/K={k}/{model}] obs={r2obs:+.4f} boot={mean:+.4f}  "
              f"95% CI=[{lo:+.4f}, {hi:+.4f}]")
        rows.append({
            "split": "holdout", "method": m, "k": k, "model": model,
            "r2_observed": r2obs, "r2_boot_mean": mean,
            "r2_lo95": lo, "r2_hi95": hi, "n_boot": args.n_boot,
        })

    OUT.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT, index=False)
    print(f"\n[stripe] wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
