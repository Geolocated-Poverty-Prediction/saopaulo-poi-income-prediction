#!/usr/bin/env python3
"""Aggregate the stripe-CV sweep for the held-out split.

The shared aggregate_cv only recognises single-letter split tags
(`split_[A-Z]`), so the `stripecv` tag needs its own walker. Globs
`models/stripecv/{method}_K*/rot0_fold*_models.csv`, groups by
(method, k, model), and computes mean/std/SEM of the validation metrics
across the 5 stripe folds — same column schema as
stage05_cv_summary_stripe.csv so downstream scripts can consume it.

The output keeps `split == "holdout"` so the existing finalist-picker and
figure code (which filter on "holdout") work unchanged.

Output: data/processed/models/stage05_cv_summary_stripecv.csv
Run from repo root:  python scripts/stripe/aggregate_stripecv.py
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))
from scripts.config import PROCESSED_DIR  # noqa: E402

MODELS_DIR = PROCESSED_DIR / "models"

_PATH_RE = re.compile(r"(?P<method>[a-z]+)_K(?P<k>\d+)/"
                      r"rot(?P<rotation>\d+)_fold(?P<fold>\d+)_models\.csv$")

METRICS = ["val_r2", "val_rmse", "val_mae_log", "val_mae_brl"]


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tag", default="stripecv",
                   help="split tag under models/ (default stripecv)")
    p.add_argument("--out", default=None,
                   help="output CSV (default stage05_cv_summary_<tag>.csv)")
    args = p.parse_args()
    scen_dir = MODELS_DIR / f"{args.tag}"
    out_path = Path(args.out) if args.out else \
        MODELS_DIR / f"stage05_cv_summary_{args.tag}.csv"

    rows = []
    for f in sorted(scen_dir.glob("*_K*/rot*_fold*_models.csv")):
        m = _PATH_RE.search(f.as_posix())
        if not m:
            continue
        t = pd.read_csv(f)
        t["method"] = m["method"]
        t["k"] = int(m["k"])
        t["fold"] = int(m["fold"])
        rows.append(t)
    if not rows:
        print(f"[stripecv] no model files under {scen_dir} — run Stage 05 "
              f"for --split {args.tag} first.")
        return 1
    df = pd.concat(rows, ignore_index=True)

    agg = {}
    for met in METRICS:
        if met in df.columns:
            agg[met] = ["mean", "std", "min", "max", "count"]
    g = df.groupby(["method", "k", "model", "model_class"]).agg(agg)
    g.columns = [f"{c}_{s}" for c, s in g.columns]
    g = g.reset_index()

    n = g["val_r2_count"]
    out = pd.DataFrame({
        "split": "holdout",
        "method": g["method"], "k": g["k"], "model": g["model"],
        "model_class": g["model_class"],
        "cv_r2_mean": g["val_r2_mean"], "cv_r2_std": g["val_r2_std"],
        "cv_r2_sem": g["val_r2_std"] / np.sqrt(n),
        "cv_r2_min": g["val_r2_min"], "cv_r2_max": g["val_r2_max"],
        "cv_rmse_mean": g.get("val_rmse_mean"),
        "cv_rmse_std": g.get("val_rmse_std"),
        "cv_mae_log_mean": g.get("val_mae_log_mean"),
        "cv_mae_brl_mean": g.get("val_mae_brl_mean"),
        "n_folds": n.astype(int),
    })
    out = out.sort_values(["method", "k", "cv_r2_mean"],
                          ascending=[True, True, False])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)
    print(f"[stripecv] wrote {out_path}  ({len(out):,} rows)")
    print(out.groupby(["method", "k"])["n_folds"].first().to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
