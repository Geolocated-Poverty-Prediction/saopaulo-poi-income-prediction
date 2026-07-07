#!/usr/bin/env python3
"""Held-out scoring: best model per method.

Picks the best CV model for each of raw / PCA / NMF (plus, by default,
the best K=5 reference for each decomposition method), refits on the
full training pool, and scores once on the held-out set. Reuses
``05_modeling/final_holdout.score_one`` for the refit/score so there is
no logic duplication.

Writes ``stage05_holdout_results_stripe.csv`` and reads
``stage05_cv_summary_stripe.csv`` (produced by aggregate_stripecv.py).

Run from the repo root:
    python scripts/stripe/final_holdout.py --tune --tune-iter 100
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import pandas as pd

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))  # so final_holdout's `from scripts.config` resolves

_spec = importlib.util.spec_from_file_location(
    "_final_holdout", _REPO / "scripts" / "05_modeling" / "final_holdout.py"
)
_fh = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_fh)

SUMMARY = _fh.MODELS_DIR / "stage05_cv_summary_stripe.csv"
OUT = _fh.MODELS_DIR / "stage05_holdout_results_stripe.csv"

# The paper compares two decomposition methods against the raw baseline.
DECOMP_METHODS = ("pca", "nmf")


def pick_finalists(df: pd.DataFrame, include_k5: bool,
                     summary_path: Path = SUMMARY) -> pd.DataFrame:
    """Best CV row per method on the held-out split: 1 raw + (best [+ best-at-K=5]) per decomp."""
    df = df[df["split"] == "holdout"]
    if df.empty:
        raise ValueError(f"no stripe rows in {summary_path}")
    parts = []
    raw = df[df["method"] == "raw"].nlargest(1, "cv_r2_mean")
    if raw.empty:
        print("[stripe] warning: no raw rows on the held-out split; skipping raw finalist")
    else:
        parts.append(raw)
    for m in DECOMP_METHODS:
        rows = df[df["method"] == m]
        if rows.empty:
            print(f"[stripe] warning: no {m} rows on the held-out split; skipping")
            continue
        parts.append(rows.nlargest(1, "cv_r2_mean"))
        if include_k5:
            k5 = rows[rows["k"] == 5].nlargest(1, "cv_r2_mean")
            if not k5.empty:
                parts.append(k5)
    return (pd.concat(parts)
            .drop_duplicates(subset=["split", "method", "k", "model"])
            .sort_values("cv_r2_mean", ascending=False))


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tune", action="store_true",
                   help="tune each finalist before scoring")
    p.add_argument("--tune-iter", type=int, default=100,
                   help="hyperparameter samples per finalist when --tune (default 100)")
    p.add_argument("--tune-fold-csv", default=None,
                   help="single train/val fold file for tuning (e.g. "
                        "data/processed/spatial/trainval/"
                        "folds_rotated_blocks.csv). When set, tuning uses "
                        "that one validation stripe instead of the 5-fold "
                        "rotated-block spatial CV — no spatial CV anywhere.")
    p.add_argument("--tune-val-fold", type=int, default=0,
                   help="fold_rot0 value marking the validation stripe in "
                        "--tune-fold-csv (default 0)")
    p.add_argument("--no-k5", dest="include_k5", action="store_false", default=True,
                   help="suppress the K=5 interpretable reference finalists")
    p.add_argument("--summary", default=str(SUMMARY),
                   help="CV summary to pick finalists from "
                        "(default: block-CV stage05_cv_summary_stripe.csv)")
    p.add_argument("--out", default=str(OUT),
                   help="output held-out results CSV")
    args = p.parse_args()

    summary_path = Path(args.summary)
    out_path = Path(args.out)
    if not summary_path.exists():
        raise FileNotFoundError(
            f"missing {summary_path} — run the matching aggregator first"
        )

    finalists = pick_finalists(pd.read_csv(summary_path),
                                 include_k5=args.include_k5,
                                 summary_path=summary_path)
    tune_str = f" (--tune n_iter={args.tune_iter})" if args.tune else ""
    print(f"[stripe] scoring {len(finalists)} finalist(s) on the held-out set{tune_str}:")
    for f in finalists.to_dict("records"):
        print(f"  - method={f['method']} k={f['k']} model={f['model']} "
              f"cv_r2={f['cv_r2_mean']:+.4f}")

    results = [
        _fh.score_one(
            split=f["split"], method=f["method"], k=int(f["k"]),
            model=f["model"], cv_r2_mean=f["cv_r2_mean"],
            tune=args.tune, tune_iter=args.tune_iter,
            tune_fold_csv=args.tune_fold_csv, tune_val_fold=args.tune_val_fold,
        )
        for f in finalists.to_dict("records")
    ]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).to_csv(out_path, index=False)
    print(f"\n[stripe] wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
