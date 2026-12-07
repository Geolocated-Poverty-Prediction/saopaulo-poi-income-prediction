#!/usr/bin/env python3
"""Dump per-sector stripe held-out predictions for each finalist.

Reuses dump_holdout_predictions.predict_one — the exact refit path:
PyCaret setup + create_model with each finalist's stored tuned_params
(parsed from stage05_holdout_results_stripe.csv), so every model id
(lightgbm, et, gbr, ...) is reproduced exactly as it was scored.

Writes stage05_holdout_predictions_stripe.csv, the keystone for the
bootstrap CIs AND the residual/Moran/ARE figures.

Needs PyCaret/sklearn — runs in your local env, not the sandbox.

Run from repo root:  python scripts/stripe/dump_predictions.py
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))
from scripts.config import PROCESSED_DIR  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "_dump", _REPO / "scripts" / "05_modeling" / "dump_holdout_predictions.py"
)
_dump = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_dump)

MODELS_DIR = PROCESSED_DIR / "models"
HELD = MODELS_DIR / "stage05_holdout_results_stripe.csv"
OUT = MODELS_DIR / "stage05_holdout_predictions_stripe.csv"
# Max allowed gap between the R² of the dumped predictions and the
# holdout_r2 that final_holdout.py recorded for the same finalist.
R2_TOL = 1e-4
COLS = ["split", "method", "k", "model", "tuned",
        "CD_SETOR", "y_true_log", "y_pred_log"]


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--held", default=str(HELD),
                   help="finalist held-out results CSV (default block-CV stripe)")
    p.add_argument("--out", default=str(OUT),
                   help="per-sector predictions output CSV")
    p.add_argument("--pool-out", default=None,
                   help="if set, also dump per-sector TRAINING-POOL predictions "
                        "(in-sample) for each finalist to this CSV, with a "
                        "'subset' column (held_out/train)")
    args = p.parse_args()
    held_path, out_path = Path(args.held), Path(args.out)
    pool_out = Path(args.pool_out) if args.pool_out else None
    with_pool = pool_out is not None
    pool_cols = COLS + ["subset"]

    if not held_path.exists():
        raise FileNotFoundError(f"missing {held_path} — run final_holdout.py first")
    held = pd.read_csv(held_path)
    held = held[held["split"] == "holdout"]
    print(f"[stripe] dumping predictions for {len(held)} finalist(s)"
          f"{' (+ training pool)' if with_pool else ''}")

    chunks, pool_chunks = [], []
    for i, row in enumerate(held.itertuples(index=False), start=1):
        tp = _dump._parse_tuned_params(getattr(row, "tuned_params", ""))
        tag = f"holdout/{row.method}/K={int(row.k)}/{row.model}" + ("  [tuned]" if tp else "")
        print(f"  [{i}/{len(held)}] {tag}")
        t0 = time.time()
        df = _dump.predict_one("holdout", row.method, int(row.k), row.model,
                               tuned_params=tp, include_pool=with_pool)
        held_rows = df[df["subset"] == "held_out"] if with_pool else df
        yt = held_rows["y_true_log"].to_numpy()
        yp = held_rows["y_pred_log"].to_numpy()
        r2_dump = 1.0 - np.sum((yp - yt) ** 2) / np.sum((yt - yt.mean()) ** 2)
        if abs(r2_dump - row.holdout_r2) > R2_TOL:
            raise RuntimeError(
                f"{tag}: dumped predictions give R²={r2_dump:.6f} but "
                f"{held_path.name} records holdout_r2={row.holdout_r2:.6f}; "
                f"the refit does not reproduce the scored model"
            )
        df["split"] = "holdout"
        df["method"] = row.method
        df["k"] = int(row.k)
        df["model"] = row.model
        df["tuned"] = bool(tp)
        if with_pool:
            chunks.append(df[df["subset"] == "held_out"][COLS])
            pool_chunks.append(df[pool_cols])
            pd.concat(pool_chunks, ignore_index=True).to_csv(pool_out, index=False)
        else:
            chunks.append(df[COLS])
        # Flush after each finalist so an interrupted run keeps partial output.
        # There is no resume: a relaunch refits every finalist and overwrites it.
        pd.concat(chunks, ignore_index=True).to_csv(out_path, index=False)
        print(f"       {len(df):,} rows in {time.time() - t0:.1f}s")

    print(f"\n[stripe] wrote {out_path}")
    if with_pool:
        print(f"[stripe] wrote {pool_out}  (held-out + training-pool predictions)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
