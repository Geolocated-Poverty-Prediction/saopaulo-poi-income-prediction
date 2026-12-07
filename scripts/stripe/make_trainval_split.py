#!/usr/bin/env python3
"""Build a single STRIP train/val split for the held-out split.

Replaces cross-validation with ONE train/val split used only for K/model
selection. The held-out test set is unchanged. The validation set is a
single contiguous stripe (~20% of the pool) at angle `--angle`, chosen to
be the most income-representative of the five candidate stripes (lowest
`max_abs_pct_bias`). The default, and the paper's choice, is --angle 20
(~5% bias); at the held-out stripes' 15° the best candidate has ~48.5% bias.

Method:
  * Cut the training pool into 5 equal-count stripes at `--angle` (same
    projection formula as the held-out stripes).
  * For each candidate stripe compute `max_abs_pct_bias` (max
    |val_q / pool_q - 1| x100 over quantiles 5,10,25,50,75,90,95,99) —
    the income-representativeness gate metric — and pick the lowest-bias
    stripe as validation.
  * No spatial buffer (boundary overlap accepted, per request).

Encoded as a single static fold column so the shared Stage 04/05 run it in
one pass with `--rotation 0 --fold 0`:
    fold_rot0 = 0  -> validation strip
    fold_rot0 = 1  -> train

Outputs (NEW tag `trainval`; the holdout held-out split is untouched):
  data/processed/spatial/trainval/
    held_out.csv, folds_rotated_blocks.csv, stage03_summary.json

Run from repo root:  python scripts/stripe/make_trainval_split.py
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely import wkt

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))
from scripts.config import CENSUS_CSV, SPATIAL_DIR  # noqa: E402

SRC = SPATIAL_DIR / "holdout"
DST = SPATIAL_DIR / "trainval"

CRS_GEO = "EPSG:4674"
CRS_METRIC = "EPSG:31983"
# 20° is the paper's val-stripe angle (~5% income bias). The held-out
# stripes use 15°, but at 15° the best val candidate is ~48.5% biased.
STRIPE_ANGLE_DEG = 20.0
N_STRIPES = 5          # 5 equal-count stripes -> val is one (~20%)
QUANTILES = [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99]
PRACTICAL_PCT_THRESHOLD = 10.0


def max_abs_pct_bias(val_inc: pd.Series, pool_inc: pd.Series) -> tuple[float, dict]:
    per_q = {f"q{int(q*100):02d}": round(
        (val_inc.quantile(q) - pool_inc.quantile(q)) / pool_inc.quantile(q) * 100, 3)
        for q in QUANTILES}
    return max(abs(v) for v in per_q.values()), per_q


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--angle", type=float, default=STRIPE_ANGLE_DEG,
                    help="val stripe angle in degrees (default 20, the "
                         "paper's; 15 = held-out angle, ~48.5%% income bias)")
    args = ap.parse_args()
    angle = args.angle

    pool = pd.read_csv(SRC / "folds_rotated_blocks.csv", dtype={"CD_SETOR": str})
    pool_keys = pool["CD_SETOR"].tolist()
    pool_set = set(pool_keys)

    geo = pd.read_csv(CENSUS_CSV, dtype={"CD_SETOR": str},
                      usecols=["CD_SETOR", "geometry", "income_pc"])
    geo["k"] = geo["CD_SETOR"].str.lstrip("S")
    geo = geo[geo["k"].isin(pool_set)].copy()
    geo["geometry"] = geo["geometry"].apply(wkt.loads)
    g = gpd.GeoDataFrame(geo, geometry="geometry", crs=CRS_GEO).to_crs(CRS_METRIC)
    cen = g.geometry.centroid
    g["x_m"] = np.asarray(cen.x)
    g["y_m"] = np.asarray(cen.y)
    g = g.set_index("k").loc[pool_keys].reset_index()

    # 5 equal-count stripes at the chosen angle.
    t = np.deg2rad(angle)
    proj = -np.sin(t) * g["x_m"].to_numpy() + np.cos(t) * g["y_m"].to_numpy()
    edges = np.quantile(proj, np.linspace(0, 1, N_STRIPES + 1))
    edges[-1] += 1.0
    stripe = np.searchsorted(edges[1:-1], proj, side="right").astype(int)

    pool_inc = g["income_pc"]
    biases = {}
    for s in range(N_STRIPES):
        b, per_q = max_abs_pct_bias(pool_inc[stripe == s], pool_inc)
        biases[s] = (b, per_q, int((stripe == s).sum()))
    val_stripe = min(biases, key=lambda s: biases[s][0])
    bias, per_q, n_val = biases[val_stripe]

    fold = np.where(stripe == val_stripe, 0, 1)
    out = pd.DataFrame({"CD_SETOR": g["k"].to_numpy(), "fold_rot0": fold})

    # ---- report -----------------------------------------------------------
    print(f"pool sectors           : {len(g):,}")
    print("per-stripe income bias (candidate val strips):")
    for s in range(N_STRIPES):
        b, _, n = biases[s]
        mark = "  <- chosen val" if s == val_stripe else ""
        print(f"  stripe {s} (south->north): n={n:5d}  max_abs_pct_bias={b:6.2f}%{mark}")
    print(f"\nchosen val strip       : stripe {val_stripe}  (n={n_val:,}, "
          f"{n_val/len(g)*100:.1f}%)")
    print(f"val max_abs_pct_bias    : {bias:.3f}%  (threshold {PRACTICAL_PCT_THRESHOLD}%, "
          f"{'PASS' if bias <= PRACTICAL_PCT_THRESHOLD else 'FAIL'})")
    print(f"per-quantile % bias     : {per_q}")
    print(f"val / train             : {n_val:,} / {len(g) - n_val:,}")

    DST.mkdir(parents=True, exist_ok=True)
    out.to_csv(DST / "folds_rotated_blocks.csv", index=False)
    shutil.copy(SRC / "held_out.csv", DST / "held_out.csv")
    summ = {}
    if (SRC / "stage03_summary.json").exists():
        summ = json.loads((SRC / "stage03_summary.json").read_text())
    summ["cv_fold_scheme"] = {
        "type": "single_trainval_strip", "angle_deg": angle,
        "n_candidate_stripes": N_STRIPES, "val_stripe_index": int(val_stripe),
        "rotation_column": "fold_rot0", "label_map": {"0": "val", "1": "train"},
        "max_abs_pct_bias": float(round(bias, 3)),
        "pct_bias_per_quantile": per_q, "buffer_m": 0,
        "note": f"Val = single contiguous {angle:g}° stripe (~20%), the most "
                "income-representative of 5 candidate stripes; no buffer. "
                "Run Stage 04/05 with --rotation 0 --fold 0 (val=fold 0).",
        "derived_from": "holdout (held-out + buffer identical)",
    }
    (DST / "stage03_summary.json").write_text(json.dumps(summ, indent=2))
    print(f"\nwrote {DST}/folds_rotated_blocks.csv, held_out.csv, stage03_summary.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
