#!/usr/bin/env python3
"""Moran's I on held-out residuals (methods-paper diagnostic).

Tests whether the held-out residuals of the top finalist are spatially
autocorrelated, i.e. whether POI composition leaves spatially structured
error. A significant positive I means errors cluster; lisa_residuals.py
then locates the clusters.

Residuals come from stage05_holdout_predictions_stripe.csv, keyed by
CD_SETOR, and results are written to stage05_moran_residuals_stripe.csv.

Method: global Moran's I with row-standardised k-NN spatial weights
(k=8 default), expected I = −1/(n−1), permutation p-value (n=999). By
default tests the top held-out finalist; restrict with --method
(e.g. --method raw for the baseline).

Needs geopandas/sklearn — runs in your local env, not the sandbox.

Output: data/processed/models/stage05_moran_residuals_stripe.csv
Run from repo root:  python scripts/stripe/moran_residuals.py
"""
from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely.wkt as swkt
from sklearn.neighbors import BallTree

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))
from scripts.config import (  # noqa: E402
    CENSUS_CSV,
    CENSUS_MUNI_CODE,
    PROCESSED_DIR,
    SEED,
    normalize_cd_setor,
)

import os  # noqa: E402
MODELS_DIR = PROCESSED_DIR / "models"
# Defaults = block-CV stripe; override via env (ST_PRED/ST_HELD/ST_MORAN_OUT).
PRED = MODELS_DIR / os.environ.get("ST_PRED", "stage05_holdout_predictions_stripe.csv")
HELD = MODELS_DIR / os.environ.get("ST_HELD", "stage05_holdout_results_stripe.csv")
OUT = MODELS_DIR / os.environ.get("ST_MORAN_OUT", "stage05_moran_residuals_stripe.csv")


def knn_weights(xy: np.ndarray, k: int) -> np.ndarray:
    """Row-standardised k-nearest-neighbour spatial weights on metric
    centroid coordinates. Self-loops excluded."""
    n = xy.shape[0]
    tree = BallTree(xy, metric="euclidean")
    _, idx = tree.query(xy, k=k + 1)  # +1: first neighbour is self
    W = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in idx[i, 1:]:
            W[i, j] = 1.0
    row_sums = W.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    W /= row_sums
    return W


def morans_i(z: np.ndarray, W: np.ndarray) -> float:
    """Global Moran's I given centred values z and row-stdized W."""
    n = len(z)
    s0 = W.sum()
    num = float(np.dot(z, W @ z))
    den = float(np.dot(z, z))
    return (n / s0) * (num / den) if den > 0 else float("nan")


def _pick_finalist(pred: pd.DataFrame, method: str | None) -> tuple[str, int, str]:
    """Resolve (method, k, model): top held-out R² (optionally within a
    method) from the holdout results, else first finalist in preds."""
    if HELD.exists():
        held = pd.read_csv(HELD)
        held = held[held["split"] == "holdout"]
        if method:
            held = held[held["method"] == method]
        if not held.empty:
            top = held.sort_values("holdout_r2", ascending=False).iloc[0]
            return str(top["method"]), int(top["k"]), str(top["model"])
    sub = pred[pred["method"] == method] if method else pred
    row = sub.drop_duplicates(["method", "k", "model"]).iloc[0]
    return str(row["method"]), int(row["k"]), str(row["model"])


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--k", type=int, default=8,
                    help="number of nearest neighbours (default 8)")
    ap.add_argument("--n-permutations", type=int, default=999,
                    help="permutation replicates for p-value (default 999)")
    ap.add_argument("--method", default=None,
                    help="restrict to a method (raw/pca/nmf); "
                         "default tests the top held-out finalist")
    args = ap.parse_args()

    if not PRED.exists():
        raise FileNotFoundError(
            f"missing {PRED} — run dump_predictions.py first."
        )
    pred = pd.read_csv(PRED, dtype={"CD_SETOR": str})

    method, k, model = _pick_finalist(pred, args.method)
    sub = pred[(pred["method"] == method) & (pred["k"] == k)
               & (pred["model"] == model)].copy()
    if sub.empty:
        raise SystemExit(f"no predictions for holdout/{method}/K={k}/{model}")
    sub["key"] = normalize_cd_setor(sub["CD_SETOR"])
    sub["residual"] = sub["y_pred_log"] - sub["y_true_log"]
    print(f"testing holdout/{method}/K={k}/{model} — {len(sub):,} held-out residuals")
    print(f"  resid mean = {sub['residual'].mean():+.4f}  "
          f"std = {sub['residual'].std(ddof=1):.4f}")

    # Sector centroids (metric CRS).
    print("  loading sector centroids...")
    geo = pd.read_csv(CENSUS_CSV, dtype={"CD_SETOR": str},
                      usecols=["CD_SETOR", "code_muni", "geometry"])
    geo = geo[geo["code_muni"] == CENSUS_MUNI_CODE].copy()
    geo["key"] = normalize_cd_setor(geo["CD_SETOR"])
    geo["geometry"] = geo["geometry"].apply(swkt.loads)
    gdf = gpd.GeoDataFrame(geo, geometry="geometry", crs="EPSG:4674")
    gdf = gdf.to_crs("EPSG:31983")
    cents = gdf.geometry.centroid
    gdf["x_m"] = cents.x.values
    gdf["y_m"] = cents.y.values
    geo_lookup = dict(zip(gdf["key"], zip(gdf["x_m"], gdf["y_m"])))

    matched = sub["key"].isin(geo_lookup)
    if not matched.all():
        print(f"  warning: {(~matched).sum()} sectors missing geometry; dropping")
        sub = sub[matched]
    xy = np.array([geo_lookup[key] for key in sub["key"]])
    resid = sub["residual"].to_numpy(dtype=float)
    n = len(xy)
    print(f"  {n:,} held-out sectors with geometry")

    print(f"  building {args.k}-NN spatial weights...")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        W = knn_weights(xy, args.k)

    z = resid - resid.mean()
    obs_I = morans_i(z, W)
    expected_I = -1.0 / (n - 1)

    print(f"  running {args.n_permutations:,} permutation replicates...")
    rng = np.random.default_rng(SEED)
    perm_I = np.empty(args.n_permutations)
    for i in range(args.n_permutations):
        perm_I[i] = morans_i(rng.permutation(z), W)

    extreme = np.abs(perm_I - expected_I) >= abs(obs_I - expected_I)
    p_two_sided = (1 + extreme.sum()) / (args.n_permutations + 1)
    z_score = (obs_I - perm_I.mean()) / perm_I.std(ddof=1)

    print(f"\n=== Moran's I on held-out residuals — the held-out split "
          f"({method}/K={k}/{model}) ===")
    print(f"  n               = {n:,}")
    print(f"  observed I      = {obs_I:+.5f}")
    print(f"  expected I (H0) = {expected_I:+.5f}")
    print(f"  z-score         = {z_score:+.3f}")
    print(f"  two-sided p     = {p_two_sided:.4f}")
    if p_two_sided > 0.05:
        print("  → NO detectable spatial autocorrelation (p > 0.05); "
              "no systematic spatial bias.")
    else:
        sign = "positive" if obs_I > expected_I else "negative"
        print(f"  → significant {sign} spatial autocorrelation (p ≤ 0.05).")

    out_row = {
        "split": "holdout", "method": method, "k": int(k), "model": model,
        "n_held_out_with_geom": int(n), "k_neighbours": int(args.k),
        "observed_I": float(obs_I), "expected_I": float(expected_I),
        "permutation_mean": float(perm_I.mean()),
        "permutation_std": float(perm_I.std(ddof=1)),
        "z_score": float(z_score), "p_two_sided": float(p_two_sided),
        "n_permutations": int(args.n_permutations),
        "resid_mean": float(resid.mean()),
        "resid_std": float(resid.std(ddof=1)),
    }
    pd.DataFrame([out_row]).to_csv(OUT, index=False)
    print(f"\n[stripe] wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
