#!/usr/bin/env python3
"""
Stage 04 — decompose POI features per train/validation split.

Every fit-then-transform step is fit on the training sectors only;
validation, held-out and buffer sectors are only transformed. This script implements that
for the decomposition methods we compare in Stage 05:

  PCA  — log1p(counts) → PCA(K)
  NMF  — sqrt(counts)  → NMF(K, init='nndsvd')

PCA uses log1p to compress the count tail; NMF uses a sqrt
(variance-stabilizing) transform that preserves the zero structure and
the additive-parts interpretation. See `pre_transform` for details.

For each (split, method, K, rotation, fold) combination the script
produces a per-sector feature table:

  CD_SETOR, role, comp_0, comp_1, ..., comp_{K-1}
                  (role ∈ {train, val, held_out, buffer})

Outputs land at:

  data/processed/decompositions/{holdout,trainval}/{method}_K{K}/
    rot{angle}_fold{k}.csv          per-fold feature table
    rot{angle}_fold{k}_summary.json explained variance / loss / etc.

Usage:
  # Full Stage 04 sweep — trainval split (its single val stripe,
  # rotation 0 / fold 0), all methods, K grid 5/10/15/20/50
  python scripts/04_analysis/decompose_features.py

  # Same as above, written out (what run_stripe_trainval.sh runs per method)
  python scripts/04_analysis/decompose_features.py \\
      --split trainval --method nmf --rotation 0 --fold 0

  # Single-K smoke test
  python scripts/04_analysis/decompose_features.py \\
      --split trainval --method nmf --k 20 --rotation 0 --fold 0

  # Custom K grid (comma-separated)
  python scripts/04_analysis/decompose_features.py --k 10,20
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import NMF, PCA
from sklearn.exceptions import ConvergenceWarning

_REPO_ROOT_PATH = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT_PATH) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT_PATH))

from scripts.config import (  # noqa: E402
    NMF_MAX_ITER,
    PROCESSED_DIR,
    SEED,
    NON_FEATURE_COLS,
    POI_COUNTS_CSV,
    SPATIAL_DIR,
    normalize_cd_setor,
    split_grid,
)

# Split tags / methods / K values. `holdout` is the stripe-based
# spatial-validation split used in the paper; `trainval` is its single
# train/val-stripe selection variant. See assign_spatial_folds.py and
# make_trainval_split.py for the definitions.
DEFAULT_SPLITS = ["trainval"]
# 'raw' = no decomposition; emits log1p of the 386 raw POI counts as
# comp_0..comp_385. Acts as the "no dimensionality reduction" baseline
# for the Stage 05 sweep so we can compare PCA / NMF against
# training models on the full feature set directly.
DEFAULT_METHODS = ["pca", "nmf", "raw"]
# K grid for Stage 05 hyperparameter search. Stage 05 PyCaret will run
# each model type across all K values and report by K. K=50 was added
# 2026-05-15 as a mid-range probe between K=20 and raw K=386, since the
# legacy run had raw beating K=20 decomp by only 0.002–0.012 R² with
# no data in the K=21..385 interval to know whether compression
# genuinely doesn't help or whether the K grid just missed a sweet spot.
DEFAULT_K_GRID = [5, 10, 15, 20, 50]
ROTATION_COL = {0: "fold_rot0", 22: "fold_rot22", 45: "fold_rot45", 67: "fold_rot67"}

DECOMP_DIR = PROCESSED_DIR / "decompositions"


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------


def load_features() -> tuple[pd.DataFrame, list[str]]:
    """Load the Stage 02 feature matrix (one row per SP-city sector)."""
    df = pd.read_csv(POI_COUNTS_CSV, dtype={"CD_SETOR": str})
    df["key"] = normalize_cd_setor(df["CD_SETOR"])
    feature_cols = [c for c in df.columns if c not in NON_FEATURE_COLS]
    return df, feature_cols


def load_split(split: str) -> pd.DataFrame:
    """Load the held-out + folds info for a split; return one row per
    sector with a single `role` column ∈ {train, val, held_out, buffer}."""
    spatial_dir = SPATIAL_DIR / f"{split}"
    held = pd.read_csv(spatial_dir / "held_out.csv", dtype={"CD_SETOR": str})
    held["key"] = normalize_cd_setor(held["CD_SETOR"])
    folds = pd.read_csv(spatial_dir / "folds_rotated_blocks.csv",
                        dtype={"CD_SETOR": str})
    folds["key"] = normalize_cd_setor(folds["CD_SETOR"])
    return held.merge(folds, on=["CD_SETOR", "key"], how="left")


# ---------------------------------------------------------------------------
# Decomposition fitters
# ---------------------------------------------------------------------------


class _Identity:
    """Identity 'decomposition' for the raw-features baseline. Stores
    n_features so callers can probe shape, but `.transform` returns
    the input unchanged."""

    def __init__(self, n_features: int):
        self.n_features = int(n_features)
        self.n_features_in_ = int(n_features)

    def fit(self, X):
        return self

    def transform(self, X):
        return np.asarray(X)


def fit_decomposition(method: str, X_train: np.ndarray, k: int, seed: int = SEED):
    """Fit and return a decomposition object. Pre-transform handled by caller."""
    if method == "pca":
        d = PCA(n_components=k, random_state=seed)
    elif method == "nmf":
        d = NMF(n_components=k, init="nndsvd", max_iter=NMF_MAX_ITER,
                random_state=seed)
    elif method == "raw":
        # No fitting — pass log1p(counts) straight through. k must equal
        # the input feature count (caller is responsible for setting this).
        return _Identity(n_features=X_train.shape[1])
    else:
        raise ValueError(f"unknown method: {method}")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        d.fit(X_train)
    if any(issubclass(w.category, ConvergenceWarning) for w in caught):
        raise RuntimeError(
            f"{method.upper()} K={k} did not converge within "
            f"max_iter={getattr(d, 'max_iter', '?')}; raise NMF_MAX_ITER "
            f"in scripts/config.py"
        )
    return d


def transform_decomposition(method: str, decomp, X: np.ndarray) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return decomp.transform(X)


def pre_transform(method: str, X: np.ndarray) -> np.ndarray:
    """Apply method-appropriate input transformation.

    Different decompositions want different input spaces:
      - NMF takes sqrt(counts) — variance-stabilizing for count data,
        preserves the zero structure and the additive-parts
        interpretation NMF is designed for. Changed 2026-05-15 from
        log1p; log1p made the matrix nearly Gaussian and put NMF on
        PCA's home turf, handicapping it in the methodology comparison.
      - PCA and raw take log1p, which compresses the count tail and
        makes the resulting features approximately Gaussian — what
        PCA was built for.
    """
    if method == "nmf":
        return np.sqrt(X.astype(np.float64))
    return np.log1p(X.astype(np.float64))


def decomposition_summary(method: str, decomp, k: int, X_train: np.ndarray) -> dict:
    s: dict = {"method": method, "k": int(k)}
    if method == "pca":
        s["explained_variance_ratio"] = decomp.explained_variance_ratio_.tolist()
        s["cumulative_explained_variance"] = float(
            decomp.explained_variance_ratio_.sum()
        )
    elif method == "nmf":
        s["reconstruction_err"] = float(decomp.reconstruction_err_)
        s["n_iter"] = int(decomp.n_iter_)
    elif method == "raw":
        # No fit; just record dimensionality so the summary CSV has a
        # uniform schema across methods.
        s["n_features"] = int(decomp.n_features_in_)
    return s


# ---------------------------------------------------------------------------
# One-fold runner
# ---------------------------------------------------------------------------


def run_one(
    split: str, method: str, k: int, rotation: int, fold: int,
    feats_df: pd.DataFrame, feature_cols: list[str], split_df: pd.DataFrame,
    out_dir: Path, write: bool = True, verbose: bool = True,
) -> dict:
    """Fit decomposition on train, transform train+val+held-out, write CSV."""
    fold_col = ROTATION_COL[rotation]

    keys_held = set(split_df[split_df["is_held_out"]]["key"])
    keys_buffer = set(split_df[split_df["is_buffer_zone"]]["key"])
    if fold_col in split_df.columns:
        fold_assignment = split_df.set_index("key")[fold_col]
        train_keys = set(fold_assignment[
            fold_assignment.notna() & (fold_assignment != fold)
        ].index)
        val_keys = set(fold_assignment[fold_assignment == fold].index)
    else:
        raise ValueError(f"split file missing column {fold_col}")

    # Build matrices
    X_all = feats_df[feature_cols].values.astype(np.float64)
    keys = feats_df["key"].values
    role = np.full(len(keys), "buffer", dtype=object)
    role[np.isin(keys, list(train_keys))] = "train"
    role[np.isin(keys, list(val_keys))] = "val"
    role[np.isin(keys, list(keys_held))] = "held_out"

    # Pre-transform on the whole matrix (parameterless)
    X_pre = pre_transform(method, X_all)

    # Fit on train only
    train_mask = role == "train"
    if not train_mask.any():
        raise RuntimeError(f"empty train set for {split}/{method}/rot{rotation}/fold{fold}")
    decomp = fit_decomposition(method, X_pre[train_mask], k)
    Z_all = transform_decomposition(method, decomp, X_pre)

    # Output table.
    # `n_pois` and `log_n_pois` were previously emitted alongside the
    # K decomposition components but were dropped 2026-05-15: Stage 01's
    # target_pois_per_sector=60 cap makes n_pois near-constant (median
    # 57, std 3.4) — exposing it as a Stage 05 feature was misleading
    # ("density signal" that's really a sampling cap). Stage 05 model
    # suite now sees exactly K columns per (method, K).
    out_df = pd.DataFrame(Z_all, columns=[f"comp_{i}" for i in range(Z_all.shape[1])])
    out_df.insert(0, "role", role)
    out_df.insert(0, "CD_SETOR", feats_df["CD_SETOR"].values)

    summary = decomposition_summary(method, decomp, k, X_pre[train_mask])
    summary["split"] = split
    summary["rotation_deg"] = rotation
    summary["fold"] = fold
    summary["counts"] = {r: int((role == r).sum()) for r in ("train", "val", "held_out", "buffer")}

    if write:
        out_dir.mkdir(parents=True, exist_ok=True)
        csv_path = out_dir / f"rot{rotation}_fold{fold}.csv"
        out_df.to_csv(csv_path, index=False)
        json_path = out_dir / f"rot{rotation}_fold{fold}_summary.json"
        json_path.write_text(json.dumps(summary, indent=2))
        if verbose:
            print(f"  wrote {csv_path.name}, {json_path.name}")

    return summary


# ---------------------------------------------------------------------------
# Main — run a sweep
# ---------------------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", default="all",
                        help="holdout | trainval | all (default; = trainval only)")
    parser.add_argument("--method", default="all",
                        help="pca | nmf | raw | all (default)")
    parser.add_argument("--k", type=str, default=",".join(str(k) for k in DEFAULT_K_GRID),
                        help=(f"K values to sweep over, comma-separated. "
                              f"Default {','.join(str(k) for k in DEFAULT_K_GRID)}. "
                              f"Pass a single value (e.g. '20') for a one-K run."))
    parser.add_argument("--rotation", type=int, default=None,
                        help="single rotation (0/22/45/67); default = every "
                             "rotation the split has (trainval: 0 only)")
    parser.add_argument("--fold", type=int, default=None,
                        help="single fold (0..4); default = every fold the "
                             "split has (trainval: 0 only, the val stripe)")
    args = parser.parse_args()

    splits = DEFAULT_SPLITS if args.split == "all" else [args.split]
    methods = DEFAULT_METHODS if args.method == "all" else [args.method]
    grids = {sp: split_grid(sp, args.rotation, args.fold) for sp in splits}
    k_values = [int(x) for x in args.k.split(",") if x.strip()]

    feats_df, feature_cols = load_features()
    print(f"Loaded {len(feats_df):,} sectors × {len(feature_cols)} POI types.")

    # 'raw' runs once (fixed K = n features), not once per K in the grid.
    n_k = sum(1 if m == "raw" else len(k_values) for m in methods)
    n_runs = sum(len(r) * len(f) for r, f in grids.values()) * n_k
    print(f"\nRunning {n_runs} decomposition(s): "
          f"{methods} × K{k_values} × (rotations, folds) per split {grids}")

    summaries = []
    for split in splits:
        split_df = load_split(split)
        rotations, folds = grids[split]
        for method in methods:
            # 'raw' has no K grid — its dimensionality is fixed at the
            # input feature count (e.g., 386 POI types). Skip the K loop
            # to avoid producing identical outputs at K=5/10/15/20.
            method_k_values = (
                [len(feature_cols)] if method == "raw" else k_values
            )
            for k in method_k_values:
                out_dir = DECOMP_DIR / f"{split}" / f"{method}_K{k}"
                print(f"\n[{split}][{method}][K={k}] → {out_dir}")
                for rot in rotations:
                    for fold in folds:
                        print(f"  rot{rot} fold{fold}...", end=" ", flush=True)
                        s = run_one(split, method, k, rot, fold,
                                    feats_df, feature_cols, split_df, out_dir,
                                    write=True, verbose=False)
                        summaries.append(s)
                        if method == "pca":
                            print(f"cum-var={s['cumulative_explained_variance']:.3f}")
                        elif method == "nmf":
                            print(f"recon-err={s['reconstruction_err']:.2f} ({s['n_iter']} iters)")
                        elif method == "raw":
                            print(f"n_features={s['n_features']}")

    # Top-level summary (one row per fit). Merge into the existing rollup,
    # replacing only the fits this run redid: run_stripe_trainval.sh calls
    # this script once per method, and overwriting would keep only the last.
    top = pd.json_normalize(summaries)
    top_path = DECOMP_DIR / "stage04_summary.csv"
    top_path.parent.mkdir(parents=True, exist_ok=True)
    key = ["split", "method", "k", "rotation_deg", "fold"]
    if top_path.exists():
        old = pd.read_csv(top_path)
        if set(key) <= set(old.columns):
            redone = old.set_index(key).index.isin(top.set_index(key).index)
            top = pd.concat([old[~redone], top], ignore_index=True)
    top = top.sort_values(key, kind="stable").reset_index(drop=True)
    top.to_csv(top_path, index=False)
    print(f"\nWrote rollup: {top_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
