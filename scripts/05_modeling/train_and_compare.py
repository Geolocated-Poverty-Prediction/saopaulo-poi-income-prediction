#!/usr/bin/env python3
"""
Stage 05 — train and compare regressors per (split, method, K, fold).

For each per-fold CSV under `data/processed/decompositions/`, runs a
PyCaret regression pipeline:

  1. Read the decomposition CSV → 26,625 sectors × (comp_0..K-1, role).
     (Pre-2026-05-15 also included n_pois / log_n_pois; dropped because
     Stage 01's 60-POI cap makes them near-constant.)
  2. Merge in `log(income_pc)` on `CD_SETOR`.
  3. Filter to `role == "train"` and `role == "val"`.
  4. PyCaret `regression.setup(data=train_df, target='log_income', ...)`
     with `session_id = scripts.config.SEED`.
  5. For each model in `--models`: `create_model(id, cross_validation=False)`
     to fit on train, `predict_model(model, data=val_df)` to score on val.
  6. Write per-fold CSV at
     `data/processed/models/{holdout,trainval}/{method}_K{K}/rot{angle}_fold{k}_models.csv`
     with one row per model: model_name, val_rmse, val_r2, val_mae_log,
     val_mae_brl, train_rmse, train_r2, fit_seconds.

Methodological invariants:
  * `session_id = SEED`.
  * LightGBM / XGBoost get `deterministic=True` (where supported) via
    `create_model` kwargs.
  * Held-out sectors (`role == "held_out"`) are NOT touched here. Only
    `final_holdout.py` is allowed to score on them.
  * No cross-fold information leakage: each fold gets its own `setup()`
    call.

Usage:
  # Smoke test — one combo, fast model set
  python scripts/05_modeling/train_and_compare.py \\
      --split trainval --method nmf --k 20 --rotation 0 --fold 0 \\
      --models lr,ridge,lightgbm

  # Full sweep (slow — ~2-4 h with default models). On trainval this runs
  # its single val stripe (rotation 0 / fold 0) only.
  python scripts/05_modeling/train_and_compare.py

  # Linear-only first pass to choose preprocessing (fast)
  python scripts/05_modeling/train_and_compare.py --models lr,ridge,lasso,en

  # Resume after interrupt — skips folds whose CSVs already have all
  # requested models. Re-launch with the same args and --resume; the
  # script picks up from the first incomplete fold.
  python scripts/05_modeling/train_and_compare.py --resume
"""

from __future__ import annotations

import argparse
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

_REPO_ROOT_PATH = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT_PATH) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT_PATH))

from scripts.config import (  # noqa: E402
    CENSUS_CSV,
    CENSUS_MUNI_CODE,
    PROCESSED_DIR,
    SEED,
    n_poi_features,
    normalize_cd_setor,
    split_grid,
)

DECOMP_DIR = PROCESSED_DIR / "decompositions"
MODELS_DIR = PROCESSED_DIR / "models"

DEFAULT_SPLITS = ["trainval"]
# 'raw' = no decomposition, log1p of the 386 POI counts. Acts as the
# "no dimensionality reduction" baseline so we can ask whether PCA / NMF
# are actually doing useful work or just compressing.
DEFAULT_METHODS = ["pca", "nmf", "raw"]
# K grid mirrors Stage 04 (5/10/15/20 + 50 mid-range probe added 2026-05-15).
DEFAULT_K_GRID = [5, 10, 15, 20, 50]
# 'raw' has no K grid — its dimensionality is fixed at the input feature
# count, which Stage 04 uses for the raw output dir (raw_K{n}). main() reads
# it from the count matrix header (config.n_poi_features) so the two stages
# cannot disagree; it is 386 for the committed matrix.

# Default PyCaret regressor set. Trimmed 2026-05-15 from 13 → 7:
#   Kept   : ridge, br, rf, et, gbr, lightgbm, xgboost
#   Dropped: lr (unregularized; ridge dominates), lasso/en (rarely
#            beat ridge/br at this feature dimensionality), knn (slow,
#            never competitive), dt (always dominated by ensembles),
#            ada (uncompetitive on continuous regression of this shape).
# The trimmed set keeps 2 regularized linear baselines + 5 strong
# ensemble/GBDT models — sufficient coverage for the
# "is linear regression enough?" and "which ensemble" questions
# without spending compute on models that never finished as finalists
# in the legacy sweep. Heavier models (svm, mlp, catboost) are slow at
# this size (~10k training sectors × up to 386 features) and have never
# been part of the default set.
#
# `xgboost` requires the `xgboost` package (listed in environment.yml).
# If a model cannot be fit, the fold's other models are still written and
# run_one_fold raises; main() logs that fold as failed, carries on with
# the remaining folds, and exits non-zero at the end (so a missing package
# can no longer shrink the sweep silently, but it is only reported once
# the whole sweep has run).
DEFAULT_MODELS = "ridge,br,rf,et,gbr,lightgbm,xgboost"

# Per-model determinism kwargs — PyCaret's `create_model` forwards these
# to the underlying estimator's __init__.
# - LightGBM: `deterministic` + `force_row_wise` are needed to fully pin
#   GPU / multi-thread non-determinism; `random_state` covers initial
#   tree seeds.
# - XGBoost: `tree_method="hist"` + `n_jobs=1` are conservative settings
#   for reproducibility across runs (`tree_method="exact"` is also fine
#   but slower).
DETERMINISTIC_KWARGS = {
    "lightgbm": {"deterministic": True, "force_row_wise": True,
                 "random_state": SEED},
    "xgboost": {"random_state": SEED, "tree_method": "hist", "n_jobs": 1},
    "rf": {"random_state": SEED},
    "et": {"random_state": SEED},
    "gbr": {"random_state": SEED},
    "ada": {"random_state": SEED},
    "dt": {"random_state": SEED},
}


# ---------------------------------------------------------------------------
# Income loader (cached at module level so the full sweep doesn't re-read
# the 177 MB census CSV on every fold).
# ---------------------------------------------------------------------------

_income_cache: pd.DataFrame | None = None


def _load_income() -> pd.DataFrame:
    """Census log-income, keyed on bare-15-digit CD_SETOR.

    Critical: Stage 02/04 CSVs write CD_SETOR as the bare 15-digit IBGE
    code (no leading 'S'), while the raw census CSV has 'S' + 15 digits.
    We normalise here via `scripts.config.normalize_cd_setor` so the
    join key matches Stage 04's output.
    """
    global _income_cache
    if _income_cache is None:
        df = pd.read_csv(CENSUS_CSV, dtype={"CD_SETOR": str},
                         usecols=["CD_SETOR", "code_muni", "income_pc"])
        df = df[df.code_muni == CENSUS_MUNI_CODE].copy()
        df["CD_SETOR"] = normalize_cd_setor(df["CD_SETOR"])
        df["log_income"] = np.log(df["income_pc"])
        _income_cache = df[["CD_SETOR", "log_income", "income_pc"]]
    return _income_cache


# ---------------------------------------------------------------------------
# Per-fold runner
# ---------------------------------------------------------------------------


def _metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """RMSE / R² / MAE on log scale + back-transformed MAE in BRL."""
    err = y_pred - y_true
    rmse = float(np.sqrt(np.mean(err ** 2)))
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    r2 = float(1 - ss_res / ss_tot) if ss_tot > 0 else float("nan")
    mae_log = float(np.mean(np.abs(err)))
    mae_brl = float(np.mean(np.abs(np.exp(y_pred) - np.exp(y_true))))
    return {"rmse": rmse, "r2": r2, "mae_log": mae_log, "mae_brl": mae_brl}


def _existing_models_for(out_path: Path) -> set[str]:
    """Return the set of model ids already recorded in `out_path`,
    or an empty set if the file doesn't exist or is unreadable."""
    if not out_path.exists():
        return set()
    try:
        df = pd.read_csv(out_path, usecols=["model"])
    except Exception:
        return set()
    return set(df["model"].astype(str))


def run_one_fold(
    split: str, method: str, k: int, rotation: int, fold: int,
    models: list[str], write: bool = True, verbose: bool = True,
    resume: bool = False,
) -> pd.DataFrame:
    """Fit each model in `models` on the train fold, predict on val,
    return per-model metrics. Writes CSV if `write`.

    If `resume=True` and the per-fold CSV already exists with every model
    in `models`, return the existing DataFrame without re-fitting.
    """
    out_dir = MODELS_DIR / f"{split}" / f"{method}_K{k}"
    out_path = out_dir / f"rot{rotation}_fold{fold}_models.csv"

    # On --resume, preserve already-fit rows and only fit the missing models.
    # Three cases:
    #   1) CSV has all requested models  -> skip the fold entirely.
    #   2) CSV has some  -> narrow `models` to the missing ones; merge later.
    #   3) CSV missing/unreadable        -> fall through and fit all.
    existing_df = pd.DataFrame()
    if resume:
        already_done = _existing_models_for(out_path)
        if already_done:
            if set(models).issubset(already_done):
                if verbose:
                    print(f"    [resume] {out_path.name} already has all "
                          f"{len(models)} models; skipping.")
                return pd.read_csv(out_path)
            missing = [m for m in models if m not in already_done]
            try:
                existing_df = pd.read_csv(out_path)
                if verbose:
                    print(f"    [resume] {out_path.name}: "
                          f"{len(already_done)} model(s) already done; "
                          f"fitting {len(missing)} missing: {missing}")
                models = missing
            except Exception:
                # Existing CSV unreadable -> re-fit everything.
                existing_df = pd.DataFrame()

    # Lazy import — PyCaret is heavy. Importing once per process is fine.
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            from pycaret import regression as pyc
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "PyCaret is required for Stage 05. Install with:\n"
            "  pip install pycaret\n"
            "or via conda:\n"
            "  conda install -c conda-forge pycaret"
        ) from exc

    decomp_csv = (
        DECOMP_DIR / f"{split}" / f"{method}_K{k}"
        / f"rot{rotation}_fold{fold}.csv"
    )
    if not decomp_csv.exists():
        raise FileNotFoundError(f"missing Stage 04 output: {decomp_csv}")
    df = pd.read_csv(decomp_csv, dtype={"CD_SETOR": str})

    income = _load_income()
    df = df.merge(income[["CD_SETOR", "log_income"]], on="CD_SETOR", how="left")
    n_missing = int(df["log_income"].isna().sum())
    assert n_missing == 0, (
        f"{n_missing} sectors in {decomp_csv.name} are missing log_income "
        f"after merging on CD_SETOR. Post-recovery this should never happen "
        f"— check normalize_cd_setor / S-prefix consistency between Stage 04 "
        f"output and the census CSV."
    )

    # comp_0..K-1 are the only features Stage 05 consumes. Stage 04's
    # per-fold CSVs were previously also emitting n_pois / log_n_pois;
    # those were dropped 2026-05-15 (near-constant due to Stage 01's
    # 60-POI cap, so they're noise dressed as features). Even if a
    # legacy CSV with those columns is read here, this filter excludes
    # them — no fallback path.
    feature_cols = [c for c in df.columns if c.startswith("comp_")]
    train_df = df[df.role == "train"][feature_cols + ["log_income"]].copy()
    val_df = df[df.role == "val"][feature_cols + ["log_income"]].copy()

    if verbose:
        print(f"    train n={len(train_df):,}, val n={len(val_df):,}, "
              f"features={len(feature_cols)}")

    if len(train_df) == 0 or len(val_df) == 0:
        raise RuntimeError(
            f"empty train/val fold for {split}/{method}/K={k}/"
            f"rot{rotation}/fold{fold}"
        )

    # PyCaret setup. Pass val_df as `test_data` so PyCaret uses 100% of
    # `data` (= our train fold) for fitting instead of reserving 30% via
    # the default `train_size=0.7`. With `cross_validation=False` on
    # `create_model` below, the model is fit on all of `data`. Then
    # `predict_model(model)` (no `data=` arg) scores automatically on
    # `test_data` — that's our validation fold.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pyc.setup(
            data=train_df,
            test_data=val_df,
            target="log_income",
            session_id=SEED,
            # normalize=True applies StandardScaler fit on `data` (train) and
            # transforms both train and test_data. PCA/NMF components live
            # on different scales (PCA = unit-variance, NMF = nonneg), and
            # linear models with regularization are sensitive to that.
            # Trees are scale-invariant so this won't hurt them.
            normalize=True,
            verbose=False,
            html=False,
            n_jobs=-1,
        )

    rows = []
    failed: list[str] = []
    for model_id in models:
        kwargs = DETERMINISTIC_KWARGS.get(model_id, {})
        t0 = time.time()
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model = pyc.create_model(
                    model_id, cross_validation=False, verbose=False,
                    **kwargs,
                )
        except Exception as exc:
            print(f"    {model_id}: failed to fit ({type(exc).__name__}: {exc})")
            failed.append(f"{model_id} ({type(exc).__name__}: {exc})")
            continue
        fit_seconds = time.time() - t0

        # Predict on val via PyCaret's stored test_data (no `data=` arg);
        # predict on train explicitly with features-only to avoid passing
        # the target column into PyCaret's predict pipeline.
        train_features = train_df.drop(columns=["log_income"])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            val_pred = pyc.predict_model(model, verbose=False)
            train_pred = pyc.predict_model(model, data=train_features, verbose=False)

        # PyCaret v3 names the prediction column "prediction_label"
        pred_col = (
            "prediction_label" if "prediction_label" in val_pred.columns
            else "Label"
        )

        m_train = _metrics(train_df["log_income"].values,
                           train_pred[pred_col].values)
        m_val = _metrics(val_df["log_income"].values,
                         val_pred[pred_col].values)

        rows.append({
            "model": model_id,
            "model_class": type(model).__name__,
            "val_rmse": m_val["rmse"],
            "val_r2": m_val["r2"],
            "val_mae_log": m_val["mae_log"],
            "val_mae_brl": m_val["mae_brl"],
            "train_rmse": m_train["rmse"],
            "train_r2": m_train["r2"],
            "fit_seconds": round(fit_seconds, 2),
            "n_train": int(len(train_df)),
            "n_val": int(len(val_df)),
        })
        if verbose:
            print(f"    {model_id:>10s}: val_r2={m_val['r2']:+.4f}  "
                  f"val_rmse={m_val['rmse']:.4f}  fit={fit_seconds:.1f}s")

    out_df = pd.DataFrame(rows)
    # Resume: merge newly-fit rows with already-existing rows so the CSV
    # always reflects the union, never a partial overwrite.
    if not existing_df.empty:
        out_df = pd.concat([existing_df, out_df], ignore_index=True)
    if write and len(out_df):
        out_dir.mkdir(parents=True, exist_ok=True)
        out_df.to_csv(out_path, index=False)
        if verbose:
            print(f"    wrote {out_path}")
    # Successful rows are written above so a re-run with --resume only
    # refits the failures; but a missing model must not pass silently, or
    # the sweep reports fewer configurations than the paper describes.
    if failed:
        raise RuntimeError(f"{len(failed)} model(s) failed to fit: "
                           + "; ".join(failed))
    return out_df


# ---------------------------------------------------------------------------
# Sweep driver
# ---------------------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--split", default="all",
                        help="holdout | trainval | all (default; = trainval only)")
    parser.add_argument("--method", default="all", help="pca | nmf | raw | all")
    parser.add_argument("--k", type=str,
                        default=",".join(str(k) for k in DEFAULT_K_GRID),
                        help="K values, comma-separated")
    parser.add_argument("--rotation", type=int, default=None,
                        help="single rotation (0/22/45/67); default = every "
                             "rotation the split has (trainval: 0 only)")
    parser.add_argument("--fold", type=int, default=None,
                        help="single fold (0..4); default = every fold the "
                             "split has (trainval: 0 only, the val stripe)")
    parser.add_argument("--models", default=DEFAULT_MODELS,
                        help="comma-separated PyCaret model ids")
    parser.add_argument("--quiet", action="store_true",
                        help="suppress per-model prints (just write CSVs)")
    parser.add_argument("--resume", action="store_true",
                        help=("skip folds whose per-fold CSV already exists "
                              "and contains all requested models. Lets you "
                              "Ctrl-C and re-launch without redoing work."))
    args = parser.parse_args()

    splits = DEFAULT_SPLITS if args.split == "all" else [args.split]
    methods = DEFAULT_METHODS if args.method == "all" else [args.method]
    grids = {sp: split_grid(sp, args.rotation, args.fold) for sp in splits}
    k_values = [int(x) for x in args.k.split(",") if x.strip()]
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    verbose = not args.quiet

    # 'raw' is K-fixed; for any other method the K grid applies. Build the
    # per-method K list so we can size the run plan correctly.
    raw_k = n_poi_features()

    def _k_values_for(method: str) -> list[int]:
        return [raw_k] if method == "raw" else k_values

    n_folds = sum(
        len(_k_values_for(m)) * len(grids[sp][0]) * len(grids[sp][1])
        for sp in splits
        for m in methods
    )
    print(f"[Stage 05] {n_folds} fold-runs × {len(models)} models = "
          f"{n_folds * len(models)} model fits planned.")
    print(f"  splits: {splits}  methods: {methods}  K: {k_values} "
          f"({'raw uses K=' + str(raw_k) if 'raw' in methods else ''})")
    print(f"  (rotations, folds) per split: {grids}")
    print(f"  models:    {models}")
    print(f"  SEED:      {SEED}\n")

    fold_idx = 0
    failures: list[str] = []
    for split in splits:
        rotations, folds = grids[split]
        for method in methods:
            for k in _k_values_for(method):
                for rot in rotations:
                    for fold in folds:
                        fold_idx += 1
                        print(f"[{fold_idx}/{n_folds}] "
                              f"{split}/{method}/K={k}/rot{rot}/fold{fold}")
                        try:
                            run_one_fold(split, method, k, rot, fold,
                                         models, write=True, verbose=verbose,
                                         resume=args.resume)
                        except Exception as exc:
                            print(f"    !! fold failed: {type(exc).__name__}: {exc}")
                            failures.append(f"{split}/{method}/K={k}/rot{rot}/fold{fold}")
                            continue
    if failures:
        # Non-zero exit so `set -euo pipefail` in the run scripts stops here.
        print(f"\n[Stage 05] {len(failures)} fold-run(s) incomplete: {failures}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
