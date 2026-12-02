#!/usr/bin/env python3
"""
Stage 05 — final held-out evaluation helper.

Provides `score_one`: refit a chosen (method, K, model) on **all
train + val sectors of the pool** (the full set of non-held-out,
non-buffer sectors), score **once** on `role == "held_out"`, and
return the final reported metrics.

This is the only place in the codebase that touches the held-out
sectors for any non-visualisation purpose. The held-out is sacred —
score it once, report once, do not iterate against it.

Refit detail. Both the decomposition (PCA / NMF) and the regressor are
refit on the full pool of train + val sectors, then evaluated on
held-out. The decomposition and the regressor see exactly the same
training data, so there's no asymmetry between them.

This module is imported by the held-out driver
(`scripts/stripe/final_holdout.py`), which selects the finalists from
the CV summary and calls `score_one` for each.
"""

from __future__ import annotations

import importlib.util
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
    normalize_cd_setor,
)

# Load Stage 04's decomposition helpers via spec_from_file_location because
# `scripts.04_analysis.…` can't be `from`-imported (module name starts with
# a digit). Same module, no duplication of the fitter code.
_DECOMP_PY = (_REPO_ROOT_PATH / "scripts" / "04_analysis"
              / "decompose_features.py")
_spec = importlib.util.spec_from_file_location(
    "_stage04_decompose", _DECOMP_PY,
)
_stage04 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_stage04)

MODELS_DIR = PROCESSED_DIR / "models"
SPATIAL_DIR = PROCESSED_DIR / "spatial"

# Per-model determinism kwargs — kept in sync with train_and_compare.py.
# (Duplicated rather than imported because direct-script execution doesn't
# allow `from .train_and_compare import DETERMINISTIC_KWARGS`.)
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
# Held-out scorer — the only function in the project allowed to touch
# role == "held_out" rows.
# ---------------------------------------------------------------------------


def _metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    err = y_pred - y_true
    rmse = float(np.sqrt(np.mean(err ** 2)))
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    r2 = float(1 - ss_res / ss_tot) if ss_tot > 0 else float("nan")
    mae_log = float(np.mean(np.abs(err)))
    mae_brl = float(np.mean(np.abs(np.exp(y_pred) - np.exp(y_true))))
    return {"rmse": rmse, "r2": r2, "mae_log": mae_log, "mae_brl": mae_brl}


def _build_pool_and_holdout_features(
    split: str, method: str, k: int,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str], np.ndarray]:
    """Refit the decomposition on the entire training pool of a split,
    transform pool + held-out, and return two DataFrames ready for PyCaret
    plus the pool's CD_SETOR vector (aligned with refit_df rows).

    Replaces the prior approach of reading rot0/fold0's pre-computed Stage 04
    CSV (where the decomposition was fit on only ~80% of the pool, then the
    regressor was fit on 100% — an asymmetry). Now both the decomposition
    and the regressor are fit on the full pool.

    The returned CD_SETOR vector is used to build a spatial-CV iterator
    when --tune is enabled: we map each pool sector to its rotation-0 fold
    so PyCaret's tune_model uses the same spatial blocks as the CV sweep.
    """
    feats_df, raw_feature_cols = _stage04.load_features()

    held_csv = SPATIAL_DIR / f"{split}" / "held_out.csv"
    if not held_csv.exists():
        raise FileNotFoundError(f"missing Stage 03 output: {held_csv}")
    split_df = pd.read_csv(held_csv, dtype={"CD_SETOR": str})
    split_df["key"] = normalize_cd_setor(split_df["CD_SETOR"])

    # Build per-row role: 'pool' = train+val of this split, 'held_out',
    # otherwise 'buffer'. We never touch buffer rows.
    keys = feats_df["key"].values
    pool_keys = set(split_df[(~split_df["is_held_out"])
                             & (~split_df["is_buffer_zone"])]["key"])
    held_keys = set(split_df[split_df["is_held_out"]]["key"])
    role = np.full(len(keys), "buffer", dtype=object)
    role[np.isin(keys, list(pool_keys))] = "pool"
    role[np.isin(keys, list(held_keys))] = "held_out"
    pool_mask = role == "pool"
    held_mask = role == "held_out"

    print(f"  refitting {method}-K{k} on n={pool_mask.sum():,} pool sectors  "
          f"|  held-out: n={held_mask.sum():,}")

    # Pre-transform the full matrix once, fit decomp on pool only, transform
    # both pool and held-out via the trained decomposition.
    X_all = feats_df[raw_feature_cols].values.astype(np.float64)
    X_pre = _stage04.pre_transform(method, X_all)
    decomp = _stage04.fit_decomposition(method, X_pre[pool_mask], k)
    Z_pool = _stage04.transform_decomposition(method, decomp, X_pre[pool_mask])
    Z_held = _stage04.transform_decomposition(method, decomp, X_pre[held_mask])

    # Auxiliary count features matching Stage 04's output schema.
    n_pois = feats_df["n_pois"].values.astype(np.float64)
    log_n_pois = np.log1p(n_pois)
    cd_setor = feats_df["CD_SETOR"].values

    comp_cols = [f"comp_{i}" for i in range(k)]

    def _assemble(Z, mask):
        out = pd.DataFrame(Z, columns=comp_cols)
        out["n_pois"] = n_pois[mask]
        out["log_n_pois"] = log_n_pois[mask]
        out["CD_SETOR"] = cd_setor[mask]
        return out

    pool_df = _assemble(Z_pool, pool_mask)
    held_df = _assemble(Z_held, held_mask)

    # Merge log_income on the normalised CD_SETOR.
    income = pd.read_csv(CENSUS_CSV, dtype={"CD_SETOR": str},
                         usecols=["CD_SETOR", "code_muni", "income_pc"])
    income = income[income.code_muni == CENSUS_MUNI_CODE].copy()
    income["CD_SETOR"] = normalize_cd_setor(income["CD_SETOR"])
    income["log_income"] = np.log(income["income_pc"])

    pool_df = pool_df.merge(income[["CD_SETOR", "log_income"]],
                            on="CD_SETOR", how="left")
    held_df = held_df.merge(income[["CD_SETOR", "log_income"]],
                            on="CD_SETOR", how="left")

    n_missing = int(pool_df["log_income"].isna().sum()
                    + held_df["log_income"].isna().sum())
    assert n_missing == 0, (
        f"{n_missing} sectors missing log_income after merge — check "
        f"normalize_cd_setor / S-prefix consistency between Stage 02 "
        f"feature output and the census CSV."
    )

    # `n_pois` / `log_n_pois` are deliberately NOT model features. Stage 01's
    # 60-POI-per-sector cap makes n_pois near-constant (median 57, std 3.4), so
    # it encodes extraction coverage, not POI density. Stage 04 and Stage 05
    # dropped both on 2026-05-15; this path kept appending them, which meant
    # selection ran on K features while held-out scoring ran on K+2. Fixed
    # 2026-12-01 so both stages see the same feature space.
    feature_cols = comp_cols
    refit_cd_setor = pool_df["CD_SETOR"].values  # aligned w/ refit_df rows
    return (
        pool_df[feature_cols + ["log_income"]].copy(),
        held_df[feature_cols + ["log_income"]].copy(),
        feature_cols,
        refit_cd_setor,
    )


class _RotatedBlockCV:
    """Sklearn-compatible CV iterator that yields (train, val) indices
    based on Stage 03's rotated-block fold assignments.

    Used as `fold_strategy` in PyCaret's setup() so that tune_model's
    hyperparameter search uses the same spatial CV that the Stage 05
    sweep used. Without this, PyCaret would default to random K-fold
    and the tuning would be done under an i.i.d. assumption that the
    rest of the pipeline rejects."""

    def __init__(self, fold_assignments: np.ndarray, k: int = 5):
        self.fold_assignments = np.asarray(fold_assignments)
        self.k = int(k)

    def get_n_splits(self, X=None, y=None, groups=None):
        return self.k

    def split(self, X=None, y=None, groups=None):
        for f in range(self.k):
            train_idx = np.where(self.fold_assignments != f)[0]
            val_idx = np.where(self.fold_assignments == f)[0]
            if len(train_idx) == 0 or len(val_idx) == 0:
                continue
            yield train_idx, val_idx


def _spatial_cv_for_pool(
    split: str, refit_cd_setor: np.ndarray, rotation: int = 0, k: int = 5,
) -> _RotatedBlockCV:
    """Build a spatial-CV iterator for tuning, using rotation 0's fold
    assignments by convention (deterministic from SEED, arbitrary among
    the four rotations)."""
    folds_csv = SPATIAL_DIR / f"{split}" / "folds_rotated_blocks.csv"
    if not folds_csv.exists():
        raise FileNotFoundError(f"missing Stage 03 output: {folds_csv}")
    folds = pd.read_csv(folds_csv, dtype={"CD_SETOR": str})
    col = f"fold_rot{rotation}"
    if col not in folds.columns:
        raise ValueError(
            f"{folds_csv.name} missing column {col}; "
            f"available: {[c for c in folds.columns if c.startswith('fold_')]}"
        )
    lookup = dict(zip(folds["CD_SETOR"], folds[col].astype(int)))
    missing = [c for c in refit_cd_setor if c not in lookup]
    if missing:
        raise RuntimeError(
            f"{len(missing)} pool sectors not in {folds_csv.name} — refit "
            f"pool and folds CSV must agree on which sectors are in the "
            f"CV-eligible pool."
        )
    fold_assignments = np.array([lookup[c] for c in refit_cd_setor], dtype=int)
    return _RotatedBlockCV(fold_assignments, k=k)


def _single_val_cv_for_pool(
    refit_cd_setor: np.ndarray, folds_csv, val_fold: int = 0,
) -> _RotatedBlockCV:
    """Build a SINGLE train/val split iterator for tuning — no spatial CV.

    Used by single-split variants (e.g. trainval) where one
    representativeness-optimised validation stripe is used for both model
    selection and hyperparameter tuning. `folds_csv` is a Stage-03-style
    fold file whose `fold_rot0` column marks the validation stripe with
    `val_fold` (default 0) and the training pool with any other value.

    Returns a `_RotatedBlockCV` with k=1, so `tune_model`'s
    RandomizedSearchCV fits on the training sectors and scores on the
    single validation stripe — identical to the selection split, with no
    rotated-block cross-validation."""
    folds_csv = Path(folds_csv)
    if not folds_csv.exists():
        raise FileNotFoundError(f"missing single-split fold file: {folds_csv}")
    folds = pd.read_csv(folds_csv, dtype={"CD_SETOR": str})
    col = "fold_rot0"
    if col not in folds.columns:
        raise ValueError(
            f"{folds_csv.name} missing column {col}; "
            f"available: {[c for c in folds.columns if c.startswith('fold_')]}"
        )
    lookup = dict(zip(folds["CD_SETOR"], folds[col].astype(int)))
    missing = [c for c in refit_cd_setor if c not in lookup]
    if missing:
        raise RuntimeError(
            f"{len(missing)} pool sectors not in {folds_csv.name} — refit "
            f"pool and single-split fold file must agree on which sectors "
            f"are in the pool."
        )
    # 0 = validation stripe, 1 = training pool. _RotatedBlockCV(k=1) then
    # yields exactly one (train, val) split: train on != val_fold, validate
    # on == val_fold.
    raw = np.array([lookup[c] for c in refit_cd_setor], dtype=int)
    fold_assignments = np.where(raw == val_fold, 0, 1)
    n_val = int((fold_assignments == 0).sum())
    if n_val == 0:
        raise RuntimeError(
            f"no validation sectors (fold_rot0 == {val_fold}) found in "
            f"{folds_csv.name}; cannot build single-split tuning iterator."
        )
    return _RotatedBlockCV(fold_assignments, k=1)


def score_one(
    split: str, method: str, k: int, model: str,
    tune: bool = False, tune_iter: int = 20,
    tune_fold_csv: str | None = None, tune_val_fold: int = 0, **extra,
) -> dict:
    """Refit decomposition + regressor on the entire training pool, score
    once on held_out. The decomposition and the regressor see exactly the
    same training data — no asymmetry.

    If `tune=True`, runs PyCaret's `tune_model` (RandomizedSearchCV by
    default) over `tune_iter` hyperparameter samples. By default the
    search uses the 5-fold rotated-block spatial CV derived from rotation
    0's fold assignments. If `tune_fold_csv` is given, the search instead
    uses a single train/val split read from that file (the validation
    stripe marked `tune_val_fold` in `fold_rot0`) — no spatial CV, so
    selection and tuning share the same split. Tuning never touches the
    held-out set."""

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

    refit_df, test_df, _feature_cols, refit_cd_setor = (
        _build_pool_and_holdout_features(split, method, k)
    )

    if len(refit_df) == 0:
        raise RuntimeError(f"empty refit pool for {split}/{method}/K={k}")
    if len(test_df) == 0:
        raise RuntimeError(f"empty held-out for {split}/{method}/K={k}")

    # PyCaret setup. Pass test_df as `test_data` so PyCaret fits on 100% of
    # `data` (otherwise the default train_size=0.7 reserves 30% as an
    # internal hold-out and the model never sees it). With
    # `cross_validation=False` and `test_data=test_df`, the model fits on
    # all of refit_df and predict_model(model) scores on held-out.
    # `normalize=True` applies StandardScaler fit on `data` (refit_df) and
    # transforms both refit_df and test_df — train-only-fit invariant
    # holds. Without normalisation, regularised linear models are
    # disadvantaged because PCA / NMF components live on different
    # scales (PCA = unit-variance, NMF = nonneg).
    setup_kwargs = dict(
        data=refit_df,
        test_data=test_df,
        target="log_income",
        session_id=SEED,
        normalize=True,
        # `index=False` forces PyCaret to use a fresh RangeIndex on
        # pd.concat([data, test_data]). Without it, PyCaret rejects the
        # concat because both DataFrames coming out of
        # _build_pool_and_holdout_features start at index 0 (they're
        # built independently from numpy arrays).
        index=False,
        verbose=False,
        html=False,
        n_jobs=-1,
    )
    if tune:
        # tune_model uses setup's fold_strategy. By default we use the
        # 5-fold rotated-block spatial CV (matching the block-CV sweep).
        # If `tune_fold_csv` is given (single train/val variants such as
        # trainval), tune on that one validation stripe instead — no
        # spatial CV — so selection and tuning share the same split.
        if tune_fold_csv:
            setup_kwargs["fold_strategy"] = _single_val_cv_for_pool(
                refit_cd_setor, tune_fold_csv, val_fold=tune_val_fold,
            )
        else:
            setup_kwargs["fold_strategy"] = _spatial_cv_for_pool(
                split, refit_cd_setor, rotation=0, k=5,
            )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pyc.setup(**setup_kwargs)

    kwargs = DETERMINISTIC_KWARGS.get(model, {})

    t0 = time.time()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fitted = pyc.create_model(model, cross_validation=False,
                                  verbose=False, **kwargs)

        tuned_params = None
        used_tuned = False
        if tune:
            try:
                tuned = pyc.tune_model(
                    fitted, n_iter=tune_iter, optimize="R2",
                    choose_better=True, verbose=False,
                )
                # choose_better=True means PyCaret returns whichever
                # of (default, tuned) had higher CV R². Detect which
                # by parameter equality: if the tuned object has the
                # same params as `fitted`, no improvement was found.
                fitted_params = fitted.get_params()
                tuned_params_dict = tuned.get_params()
                used_tuned = (fitted_params != tuned_params_dict)
                if used_tuned:
                    tuned_params = {
                        k_: v for k_, v in tuned_params_dict.items()
                        if fitted_params.get(k_) != v
                    }
                fitted = tuned
            except Exception as exc:
                # tune_model can fail (e.g., model has no tunable
                # hyperparameters in PyCaret's grid). Fall back to the
                # default-fit model so the finalist is still scored.
                print(f"  tune_model({model}) failed: "
                      f"{type(exc).__name__}: {exc} — "
                      f"reporting default-hyperparameter result")

        # No `data=` arg → predicts on PyCaret's stored test_data, which
        # is our held-out set.
        preds = pyc.predict_model(fitted, verbose=False)
    refit_seconds = time.time() - t0

    pred_col = ("prediction_label" if "prediction_label" in preds.columns
                else "Label")
    y_true = test_df["log_income"].values
    y_pred = preds[pred_col].values
    m = _metrics(y_true, y_pred)

    return {
        "split": split,
        "method": method,
        "k": int(k),
        "model": model,
        "tuned": bool(used_tuned),
        "tuned_params": (str(tuned_params) if tuned_params else ""),
        "cv_r2_mean": float(extra.get("cv_r2_mean", float("nan"))),
        "holdout_r2": m["r2"],
        "holdout_rmse": m["rmse"],
        "holdout_mae_log": m["mae_log"],
        "holdout_mae_brl": m["mae_brl"],
        "n_holdout": int(len(test_df)),
        "n_refit_pool": int(len(refit_df)),
        "refit_seconds": round(refit_seconds, 2),
    }


# This module is a helper library — the held-out driver in
# `scripts/stripe/final_holdout.py` imports `score_one` and calls it for
# each selected finalist. There is no standalone CLI entry point.
