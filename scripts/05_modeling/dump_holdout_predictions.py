#!/usr/bin/env python3
"""
Stage 05 — per-sector held-out prediction helpers.

Provides `predict_one`: refit the decomposition + regressor on the full
training pool (the same pipeline `final_holdout.score_one` uses) and
return per-sector held-out predictions with columns
[CD_SETOR, y_true_log, y_pred_log]. These feed the per-sector
diagnostic figures (ARE boxplots, residual maps) and the bootstrap CI
scripts so they don't need to refit on every invocation.

`_parse_tuned_params` reads the `tuned_params` column from
`stage05_holdout_results.csv` and passes the stored hyperparameters
directly to `pyc.create_model(...)`, reproducing a tuned finalist
without re-running RandomizedSearchCV.

This module is imported by the held-out driver
(`scripts/stripe/dump_predictions.py`); there is no standalone CLI.
"""
from __future__ import annotations

import ast
import importlib.util
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.config import (  # noqa: E402
    CENSUS_CSV,
    CENSUS_MUNI_CODE,
    PROCESSED_DIR,
    SEED,
    normalize_cd_setor,
)

# Reuse final_holdout's helpers via importlib (module name starts with
# a digit-prefixed parent, so `from scripts.05_modeling.final_holdout
# import ...` works only via spec_from_file_location).
_FINAL_HOLDOUT_PY = (_REPO_ROOT / "scripts" / "05_modeling"
                     / "final_holdout.py")
_spec = importlib.util.spec_from_file_location(
    "_final_holdout", _FINAL_HOLDOUT_PY,
)
_final_holdout = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_final_holdout)

_DECOMP_PY = (_REPO_ROOT / "scripts" / "04_analysis"
              / "decompose_features.py")
_spec2 = importlib.util.spec_from_file_location(
    "_stage04_decompose", _DECOMP_PY,
)
_stage04 = importlib.util.module_from_spec(_spec2)
_spec2.loader.exec_module(_stage04)

MODELS_DIR = PROCESSED_DIR / "models"
SPATIAL_DIR = PROCESSED_DIR / "spatial"


# ---------------------------------------------------------------------------
# CD_SETOR recovery for the held-out rows.
# ---------------------------------------------------------------------------
#
# `_build_pool_and_holdout_features` drops CD_SETOR before returning the
# held-out DataFrame to PyCaret. We re-derive it here using the same
# pool/held mask logic so per-sector predictions can be keyed back to a
# sector id without modifying the sacred final_holdout helper.

def _holdout_cd_setor(split: str) -> np.ndarray:
    feats_df, _ = _stage04.load_features()
    held_csv = SPATIAL_DIR / f"{split}" / "held_out.csv"
    split_df = pd.read_csv(held_csv, dtype={"CD_SETOR": str})
    split_df["key"] = normalize_cd_setor(split_df["CD_SETOR"])
    held_keys = set(split_df[split_df["is_held_out"]]["key"])
    held_mask = np.isin(feats_df["key"].values, list(held_keys))
    return feats_df["CD_SETOR"].values[held_mask]


# ---------------------------------------------------------------------------
# Per-row refit + predict.
# ---------------------------------------------------------------------------

def _parse_tuned_params(raw: object) -> dict:
    """Parse the `tuned_params` cell from stage05_holdout_results.csv.

    The cell is either an empty dict literal "{}" (no tuned params were
    retained), an empty string / NaN (column not filled), or a Python
    dict literal produced by `str({...})`. ast.literal_eval handles all
    three safely.
    """
    if raw is None:
        return {}
    if isinstance(raw, float) and np.isnan(raw):
        return {}
    s = str(raw).strip()
    if not s or s == "{}":
        return {}
    # A cell that is present but unparseable must not fall back to default
    # hyperparameters: the dumped predictions would then come from a
    # different model than the one whose metrics were reported.
    try:
        parsed = ast.literal_eval(s)
    except (ValueError, SyntaxError) as exc:
        raise ValueError(f"cannot parse tuned_params cell {s!r}: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ValueError(f"tuned_params cell is not a dict: {s!r}")
    return parsed


def predict_one(
    split: str, method: str, k: int, model: str,
    tuned_params: dict | None = None,
    include_pool: bool = False,
) -> pd.DataFrame:
    """Refit one finalist, predict on the split's held-out set, and
    return a DataFrame with columns [CD_SETOR, y_true_log, y_pred_log]
    aligned to the held-out sectors of that split.

    Mirrors `final_holdout.score_one` setup/create/predict flow exactly
    so predictions match the aggregate metrics in
    `stage05_holdout_results.csv`. If `tuned_params` is non-empty, those
    hyperparameters are passed directly to `pyc.create_model(...)` to
    reproduce a tuned finalist without re-running RandomizedSearchCV.

    If `include_pool=True`, the same fitted model is also scored on the
    training pool it was refit on, and the returned DataFrame carries an
    extra `subset` column ('held_out' / 'train') with both sets of rows.
    Default (`include_pool=False`) is unchanged: the 3-column held-out
    DataFrame, so existing callers are unaffected.
    """
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            from pycaret import regression as pyc
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "PyCaret is required for Stage 05. Install with:\n"
            "  pip install pycaret"
        ) from exc

    refit_df, test_df, _feat_cols, refit_cd_setor = (
        _final_holdout._build_pool_and_holdout_features(split, method, k)
    )
    held_cd_setor = _holdout_cd_setor(split)
    if len(held_cd_setor) != len(test_df):
        raise RuntimeError(
            f"held-out CD_SETOR vector length {len(held_cd_setor)} "
            f"!= test_df length {len(test_df)} for {split}/{method}/K={k}"
        )

    setup_kwargs = dict(
        data=refit_df,
        test_data=test_df,
        target="log_income",
        session_id=SEED,
        normalize=True,
        index=False,
        verbose=False,
        html=False,
        n_jobs=-1,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pyc.setup(**setup_kwargs)

    base_kwargs = dict(_final_holdout.DETERMINISTIC_KWARGS.get(model, {}))
    # Merge tuned params on top — they override the deterministic defaults
    # where they overlap (e.g., n_estimators, learning_rate). The
    # deterministic kwargs survive for keys the tuned dict doesn't set
    # (e.g., random_state, deterministic=True).
    if tuned_params:
        base_kwargs.update(tuned_params)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fitted = pyc.create_model(
            model, cross_validation=False, verbose=False, **base_kwargs,
        )
        preds = pyc.predict_model(fitted, verbose=False)

    pred_col = ("prediction_label" if "prediction_label" in preds.columns
                else "Label")
    y_true = test_df["log_income"].values
    y_pred = preds[pred_col].values
    if len(y_pred) != len(y_true):
        raise RuntimeError(
            f"prediction length {len(y_pred)} != test length {len(y_true)} "
            f"for {split}/{method}/K={k}/{model}"
        )

    held_df = pd.DataFrame({
        "CD_SETOR": held_cd_setor,
        "y_true_log": y_true,
        "y_pred_log": y_pred,
    })
    if not include_pool:
        return held_df

    # Score the same fitted model on the training pool it was refit on.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pool_preds = pyc.predict_model(fitted, data=refit_df, verbose=False)
    pool_pred_col = ("prediction_label" if "prediction_label" in pool_preds.columns
                     else "Label")
    if len(refit_cd_setor) != len(refit_df):
        raise RuntimeError(
            f"pool CD_SETOR vector length {len(refit_cd_setor)} != refit_df "
            f"length {len(refit_df)} for {split}/{method}/K={k}"
        )
    pool_df = pd.DataFrame({
        "CD_SETOR": refit_cd_setor,
        "y_true_log": refit_df["log_income"].values,
        "y_pred_log": pool_preds[pool_pred_col].values,
    })
    held_df["subset"] = "held_out"
    pool_df["subset"] = "train"
    return pd.concat([held_df, pool_df], ignore_index=True)


# This module is a helper library — the held-out driver in
# `scripts/stripe/dump_predictions.py` imports `predict_one` and
# `_parse_tuned_params`. There is no standalone CLI entry point.
