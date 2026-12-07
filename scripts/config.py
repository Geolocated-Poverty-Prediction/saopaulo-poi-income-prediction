"""Shared configuration for the São Paulo POI-income pipeline.

Single source of truth for the global seed, the São Paulo municipality
code, canonical data paths, shared decomposition settings, and the
`CD_SETOR` key-normalization helper. Every stage in `scripts/` should
import from here rather than hardcoding these values. See README.md and
docs/DATA.md for the pipeline and data provenance.
"""

from __future__ import annotations

from pathlib import Path
from typing import Union

import pandas as pd

# --------------------------------------------------------------------------
# Seeds
# --------------------------------------------------------------------------

# Single global seed — reuse for numpy, sklearn, lightgbm, pycaret, etc.
# Never introduce a second ad-hoc seed elsewhere; import this one.
SEED: int = 20260417

# --------------------------------------------------------------------------
# Decomposition
# --------------------------------------------------------------------------

# NMF iteration ceiling, shared by the modelling fitter and the Fig 7/8
# visualiser. sklearn's default (200) stopped every K short of convergence
# on this matrix; on the full 12,374-sector pool, K=5..50 converge in
# 442-1,268 iterations. Non-convergence is an error, not a silenced warning.
NMF_MAX_ITER: int = 5000

# --------------------------------------------------------------------------
# Spatial-split grids (Stages 04/05)
# --------------------------------------------------------------------------

# Rotations and folds each split tag actually contains. `holdout` has four
# rotated fold columns (fold_rot0/22/45/67) with folds 0..4. `trainval` is a
# single static val stripe encoded as fold_rot0 == 0 (val) / 1 (train), so it
# has exactly one (rotation, fold) pair; its other "folds" would swap train
# and val or leave val empty (see make_trainval_split.py).
SPLIT_GRID: dict[str, tuple[tuple[int, ...], tuple[int, ...]]] = {
    "holdout": ((0, 22, 45, 67), (0, 1, 2, 3, 4)),
    "trainval": ((0,), (0,)),
}


def split_grid(
    split: str, rotation: int | None = None, fold: int | None = None
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """(rotations, folds) to run for `split`.

    An explicit `rotation` / `fold` narrows the run to that one value, but
    must be one the split actually has: on `trainval`, fold 1 is the train
    pool (running it would swap train and val) and rotation 22 does not
    exist, so both are refused rather than run.
    """
    if split not in SPLIT_GRID:
        raise ValueError(f"unknown split {split!r}; expected one of {list(SPLIT_GRID)}")
    rots, folds = SPLIT_GRID[split]
    if rotation is not None and rotation not in rots:
        raise ValueError(f"split {split!r} has rotations {rots}; got {rotation}")
    if fold is not None and fold not in folds:
        raise ValueError(f"split {split!r} has folds {folds}; got {fold}")
    return (
        rots if rotation is None else (rotation,),
        folds if fold is None else (fold,),
    )


# Short model names used in paper figures (manuscript abbreviations).
MODEL_LABEL: dict[str, str] = {
    "ridge": "RR", "br": "BRR", "rf": "RF", "et": "ETR",
    "gbr": "GBR", "lightgbm": "LightGBM", "xgboost": "XGBoost",
}

# --------------------------------------------------------------------------
# Study area
# --------------------------------------------------------------------------

# IBGE municipality code for the city of São Paulo.
# Used wherever the census CSV is filtered to the SP-city universe
# (~26,625 sectors).
CENSUS_MUNI_CODE: int = 3550308

# --------------------------------------------------------------------------
# Canonical paths
# --------------------------------------------------------------------------

# Resolve once, relative to this file.
REPO_ROOT: Path = Path(__file__).resolve().parents[1]

# Raw inputs
CENSUS_CSV: Path = (
    REPO_ROOT / "data" / "income_sp_census_2022.csv"
)
POI_RAW_DIR: Path = REPO_ROOT / "data" / "google_sp_sampled"

# Processed outputs
PROCESSED_DIR: Path = REPO_ROOT / "data" / "processed"
FEATURES_DIR: Path = PROCESSED_DIR / "features"

# Stage 02 count matrix, and the columns in it that are not POI types.
POI_COUNTS_CSV: Path = FEATURES_DIR / "sector_poi_type_counts.csv"
NON_FEATURE_COLS: frozenset[str] = frozenset({"CD_SETOR", "n_pois", "key"})


def n_poi_features(path: Path = POI_COUNTS_CSV) -> int:
    """Number of POI-type columns in the count matrix (= the raw baseline's K).

    Reads only the header. Stage 04 names the raw output `raw_K{this}`, so
    Stage 05 must use the same count rather than a hard-coded 386.
    """
    cols = pd.read_csv(path, nrows=0).columns
    return sum(c not in NON_FEATURE_COLS for c in cols)


SPATIAL_DIR: Path = PROCESSED_DIR / "spatial"

# Figures — subdirectories by purpose so the folder stays navigable.
# `FIGURES_DIR` itself remains the root for any quick one-off output;
# scripts should write to the appropriate sub-bucket.
FIGURES_DIR: Path = REPO_ROOT / "figures"
FIGURES_OVERVIEW_DIR: Path = FIGURES_DIR / "overview"   # city-wide summary maps
FIGURES_STAGE03_DIR: Path = FIGURES_DIR / "stage03"     # spatial split diagnostics
FIGURES_STAGE04_DIR: Path = FIGURES_DIR / "stage04"     # decomposition diagnostics
FIGURES_STAGE05_DIR: Path = FIGURES_DIR / "stage05"     # modelling diagnostics + paper figures
FIGURES_EDA_DIR: Path = FIGURES_DIR / "eda"             # exploratory / sensitivity analyses

# --------------------------------------------------------------------------
# Key normalization
# --------------------------------------------------------------------------

# Generic Google `types` tokens that carry no category signal.
# Stage 02 excludes these when inferring a missing `primary_type`.
GENERIC_POI_TYPES: frozenset[str] = frozenset({"point_of_interest", "establishment"})


def normalize_cd_setor(
    s: Union[pd.Series, str],
) -> Union[pd.Series, str]:
    """Strip the leading ``S`` from census ``CD_SETOR`` values.

    The census CSV stores ``CD_SETOR`` as ``S`` + 15-digit IBGE code
    (e.g., ``S355030805000001``) while POI tables use the bare 15-digit
    form (e.g., ``355030805000001``). A raw join returns 0 rows. Use
    this helper wherever the two are joined.

    Parameters
    ----------
    s : pandas.Series or str
        Either a Series of ``CD_SETOR`` strings or a single value.

    Returns
    -------
    pandas.Series or str
        Same type as the input, with any leading ``S`` removed.

    Examples
    --------
    >>> normalize_cd_setor("S355030805000001")
    '355030805000001'
    >>> import pandas as pd
    >>> normalize_cd_setor(pd.Series(["S355030805000001", "355030805000002"]))
    0    355030805000001
    1    355030805000002
    dtype: object
    """
    if isinstance(s, pd.Series):
        return s.astype(str).str.lstrip("S")
    return str(s).lstrip("S")
