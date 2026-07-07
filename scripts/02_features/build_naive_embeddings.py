#!/usr/bin/env python3
"""
Stage 02 — Build naive POI-count "embeddings" per census sector.

For each sector, counts how many POIs fall into each Google
`primary_type` category. Produces a wide matrix:

    CD_SETOR | n_pois | <primary_type_1> | <primary_type_2> | ...

This is the simplest possible featurization — a raw count vector,
no weighting, no reduction. Downstream stages can log-transform,
TF-IDF-weight, or PCA/NMF-decompose on top of this.

Methodological notes:
  - Unit of analysis: one row per census sector. (Invariant.)
  - No fitting step: this is pure aggregation, so no train/test
    leakage to worry about at this stage.
  - Rows are deduplicated on (place_id, sector_id) before counting,
    per the note in docs/data_dictionary.md that a POI near a
    boundary can appear multiple times in a single sector's results.

Primary-type inference:
  When `primary_type` is missing (~0.4% of rows in the current
  snapshot), we infer it as the first token of the pipe-separated
  `types` field, skipping the two generic umbrella tags
  `point_of_interest` and `establishment`. Google orders `types`
  most-specific-first, so the first non-generic token is a
  reasonable proxy for primary_type. Inferred POIs are flagged so
  you can audit them if desired (`--write-poi-level` flag).

Usage:
  # Default: read all google_pois*.csv under data/google_sp_sampled/
  python scripts/02_features/build_naive_embeddings.py

  # Restrict output to the canonical 12,285 SP census sectors
  # (fills missing sectors with zeros for every column):
  python scripts/02_features/build_naive_embeddings.py \\
      --sector-universe data/income_metropolis_sp_census_2022_final_clean_filtered.csv

  # Also write a POI-level table with the (possibly inferred)
  # primary_type for each row:
  python scripts/02_features/build_naive_embeddings.py --write-poi-level
"""

from __future__ import annotations

import argparse
import glob
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Make `scripts.config` importable when this file is invoked as a script
# (the intermediate directory `02_features` is not a valid Python
# identifier, so `python -m scripts.02_features...` is not an option).
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.config import (  # noqa: E402  (import-after-sys.path)
    CENSUS_MUNI_CODE,
    FEATURES_DIR,
    GENERIC_POI_TYPES as GENERIC_TYPES,
    POI_RAW_DIR,
    normalize_cd_setor,
)

# ---------------------------------------------------------------------------
# Defaults (derived from scripts.config)
# ---------------------------------------------------------------------------

DEFAULT_POI_GLOB = str(POI_RAW_DIR / "google_pois*.csv")
DEFAULT_OUTPUT = FEATURES_DIR / "sector_poi_type_counts.csv"
DEFAULT_POI_LEVEL_OUTPUT = FEATURES_DIR / "pois_with_primary_type.csv"
DEFAULT_MUNI_CODE = str(CENSUS_MUNI_CODE)  # used as a string prefix for .startswith


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_pois(poi_glob: str) -> pd.DataFrame:
    """Load and concatenate all POI CSVs matching the given glob."""
    paths = sorted(glob.glob(poi_glob))
    if not paths:
        raise FileNotFoundError(
            f"No POI files matched glob: {poi_glob}\n"
            f"Run Stage 01 extraction first, or pass --poi-glob explicitly."
        )

    frames = []
    for p in paths:
        df = pd.read_csv(p, dtype={"sector_id": str, "place_id": str})
        df["__source_file"] = os.path.basename(p)
        frames.append(df)
        print(f"  Loaded {len(df):,} rows from {os.path.basename(p)}")

    combined = pd.concat(frames, ignore_index=True)
    print(f"  Combined total: {len(combined):,} rows across {len(paths)} file(s).")
    return combined


# ---------------------------------------------------------------------------
# Primary-type inference
# ---------------------------------------------------------------------------

def _first_specific_type(types_str: str) -> str | np.floating:
    """
    Given a pipe-separated types string like
    "restaurant|point_of_interest|food|establishment", return the
    first token that is not in GENERIC_TYPES. Returns NaN if no such
    token exists (shouldn't happen in practice).
    """
    if not isinstance(types_str, str) or not types_str:
        return np.nan
    for tok in types_str.split("|"):
        tok = tok.strip()
        if tok and tok not in GENERIC_TYPES:
            return tok
    return np.nan


def infer_primary_type(pois: pd.DataFrame) -> pd.DataFrame:
    """
    Fill missing `primary_type` values by parsing `types`.

    Adds a boolean column `primary_type_inferred` so downstream
    consumers can distinguish Google-supplied values from our
    inferences.
    """
    missing_mask = pois["primary_type"].isna()
    n_missing = int(missing_mask.sum())

    pois = pois.copy()
    pois["primary_type_inferred"] = missing_mask

    if n_missing:
        inferred = pois.loc[missing_mask, "types"].map(_first_specific_type)
        still_missing = inferred.isna().sum()
        pois.loc[missing_mask, "primary_type"] = inferred
        print(
            f"  Inferred primary_type for {n_missing:,} rows "
            f"({n_missing / len(pois) * 100:.2f}%); "
            f"{still_missing:,} still unresolved after parsing `types`."
        )
    else:
        print("  No missing primary_type values to infer.")

    # Drop rows where we still cannot produce a primary_type — there's
    # nothing to count them against. Log so it's visible.
    still_null = pois["primary_type"].isna().sum()
    if still_null:
        print(f"  Dropping {still_null:,} rows with unresolvable primary_type.")
        pois = pois.dropna(subset=["primary_type"]).copy()

    return pois


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------

def build_sector_features(
    pois: pd.DataFrame,
    sector_universe: list[str] | None = None,
) -> pd.DataFrame:
    """
    Pivot POIs to one row per sector, with one count column per
    primary_type and an `n_pois` total column.

    Deduplicates on (place_id, sector_id) first, per the convention
    in docs/data_dictionary.md.
    """
    before = len(pois)
    pois = pois.drop_duplicates(subset=["place_id", "sector_id"])
    print(
        f"  Deduplicated on (place_id, sector_id): "
        f"{before:,} -> {len(pois):,} rows "
        f"({before - len(pois):,} duplicates removed)."
    )

    # Count POIs per (sector, primary_type), then pivot wide.
    counts = (
        pois.groupby(["sector_id", "primary_type"], observed=True)
        .size()
        .unstack(fill_value=0)
    )

    # Force integer dtype (groupby/unstack can promote to float if NaNs appear).
    counts = counts.astype(np.int64)

    # Sort columns alphabetically for deterministic output.
    counts = counts.reindex(sorted(counts.columns), axis=1)

    # Total POI count per sector (always present, regardless of what
    # primary_type columns exist in this snapshot).
    counts.insert(0, "n_pois", counts.sum(axis=1))

    # Reindex to the full sector universe if requested (adds zero rows
    # for sectors that had no POIs / were not queried).
    if sector_universe is not None:
        before_n_sectors = counts.shape[0]
        counts = counts.reindex(sector_universe, fill_value=0)
        added = counts.shape[0] - before_n_sectors
        print(
            f"  Reindexed to sector universe "
            f"({before_n_sectors:,} -> {counts.shape[0]:,} sectors; "
            f"{added:,} zero rows added)."
        )

    counts.index.name = "CD_SETOR"
    return counts.reset_index()


def load_sector_universe(path: Path, muni_code: str | None = DEFAULT_MUNI_CODE) -> list[str]:
    """
    Load the canonical list of CD_SETOR values from the census CSV.

    The census CSV stores `CD_SETOR` with a leading `S` prefix
    (e.g. `S355030805000001`), whereas the Google extraction tags
    POIs with the bare 15-digit IBGE code (`355030805000001`). We
    strip the prefix here so the key matches POI `sector_id`.

    If `muni_code` is given, only sectors with that muni-code
    prefix are kept (default = São Paulo city, pulled from
    ``scripts.config.CENSUS_MUNI_CODE``).
    """
    df = pd.read_csv(path, dtype={"CD_SETOR": str}, usecols=["CD_SETOR"])
    codes = normalize_cd_setor(df["CD_SETOR"].dropna())

    if muni_code is not None:
        before = len(codes)
        codes = codes[codes.str.startswith(muni_code)]
        print(
            f"  Filtered sector universe to muni_code={muni_code}: "
            f"{before:,} -> {len(codes):,}."
        )

    universe = codes.unique().tolist()
    print(f"  Sector universe: {len(universe):,} sectors loaded from {path.name}.")
    return universe


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build naive POI-count features per census sector.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--poi-glob",
        default=DEFAULT_POI_GLOB,
        help=f"Glob for POI CSVs to aggregate (default: {DEFAULT_POI_GLOB}).",
    )
    parser.add_argument(
        "--sector-universe",
        type=Path,
        default=None,
        help=(
            "Optional path to the census CSV. If given, output is reindexed "
            "to include every CD_SETOR in that file (zeros for sectors with "
            "no POIs)."
        ),
    )
    parser.add_argument(
        "--muni-code",
        default=DEFAULT_MUNI_CODE,
        help=(
            "When using --sector-universe, restrict to sectors starting with "
            f"this IBGE muni code prefix. Default {DEFAULT_MUNI_CODE} = "
            "São Paulo city (see scripts/config.py). Pass an empty string "
            "to keep all sectors in the file."
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"Output CSV path (default: {DEFAULT_OUTPUT}).",
    )
    parser.add_argument(
        "--write-poi-level",
        action="store_true",
        help=(
            "Also write a POI-level CSV with the filled-in primary_type "
            "and a `primary_type_inferred` flag, for auditing."
        ),
    )
    parser.add_argument(
        "--poi-level-output",
        type=Path,
        default=DEFAULT_POI_LEVEL_OUTPUT,
        help=f"Where to write the POI-level CSV (default: {DEFAULT_POI_LEVEL_OUTPUT}).",
    )
    args = parser.parse_args()

    print("Loading POIs...")
    pois = load_pois(args.poi_glob)

    needed = {"place_id", "sector_id", "types", "primary_type"}
    missing_cols = needed - set(pois.columns)
    if missing_cols:
        print(
            f"ERROR: input is missing required columns: {sorted(missing_cols)}",
            file=sys.stderr,
        )
        return 2

    print("\nInferring missing primary_type...")
    pois = infer_primary_type(pois)

    sector_universe = None
    if args.sector_universe is not None:
        print(f"\nLoading sector universe from {args.sector_universe}...")
        muni_code = args.muni_code if args.muni_code else None
        sector_universe = load_sector_universe(args.sector_universe, muni_code=muni_code)

    print("\nBuilding sector-level counts...")
    features = build_sector_features(pois, sector_universe=sector_universe)

    print("\nSummary:")
    print(f"  sectors:           {len(features):,}")
    print(f"  primary_type cols: {features.shape[1] - 2}")  # minus CD_SETOR + n_pois
    print(f"  total POIs:        {int(features['n_pois'].sum()):,}")
    print(f"  mean POIs/sector:  {features['n_pois'].mean():.1f}")
    print(f"  median POIs/sec:   {features['n_pois'].median():.1f}")
    print(f"  max POIs/sector:   {int(features['n_pois'].max()):,}")
    print(f"  sectors w/ 0 POIs: {int((features['n_pois'] == 0).sum()):,}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    features.to_csv(args.output, index=False)
    print(f"\nWrote {args.output} ({features.shape[0]:,} rows × {features.shape[1]:,} cols).")

    if args.write_poi_level:
        args.poi_level_output.parent.mkdir(parents=True, exist_ok=True)
        cols = [
            "place_id",
            "sector_id",
            "name",
            "types",
            "primary_type",
            "primary_type_inferred",
            "lat",
            "lon",
        ]
        pois_out = pois[[c for c in cols if c in pois.columns]]
        pois_out.to_csv(args.poi_level_output, index=False)
        print(
            f"Wrote POI-level CSV to {args.poi_level_output} "
            f"({len(pois_out):,} rows)."
        )

    return 0


if __name__ == "__main__":
    sys.exit(main())
