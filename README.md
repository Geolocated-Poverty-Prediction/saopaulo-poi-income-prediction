# Google Places POI composition as an income predictor — São Paulo

Code and data for the study estimating census-sector income in the municipality
of São Paulo (Brazil) from the **composition of Google Places points of
interest (POIs)**, using a stripe-based spatial validation design and two
feature-decomposition methods (PCA and NMF).

This repository is a public, reproducible extract of the analysis pipeline. It
**starts from the POI count embeddings** — the raw Google Places API extraction
is not included (it requires a paid key and returns licensed raw records). See
[`docs/DATA.md`](docs/DATA.md) for data provenance.

## Pipeline

The analysis runs from the count matrix through spatial splitting, feature
decomposition, a model sweep, and held-out evaluation.

| Stage | Script(s) | Purpose |
|-------|-----------|---------|
| Count embeddings *(reference)* | `scripts/02_features/build_naive_embeddings.py` | How the count matrix was built from raw POI rows. Included for documentation; needs the raw extraction to run. |
| Spatial split | `scripts/03_splits/assign_spatial_folds.py` | Builds the income-representative held-out stripes + 3 km buffer. |
| Train/val split | `scripts/stripe/make_trainval_split.py` | One income-representative validation stripe for model/K selection. |
| Feature decomposition | `scripts/04_analysis/decompose_features.py`, `visualize_decompositions.py` | PCA (log1p input) and NMF (sqrt input) at ranks K; raw-count baseline. |
| Model sweep | `scripts/05_modeling/train_and_compare.py` | PyCaret sweep: 7 regressors × 11 feature configs. |
| Aggregate + finalists | `scripts/stripe/aggregate_stripecv.py`, `final_holdout.py` | Score by validation R², tune finalists, refit, score on held-out test. |
| Held-out results | `scripts/stripe/dump_predictions.py`, `bootstrap_ci.py`, `moran_residuals.py` | Per-sector predictions, marginal bootstrap 95% CIs, Moran's I on residuals. |
| Geography of error | `scripts/stripe/lisa_residuals.py`, `obs_pred_error_lisa_panels.py` | Local Moran's I (LISA) cluster classes and summary; Figure 5 panels (a)–(d). |
| Held-out coverage | `scripts/03_splits/check_holdout_coverage.py` | Held-out share by latitude band and income quintile (Table S7). |
| Figures | `scripts/stripe/fig_*.py`, `*_panel.py`, `*_triptych.py`; `scripts/eda/plot_*.py` | Split maps (Fig 3), income distribution (Fig 2), city maps (Fig 1), held-out performance, residual maps. |

`docs/anchor_poi_types.csv` lists the 47 anchor POI types (Table 2).

## Setup

```bash
conda env create -f environment.yml
conda activate pois
```

Core dependencies: Python 3.10, numpy, pandas, scikit-learn, geopandas, shapely,
matplotlib, lightgbm, and PyCaret (see `environment.yml`).

## Running

All scripts import shared paths and the global seed from `scripts/config.py` and
are run from the repository root. Two shell scripts orchestrate the full
"trainval" pipeline end to end:

```bash
# 1. split selection -> decomposition -> model sweep -> held-out finalists
bash scripts/stripe/run_stripe_trainval.sh

# 2. downstream held-out results + paper figures
bash scripts/stripe/run_stripe_trainval_results.sh
```

Individual stages can also be run directly, but note the ordering
dependency: the `trainval` decomposition/sweep stages require the
`trainval` split to exist first (`make_trainval_split.py`), which in
turn copies the held-out split. Run them in order:

```bash
python scripts/03_splits/assign_spatial_folds.py            # (or use the committed holdout/)
python scripts/stripe/make_trainval_split.py --angle 20     # builds trainval/
python scripts/04_analysis/decompose_features.py --split trainval --method nmf --rotation 0 --fold 0
```

Outputs are written under `data/processed/` and `figures/` (both git-ignored;
reproducible from the committed source data).

## Data

Two source files are committed so the pipeline runs from the count embeddings:

- `data/processed/features/sector_poi_type_counts.csv` — 26,625 × 386 POI count matrix
- `data/income_sp_census_2022.csv` — IBGE 2022 income + sector geometry (SP municipality)

Full provenance and the raw-data note are in [`docs/DATA.md`](docs/DATA.md).
Original IBGE census data: https://www.ibge.gov.br.

## Reproducibility notes

- A single global random seed lives in `scripts/config.py` (`SEED`); reuse it,
  never introduce an ad-hoc second seed.
- Income is modelled on the natural-log scale; errors are back-transformed to
  R$ for reporting.
- Census `CD_SETOR` keys carry a leading `S` while POI tables do not; use
  `normalize_cd_setor()` in `scripts/config.py` when joining.

## License

The code in this repository is released under the MIT License (see
[`LICENSE`](LICENSE)). The committed income data is a derived extract of the
2022 IBGE Census, which is publicly available from the Brazilian Institute of
Geography and Statistics (https://www.ibge.gov.br); please attribute IBGE as the
original source when reusing it.

## Citation

<!-- TODO: add the paper citation and DOI once published. -->
If you use this code or data, please cite the accompanying paper (citation to be
added on publication).
