# Data provenance

This repository begins at the **POI count embeddings**. The raw Google Places
extraction stage (API querying) is intentionally *not* included, since it
requires a paid API key and returns licensed raw place records.

## Committed source data

### `data/processed/features/sector_poi_type_counts.csv`
The POI **count matrix**: one row per São Paulo census sector, one column per
Google Places primary type. Built by counting, for each sector, how many
retrieved POIs fall into each type within a 2 km radius of the sector centroid
(capped at 60 POIs per sector). Shape: 26,625 sectors × 386 POI subtypes plus a
`CD_SETOR` key and an `n_pois` total.

Samples represent the **mix** of POIs in the 2 km neighbourhood around each
sector centroid, not the density of POIs strictly inside the sector. Because the
query windows are centroid-radius based, neighbouring windows overlap — the
motivation for the stripe-based spatial validation design.

The script that produced this matrix from raw POI rows,
`scripts/02_features/build_naive_embeddings.py`, is included **for reference
only**; it reads the raw extraction output (`data/google_sp_sampled/`), which is
not distributed here, so it will not run out of the box.

### `data/income_sp_census_2022.csv`
The outcome variable. Derived from the 2022 IBGE Census, filtered to the São
Paulo municipality (IBGE code 3550308, 26,625 census sectors). Columns:
`CD_SETOR`, `code_muni`, `income_pc` (average gross nominal monthly income of
the household reference person, R$/month), and `geometry` (sector polygon, WKT).
Income is strongly right-skewed (range R$367–R$140,173, median ≈ R$3,093), so
the pipeline models the natural log.

This is a slimmed extract of an internal census file: only the SP-municipality
rows and the four columns the pipeline reads are retained. Original IBGE census
data are publicly available from https://www.ibge.gov.br.

### `data/processed/spatial/holdout/`
The prebuilt held-out test split (two income-representative stripes, ~15% of
sectors, buffered by 3 km). Committed so the train/val split builder can copy it
verbatim; it can also be regenerated with `assign_spatial_folds.py` (below).

## Reference tables

### `docs/anchor_poi_types.csv`
The 47 anchor Google Places primary types (Table 2 in the manuscript),
partitioned into the three query groups used to distribute the per-sector query
budget across the taxonomy.
