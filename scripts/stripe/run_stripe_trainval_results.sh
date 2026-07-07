#!/usr/bin/env bash
# ===========================================================================
# Single-split (trainval) downstream held-out results + paper figures.
#
# Regenerates every held-out-dependent artifact from the RE-TUNED finalists in
# stage05_holdout_results_trainval.csv (single-validation-stripe tuning, no
# spatial CV). Run AFTER run_stripe_trainval.sh has produced that CSV.
#
# Only *_trainval files and *_trainval.png figures are written; the base
# (*_stripe) outputs are never touched. The held-out
# test set is byte-identical to holdout, so the choropleth split dir is
# holdout.
#
# Needs sklearn / pycaret / geopandas (refit + geometry). Run from repo root:
#   bash scripts/stripe/run_stripe_trainval_results.sh
# On macOS the heavy steps are wrapped in `caffeinate` automatically (below).
# ===========================================================================
set -euo pipefail
cd "$(dirname "$0")/../.."   # repo root

# Portable wake-lock: use macOS `caffeinate` if present, else a no-op so
# the pipeline runs unchanged on Linux/Windows.
CAFF=""; command -v caffeinate >/dev/null 2>&1 && CAFF="caffeinate -i"

MD=data/processed/models

# Shared input overrides (read by the ST_* scripts below).
export ST_HELD="stage05_holdout_results_trainval.csv"
export ST_PRED="stage05_holdout_predictions_trainval.csv"

echo "=== 1/7  Dump per-sector held-out predictions (re-tuned finalists) ==="
$CAFF python scripts/stripe/dump_predictions.py \
    --held "$MD/stage05_holdout_results_trainval.csv" \
    --out  "$MD/stage05_holdout_predictions_trainval.csv" \
    --pool-out "$MD/stage05_pool_predictions_trainval.csv"

echo "=== 2/7  Marginal bootstrap CIs ==="
ST_CI_OUT="stage05_marginal_ci_trainval.csv" \
python scripts/stripe/bootstrap_ci.py --n-boot 2000

echo "=== 3/7  Moran's I on held-out residuals ==="
ST_MORAN_OUT="stage05_moran_residuals_trainval.csv" \
python scripts/stripe/moran_residuals.py --n-permutations 999

echo "=== 4/7  Held-out R^2 bar figure (with bootstrap CIs) ==="
HOLDOUT_RESULTS="stage05_holdout_results_trainval.csv" \
HOLDOUT_CI="stage05_marginal_ci_trainval.csv" \
HOLDOUT_OUT="holdout_trainval.png" \
python scripts/stripe/fig_holdout.py

echo "=== 5/7  ARE per-finalist boxplot ==="
ST_FIG_OUT="holdout_are_boxplot_trainval.png" \
python scripts/stripe/holdout_are_boxplot.py

echo "=== 6/7  Combined held-out figure (R^2 bars + ARE boxplot) ==="
ST_CI="stage05_marginal_ci_trainval.csv" \
ST_FIG_OUT="holdout_combined_trainval.png" \
python scripts/stripe/combine_holdout_figs.py

echo "=== 7/7  Obs/pred/ARE choropleth triptych + predicted-vs-actual panel ==="
ST_SPLITDIR="holdout" ST_FIG_OUT="obs_pred_error_triptych_trainval.png" \
$CAFF python scripts/stripe/obs_pred_error_triptych.py
ST_POOL="stage05_pool_predictions_trainval.csv" \
ST_FIG_OUT="pred_residual_panel_trainval.png" \
python scripts/stripe/pred_residual_panel.py

echo
echo "Done. Regenerated (trainval, single-stripe tuning):"
echo "  $MD/stage05_holdout_predictions_trainval.csv"
echo "  $MD/stage05_pool_predictions_trainval.csv"
echo "  $MD/stage05_marginal_ci_trainval.csv"
echo "  $MD/stage05_moran_residuals_trainval.csv"
echo "  figures/stripe/holdout_trainval.png"
echo "  figures/stripe/holdout_are_boxplot_trainval.png"
echo "  figures/stripe/holdout_combined_trainval.png"
echo "  figures/stripe/obs_pred_error_triptych_trainval.png"
echo "  figures/stripe/pred_residual_panel_trainval.png"
