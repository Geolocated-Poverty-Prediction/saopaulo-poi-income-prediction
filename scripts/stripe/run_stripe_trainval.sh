#!/usr/bin/env bash
# ===========================================================================
# Stripe-based single train/val split — model/K selection.
#
# Replaces cross-validation with ONE representativeness-optimised 80/20
# train/val split: the validation set is a single contiguous 20° stripe,
# the lowest income-quantile bias of five equal-count candidates; no
# spatial buffer separates it from train. Used only for model/K selection
# and tuning; the held-out test set is byte-identical to holdout.
#
# Everything writes under the `trainval` tag / *_trainval filenames.
# The committed holdout held-out split is NOT modified.
#
# Needs sklearn + PyCaret + geopandas. Run from the repo root:
#   bash scripts/stripe/run_stripe_trainval.sh
# On macOS the heavy steps are wrapped in `caffeinate` automatically (below).
# ===========================================================================
set -euo pipefail
cd "$(dirname "$0")/../.."   # repo root

# Portable wake-lock: use macOS `caffeinate` if present, else a no-op so
# the pipeline runs unchanged on Linux/Windows.
CAFF=""; command -v caffeinate >/dev/null 2>&1 && CAFF="caffeinate -i"

TAG="trainval"
METHODS=(pca nmf raw)
LOG_DIR="logs/stripe_trainval_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$LOG_DIR"
echo "Logs: $LOG_DIR"

echo
# Off-center 20° strip = the income-representative choice (~5% bias).
# 20° is also the script's default; it is passed explicitly here so the run
# log records it. 15° (the held-out angle) lands on stripe 3 at ~48.5% bias.
echo "=== 0/5  Build representativeness-optimised train/val split (20° strip) ==="
python scripts/stripe/make_trainval_split.py --angle 20 2>&1 | tee "$LOG_DIR/make_split.log"

echo
echo "=== 1/5  Stage 04 decompositions — split $TAG, single split (fold 0) ==="
for m in "${METHODS[@]}"; do
  echo ">>> Stage 04  $TAG / $m"
  $CAFF python scripts/04_analysis/decompose_features.py \
      --split "$TAG" --method "$m" --rotation 0 --fold 0 \
      2>&1 | tee "$LOG_DIR/stage04_${m}.log"
done

echo
echo "=== 2/5  Stage 05 model sweep — split $TAG, single split (fold 0) ==="
for m in "${METHODS[@]}"; do
  echo ">>> Stage 05  $TAG / $m"
  # No --resume: the split changed, so stale per-fold model CSVs must be
  # refit (resume would skip them and keep the old split's val scores).
  $CAFF python scripts/05_modeling/train_and_compare.py \
      --split "$TAG" --method "$m" --rotation 0 --fold 0 \
      2>&1 | tee "$LOG_DIR/stage05_${m}.log"
done

echo
echo "=== 3/5  Aggregate val-R² summary (n_folds = 1) ==="
python scripts/stripe/aggregate_stripecv.py --tag "$TAG" \
    2>&1 | tee "$LOG_DIR/aggregate.log"

echo
echo "=== 4/5  Held-out scoring of the split-selected finalists ==="
# --tune-fold-csv routes hyperparameter tuning through the SAME single
# train/val stripe used for selection (no rotated-block spatial CV).
$CAFF python scripts/stripe/final_holdout.py \
    --tune --tune-iter 100 \
    --tune-fold-csv data/processed/spatial/trainval/folds_rotated_blocks.csv \
    --summary data/processed/models/stage05_cv_summary_trainval.csv \
    --out     data/processed/models/stage05_holdout_results_trainval.csv \
    2>&1 | tee "$LOG_DIR/final_holdout.log"

echo
echo "=== 5/5  Validation-R²-by-K figure (single split) ==="
VALR2_SUMMARY="stage05_cv_summary_trainval.csv" VALR2_OUT="valr2.png" \
python scripts/stripe/fig_valr2.py 2>&1 | tee "$LOG_DIR/fig_valr2.log"

echo
echo "Done. Single-split outputs:"
echo "  data/processed/spatial/trainval/folds_rotated_blocks.csv"
echo "  data/processed/models/trainval/"
echo "  data/processed/models/stage05_cv_summary_trainval.csv"
echo "  data/processed/models/stage05_holdout_results_trainval.csv"
echo "  figures/stripe/valr2.png"
