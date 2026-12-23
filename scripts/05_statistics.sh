#!/bin/bash
# All statistics for one dataset. usage: bash scripts/05_statistics.sh mitbih|incart
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
D="${1:?usage: 05_statistics.sh mitbih|incart}"
[ -d "$D/per_segment" ] || { echo "run the evaluation script for $D first"; exit 1; }
ST="$D/statistics"; PS="$D/per_segment"; PR="$D/predictions"; CNN="$D/cnn/statistics"; MAT="$D/cnn/matched/statistics"
mkdir -p "$ST" "$D/merged" "$D/cnn/matched"
# random forest and R-peak detector: each denoiser seed alone, then across seeds
for s in $SEEDS; do
  "$PY" "$CODE/merge_seed.py" "$PS/classical" "$PS/seed${s}_deep" "$D/merged/seed$s"
  mkdir -p "$ST/seed$s"
  "$PY" "$CODE/wp1_stats.py" "$D/merged/seed$s" "$ST/seed$s" --tag "seed$s" > "$ST/seed$s/summary_seed$s.txt"
done
"$PY" "$CODE/wp2_stats.py" "$PS" "$ST" --seeds $SEEDS > "$ST/summary_wp2_fullDS2.txt"
# clean-trained 1D CNN; 1D CNN trained on denoised DS1; first training schedule (MIT-BIH only)
"$PY" "$CODE/wp3_stats.py" "$PS" "$PR/cnn_preds_fullDS2.npz" "$ST" "$CNN" --den-seeds $SEEDS --cnn-seeds $SEEDS --clf-prefix cnnv1_
"$PY" "$CODE/wp3_stats.py" "$PS" "$PR/matched_preds_fullDS2.npz" "$ST" "$MAT" --den-seeds $SEEDS --cnn-seeds $SEEDS --clf-prefix cnnmatched_ --paired-runs
if [ "$D" = mitbih ]; then
  "$PY" "$CODE/wp3_stats.py" "$PS" "$PR/cnn_preds_fullDS2.npz" "$ST" "$D/cnn/statistics_first_schedule" --den-seeds $SEEDS --cnn-seeds 2027 2028 2029 --clf-prefix cnnv0_
fi
# direct paired comparisons between classifier set-ups
B=loss_bootstrap_principal.npz
"$PY" "$CODE/compare_losses.py" "$CNN/cnn_vs_rf_loss_difference.csv" "CNN=$CNN/$B:cnn" "RF=$CNN/$B:rf"
"$PY" "$CODE/compare_losses.py" "$MAT/matched_vs_rf_loss_difference.csv" "matched=$MAT/$B:cnn" "RF=$MAT/$B:rf"
"$PY" "$CODE/compare_losses.py" "$MAT/matched_vs_clean_cnn_loss_difference.csv" "matched=$MAT/$B:cnn" "CNN=$CNN/$B:cnn"
# winner mismatch against downstream degradation; segment-level analysis (MIT-BIH only)
"$PY" "$CODE/wp4_load.py" "$PS" "$PR/cnn_preds_fullDS2.npz" "$PR/matched_preds_fullDS2.npz" "$D/segment_cache.pkl"
"$PY" "$CODE/wp4_crosswalk.py" "$D/segment_cache.pkl" "$ST" "$D/cnn" "$D/crosswalk"
if [ "$D" = mitbih ]; then
  WP2_WINNERS="$ST/winner_loss_seedmean_fullDS2.csv" "$PY" "$CODE/wp4_window.py" "$D/segment_cache.pkl" "$D/window" "$JOBS"
fi
if [ "$D" = incart ] && [ -d mitbih/crosswalk ]; then
  "$PY" "$CODE/wp5_compare.py" mitbih/statistics mitbih/cnn mitbih/crosswalk incart incart/comparison
fi
echo "statistics in $WORK/$D"
