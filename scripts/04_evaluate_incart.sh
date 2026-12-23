#!/bin/bash
# INCART (external test set): frozen models only. About 5 h on 4 CPU cores.
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
mkdir -p incart/eval
if [ "$MODELS" = "$REPO/models" ]; then (cd "$REPO" && grep ' [*]\?models/' CHECKSUMS.md5 | md5sum --quiet -c -) && echo "model checksums OK"; fi
# refit the random forest on clean DS1; it must reproduce the MIT-BIH predictions of script 03 before it is used
"$PY" "$CODE/fit_rf.py" "$CODE" data mitbih/per_segment/classical/beat_predictions.npz rf_ds1.pkl
export PY CODE MODELS
{ echo "clean none"; for n in bw ma em bw+ma+em; do for s in -6 0 6 12; do echo "$n $s"; done; done; } | xargs -P "$JOBS" -L 1 bash -c \
  '[ -f "incart/eval/cond_$0_$1.npz" ] || "$PY" "$CODE/run_wp5_eval.py" "$CODE" data_incart "$MODELS/denoisers" "$MODELS/cnn_clean_trained" "$MODELS/cnn_denoised_ds1" rf_ds1.pkl incart/eval "$0" "$1" > "logs/incart_$0_$1.log" 2>&1'
"$PY" "$CODE/wp5_split.py" data_incart incart/eval incart
echo "INCART outputs in $WORK/incart"
