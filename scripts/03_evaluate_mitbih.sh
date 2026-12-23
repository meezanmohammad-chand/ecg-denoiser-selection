#!/bin/bash
# MIT-BIH DS2: 25 denoiser runs x (16 noisy conditions + clean) -> signal metrics, R-peak counts and beat predictions.
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
PS="$WORK/mitbih/per_segment"; PR="$WORK/mitbih/predictions"; mkdir -p "$PS" "$PR"
parallel_eval() {   # $1 = classical|deep, $2 = model folder, $3 = output folder
  for k in $(seq 0 $((JOBS - 1))); do echo "$k"; done | ONLY="$1" xargs -P "$JOBS" -I{} "$PY" "$CODE/run_persegment_wp2.py" "$CODE" data "$2" "$3" 0 {} "$JOBS"
  if [ "$JOBS" -gt 1 ]; then "$PY" "$CODE/merge_parts.py" "$3"; fi
}
# signal metrics, R-peak counts and random forest predictions
parallel_eval classical "$MODELS/denoisers/seed2027" "$PS/classical"
for s in $SEEDS; do parallel_eval deep "$MODELS/denoisers/seed$s" "$PS/seed${s}_deep"; done
# 1D CNN predictions: clean-trained (v1 and v0) and trained on denoised DS1
seq 0 $((JOBS - 1)) | xargs -P "$JOBS" -I{} "$PY" "$CODE/run_cnn_eval.py" "$CODE" data "$MODELS/denoisers" cnn_eval {} "$JOBS" --seeds $SEEDS \
  --cnn "v1=$MODELS/cnn_clean_trained" "v0=$MODELS/cnn_first_schedule"
"$PY" "$CODE/merge_cnn_eval.py" cnn_eval "$PS" "$PR/cnn_preds_fullDS2.npz" "$PR/rf_reproduction_check.csv"
seq 0 $((JOBS - 1)) | xargs -P "$JOBS" -I{} "$PY" "$CODE/run_matched_eval.py" "$CODE" data "$MODELS/denoisers" "$MODELS/cnn_denoised_ds1" "$MODELS/cnn_clean_trained" cnn_eval_ds1 {} "$JOBS" --seeds $SEEDS
"$PY" - "$PR/matched_preds_fullDS2.npz" <<'P'
import glob
import sys

import numpy as np

p = {}
for f in sorted(glob.glob("cnn_eval_ds1/part*.npz")):
    p.update(dict(np.load(f)))
np.savez_compressed(sys.argv[1], **p)
P
echo "MIT-BIH outputs in $WORK/mitbih"
