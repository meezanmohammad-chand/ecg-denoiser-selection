#!/bin/bash
# Optional: retrain everything (20 denoisers, 5 + 3 clean-trained 1D CNNs, 40 1D CNNs on denoised DS1).
# About 4.5 h for the denoisers on 4 CPU cores. Skip this script to use the released weights in models/.
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
OUT="$WORK/models"
export PY CODE OUT
for s in $SEEDS; do for m in unet dae; do for r in seen unseen_em; do echo "$m $r $s"; done; done; done | xargs -P "$JOBS" -L 1 bash -c \
  '"$PY" "$CODE/deep.py" --data data --model "$0" --regime "$1" --out "$OUT/denoisers/seed$2" --seed "$2" > "logs/train_$0_$1_$2.log" 2>&1'

# clean-trained 1D CNN: revised schedule (v1, primary) and first schedule (v0, sensitivity analysis)
{ for s in $SEEDS; do echo "$s v1 cnn_clean_trained"; done; for s in 2027 2028 2029; do echo "$s v0 cnn_first_schedule"; done; } | xargs -P "$JOBS" -L 1 bash -c \
  '"$PY" "$CODE/cnn_beats.py" --data data --seed "$0" --out "$OUT/$2" --protocol "$1" > "logs/train_cnn_$1_$0.log" 2>&1'

# 1D CNN trained on denoised DS1: denoise clean DS1 with each denoiser, then train one classifier per denoiser and seed
mkdir -p ds1_denoised
{ echo "--filter|IIR band-pass|iir"; echo "--filter|FIR band-pass|fir"; echo "--filter|Median + low-pass|median"; echo "--filter|Wavelet (db4, soft)|wavelet"
  for s in $SEEDS; do for m in dae_seen dae_unseen_em unet_seen unet_unseen_em; do echo "--model|$OUT/denoisers/seed$s/$m.pt|${m}_$s"; done; done; } | xargs -P "$JOBS" -d '\n' -n 1 bash -c \
  'IFS="|" read -r f v t <<< "$0"; [ -f "ds1_denoised/$t.npz" ] || "$PY" "$CODE/denoise_ds1.py" "$CODE" data "ds1_denoised/$t.npz" "$f" "$v" > "logs/ds1_$t.log" 2>&1'
for s in $SEEDS; do
  for f in iir fir median wavelet; do echo "$s ds1_denoised/$f.npz _$f"; done
  for m in dae_seen dae_unseen_em unet_seen unet_unseen_em; do echo "$s ds1_denoised/${m}_$s.npz _$m"; done
done | xargs -P "$JOBS" -L 1 bash -c \
  '"$PY" "$CODE/cnn_beats.py" --data data --seed "$0" --out "$OUT/cnn_denoised_ds1" --protocol v1 --tag "$2" --train-signals "$1" > "logs/train_cnn_ds1$2_$0.log" 2>&1'
echo "trained models in $OUT"
