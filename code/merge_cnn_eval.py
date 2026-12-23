"""Merge run_cnn_eval.py parts into one npz and check the RF predictions against the frozen WP2 outputs.

usage: python merge_cnn_eval.py EVAL_DIR WP2_PERSEG OUT_NPZ CHECK_CSV
"""
import csv
import glob
import os
import sys

import numpy as np

d, wp2, out, check = sys.argv[1:5]
preds = {}
for p in sorted(glob.glob(os.path.join(d, "part*.npz"))):
    z = np.load(p)
    preds.update({k: z[k] for k in z.files})
np.savez_compressed(out, **preds)
print("merged", len(preds), "keys ->", out)

wp2c = np.load(os.path.join(wp2, "classical", "beat_predictions.npz"))
rows = []
for k, v in preds.items():
    clf, nt, snr, m, ds = k.split("|")
    if clf != "rf":
        continue
    ref = wp2c if ds == "none" else np.load(os.path.join(wp2, f"seed{ds}_deep", "beat_predictions.npz"))
    r = ref[f"{nt}|{snr}|{m}"]
    rows.append({"noise": nt, "input_SNR_dB": snr, "method": m, "denoiser_seed": ds, "n_beats": len(v),
                 "n_different": int(np.sum(r != v)), "agreement": float(np.mean(r == v))})
with open(check, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
ag = np.array([r["agreement"] for r in rows])
print(f"RF reproduction vs WP2: {len(rows)} condition-method runs, identical in {int(np.sum(ag == 1))}, "
      f"min agreement {ag.min():.6f}, total differing beats {sum(r['n_different'] for r in rows)}")
