"""WP2 variant: set env ONLY=classical (No denoising + 4 filters) or ONLY=deep (the .pt models).
WP1: rerun the frozen pipeline (same code, models, seeds) and SAVE per-segment / per-beat outputs
with record (patient) ids, so that clustered statistics can be computed.

usage: python run_persegment.py CODE_DIR DATA_DIR MODELS_DIR OUT_DIR MAX_SEGMENTS(0=full DS2) [WORKER NWORKERS]
(with workers, merge the _partK files afterwards with merge_parts.py)

Outputs (OUT_DIR):
  segments.csv              seg_idx, dataset_seg_idx, record, patient_cluster
  per_segment_metrics.csv.gz one row per condition x method x segment: signal metrics + R-peak TP/FP/FN
  beat_table.csv.gz         one row per scored beat: beat_idx, seg_idx, record, y_true
  beat_predictions.npz      key 'noise|snr|method' -> predicted class per beat (int8)
Conditions: 16 noisy conditions + 'clean|none' (clean signals through every method = clean check).
"""
import csv
import gzip
import os
import sys

import numpy as np

code, data_dir, models_dir, out, max_seg = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5])
WORKER, NWORK = (int(sys.argv[6]), int(sys.argv[7])) if len(sys.argv) > 7 else (0, 1)
SUF = f"_part{WORKER}" if NWORK > 1 else ""
sys.path.insert(0, code)
import beats as B  # noqa: E402
import config as C  # noqa: E402
import data as D  # noqa: E402
import metrics as M  # noqa: E402
from run_all import denoise_all, load_methods  # noqa: E402

PATIENT = {202: "201_202", 201: "201_202"}   # records 201 and 202 are the same subject

os.makedirs(out, exist_ok=True)
clean, peaks, rec = D.load_split(data_dir, "test")
subset = None
idx_all = np.arange(len(clean))
if max_seg and len(clean) > max_seg:      # identical subset to run_all.py
    subset = np.sort(np.random.default_rng(C.SEED).choice(len(clean), max_seg, replace=False))
    clean, peaks, rec, idx_all = clean[subset], [peaks[i] for i in subset], rec[subset], idx_all[subset]
noise = D.load_noise(data_dir, "test")
clf = B.BeatClassifier(data_dir)
methods = load_methods(models_dir)
_only = os.environ.get("ONLY", "")
if _only == "classical":
    methods = {k: v for k, v in methods.items() if not hasattr(v, "batch")}
elif _only == "deep":
    methods = {k: v for k, v in methods.items() if hasattr(v, "batch")}
print("methods:", list(methods), flush=True)

with open(os.path.join(out, "segments.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["seg_idx", "dataset_seg_idx", "record", "patient_cluster"])
    for i, (j, r) in enumerate(zip(idx_all, rec)):
        w.writerow([i, int(j), int(r), PATIENT.get(int(r), str(int(r)))])

# beat table restricted to the evaluated segments (same mapping as BeatClassifier.score)
t = clf.test_table
if subset is not None:
    pos_of = {s: i for i, s in enumerate(subset)}
    keep = np.array([s in pos_of for s in t["seg"]])
    t = {k: v[keep] for k, v in t.items()}
    t["seg"] = np.array([pos_of[s] for s in t["seg"]])
with gzip.open(os.path.join(out, "beat_table.csv.gz"), "wt", newline="") as f:
    w = csv.writer(f)
    w.writerow(["beat_idx", "seg_idx", "record", "y_true"])
    for b, (s, y) in enumerate(zip(t["seg"], t["y"])):
        w.writerow([b, int(s), int(rec[s]), B.CLASSES[y]])

preds = {}
fields = ["noise", "input_SNR_dB", "method", "seg_idx", "SNR_imp_dB", "RMSE", "PRD_%", "CosSim", "MAD",
          "TP", "FP", "FN"]
fo = gzip.open(os.path.join(out, f"per_segment_metrics{SUF}.csv.gz"), "wt", newline="")
w = csv.writer(fo)
w.writerow(fields)
conds = [("clean", "none")] + [(nt, s) for nt in C.TEST_NOISE_TYPES for s in C.TEST_SNRS_DB]
for nt, snr in conds[WORKER::NWORK]:
    noisy = clean.copy() if nt == "clean" else D.add_noise(clean, noise, nt, snr, np.random.default_rng(C.SEED + snr))
    for name, fn in methods.items():
        den = denoise_all(fn, noisy)
        for i, (x, y, d, pk) in enumerate(zip(clean, noisy, den, peaks)):
            if nt == "clean":   # SNR_imp undefined for clean input; store output-vs-clean SNR instead in SNR_imp_dB
                sm = M.signal_metrics(x, y, d)
                sm["SNR_imp_dB"] = float(M.snr_db(x, d)) if fn is not None else float("inf")
            else:
                sm = M.signal_metrics(x, y, d)
            tp, fp, fn_ = M.match_peaks(pk, M.detect_rpeaks(d))
            w.writerow([nt, snr, name, i, sm["SNR_imp_dB"], sm["RMSE"], sm["PRD_%"], sm["CosSim"], sm["MAD"], tp, fp, fn_])
        preds[f"{nt}|{snr}|{name}"] = clf.rf.predict(B.features(den, t)).astype(np.int8)
        print(nt, snr, name, flush=True)
fo.close()
np.savez_compressed(os.path.join(out, f"beat_predictions{SUF}.npz"), **preds)
print("done", out)
