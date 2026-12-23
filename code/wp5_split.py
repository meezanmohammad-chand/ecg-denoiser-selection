"""WP5: turn the per-condition eval outputs into the frozen WP2/WP3 folder formats so the frozen statistics
scripts run unchanged.
usage: python wp5_split.py DATA EVAL_DIR OUT
OUT/per_segment/classical/, OUT/per_segment/seed<S>_deep/  (segments.csv, beat_table.csv.gz,
    per_segment_metrics.csv.gz, beat_predictions.npz with RF keys 'noise|snr|method')
OUT/predictions/cnn_preds_fullDS2.npz      ('cnnv1_<c>|...' and 'rf|...' keys, as WP3)
OUT/predictions/matched_preds_fullDS2.npz  ('cnnmatched_<c>|...')
"""
import csv, glob, gzip, json, os, sys
import numpy as np
data, ev, out = sys.argv[1:4]
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
import beats as B, data as D
SEEDS = [2027, 2028, 2029, 2030, 2031]
dirs = ["classical"] + [f"seed{s}_deep" for s in SEEDS]
dsof = {"none": "classical", **{str(s): f"seed{s}_deep" for s in SEEDS}}
pat = json.load(open(os.path.join(data, "incart_patients.json")))
_, _, rec = D.load_split(data, "test")
t = B.beat_table(data, "test")
for d in dirs:
    p = os.path.join(out, "per_segment", d); os.makedirs(p, exist_ok=True)
    with open(os.path.join(p, "segments.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["seg_idx", "dataset_seg_idx", "record", "patient_cluster"])
        for i, r in enumerate(rec):
            w.writerow([i, i, int(r), "P" + pat[str(int(r))].zfill(2)])
    with gzip.open(os.path.join(p, "beat_table.csv.gz"), "wt", newline="") as f:
        w = csv.writer(f); w.writerow(["beat_idx", "seg_idx", "record", "y_true"])
        for b, (s, y) in enumerate(zip(t["seg"], t["y"])):
            w.writerow([b, int(s), int(rec[s]), B.CLASSES[y]])
conds = ["clean_none"] + [f"{n}_{s}" for n in ("bw", "ma", "em", "bw+ma+em") for s in (-6, 0, 6, 12)]
fos = {d: gzip.open(os.path.join(out, "per_segment", d, "per_segment_metrics.csv.gz"), "wt", newline="") for d in dirs}
ws = {d: csv.writer(f) for d, f in fos.items()}
for w in ws.values():
    w.writerow(["noise", "input_SNR_dB", "method", "seg_idx", "SNR_imp_dB", "RMSE", "PRD_%", "CosSim", "MAD", "TP", "FP", "FN"])
rfp = {d: {} for d in dirs}; cnn, mat = {}, {}
def parts(c, ext):   # a condition is one file, or was split over method parts (_p0, _p1, ...)
    one = os.path.join(ev, f"cond_{c}.{ext}")
    return [one] if os.path.exists(one) else sorted(glob.glob(os.path.join(ev, f"cond_{c}_p*.{ext}")))
for c in conds:
    zs = {}
    for fn in parts(c, "csv.gz"):
        with gzip.open(fn, "rt") as f:
            r = csv.reader(f); next(r)
            for row in r:
                ws[dsof[row[0]]].writerow(row[1:])
    for fn in parts(c, "npz"):
        z = np.load(fn); zs.update({k: z[k] for k in z.files})
    assert len(zs) == 25 + 125 + 45, (c, len(zs))   # RF 25 runs, CNN v1 5 x 25, matched 5 x 5 + 20
    for k in zs:
        clf, nt, snr, m, ds = k.split("|")
        if clf == "rf":
            rfp[dsof[ds]][f"{nt}|{snr}|{m}"] = zs[k]; cnn[k] = zs[k]
        elif clf.startswith("cnnv1_"):
            cnn[k] = zs[k]
        else:
            mat[k] = zs[k]
for f in fos.values():
    f.close()
for d in dirs:
    np.savez_compressed(os.path.join(out, "per_segment", d, "beat_predictions.npz"), **rfp[d])
os.makedirs(os.path.join(out, "predictions"), exist_ok=True)
np.savez_compressed(os.path.join(out, "predictions", "cnn_preds_fullDS2.npz"), **cnn)
np.savez_compressed(os.path.join(out, "predictions", "matched_preds_fullDS2.npz"), **mat)
print("split ->", out, {d: len(v) for d, v in rfp.items()}, len(cnn), len(mat))
