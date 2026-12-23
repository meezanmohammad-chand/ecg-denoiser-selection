"""WP4 step 1: build window-level (10-s segment) scores from the FROZEN WP2/WP3 outputs (read-only).

usage: python wp4_load.py WP2_PERSEG CNN_PREDS.npz MATCHED_PREDS.npz OUT_CACHE.npz

Per condition (16 noisy + clean) and method (No denoising, 4 classical, 4 deep):
  snr, prd   : (n_runs_den, n_seg)   SNR improvement (dB) and PRD (%) per window, one row per denoiser seed
  rpf1       : (n_runs_den, n_seg)   window R-peak F1 = 2TP/(2TP+FP+FN) (1 if the window has no beats and no detections)
  rp_cl      : (n_runs_den, n_cl, 3) R-peak TP/FP/FN summed per patient cluster (condition-level scores)
  for each classifier (rf, cnn = clean-trained CNN v1, matched = CNN trained on denoised DS1):
    acc  : (n_runs, n_seg) window beat accuracy;  verr : (n_runs, n_seg) window V-beat errors (missed V + false V)
    conf : (n_runs, n_cl, 16) confusion matrix per patient cluster; plus run indices (CNN seed, denoiser seed)
Deep runs: rf = 5 denoiser seeds; cnn = 5 CNN seeds x 5 denoiser seeds; matched = 5 paired seeds.
"""
import csv
import gzip
import os
import pickle
import sys

import numpy as np

perseg, cnn_path, matched_path, out = sys.argv[1:5]
CLASSES = ["N", "S", "V", "F"]
DS = [2027, 2028, 2029, 2030, 2031]
CS = [2027, 2028, 2029, 2030, 2031]

cdir = os.path.join(perseg, "classical")
seg_cluster = {}
with open(os.path.join(cdir, "segments.csv")) as f:
    for r in csv.DictReader(f):
        seg_cluster[int(r["seg_idx"])] = r["patient_cluster"]
n_seg = len(seg_cluster)
clusters = sorted(set(seg_cluster.values()))
n_cl = len(clusters)
seg_cl = np.array([clusters.index(seg_cluster[s]) for s in range(n_seg)])
bt_seg, bt_y = [], []
with gzip.open(os.path.join(cdir, "beat_table.csv.gz"), "rt") as f:
    for r in csv.DictReader(f):
        bt_seg.append(int(r["seg_idx"]))
        bt_y.append(CLASSES.index(r["y_true"]))
bt_seg, bt_y = np.array(bt_seg), np.array(bt_y)
beat_cl = seg_cl[bt_seg]
n_beats_seg = np.bincount(bt_seg, minlength=n_seg)
n_v_seg = np.bincount(bt_seg[bt_y == 2], minlength=n_seg)
print(f"{n_seg} windows, {n_cl} clusters, {len(bt_y)} beats, windows without scored beats: {(n_beats_seg == 0).sum()}")


def load_metrics(d):
    out = {}
    with gzip.open(os.path.join(d, "per_segment_metrics.csv.gz"), "rt") as f:
        rdr = csv.reader(f)
        ix = {h: i for i, h in enumerate(next(rdr))}
        for r in rdr:
            k = (r[ix["noise"]], r[ix["input_SNR_dB"]], r[ix["method"]])
            e = out.setdefault(k, {"snr": np.zeros(n_seg), "prd": np.zeros(n_seg), "rp": np.zeros((n_seg, 3))})
            s = int(r[ix["seg_idx"]])
            e["snr"][s] = float(r[ix["SNR_imp_dB"]])
            e["prd"][s] = float(r[ix["PRD_%"]])
            e["rp"][s] = [int(r[ix["TP"]]), int(r[ix["FP"]]), int(r[ix["FN"]])]
    return out


classical = load_metrics(cdir)
seeds_data = {s: load_metrics(os.path.join(perseg, f"seed{s}_deep")) for s in DS}
CLASSICAL = [m for m in dict.fromkeys(k[2] for k in classical) if m != "No denoising"]
DEEP = list(dict.fromkeys(k[2] for k in seeds_data[DS[0]]))
METHODS = CLASSICAL + DEEP
CONDS = [("clean", "none")] + [(nt, s) for nt in ["bw", "ma", "em", "bw+ma+em"] for s in ["-6", "0", "6", "12"]]


def win_f1(rp):
    tp, fp, fn = rp[..., 0], rp[..., 1], rp[..., 2]
    d = 2 * tp + fp + fn
    return np.where(d > 0, 2 * tp / np.maximum(d, 1), 1.0)


def beat_scores(pred):
    pred = pred.astype(int)
    correct = np.bincount(bt_seg, weights=(pred == bt_y).astype(float), minlength=n_seg)
    acc = np.where(n_beats_seg > 0, correct / np.maximum(n_beats_seg, 1), np.nan)
    verr = np.bincount(bt_seg, weights=((bt_y == 2) & (pred != 2)) | ((bt_y != 2) & (pred == 2)), minlength=n_seg)
    conf = np.zeros((n_cl, 16))
    np.add.at(conf, (beat_cl, bt_y * 4 + pred), 1)
    return acc, verr, conf


RF = {"none": np.load(os.path.join(cdir, "beat_predictions.npz"))}
for s in DS:
    RF[str(s)] = np.load(os.path.join(perseg, f"seed{s}_deep", "beat_predictions.npz"))
CNN = np.load(cnn_path)
MAT = np.load(matched_path)

D = {}
for nt, snr in CONDS:
    for m in ["No denoising"] + METHODS:
        deep = m in DEEP
        es = [seeds_data[s][(nt, snr, m)] for s in DS] if deep else [classical[(nt, snr, m)]]
        e = {"snr": np.stack([x["snr"] for x in es]), "prd": np.stack([x["prd"] for x in es]),
             "rpf1": np.stack([win_f1(x["rp"]) for x in es])}
        rpcl = []
        for x in es:
            c = np.zeros((n_cl, 3))
            np.add.at(c, seg_cl, x["rp"])
            rpcl.append(c)
        e["rp_cl"] = np.stack(rpcl)
        e["rp_runs"] = [(None, si) for si in range(len(DS))] if deep else [(None, None)]
        clf_runs = {
            "rf": [(RF[str(s)][f"{nt}|{snr}|{m}"], None, si) for si, s in enumerate(DS)] if deep
            else [(RF["none"][f"{nt}|{snr}|{m}"], None, None)],
            "cnn": [(CNN[f"cnnv1_{c}|{nt}|{snr}|{m}|{s}"], ci, si) for ci, c in enumerate(CS) for si, s in enumerate(DS)]
            if deep else [(CNN[f"cnnv1_{c}|{nt}|{snr}|{m}|none"], ci, None) for ci, c in enumerate(CS)],
            "matched": [(MAT[f"cnnmatched_{c}|{nt}|{snr}|{m}|{c}"], ci, None) for ci, c in enumerate(CS)] if deep
            else [(MAT[f"cnnmatched_{c}|{nt}|{snr}|{m}|none"], ci, None) for ci, c in enumerate(CS)],
        }
        for clf, rr in clf_runs.items():
            sc = [beat_scores(p) for p, _, _ in rr]
            e[f"{clf}_acc"] = np.stack([x[0] for x in sc])
            e[f"{clf}_verr"] = np.stack([x[1] for x in sc])
            e[f"{clf}_conf"] = np.stack([x[2] for x in sc])
            e[f"{clf}_runs"] = [(ci, si) for _, ci, si in rr]
        D[(nt, snr, m)] = e
    print(nt, snr, flush=True)

# matched 'No denoising' must equal the clean-trained CNN v1 (WP3 design) -- check
for nt, snr in CONDS:
    a_, b_ = D[(nt, snr, "No denoising")]["matched_conf"], D[(nt, snr, "No denoising")]["cnn_conf"]
    assert np.array_equal(a_, b_), (nt, snr)
print("check: matched 'No denoising' == clean-trained CNN v1 in all 17 conditions")

meta = dict(n_seg=n_seg, n_cl=n_cl, clusters=clusters, seg_cl=seg_cl, n_beats_seg=n_beats_seg, n_v_seg=n_v_seg,
            CLASSICAL=CLASSICAL, DEEP=DEEP, METHODS=METHODS, CONDS=CONDS, DS=DS, CS=CS)
with open(out, "wb") as f:
    pickle.dump({"meta": meta, "D": D}, f, protocol=pickle.HIGHEST_PROTOCOL)
print("saved", out)
