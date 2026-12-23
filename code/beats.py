"""Downstream task 2: heartbeat classification (AAMI classes N, S, V, F), inter-patient.

A Random Forest is trained once on CLEAN DS1 beats. At test time, beats are cut from each
denoised DS2 segment at the cardiologist-annotated R positions, so the score reflects only how
well the denoiser kept the beat morphology (the RR-interval features come from annotations and
are identical for every method).
"""
import os

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score, f1_score

import config as C
import data as D

AAMI = {"N": "N", "L": "N", "R": "N", "e": "N", "j": "N",
        "A": "S", "a": "S", "J": "S", "S": "S",
        "V": "V", "E": "V", "F": "F"}
CLASSES = ["N", "S", "V", "F"]
PRE, POST = int(0.25 * C.FS), int(0.40 * C.FS)   # beat window around the R peak
STEP = 3                                         # downsample window to 120 Hz


def _record_annotations(folder, split):
    """Full-record annotations (sample, symbol) per record id. Uses ann_<split>.npz if data.py
    saved it, otherwise reads them from PhysioNet with wfdb."""
    path = os.path.join(folder, f"ann_{split}.npz")
    if os.path.exists(path):
        d = np.load(path, allow_pickle=True)
        return {int(r): (s, y) for r, s, y in zip(d["record"], d["sample"], d["symbol"])}
    import wfdb
    _, _, rec = D.load_split(folder, split)
    out = {}
    for r in sorted(set(int(x) for x in rec)):
        a = wfdb.rdann(str(r), "atr", pn_dir="mitdb")
        out[r] = (np.asarray(a.sample), np.asarray(a.symbol))
    D._save_ann(folder, split, out)
    return out


def beat_table(folder, split):
    """One row per usable beat: segment index, position in segment, class, RR features (s)."""
    _, _, rec = D.load_split(folder, split)
    ann = _record_annotations(folder, split)
    seg_of = {}
    for i, r in enumerate(rec):
        seg_of.setdefault(int(r), []).append(i)
    rows = []
    for r, segs in seg_of.items():
        samp, sym = ann[r]
        isbeat = np.array([s in C.BEAT_SYMBOLS for s in sym])
        samp, sym = samp[isbeat], sym[isbeat]
        rr = np.diff(samp) / C.FS
        for k in range(1, len(samp) - 1):
            if sym[k] not in AAMI:
                continue
            seg_no, pos = divmod(int(samp[k]), C.SEG_LEN)
            if seg_no >= len(segs) or pos < PRE or pos + POST > C.SEG_LEN:
                continue
            local = rr[max(0, k - 10):k].mean()
            rows.append((segs[seg_no], pos, CLASSES.index(AAMI[sym[k]]), rr[k - 1], rr[k], local))
    t = np.array(rows, dtype=float)
    return {"seg": t[:, 0].astype(int), "pos": t[:, 1].astype(int), "y": t[:, 2].astype(int),
            "rr": t[:, 3:6]}


def features(signals, table):
    """Per-beat z-scored waveform window (downsampled) + RR pre, RR post, RR pre / local mean."""
    w = np.stack([signals[s, p - PRE:p + POST:STEP] for s, p in zip(table["seg"], table["pos"])])
    w = (w - w.mean(1, keepdims=True)) / (w.std(1, keepdims=True) + 1e-6)
    rr = table["rr"]
    return np.hstack([w, rr[:, :2], (rr[:, 0] / (rr[:, 2] + 1e-6))[:, None]])


class BeatClassifier:
    def __init__(self, folder):
        clean, _, _ = D.load_split(folder, "train")
        self.train_table = beat_table(folder, "train")
        self.test_table = beat_table(folder, "test")
        self.rf = RandomForestClassifier(n_estimators=200, class_weight="balanced_subsample",
                                         min_samples_leaf=2, n_jobs=-1, random_state=C.SEED)
        self.rf.fit(features(clean, self.train_table), self.train_table["y"])
        counts = np.bincount(self.test_table["y"], minlength=4)
        print("test beats per class", dict(zip(CLASSES, counts.tolist())))

    def score(self, signals, seg_subset=None, detail=False):
        t = self.test_table
        if seg_subset is not None:            # map to a subsample of segments
            pos_of = {s: i for i, s in enumerate(seg_subset)}
            keep = np.array([s in pos_of for s in t["seg"]])
            t = {k: v[keep] for k, v in t.items()}
            t["seg"] = np.array([pos_of[s] for s in t["seg"]])
        pred = self.rf.predict(features(signals, t))
        present = sorted(set(t["y"]))
        out = {"Beat_macroF1": float(f1_score(t["y"], pred, labels=present, average="macro")),
               "Beat_balAcc": float(balanced_accuracy_score(t["y"], pred))}
        if detail:   # per-segment 4x4 confusion counts, for the segment bootstrap
            n_seg = len(signals)
            conf = np.zeros((n_seg, 16))
            np.add.at(conf, (t["seg"], t["y"] * 4 + pred), 1)
            return out, conf
        return out
