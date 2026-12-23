"""1D-CNN heartbeat classifier (AAMI N, S, V, F), the second downstream classifier.

Same protocol as the random forest in beats.py (the "drop-in" protocol):
  * trained ONCE on CLEAN DS1 beats, never retrained per noise condition;
  * test beats are cut from each denoised DS2 segment at the annotated R positions;
  * the RR features come from the annotations, so they are identical for every denoiser.
Differences from the RF: the beat window is used at the full 360 Hz rate (no downsampling) and the
waveform is learned by convolutions instead of being fed as raw samples to trees.

Training (per seed):
  * patient-wise validation split inside DS1 (VAL_RECORDS below, whole records held out) used only
    for early stopping on validation macro-F1, so no beat of a validation patient is seen in training;
  * class-weighted cross-entropy, weights = n / (4 * n_class) on the training part (as RF 'balanced');
  * protocol v1 (primary): Adam 1e-3, weight decay 1e-4, cosine-annealed lr, 30 epochs, batch 256,
    checkpoint = epoch with the best validation macro-F1;
  * protocol v0 (first schedule, kept as a sensitivity analysis): constant lr, early stopping patience 8, <= 40 epochs.

usage:  python cnn_beats.py --data data --seed 2028 --out cnn_models
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score

import beats as B
import config as C
import data as D

PRE, POST = B.PRE, B.POST            # same 0.25 s / 0.40 s window as the RF (234 samples at 360 Hz)
# Validation patients (DS1 records held out for early stopping). Chosen once, before any test-set
# result, so that the validation part holds every class while the training part keeps most S and F beats
# (record 208, which holds most DS1 F beats, stays in training).
VAL_RECORDS = [106, 118, 205, 223]


def windows(signals, table):
    w = np.stack([signals[s, p - PRE:p + POST] for s, p in zip(table["seg"], table["pos"])]).astype(np.float32)
    w = (w - w.mean(1, keepdims=True)) / (w.std(1, keepdims=True) + 1e-6)
    rr = table["rr"]
    r = np.hstack([rr[:, :2], (rr[:, 0] / (rr[:, 2] + 1e-6))[:, None]]).astype(np.float32)
    return w, r


class BeatCNN(nn.Module):
    """3 conv blocks -> global average pooling -> concat 3 RR features -> 2 dense layers (about 60 k parameters)."""

    def __init__(self, n_rr=3, n_cls=4):
        super().__init__()

        def blk(a, b, k):
            return nn.Sequential(nn.Conv1d(a, b, k, padding=k // 2), nn.BatchNorm1d(b), nn.ReLU(),
                                 nn.Conv1d(b, b, k, padding=k // 2), nn.BatchNorm1d(b), nn.ReLU(), nn.MaxPool1d(2))
        self.conv = nn.Sequential(blk(1, 16, 7), blk(16, 32, 5), blk(32, 64, 3))
        self.head = nn.Sequential(nn.Linear(64 + n_rr, 64), nn.ReLU(), nn.Dropout(0.3), nn.Linear(64, n_cls))

    def forward(self, w, r):
        h = self.conv(w[:, None]).mean(-1)
        return self.head(torch.cat([h, r], 1))


class CNNClassifier:
    """Load a trained CNN; predict(w, r) -> class index per beat."""

    def __init__(self, path):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        self.model = BeatCNN()
        self.model.load_state_dict(ck["state"])
        self.model.eval()
        self.rr_mu, self.rr_sd = ck["rr_mu"], ck["rr_sd"]
        self.seed = ck["seed"]
        self.tag = ck.get("tag", "")

    @torch.no_grad()
    def predict(self, w, r, bs=512):
        r = (r - self.rr_mu) / self.rr_sd
        out = []
        for i in range(0, len(w), bs):
            out.append(self.model(torch.from_numpy(w[i:i + bs]), torch.from_numpy(r[i:i + bs])).argmax(1).numpy())
        return np.concatenate(out).astype(np.int8)


def train(data_dir, seed, out, epochs=40, patience=8, bs=256, protocol="v1", signals=None, tag=""):
    """protocol v0: constant lr 1e-3, early stopping (patience 8) on val macro-F1, at most 40 epochs.
    protocol v1 (primary, adopted because the v0 DS1 validation curves were unstable from epoch to epoch):
    30 epochs, cosine-annealed lr 1e-3 -> 0, weight decay 1e-4, checkpoint = best val macro-F1 over epochs."""
    if protocol == "v1":
        epochs, patience = 30, 10 ** 9
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    clean, _, rec = D.load_split(data_dir, "train")
    if signals is not None:      # "matched": DS1 passed through a denoiser before training
        assert signals.shape == clean.shape
        clean = signals.astype(np.float32)
    t = B.beat_table(data_dir, "train")
    w, r = windows(clean, t)
    y = t["y"]
    beat_rec = rec[t["seg"]]
    va = np.isin(beat_rec, VAL_RECORDS)
    tr = ~va
    rr_mu, rr_sd = r[tr].mean(0), r[tr].std(0) + 1e-6
    rn = (r - rr_mu) / rr_sd
    counts = np.bincount(y[tr], minlength=4)
    cw = torch.tensor(tr.sum() / (4 * np.maximum(counts, 1)), dtype=torch.float32)
    print(f"seed {seed}: train beats {dict(zip(B.CLASSES, counts.tolist()))}, "
          f"val beats {dict(zip(B.CLASSES, np.bincount(y[va], minlength=4).tolist()))}, class weights {cw.numpy().round(2).tolist()}",
          flush=True)
    model = BeatCNN()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4 if protocol == "v1" else 0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs) if protocol == "v1" else None
    lossf = nn.CrossEntropyLoss(weight=cw)
    Wtr, Rtr, Ytr = torch.from_numpy(w[tr]), torch.from_numpy(rn[tr]), torch.from_numpy(y[tr]).long()
    Wva, Rva, Yva = torch.from_numpy(w[va]), torch.from_numpy(rn[va]), y[va]
    present = sorted(set(Yva.tolist()))
    best, best_ep, log = -1.0, -1, []
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, f"cnn_seed{seed}{tag}.pt")
    for ep in range(epochs):
        t0 = time.time()
        model.train()
        perm = torch.from_numpy(rng.permutation(len(Ytr)))
        tot = 0.0
        for i in range(0, len(perm), bs):
            j = perm[i:i + bs]
            opt.zero_grad()
            loss = lossf(model(Wtr[j], Rtr[j]), Ytr[j])
            loss.backward()
            opt.step()
            tot += float(loss) * len(j)
        if sched is not None:
            sched.step()
        model.eval()
        with torch.no_grad():
            pv = torch.cat([model(Wva[i:i + 4096], Rva[i:i + 4096]).argmax(1) for i in range(0, len(Yva), 4096)]).numpy()
        mf1 = float(f1_score(Yva, pv, labels=present, average="macro"))
        vf1 = float(f1_score(Yva, pv, labels=[2], average="macro"))
        log.append({"epoch": ep + 1, "train_loss": tot / len(perm), "val_macroF1": mf1, "val_VF1": vf1})
        print(f"epoch {ep + 1:2d} loss {tot / len(perm):.4f} val macro-F1 {mf1:.4f} V-F1 {vf1:.4f} ({time.time() - t0:.0f} s)", flush=True)
        if mf1 > best:
            best, best_ep = mf1, ep + 1
            torch.save({"state": model.state_dict(), "rr_mu": rr_mu, "rr_sd": rr_sd, "seed": seed, "epoch": ep + 1,
                        "val_macroF1": mf1, "val_records": VAL_RECORDS, "protocol": protocol, "tag": tag}, path)
        elif ep + 1 - best_ep >= patience:
            print(f"early stop at epoch {ep + 1}", flush=True)
            break
    with open(os.path.join(out, f"cnn_seed{seed}{tag}_log.json"), "w") as f:
        json.dump({"seed": seed, "protocol": protocol, "tag": tag, "best_epoch": best_ep, "best_val_macroF1": best, "val_records": VAL_RECORDS,
                   "class_weights": cw.tolist(), "epochs": log}, f, indent=1)
    print(f"best epoch {best_ep}, val macro-F1 {best:.4f} -> {path}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--seed", type=int, default=C.SEED)
    ap.add_argument("--out", default="cnn_models")
    ap.add_argument("--protocol", choices=["v0", "v1"], default="v1")
    ap.add_argument("--train-signals", default=None, help="npz with key 'den' = DS1 passed through a denoiser (matched)")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    sig = np.load(a.train_signals)["den"] if a.train_signals else None
    train(a.data, a.seed, a.out, protocol=a.protocol, signals=sig, tag=a.tag)
