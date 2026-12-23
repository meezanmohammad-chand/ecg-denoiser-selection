"""WP3 protocol checks for the CNN classifiers. Writes a plain-text report.
usage: python verify_protocol.py CODE DATA CNN_DIRS(comma) REPRO_PT REFERENCE_PT OUT_TXT"""
import glob
import json
import os
import sys

import numpy as np

code, data, dirs, repro, ref, out = sys.argv[1:7]
sys.path.insert(0, code)
import torch  # noqa: E402
import beats as B  # noqa: E402
import cnn_beats as CB  # noqa: E402
import config as C  # noqa: E402
import data as D  # noqa: E402

L, ok_all = [], True


def check(name, ok, detail=""):
    global ok_all
    ok_all &= bool(ok)
    L.append(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f": {detail}" if detail else ""))


_, _, rec_tr = D.load_split(data, "train")
_, _, rec_te = D.load_split(data, "test")
tr, te, va = set(map(int, rec_tr)), set(map(int, rec_te)), set(CB.VAL_RECORDS)
check("DS1 and DS2 share no record", not (tr & te), f"DS1 {len(tr)} records, DS2 {len(te)} records")
check("DS1/DS2 match the de Chazal split in config.py", tr == set(C.DS1_TRAIN) and te == set(C.DS2_TEST))
check("validation records are DS1 records", va <= tr, str(sorted(va)))
check("no validation record in DS2", not (va & te))
L.append("[NOTE] records 201 (DS1) and 202 (DS2) are the same patient (WP1 audit); test statistics merge them into one "
         "cluster, and 201 is not a validation record. This is a property of the standard split, kept for comparability.")
t = B.beat_table(data, "train")
br = rec_tr[t["seg"]]
vmask = np.isin(br, list(va))
check("beat-level split is by whole record (no record on both sides)", not (set(br[vmask]) & set(br[~vmask])))
counts = np.bincount(t["y"][~vmask], minlength=4)
cw = (~vmask).sum() / (4 * counts)
L.append(f"[INFO] training beats N/S/V/F = {counts.tolist()}, validation = {np.bincount(t['y'][vmask], minlength=4).tolist()}")

for d in dirs.split(","):
    for lp in sorted(glob.glob(os.path.join(d, "cnn_seed*_log.json"))):
        j = json.load(open(lp))
        tag = os.path.basename(lp)
        vals = [e["val_macroF1"] for e in j["epochs"]]
        best_ep = int(np.argmax(vals)) + 1      # first epoch with the maximum (strict > in training)
        ck = torch.load(lp.replace("_log.json", ".pt"), map_location="cpu", weights_only=False)
        check(f"{d}/{tag}: class weights = n/(4 n_c)", np.allclose(j["class_weights"], cw, rtol=1e-5))
        check(f"{d}/{tag}: checkpoint = best validation macro-F1 epoch", best_ep == j["best_epoch"] == ck["epoch"],
              f"epoch {j['best_epoch']} of {len(vals)}, val macro-F1 {j['best_val_macroF1']:.4f}")
        check(f"{d}/{tag}: validation records stored in checkpoint", list(ck["val_records"]) == CB.VAL_RECORDS)

a, b = torch.load(repro, map_location="cpu", weights_only=False), torch.load(ref, map_location="cpu", weights_only=False)
same = all(torch.equal(a["state"][k], b["state"][k]) for k in b["state"])
check("reproducibility: re-running v1 seed 2027 gives bit-identical weights", same,
      f"selected epoch {a['epoch']} vs {b['epoch']}, val macro-F1 {a['val_macroF1']:.6f} vs {b['val_macroF1']:.6f}")
clean, _, _ = D.load_split(data, "test")
tt = B.beat_table(data, "test")
w, r = CB.windows(clean, tt)
pa, pb = CB.CNNClassifier(repro).predict(w, r), CB.CNNClassifier(ref).predict(w, r)
check("reproducibility: identical predictions on clean DS2", np.array_equal(pa, pb), f"{int((pa != pb).sum())} of {len(pa)} beats differ")
L.append("ALL CHECKS PASSED" if ok_all else "SOME CHECKS FAILED")
open(out, "w").write("\n".join(L) + "\n")
print("\n".join(L))
