"""WP5: build the INCART test set in the same format as data.py (test.npz + ann_test.npz).

usage: python build_incart.py CODE INCART_DIR MIT_DATA_DIR OUT_DIR

Protocol (WP5_protocol.md, fixed before any INCART result):
  * lead II (closest to MIT-BIH MLII), physical units (mV) from the header;
  * resampled 257 -> 360 Hz with scipy.signal.resample_poly(x, 360, 257) (polyphase, default Kaiser window);
  * annotation positions mapped as round(sample * 360 / 257); symbols unchanged (same MIT codes);
  * non-overlapping 10-s segments with the unchanged data.segment_record(); beats = config.BEAT_SYMBOLS;
  * record id = record number (I01 -> 1 ... I75 -> 75); patient id from the header ('patient N').
The DS1 training split, annotations and the NSTDB noise pools are copied unchanged from the MIT-BIH data dir,
so the random forest is trained exactly as before and the noisy test inputs use the same noise pool.
"""
import json
import os
import re
import shutil
import sys

import numpy as np
from scipy.signal import resample_poly

code, inc, mit, out = sys.argv[1:5]
sys.path.insert(0, code)
import wfdb  # noqa: E402

import config as C  # noqa: E402
import data as D  # noqa: E402

FS_IN = 257
os.makedirs(out, exist_ok=True)
for f in ("train.npz", "ann_train.npz", "noise_train.npz", "noise_test.npz"):
    shutil.copy(os.path.join(mit, f), os.path.join(out, f))
recs = [l.strip() for l in open(os.path.join(inc, "RECORDS")) if l.strip()]
segs, peaks, rid, anns, patient = [], [], [], {}, {}
for r in recs:
    rec = wfdb.rdrecord(os.path.join(inc, r))
    assert rec.fs == FS_IN
    x = rec.p_signal[:, rec.sig_name.index("II")].astype(np.float64)
    x = resample_poly(x, C.FS, FS_IN).astype(np.float32)
    a = wfdb.rdann(os.path.join(inc, r), "atr")
    samp = np.round(np.asarray(a.sample) * C.FS / FS_IN).astype(np.int64)
    sym = np.asarray(a.symbol)
    rnum = int(r[1:])
    anns[rnum] = (samp, sym)
    patient[rnum] = re.search(r"patient\s+(\d+)", " ".join(rec.comments)).group(1)
    s, p = D.segment_record(x, D._beats_only(samp, sym))
    segs += s; peaks += p; rid += [rnum] * len(s)
    print(f"{r}: {len(x)} samples at 360 Hz -> {len(s)} segments, patient {patient[rnum]}", flush=True)
D._save_split(out, "test", segs, peaks, rid)
D._save_ann(out, "test", anns)
with open(os.path.join(out, "incart_patients.json"), "w") as f:
    json.dump({str(k): v for k, v in patient.items()}, f, indent=0)
print("done ->", out)
