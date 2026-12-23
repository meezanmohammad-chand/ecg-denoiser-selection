"""Refit the random forest on clean DS1 and save it, after checking that its predictions on clean MIT-BIH DS2 are
identical to stored ones.

usage: python fit_rf.py CODE DATA_MITBIH BEAT_PREDICTIONS.npz OUT.pkl
BEAT_PREDICTIONS.npz: beat_predictions.npz of the conventional-filter evaluation (key 'clean|none|No denoising').
"""
import pickle
import sys

import numpy as np

code, data, stored, out = sys.argv[1:5]
sys.path.insert(0, code)
import beats as B  # noqa: E402
import data as D  # noqa: E402

clf = B.BeatClassifier(data)
clean, _, _ = D.load_split(data, "test")
pred = clf.rf.predict(B.features(clean, clf.test_table)).astype(np.int8)
ref = np.load(stored)["clean|none|No denoising"]
if not np.array_equal(pred, ref):
    sys.exit(f"random forest differs from the stored predictions in {int((pred != ref).sum())} of {len(ref)} beats")
with open(out, "wb") as f:
    pickle.dump(clf.rf, f)
print(f"random forest reproduces all {len(ref)} stored predictions -> {out}")
