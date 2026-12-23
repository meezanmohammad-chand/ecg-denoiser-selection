"""WP2: combine the classical per-segment outputs (run once) with one seed's deep outputs into one
folder that wp1_stats.py can read. usage: python merge_seed.py CLASSICAL_DIR DEEP_DIR OUT_DIR"""
import gzip, os, shutil, sys
import numpy as np
cdir, ddir, out = sys.argv[1:4]
os.makedirs(out, exist_ok=True)
for f in ("segments.csv", "beat_table.csv.gz"):
    a, b = open(os.path.join(cdir, f), "rb").read(), open(os.path.join(ddir, f), "rb").read()
    if f.endswith(".csv"):
        assert a == b, f"{f} differs"
    shutil.copy(os.path.join(cdir, f), os.path.join(out, f))
with gzip.open(os.path.join(out, "per_segment_metrics.csv.gz"), "wt") as fo:
    for k, d in enumerate((cdir, ddir)):
        with gzip.open(os.path.join(d, "per_segment_metrics.csv.gz"), "rt") as fi:
            lines = fi.readlines()
        fo.writelines(lines if k == 0 else lines[1:])
p = {}
for d in (cdir, ddir):
    z = np.load(os.path.join(d, "beat_predictions.npz"))
    p.update({k: z[k] for k in z.files})
np.savez_compressed(os.path.join(out, "beat_predictions.npz"), **p)
print("merged ->", out, len(p), "keys")
