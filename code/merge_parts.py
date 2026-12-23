"""Merge per_segment_metrics_partK.csv.gz and beat_predictions_partK.npz into single files."""
import glob, gzip, os, sys
import numpy as np
d = sys.argv[1]
parts = sorted(glob.glob(os.path.join(d, "per_segment_metrics_part*.csv.gz")))
with gzip.open(os.path.join(d, "per_segment_metrics.csv.gz"), "wt") as fo:
    for k, p in enumerate(parts):
        with gzip.open(p, "rt") as fi:
            lines = fi.readlines()
        fo.writelines(lines if k == 0 else lines[1:])
preds = {}
for p in sorted(glob.glob(os.path.join(d, "beat_predictions_part*.npz"))):
    z = np.load(p)
    preds.update({k: z[k] for k in z.files})
np.savez_compressed(os.path.join(d, "beat_predictions.npz"), **preds)
for p in parts + sorted(glob.glob(os.path.join(d, "beat_predictions_part*.npz"))):
    os.remove(p)
print("merged", len(parts), "parts,", len(preds), "condition-method keys")
