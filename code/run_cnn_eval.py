"""WP3: classify the beats of every WP2 denoiser output with the 1D-CNN classifiers (and the WP2 random
forest, as a reproduction check). Signal metrics and R-peak results do not depend on the classifier, so
they are taken unchanged from WP2; only beat predictions are produced here.

usage: python run_cnn_eval.py CODE DATA WP2_MODELS_ROOT OUT WORKER NWORKERS --seeds 2027 ... --cnn v1=DIR v0=DIR

The noisy test signals are generated exactly as in run_persegment_wp2.py (same noise pool, same
rng = default_rng(SEED + snr) per condition), so every denoiser sees the same input as in WP2.
Writes OUT/part<WORKER>.npz with keys 'clf|noise|snr|method|denoiser_seed' -> predicted class per beat
(clf = 'cnn<protocol>_<seed>' or 'rf'; denoiser_seed = 'none' for classical methods / no denoising).
"""
import argparse
import glob
import os
import sys
import time

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("code"); ap.add_argument("data"); ap.add_argument("models"); ap.add_argument("out")
ap.add_argument("worker", type=int); ap.add_argument("nworkers", type=int)
ap.add_argument("--seeds", nargs="+", type=int, required=True)
ap.add_argument("--cnn", nargs="+", required=True, help="TAG=DIR, e.g. v1=cnn_models_v1 v0=cnn_models_v0")
a = ap.parse_args()
sys.path.insert(0, a.code)
import torch  # noqa: E402
torch.set_num_threads(1)
import beats as B  # noqa: E402
import cnn_beats as CB  # noqa: E402
import config as C  # noqa: E402
import data as D  # noqa: E402
import deep  # noqa: E402
import filters as F  # noqa: E402
from run_all import denoise_all  # noqa: E402

os.makedirs(a.out, exist_ok=True)
clean, _, _ = D.load_split(a.data, "test")
noise = D.load_noise(a.data, "test")
rf = B.BeatClassifier(a.data)
t = rf.test_table
cnns = {}
for spec in a.cnn:
    tag, d = spec.split("=", 1)
    for p in sorted(glob.glob(os.path.join(d, "cnn_seed*.pt"))):
        c = CB.CNNClassifier(p)
        cnns[f"cnn{tag}_{c.seed}"] = c
print("classifiers:", list(cnns), "+ rf", flush=True)

methods = [("none", "No denoising", None)] + [("none", k, v) for k, v in F.available_filters().items()]
for s in a.seeds:
    for p in sorted(glob.glob(os.path.join(a.models, f"seed{s}", "*.pt"))):
        dd = deep.DeepDenoiser(p)
        methods.append((str(s), dd.name, dd))

conds = [("clean", "none")] + [(nt, s) for nt in C.TEST_NOISE_TYPES for s in C.TEST_SNRS_DB]
part = os.path.join(a.out, f"part{a.worker}.npz")
preds = dict(np.load(part)) if os.path.exists(part) else {}      # resume after an interruption
for nt, snr in conds[a.worker::a.nworkers]:
    if any(k.startswith("cnn") and k.endswith(f"|{nt}|{snr}|{methods[-1][1]}|{methods[-1][0]}") for k in preds):
        print("skip (done)", nt, snr, flush=True)
        continue
    noisy = clean.copy() if nt == "clean" else D.add_noise(clean, noise, nt, snr, np.random.default_rng(C.SEED + snr))
    for ds, name, fn in methods:
        t0 = time.time()
        den = denoise_all(fn, noisy)
        if ds in ("none", str(a.seeds[0])):   # RF reproduction check vs WP2 (classical + first denoiser seed)
            preds[f"rf|{nt}|{snr}|{name}|{ds}"] = rf.rf.predict(B.features(den, t)).astype(np.int8)
        w, r = CB.windows(den, t)
        for cname, c in cnns.items():
            preds[f"{cname}|{nt}|{snr}|{name}|{ds}"] = c.predict(w, r)
        print(nt, snr, name, ds, f"{time.time() - t0:.0f} s", flush=True)
    np.savez_compressed(part, **preds)   # checkpoint after each condition
print("done", a.worker, flush=True)
