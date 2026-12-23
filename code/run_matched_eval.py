"""WP3 matched preprocessing: classify the beats of each denoiser's DS2 output with the CNNs that were trained
on clean DS1 passed through THE SAME denoiser (cnn_beats.py --train-signals). 'No denoising' uses the clean-trained
v1 CNNs (for it, matched = clean-trained). Same noisy inputs as WP2 / run_cnn_eval.py.

usage: python run_matched_eval.py CODE DATA WP2_MODELS_ROOT MATCHED_DIR V1_DIR OUT WORKER NWORKERS --seeds 2027 ...
Writes OUT/part<WORKER>.npz, keys 'cnnmatched_<cnn seed>|noise|snr|method|denoiser_seed'.
Deep denoiser seed s is paired with the CNN of seed s trained on that model's DS1 output.
"""
import argparse
import os
import sys
import time

import numpy as np

ap = argparse.ArgumentParser()
for k in ("code", "data", "models", "matched", "v1", "out"):
    ap.add_argument(k)
ap.add_argument("worker", type=int); ap.add_argument("nworkers", type=int)
ap.add_argument("--seeds", nargs="+", type=int, required=True)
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

FTAG = {"IIR band-pass": "iir", "FIR band-pass": "fir", "Median + low-pass": "median", "Wavelet (db4, soft)": "wavelet"}
os.makedirs(a.out, exist_ok=True)
clean, _, _ = D.load_split(a.data, "test")
noise = D.load_noise(a.data, "test")
t = B.beat_table(a.data, "test")

# (denoiser_seed, name, denoiser, {cnn_seed: classifier})
methods = [("none", "No denoising", None, {s: CB.CNNClassifier(os.path.join(a.v1, f"cnn_seed{s}.pt")) for s in a.seeds})]
for name, fn in F.available_filters().items():
    methods.append(("none", name, fn, {s: CB.CNNClassifier(os.path.join(a.matched, f"cnn_seed{s}_{FTAG[name]}.pt"))
                                       for s in a.seeds}))
for s in a.seeds:
    for stem in ("dae_seen", "dae_unseen_em", "unet_seen", "unet_unseen_em"):
        dd = deep.DeepDenoiser(os.path.join(a.models, f"seed{s}", f"{stem}.pt"))
        methods.append((str(s), dd.name, dd, {s: CB.CNNClassifier(os.path.join(a.matched, f"cnn_seed{s}_{stem}.pt"))}))

conds = [("clean", "none")] + [(nt, s) for nt in C.TEST_NOISE_TYPES for s in C.TEST_SNRS_DB]
part = os.path.join(a.out, f"part{a.worker}.npz")
preds = dict(np.load(part)) if os.path.exists(part) else {}
last = methods[-1]
for nt, snr in conds[a.worker::a.nworkers]:
    if f"cnnmatched_{a.seeds[-1]}|{nt}|{snr}|{last[1]}|{last[0]}" in preds:
        print("skip (done)", nt, snr, flush=True)
        continue
    noisy = clean.copy() if nt == "clean" else D.add_noise(clean, noise, nt, snr, np.random.default_rng(C.SEED + snr))
    for ds, name, fn, cnns in methods:
        t0 = time.time()
        den = denoise_all(fn, noisy)
        w, r = CB.windows(den, t)
        for cs, c in cnns.items():
            preds[f"cnnmatched_{cs}|{nt}|{snr}|{name}|{ds}"] = c.predict(w, r)
        print(nt, snr, name, ds, f"{time.time() - t0:.0f} s", flush=True)
    np.savez_compressed(part, **preds)
print("done", a.worker, flush=True)
