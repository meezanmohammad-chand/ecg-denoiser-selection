"""WP5: one condition on INCART: every frozen denoiser -> signal metrics, R-peak counts, and beat predictions of
the RF, the 5 clean-trained CNNs (v1) and the matched CNNs. Combines run_persegment_wp2.py, run_cnn_eval.py and
run_matched_eval.py (same functions, same noisy inputs: rng = default_rng(SEED + snr)).

usage: python run_wp5_eval.py CODE DATA MODELS_ROOT CNN_V1 CNN_MATCHED RF_PKL OUT NOISE SNR [PART NPARTS]
Writes OUT/cond_<noise>_<snr>.csv.gz (per segment, with column den_seed) and OUT/cond_<noise>_<snr>.npz with keys
  'rf|noise|snr|method|den_seed', 'cnnv1_<c>|...', 'cnnmatched_<c>|...' (as in WP2/WP3).
"""
import csv, gzip, os, pickle, sys, time
import numpy as np
code, data, models, v1, matched, rfpkl, out, nt, snr = sys.argv[1:10]
PART, NPART = (int(sys.argv[10]), int(sys.argv[11])) if len(sys.argv) > 11 else (0, 1)   # split the methods of one condition over jobs
sys.path.insert(0, code)
import torch  # noqa: E402
torch.set_num_threads(1)
import beats as B, cnn_beats as CB, config as C, data as D, deep, filters as F, metrics as M  # noqa: E402
from run_all import denoise_all  # noqa: E402

SEEDS = [2027, 2028, 2029, 2030, 2031]
FTAG = {"IIR band-pass": "iir", "FIR band-pass": "fir", "Median + low-pass": "median", "Wavelet (db4, soft)": "wavelet"}
os.makedirs(out, exist_ok=True)
clean, peaks, rec = D.load_split(data, "test")
noise = D.load_noise(data, "test")
t = B.beat_table(data, "test")
with open(rfpkl, "rb") as f:
    rf = pickle.load(f)
rf.n_jobs = 1
v1c = {s: CB.CNNClassifier(os.path.join(v1, f"cnn_seed{s}.pt")) for s in SEEDS}
methods = [("none", "No denoising", None, {s: v1c[s] for s in SEEDS})]
for name, fn in F.available_filters().items():
    methods.append(("none", name, fn, {s: CB.CNNClassifier(os.path.join(matched, f"cnn_seed{s}_{FTAG[name]}.pt")) for s in SEEDS}))
for s in SEEDS:
    for stem in ("dae_seen", "dae_unseen_em", "unet_seen", "unet_unseen_em"):
        dd = deep.DeepDenoiser(os.path.join(models, f"seed{s}", f"{stem}.pt"))
        methods.append((str(s), dd.name, dd, {s: CB.CNNClassifier(os.path.join(matched, f"cnn_seed{s}_{stem}.pt"))}))

methods = methods[PART::NPART]
snr_v = "none" if nt == "clean" else int(snr)
noisy = clean.copy() if nt == "clean" else D.add_noise(clean, noise, nt, snr_v, np.random.default_rng(C.SEED + snr_v))
tag = f"{nt}_{snr}" + (f"_p{PART}" if NPART > 1 else "")
preds = {}
fo = gzip.open(os.path.join(out, f"cond_{tag}.csv.gz.tmp"), "wt", newline="")
w = csv.writer(fo)
w.writerow(["den_seed", "noise", "input_SNR_dB", "method", "seg_idx", "SNR_imp_dB", "RMSE", "PRD_%", "CosSim", "MAD", "TP", "FP", "FN"])
for ds, name, fn, mcnn in methods:
    t0 = time.time()
    den = denoise_all(fn, noisy)
    for i, (x, y, d, pk) in enumerate(zip(clean, noisy, den, peaks)):
        sm = M.signal_metrics(x, y, d)
        if nt == "clean":   # as run_persegment_wp2.py: output-vs-clean SNR stored in SNR_imp_dB
            sm["SNR_imp_dB"] = float(M.snr_db(x, d)) if fn is not None else float("inf")
        tp, fp, fn_ = M.match_peaks(pk, M.detect_rpeaks(d))
        w.writerow([ds, nt, snr, name, i, sm["SNR_imp_dB"], sm["RMSE"], sm["PRD_%"], sm["CosSim"], sm["MAD"], tp, fp, fn_])
    k = f"{nt}|{snr}|{name}|{ds}"
    preds["rf|" + k] = rf.predict(B.features(den, t)).astype(np.int8)
    wv, rv = CB.windows(den, t)
    for s, c in v1c.items():
        preds[f"cnnv1_{s}|{k}"] = c.predict(wv, rv)
    for s, c in mcnn.items():
        preds[f"cnnmatched_{s}|{k}"] = preds[f"cnnv1_{s}|{k}"] if fn is None else c.predict(wv, rv)
    print(tag, name, ds, f"{time.time() - t0:.0f} s", flush=True)
fo.close()
np.savez_compressed(os.path.join(out, f"cond_{tag}.npz"), **preds)
os.replace(os.path.join(out, f"cond_{tag}.csv.gz.tmp"), os.path.join(out, f"cond_{tag}.csv.gz"))
print("done", tag, flush=True)
