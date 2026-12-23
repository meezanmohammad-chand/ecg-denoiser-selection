"""Main experiment for G1: every method (classical + deep) x noise type x input SNR.

python run_all.py --data data --models models --out results_all [--max-segments 800]

For each condition the denoised signals are computed ONCE and scored three ways:
  signal fidelity  : SNR_imp_dB, RMSE, PRD_%, CosSim, MAD
  downstream 1     : R-peak detection (Se, PPV, F1) vs cardiologist annotations
  downstream 2     : heartbeat classification (macro-F1, balanced accuracy), AAMI N/S/V/F
Then, per condition, the method rankings are compared (Kendall's tau):
  SNR_imp vs Rpeak_F1, SNR_imp vs Beat_macroF1, PRD vs Beat_macroF1
Deep models trained without EM ('unseen_em') are flagged so EM conditions count as unseen noise.
"""
import argparse
import csv
import glob
import os
import pickle
from collections import defaultdict

import numpy as np

import beats as B
import config as C
import data as D
import filters as F
import metrics as M


def load_methods(models_dir):
    methods = {"No denoising": None, **F.available_filters()}
    paths = sorted(glob.glob(os.path.join(models_dir, "*.pt"))) if models_dir else []
    if paths:
        try:
            import deep
            for p in paths:
                dd = deep.DeepDenoiser(p)
                methods[dd.name] = dd
        except ImportError:
            print("PyTorch not installed: deep models skipped")
    return methods


def denoise_all(fn, noisy):
    if fn is None:
        return noisy.copy()
    if hasattr(fn, "batch"):
        return fn.batch(noisy)
    return np.stack([fn(x) for x in noisy])


def score(clean, noisy, den, peaks, clf, subset):
    """Returns the summary row plus per-segment detail (R-peak counts, beat confusions) for bootstrap."""
    sig = defaultdict(list)
    rp = np.zeros((len(den), 3))
    for i, (x, y, d, pk) in enumerate(zip(clean, noisy, den, peaks)):
        for k, v in M.signal_metrics(x, y, d).items():
            sig[k].append(v)
        rp[i] = M.match_peaks(pk, M.detect_rpeaks(d))
    row = {k: float(np.mean(v)) for k, v in sig.items()}
    row.update(M.rpeak_scores(*rp.sum(0)))
    b, conf = clf.score(den, subset, detail=True)
    row.update(b)
    return row, rp, conf


def main(data_dir, models_dir, out, max_segments):
    os.makedirs(out, exist_ok=True)
    clean, peaks, _ = D.load_split(data_dir, "test")
    subset = None
    if max_segments and len(clean) > max_segments:
        subset = np.sort(np.random.default_rng(C.SEED).choice(len(clean), max_segments, replace=False))
        clean, peaks = clean[subset], [peaks[i] for i in subset]
    noise = D.load_noise(data_dir, "test")
    clf = B.BeatClassifier(data_dir)
    methods = load_methods(models_dir)
    print("methods:", list(methods))

    cache_dir = os.path.join(out, "cache")      # one file per finished condition -> resume after disconnect
    os.makedirs(cache_dir, exist_ok=True)
    rows, detail = [], {}
    # upper bound: the clean signals themselves (no noise)
    ref, _, _ = score(clean, clean, clean, peaks, clf, subset)
    ref.update({k: float("nan") for k in ("SNR_imp_dB",)})
    rows.append({"noise": "none", "input_SNR_dB": "", "method": "Clean reference", "family": "reference",
                 "noise_unseen_in_training": False, **ref})
    print("clean reference:", {k: round(v, 3) for k, v in ref.items() if k.startswith(("Rpeak_F1", "Beat"))})
    for nt in C.TEST_NOISE_TYPES:
        for snr in C.TEST_SNRS_DB:
            cpath = os.path.join(cache_dir, f"{nt}_{snr}.pkl")
            if os.path.exists(cpath):
                with open(cpath, "rb") as f:
                    c_rows, c_detail = pickle.load(f)
                if [r_["method"] for r_ in c_rows] == list(methods):
                    rows += c_rows
                    detail.update(c_detail)
                    print(f"{nt:>9} {snr:>4} dB  loaded from cache")
                    continue
            n_before = len(rows)
            noisy = D.add_noise(clean, noise, nt, snr, np.random.default_rng(C.SEED + snr))
            for name, fn in methods.items():
                den = denoise_all(fn, noisy)
                r, rp, conf = score(clean, noisy, den, peaks, clf, subset)
                detail[(nt, snr, name)] = {"Rpeak_F1": rp, "Beat_macroF1": conf}
                unseen = ("unseen_em" in name) and ("em" in nt)
                rows.append({"noise": nt, "input_SNR_dB": snr, "method": name,
                             "family": "none" if fn is None else ("deep" if hasattr(fn, "batch") else "classical"),
                             "noise_unseen_in_training": unseen, **r})
                print(f"{nt:>9} {snr:>4} dB  {name:<28} SNRimp {r['SNR_imp_dB']:6.2f}  PRD {r['PRD_%']:6.1f}  "
                      f"R-F1 {r['Rpeak_F1']:.3f}  beat-F1 {r['Beat_macroF1']:.3f}")
            with open(cpath, "wb") as f:
                pickle.dump((rows[n_before:], {k: v for k, v in detail.items() if k[:2] == (nt, snr)}), f)
    _write(os.path.join(out, "all_methods_per_condition.csv"), rows)

    pairs = [("SNR_imp_dB", "Rpeak_F1", 1), ("SNR_imp_dB", "Beat_macroF1", 1), ("PRD_%", "Beat_macroF1", -1)]
    agree = []
    for nt in C.TEST_NOISE_TYPES:
        for snr in C.TEST_SNRS_DB:
            sub = [r for r in rows if r["noise"] == nt and r["input_SNR_dB"] == snr and r["family"] in ("classical", "deep")]
            for sm, tm, sign in pairs:
                s_scores = {r["method"]: sign * r[sm] for r in sub}
                t_scores = {r["method"]: r[tm] for r in sub}
                tau, p = M.rank_agreement(s_scores, t_scores)
                best_s = max(s_scores, key=s_scores.get)
                top = max(t_scores.values())
                best_t = [m for m, v in t_scores.items() if v >= top - 1e-4]
                best_t1 = max(t_scores, key=t_scores.get)
                kind = "rpeak" if tm == "Rpeak_F1" else "beat"
                obs, lo, hi = M.bootstrap_diff(detail[(nt, snr, best_s)][tm], detail[(nt, snr, best_t1)][tm], kind)
                agree.append({"noise": nt, "input_SNR_dB": snr, "signal_metric": sm, "task_metric": tm,
                              "kendall_tau": tau, "p_value": p, "best_by_signal": best_s,
                              "best_by_task": " / ".join(best_t), "same_winner": best_s in best_t,
                              "task_loss_if_signal_winner_used": obs, "loss_CI95_low": lo, "loss_CI95_high": hi,
                              "loss_significant": (not best_s in best_t) and lo > 0})
    _write(os.path.join(out, "rank_agreement.csv"), agree)
    print(f"\nSaved {len(rows)} rows and {len(agree)} agreement rows -> {out}")


def _write(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--models", default="models")
    ap.add_argument("--out", default="results_all")
    ap.add_argument("--max-segments", type=int, default=0)
    a = ap.parse_args()
    main(a.data, a.models, a.out, a.max_segments)
