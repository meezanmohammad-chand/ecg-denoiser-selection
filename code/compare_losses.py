"""WP3 direct paired comparison of the SNR-winner task loss between two classifiers.

usage: python compare_losses.py OUT_CSV LABEL_A=FILE_A:PREFIX_A LABEL_B=FILE_B:PREFIX_B [more pairs as A,B ...]

Each FILE is a loss_bootstrap_principal.npz written by wp3_stats.py; PREFIX is 'cnn' or 'rf'.
All bootstraps use the same patient draws (default_rng(2027), 22 clusters), so the difference of the two
loss bootstraps is a paired, patient-clustered bootstrap of loss_A - loss_B (seed levels are resampled within
each classifier's design). Two-sided p, Holm across the 16 conditions per endpoint; pooled = mean over 16.
"""
import csv
import sys

import numpy as np
from statsmodels.stats.multitest import multipletests

out = sys.argv[1]
specs = []
for arg in sys.argv[2:]:
    lab, rest = arg.split("=", 1)
    f, pre = rest.rsplit(":", 1)
    specs.append((lab, np.load(f), pre))
(la, A, pa), (lb, Bz, pb) = specs[0], specs[1]
B = None
NOISE = {"bw": "BW", "ma": "MA", "em": "EM", "bw+ma+em": "Mixed"}


def p2(d):
    n = len(d)
    return float(min(1, 2 * min((1 + np.sum(d <= 0)) / (n + 1), (1 + np.sum(d >= 0)) / (n + 1))))


rows = []
for sm in ("SNR_imp_dB", "PRD_%"):
    for tm in ("Beat_macroF1", "Beat_F1_V"):
        fam, ds = [], []
        for nt in ("bw", "ma", "em", "bw+ma+em"):
            for snr in ("-6", "0", "6", "12"):
                k = f"{sm}|{tm}|{nt}|{snr}"
                d = A[f"{pa}|{k}"] - Bz[f"{pb}|{k}"]
                ds.append(d)
                oa, ob = float(A[f"{pa}obs|{k}"][0]), float(Bz[f"{pb}obs|{k}"][0])
                fam.append({"comparison": f"{la} - {lb}", "signal_metric": sm, "task_metric": tm, "noise": NOISE[nt],
                            "input_SNR_dB": snr, f"loss_{la}": oa, f"loss_{lb}": ob, "difference": oa - ob,
                            "CI95_low": float(np.percentile(d, 2.5)), "CI95_high": float(np.percentile(d, 97.5)),
                            "p_two_sided": p2(d)})
        for r, h in zip(fam, multipletests([r["p_two_sided"] for r in fam], method="holm")[1]):
            r.update(p_holm=float(h), significant_holm=bool(h < 0.05))
        dm = np.mean(ds, 0)
        fam.append({"comparison": f"{la} - {lb}", "signal_metric": sm, "task_metric": tm, "noise": "pooled (16)",
                    "input_SNR_dB": "", f"loss_{la}": float(np.mean([r[f"loss_{la}"] for r in fam])),
                    f"loss_{lb}": float(np.mean([r[f"loss_{lb}"] for r in fam])),
                    "difference": float(np.mean([r["difference"] for r in fam])),
                    "CI95_low": float(np.percentile(dm, 2.5)), "CI95_high": float(np.percentile(dm, 97.5)),
                    "p_two_sided": p2(dm), "p_holm": "", "significant_holm": ""})
        rows += fam
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
for r in rows:
    if r["noise"] == "pooled (16)" and r["signal_metric"] == "SNR_imp_dB":
        nsig = sum(x["significant_holm"] is True for x in rows if x["signal_metric"] == "SNR_imp_dB"
                   and x["task_metric"] == r["task_metric"] and x["noise"] != "pooled (16)")
        print(f"{la} - {lb} {r['task_metric']:<13} pooled diff {r['difference']:+.4f} [{r['CI95_low']:+.4f}, {r['CI95_high']:+.4f}] "
              f"p={r['p_two_sided']:.4f} | conditions Holm-sig {nsig}/16")
