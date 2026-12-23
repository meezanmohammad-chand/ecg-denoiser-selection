"""Print the numbers of tables 2, 3 and 4 of the paper from the stored statistics files. Reads only.

usage: python paper_tables.py RESULTS_DIR     (the folder that holds mitbih/ and incart/)
"""
import csv
import os
import sys

from statsmodels.stats.multitest import multipletests

R = sys.argv[1]
SETUPS = [("rf", "Random forest (clean DS1)", "RF"), ("cnn", "1D-CNN (clean DS1)", "Clean-trained 1D CNN"),
          ("matched", "1D-CNN (denoised DS1)", "1D CNN trained on denoised DS1"), ("rpeak", "R-peak detector", "R-peak detector")]
ENDPOINT = {"Beat_macroF1": "Macro-F1", "Beat_F1_V": "V-beat F1", "Rpeak_F1": "R-peak F1"}


def rows(*path):
    with open(os.path.join(R, *path)) as f:
        return list(csv.DictReader(f))


def pvalue(p):
    p = float(p)
    return "<0.001" if p < 0.001 else f"{p:.3f}" if p < 0.095 else f"{p:.2f}"


for n, ds, name in [(2, "mitbih", "MIT-BIH DS2"), (3, "incart", "INCART")]:
    cw = [r for r in rows(ds, "crosswalk", "crosswalk_mismatch_vs_degradation.csv") if r["signal_metric"] == "SNR_imp_dB"]
    net = {(r["classifier"], r["task_metric"]): r for r in rows(ds, "crosswalk", "crosswalk_pooled.csv")
           if r["signal_metric"] == "SNR_imp_dB" and r["quantity"] == "net effect vs no denoising"}
    pooled = {}
    for keys, path, pre in [(("rf", "rpeak"), ("statistics", "pooled_loss_seedmean_fullDS2.csv"), "twolevel"),
                            (("cnn",), ("cnn", "statistics", "pooled_loss_cnn_fullDS2.csv"), "principal"),
                            (("matched",), ("cnn", "matched", "statistics", "pooled_loss_cnn_fullDS2.csv"), "principal")]:
        for r in rows(ds, *path):
            if r["signal_metric"] == "SNR_imp_dB" and r["conditions"] == "all 16 conditions":
                for k in keys:
                    pooled[k, r["task_metric"]] = [r["mean_loss"], r[f"{pre}_CI95_low"], r[f"{pre}_CI95_high"], r[f"p_one_sided_{pre}"]]
    print(f"\nTable {n}. {name}, SNR-selected denoiser (counts of 16 conditions)")
    print("set-up | endpoint | mismatch | selection loss, Holm-sig. | pooled selection loss [95% CI], p | degradation | pooled net effect [95% CI], p")
    for key, clf, label in SETUPS:
        for tm in ["Rpeak_F1"] if key == "rpeak" else ["Beat_macroF1", "Beat_F1_V"]:
            c = [r for r in cw if r["clf_key"] == key and r["task_metric"] == tm]
            assert len(c) == 16
            count = lambda col: sum(r[col] == "True" for r in c)  # noqa: E731
            m, lo, hi, p = pooled[key, tm]
            d = 4 if (n, key) == (2, "rpeak") else 3
            e = net[clf, tm]
            print(f"{label} | {ENDPOINT[tm]} | {count('mismatch')} | {count('selection_loss_holm_sig_frozen')} | "
                  f"{float(m):.{d}f} [{float(lo):.{d}f}, {float(hi):.{d}f}], {pvalue(p)} | {count('degrades_vs_no_denoising')} | "
                  f"{float(e['pooled_mean']):+.3f} [{float(e['CI95_low']):+.3f}, {float(e['CI95_high']):+.3f}], {pvalue(e['p_two_sided'])}")

print("\nTable 4. Change in R-peak F1 against no denoising under EM noise [95% CI], * Holm-significant (32 tests)")
print("input SNR | denoiser | MIT-BIH DS2 | INCART")
cells = {}
for ds in ("mitbih", "incart"):
    em = [r for r in rows(ds, "statistics", "em_vs_no_denoising_seedmean_fullDS2.csv") if r["task_metric"] == "Rpeak_F1"]
    assert len(em) == 32
    for r, sig in zip(em, multipletests([float(r["p_two_sided"]) for r in em], method="holm")[0]):
        cells[ds, r["input_SNR_dB"], r["method"]] = (f"{float(r['change']):+.3f} [{float(r['cluster_CI95_low']):+.3f}, "
                                                    f"{float(r['cluster_CI95_high']):+.3f}]" + ("*" if sig else ""))
for snr in ("-6", "0", "6", "12"):
    for m, label in [("CNN-DAE [seen]", "CNN-DAE (seen)"), ("CNN-DAE [unseen_em]", "CNN-DAE (without EM)"),
                     ("U-Net 1D [seen]", "U-Net 1D (seen)"), ("U-Net 1D [unseen_em]", "U-Net 1D (without EM)")]:
        print(f"{snr} dB | {label} | {cells['mitbih', snr, m]} | {cells['incart', snr, m]}")
