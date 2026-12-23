"""Kendall's tau between the SNR-improvement (or PRD) ranking and each endpoint ranking of the eight candidates,
random forest and R-peak detector, one value per noisy condition (descriptive, no p-values).

usage: python kendall_tau.py METHOD_SCORES_CSV     (results/<dataset>/statistics/method_scores_mean_sd_ci_fullDS2.csv)
"""
import sys

import pandas as pd
from scipy.stats import kendalltau

TASKS = ["Beat_macroF1_mean", "Beat_F1_V_mean", "Rpeak_F1_mean"]
d = pd.read_csv(sys.argv[1])
d = d[(d.method != "No denoising") & (d.noise != "Clean")]
rows = []
for (noise, snr), g in d.groupby(["noise", "input_SNR_dB"]):
    r = {"noise": noise, "input_SNR_dB": snr}
    for t in TASKS:
        r[t] = kendalltau(g["SNR_imp_dB_mean"], g[t]).statistic
        r[t + "_PRD"] = kendalltau(-g["PRD_%_mean"], g[t]).statistic
    rows.append(r)
R = pd.DataFrame(rows)
pd.set_option("display.width", 250)
print(R.round(2).to_string(index=False))
print(pd.DataFrame({"median": R[TASKS].median(), "min": R[TASKS].min(), "max": R[TASKS].max(),
                    "n_negative": (R[TASKS] < 0).sum()}).round(2).to_string())
