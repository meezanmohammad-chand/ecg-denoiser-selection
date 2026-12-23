"""WP4 analysis C: condition-level crosswalk of winner MISMATCH vs downstream DEGRADATION.

usage: python wp4_crosswalk.py CACHE.pkl WP2_STATS_DIR WP3_DIR OUT_DIR

Mismatch and selection loss are READ from the frozen WP2/WP3 winner-loss tables (not re-tested).
Step 0 (gate): recompute the task score of both frozen winners from the frozen predictions; must match to 1e-9.
New: net effect of the SNR (or PRD) winner vs No denoising, and its gap to clean input (No denoising),
paired bootstrap with the frozen principal design of each classifier, B = 5000, two-sided p, Holm over 16.
"""
import csv
import os
import pickle
import sys

import numpy as np
from statsmodels.stats.multitest import multipletests

cache, wp2stats, wp3dir, out = sys.argv[1:5]
os.makedirs(out, exist_ok=True)
with open(cache, "rb") as f:
    C = pickle.load(f)
meta, D = C["meta"], C["D"]
n_cl, METHODS = meta["n_cl"], meta["METHODS"]
NS, NC = len(meta["DS"]), len(meta["CS"])
B = 5000
LABEL = {"bw": "BW", "ma": "MA", "em": "EM", "bw+ma+em": "Mixed"}
INV = {v: k for k, v in LABEL.items()}

rng = np.random.default_rng(2027)                       # WP1/WP2/WP3 patient draws
CL_IDX = rng.integers(0, n_cl, size=(B, n_cl))
W = np.stack([np.bincount(r, minlength=n_cl) for r in CL_IDX]).astype(float)
SWD = np.stack([np.bincount(r, minlength=NS) for r in np.random.default_rng(4242).integers(0, NS, (B, NS))]) / NS
SWC = np.stack([np.bincount(r, minlength=NC) for r in np.random.default_rng(4343).integers(0, NC, (B, NC))]) / NC


def f1_counts(x):
    tp, fp, fn = np.moveaxis(x, -1, 0)
    se = tp / np.maximum(tp + fn, 1)
    ppv = tp / np.maximum(tp + fp, 1)
    return 2 * se * ppv / np.maximum(se + ppv, 1e-12)


def macro_f1(conf):
    c = conf.reshape(conf.shape[:-1] + (4, 4))
    tp = np.diagonal(c, axis1=-2, axis2=-1)
    tn, pn = c.sum(-1), c.sum(-2)
    f1 = 2 * tp / np.maximum(tn + pn, 1e-12)
    present = tn > 0
    return (f1 * present).sum(-1) / np.maximum(present.sum(-1), 1)


def v_f1(conf):
    c = conf.reshape(conf.shape[:-1] + (4, 4))
    return 2 * c[..., 2, 2] / np.maximum(c[..., 2, :].sum(-1) + c[..., :, 2].sum(-1), 1e-12)


FUN = {"Beat_macroF1": macro_f1, "Beat_F1_V": v_f1, "Rpeak_F1": f1_counts}
cache_T = {}


def T(clf, nt, snr, m, tm):
    """(observed method score, bootstrap method score (B,)) under the frozen principal design of clf."""
    k = (clf, nt, snr, m, tm)
    if k in cache_T:
        return cache_T[k]
    e = D[(nt, snr, m)]
    if tm == "Rpeak_F1":
        arrs, runs = e["rp_cl"], e["rp_runs"]
    else:
        arrs, runs = e[f"{clf}_conf"], e[f"{clf}_runs"]
    f = FUN[tm]
    obs = np.array([float(f(a.sum(0))) for a in arrs])
    boot = np.array([f(W @ a) for a in arrs])                        # (n_runs, B)
    w = np.array([(SWC[:, ci] if ci is not None else np.ones(B)) * (SWD[:, si] if si is not None else 1.0)
                  for ci, si in runs])
    w = w / w.sum(0, keepdims=True)
    cache_T[k] = (obs.mean(), (w * boot).sum(0))
    return cache_T[k]


def p2(d):
    return float(min(1, 2 * min((1 + np.sum(d <= 0)) / (B + 1), (1 + np.sum(d >= 0)) / (B + 1))))


def read(path, filt=None):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    return [r for r in rows if filt is None or filt(r)]


FROZEN = {
    "rf": (read(os.path.join(wp2stats, "winner_loss_seedmean_fullDS2.csv")), "significant_holm_twolevel",
           "p_holm_twolevel"),
    "cnn": (read(os.path.join(wp3dir, "statistics", "winner_loss_cnn_fullDS2.csv"), lambda r: r["cnn_seed"] == "all"),
            "significant_holm_principal", "p_holm_principal"),
    "matched": (read(os.path.join(wp3dir, "matched", "statistics", "winner_loss_cnn_fullDS2.csv"),
                     lambda r: r["cnn_seed"] == "all"), "significant_holm_principal", "p_holm_principal"),
}
CLF_NAME = {"rf": "Random forest (clean DS1)", "cnn": "1D-CNN (clean DS1)", "matched": "1D-CNN (denoised DS1)",
            "rpeak": "R-peak detector"}

rows, n_checked, max_dev = [], 0, 0.0
for clf, (fr, sigcol, pcol) in FROZEN.items():
    for r in fr:
        tm = r["task_metric"]
        if clf != "rf" and tm == "Rpeak_F1":
            continue
        key_clf = "rpeak" if tm == "Rpeak_F1" else clf
        nt, snr = INV[r["noise"]], r["input_SNR_dB"]
        bs, bt = r["best_by_signal"], r["best_by_task"]
        # ---- gate: reproduce the frozen task scores of both winners
        obs_s, bs_boot = T(clf, nt, snr, bs, tm)
        # tied task winners are listed as "A / B" in the frozen tables: use the highest-scoring one
        bt_first = max(bt.split(" / "), key=lambda m: T(clf, nt, snr, m, tm)[0])
        obs_t, bt_boot = T(clf, nt, snr, bt_first, tm)
        dev = max(abs(obs_s - float(r["task_score_signal_winner"])), abs(obs_t - float(r["task_score_task_winner"])))
        max_dev = max(max_dev, dev)
        n_checked += 1
        assert dev < 1e-9, (clf, r["signal_metric"], tm, nt, snr, dev)
        obs_0, nd_boot = T(clf, nt, snr, "No denoising", tm)
        obs_c, cl_boot = T(clf, "clean", "none", "No denoising", tm)
        net, gap, net_t = bs_boot - nd_boot, bs_boot - cl_boot, bt_boot - nd_boot
        rows.append({
            "classifier": CLF_NAME[key_clf], "clf_key": key_clf, "signal_metric": r["signal_metric"], "task_metric": tm,
            "noise": r["noise"], "input_SNR_dB": snr, "best_by_signal": bs, "best_by_task": bt,
            "mismatch": r["same_winner"] == "False", "selection_loss_frozen": float(r["loss"]),
            "selection_loss_holm_sig_frozen": r[sigcol] == "True", "selection_loss_p_holm_frozen": float(r[pcol]),
            "score_no_denoising": obs_0, "score_clean_input": obs_c,
            "score_signal_winner": obs_s, "score_task_winner": obs_t,
            "net_effect_signal_winner": obs_s - obs_0,
            "net_CI95_low": float(np.percentile(net, 2.5)), "net_CI95_high": float(np.percentile(net, 97.5)),
            "net_p_two_sided": p2(net),
            "gap_to_clean_signal_winner": obs_s - obs_c,
            "gap_CI95_low": float(np.percentile(gap, 2.5)), "gap_CI95_high": float(np.percentile(gap, 97.5)),
            "gap_p_two_sided": p2(gap),
            "net_effect_task_winner": obs_t - obs_0,
            "net_task_winner_CI95_low": float(np.percentile(net_t, 2.5)),
            "net_task_winner_CI95_high": float(np.percentile(net_t, 97.5)),
            "_net_boot": net, "_gap_boot": gap,
        })
print(f"gate: {n_checked} frozen winner rows reproduced, max |dev| = {max_dev:.2e}")

# Holm over 16 conditions per (classifier, signal metric, task)
fams = {}
for r in rows:
    fams.setdefault((r["clf_key"], r["signal_metric"], r["task_metric"]), []).append(r)
pooled = []
for (ck, sm, tm), fr in fams.items():
    assert len(fr) == 16, (ck, sm, tm, len(fr))
    for col in ("net", "gap"):
        rej, ph, _, _ = multipletests([r[f"{col}_p_two_sided"] for r in fr], method="holm")
        for r, pv, rj in zip(fr, ph, rej):
            r[f"{col}_p_holm"] = float(pv)
            r[f"{col}_sig_holm"] = bool(rj)
    for r in fr:
        if not r["mismatch"]:
            lab = "agree"
        elif r["net_sig_holm"] and r["net_effect_signal_winner"] > 0:
            lab = "mismatch, SNR winner still helps"
        elif r["net_sig_holm"] and r["net_effect_signal_winner"] < 0:
            lab = "mismatch, SNR winner degrades"
        else:
            lab = "mismatch, no detectable change"
        r["category"] = lab
        r["degrades_vs_no_denoising"] = r["net_sig_holm"] and r["net_effect_signal_winner"] < 0
    # pooled over 16 conditions: mean net effect and mean gap
    for col in ("net", "gap"):
        pb = np.mean([r[f"_{col}_boot"] for r in fr], axis=0)
        po = np.mean([r["net_effect_signal_winner" if col == "net" else "gap_to_clean_signal_winner"] for r in fr])
        pooled.append({"classifier": CLF_NAME[ck], "signal_metric": sm, "task_metric": tm,
                       "quantity": "net effect vs no denoising" if col == "net" else "gap to clean input",
                       "pooled_mean": float(po), "CI95_low": float(np.percentile(pb, 2.5)),
                       "CI95_high": float(np.percentile(pb, 97.5)), "p_two_sided": p2(pb)})


def write(name, rr):
    rr = [{k: v for k, v in r.items() if not k.startswith("_")} for r in rr]
    keys = list(dict.fromkeys(k for r in rr for k in r))
    with open(os.path.join(out, name), "w", newline="") as fo:
        w = csv.DictWriter(fo, fieldnames=keys)
        w.writeheader()
        w.writerows(rr)


write("crosswalk_mismatch_vs_degradation.csv", rows)
write("crosswalk_pooled.csv", pooled)

# summary counts
lines = [f"gate: {n_checked} frozen winner rows reproduced (max |dev| {max_dev:.2e})"]
for (ck, sm, tm), fr in fams.items():
    cats = {}
    for r in fr:
        cats[r["category"]] = cats.get(r["category"], 0) + 1
    nm = sum(r["mismatch"] for r in fr)
    nl = sum(r["selection_loss_holm_sig_frozen"] for r in fr)
    nd = sum(r["degrades_vs_no_denoising"] for r in fr)
    ng = sum(r["gap_sig_holm"] and r["gap_to_clean_signal_winner"] < 0 for r in fr)
    lines.append(f"{CLF_NAME[ck]:26s} {sm:10s} {tm:12s} mismatch {nm:2d}/16 | sel. loss Holm (frozen) {nl:2d} | "
                 f"SNR winner < no denoising (Holm) {nd:2d} | < clean (Holm) {ng:2d} | {cats}")
for p in pooled:
    lines.append(f"pooled {p['classifier']:26s} {p['signal_metric']:10s} {p['task_metric']:12s} {p['quantity']:28s} "
                 f"{p['pooled_mean']:+.4f} [{p['CI95_low']:+.4f}, {p['CI95_high']:+.4f}] p={p['p_two_sided']:.4f}")
open(os.path.join(out, "summary_crosswalk.txt"), "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
