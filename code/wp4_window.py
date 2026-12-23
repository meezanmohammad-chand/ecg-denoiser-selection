"""WP4 analyses A and B: window-level signal gain vs task gain, and window-level discordance.

usage: python wp4_window.py CACHE.pkl OUT_DIR [N_WORKERS]

Seed-mean window scores (deep: mean over denoiser seeds, and over CNN seeds for the CNNs).
Delta task = task(method) - task(No denoising) in the same window (V-beat errors: reduction in errors).
A: Spearman rho(Delta SNR, Delta task) per condition x method; within-patient version (ranks centred per patient);
   patient-clustered percentile bootstrap, B = 2000 (first 2000 WP1/WP2 draws), two-sided p, Holm over 128 cells/task.
   PRD check: rho(PRD reduction vs noisy, Delta task).
B1: share of windows with Delta SNR > 0 and Delta task < 0 ("signal up, task down"), patient-clustered CI (B = 5000).
B2: per window, SNR-best of the 8 methods vs task-best set (ties within 1e-9): all tied, mismatch, regret, and
    window degradation (SNR-best worse than No denoising in that window).
B3: the condition-level SNR winner (frozen WP2 choice, i.e. the denoiser one would deploy): share of windows in which
    it is worse / equal / better than No denoising.
"""
import csv
import os
import pickle
import sys
from multiprocessing import Pool

import numpy as np
from scipy.stats import rankdata
from statsmodels.stats.multitest import multipletests

cache, out = sys.argv[1], sys.argv[2]
NW = int(sys.argv[3]) if len(sys.argv) > 3 else 4
os.makedirs(out, exist_ok=True)
with open(cache, "rb") as f:
    C = pickle.load(f)
meta, D = C["meta"], C["D"]
n_seg, n_cl, seg_cl = meta["n_seg"], meta["n_cl"], meta["seg_cl"]
METHODS, DEEP = meta["METHODS"], meta["DEEP"]
COND = [c for c in meta["CONDS"] if c[0] != "clean"]
LABEL = {"bw": "BW", "ma": "MA", "em": "EM", "bw+ma+em": "Mixed"}
has_beats = meta["n_beats_seg"] > 0
TASKS = ["rpeak", "rf_acc", "rf_verr", "cnn_acc", "cnn_verr", "matched_acc", "matched_verr"]
TNAME = {"rpeak": "R-peak F1", "rf_acc": "Beat accuracy (RF)", "rf_verr": "V-beat errors avoided (RF)",
         "cnn_acc": "Beat accuracy (CNN, clean DS1)", "cnn_verr": "V-beat errors avoided (CNN, clean DS1)",
         "matched_acc": "Beat accuracy (CNN, denoised DS1)",
         "matched_verr": "V-beat errors avoided (CNN, denoised DS1)"}
B_RHO, B_SHARE = int(os.environ.get("B_RHO", 2000)), 5000

rng = np.random.default_rng(2027)
CL_IDX = rng.integers(0, n_cl, size=(5000, n_cl))       # WP1/WP2 patient draws
W = np.stack([np.bincount(r, minlength=n_cl) for r in CL_IDX]).astype(float)
segs_of = [np.where(seg_cl == c)[0] for c in range(n_cl)]


def task_score(e, t):
    if t == "rpeak":
        return e["rpf1"].mean(0)
    clf, kind = t.rsplit("_", 1)
    return e[f"{clf}_{kind}"].mean(0) if kind == "acc" else -e[f"{clf}_verr"].mean(0)   # higher = better


# ------------------------------------------------ window-level arrays
cells = [(nt, snr, m) for nt, snr in COND for m in METHODS]
X = np.zeros((len(cells), n_seg))       # Delta SNR (= SNR improvement)
XP = np.zeros((len(cells), n_seg))      # PRD reduction vs noisy input
Y = {t: np.zeros((len(cells), n_seg)) for t in TASKS}
for i, (nt, snr, m) in enumerate(cells):
    e, e0 = D[(nt, snr, m)], D[(nt, snr, "No denoising")]
    X[i] = e["snr"].mean(0)
    XP[i] = e0["prd"].mean(0) - e["prd"].mean(0)
    for t in TASKS:
        Y[t][i] = task_score(e, t) - task_score(e0, t)
VALID = {t: (np.ones(n_seg, bool) if t == "rpeak" else has_beats) for t in TASKS}
np.savez_compressed(os.path.join(out, "window_deltas.npz"), X=X, XP=XP, seg_cl=seg_cl,
                    cells=np.array(["|".join(c) for c in cells]), **{f"Y_{t}": Y[t] for t in TASKS})


def corr_rows(a, b):
    a = a - a.mean(1, keepdims=True)
    b = b - b.mean(1, keepdims=True)
    den = np.sqrt((a * a).sum(1) * (b * b).sum(1))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, (a * b).sum(1) / den, np.nan)


def centre(r, grp, ng):
    s = np.zeros((r.shape[0], ng))
    np.add.at(s.T, grp, r.T)
    cnt = np.bincount(grp, minlength=ng)
    return r - (s / np.maximum(cnt, 1))[:, grp]


def rho_all(idx, grp, ng):
    """Spearman and within-patient Spearman for every (x, task) on windows idx (with duplicates)."""
    res = {}
    rx = {"snr": rankdata(X[:, idx], axis=1), "prd": rankdata(XP[:, idx], axis=1)}
    for t in TASKS:
        v = VALID[t][idx]
        ii, gg = idx[v], grp[v]
        ry = rankdata(Y[t][:, ii], axis=1)
        for xn in ("snr", "prd"):
            rxx = rx[xn][:, v] if not v.all() else rx[xn]
            if not v.all():
                rxx = rankdata(X[:, ii] if xn == "snr" else XP[:, ii], axis=1)
            res[(xn, t, "pooled")] = corr_rows(rxx, ry)
            res[(xn, t, "within")] = corr_rows(centre(rxx, gg, ng), centre(ry, gg, ng))
    return res


def boot_one(b):
    draw = CL_IDX[b]
    idx = np.concatenate([segs_of[c] for c in draw])
    grp = np.concatenate([np.full(len(segs_of[c]), j) for j, c in enumerate(draw)])
    return rho_all(idx, grp, n_cl)


obs = rho_all(np.arange(n_seg), seg_cl, n_cl)
with Pool(NW) as p:
    boots = p.map(boot_one, range(B_RHO), chunksize=20)
keys = list(obs)
BOOT = {k: np.stack([bb[k] for bb in boots]) for k in keys}      # (B, n_cells)
np.savez_compressed(os.path.join(out, "A_bootstrap_rho.npz"), **{"|".join(k): v for k, v in BOOT.items()},
                    **{"obs|" + "|".join(k): v for k, v in obs.items()})


def p2(d, ref=0.0):
    d = d[~np.isnan(d)]
    if len(d) == 0:
        return np.nan
    return float(min(1, 2 * min((1 + np.sum(d <= ref)) / (len(d) + 1), (1 + np.sum(d >= ref)) / (len(d) + 1))))


rows = []
for xn in ("snr", "prd"):
    for t in TASKS:
        for kind in ("pooled", "within"):
            o, bb = obs[(xn, t, kind)], BOOT[(xn, t, kind)]
            ps = [p2(bb[:, i]) for i in range(len(cells))]
            ok = [i for i, pv in enumerate(ps) if not np.isnan(pv)]
            ph = np.full(len(cells), np.nan)
            if ok:
                ph[ok] = multipletests([ps[i] for i in ok], method="holm")[1]
            # DEVIATION (post hoc, disclosed): with B = 2000 the smallest percentile p is 2/2001, so Holm over 128
            # cells can never reach 0.05. Added: Wald p from the bootstrap SE (z = rho / SE), Holm over 128.
            se = np.nanstd(bb, axis=0, ddof=1)
            from scipy.stats import norm
            with np.errstate(invalid="ignore", divide="ignore"):
                pw = 2 * norm.sf(np.abs(o / se))
            okw = np.isfinite(pw)
            phw = np.full(len(cells), np.nan)
            phw[okw] = multipletests(pw[okw], method="holm")[1]
            for i, (nt, snr, m) in enumerate(cells):
                v = VALID[t]
                y = Y[t][i][v]
                rows.append({
                    "signal_metric": "SNR improvement" if xn == "snr" else "PRD reduction",
                    "task": TNAME[t], "task_key": t, "correlation": kind, "noise": LABEL[nt], "input_SNR_dB": snr,
                    "method": m, "family": "deep" if m in DEEP else "classical", "n_windows": int(v.sum()),
                    "share_delta_task_zero": float(np.mean(y == 0)),
                    "share_delta_task_neg": float(np.mean(y < 0)), "share_delta_task_pos": float(np.mean(y > 0)),
                    "mean_delta_signal": float((X if xn == "snr" else XP)[i][v].mean()),
                    "mean_delta_task": float(y.mean()),
                    "rho": float(o[i]),
                    "CI95_low": float(np.nanpercentile(bb[:, i], 2.5)) if np.isfinite(bb[:, i]).any() else np.nan,
                    "CI95_high": float(np.nanpercentile(bb[:, i], 97.5)) if np.isfinite(bb[:, i]).any() else np.nan,
                    "p_two_sided": ps[i], "p_holm_128": float(ph[i]),
                    "sig_holm": bool(ph[i] < 0.05) if np.isfinite(ph[i]) else False,
                    "boot_SE": float(se[i]), "p_wald": float(pw[i]), "p_wald_holm_128": float(phw[i]),
                    "sig_wald_holm": bool(phw[i] < 0.05) if np.isfinite(phw[i]) else False})


def write(name, rr):
    keys_ = list(dict.fromkeys(k for r in rr for k in r))
    with open(os.path.join(out, name), "w", newline="") as fo:
        w = csv.DictWriter(fo, fieldnames=keys_)
        w.writeheader()
        w.writerows(rr)


write("A_window_correlations.csv", rows)

# post hoc sensitivity: count a window as changed only if the change is worth at least half a beat
NB = meta["n_beats_seg"].astype(float)


def material(t, y):
    return np.abs(y) * (1.0 if t.endswith("verr") else NB) >= 0.5


# ------------------------------------------------ B1: signal up, task down
def share_ci(ind, valid):
    num = np.bincount(seg_cl[valid], weights=ind[valid].astype(float), minlength=n_cl)
    den = np.bincount(seg_cl[valid], minlength=n_cl).astype(float)
    bs = (W @ num) / (W @ den)
    return float(num.sum() / den.sum()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


b1 = []
for t in TASKS:
    v = VALID[t]
    for i, (nt, snr, m) in enumerate(cells):
        up_down = (X[i] > 0) & (Y[t][i] < 0)
        down = Y[t][i] < 0
        up = Y[t][i] > 0
        s, lo, hi = share_ci(up_down, v)
        sd, dlo, dhi = share_ci(down, v)
        su, _, _ = share_ci(up, v)
        mat = material(t, Y[t][i])
        sm_, smlo, smhi = share_ci(up_down & mat, v)
        smd, _, _ = share_ci(down & mat, v)
        smu, _, _ = share_ci(up & mat, v)
        b1.append({"task": TNAME[t], "task_key": t, "noise": LABEL[nt], "input_SNR_dB": snr, "method": m,
                   "share_SNR_up": float(np.mean(X[i][v] > 0)),
                   "share_SNR_up_task_down": s, "CI95_low": lo, "CI95_high": hi,
                   "share_task_down": sd, "task_down_CI95_low": dlo, "task_down_CI95_high": dhi,
                   "share_task_up": su,
                   "halfbeat_share_SNR_up_task_down": sm_, "halfbeat_CI95_low": smlo, "halfbeat_CI95_high": smhi,
                   "halfbeat_share_task_down": smd, "halfbeat_share_task_up": smu})
write("B1_signal_up_task_down.csv", b1)

# ------------------------------------------------ B2: window-level winners;  B3: deployed (condition-level) SNR winner
frozen_sw = {}
wl = os.environ.get("WP2_WINNERS")
with open(wl) as f:
    for r in csv.DictReader(f):
        if r["signal_metric"] == "SNR_imp_dB" and r["task_metric"] == "Beat_macroF1":
            frozen_sw[(r["noise"], r["input_SNR_dB"])] = r["best_by_signal"]
b2, b3 = [], []
for nt, snr in COND:
    ii = [cells.index((nt, snr, m)) for m in METHODS]
    xs = X[ii]                                    # (8, n_seg)
    sbest = xs.argmax(0)
    sw_cond = METHODS.index(frozen_sw[(LABEL[nt], snr)])
    for t in TASKS:
        v = VALID[t]
        ys = Y[t][ii]                             # Delta task vs no denoising, (8, n_seg)
        tmax = ys.max(0)
        tie_all = (ys.max(0) - ys.min(0)) <= 1e-9
        y_sb = ys[sbest, np.arange(n_seg)]
        mism = y_sb < tmax - 1e-9
        regret = tmax - y_sb
        degr = y_sb < -1e-9
        r = {"task": TNAME[t], "task_key": t, "noise": LABEL[nt], "input_SNR_dB": snr, "n_windows": int(v.sum())}
        for name, ind in [("all_methods_tied", tie_all), ("window_mismatch", mism),
                          ("window_SNRbest_worse_than_no_denoising", degr),
                          ("window_mismatch_and_SNRbest_not_worse", mism & ~degr),
                          ("window_SNRbest_worse_and_no_mismatch", degr & ~mism)]:
            s, lo, hi = share_ci(ind, v)
            r[f"share_{name}"], r[f"{name}_CI95_low"], r[f"{name}_CI95_high"] = s, lo, hi
        r["share_window_mismatch_among_untied"] = float(mism[v & ~tie_all].mean()) if (v & ~tie_all).any() else np.nan
        r["mean_window_regret"] = float(regret[v].mean())
        # chance baseline: share expected if the "SNR-best" method were picked at random among the 8
        nbest = (ys >= tmax - 1e-9).sum(0)
        r["chance_window_mismatch"] = float((1 - nbest / len(METHODS))[v].mean())
        r["chance_window_mismatch_among_untied"] = float((1 - nbest / len(METHODS))[v & ~tie_all].mean())
        b2.append(r)
        yd = ys[sw_cond]
        r3 = {"task": TNAME[t], "task_key": t, "noise": LABEL[nt], "input_SNR_dB": snr,
              "condition_SNR_winner": METHODS[sw_cond]}
        for name, ind in [("worse", yd < -1e-9), ("equal", np.abs(yd) <= 1e-9), ("better", yd > 1e-9)]:
            s, lo, hi = share_ci(ind, v)
            r3[f"share_{name}_than_no_denoising"], r3[f"{name}_CI95_low"], r3[f"{name}_CI95_high"] = s, lo, hi
        r3["mean_delta_task"] = float(yd[v].mean())
        mat = material(t, yd)
        for name, ind in [("worse", (yd < -1e-9) & mat), ("better", (yd > 1e-9) & mat)]:
            s_, lo, hi = share_ci(ind, v)
            r3[f"halfbeat_share_{name}_than_no_denoising"] = s_
            r3[f"halfbeat_{name}_CI95_low"], r3[f"halfbeat_{name}_CI95_high"] = lo, hi
        b3.append(r3)
write("B2_window_winners.csv", b2)
write("B3_condition_SNR_winner_per_window.csv", b3)
print("done; windows without scored beats:", int((~has_beats).sum()))
