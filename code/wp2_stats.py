"""WP2 statistics across training seeds (full DS2, record 114 on MLII).

usage: python wp2_stats.py PERSEG_ROOT STATS_DIR --seeds 2027 2028 2029 2030 2031

PERSEG_ROOT holds  classical/        (No denoising + 4 classical filters; deterministic, run once)
                   seed<S>_deep/     (the 4 deep models trained with seed S)
STATS_DIR must already hold the per-seed wp1_stats.py outputs in seed<S>/ (used for the stability summary).

Co-primary endpoints: beat macro-F1 and V-beat F1. R-peak F1 is secondary.
Two tests are computed on the same winners (names as in the paper, Methods 2.8.2 and 2.11):
  * PRINCIPAL test = two-level bootstrap, patients AND denoiser seeds resampled (columns "twolevel"). It was made
    the principal test after the first multi-seed results had been seen.
  * SECONDARY test = patient-only bootstrap on seed-mean scores (columns "cluster"), originally planned as primary.
Design:
  * A deep model's score is the MEAN over the seeds of its score (each seed scored on all DS2 beats);
    classical filters have one value.
  * Winner by signal metric (SNR improvement, or PRD) and winner by task are chosen on these seed-mean scores.
  * Loss = task score of task winner - task score of signal winner.
  * Patient-clustered paired bootstrap (records 201 + 202 = one cluster, 22 clusters), B = 5000,
    seed 2027 (identical resamples to wp1_stats.py); one-sided p for loss > 0; Holm across the 16 conditions within
    each endpoint, BH-FDR as a check.
Also: method-level mean, SD (across seeds) and patient-clustered 95% CI of the seed mean for every metric;
clean-through-denoiser and EM-vs-no-denoising checks on seed-mean scores; pooled loss; per-seed stability.
"""
import argparse
import csv
import gzip
import os
from collections import Counter

import numpy as np
from statsmodels.stats.multitest import multipletests

CLASSES = ["N", "S", "V", "F"]
B = 5000
NOISES = ["bw", "ma", "em", "bw+ma+em"]
SNRS = ["-6", "0", "6", "12"]
LABEL = {"bw": "BW", "ma": "MA", "em": "EM", "bw+ma+em": "Mixed", "clean": "Clean"}

ap = argparse.ArgumentParser()
ap.add_argument("perseg")
ap.add_argument("out")
ap.add_argument("--seeds", nargs="+", type=int, required=True)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
SEEDS = a.seeds
NS = len(SEEDS)

# ------------------------------------------------------------------ load
cdir = os.path.join(a.perseg, "classical")
seg_cluster = {}
with open(os.path.join(cdir, "segments.csv")) as f:
    for r in csv.DictReader(f):
        seg_cluster[int(r["seg_idx"])] = r["patient_cluster"]
n_seg = len(seg_cluster)
clusters = sorted(set(seg_cluster.values()))
n_cl = len(clusters)
seg_cl = np.array([clusters.index(seg_cluster[s]) for s in range(n_seg)])

bt_seg, bt_y = [], []
with gzip.open(os.path.join(cdir, "beat_table.csv.gz"), "rt") as f:
    for r in csv.DictReader(f):
        bt_seg.append(int(r["seg_idx"]))
        bt_y.append(CLASSES.index(r["y_true"]))
bt_seg, bt_y = np.array(bt_seg), np.array(bt_y)
beat_cl = seg_cl[bt_seg]
CLASS_COUNTS = np.bincount(bt_y, minlength=4)


def load_dir(d):
    """-> {(noise, snr, method): {'snr': (n_seg,), 'prd': (n_seg,), 'rp': (n_cl,3), 'conf': (n_cl,16)}}"""
    out = {}
    with gzip.open(os.path.join(d, "per_segment_metrics.csv.gz"), "rt") as f:
        rdr = csv.reader(f)
        hdr = next(rdr)
        ix = {h: i for i, h in enumerate(hdr)}
        for r in rdr:
            k = (r[ix["noise"]], r[ix["input_SNR_dB"]], r[ix["method"]])
            e = out.setdefault(k, {"snr": np.zeros(n_seg), "prd": np.zeros(n_seg), "rp_seg": np.zeros((n_seg, 3))})
            s = int(r[ix["seg_idx"]])
            e["snr"][s] = float(r[ix["SNR_imp_dB"]])
            e["prd"][s] = float(r[ix["PRD_%"]])
            e["rp_seg"][s] = [int(r[ix["TP"]]), int(r[ix["FP"]]), int(r[ix["FN"]])]
    for e in out.values():
        rp = np.zeros((n_cl, 3))
        np.add.at(rp, seg_cl, e.pop("rp_seg"))
        e["rp"] = rp
    z = np.load(os.path.join(d, "beat_predictions.npz"))
    for k in z.files:
        nt, snr, m = k.split("|", 2)
        c = np.zeros((n_cl, 16))
        np.add.at(c, (beat_cl, bt_y * 4 + z[k].astype(int)), 1)
        out[(nt, snr, m)]["conf"] = c
    return out


classical = load_dir(cdir)
seeds_data = [load_dir(os.path.join(a.perseg, f"seed{s}_deep")) for s in SEEDS]
CLASSICAL = [m for m in dict.fromkeys(k[2] for k in classical) if m != "No denoising"]
DEEP = list(dict.fromkeys(k[2] for k in seeds_data[0]))
METHODS = CLASSICAL + DEEP


def runs(nt, snr, m):
    """list of per-run dicts: 1 for classical / no denoising, NS for deep."""
    if m in DEEP:
        return [sd[(nt, snr, m)] for sd in seeds_data]
    return [classical[(nt, snr, m)]]


# --------------------------------------------------------------- scoring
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


TASK = {"Beat_macroF1": ("conf", macro_f1), "Beat_F1_V": ("conf", v_f1), "Rpeak_F1": ("rp", f1_counts)}
TNAME = {"Beat_macroF1": "Beat macro-F1", "Beat_F1_V": "V-beat F1", "Rpeak_F1": "R-peak F1",
         "SNR_imp_dB": "SNR improvement (dB)", "PRD_%": "PRD (%)"}
PRIMARY = ("Beat_macroF1", "Beat_F1_V")

rng = np.random.default_rng(2027)                       # same patient resamples as WP1
CL_IDX = rng.integers(0, n_cl, size=(B, n_cl))
W = np.stack([np.bincount(r, minlength=n_cl) for r in CL_IDX]).astype(float)        # (B, n_cl)
SPLITS = [np.random.default_rng(10_000 + i).permutation(n_cl) for i in range(1000)]   # same splits as WP1
SEED_IDX = np.random.default_rng(4242).integers(0, NS, size=(B, NS))
SW = np.stack([np.bincount(r, minlength=NS) for r in SEED_IDX]).astype(float) / NS  # (B, NS) seed weights
CL_SEG_W = W[:, seg_cl]                                  # (B, n_seg) segment weights implied by patient resample


def task_runs(nt, snr, m, tm):
    """per-run observed scores (n_runs,) and per-run bootstrap scores (n_runs, B)."""
    key, f = TASK[tm]
    obs, boot = [], []
    for e in runs(nt, snr, m):
        obs.append(float(f(e[key].sum(0))))
        boot.append(f(W @ e[key]))
    return np.array(obs), np.array(boot)


def sig_runs(nt, snr, m, sm):
    key = "snr" if sm == "SNR_imp_dB" else "prd"
    obs, boot = [], []
    for e in runs(nt, snr, m):
        obs.append(float(e[key].mean()))
        boot.append(CL_SEG_W @ e[key] / CL_SEG_W.sum(1))
    return np.array(obs), np.array(boot)


def seed_mean_boot(boot, two_level=False):
    if boot.shape[0] == 1:
        return boot[0]
    if two_level:
        return (SW * boot.T).sum(1)
    return boot.mean(0)


def write(name, rows):
    with open(os.path.join(a.out, name), "w", newline="") as fo:
        keys = list(dict.fromkeys(k for r in rows for k in r))
        w = csv.DictWriter(fo, fieldnames=keys, restval="")
        w.writeheader()
        w.writerows(rows)


cache_task, cache_sig = {}, {}


def T(nt, snr, m, tm):
    k = (nt, snr, m, tm)
    if k not in cache_task:
        cache_task[k] = task_runs(nt, snr, m, tm)
    return cache_task[k]


def S(nt, snr, m, sm):
    k = (nt, snr, m, sm)
    if k not in cache_sig:
        cache_sig[k] = sig_runs(nt, snr, m, sm)
    return cache_sig[k]


# ------------------------------------------ 1. method-level table: mean, SD across seeds, patient CI
mrows = []
for nt in ["clean"] + NOISES:
    for snr in (["none"] if nt == "clean" else SNRS):
        for m in ["No denoising"] + METHODS:
            row = {"noise": LABEL[nt], "input_SNR_dB": "" if nt == "clean" else snr, "method": m,
                   "family": "deep" if m in DEEP else ("none" if m == "No denoising" else "classical"),
                   "n_runs": len(runs(nt, snr, m))}
            metrics = [("SNR_imp_dB", "sig"), ("PRD_%", "sig")] if nt != "clean" else [("PRD_%", "sig")]
            metrics += [(tm, "task") for tm in TASK]
            for met, kind in metrics:
                obs, boot = S(nt, snr, m, met) if kind == "sig" else T(nt, snr, m, met)
                mb = seed_mean_boot(boot)
                row[f"{met}_mean"] = float(obs.mean())
                row[f"{met}_SD_seeds"] = float(obs.std(ddof=1)) if len(obs) > 1 else ""
                row[f"{met}_min_seed"] = float(obs.min())
                row[f"{met}_max_seed"] = float(obs.max())
                row[f"{met}_CI95_low"] = float(np.percentile(mb, 2.5))
                row[f"{met}_CI95_high"] = float(np.percentile(mb, 97.5))
            mrows.append(row)
write("method_scores_mean_sd_ci_fullDS2.csv", mrows)

# ------------------------------------------------ 2. primary: winner loss on seed-mean scores
wrows = []
for sm in ("SNR_imp_dB", "PRD_%"):
    for tm in TASK:
        fam = []
        for nt in NOISES:
            for snr in SNRS:
                sgn = 1 if sm == "SNR_imp_dB" else -1
                sc_sig = {m: sgn * S(nt, snr, m, sm)[0].mean() for m in METHODS}
                sc_task = {m: T(nt, snr, m, tm)[0].mean() for m in METHODS}
                bs = max(sc_sig, key=sc_sig.get)
                bt = max(sc_task, key=sc_task.get)
                ties = [m for m in METHODS if sc_task[m] >= sc_task[bt] - 1e-4]
                loss = float(sc_task[bt] - sc_task[bs])
                d1 = seed_mean_boot(T(nt, snr, bt, tm)[1]) - seed_mean_boot(T(nt, snr, bs, tm)[1])
                d2 = seed_mean_boot(T(nt, snr, bt, tm)[1], True) - seed_mean_boot(T(nt, snr, bs, tm)[1], True)
                same = bs in ties
                p1 = 1.0 if same else float((1 + np.sum(d1 <= 0)) / (B + 1))
                p2 = 1.0 if same else float((1 + np.sum(d2 <= 0)) / (B + 1))
                # per-seed loss with the seed-mean winners fixed (shows seed-to-seed spread of the loss)
                ob_t, ob_s = T(nt, snr, bt, tm)[0], T(nt, snr, bs, tm)[0]
                per_seed = np.broadcast_to(ob_t, (NS,)) - np.broadcast_to(ob_s, (NS,))
                # split-half winner-selection check (sensitivity): pick winners on 11 patients, measure loss on the other 11
                key, f = TASK[tm]
                skey = "snr" if sm == "SNR_imp_dB" else "prd"
                cv_fixed, cv_both = [], []
                for perm in SPLITS:
                    A_, B_ = perm[: n_cl // 2], perm[n_cl // 2:]
                    tA = {m: np.mean([f(e[key][A_].sum(0)) for e in runs(nt, snr, m)]) for m in METHODS}
                    tB = {m: np.mean([f(e[key][B_].sum(0)) for e in runs(nt, snr, m)]) for m in METHODS}
                    segA = np.isin(seg_cl, A_)
                    sA = {m: sgn * np.mean([e[skey][segA].mean() for e in runs(nt, snr, m)]) for m in METHODS}
                    wt = max(tA, key=tA.get)
                    cv_fixed.append(tB[wt] - tB[bs])                    # signal winner from all patients (as WP1)
                    cv_both.append(tB[wt] - tB[max(sA, key=sA.get)])   # both winners chosen on half A
                cv_fixed, cv_both = np.array(cv_fixed), np.array(cv_both)
                fam.append({"signal_metric": sm, "task_metric": tm, "noise": LABEL[nt], "input_SNR_dB": snr,
                            "best_by_signal": bs, "best_by_task": " / ".join(ties), "same_winner": same,
                            "task_score_signal_winner": float(sc_task[bs]), "task_score_task_winner": float(sc_task[bt]),
                            "loss": loss, "loss_SD_seeds": float(per_seed.std(ddof=1)),
                            "loss_min_seed": float(per_seed.min()), "loss_max_seed": float(per_seed.max()),
                            "cluster_CI95_low": float(np.percentile(d1, 2.5)),
                            "cluster_CI95_high": float(np.percentile(d1, 97.5)), "p_one_sided": p1,
                            "twolevel_CI95_low": float(np.percentile(d2, 2.5)),
                            "twolevel_CI95_high": float(np.percentile(d2, 97.5)), "p_one_sided_twolevel": p2,
                            "cv_loss_mean": float(cv_fixed.mean()), "cv_loss_frac_positive": float(np.mean(cv_fixed > 0)),
                            "cv_loss_bothhalf_mean": float(cv_both.mean()),
                            "cv_loss_bothhalf_frac_positive": float(np.mean(cv_both > 0))})
        for pk, sfx in (("p_one_sided", ""), ("p_one_sided_twolevel", "_twolevel")):
            p = np.array([r[pk] for r in fam])
            holm, bh = multipletests(p, method="holm")[1], multipletests(p, method="fdr_bh")[1]
            for r, h, q in zip(fam, holm, bh):
                r[f"p_holm{sfx}"], r[f"q_fdr_bh{sfx}"] = float(h), float(q)
                r[f"significant_holm{sfx}"] = (not r["same_winner"]) and h < 0.05
                if not sfx:
                    r["significant_unadjusted"] = (not r["same_winner"]) and r["p_one_sided"] < 0.05
                    r["significant_fdr"] = (not r["same_winner"]) and q < 0.05
        wrows += fam
write("winner_loss_seedmean_fullDS2.csv", wrows)

# ---------------------------------------------------------------- 3. pooled loss (post hoc)
prows = []
for sm in ("SNR_imp_dB", "PRD_%"):
    for tm in TASK:
        fam = [r for r in wrows if r["signal_metric"] == sm and r["task_metric"] == tm]
        for name, sel in [("all 16 conditions", lambda r: True),
                          ("BW and MA (8)", lambda r: r["noise"] in ("BW", "MA")),
                          ("EM and Mixed (8)", lambda r: r["noise"] in ("EM", "Mixed"))]:
            bl, bl2, ob = [], [], []
            for r in fam:
                if not sel(r):
                    continue
                nt = {v: k for k, v in LABEL.items()}[r["noise"]]
                bt = r["best_by_task"].split(" / ")[0]
                bl.append(seed_mean_boot(T(nt, r["input_SNR_dB"], bt, tm)[1])
                          - seed_mean_boot(T(nt, r["input_SNR_dB"], r["best_by_signal"], tm)[1]))
                bl2.append(seed_mean_boot(T(nt, r["input_SNR_dB"], bt, tm)[1], True)
                           - seed_mean_boot(T(nt, r["input_SNR_dB"], r["best_by_signal"], tm)[1], True))
                ob.append(r["loss"])
            bm = np.mean(bl, axis=0)
            bm2 = np.mean(bl2, axis=0)
            prows.append({"signal_metric": sm, "task_metric": tm, "conditions": name, "mean_loss": float(np.mean(ob)),
                          "cluster_CI95_low": float(np.percentile(bm, 2.5)),
                          "cluster_CI95_high": float(np.percentile(bm, 97.5)),
                          "p_one_sided": float((1 + np.sum(bm <= 0)) / (B + 1)),
                          "twolevel_CI95_low": float(np.percentile(bm2, 2.5)),
                          "twolevel_CI95_high": float(np.percentile(bm2, 97.5)),
                          "p_one_sided_twolevel": float((1 + np.sum(bm2 <= 0)) / (B + 1))})
write("pooled_loss_seedmean_fullDS2.csv", prows)

# ------------------------------------------- 4. clean-through-denoiser (seed-mean), vs unprocessed clean
crows = []
for tm in TASK:
    part = []
    ref_obs, ref_boot = T("clean", "none", "No denoising", tm)
    for m in METHODS:
        obs, boot = T("clean", "none", m, tm)
        d = seed_mean_boot(boot) - ref_boot[0]
        part.append({"task_metric": tm, "method": m, "score_mean": float(obs.mean()),
                     "score_SD_seeds": float(obs.std(ddof=1)) if len(obs) > 1 else "",
                     "score_clean_unprocessed": float(ref_obs[0]), "change": float(obs.mean() - ref_obs[0]),
                     "change_min_seed": float(obs.min() - ref_obs[0]), "change_max_seed": float(obs.max() - ref_obs[0]),
                     "cluster_CI95_low": float(np.percentile(d, 2.5)), "cluster_CI95_high": float(np.percentile(d, 97.5)),
                     "p_two_sided": float(min(1, 2 * min((1 + np.sum(d <= 0)) / (B + 1), (1 + np.sum(d >= 0)) / (B + 1))))})
    p = np.array([r["p_two_sided"] for r in part])
    for r, h in zip(part, multipletests(p, method="holm")[1]):
        r.update(p_holm=float(h), significant_holm=h < 0.05)
    crows += part
write("clean_through_denoiser_seedmean_fullDS2.csv", crows)

# --------------------------------------------- 5. EM noise: each method vs no denoising (seed-mean)
erows = []
for snr in SNRS:
    for tm in TASK:
        b_obs, b_boot = T("em", snr, "No denoising", tm)
        for m in METHODS:
            obs, boot = T("em", snr, m, tm)
            d = seed_mean_boot(boot) - b_boot[0]
            erows.append({"input_SNR_dB": snr, "task_metric": tm, "method": m,
                          "SNR_imp_dB_mean": float(S("em", snr, m, "SNR_imp_dB")[0].mean()),
                          "score_mean": float(obs.mean()), "score_SD_seeds": float(obs.std(ddof=1)) if len(obs) > 1 else "",
                          "score_no_denoising": float(b_obs[0]), "change": float(obs.mean() - b_obs[0]),
                          "change_min_seed": float(obs.min() - b_obs[0]), "change_max_seed": float(obs.max() - b_obs[0]),
                          "cluster_CI95_low": float(np.percentile(d, 2.5)), "cluster_CI95_high": float(np.percentile(d, 97.5)),
                          "p_two_sided": float(min(1, 2 * min((1 + np.sum(d <= 0)) / (B + 1), (1 + np.sum(d >= 0)) / (B + 1))))})
write("em_vs_no_denoising_seedmean_fullDS2.csv", erows)

# ------------------------------------------- 6. per-seed stability (from wp1_stats.py run on each seed)
per_seed = {}
for s in SEEDS:
    with open(os.path.join(a.out, f"seed{s}", f"winner_loss_clustered_seed{s}.csv")) as f:
        per_seed[s] = list(csv.DictReader(f))
srows, cond_rows = [], []
for sm in ("SNR_imp_dB", "PRD_%"):
    for tm in TASK:
        counts = {"different_winner": [], "unadjusted": [], "holm": [], "fdr": []}
        for s in SEEDS:
            fam = [r for r in per_seed[s] if r["signal_metric"] == sm and r["task_metric"] == tm]
            counts["different_winner"].append(sum(r["same_winner"] == "False" for r in fam))
            counts["unadjusted"].append(sum(r["cluster_significant_unadjusted"] == "True" for r in fam))
            counts["holm"].append(sum(r["significant_holm"] == "True" for r in fam))
            counts["fdr"].append(sum(r["significant_fdr"] == "True" for r in fam))
        prim = [r for r in wrows if r["signal_metric"] == sm and r["task_metric"] == tm]
        row = {"signal_metric": sm, "task_metric": tm}
        for k, v in counts.items():
            row[f"{k}_per_seed"] = " ".join(map(str, v))
            row[f"{k}_mean"] = float(np.mean(v))
            row[f"{k}_SD"] = float(np.std(v, ddof=1))
        row["seedmean_different_winner"] = sum(not r["same_winner"] for r in prim)
        row["seedmean_holm"] = sum(r["significant_holm"] for r in prim)
        row["seedmean_holm_twolevel"] = sum(r["significant_holm_twolevel"] for r in prim)
        row["seedmean_fdr"] = sum(r["significant_fdr"] for r in prim)
        row["holm_twolevel_unadjusted"] = sum((not r["same_winner"]) and r["p_one_sided_twolevel"] < 0.05 for r in prim)
        dw = [r for r in prim if not r["same_winner"]]
        row["cv_loss_mean_over_diffwinner_conditions"] = float(np.mean([r["cv_loss_mean"] for r in dw])) if dw else ""
        row["naive_loss_mean_over_diffwinner_conditions"] = float(np.mean([r["loss"] for r in dw])) if dw else ""
        row["cv_conditions_mean_positive"] = sum(r["cv_loss_mean"] > 0 for r in dw)
        srows.append(row)
        for nt in NOISES:
            for snr in SNRS:
                rs = [next(r for r in per_seed[s] if r["signal_metric"] == sm and r["task_metric"] == tm
                           and r["noise"] == LABEL[nt] and r["input_SNR_dB"] == snr) for s in SEEDS]
                pr = next(r for r in prim if r["noise"] == LABEL[nt] and r["input_SNR_dB"] == snr)
                bs_c, bt_c = Counter(r["best_by_signal"] for r in rs), Counter(r["best_by_task"].split(" / ")[0] for r in rs)
                losses = np.array([float(r["loss"]) for r in rs])
                cond_rows.append({"signal_metric": sm, "task_metric": tm, "noise": LABEL[nt], "input_SNR_dB": snr,
                                  "signal_winner_counts": "; ".join(f"{k} x{v}" for k, v in bs_c.most_common()),
                                  "task_winner_counts": "; ".join(f"{k} x{v}" for k, v in bt_c.most_common()),
                                  "n_seeds_different_winner": sum(r["same_winner"] == "False" for r in rs),
                                  "per_seed_loss_mean": float(losses.mean()), "per_seed_loss_SD": float(losses.std(ddof=1)),
                                  "per_seed_loss_min": float(losses.min()), "per_seed_loss_max": float(losses.max()),
                                  "n_seeds_significant_holm": sum(r["significant_holm"] == "True" for r in rs),
                                  "seedmean_loss": pr["loss"], "seedmean_p_holm": pr["p_holm"],
                                  "seedmean_significant_holm": pr["significant_holm"]})
write("seed_stability_counts_fullDS2.csv", srows)
write("seed_stability_per_condition_fullDS2.csv", cond_rows)

# ------------------------------------------------------------------------- summary
print(f"WP2 full DS2: {n_seg} segments, {n_cl} patient clusters, seeds {SEEDS}, beats {dict(zip(CLASSES, CLASS_COUNTS.tolist()))}")
print("methods:", METHODS)
for r in srows:
    print(f"{r['signal_metric']:>10} vs {TNAME[r['task_metric']]:<14} seed-mean: diff winner {r['seedmean_different_winner']:2d}/16, "
          f"Holm {r['seedmean_holm']:2d} (two-level {r['seedmean_holm_twolevel']:2d}), FDR {r['seedmean_fdr']:2d} | per seed Holm "
          f"[{r['holm_per_seed']}] mean {r['holm_mean']:.1f} SD {r['holm_SD']:.1f}")
for r in prows:
    print(f"pooled {r['signal_metric']:>10} {TNAME[r['task_metric']]:<14} {r['conditions']:<18} loss {r['mean_loss']:.4f} "
          f"[{r['cluster_CI95_low']:.4f}, {r['cluster_CI95_high']:.4f}] p={r['p_one_sided']:.4f} | two-level "
          f"[{r['twolevel_CI95_low']:.4f}, {r['twolevel_CI95_high']:.4f}] p={r['p_one_sided_twolevel']:.4f}")
