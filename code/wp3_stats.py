"""WP3 statistics: is the SNR-winner vs task-winner result the same with a 1D-CNN beat classifier?

usage: python wp3_stats.py WP2_PERSEG CNN_PREDS.npz WP2_STATS OUT --den-seeds 2027 ... --cnn-seeds 2027 2028 2029

WP2_PERSEG : WP2 per_segment/ (classical/ and seed<S>_deep/): segments, beat table, signal metrics, R-peak counts
CNN_PREDS  : merged run_cnn_eval.py output, keys 'clf|noise|snr|method|denoiser_seed'
WP2_STATS  : WP2 statistics/ (RF winner-loss table, for the RF vs CNN comparison)

Design (same as the frozen WP2 v2 analysis, with the CNN in place of the random forest):
  * Every (CNN seed c, denoiser seed s) pair is one run. Deep denoisers have NC x NS runs, classical filters and
    'No denoising' have NC runs (the CNN seed still varies). A method's beat score = mean over its runs.
  * Signal metrics (SNR improvement, PRD) and R-peak F1 do not depend on the classifier: taken from WP2 unchanged,
    so the signal winner is the WP2 signal winner.
  * Winners (signal and task) are chosen on run-mean scores over all patients; task ties within 1e-4.
  * PRINCIPAL test: paired bootstrap resampling patients (22 clusters, 201+202 merged; WP1/WP2 draws,
    default_rng(2027)), denoiser seeds (WP2 draws, default_rng(4242)) and CNN seeds (default_rng(4343)) with
    replacement; the same draw is applied to both methods. One-sided p for loss > 0, Holm across the 16
    conditions within each endpoint (BH-FDR as a check).
  * SECONDARY: patient-only bootstrap on run-mean scores (conditional on the trained models).
  * Sensitivity: each CNN seed alone (WP2 v2 design with that CNN: patient + denoiser-seed two-level and
    patient-only), and split-half winner selection (WP2 splits, default_rng(10000+i), 1000 splits).
"""
import argparse
import csv
import gzip
import os

import numpy as np
from scipy.stats import kendalltau
from statsmodels.stats.multitest import multipletests

CLASSES = ["N", "S", "V", "F"]
B = 5000
NOISES = ["bw", "ma", "em", "bw+ma+em"]
SNRS = ["-6", "0", "6", "12"]
LABEL = {"bw": "BW", "ma": "MA", "em": "EM", "bw+ma+em": "Mixed", "clean": "Clean"}
INV = {v: k for k, v in LABEL.items()}

ap = argparse.ArgumentParser()
ap.add_argument("perseg"); ap.add_argument("preds"); ap.add_argument("wp2stats"); ap.add_argument("out")
ap.add_argument("--den-seeds", nargs="+", type=int, required=True)
ap.add_argument("--cnn-seeds", nargs="+", type=int, required=True)
ap.add_argument("--clf-prefix", default="cnnv1_")
ap.add_argument("--paired-runs", action="store_true",
                help="matched-preprocessing CNNs: deep denoiser seed s is paired with CNN seed s (one run per seed); "
                     "the bootstrap then resamples the paired seed index once")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
DS, CS = a.den_seeds, a.cnn_seeds
NS, NC = len(DS), len(CS)
if a.paired_runs:
    assert DS == CS, "paired runs need the same denoiser and CNN seeds"

# ------------------------------------------------------------------ load (as wp2_stats.py)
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


def load_metrics(d):
    out = {}
    with gzip.open(os.path.join(d, "per_segment_metrics.csv.gz"), "rt") as f:
        rdr = csv.reader(f)
        ix = {h: i for i, h in enumerate(next(rdr))}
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
    return out


classical = load_metrics(cdir)
seeds_data = {s: load_metrics(os.path.join(a.perseg, f"seed{s}_deep")) for s in DS}
CLASSICAL = [m for m in dict.fromkeys(k[2] for k in classical) if m != "No denoising"]
DEEP = list(dict.fromkeys(k[2] for k in seeds_data[DS[0]]))
METHODS = CLASSICAL + DEEP

P = np.load(a.preds)
CONF = {}
for k in P.files:
    clf, nt, snr, m, ds = k.split("|")
    if not clf.startswith(a.clf_prefix):
        continue
    c = np.zeros((n_cl, 16))
    np.add.at(c, (beat_cl, bt_y * 4 + P[k].astype(int)), 1)
    CONF[(int(clf[len(a.clf_prefix):]), nt, snr, m, ds)] = c
CONF_RF = {}   # random forest (WP2) on the same outputs, from the frozen WP2 predictions (re-run verified identical)
for ds, d in [("none", "classical")] + [(str(s), f"seed{s}_deep") for s in DS]:
    z = np.load(os.path.join(a.perseg, d, "beat_predictions.npz"))
    for k in z.files:
        nt, snr, m = k.split("|", 2)
        c = np.zeros((n_cl, 16))
        np.add.at(c, (beat_cl, bt_y * 4 + z[k].astype(int)), 1)
        CONF_RF[(nt, snr, m, ds)] = c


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


def class_f1(k):
    def f(conf):
        c = conf.reshape(conf.shape[:-1] + (4, 4))
        return 2 * c[..., k, k] / np.maximum(c[..., k, :].sum(-1) + c[..., :, k].sum(-1), 1e-12)
    return f


TASK = {"Beat_macroF1": macro_f1, "Beat_F1_V": v_f1}
EXTRA = {"Beat_F1_N": class_f1(0), "Beat_F1_S": class_f1(1), "Beat_F1_F": class_f1(3)}
TNAME = {"Beat_macroF1": "Beat macro-F1", "Beat_F1_V": "V-beat F1"}

rng = np.random.default_rng(2027)                                  # WP1/WP2 patient draws
CL_IDX = rng.integers(0, n_cl, size=(B, n_cl))
W = np.stack([np.bincount(r, minlength=n_cl) for r in CL_IDX]).astype(float)
SPLITS = [np.random.default_rng(10_000 + i).permutation(n_cl) for i in range(1000)]
SWD = np.stack([np.bincount(r, minlength=NS) for r in np.random.default_rng(4242).integers(0, NS, (B, NS))]) / NS
SWC = np.stack([np.bincount(r, minlength=NC) for r in np.random.default_rng(4343).integers(0, NC, (B, NC))]) / NC
CL_SEG_W = W[:, seg_cl]


def runs(nt, snr, m, cnn=None):
    """list of (conf, c_index, s_index or None). cnn=None: all CNN seeds; else that CNN seed only."""
    cs = range(NC) if cnn is None else [CS.index(cnn)]
    if a.paired_runs and m in DEEP:
        return [(CONF[(CS[ci], nt, snr, m, str(CS[ci]))], ci, None) for ci in cs]
    if m in DEEP:
        return [(CONF[(CS[ci], nt, snr, m, str(s))], ci, si) for ci in cs for si, s in enumerate(DS)]
    return [(CONF[(CS[ci], nt, snr, m, "none")], ci, None) for ci in cs]


cache = {}


def T(nt, snr, m, tm, cnn=None):
    """observed per-run scores, per-run bootstrap scores (n_runs, B), run weights for each bootstrap level."""
    k = (nt, snr, m, tm, cnn)
    if k not in cache:
        f = TASK.get(tm) or EXTRA[tm]
        rr = runs(nt, snr, m, cnn)
        obs = np.array([float(f(c.sum(0))) for c, _, _ in rr])
        boot = np.array([f(W @ c) for c, _, _ in rr])
        # two-level weights per run: CNN-seed weight x denoiser-seed weight (classical: CNN-seed weight only)
        w3 = np.array([(SWC[:, ci] if cnn is None else np.ones(B)) * (SWD[:, si] if si is not None else 1.0)
                       for _, ci, si in rr])
        w3 = w3 / w3.sum(0, keepdims=True)
        cache[k] = (obs, boot, w3)
    return cache[k]


def mean_boot(t, multilevel):
    obs, boot, w3 = t
    return (w3 * boot).sum(0) if multilevel else boot.mean(0)


def S(nt, snr, m, sm):
    key = "snr" if sm == "SNR_imp_dB" else "prd"
    es = [seeds_data[s][(nt, snr, m)] for s in DS] if m in DEEP else [classical[(nt, snr, m)]]
    return np.mean([e[key].mean() for e in es])


def write(name, rows):
    with open(os.path.join(a.out, name), "w", newline="") as fo:
        keys = list(dict.fromkeys(k for r in rows for k in r))
        w = csv.DictWriter(fo, fieldnames=keys, restval="")
        w.writeheader()
        w.writerows(rows)


def pval(d):
    return float((1 + np.sum(d <= 0)) / (B + 1))


def p2(d):
    return float(min(1, 2 * min((1 + np.sum(d <= 0)) / (B + 1), (1 + np.sum(d >= 0)) / (B + 1))))


# ------------------------------------------------ 1. method-level scores (mean, SD over runs / CNN seeds, CI)
mrows = []
for nt in ["clean"] + NOISES:
    for snr in (["none"] if nt == "clean" else SNRS):
        for m in ["No denoising"] + METHODS:
            row = {"noise": LABEL[nt], "input_SNR_dB": "" if nt == "clean" else snr, "method": m,
                   "family": "deep" if m in DEEP else ("none" if m == "No denoising" else "classical"),
                   "n_runs": len(runs(nt, snr, m))}
            if nt != "clean":
                row["SNR_imp_dB_mean"] = float(S(nt, snr, m, "SNR_imp_dB"))
                row["PRD_%_mean"] = float(S(nt, snr, m, "PRD_%"))
            for tm in list(TASK) + list(EXTRA):
                t = T(nt, snr, m, tm)
                obs = t[0]
                per_cnn = np.array([T(nt, snr, m, tm, c)[0].mean() for c in CS])
                mb = mean_boot(t, False)
                row[f"{tm}_mean"] = float(obs.mean())
                row[f"{tm}_SD_CNNseeds"] = float(per_cnn.std(ddof=1))
                row[f"{tm}_SD_allruns"] = float(obs.std(ddof=1))
                row[f"{tm}_min_run"], row[f"{tm}_max_run"] = float(obs.min()), float(obs.max())
                row[f"{tm}_CI95_low"], row[f"{tm}_CI95_high"] = float(np.percentile(mb, 2.5)), float(np.percentile(mb, 97.5))
                if tm in TASK:   # RF on the same outputs (reproduction of WP2, for the side-by-side)
                    if m in DEEP:
                        rf = np.mean([float((TASK[tm])(CONF_RF[(nt, snr, m, str(s))].sum(0))) for s in DS])
                    else:
                        rf = float(TASK[tm](CONF_RF[(nt, snr, m, "none")].sum(0)))
                    row[f"{tm}_RF"] = rf
            mrows.append(row)
write("method_scores_cnn_fullDS2.csv", mrows)


# ------------------------------------------------ 2. winner loss (principal = three-level bootstrap)
def winner_loss(cnn=None):
    rows = []
    for sm in ("SNR_imp_dB", "PRD_%"):
        sgn = 1 if sm == "SNR_imp_dB" else -1
        for tm in TASK:
            fam = []
            for nt in NOISES:
                for snr in SNRS:
                    sc_sig = {m: sgn * S(nt, snr, m, sm) for m in METHODS}
                    sc_task = {m: T(nt, snr, m, tm, cnn)[0].mean() for m in METHODS}
                    bs = max(sc_sig, key=sc_sig.get)
                    bt = max(sc_task, key=sc_task.get)
                    ties = [m for m in METHODS if sc_task[m] >= sc_task[bt] - 1e-4]
                    same = bs in ties
                    tb, ts = T(nt, snr, bt, tm, cnn), T(nt, snr, bs, tm, cnn)
                    d1 = mean_boot(tb, False) - mean_boot(ts, False)
                    d2 = mean_boot(tb, True) - mean_boot(ts, True)
                    pp1 = 1.0 if same else pval(d1)
                    pp2 = 1.0 if same else pval(d2)
                    r = {"cnn_seed": "all" if cnn is None else cnn, "signal_metric": sm, "task_metric": tm,
                         "noise": LABEL[nt], "input_SNR_dB": snr, "best_by_signal": bs, "best_by_task": " / ".join(ties),
                         "same_winner": same, "task_score_signal_winner": float(sc_task[bs]),
                         "task_score_task_winner": float(sc_task[bt]), "loss": float(sc_task[bt] - sc_task[bs]),
                         "principal_CI95_low": float(np.percentile(d2, 2.5)), "principal_CI95_high": float(np.percentile(d2, 97.5)),
                         "p_one_sided_principal": pp2,
                         "patient_CI95_low": float(np.percentile(d1, 2.5)), "patient_CI95_high": float(np.percentile(d1, 97.5)),
                         "p_one_sided_patient": pp1}
                    if cnn is None:
                        pc = np.array([T(nt, snr, bt, tm, c)[0].mean() - T(nt, snr, bs, tm, c)[0].mean() for c in CS])
                        r.update(loss_per_cnn_seed=" ".join(f"{x:.4f}" for x in pc), loss_SD_CNNseeds=float(pc.std(ddof=1)))
                        cvf, cvb = [], []
                        skey = "snr" if sm == "SNR_imp_dB" else "prd"
                        f = TASK[tm]
                        for perm in SPLITS:
                            A_, B_ = perm[: n_cl // 2], perm[n_cl // 2:]
                            tA = {m: np.mean([f(c[A_].sum(0)) for c, _, _ in runs(nt, snr, m)]) for m in METHODS}
                            tB = {m: np.mean([f(c[B_].sum(0)) for c, _, _ in runs(nt, snr, m)]) for m in METHODS}
                            segA = np.isin(seg_cl, A_)
                            es = lambda m: [seeds_data[s][(nt, snr, m)] for s in DS] if m in DEEP else [classical[(nt, snr, m)]]
                            sA = {m: sgn * np.mean([e[skey][segA].mean() for e in es(m)]) for m in METHODS}
                            wt = max(tA, key=tA.get)
                            cvf.append(tB[wt] - tB[bs])
                            cvb.append(tB[wt] - tB[max(sA, key=sA.get)])
                        r.update(cv_loss_mean=float(np.mean(cvf)), cv_loss_frac_positive=float(np.mean(np.array(cvf) > 0)),
                                 cv_loss_bothhalf_mean=float(np.mean(cvb)),
                                 cv_loss_bothhalf_frac_positive=float(np.mean(np.array(cvb) > 0)))
                    fam.append(r)
            for pk, sfx in (("p_one_sided_principal", "_principal"), ("p_one_sided_patient", "_patient")):
                p = np.array([r[pk] for r in fam])
                holm, bh = multipletests(p, method="holm")[1], multipletests(p, method="fdr_bh")[1]
                for r, h, q in zip(fam, holm, bh):
                    r[f"p_holm{sfx}"], r[f"q_fdr{sfx}"] = float(h), float(q)
                    r[f"significant_holm{sfx}"] = (not r["same_winner"]) and h < 0.05
                    r[f"significant_fdr{sfx}"] = (not r["same_winner"]) and q < 0.05
            rows += fam
    return rows


wrows = winner_loss()
write("winner_loss_cnn_fullDS2.csv", wrows)
per_cnn = []
for c in CS:
    per_cnn += winner_loss(c)
write("winner_loss_per_cnn_seed_fullDS2.csv", per_cnn)

# ---------------------------------------------------------------- 3. pooled loss (post hoc)
prows = []
for sm in ("SNR_imp_dB", "PRD_%"):
    for tm in TASK:
        fam = [r for r in wrows if r["signal_metric"] == sm and r["task_metric"] == tm]
        for name, sel in [("all 16 conditions", lambda r: True), ("BW and MA (8)", lambda r: r["noise"] in ("BW", "MA")),
                          ("EM and Mixed (8)", lambda r: r["noise"] in ("EM", "Mixed"))]:
            b1, b2, ob = [], [], []
            for r in fam:
                if not sel(r):
                    continue
                nt, snr, bt = INV[r["noise"]], r["input_SNR_dB"], r["best_by_task"].split(" / ")[0]
                tb, ts = T(nt, snr, bt, tm), T(nt, snr, r["best_by_signal"], tm)
                b1.append(mean_boot(tb, False) - mean_boot(ts, False))
                b2.append(mean_boot(tb, True) - mean_boot(ts, True))
                ob.append(r["loss"])
            m1, m2 = np.mean(b1, 0), np.mean(b2, 0)
            prows.append({"signal_metric": sm, "task_metric": tm, "conditions": name, "mean_loss": float(np.mean(ob)),
                          "principal_CI95_low": float(np.percentile(m2, 2.5)), "principal_CI95_high": float(np.percentile(m2, 97.5)),
                          "p_one_sided_principal": pval(m2),
                          "patient_CI95_low": float(np.percentile(m1, 2.5)), "patient_CI95_high": float(np.percentile(m1, 97.5)),
                          "p_one_sided_patient": pval(m1)})
write("pooled_loss_cnn_fullDS2.csv", prows)

# ------------------------------------------- 4. clean-through-denoiser and 5. EM vs no denoising
crows, erows = [], []
for tm in TASK:
    part = []
    ref = T("clean", "none", "No denoising", tm)
    for m in METHODS:
        t = T("clean", "none", m, tm)
        d = mean_boot(t, True) - mean_boot(ref, True)
        part.append({"task_metric": tm, "method": m, "score_mean": float(t[0].mean()),
                     "score_clean_unprocessed": float(ref[0].mean()), "change": float(t[0].mean() - ref[0].mean()),
                     "principal_CI95_low": float(np.percentile(d, 2.5)), "principal_CI95_high": float(np.percentile(d, 97.5)),
                     "p_two_sided": p2(d)})
    for r, h in zip(part, multipletests([r["p_two_sided"] for r in part], method="holm")[1]):
        r.update(p_holm=float(h), significant_holm=h < 0.05)
    crows += part
    for snr in SNRS:
        b = T("em", snr, "No denoising", tm)
        for m in METHODS:
            t = T("em", snr, m, tm)
            d = mean_boot(t, True) - mean_boot(b, True)
            erows.append({"input_SNR_dB": snr, "task_metric": tm, "method": m, "score_mean": float(t[0].mean()),
                          "score_no_denoising": float(b[0].mean()), "change": float(t[0].mean() - b[0].mean()),
                          "principal_CI95_low": float(np.percentile(d, 2.5)), "principal_CI95_high": float(np.percentile(d, 97.5)),
                          "p_two_sided": p2(d)})
write("clean_through_denoiser_cnn_fullDS2.csv", crows)
write("em_vs_no_denoising_cnn_fullDS2.csv", erows)

# ------------------------------------------- 5b. loss bootstrap arrays (for direct paired comparisons between classifiers)
def rf_T(nt, snr, m, tm):
    """RF (WP2 v2 design): per-run bootstrap scores and denoiser-seed weights."""
    f = TASK[tm]
    rr = [(CONF_RF[(nt, snr, m, str(s))], si) for si, s in enumerate(DS)] if m in DEEP else [(CONF_RF[(nt, snr, m, "none")], None)]
    obs = np.array([float(f(c.sum(0))) for c, _ in rr])
    boot = np.array([f(W @ c) for c, _ in rr])
    w2 = np.array([SWD[:, si] if si is not None else np.ones(B) for _, si in rr])
    return obs, boot, w2 / w2.sum(0, keepdims=True)


LB = {}
for r in wrows:
    nt, snr = INV[r["noise"]], r["input_SNR_dB"]
    k = f"{r['signal_metric']}|{r['task_metric']}|{nt}|{snr}"
    bt = r["best_by_task"].split(" / ")[0]
    LB["cnn|" + k] = mean_boot(T(nt, snr, bt, r["task_metric"]), True) - mean_boot(T(nt, snr, r["best_by_signal"], r["task_metric"]), True)
    LB["cnnobs|" + k] = np.array([r["loss"]])
_rf = {(r["signal_metric"], r["task_metric"], r["noise"], r["input_SNR_dB"]): r
       for r in csv.DictReader(open(os.path.join(a.wp2stats, "winner_loss_seedmean_fullDS2.csv")))}
for (sm, tm, noise, snr), r in _rf.items():
    if tm not in TASK:
        continue
    nt = INV[noise]
    k = f"{sm}|{tm}|{nt}|{snr}"
    bt = r["best_by_task"].split(" / ")[0]
    tb, ts = rf_T(nt, snr, bt, tm), rf_T(nt, snr, r["best_by_signal"], tm)
    LB["rf|" + k] = (tb[2] * tb[1]).sum(0) - (ts[2] * ts[1]).sum(0)
    LB["rfobs|" + k] = np.array([float(r["loss"])])
np.savez_compressed(os.path.join(a.out, "loss_bootstrap_principal.npz"), **LB)

# ------------------------------------------- 6. RF vs CNN: same winners? same ranking?
rf_rows = {(r["signal_metric"], r["task_metric"], r["noise"], r["input_SNR_dB"]): r
           for r in csv.DictReader(open(os.path.join(a.wp2stats, "winner_loss_seedmean_fullDS2.csv")))}
mscore = {(r["noise"], r["input_SNR_dB"], r["method"]): r for r in mrows}
crow = []
for r in wrows:
    if r["signal_metric"] != "SNR_imp_dB":
        continue
    rf = rf_rows[(r["signal_metric"], r["task_metric"], r["noise"], r["input_SNR_dB"])]
    tm = r["task_metric"]
    cnn_s = [mscore[(r["noise"], r["input_SNR_dB"], m)][f"{tm}_mean"] for m in METHODS]
    rf_s = [mscore[(r["noise"], r["input_SNR_dB"], m)][f"{tm}_RF"] for m in METHODS]
    crow.append({"task_metric": tm, "noise": r["noise"], "input_SNR_dB": r["input_SNR_dB"],
                 "signal_winner": r["best_by_signal"], "rf_task_winner": rf["best_by_task"], "cnn_task_winner": r["best_by_task"],
                 "same_task_winner_rf_cnn": bool(set(rf["best_by_task"].split(" / ")) & set(r["best_by_task"].split(" / "))),
                 "rf_same_winner": rf["same_winner"], "cnn_same_winner": r["same_winner"],
                 "rf_loss": float(rf["loss"]), "cnn_loss": r["loss"],
                 "rf_sig_holm_principal": rf["significant_holm_twolevel"], "cnn_sig_holm_principal": r["significant_holm_principal"],
                 "kendall_tau_rf_vs_cnn_ranking": float(kendalltau(rf_s, cnn_s)[0])})
write("rf_vs_cnn_per_condition_fullDS2.csv", crow)

# ------------------------------------------------------------------------- summary
print(f"WP3 full DS2: {n_seg} segments, {n_cl} clusters, denoiser seeds {DS}, CNN seeds {CS}; methods {METHODS}")
for sm in ("SNR_imp_dB", "PRD_%"):
    for tm in TASK:
        fam = [r for r in wrows if r["signal_metric"] == sm and r["task_metric"] == tm]
        pc = [int(sum(r["significant_holm_principal"] for r in per_cnn if r["cnn_seed"] == c and r["signal_metric"] == sm
                  and r["task_metric"] == tm)) for c in CS]
        pc1 = [int(sum(r["significant_holm_patient"] for r in per_cnn if r["cnn_seed"] == c and r["signal_metric"] == sm
                   and r["task_metric"] == tm)) for c in CS]
        dw = [r for r in fam if not r["same_winner"]]
        print(f"{sm:>10} vs {TNAME[tm]:<14} diff winner {len(dw):2d}/16 | Holm principal {sum(r['significant_holm_principal'] for r in fam):2d}"
              f" | patient-only {sum(r['significant_holm_patient'] for r in fam):2d} | FDR principal {sum(r['significant_fdr_principal'] for r in fam):2d}"
              f" | per CNN seed (two-level) {pc} (patient-only) {pc1} | mean loss over diff-winner conds "
              f"{np.mean([r['loss'] for r in dw]) if dw else 0:.4f}, split-half {np.mean([r.get('cv_loss_mean', 0) for r in dw]) if dw else 0:.4f}")
for r in prows:
    print(f"pooled {r['signal_metric']:>10} {TNAME[r['task_metric']]:<14} {r['conditions']:<18} loss {r['mean_loss']:.4f} "
          f"principal [{r['principal_CI95_low']:.4f}, {r['principal_CI95_high']:.4f}] p={r['p_one_sided_principal']:.4f} | "
          f"patient [{r['patient_CI95_low']:.4f}, {r['patient_CI95_high']:.4f}] p={r['p_one_sided_patient']:.4f}")
for tm in TASK:
    cr = [r for r in crow if r["task_metric"] == tm]
    print(f"RF vs CNN {TNAME[tm]}: same task winner {sum(r['same_task_winner_rf_cnn'] for r in cr)}/16, "
          f"CNN diff winner {sum(not r['cnn_same_winner'] for r in cr)}, RF diff winner {sum(r['rf_same_winner'] == 'False' for r in cr)}, "
          f"median Kendall tau {np.median([r['kendall_tau_rf_vs_cnn_ranking'] for r in cr]):.2f}")
