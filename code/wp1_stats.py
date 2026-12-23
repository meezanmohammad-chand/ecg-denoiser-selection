"""WP1 statistics from saved per-segment outputs (run_persegment.py).

usage: python wp1_stats.py PERSEG_DIR OUT_DIR [--exclude-records 202] [--tag name]

Patient-clustered bootstrap (cluster = patient; records 201+202 = one patient),
B = 5000, percentile 95% CI, one-sided bootstrap p for 'loss > 0', Holm across the
16 conditions within each (signal metric, task) family, Benjamini-Hochberg FDR as a check.
Also: the original segment bootstrap (B = 2000, seed 0) for comparison, and a
patient split-half cross-validated loss (winner chosen on half the patients, loss
measured on the other half) to check for winner's-curse bias.
"""
import argparse
import csv
import gzip
import os

import numpy as np
from scipy.stats import kendalltau
from statsmodels.stats.multitest import multipletests

CLASSES = ["N", "S", "V", "F"]
B_CLUSTER, B_SEG, N_SPLITS = 5000, 2000, 1000
NOISES = ["bw", "ma", "em", "bw+ma+em"]
SNRS = ["-6", "0", "6", "12"]
LABEL = {"bw": "BW", "ma": "MA", "em": "EM", "bw+ma+em": "Mixed"}

ap = argparse.ArgumentParser()
ap.add_argument("perseg")
ap.add_argument("out")
ap.add_argument("--exclude-records", default="")
ap.add_argument("--tag", default="main")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
excl = {int(x) for x in a.exclude_records.split(",") if x}

# ---------------------------------------------------------------- load
seg_cluster, seg_record = {}, {}
with open(os.path.join(a.perseg, "segments.csv")) as f:
    for r in csv.DictReader(f):
        seg_cluster[int(r["seg_idx"])] = r["patient_cluster"]
        seg_record[int(r["seg_idx"])] = int(r["record"])
keep_seg = np.array(sorted(s for s in seg_cluster if seg_record[s] not in excl))
clusters = sorted({seg_cluster[s] for s in keep_seg})
cl_index = {c: i for i, c in enumerate(clusters)}
n_cl = len(clusters)
seg_cl = {s: cl_index[seg_cluster[s]] for s in keep_seg}
seg_pos = {s: i for i, s in enumerate(keep_seg)}
n_seg = len(keep_seg)

sig = {}      # (noise, snr, method) -> dict of per-segment arrays
with gzip.open(os.path.join(a.perseg, "per_segment_metrics.csv.gz"), "rt") as f:
    for r in csv.DictReader(f):
        s = int(r["seg_idx"])
        if s not in seg_pos:
            continue
        k = (r["noise"], r["input_SNR_dB"], r["method"])
        d = sig.setdefault(k, {"snr": np.zeros(n_seg), "prd": np.zeros(n_seg), "rp": np.zeros((n_seg, 3))})
        i = seg_pos[s]
        d["snr"][i] = float(r["SNR_imp_dB"])
        d["prd"][i] = float(r["PRD_%"])
        d["rp"][i] = [int(r["TP"]), int(r["FP"]), int(r["FN"])]

bt_seg, bt_y = [], []
with gzip.open(os.path.join(a.perseg, "beat_table.csv.gz"), "rt") as f:
    for r in csv.DictReader(f):
        bt_seg.append(int(r["seg_idx"]))
        bt_y.append(CLASSES.index(r["y_true"]))
bt_seg, bt_y = np.array(bt_seg), np.array(bt_y)
bkeep = np.isin(bt_seg, keep_seg)
preds = np.load(os.path.join(a.perseg, "beat_predictions.npz"))
methods = []
for k in preds.files:
    m = k.split("|", 2)[2]
    if m not in methods:
        methods.append(m)
den_methods = [m for m in methods if m != "No denoising"]


def conf_per_seg(pred):
    c = np.zeros((n_seg, 16))
    sp = np.array([seg_pos[s] for s in bt_seg[bkeep]])
    np.add.at(c, (sp, bt_y[bkeep] * 4 + pred[bkeep]), 1)
    return c


for k in preds.files:
    nt, snr, m = k.split("|", 2)
    sig.setdefault((nt, snr, m), {})["conf"] = conf_per_seg(preds[k].astype(int))


# ------------------------------------------------------------ scoring
def f1_counts(x):          # x (..., 3) summed TP FP FN
    tp, fp, fn = np.moveaxis(x, -1, 0)
    se = tp / np.maximum(tp + fn, 1)
    ppv = tp / np.maximum(tp + fp, 1)
    return 2 * se * ppv / np.maximum(se + ppv, 1e-12)


def macro_f1(conf):        # conf (..., 16) summed
    c = conf.reshape(conf.shape[:-1] + (4, 4))
    tp = np.diagonal(c, axis1=-2, axis2=-1)
    tn, pn = c.sum(-1), c.sum(-2)
    f1 = 2 * tp / np.maximum(tn + pn, 1e-12)
    present = tn > 0
    return (f1 * present).sum(-1) / np.maximum(present.sum(-1), 1)


def v_f1(conf):            # F1 of the V (ventricular) class only: spread over many test patients
    c = conf.reshape(conf.shape[:-1] + (4, 4))
    return 2 * c[..., 2, 2] / np.maximum(c[..., 2, :].sum(-1) + c[..., :, 2].sum(-1), 1e-12)


TASK = {"Rpeak_F1": ("rp", f1_counts), "Beat_macroF1": ("conf", macro_f1), "Beat_F1_V": ("conf", v_f1)}


def cluster_sums(arr):     # per-segment (n_seg, k) -> per-cluster (n_cl, k)
    out = np.zeros((n_cl, arr.shape[1]))
    np.add.at(out, np.array([seg_cl[s] for s in keep_seg]), arr)
    return out


rng_c = np.random.default_rng(2027)
CL_IDX = rng_c.integers(0, n_cl, size=(B_CLUSTER, n_cl))
W_CL = np.stack([np.bincount(r, minlength=n_cl) for r in CL_IDX]).astype(float)   # (B, n_cl) weights
rng_s = np.random.default_rng(0)
SEG_IDX = rng_s.integers(0, n_seg, size=(B_SEG, n_seg))
W_SEG = np.stack([np.bincount(r, minlength=n_seg) for r in SEG_IDX]).astype(float)
SPLITS = [np.random.default_rng(10_000 + i).permutation(n_cl) for i in range(N_SPLITS)]


def diff_stats(a_seg, b_seg, f):
    """score(b) - score(a): observed, segment-bootstrap CI, cluster-bootstrap CI and one-sided p."""
    obs = float(f(b_seg.sum(0)) - f(a_seg.sum(0)))
    ac, bc = cluster_sums(a_seg), cluster_sums(b_seg)
    dc = f(W_CL @ bc) - f(W_CL @ ac)
    ds = f(W_SEG @ b_seg) - f(W_SEG @ a_seg)
    p_gt0 = (1 + np.sum(dc <= 0)) / (B_CLUSTER + 1)       # H1: b better than a
    p_two = min(1.0, 2 * min((1 + np.sum(dc <= 0)) / (B_CLUSTER + 1), (1 + np.sum(dc >= 0)) / (B_CLUSTER + 1)))
    return {"obs": obs, "seg_lo": float(np.percentile(ds, 2.5)), "seg_hi": float(np.percentile(ds, 97.5)),
            "cl_lo": float(np.percentile(dc, 2.5)), "cl_hi": float(np.percentile(dc, 97.5)),
            "p_one": float(p_gt0), "p_two": float(p_two)}


def fmt(x, d=3):
    return f"{x:.{d}f}"


# --------------------------------------------- 1. SNR/PRD winner vs task winner
rows = []
for sm in ("SNR_imp_dB", "PRD_%"):
    for tm, (key, f) in TASK.items():
        for nt in NOISES:
            for snr in SNRS:
                sc_sig = {m: (np.mean(sig[(nt, snr, m)]["snr"]) if sm == "SNR_imp_dB"
                              else -np.mean(sig[(nt, snr, m)]["prd"])) for m in den_methods}
                sc_task = {m: float(f(sig[(nt, snr, m)][key].sum(0))) for m in den_methods}
                best_s = max(sc_sig, key=sc_sig.get)
                best_t = max(sc_task, key=sc_task.get)
                top = sc_task[best_t]
                ties = [m for m in den_methods if sc_task[m] >= top - 1e-4]
                tau, ptau = kendalltau([sc_sig[m] for m in den_methods], [sc_task[m] for m in den_methods])
                st = diff_stats(sig[(nt, snr, best_s)][key], sig[(nt, snr, best_t)][key], f)
                if best_s == best_t:
                    st.update(p_one=1.0, p_two=1.0)
                # split-half cross-validated loss: choose task winner on half A, measure loss on half B
                cs = {m: cluster_sums(sig[(nt, snr, m)][key]) for m in den_methods}
                cv = []
                for perm in SPLITS:
                    A, Bh = perm[: n_cl // 2], perm[n_cl // 2:]
                    wA = {m: f(cs[m][A].sum(0)) for m in den_methods}
                    win = max(wA, key=wA.get)
                    cv.append(f(cs[win][Bh].sum(0)) - f(cs[best_s][Bh].sum(0)))
                cv = np.array(cv)
                rows.append({"signal_metric": sm, "task_metric": tm, "noise": LABEL[nt], "input_SNR_dB": snr,
                             "best_by_signal": best_s, "best_by_task": " / ".join(ties),
                             "same_winner": best_s in ties, "kendall_tau": tau, "kendall_p": ptau,
                             "task_score_signal_winner": sc_task[best_s], "task_score_task_winner": top,
                             "loss": st["obs"],
                             "segment_CI95_low": st["seg_lo"], "segment_CI95_high": st["seg_hi"],
                             "segment_significant": (best_s not in ties) and st["seg_lo"] > 0,
                             "cluster_CI95_low": st["cl_lo"], "cluster_CI95_high": st["cl_hi"],
                             "p_one_sided": st["p_one"], "p_two_sided": st["p_two"],
                             "cv_loss_mean": float(cv.mean()), "cv_loss_frac_positive": float(np.mean(cv > 0))})
        # multiple-comparison correction within this family (16 conditions)
        fam = [r for r in rows if r["signal_metric"] == sm and r["task_metric"] == tm]
        p = np.array([r["p_one_sided"] for r in fam])
        holm = multipletests(p, method="holm")[1]
        bh = multipletests(p, method="fdr_bh")[1]
        for r, h, q in zip(fam, holm, bh):
            r["p_holm"], r["q_fdr_bh"] = float(h), float(q)
            r["cluster_significant_unadjusted"] = (not r["same_winner"]) and r["p_one_sided"] < 0.05
            r["significant_holm"] = (not r["same_winner"]) and h < 0.05
            r["significant_fdr"] = (not r["same_winner"]) and q < 0.05

path = os.path.join(a.out, f"winner_loss_clustered_{a.tag}.csv")
with open(path, "w", newline="") as fo:
    w = csv.DictWriter(fo, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)

# ----------------------------------- 2. clean-through-denoiser (gain vs no denoising)
crow = []
for cm, cf in (("Beat_macroF1", macro_f1), ("Beat_F1_V", v_f1)):
    ref = sig[("clean", "none", "No denoising")]["conf"]
    part = []
    for m in den_methods:
        st = diff_stats(ref, sig[("clean", "none", m)]["conf"], cf)
        part.append({"task_metric": cm, "method": m, "score": float(cf(sig[("clean", "none", m)]["conf"].sum(0))),
                     "score_clean_unprocessed": float(cf(ref.sum(0))),
                     "gain_vs_clean": st["obs"], "segment_CI95_low": st["seg_lo"], "segment_CI95_high": st["seg_hi"],
                     "cluster_CI95_low": st["cl_lo"], "cluster_CI95_high": st["cl_hi"], "p_two_sided": st["p_two"]})
    p = np.array([r["p_two_sided"] for r in part])
    for r, h, q in zip(part, multipletests(p, method="holm")[1], multipletests(p, method="fdr_bh")[1]):
        r.update(p_holm=float(h), q_fdr_bh=float(q), significant_holm=h < 0.05)
    crow += part
with open(os.path.join(a.out, f"clean_through_denoiser_clustered_{a.tag}.csv"), "w", newline="") as fo:
    w = csv.DictWriter(fo, fieldnames=list(crow[0].keys()))
    w.writeheader()
    w.writerows(crow)

# -------------------------- 3. unseen-EM check: every method vs no denoising, EM noise
urow = []
for snr in SNRS:
    for tm, (key, f) in TASK.items():
        base = sig[("em", snr, "No denoising")][key]
        for m in den_methods:
            st = diff_stats(base, sig[("em", snr, m)][key], f)
            urow.append({"input_SNR_dB": snr, "task_metric": tm, "method": m,
                         "SNR_imp_dB": float(np.mean(sig[("em", snr, m)]["snr"])),
                         "score": float(f(sig[("em", snr, m)][key].sum(0))), "score_no_denoising": float(f(base.sum(0))),
                         "diff_vs_no_denoising": st["obs"], "cluster_CI95_low": st["cl_lo"],
                         "cluster_CI95_high": st["cl_hi"], "p_two_sided": st["p_two"]})
with open(os.path.join(a.out, f"em_vs_no_denoising_clustered_{a.tag}.csv"), "w", newline="") as fo:
    w = csv.DictWriter(fo, fieldnames=list(urow[0].keys()))
    w.writeheader()
    w.writerows(urow)

# ------------------------------------------------- 4. method-level table (all conditions)
mrow = []
for nt in ["clean"] + NOISES:
    for snr in (["none"] if nt == "clean" else SNRS):
        for m in methods:
            d = sig[(nt, snr, m)]
            mrow.append({"noise": "Clean" if nt == "clean" else LABEL[nt], "input_SNR_dB": "" if nt == "clean" else snr,
                         "method": m, "SNR_imp_dB": "" if nt == "clean" else float(np.mean(d["snr"])),
                         "PRD_%": float(np.mean(d["prd"])), "Rpeak_F1": float(f1_counts(d["rp"].sum(0))),
                         "Beat_macroF1": float(macro_f1(d["conf"].sum(0)))})
with open(os.path.join(a.out, f"all_methods_per_condition_{a.tag}.csv"), "w", newline="") as fo:
    w = csv.DictWriter(fo, fieldnames=list(mrow[0].keys()))
    w.writeheader()
    w.writerows(mrow)

# ----------------------------------------------------------------- summary print
print(f"[{a.tag}] segments {n_seg}, patient clusters {n_cl}, excluded records {sorted(excl) or 'none'}")
for sm in ("SNR_imp_dB", "PRD_%"):
    for tm in TASK:
        fam = [r for r in rows if r["signal_metric"] == sm and r["task_metric"] == tm]
        print(f"{sm:>10} vs {tm:<12}: different winner {sum(not r['same_winner'] for r in fam):2d}/16 | "
              f"segment-boot sig {sum(r['segment_significant'] for r in fam):2d} | cluster unadj "
              f"{sum(r['cluster_significant_unadjusted'] for r in fam):2d} | Holm {sum(r['significant_holm'] for r in fam):2d}"
              f" | FDR {sum(r['significant_fdr'] for r in fam):2d}")

# ------------------------- 5. pooled (single-test) analysis across the 16 conditions (post hoc)
prow = []
for sm in ("SNR_imp_dB", "PRD_%"):
    for tm, (key, f) in TASK.items():
        fam = [r for r in rows if r["signal_metric"] == sm and r["task_metric"] == tm]
        for subset_name, sel in [("all 16 conditions", lambda r: True),
                                 ("BW and MA (8)", lambda r: r["noise"] in ("BW", "MA")),
                                 ("EM and Mixed (8)", lambda r: r["noise"] in ("EM", "Mixed"))]:
            boots, obs = [], []
            for r in fam:
                if not sel(r):
                    continue
                nt = {v: k for k, v in LABEL.items()}[r["noise"]]
                bs, bt = r["best_by_signal"], r["best_by_task"].split(" / ")[0]
                ac = cluster_sums(sig[(nt, r["input_SNR_dB"], bs)][key])
                bc = cluster_sums(sig[(nt, r["input_SNR_dB"], bt)][key])
                boots.append(f(W_CL @ bc) - f(W_CL @ ac))
                obs.append(r["loss"])
            bm = np.mean(boots, axis=0)
            prow.append({"signal_metric": sm, "task_metric": tm, "conditions": subset_name,
                         "mean_loss": float(np.mean(obs)), "cluster_CI95_low": float(np.percentile(bm, 2.5)),
                         "cluster_CI95_high": float(np.percentile(bm, 97.5)),
                         "p_one_sided": float((1 + np.sum(bm <= 0)) / (B_CLUSTER + 1))})
with open(os.path.join(a.out, f"pooled_loss_clustered_{a.tag}.csv"), "w", newline="") as fo:
    w = csv.DictWriter(fo, fieldnames=list(prow[0].keys()))
    w.writeheader()
    w.writerows(prow)
for r in prow:
    print(f"pooled {r['signal_metric']:>10} {r['task_metric']:<12} {r['conditions']:<18} loss {r['mean_loss']:.4f} "
          f"[{r['cluster_CI95_low']:.4f}, {r['cluster_CI95_high']:.4f}] p={r['p_one_sided']:.4f}")
