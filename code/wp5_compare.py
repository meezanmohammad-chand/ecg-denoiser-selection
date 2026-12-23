"""WP5: side-by-side MIT-BIH (frozen WP2-WP4) vs INCART (WP5) tables and the replication verdicts of
WP5_protocol.md sections 5 and 7. Reads only finished statistics files.
usage: python wp5_compare.py MIT_WP2_STATS MIT_WP3_DIR MIT_WP4_CROSSWALK INC_ROOT OUT_DIR"""
import csv, os, sys
import numpy as np
from statsmodels.stats.multitest import multipletests
m2, m3, m4, inc, out = sys.argv[1:6]
os.makedirs(out, exist_ok=True)
SRC = {"MIT-BIH DS2": (m2, os.path.join(m3, "statistics"), os.path.join(m3, "matched", "statistics"), m4),
       "INCART": (os.path.join(inc, "statistics"), os.path.join(inc, "cnn", "statistics"),
                  os.path.join(inc, "cnn", "matched", "statistics"), os.path.join(inc, "crosswalk"))}
CLF = [("rf", "Random forest (clean DS1)", "Random forest, clean-trained"),
       ("cnn", "1D-CNN (clean DS1)", "1D-CNN, clean-trained"),
       ("matched", "1D-CNN (denoised DS1)", "1D-CNN, trained on denoised DS1"),
       ("rpeak", "R-peak detector", "R-peak detector")]
EP = {"Beat_macroF1": "Macro-F1", "Beat_F1_V": "V-beat F1", "Rpeak_F1": "R-peak F1"}
rd = lambda p: list(csv.DictReader(open(p)))
f3 = lambda x: f"{float(x):+.3f}"
summary, verdict = [], []
for ds, (s2, s3, s3m, cw) in SRC.items():
    rows = [r for r in rd(os.path.join(cw, "crosswalk_mismatch_vs_degradation.csv")) if r["signal_metric"] == "SNR_imp_dB"]
    pooled = {(r["classifier"], r["task_metric"], r["quantity"]): r for r in rd(os.path.join(cw, "crosswalk_pooled.csv"))
              if r["signal_metric"] == "SNR_imp_dB"}
    pl = {"rf": {r["task_metric"]: (r["mean_loss"], r["twolevel_CI95_low"], r["twolevel_CI95_high"], r["p_one_sided_twolevel"])
                 for r in rd(os.path.join(s2, "pooled_loss_seedmean_fullDS2.csv")) if r["signal_metric"] == "SNR_imp_dB" and r["conditions"] == "all 16 conditions"}}
    for k, d in (("cnn", s3), ("matched", s3m)):
        pl[k] = {r["task_metric"]: (r["mean_loss"], r["principal_CI95_low"], r["principal_CI95_high"], r["p_one_sided_principal"])
                 for r in rd(os.path.join(d, "pooled_loss_cnn_fullDS2.csv")) if r["signal_metric"] == "SNR_imp_dB" and r["conditions"] == "all 16 conditions"}
    pl["rpeak"] = pl["rf"]
    for key, name, label in CLF:
        for tm in (["Rpeak_F1"] if key == "rpeak" else ["Beat_macroF1", "Beat_F1_V"]):
            fr = [r for r in rows if r["clf_key"] == key and r["task_metric"] == tm]
            assert len(fr) == 16, (ds, key, tm, len(fr))
            nm = sum(r["mismatch"] == "True" for r in fr)
            nl = sum(r["selection_loss_holm_sig_frozen"] == "True" for r in fr)
            nd = sum(r["degrades_vs_no_denoising"] == "True" for r in fr)
            nh = sum(r["net_sig_holm"] == "True" and float(r["net_effect_signal_winner"]) > 0 for r in fr)
            pn = pooled[(name, tm, "net effect vs no denoising")]
            lo = pl[key][tm]
            summary.append({"dataset": ds, "classifier": label, "endpoint": EP[tm], "mismatch_of_16": nm,
                            "selection_loss_holm_sig": nl,
                            "pooled_selection_loss": float(lo[0]), "sel_CI95": f"[{f3(lo[1])}, {f3(lo[2])}]", "sel_p_one_sided": float(lo[3]),
                            "degrades_vs_no_denoising_holm": nd, "improves_vs_no_denoising_holm": nh,
                            "pooled_net_effect": float(pn["pooled_mean"]), "net_CI95": f"[{f3(pn['CI95_low'])}, {f3(pn['CI95_high'])}]",
                            "net_p_two_sided": float(pn["p_two_sided"]),
                            "clean_input_score": float(fr[0]["score_clean_input"])})
with open(os.path.join(out, "table_wp5_mit_vs_incart.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(summary[0])); w.writeheader(); w.writerows(summary)

# ---- replication verdicts (protocol sec. 5)
S = {(r["dataset"], r["classifier"], r["endpoint"]): r for r in summary}
I, M = "INCART", "MIT-BIH DS2"
for key, name, label in CLF[:3]:
    for ep in ("Macro-F1", "V-beat F1"):
        r = S[(I, label, ep)]
        verdict.append(f"Q1 mismatch  {label:32s} {ep:9s}: {r['mismatch_of_16']:2d}/16 -> {'replicates' if r['mismatch_of_16'] >= 8 else 'does NOT replicate'} (MIT-BIH {S[(M, label, ep)]['mismatch_of_16']}/16)")
for key, name, label in CLF[:3]:
    for ep in ("Macro-F1", "V-beat F1"):
        r, rm = S[(I, label, ep)], S[(M, label, ep)]
        if key == "cnn":
            ok = r["degrades_vs_no_denoising_holm"] >= 1
            rule = ">=1 Holm degradation"
        else:
            ok = r["degrades_vs_no_denoising_holm"] == 0
            rule = "0 Holm degradations"
        same = np.sign(r["pooled_net_effect"]) == np.sign(rm["pooled_net_effect"])
        verdict.append(f"Q2 degrade   {label:32s} {ep:9s}: {r['degrades_vs_no_denoising_holm']:2d}/16 degrade ({rule}: {'yes' if ok else 'NO'}); "
                       f"pooled net {r['pooled_net_effect']:+.4f} {r['net_CI95']} vs MIT-BIH {rm['pooled_net_effect']:+.4f} (same sign: {'yes' if same else 'NO'})")

# ---- Q3: unseen EM, R-peak (protocol sec. 7)
em_rows = []
for ds, (s2, _, _, _) in SRC.items():
    rr = [r for r in rd(os.path.join(s2, "em_vs_no_denoising_seedmean_fullDS2.csv")) if r["task_metric"] == "Rpeak_F1"]
    assert len(rr) == 32, (ds, len(rr))
    rej, ph, _, _ = multipletests([float(r["p_two_sided"]) for r in rr], method="holm")
    for r, p, j in zip(rr, ph, rej):
        if "DAE" in r["method"] or "U-Net" in r["method"]:
            em_rows.append({"dataset": ds, "input_SNR_dB": r["input_SNR_dB"], "method": r["method"], "R-peak F1 change": float(r["change"]),
                            "CI95": f"[{f3(r['cluster_CI95_low'])}, {f3(r['cluster_CI95_high'])}]", "p_holm_32": float(p), "holm_sig": bool(j)})
with open(os.path.join(out, "table_wp5_unseen_em_rpeak.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(em_rows[0])); w.writeheader(); w.writerows(em_rows)
for r in em_rows:
    if r["dataset"] == I and r["input_SNR_dB"] == "-6" and "unseen" in r["method"]:
        ok = r["holm_sig"] and r["R-peak F1 change"] < 0
        verdict.append(f"Q3 unseen EM {r['method']:32s} EM -6 dB: change {r['R-peak F1 change']:+.4f} {r['CI95']} Holm p={r['p_holm_32']:.4f} -> {'replicates' if ok else 'does NOT replicate'}")
open(os.path.join(out, "replication_verdicts.txt"), "w").write("\n".join(verdict) + "\n")
print("\n".join(verdict))

# ---- LaTeX (PMEA: no colour)
def tex(path, cols, heads, rows, cap):
    L = ["\\begin{table}", "\\caption{" + cap + "}", "\\begin{tabular}{" + "l" * 3 + "r" * (len(cols) - 3) + "}", "\\br",
         " & ".join(heads) + "\\\\", "\\mr"]
    for r in rows:
        L.append(" & ".join(str(r[c]) if not isinstance(r[c], float) else f"{r[c]:+.3f}" for c in cols).replace("%", "\\%") + "\\\\")
    L += ["\\br", "\\end{tabular}", "\\end{table}"]
    open(path, "w").write("\n".join(L) + "\n")
tex(os.path.join(out, "table_wp5_mit_vs_incart.tex"),
    ["dataset", "classifier", "endpoint", "mismatch_of_16", "selection_loss_holm_sig", "pooled_selection_loss", "degrades_vs_no_denoising_holm", "pooled_net_effect", "net_CI95"],
    ["Dataset", "Downstream model", "Endpoint", "Mismatch (/16)", "Sel. loss sig.", "Pooled sel. loss", "Degrades sig.", "Pooled net effect", "95\\% CI"],
    sorted(summary, key=lambda r: (r["classifier"], r["endpoint"], r["dataset"] != M)),
    "SNR-selected denoiser on MIT-BIH DS2 and INCART: winner mismatch, selection loss and net effect versus no denoising (Holm over 16 conditions).")
