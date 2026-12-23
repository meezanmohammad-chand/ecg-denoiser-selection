"""Supplementary tables S1 to S4 (LaTeX, no colour) from the frozen MIT-BIH results. Reads and formats only.

usage: python make_supplementary_tables.py RESULTS_MITBIH_DIR OUT_DIR
"""
import os
import sys

import pandas as pd

R, out = sys.argv[1:3]
W2 = f"{R}/statistics/winner_loss_seedmean_fullDS2.csv"
W3 = f"{R}/cnn"
W4 = f"{R}"
NAME = {"IIR band-pass": "IIR band-pass", "FIR band-pass": "FIR band-pass", "Median + low-pass": "Median + low-pass",
        "Wavelet (db4, soft)": "Wavelet", "CNN-DAE [seen]": "CNN-DAE (seen)",
        "CNN-DAE [unseen_em]": "CNN-DAE (without EM)", "U-Net 1D [seen]": "U-Net 1D (seen)",
        "U-Net 1D [unseen_em]": "U-Net 1D (without EM)"}
KEY = ["noise", "input_SNR_dB"]


def names(s):
    n = [NAME[x] for x in s.split(" / ")]
    return "IIR/FIR band-pass" + (", Median + low-pass" if len(n) == 3 else "") if n[:2] == [
        "IIR band-pass", "FIR band-pass"] else ", ".join(n)


def num(x, d, sign=False):
    return (f"{x:+.{d}f}" if sign else f"{x:.{d}f}").replace("-", "$-$").replace("+", "$+$")


def pval(p):
    if p < 0.001:
        return "$<$0.001"
    s = f"{p:.3f}"
    return f"{p:.4f}" if s == "0.050" else ("1" if p >= 0.9995 else s)


def ci(m, a, b, d, sign=False):
    return f"{num(m, d, sign)} [{num(a, d, sign)}, {num(b, d, sign)}]"


loss = {}
d = pd.read_csv(W2).rename(columns={"twolevel_CI95_low": "lo", "twolevel_CI95_high": "hi", "p_holm_twolevel": "ph"})
loss["Random forest (clean DS1)"] = loss["R-peak detector"] = d
for clf, sub in [("1D-CNN (clean DS1)", ""), ("1D-CNN (denoised DS1)", "/matched")]:
    d = pd.read_csv(f"{W3}{sub}/statistics/winner_loss_cnn_fullDS2.csv")
    loss[clf] = d[d.cnn_seed == "all"].rename(
        columns={"principal_CI95_low": "lo", "principal_CI95_high": "hi", "p_holm_principal": "ph"})
cw = pd.read_csv(f"{W4}/crosswalk/crosswalk_mismatch_vs_degradation.csv")
cw = cw[cw.signal_metric == "SNR_imp_dB"]
HEAD = ("Noise & Input SNR & SNR-selected denoiser & Task-best denoiser & Score, no denoising & "
        "Score, SNR-selected & Selection loss [95\\% CI] & Holm $p$ & Net effect [95\\% CI] & Holm $p$ \\\\")


def per_condition(fname, label, caption, ep, setups, dec):
    L = ["\\begin{longtable}{llllccrlrl}", f"\\caption{{{caption}}}\\label{{{label}}}\\\\", "\\toprule", HEAD,
         "\\midrule\\endfirsthead", "\\toprule", HEAD, "\\midrule\\endhead", "\\bottomrule\\endfoot"]
    for k, (clf, title) in enumerate(setups):
        c = cw[(cw.classifier == clf) & (cw.task_metric == ep)]
        q = loss[clf]
        q = q[(q.signal_metric == "SNR_imp_dB") & (q.task_metric == ep)]
        m = c.merge(q[KEY + ["best_by_signal", "loss", "lo", "hi", "ph"]], on=KEY, suffixes=("", "_l"), validate="1:1")
        assert len(m) == 16 and (m.best_by_signal == m.best_by_signal_l).all()
        assert (m.loss - m.selection_loss_frozen).abs().max() < 1e-9
        sig = m.ph < 0.05
        worse = m.net_sig_holm & (m.net_effect_signal_winner < 0)
        better = m.net_sig_holm & (m.net_effect_signal_winner > 0)
        print(label, title, "| mismatch", m.mismatch.sum(), "| loss sig", sig.sum(), "| worse", worse.sum(),
              "| better", better.sum(), "| mean loss %.4f" % m.loss.mean(), "| mean net %+.4f" % m.net_effect_signal_winner.mean())
        assert (sig == m.selection_loss_holm_sig_frozen).all()
        if len(setups) > 1:
            L.append(("" if k == 0 else "\\midrule " if k == 1 else "\\pagebreak ") + f"\\multicolumn{{10}}{{l}}{{\\textit{{{title}}}}}\\\\*")
        for _, r in m.iterrows():
            ls = ci(r.loss, r.lo, r.hi, dec) if r.mismatch else "no mismatch"
            lp = pval(r.ph) + ("*" if r.ph < 0.05 else "") if r.mismatch else "--"
            L.append(" & ".join([r.noise, num(r.input_SNR_dB, 0) + " dB", names(r.best_by_signal), names(r.best_by_task),
                                 num(r.score_no_denoising, dec), num(r.score_signal_winner, dec), ls, lp,
                                 ci(r.net_effect_signal_winner, r.net_CI95_low, r.net_CI95_high, dec, True),
                                 pval(r.net_p_holm) + ("*" if r.net_sig_holm else "")]) + " \\\\")
    L.append("\\end{longtable}")
    open(os.path.join(out, fname), "w").write("\n".join(L) + "\n")


CLF = [("Random forest (clean DS1)", "RF"), ("1D-CNN (clean DS1)", "Clean-trained 1D CNN"),
       ("1D-CNN (denoised DS1)", "1D CNN trained on denoised DS1")]
NOTE = ("Selection loss: task-best minus SNR-selected denoiser (one-sided test). Net effect: SNR-selected denoiser minus "
        "no denoising (two-sided test). CIs and tests use the patient + seed bootstrap; Holm correction over the 16 "
        "conditions. * Holm-significant ($p<0.05$). Task-best denoisers whose "
        "scores lie within 0.0001 of the highest are treated as tied and listed together.")
per_condition("table_s1.tex", "tab:s1", "\\textbf{Macro-F1 by condition.} MIT-BIH DS2, seed-mean scores. " + NOTE,
              "Beat_macroF1", CLF, 3)
per_condition("table_s2.tex", "tab:s2", "\\textbf{V-beat F1 by condition.} MIT-BIH DS2, seed-mean scores. Definitions and "
              "tests as in table S1.", "Beat_F1_V", CLF, 3)
per_condition("table_s3.tex", "tab:s3", "\\textbf{R-peak F1 by condition.} MIT-BIH DS2, seed-mean scores, four decimals "
              "because the losses are small. Definitions and tests as in table S1.",
              "Rpeak_F1", [("R-peak detector", "R-peak detector")], 4)

# ---------------------------------------------------------------- S4
A = pd.read_csv(f"{W4}/window/A_window_correlations.csv")
A = A[A.signal_metric == "SNR improvement"]
B1, B2, B3 = (pd.read_csv(f"{W4}/window/{f}.csv") for f in
              ("B1_signal_up_task_down", "B2_window_winners", "B3_condition_SNR_winner_per_window"))
T = [("R-peak F1", "R-peak F1"), ("Beat accuracy (RF)", "Beat accuracy, RF"),
     ("V-beat errors avoided (RF)", "V-beat errors, RF"),
     ("Beat accuracy (CNN, clean DS1)", "Beat accuracy, clean-trained 1D CNN"),
     ("V-beat errors avoided (CNN, clean DS1)", "V-beat errors, clean-trained 1D CNN"),
     ("Beat accuracy (CNN, denoised DS1)", "Beat accuracy, 1D CNN trained on denoised DS1"),
     ("V-beat errors avoided (CNN, denoised DS1)", "V-beat errors, 1D CNN trained on denoised DS1")]
pc = lambda x, d=1: f"{100 * x.median():.{d}f}"  # noqa: E731
L = ["\\begin{table}[p]", "\\caption{\\textbf{Segment-level results.} MIT-BIH DS2, 3,960 ten-second segments. (a) Spearman "
     "correlation between SNR improvement and task change relative to no denoising, over 128 combinations of condition and "
     "candidate denoiser. V-beat errors are scored as errors avoided, so a positive change is an improvement. Holm: "
     "combinations significant after Holm correction over 128 (Wald $p$, post hoc). (b) Medians, \\% of segments. "
     "Segment mismatch: the segment's SNR-best candidate is not among its task-best candidates, in segments where the "
     "candidates do not all tie; chance: random choice among the eight (post hoc). Half-beat columns count only changes "
     "worth at least half a beat (post hoc). Worse and better: condition-level SNR-selected denoiser against no "
     "denoising.}\\label{tab:s4}", "\\begin{tabular}{lcccccc}", "\\toprule",
     " & No change, & \\multicolumn{4}{c}{Median Spearman correlation} & Holm \\\\",
     "(a) Task score & median \\% & All segments (range) & Within patients & Conventional & Deep & (of 128) \\\\", "\\midrule"]
for t, n in T:
    p, w = (A[(A.task == t) & (A.correlation == k)] for k in ("pooled", "within"))
    assert len(p) == 128 and len(w) == 128
    z = lambda x: num(x, 2).replace("$-$0.00", "0.00")  # noqa: E731
    L.append(f"{n} & {pc(p.share_delta_task_zero, 0)} & {z(p.rho.median())} ({z(p.rho.min())} to {z(p.rho.max())}) & "
             f"{z(w.rho.median())} & {z(p[p.family == 'classical'].rho.median())} & {z(p[p.family == 'deep'].rho.median())} & "
             f"{int(p.sig_wald_holm.sum())} \\\\")
L += ["\\bottomrule", "\\end{tabular}", "", "\\vspace{1em}", "\\begin{tabular}{lccccccc}", "\\toprule",
      " & \\multicolumn{2}{c}{SNR up, task down} & \\multicolumn{2}{c}{Segment mismatch} & "
      "\\multicolumn{3}{c}{SNR-selected against no denoising} \\\\",
      "(b) Task score & Any change & Half-beat & Observed & Chance & Worse & Worse, half-beat & Better \\\\", "\\midrule"]
for t, n in T:
    a, b, c = B1[B1.task == t], B2[B2.task == t], B3[B3.task == t]
    L.append(f"{n} & {pc(a.share_SNR_up_task_down)} & {pc(a.halfbeat_share_SNR_up_task_down)} & "
             f"{pc(b.share_window_mismatch_among_untied, 0)} & {pc(b.chance_window_mismatch_among_untied, 0)} & "
             f"{pc(c.share_worse_than_no_denoising)} & {pc(c.halfbeat_share_worse_than_no_denoising)} & "
             f"{pc(c.share_better_than_no_denoising)} \\\\")
L += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
open(os.path.join(out, "table_s4.tex"), "w").write("\n".join(L) + "\n")
