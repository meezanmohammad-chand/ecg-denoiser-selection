"""Figures 1 to 3 of the PMEA manuscript (vector PDF, greyscale, Helvetica-metric font, 8 pt or larger).

Figure 1: study-design diagram (no data).
Figure 2: from crosswalk_mismatch_vs_degradation.csv (frozen results v4, MIT-BIH DS2).
Figure 3: from A_window_correlations.csv (frozen results v4, MIT-BIH DS2).
The script only reads and plots the stored values; it computes counts (figure 2) and medians (figure 3).

usage: python make_figures.py CROSSWALK_CSV CORRELATIONS_CSV OUT_DIR
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

cw_csv, corr_csv, out = sys.argv[1:4]
os.makedirs(out, exist_ok=True)
W = 15 / 2.54  # PMEA double-column width: 15 cm
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "Liberation Sans", "DejaVu Sans"],
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8.5, "legend.fontsize": 8,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
    "ytick.major.width": 0.6, "hatch.linewidth": 0.6, "pdf.fonttype": 42, "savefig.dpi": 300,
    "axes.unicode_minus": True})


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"))
    plt.close(fig)


# ================================================================ Figure 1: study design
def box(ax, x, y, w, h, title, lines, fc="white"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.12", fc=fc, ec="black", lw=0.7))
    n = len(lines) + 1
    step = 0.37
    top = y + h / 2 + (n - 1) * step / 2
    ax.text(x + w / 2, top, title, ha="center", va="center", fontsize=8.5, fontweight="bold")
    for i, s in enumerate(lines):
        ax.text(x + w / 2, top - (i + 1) * step, s, ha="center", va="center", fontsize=8)


def arrow(ax, p, q, ls="-"):
    ax.annotate("", xy=q, xytext=p, arrowprops=dict(arrowstyle="-|>", lw=0.8, color="black", ls=ls,
                                                    shrinkA=0, shrinkB=0, mutation_scale=8))


H = 11.6
fig, ax = plt.subplots(figsize=(W, H / 2.54))
fig.subplots_adjust(0, 0, 1, 1)
ax.set_xlim(0, 15)
ax.set_ylim(0, H)
ax.axis("off")
G = "0.92"
# row 1: data
box(ax, 0.1, 9.75, 4.5, 1.75, "Training ECG", ["MIT-BIH DS1", "22 records"])
box(ax, 5.0, 9.75, 4.5, 1.75, "Noise (NSTDB)", ["BW, MA and EM records", "first 70%: training", "last 30%: testing"])
box(ax, 9.9, 9.75, 5.0, 1.75, "Test ECG", ["MIT-BIH DS2: 22 records", "INCART (external): 75 records", "reported separately"])
# row 2
box(ax, 0.1, 7.7, 4.5, 1.4, "Deep denoiser training", ["2 architectures, 2 noise regimes", "5 seeds each"])
box(ax, 5.6, 7.7, 9.3, 1.4, "Noisy test segments (10 s)",
    ["16 conditions: BW, MA, EM and mixed noise", "at input SNRs of \u22126, 0, 6 and 12 dB"])
# row 3
box(ax, 0.1, 5.65, 14.8, 1.4, "Denoising of identical noisy inputs",
    ["8 candidates: 4 conventional filters and 4 deep denoisers (table 1)", "reference: no denoising"], fc=G)
# row 4
box(ax, 0.1, 2.85, 4.5, 2.15, "Signal-level metrics", ["SNR improvement", "PRD"])
box(ax, 5.0, 2.85, 9.9, 2.15, "Downstream tasks",
    ["R-peak detection: R-peak F1",
     "AAMI beat classification: macro-F1 and V-beat F1 (co-primary)",
     "with RF, clean-trained 1D CNN and 1D CNN trained on",
     "denoised DS1 (all trained on DS1 records only)"])
# row 5
box(ax, 0.1, 0.1, 14.8, 2.1, "Comparison in each condition",
    ["Winner mismatch: the SNR-selected denoiser is not the task-best denoiser",
     "Selection loss: score of the task-best denoiser minus score of the SNR-selected denoiser",
     "Downstream degradation: the SNR-selected denoiser scores below no denoising"], fc=G)
for x, y0, y1 in [(2.35, 9.75, 9.1), (8.3, 9.75, 9.1), (12.4, 9.75, 9.1), (2.35, 7.7, 7.05), (10.25, 7.7, 7.05),
                  (2.35, 5.65, 5.0), (9.95, 5.65, 5.0), (2.35, 2.85, 2.2), (9.95, 2.85, 2.2)]:
    arrow(ax, (x, y0), (x, y1))
arrow(ax, (5.3, 9.75), (4.4, 9.1))
save(fig, "figure1")

# ================================================================ Figure 2: mismatch vs degradation
cw = pd.read_csv(cw_csv)
cw = cw[cw.signal_metric == "SNR_imp_dB"]
SETUPS = [("Random forest (clean DS1)", "RF"), ("1D-CNN (clean DS1)", "Clean-trained 1D CNN"),
          ("1D-CNN (denoised DS1)", "1D CNN trained on denoised DS1"), ("R-peak detector", "R-peak detector")]
ENDPOINTS = [("Beat_macroF1", "macro-F1"), ("Beat_F1_V", "V-beat F1"), ("Rpeak_F1", "R-peak F1")]
labels, data = [], []
for key, name in SETUPS:
    for ep, epname in ENDPOINTS:
        d = cw[(cw.classifier == key) & (cw.task_metric == ep)]
        if d.empty:
            continue
        assert len(d) == 16
        better = d.net_sig_holm & (d.net_effect_signal_winner > 0)
        worse = d.net_sig_holm & (d.net_effect_signal_winner < 0)
        assert not (worse & ~d.mismatch).any()  # no degradation where the two winners agree
        labels.append(f"{name}, {epname}")
        data.append([(~d.mismatch).sum(), (d.mismatch & better).sum(), (d.mismatch & ~better & ~worse).sum(),
                     (d.mismatch & worse).sum()])
data = np.array(data)
print(pd.DataFrame(data, index=labels, columns=["agree", "better", "no change", "worse"]))
fig, ax = plt.subplots(figsize=(W, 7.2 / 2.54))
fig.subplots_adjust(left=0.415, right=0.985, top=0.985, bottom=0.31)
FILL = [("white", ""), ("0.72", ""), ("white", "////"), ("0.25", "")]
NAMES = ["No mismatch", "Mismatch, better than no denoising", "Mismatch, no detectable change",
         "Mismatch, worse than no denoising (degradation)"]
y = np.arange(len(labels))[::-1]
left = np.zeros(len(labels))
for j, ((fc, hatch), name) in enumerate(zip(FILL, NAMES)):
    ax.barh(y, data[:, j], left=left, color=fc, hatch=hatch, edgecolor="black", linewidth=0.6, height=0.64, label=name)
    for i, v in enumerate(data[:, j]):
        if v:
            ax.text(left[i] + v / 2, y[i], str(v), ha="center", va="center", color="white" if fc == "0.25" else "black",
                    bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none") if hatch else None)
    left += data[:, j]
ax.set_yticks(y)
ax.set_yticklabels(labels)
ax.set_xlim(0, 16)
ax.set_xticks([0, 4, 8, 12, 16])
ax.set_xlabel("Number of noise conditions (of 16)")
ax.spines[["top", "right"]].set_visible(False)
fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False, columnspacing=1.5)
save(fig, "figure2")

# ================================================================ Figure 3: segment-level correlations
A = pd.read_csv(corr_csv)
A = A[A.signal_metric == "SNR improvement"]
METHODS = [("IIR band-pass", "IIR band-pass"), ("FIR band-pass", "FIR band-pass"),
           ("Median + low-pass", "Median + low-pass"), ("Wavelet (db4, soft)", "Wavelet"),
           ("CNN-DAE [seen]", "CNN-DAE (seen)"), ("CNN-DAE [unseen_em]", "CNN-DAE (without EM)"),
           ("U-Net 1D [seen]", "U-Net 1D (seen)"), ("U-Net 1D [unseen_em]", "U-Net 1D (without EM)")]
PANELS = [("R-peak F1", "(a) R-peak F1"), ("Beat accuracy (RF)", "(b) Beat accuracy, RF"),
          ("Beat accuracy (CNN, clean DS1)", "(c) Beat accuracy, clean-trained 1D CNN"),
          ("Beat accuracy (CNN, denoised DS1)", "(d) Beat accuracy, 1D CNN (denoised DS1)")]
fig, axes = plt.subplots(2, 2, figsize=(W, 12.2 / 2.54), sharex=True, sharey=True)
rng = np.random.default_rng(0)  # horizontal offsets only, so that points do not overlap
for ax, (task, title) in zip(axes.flat, PANELS):
    for kind, off, mk, fc in [("pooled", -0.19, "o", "0.6"), ("within", 0.19, "^", "white")]:
        for j, (m, _) in enumerate(METHODS):
            v = A[(A.task == task) & (A.correlation == kind) & (A.method == m)].rho.values
            assert len(v) == 16
            ax.plot(j + off + rng.uniform(-0.09, 0.09, 16), v, marker=mk, ms=2.8, ls="none", mfc=fc, mec="0.3", mew=0.4)
            ax.plot([j + off - 0.16, j + off + 0.16], [np.median(v)] * 2, color="black", lw=1.5, solid_capstyle="butt")
    ax.axhline(0, color="0.5", lw=0.6, ls="--", zorder=0)
    ax.set_title(title, loc="left")
    ax.set_xticks(range(8))
    ax.set_xticklabels([s for _, s in METHODS], rotation=55, ha="right", rotation_mode="anchor")
    ax.spines[["top", "right"]].set_visible(False)
fig.supylabel("Spearman correlation, SNR improvement and task change", fontsize=8.5, x=0.012)
h = [Line2D([], [], marker="o", ls="none", ms=4, mfc="0.6", mec="0.3", label="All segments"),
     Line2D([], [], marker="^", ls="none", ms=4, mfc="white", mec="0.3", label="Within patients"),
     Line2D([], [], color="black", lw=1.5, label="Median of 16 conditions")]
fig.legend(handles=h, loc="lower center", ncol=3, frameon=False)
fig.subplots_adjust(left=0.095, right=0.99, top=0.957, bottom=0.31, wspace=0.07, hspace=0.2)
save(fig, "figure3")
