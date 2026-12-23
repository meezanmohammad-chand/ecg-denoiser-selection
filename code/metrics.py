"""Signal-fidelity metrics, R-peak detection (downstream task 1) and rank agreement."""
import numpy as np
from scipy.signal import butter, find_peaks, sosfiltfilt
from scipy.stats import kendalltau

import config as C


# ---------------------------------------------------------- signal metrics
def _c(x):
    return x - np.mean(x)


def snr_db(clean, est):
    clean, est = _c(clean), _c(est)
    return 10 * np.log10(np.sum(clean ** 2) / (np.sum((clean - est) ** 2) + 1e-12))


def signal_metrics(clean, noisy, den):
    """Mean-removed metrics, so a constant offset is not counted as error."""
    c, d = _c(clean), _c(den)
    err = c - d
    return {
        "SNR_imp_dB": snr_db(clean, den) - snr_db(clean, noisy),
        "RMSE": float(np.sqrt(np.mean(err ** 2))),
        "PRD_%": float(100 * np.sqrt(np.sum(err ** 2) / (np.sum(c ** 2) + 1e-12))),
        "CosSim": float(np.dot(c, d) / (np.linalg.norm(c) * np.linalg.norm(d) + 1e-12)),
        "MAD": float(np.max(np.abs(err))),
    }


# ------------------------------------------------- R-peak detection (task 1)
_SOS_QRS = butter(2, [5, 15], btype="bandpass", fs=C.FS, output="sos")


def detect_rpeaks(x, fs=C.FS):
    """Pan-Tompkins-style detector: 5-15 Hz band-pass, derivative, square, 150 ms window,
    adaptive threshold, 200 ms refractory period, then snap to the local |amplitude| maximum."""
    y = sosfiltfilt(_SOS_QRS, x)
    y = np.diff(y, prepend=y[0]) ** 2
    w = int(0.15 * fs)
    y = np.convolve(y, np.ones(w) / w, mode="same")
    thr = 0.3 * np.percentile(y, 99)
    cand, _ = find_peaks(y, height=thr, distance=int(0.2 * fs))
    half = int(0.075 * fs)
    xb = x - np.median(x)
    out = []
    for p in cand:
        a, b = max(0, p - half), min(len(x), p + half)
        out.append(a + int(np.argmax(np.abs(xb[a:b]))))
    return np.unique(np.asarray(out, dtype=int))


def match_peaks(true, pred, fs=C.FS, tol_s=C.RPEAK_TOLERANCE_S, margin_s=0.2):
    """Greedy one-to-one matching within the tolerance; beats within margin_s of the
    segment edges are ignored on both sides. Returns TP, FP, FN."""
    tol, m = int(tol_s * fs), int(margin_s * fs)
    n = C.SEG_LEN
    true = np.asarray([t for t in true if m <= t < n - m])
    pred = np.asarray([p for p in pred if m <= p < n - m])
    used = np.zeros(len(pred), bool)
    tp = 0
    for t in true:
        if len(pred) == 0:
            break
        d = np.abs(pred - t).astype(float)
        d[used] = np.inf
        j = int(np.argmin(d))
        if d[j] <= tol:
            used[j] = True
            tp += 1
    return tp, int(len(pred) - used.sum()), int(len(true) - tp)


def rpeak_scores(tp, fp, fn):
    se = tp / (tp + fn) if tp + fn else 0.0
    ppv = tp / (tp + fp) if tp + fp else 0.0
    f1 = 2 * se * ppv / (se + ppv) if se + ppv else 0.0
    return {"Rpeak_Se": se, "Rpeak_PPV": ppv, "Rpeak_F1": f1}


# ------------------------------------------------------ rank agreement (G1)
def rank_agreement(signal_scores, task_scores):
    """Kendall's tau between the method ranking by a signal metric and by a downstream metric.
    Both inputs: dict method -> score (higher is better). Returns tau and p-value."""
    methods = sorted(signal_scores)
    a = [signal_scores[m] for m in methods]
    b = [task_scores[m] for m in methods]
    if len(methods) < 3 or len(set(np.round(b, 4))) == 1:
        return float("nan"), float("nan")   # too few methods, or all tied on the task metric
    tau, p = kendalltau(a, b)
    return float(tau), float(p)


# ------------------------------------------------ paired segment bootstrap
def _f1_from_counts(tp, fp, fn):
    se = tp / np.maximum(tp + fn, 1)
    ppv = tp / np.maximum(tp + fp, 1)
    return 2 * se * ppv / np.maximum(se + ppv, 1e-12)


def _macro_f1_from_conf(conf):
    """conf: (..., 16) flattened 4x4 confusion (true*4 + pred). Macro-F1 over classes present."""
    c = conf.reshape(conf.shape[:-1] + (4, 4))
    tp = np.diagonal(c, axis1=-2, axis2=-1)
    true_n, pred_n = c.sum(-1), c.sum(-2)
    f1 = 2 * tp / np.maximum(true_n + pred_n, 1e-12)
    present = true_n > 0
    return (f1 * present).sum(-1) / np.maximum(present.sum(-1), 1)


def bootstrap_diff(a, b, kind, n_boot=2000, seed=0):
    """Paired bootstrap over test segments of score(b) - score(a).
    kind 'rpeak': a, b are (n_seg, 3) arrays of TP, FP, FN per segment.
    kind 'beat' : a, b are (n_seg, 16) per-segment confusion counts.
    Returns observed difference and 95 % confidence interval."""
    rng = np.random.default_rng(seed)
    n = len(a)
    idx = rng.integers(0, n, size=(n_boot, n))
    if kind == "rpeak":
        f = lambda x: _f1_from_counts(*np.moveaxis(x, -1, 0))
    else:
        f = _macro_f1_from_conf
    obs = float(f(b.sum(0)) - f(a.sum(0)))
    sa = np.stack([a[i].sum(0) for i in idx])
    sb = np.stack([b[i].sum(0) for i in idx])
    d = f(sb) - f(sa)
    return obs, float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))
