"""Classical ECG denoising baselines. Each function maps one 1-D segment -> denoised segment."""
import numpy as np
from scipy.signal import butter, firwin, filtfilt, medfilt, sosfiltfilt

import config as C

_SOS_BP = butter(4, [0.5, 40], btype="bandpass", fs=C.FS, output="sos")
_FIR_BP = firwin(1441, [0.5, 40], pass_zero=False, fs=C.FS, window="hamming")
_SOS_LP = butter(4, 40, btype="lowpass", fs=C.FS, output="sos")


def iir_bandpass(x):
    """Zero-phase 4th-order Butterworth band-pass, 0.5-40 Hz."""
    return sosfiltfilt(_SOS_BP, x)


def fir_bandpass(x):
    """Zero-phase linear-phase FIR band-pass (1441 taps, Hamming), 0.5-40 Hz."""
    return filtfilt(_FIR_BP, [1.0], x, padlen=min(3 * len(_FIR_BP), len(x) - 1))


def median_baseline_lowpass(x):
    """Two-stage median baseline removal (200 ms, 600 ms; de Chazal 2004) + 40 Hz low-pass."""
    k1 = int(0.2 * C.FS) | 1
    k2 = int(0.6 * C.FS) | 1
    baseline = medfilt(medfilt(x, k1), k2)
    return sosfiltfilt(_SOS_LP, x - baseline)


def wavelet_soft(x, wavelet="db4", level=9):
    """Wavelet soft-thresholding (Donoho VisuShrink): noise sigma estimated once from the finest
    detail level (MAD / 0.6745), universal threshold applied to all detail levels; the deepest
    approximation (about 0-0.35 Hz with db4, level 9, 360 Hz) is set to zero to remove baseline wander.
    The level is capped so no level suffers boundary effects."""
    import pywt
    level = min(level, pywt.dwt_max_level(len(x), pywt.Wavelet(wavelet).dec_len))
    coeffs = pywt.wavedec(x, wavelet, level=level)
    coeffs[0] = np.zeros_like(coeffs[0])
    sigma = np.median(np.abs(coeffs[-1])) / 0.6745
    thr = sigma * np.sqrt(2 * np.log(len(x)))
    for i in range(1, len(coeffs)):
        coeffs[i] = pywt.threshold(coeffs[i], thr, mode="soft")
    return pywt.waverec(coeffs, wavelet)[:len(x)]


FILTERS = {
    "IIR band-pass": iir_bandpass,
    "FIR band-pass": fir_bandpass,
    "Median + low-pass": median_baseline_lowpass,
    "Wavelet (db4, soft)": wavelet_soft,
}


def available_filters():
    """Skip the wavelet filter if PyWavelets is not installed (offline test only)."""
    try:
        import pywt  # noqa: F401
        return dict(FILTERS)
    except ImportError:
        print("PyWavelets not installed: skipping the wavelet filter (pip install PyWavelets)")
        return {k: v for k, v in FILTERS.items() if not k.startswith("Wavelet")}
