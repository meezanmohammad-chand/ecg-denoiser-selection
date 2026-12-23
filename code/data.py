"""Load MIT-BIH + NSTDB, cut 10-s segments, and build noisy test sets.

Real data:   python data.py --out data/            (needs internet and `pip install wfdb`)
Offline test: python data.py --synthetic --out data_synth/

Output: one .npz per split with clean segments, R-peak positions and record ids,
plus noise_train.npz / noise_test.npz holding the separated noise pieces.
"""
import argparse
import os

import numpy as np

import config as C


# ---------------------------------------------------------------- real data
def _load_record(rec, db):
    import wfdb
    r = wfdb.rdrecord(str(rec), pn_dir=db)
    ch = r.sig_name.index("MLII") if db == "mitdb" else C.LEAD   # by name: record 114 has V5 on channel 0
    return r.p_signal[:, ch].astype(np.float32)


def _load_ann(rec):
    import wfdb
    ann = wfdb.rdann(str(rec), "atr", pn_dir="mitdb")
    return np.asarray(ann.sample), np.asarray(ann.symbol)


def _beats_only(samp, sym):
    keep = np.array([s in C.BEAT_SYMBOLS for s in sym])
    return samp[keep]


def segment_record(sig, beats):
    """Cut a record into non-overlapping 10-s segments; keep beat positions inside each."""
    segs, peaks = [], []
    for start in range(0, len(sig) - C.SEG_LEN + 1, C.SEG_LEN):
        stop = start + C.SEG_LEN
        segs.append(sig[start:stop])
        inside = beats[(beats >= start) & (beats < stop)] - start
        peaks.append(inside.astype(np.int32))
    return segs, peaks


def build_real(out):
    os.makedirs(out, exist_ok=True)
    for name, recs in [("train", C.DS1_TRAIN), ("test", C.DS2_TEST)]:
        segs, peaks, rid, anns = [], [], [], {}
        for rec in recs:
            sig = _load_record(rec, "mitdb")
            anns[rec] = _load_ann(rec)
            s, p = segment_record(sig, _beats_only(*anns[rec]))
            segs += s
            peaks += p
            rid += [rec] * len(s)
            print(f"{name}: record {rec} -> {len(s)} segments")
        _save_split(out, name, segs, peaks, rid)
        _save_ann(out, name, anns)
    noise = {k: _load_record(v, "nstdb") for k, v in C.NOISE_RECORDS.items()}
    _save_noise(out, noise)


# ---------------------------------------------------------- synthetic data
def _synthetic_ecg(n_sec, fs, rng, hr=70):
    """Simple sum-of-Gaussians ECG (P, Q, R, S, T) with heart-rate jitter. For offline testing only."""
    t = np.arange(int(n_sec * fs)) / fs
    sig = np.zeros_like(t)
    beats, time = [], 0.5
    waves = [(-0.2, 0.025, 0.12), (-0.03, 0.01, -0.12), (0.0, 0.012, 1.0), (0.03, 0.01, -0.25), (0.25, 0.05, 0.3)]
    vwaves = [(0.0, 0.035, 1.3), (0.06, 0.03, -0.6), (0.3, 0.07, -0.4)]   # wide QRS, no P: "V" beat
    symbols = []
    while time < n_sec - 0.5:
        is_v = rng.random() < 0.15
        for off, w, a in (vwaves if is_v else waves):
            sig += a * np.exp(-((t - time - off) ** 2) / (2 * w ** 2))
        beats.append(int(round(time * fs)))
        symbols.append("V" if is_v else "N")
        time += 60.0 / hr * (0.75 if is_v else 1 + 0.05 * rng.standard_normal())
    return sig.astype(np.float32), np.asarray(beats), np.asarray(symbols)


def _synthetic_noise(n, fs, rng):
    from scipy.signal import butter, sosfiltfilt
    t = np.arange(n) / fs
    bw = 0.6 * np.sin(2 * np.pi * 0.25 * t) + 0.3 * np.sin(2 * np.pi * 0.1 * t + 1)
    ma = sosfiltfilt(butter(4, [20, 120], "bandpass", fs=fs, output="sos"), rng.standard_normal(n))
    em = 0.05 * rng.standard_normal(n)
    for _ in range(n // (fs * 4)):          # sharp bursts every few seconds
        c = rng.integers(0, n)
        width = int(fs * rng.uniform(0.05, 0.3))
        em[c:c + width] += rng.uniform(-1.5, 1.5) * np.hanning(len(em[c:c + width]))
    return {"bw": bw.astype(np.float32), "ma": ma.astype(np.float32), "em": em.astype(np.float32)}


def build_synthetic(out, n_records=6, minutes=2):
    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(C.SEED)
    half = n_records // 2
    for name, ids in [("train", range(half)), ("test", range(half, n_records))]:
        segs, peaks, rid, anns = [], [], [], {}
        for i in ids:
            sig, beats, sym = _synthetic_ecg(minutes * 60, C.FS, rng, hr=rng.uniform(55, 95))
            s, p = segment_record(sig, beats)
            segs += s
            peaks += p
            rid += [1000 + i] * len(s)
            anns[1000 + i] = (beats, sym)
        _save_split(out, name, segs, peaks, rid)
        _save_ann(out, name, anns)
    _save_noise(out, _synthetic_noise(C.FS * 60 * 10, C.FS, rng))


# ---------------------------------------------------------------- helpers
def _save_split(out, name, segs, peaks, rid):
    peaks_obj = np.empty(len(peaks), dtype=object)
    peaks_obj[:] = peaks
    np.savez_compressed(os.path.join(out, f"{name}.npz"), clean=np.stack(segs),
                        peaks=peaks_obj, record=np.asarray(rid))


def _save_ann(out, name, anns):
    obj = lambda xs: np.array(list(xs) + [None], dtype=object)[:-1]
    np.savez_compressed(os.path.join(out, f"ann_{name}.npz"), record=np.array(list(anns)),
                        sample=obj(v[0] for v in anns.values()), symbol=obj(v[1] for v in anns.values()))


def _save_noise(out, noise):
    tr, te = {}, {}
    for k, v in noise.items():
        cut = int(len(v) * C.NOISE_TRAIN_FRACTION)
        tr[k], te[k] = v[:cut], v[cut:]
    np.savez_compressed(os.path.join(out, "noise_train.npz"), **tr)
    np.savez_compressed(os.path.join(out, "noise_test.npz"), **te)


def load_split(folder, name):
    d = np.load(os.path.join(folder, f"{name}.npz"), allow_pickle=True)
    return d["clean"], list(d["peaks"]), d["record"]


def load_noise(folder, part):
    d = np.load(os.path.join(folder, f"noise_{part}.npz"))
    return {k: d[k] for k in d.files}


def add_noise(clean, noise_pool, noise_type, snr_db, rng):
    """Add a randomly placed noise piece to each segment at the exact target SNR.

    noise_type: 'bw', 'ma', 'em' or a '+'-joined mix such as 'bw+ma+em' (equal-power mix).
    """
    kinds = noise_type.split("+")
    noisy = np.empty_like(clean)
    for i, x in enumerate(clean):
        n = np.zeros(len(x))
        for k in kinds:
            src = noise_pool[k]
            for _ in range(20):   # avoid near-silent pieces (possible in synthetic EM)
                start = rng.integers(0, len(src) - len(x))
                piece = src[start:start + len(x)].astype(np.float64)
                if np.std(piece) > 1e-3 * (np.std(src) + 1e-12):
                    break
            piece = piece - piece.mean() if k != "bw" else piece
            n += piece / (np.sqrt(np.mean(piece ** 2)) + 1e-12)
        p_sig = np.mean((x - x.mean()) ** 2)
        scale = np.sqrt(p_sig / (np.mean(n ** 2) * 10 ** (snr_db / 10)))
        noisy[i] = x + scale * n
    return noisy


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data")
    ap.add_argument("--synthetic", action="store_true", help="offline test data, no download")
    a = ap.parse_args()
    build_synthetic(a.out) if a.synthetic else build_real(a.out)
    print("done ->", a.out)
