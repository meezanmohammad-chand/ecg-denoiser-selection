"""WP5 step 1: dataset compatibility checks on CLEAN INCART (no denoiser or classifier output is looked at).
usage: python wp5_compat.py CODE DATA_INCART DATA_MIT OUT.txt"""
import collections, os, sys
import numpy as np
code, di, dm, out = sys.argv[1:5]
sys.path.insert(0, code)
import beats as B, config as C, data as D
L = []
p = lambda *a: (L.append(" ".join(str(x) for x in a)), print(*a))
for name, d in (("MIT-BIH DS2", dm), ("INCART", di)):
    clean, peaks, rec = D.load_split(d, "test")
    t = B.beat_table(d, "test")
    cnt = np.bincount(t["y"], minlength=4)
    p(f"{name}: {len(clean)} segments, {len(set(rec))} records, scored beats {dict(zip(B.CLASSES, cnt.tolist()))}, "
      f"annotated beats in segments {sum(len(x) for x in peaks)}")
    # amplitude: segment std (mV) and R amplitude
    sd = clean.std(1)
    p(f"  segment SD (mV) median {np.median(sd):.3f} IQR {np.percentile(sd,25):.3f}-{np.percentile(sd,75):.3f}")
    # alignment: offset of annotation to local max |x - median| within +-75 ms (same snap rule as the R-peak detector)
    half = int(0.075 * C.FS); offs = []
    for s, pos in zip(t["seg"], t["pos"]):
        x = clean[s]; xb = x - np.median(x); a = pos - half
        offs.append(a + int(np.argmax(np.abs(xb[a:pos + half]))) - pos)
    offs = np.abs(np.array(offs)) / C.FS * 1000
    p(f"  |annotation - local abs max| (ms): median {np.median(offs):.1f}, 90th pct {np.percentile(offs,90):.1f}, >50 ms {np.mean(offs>50)*100:.1f} %")
    rr = t["rr"][:, 0]
    p(f"  RR pre (s) median {np.median(rr):.3f}")
# excluded symbols in INCART (not in AAMI map)
a = np.load(os.path.join(di, "ann_test.npz"), allow_pickle=True)
sym = collections.Counter(s for ss in a["symbol"] for s in ss)
p("INCART annotation symbols:", dict(sym.most_common()))
p("beat symbols not classified (not in AAMI map, kept as beats for R-peak):", {k: v for k, v in sym.items() if k in C.BEAT_SYMBOLS and k not in B.AAMI})
open(out, "w").write("\n".join(L) + "\n")
