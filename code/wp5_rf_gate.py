"""WP5 gate: the RF retrained here must reproduce the frozen WP2 RF on MIT-BIH DS2 (clean, No denoising)."""
import sys, numpy as np
code, dm, frozen = sys.argv[1:4]
sys.path.insert(0, code)
import beats as B, data as D
clf = B.BeatClassifier(dm)
clean, _, _ = D.load_split(dm, "test")
pred = clf.rf.predict(B.features(clean, clf.test_table)).astype(np.int8)
ref = np.load(frozen)["clean|none|No denoising"]
print("RF gate: beats", len(pred), "identical", int((pred == ref).sum()), "->", "PASS" if np.array_equal(pred, ref) else "FAIL")
