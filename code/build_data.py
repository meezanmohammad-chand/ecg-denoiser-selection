"""Build data/ from local PhysioNet copies using the functions of data.py."""
import sys, numpy as np, wfdb
code, mitdb, nstdb, out = sys.argv[1:5]
sys.path.insert(0, code)
import data as D, config as C
def _load_record(rec, db):
    r = wfdb.rdrecord(f"{mitdb if db=='mitdb' else nstdb}/{rec}")
    ch = r.sig_name.index("MLII") if db == "mitdb" else C.LEAD   # MLII by name (record 114 has V5 on channel 0)
    return r.p_signal[:, ch].astype(np.float32)
def _load_ann(rec):
    a = wfdb.rdann(f"{mitdb}/{rec}", "atr"); return np.asarray(a.sample), np.asarray(a.symbol)
D._load_record, D._load_ann = _load_record, _load_ann
D.build_real(out)
