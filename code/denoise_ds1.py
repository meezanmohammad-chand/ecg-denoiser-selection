"""WP3 matched preprocessing: pass the CLEAN DS1 training segments through one denoiser and save them.
usage: python denoise_ds1.py CODE DATA OUT_NPZ  (--filter NAME | --model PATH)"""
import argparse, sys
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("code"); ap.add_argument("data"); ap.add_argument("out")
ap.add_argument("--filter"); ap.add_argument("--model")
a = ap.parse_args()
sys.path.insert(0, a.code)
import torch; torch.set_num_threads(1)
import data as D, filters as F
from run_all import denoise_all
clean, _, _ = D.load_split(a.data, "train")
if a.filter:
    fn, name = F.available_filters()[a.filter], a.filter
else:
    import deep
    fn = deep.DeepDenoiser(a.model); name = fn.name
den = denoise_all(fn, clean).astype(np.float32)
np.savez(a.out, den=den, method=name)
print("saved", a.out, name, den.shape)
