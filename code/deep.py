"""Deep denoisers (PyTorch): a fully convolutional denoising autoencoder (FCN-DAE, after
Chiang et al. 2019) and a small 1-D U-Net. Train with:

  python deep.py --data data --model dae  --regime seen       --out models
  python deep.py --data data --model unet --regime unseen_em  --out models

regime 'seen'      : training noise = BW, MA, EM and their mixture
regime 'unseen_em' : training noise = BW and MA only (EM never seen) -> tests generalisation to EM
Training uses DS1 patients and the training 70 % of each noise record only.
"""
import argparse
import os
import time

import numpy as np
import torch
import torch.nn as nn

import config as C
import data as D

REGIMES = {
    "seen": ["bw", "ma", "em", "bw+ma+em"],
    "unseen_em": ["bw", "ma", "bw+ma"],
}


# ------------------------------------------------------------------ models
class FCNDAE(nn.Module):
    """Fully convolutional denoising autoencoder."""

    def __init__(self, ch=(16, 32, 64, 64)):
        super().__init__()
        enc, dec, c_in = [], [], 1
        for c in ch:
            enc += [nn.Conv1d(c_in, c, 15, stride=2, padding=7), nn.BatchNorm1d(c), nn.ELU()]
            c_in = c
        for c in list(reversed(ch[:-1])) + [16]:
            dec += [nn.ConvTranspose1d(c_in, c, 16, stride=2, padding=7), nn.BatchNorm1d(c), nn.ELU()]
            c_in = c
        self.enc, self.dec = nn.Sequential(*enc), nn.Sequential(*dec)
        self.out = nn.Conv1d(c_in, 1, 15, padding=7)

    def forward(self, x):
        n = x.shape[-1]
        y = self.out(self.dec(self.enc(x)))
        return y[..., :n]


class _Block(nn.Module):
    def __init__(self, a, b):
        super().__init__()
        self.f = nn.Sequential(nn.Conv1d(a, b, 9, padding=4), nn.BatchNorm1d(b), nn.ReLU(),
                               nn.Conv1d(b, b, 9, padding=4), nn.BatchNorm1d(b), nn.ReLU())

    def forward(self, x):
        return self.f(x)


class UNet1D(nn.Module):
    """Small 1-D U-Net with skip connections (461,649 parameters)."""

    def __init__(self, ch=(16, 32, 64, 128)):
        super().__init__()
        self.downs, self.ups, self.upc = nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
        a = 1
        for c in ch:
            self.downs.append(_Block(a, c))
            a = c
        for c in reversed(ch[:-1]):
            self.ups.append(nn.ConvTranspose1d(a, c, 2, stride=2))
            self.upc.append(_Block(2 * c, c))
            a = c
        self.pool = nn.MaxPool1d(2)
        self.out = nn.Conv1d(a, 1, 1)

    def forward(self, x):
        n = x.shape[-1]
        pad = (-n) % 8
        x = nn.functional.pad(x, (0, pad), mode="reflect")
        skips = []
        for i, d in enumerate(self.downs):
            x = d(x)
            if i < len(self.downs) - 1:
                skips.append(x)
                x = self.pool(x)
        for up, conv, s in zip(self.ups, self.upc, reversed(skips)):
            x = conv(torch.cat([up(x), s], 1))
        return self.out(x)[..., :n]


MODELS = {"dae": FCNDAE, "unet": UNet1D}
NAMES = {"dae": "CNN-DAE", "unet": "U-Net 1D"}


# --------------------------------------------------------- normalisation
def _norm(noisy):
    """Per-segment scaling from the NOISY input only (no clean information at test time)."""
    mu = noisy.mean(axis=-1, keepdims=True)
    sd = noisy.std(axis=-1, keepdims=True) + 1e-6
    return (noisy - mu) / sd, mu, sd


# -------------------------------------------------------------- training
def train(data_dir, model_name, regime, out, epochs, batch, lr, device, seed=C.SEED):
    path = os.path.join(out, f"{model_name}_{regime}.pt")
    if os.path.exists(path):
        print("already trained, skipping:", path)
        return
    rng = np.random.default_rng(seed)    # seed varies init, batch order and training-noise draws
    torch.manual_seed(seed)
    clean, _, rec = D.load_split(data_dir, "train")
    noise = D.load_noise(data_dir, "train")
    # hold out 2 training patients for validation (still DS1, never DS2)
    val_recs = sorted(set(rec))[-2:]
    vmask = np.isin(rec, val_recs)
    tr_clean, va_clean = clean[~vmask], clean[vmask]
    va_noisy = np.concatenate([D.add_noise(va_clean, noise, nt, s, np.random.default_rng(s + 7))
                               for nt in REGIMES[regime] for s in (-6, 0, 6)])
    va_clean_rep = np.concatenate([va_clean for _ in REGIMES[regime] for _ in (-6, 0, 6)])

    model = MODELS[model_name]().to(device)
    print(f"{NAMES[model_name]} [{regime}]: {sum(p.numel() for p in model.parameters()):,} parameters")
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=3)
    best, best_state = np.inf, None
    start_ep = 0
    ckpt = path + ".resume"          # per-epoch checkpoint so an interrupted run continues identically
    if os.path.exists(ckpt):
        r = torch.load(ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(r["model_state"])
        opt.load_state_dict(r["opt"])
        sched.load_state_dict(r["sched"])
        rng.bit_generator.state = r["np_rng"]
        torch.set_rng_state(r["torch_rng"])
        best, best_state, start_ep = r["best"], r["best_state"], r["epoch"]
        print(f"resumed from epoch {start_ep}")

    for ep in range(start_ep, epochs):
        t0 = time.time()
        model.train()
        idx = rng.permutation(len(tr_clean))
        losses = []
        for i in range(0, len(idx), batch):
            b = tr_clean[idx[i:i + batch]]
            nt = REGIMES[regime][rng.integers(len(REGIMES[regime]))]
            snr = rng.uniform(-6, 12)
            noisy = D.add_noise(b, noise, nt, snr, rng)
            xn, mu, sd = _norm(noisy)
            yt = (b - mu) / sd
            x = torch.tensor(xn[:, None], dtype=torch.float32, device=device)
            y = torch.tensor(yt[:, None], dtype=torch.float32, device=device)
            loss = nn.functional.l1_loss(model(x), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        va = _val_loss(model, va_noisy, va_clean_rep, device)
        sched.step(va)
        if va < best:
            best, best_state = va, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print(f"epoch {ep + 1:>2}/{epochs}  train L1 {np.mean(losses):.4f}  val L1 {va:.4f}  ({time.time() - t0:.0f}s)")
        os.makedirs(out, exist_ok=True)
        torch.save({"model_state": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "np_rng": rng.bit_generator.state, "torch_rng": torch.get_rng_state(), "best": best,
                    "best_state": best_state, "epoch": ep + 1}, ckpt + ".tmp")
        os.replace(ckpt + ".tmp", ckpt)

    os.makedirs(out, exist_ok=True)
    torch.save({"model": model_name, "regime": regime, "seed": seed, "best_val_L1": best, "state": best_state}, path)
    os.remove(ckpt)
    print("saved", path)


@torch.no_grad()
def _val_loss(model, noisy, clean, device):
    model.eval()
    xn, mu, sd = _norm(noisy)
    yt = (clean - mu) / sd
    out = []
    for i in range(0, len(xn), 64):
        x = torch.tensor(xn[i:i + 64, None], dtype=torch.float32, device=device)
        out.append(model(x).cpu().numpy()[:, 0])
    return float(np.mean(np.abs(np.concatenate(out) - yt)))


# ------------------------------------------------------------- inference
class DeepDenoiser:
    """Wraps a saved model; call .batch(noisy_array) to denoise many segments at once."""

    def __init__(self, path, device=None):
        ck = torch.load(path, map_location="cpu")
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = MODELS[ck["model"]]().to(self.device)
        self.model.load_state_dict(ck["state"])
        self.model.eval()
        self.name = f"{NAMES[ck['model']]} [{ck['regime']}]"

    @torch.no_grad()
    def batch(self, noisy, bs=64):
        xn, mu, sd = _norm(noisy)
        out = []
        for i in range(0, len(xn), bs):
            x = torch.tensor(xn[i:i + bs, None], dtype=torch.float32, device=self.device)
            out.append(self.model(x).cpu().numpy()[:, 0])
        return np.concatenate(out) * sd + mu

    def __call__(self, x):
        return self.batch(x[None])[0]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--model", choices=list(MODELS), default="dae")
    ap.add_argument("--regime", choices=list(REGIMES), default="seen")
    ap.add_argument("--out", default="models")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=C.SEED)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", dev)
    train(a.data, a.model, a.regime, a.out, a.epochs, a.batch, a.lr, dev, a.seed)
