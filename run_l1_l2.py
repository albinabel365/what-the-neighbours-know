"""
L1 — random forest on spectrum + neighbourhood statistics (3x3 and 5x5 mean/sd).
L2 — small fully convolutional network (receptive field 9x9 coarse pixels).

Same data, split and metrics as L0. Each method is trained with 3 training seeds
(precision over training). Writes results/l12_scenes.csv (same schema as L0 plus
train_seed).
"""
import csv
import time

import numpy as np
import torch
from scipy.ndimage import uniform_filter
from sklearn.ensemble import RandomForestRegressor

from run_l0 import (RANGES, FACTORS, TRAIN_SEEDS, TEST_SEEDS, MAX_TRAIN_PX, RES,
                    load, to_px, metrics)

TRAIN_RUNS = [0, 1, 2]
torch.set_num_threads(max(1, torch.get_num_threads()))


# ------------------------------------------------------------------ L1 features
def neigh_features(img):
    """(bands,H,W) -> (H*W, F): own spectrum + mean/sd over 3x3 and 5x5 (wrap)."""
    feats = [img]
    for size in (3, 5):
        m = np.stack([uniform_filter(b, size, mode="wrap") for b in img])
        m2 = np.stack([uniform_filter(b * b, size, mode="wrap") for b in img])
        feats += [m, np.sqrt(np.clip(m2 - m * m, 0, None))]
    f = np.concatenate(feats)
    return f.reshape(f.shape[0], -1).T


def l1_training_set(rng):
    X, Y = [], []
    for r in RANGES:
        for f in FACTORS:
            for s in TRAIN_SEEDS:
                img, frac = load(r, f, s)
                x = neigh_features(img)
                y = frac.reshape(frac.shape[0], -1).T
                idx = rng.permutation(len(x))[:MAX_TRAIN_PX]
                X.append(x[idx]); Y.append(y[idx])
    return np.concatenate(X), np.concatenate(Y)


# ------------------------------------------------------------------ L2 CNN
class FCN(torch.nn.Module):
    """4 circular-padded conv layers, softmax output. kernel=3 -> 9x9 receptive
    field; kernel=1 -> per-pixel control (same model and training, no context)."""

    def __init__(self, b=4, k=4, h=32, kernel=3):
        super().__init__()
        def conv(i, o):
            return torch.nn.Conv2d(i, o, kernel, padding=kernel // 2,
                                   padding_mode="circular" if kernel > 1 else "zeros")
        self.net = torch.nn.Sequential(
            conv(b, h), torch.nn.GELU(), conv(h, h), torch.nn.GELU(),
            conv(h, h), torch.nn.GELU(), conv(h, h), torch.nn.GELU(),
            torch.nn.Conv2d(h, k, 1))

    def forward(self, x):
        return torch.softmax(self.net(x), 1)


def train_fcn(seed, steps=3000, crop=16, batch=32, kernel=3, width=32):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    scenes = [load(r, f, s) for r in RANGES for f in FACTORS for s in TRAIN_SEEDS]
    allpx = np.concatenate([im.reshape(4, -1) for im, _ in scenes], 1)
    mu, sd = allpx.mean(1)[:, None, None], allpx.std(1)[:, None, None]
    scenes = [((im - mu) / sd, fr) for im, fr in scenes]
    model = FCN(kernel=kernel, h=width)
    opt = torch.optim.Adam(model.parameters(), 2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for step in range(steps):
        xs, ys = [], []
        for i in rng.integers(0, len(scenes), batch):
            im, fr = scenes[i]
            H = im.shape[1]
            # random circular crop (scenes are periodic)
            y0, x0 = rng.integers(0, H, 2)
            rows = (np.arange(crop) + y0) % H
            cols = (np.arange(crop) + x0) % H
            xs.append(im[:, rows][:, :, cols]); ys.append(fr[:, rows][:, :, cols])
        x = torch.tensor(np.stack(xs), dtype=torch.float32)
        y = torch.tensor(np.stack(ys), dtype=torch.float32)
        loss = ((model(x) - y) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    model.eval()

    def predict(img):
        with torch.no_grad():
            x = torch.tensor(((img - mu) / sd)[None], dtype=torch.float32)
            p = model(x)[0].numpy()
        return p.reshape(p.shape[0], -1).T
    return predict


def main():
    t0 = time.time()
    out = []

    def evaluate(name, run, fn):
        for r in RANGES:
            for f in FACTORS:
                for s in TEST_SEEDS:
                    img, frac = load(r, f, s)
                    _, y = to_px(img, frac)
                    for row in metrics(fn(img), y):
                        out.append({"method": name, "range": r, "factor": f, "ratio": r / f,
                                    "seed": s, "train_seed": run, **row})

    for run in TRAIN_RUNS:
        X, Y = l1_training_set(np.random.default_rng(run))
        rf = RandomForestRegressor(n_estimators=100, min_samples_leaf=5, n_jobs=-1,
                                   random_state=run).fit(X, Y)
        evaluate("L1 RF+neigh", run, lambda img: rf.predict(neigh_features(img)))
        print(f"L1 run {run} done ({time.time()-t0:.0f}s)", flush=True)
        del rf

    for run in TRAIN_RUNS:
        fcn = train_fcn(run)
        evaluate("L2 CNN", run, fcn)
        print(f"L2 run {run} done ({time.time()-t0:.0f}s)", flush=True)

    with open(RES / "l12_scenes.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0].keys()))
        w.writeheader(); w.writerows(out)
    print(f"wrote {len(out)} rows in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
