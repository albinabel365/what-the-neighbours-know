"""
L4 — transformer + semivariogram clue.

Extra per-pixel input channels, computed on the full (standardised) scene before
cropping, so crops carry true context:

  variogram  (L4):     local empirical semivariogram over a 15x15 window, per band,
                       at lags |h| = 1 (axes), sqrt2 (diagonals), 2, 3 (axes)
                       -> 16 channels; plus the same for the whole scene -> 16.
                       log(gamma) is used. 32 channels in all.
  window stats (ctrl): local 15x15 mean, sd, min, max per band (16) + scene-wide
                       same (16). Same channel count, no variogram.

The control separates "the variogram is informative" from "a wider window is
informative". Model and recipe = L3 (neighbourhood-attention transformer).

usage: python run_l4.py <threads> <train_seed> <variogram|stats|variogram_local>
       -> results/l4_<kind>_scenes_seed<k>.csv
"""
import csv
import sys
import time

import numpy as np
import torch
from scipy.ndimage import uniform_filter, minimum_filter, maximum_filter

from run_l0 import RANGES, FACTORS, TRAIN_SEEDS, TEST_SEEDS, RES, load, to_px, metrics
from run_l3 import NATransformer

WIN = 15
LAGS = {"1": [(0, 1), (1, 0)], "sqrt2": [(1, 1), (1, -1)], "2": [(0, 2), (2, 0)], "3": [(0, 3), (3, 0)]}
EPS = 1e-6


def variogram_features(z):
    """z: (bands,H,W) standardised -> (32,H,W)."""
    local, glob = [], []
    for band in z:
        for shifts in LAGS.values():
            sq = np.mean([(band - np.roll(band, s, (0, 1))) ** 2 for s in shifts], 0) / 2
            local.append(np.log(uniform_filter(sq, WIN, mode="wrap") + EPS))
            glob.append(np.full_like(band, np.log(sq.mean() + EPS)))
    return np.stack(local + glob).astype(np.float32)


def stats_features(z):
    """Same channel count, no variogram: local and scene mean/sd/min/max."""
    local, glob = [], []
    for band in z:
        m = uniform_filter(band, WIN, mode="wrap")
        sd = np.sqrt(np.clip(uniform_filter(band ** 2, WIN, mode="wrap") - m ** 2, 0, None))
        local += [m, sd, minimum_filter(band, WIN, mode="wrap"), maximum_filter(band, WIN, mode="wrap")]
        glob += [np.full_like(band, v) for v in (band.mean(), band.std(), band.min(), band.max())]
    return np.stack(local + glob).astype(np.float32)


def variogram_local_features(z):
    """Diagnostic (H1/H2): the 16 local variogram channels only, no scene-wide ones."""
    return variogram_features(z)[:16]


FEATS = {"variogram": variogram_features, "stats": stats_features,
         "variogram_local": variogram_local_features}


def prepare(kind):
    scenes = [load(r, f, s) for r in RANGES for f in FACTORS for s in TRAIN_SEEDS]
    allpx = np.concatenate([im.reshape(4, -1) for im, _ in scenes], 1)
    mu, sd = allpx.mean(1)[:, None, None], allpx.std(1)[:, None, None]

    def inputs(img):
        z = (img - mu) / sd
        return np.concatenate([z, FEATS[kind](z)]).astype(np.float32)

    train = [(inputs(im), fr) for im, fr in scenes]
    allf = np.concatenate([x.reshape(x.shape[0], -1) for x, _ in train], 1)
    fmu, fsd = allf.mean(1)[:, None, None], allf.std(1)[:, None, None] + 1e-6
    fmu[:4], fsd[:4] = 0, 1                     # spectral channels already standardised
    norm = lambda x: (x - fmu) / fsd
    return [(norm(x), fr) for x, fr in train], (lambda img: norm(inputs(img)))


def train(seed, kind, steps=3000, crop=16, batch=32):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    scenes, make_input = prepare(kind)
    model = NATransformer(b=scenes[0][0].shape[0])
    opt = torch.optim.Adam(model.parameters(), 2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for step in range(steps):
        xs, ys = [], []
        for i in rng.integers(0, len(scenes), batch):
            x, fr = scenes[i]
            H = x.shape[1]
            y0, x0 = rng.integers(0, H, 2)
            rows, cols = (np.arange(crop) + y0) % H, (np.arange(crop) + x0) % H
            xs.append(x[:, rows][:, :, cols]); ys.append(fr[:, rows][:, :, cols])
        loss = ((model(torch.tensor(np.stack(xs))) - torch.tensor(np.stack(ys))) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if step % 1000 == 0:
            print(f"    step {step} loss {loss.item():.4f}", flush=True)
    model.eval()

    def predict(img):
        with torch.no_grad():
            p = model(torch.tensor(make_input(img)[None]))[0].numpy()
        return p.reshape(p.shape[0], -1).T
    return predict


def main():
    torch.set_num_threads(int(sys.argv[1]))
    run, kind = int(sys.argv[2]), sys.argv[3]
    name = {"variogram": "L4 Transformer+variogram", "stats": "L4c Transformer+window stats",
            "variogram_local": "L4L Transformer+local variogram"}[kind]
    t0 = time.time()
    fn = train(run, kind)
    print(f"{name} run {run} trained ({time.time()-t0:.0f}s)", flush=True)
    out = []
    for r in RANGES:
        for f in FACTORS:
            for s in TEST_SEEDS:
                img, frac = load(r, f, s)
                _, y = to_px(img, frac)
                for row in metrics(fn(img), y):
                    out.append({"method": name, "range": r, "factor": f, "ratio": r / f,
                                "seed": s, "train_seed": run, **row})
    with open(RES / f"l4_{kind}_scenes_seed{run}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0].keys()))
        w.writeheader(); w.writerows(out)
    print(f"wrote {len(out)} rows in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
