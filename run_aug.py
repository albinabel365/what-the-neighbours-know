"""
Remedy test: radiometric augmentation.

During training, raw reflectances are multiplied by a random gain per band,
U(0.85, 1.15) — per sample for the MLP, per crop for the CNN — before the usual
standardisation. Deliberately wider than (and independent of) the shift test's
U(0.88, 1.12), so the augmentation is not tuned to the test.

Evaluates on the original test scenes and the shifted scenes.
usage: python run_aug.py <threads> [mlp,cnn,cnn8,l3] -> results/aug_<model>_scenes.csv
"""
import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch

import run_l0
from run_l0 import RANGES, FACTORS, TRAIN_SEEDS, TEST_SEEDS, RES, to_px, metrics, training_set, load, MLP
from run_l1_l2 import FCN
from run_l3 import NATransformer

HERE = Path(__file__).parent
GAIN = (0.85, 1.15)


def train_mlp_aug(seed=0, epochs=40):
    torch.manual_seed(seed)
    X, Y = training_set(np.random.default_rng(seed))
    mu, sd = X.mean(0), X.std(0)
    Xt, Yt = torch.tensor(X, dtype=torch.float32), torch.tensor(Y, dtype=torch.float32)
    mu_t, sd_t = torch.tensor(mu, dtype=torch.float32), torch.tensor(sd, dtype=torch.float32)
    m = MLP(X.shape[1], Y.shape[1])
    opt = torch.optim.Adam(m.parameters(), 3e-3)
    for _ in range(epochs):
        perm = torch.randperm(len(Xt))
        for i in range(0, len(Xt), 1024):
            b = perm[i:i + 1024]
            g = torch.empty(len(b), X.shape[1]).uniform_(*GAIN)
            loss = ((m((Xt[b] * g - mu_t) / sd_t) - Yt[b]) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    m.eval()

    def predict(img):
        x = to_px(img, img)[0]
        with torch.no_grad():
            return m(torch.tensor((x - mu) / sd, dtype=torch.float32)).numpy()
    return predict


def train_spatial_aug(model, seed=0, steps=3000, crop=16, batch=32, gain=GAIN):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    scenes = [load(r, f, s) for r in RANGES for f in FACTORS for s in TRAIN_SEEDS]
    allpx = np.concatenate([im.reshape(4, -1) for im, _ in scenes], 1)
    mu, sd = allpx.mean(1)[:, None, None], allpx.std(1)[:, None, None]
    opt = torch.optim.Adam(model.parameters(), 2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for step in range(steps):
        xs, ys = [], []
        for i in rng.integers(0, len(scenes), batch):
            im, fr = scenes[i]
            H = im.shape[1]
            y0, x0 = rng.integers(0, H, 2)
            rows, cols = (np.arange(crop) + y0) % H, (np.arange(crop) + x0) % H
            g = rng.uniform(*gain, (4, 1, 1))
            xs.append((im[:, rows][:, :, cols] * g - mu) / sd)
            ys.append(fr[:, rows][:, :, cols])
        x = torch.tensor(np.stack(xs), dtype=torch.float32)
        y = torch.tensor(np.stack(ys), dtype=torch.float32)
        loss = ((model(x) - y) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if step % 1000 == 0:
            print(f"    step {step} loss {loss.item():.4f}", flush=True)
    model.eval()

    def predict(img):
        with torch.no_grad():
            p = model(torch.tensor(((img - mu) / sd)[None], dtype=torch.float32))[0].numpy()
        return p.reshape(p.shape[0], -1).T
    predict.model, predict.mu, predict.sd = model, mu, sd
    return predict


def main():
    torch.set_num_threads(int(sys.argv[1]))
    which = sys.argv[2] if len(sys.argv) > 2 else "mlp,cnn"
    t0 = time.time()
    for name in which.split(","):
        if name == "mlp":
            label, fn = "MLP+aug", train_mlp_aug()
        elif name == "cnn":
            torch.manual_seed(0)
            label, fn = "L2 CNN+aug", train_spatial_aug(FCN())
        elif name == "cnn8":
            torch.manual_seed(0)
            label, fn = "L2 CNN+aug8", train_spatial_aug(FCN(), gain=(0.92, 1.08))
        elif name == "l3":
            torch.manual_seed(0)
            label, fn = "L3 Transformer+aug", train_spatial_aug(NATransformer())
            torch.save({"state": fn.model.state_dict(), "mu": fn.mu, "sd": fn.sd},
                       RES / "l3aug_model_seed0.pt")
        print(f"{label} trained ({time.time()-t0:.0f}s)", flush=True)
        out = []
        for world, folder in [("original", run_l0.DATA), ("shift", HERE / "data_shift")]:
            for r in RANGES:
                for f in FACTORS:
                    for s in TEST_SEEDS:
                        z = np.load(folder / f"r{r}_f{f}_s{s}.npz")
                        _, y = to_px(z["image"], z["fractions"])
                        for row in metrics(fn(z["image"]), y):
                            out.append({"world": world, "method": label, "range": r, "factor": f,
                                        "ratio": r / f, "seed": s, "train_seed": 0, **row})
        with open(RES / f"aug_{name}_scenes.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(out[0].keys()))
            w.writeheader(); w.writerows(out)
        print(f"{label} evaluated, wrote {len(out)} rows ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
