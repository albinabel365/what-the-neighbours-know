"""
L0 — spectral-only baselines on the full grid.

  1. generate dataset (if missing): data/r{r}_f{f}_s{s}.npz
  2. train RF + MLP on pooled pixels of train scenes (seeds 0-4)
  3. evaluate FCLS+shade, RF, MLP on every test scene (seeds 5-7)
  4. write results/l0_scenes.csv (one row per method x scene x class)
"""
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.ensemble import RandomForestRegressor

from generator import SceneParams, generate_scene, save_scene, CLASSES, ENDMEMBERS
from baselines import fcls_shade

HERE = Path(__file__).parent
DATA, RES = HERE / "data", HERE / "results"
RANGES, FACTORS, SEEDS = [8, 16, 32, 64], [4, 8, 16, 32], range(8)
TRAIN_SEEDS, TEST_SEEDS = [0, 1, 2, 3, 4], [5, 6, 7]
MAX_TRAIN_PX = 3000          # per training scene, so small-f scenes don't dominate
PURE = 0.95


def path(r, f, s):
    return DATA / f"r{r}_f{f}_s{s}.npz"


def ensure_data():
    DATA.mkdir(exist_ok=True)
    n = 0
    for r in RANGES:
        for f in FACTORS:
            for s in SEEDS:
                if not path(r, f, s).exists():
                    seed = int(1_000_000 * r + 1000 * f + s)
                    save_scene(generate_scene(SceneParams(factor=f, range_fine=r, seed=seed)),
                               path(r, f, s))
                    n += 1
    print(f"data ready ({n} new scenes)", flush=True)


def load(r, f, s):
    z = np.load(path(r, f, s))
    return z["image"], z["fractions"]


def to_px(img, frac):
    return img.reshape(img.shape[0], -1).T, frac.reshape(frac.shape[0], -1).T


def training_set(rng):
    X, Y = [], []
    for r in RANGES:
        for f in FACTORS:
            for s in TRAIN_SEEDS:
                x, y = to_px(*load(r, f, s))
                idx = rng.permutation(len(x))[:MAX_TRAIN_PX]
                X.append(x[idx]); Y.append(y[idx])
    return np.concatenate(X), np.concatenate(Y)


class MLP(torch.nn.Module):
    def __init__(self, b, k, h=64):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(b, h), torch.nn.GELU(),
            torch.nn.Linear(h, h), torch.nn.GELU(),
            torch.nn.Linear(h, k))

    def forward(self, x):
        return torch.softmax(self.net(x), -1)


def train_mlp(X, Y, seed=0, epochs=40):
    torch.manual_seed(seed)
    mu, sd = X.mean(0), X.std(0)
    Xt = torch.tensor((X - mu) / sd, dtype=torch.float32)
    Yt = torch.tensor(Y, dtype=torch.float32)
    m = MLP(X.shape[1], Y.shape[1])
    opt = torch.optim.Adam(m.parameters(), 3e-3)
    for _ in range(epochs):
        perm = torch.randperm(len(Xt))
        for i in range(0, len(Xt), 1024):
            b = perm[i:i + 1024]
            loss = ((m(Xt[b]) - Yt[b]) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    m.eval()

    def predict(x):
        with torch.no_grad():
            return m(torch.tensor((x - mu) / sd, dtype=torch.float32)).numpy()
    return predict


def metrics(pred, true):
    """Per-class rows: rmse/mae/bias on all, mixed and pure pixels."""
    mixed = true.max(1) < PURE
    rows = []
    for k, c in enumerate(CLASSES):
        e = pred[:, k] - true[:, k]
        row = {"class": c, "rmse": np.sqrt((e ** 2).mean()), "mae": np.abs(e).mean(),
               "bias": e.mean(), "n": len(e), "n_mixed": int(mixed.sum())}
        row["rmse_mixed"] = np.sqrt((e[mixed] ** 2).mean()) if mixed.any() else np.nan
        row["rmse_pure"] = np.sqrt((e[~mixed] ** 2).mean()) if (~mixed).any() else np.nan
        rows.append(row)
    return rows


def main():
    t0 = time.time()
    ensure_data()
    RES.mkdir(exist_ok=True)
    rng = np.random.default_rng(0)
    X, Y = training_set(rng)
    print(f"train pixels: {len(X)}  ({time.time()-t0:.0f}s)", flush=True)

    rf = RandomForestRegressor(n_estimators=200, min_samples_leaf=5, n_jobs=-1,
                               random_state=0).fit(X, Y)
    print(f"RF trained ({time.time()-t0:.0f}s)", flush=True)
    mlp = train_mlp(X, Y)
    print(f"MLP trained ({time.time()-t0:.0f}s)", flush=True)

    methods = {
        "FCLS+shade": lambda img: to_px(fcls_shade(img, ENDMEMBERS), img[:4])[0],
        "RF": lambda img: rf.predict(to_px(img, img)[0]),
        "MLP": lambda img: mlp(to_px(img, img)[0]),
    }
    out = []
    for r in RANGES:
        for f in FACTORS:
            for s in TEST_SEEDS:
                img, frac = load(r, f, s)
                _, y = to_px(img, frac)
                for name, fn in methods.items():
                    for row in metrics(fn(img), y):
                        out.append({"method": name, "range": r, "factor": f,
                                    "ratio": r / f, "seed": s, **row})
            print(f"  r={r} f={f} done ({time.time()-t0:.0f}s)", flush=True)

    with open(RES / "l0_scenes.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0].keys()))
        w.writeheader(); w.writerows(out)
    print(f"wrote {len(out)} rows in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
