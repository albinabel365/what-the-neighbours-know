"""
Real-data check (Amendment 14). One geographic fold per call.

usage: python run_real.py <threads> <test_tile>  -> results/real_<test_tile>.csv
"""
import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.ensemble import RandomForestRegressor

from run_l0 import MLP, metrics
from run_l1_l2 import FCN
from run_l3 import NATransformer
from baselines import fcls_shade

HERE = Path(__file__).parent
DATA, RES = HERE / "data_real", HERE / "results"
TILES = ["m_3807526_se_18_1", "m_3907526_ne_18_1", "m_3907650_se_18_1", "m_3907731_nw_18_1"]
FACTORS = [4, 8, 16, 32]
PX_PER_SCENE, EVAL_PX, BORDER, AUG = 20000, 40000, 4, (0.92, 1.08)


def load(tile, f):
    z = np.load(DATA / f"{tile}_f{f}.npz")
    return z["image"], z["fractions"], z["valid"]


def pixels(img, frac, valid, n, rng):
    idx = np.flatnonzero(valid.ravel())
    idx = rng.choice(idx, min(n, len(idx)), replace=False)
    return img.reshape(4, -1)[:, idx].T, frac.reshape(4, -1)[:, idx].T


def train_spatial(model, scenes, mu, sd, aug, seed=0, steps=3000, crop=16, batch=32):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    opt = torch.optim.Adam(model.parameters(), 2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for step in range(steps):
        xs, ys, ms = [], [], []
        for i in rng.integers(0, len(scenes), batch):
            im, fr, va = scenes[i]
            y0, x0 = rng.integers(0, im.shape[1] - crop), rng.integers(0, im.shape[2] - crop)
            sl = (slice(y0, y0 + crop), slice(x0, x0 + crop))
            g = rng.uniform(*aug, (4, 1, 1)) if aug else 1.0
            xs.append((im[:, sl[0], sl[1]] * g - mu) / sd)
            ys.append(fr[:, sl[0], sl[1]]); ms.append(va[sl])
        x = torch.tensor(np.stack(xs), dtype=torch.float32)
        y = torch.tensor(np.stack(ys), dtype=torch.float32)
        m = torch.tensor(np.stack(ms), dtype=torch.float32)[:, None]
        loss = (((model(x) - y) ** 2) * m).sum() / (m.sum() * 4 + 1e-9)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    model.eval()

    def predict(img, tile=256, halo=8):
        z = torch.tensor((img - mu) / sd, dtype=torch.float32)
        H, W = z.shape[1:]
        out = np.zeros((4, H, W), np.float32)
        with torch.no_grad():
            for y0 in range(0, H, tile):
                for x0 in range(0, W, tile):
                    ya, xa = max(0, y0 - halo), max(0, x0 - halo)
                    yb, xb = min(H, y0 + tile + halo), min(W, x0 + tile + halo)
                    p = model(z[None, :, ya:yb, xa:xb])[0].numpy()
                    out[:, y0:min(H, y0 + tile), x0:min(W, x0 + tile)] = \
                        p[:, y0 - ya:y0 - ya + min(tile, H - y0), x0 - xa:x0 - xa + min(tile, W - x0)]
        return out
    return predict


def main():
    torch.set_num_threads(int(sys.argv[1]))
    test_tile = sys.argv[2]
    train_tiles = [t for t in TILES if t != test_tile]
    t0 = time.time()
    rng = np.random.default_rng(0)
    scenes = [load(t, f) for t in train_tiles for f in FACTORS]

    # spectral training pixels, normalisation, endmembers
    X, Y = zip(*[pixels(*s, PX_PER_SCENE, rng) for s in scenes])
    X, Y = np.concatenate(X), np.concatenate(Y)
    mu, sd = X.mean(0), X.std(0)
    mu3, sd3 = mu[:, None, None], sd[:, None, None]
    pure = [np.concatenate([im.reshape(4, -1)[:, (fr.reshape(4, -1)[k] >= 0.99) & va.ravel()].T
                            for t in train_tiles for im, fr, va in [load(t, 4)]]) for k in range(4)]
    E = np.stack([p.mean(0) for p in pure])
    print("endmembers (B,G,R,NIR):\n", np.round(E, 3), flush=True)

    rf = RandomForestRegressor(n_estimators=200, min_samples_leaf=5, n_jobs=-1, random_state=0).fit(X, Y)
    torch.manual_seed(0)
    mlp = MLP(4, 4); opt = torch.optim.Adam(mlp.parameters(), 3e-3)
    Xt, Yt = torch.tensor((X - mu) / sd, dtype=torch.float32), torch.tensor(Y, dtype=torch.float32)
    for _ in range(40):
        perm = torch.randperm(len(Xt))
        for i in range(0, len(Xt), 1024):
            b = perm[i:i + 1024]
            l = ((mlp(Xt[b]) - Yt[b]) ** 2).mean(); opt.zero_grad(); l.backward(); opt.step()
    mlp.eval()
    print(f"spectral models trained ({time.time()-t0:.0f}s)", flush=True)

    spatial = {}
    for name, model, aug in [("L2 CNN", FCN(), None), ("L2 CNN+aug8", FCN(), AUG),
                             ("L3 Transformer", NATransformer(), None),
                             ("L3 Transformer+aug8", NATransformer(), AUG)]:
        torch.manual_seed(0)
        spatial[name] = train_spatial(model, scenes, mu3, sd3, aug)
        print(f"{name} trained ({time.time()-t0:.0f}s)", flush=True)

    out = []
    for f in FACTORS:
        img, frac, valid = load(test_tile, f)
        H, W = valid.shape
        inner = np.zeros_like(valid); inner[BORDER:H - BORDER, BORDER:W - BORDER] = True
        idx = np.flatnonzero((valid & inner).ravel())
        idx = np.sort(np.random.default_rng(1).choice(idx, min(EVAL_PX, len(idx)), replace=False))
        x = img.reshape(4, -1)[:, idx]                       # (4, n)
        y = frac.reshape(4, -1)[:, idx].T
        preds = {
            "FCLS+shade": fcls_shade(x[:, :, None], E)[:, :, 0].T,
            "RF": rf.predict(x.T),
            "MLP": mlp(torch.tensor((x.T - mu) / sd, dtype=torch.float32)).detach().numpy(),
        }
        for name, fn in spatial.items():
            preds[name] = fn(img).reshape(4, -1)[:, idx].T
        for name, p in preds.items():
            for row in metrics(p, y):
                out.append({"test_tile": test_tile, "method": name, "factor": f, **row})
        print(f"f={f} evaluated ({time.time()-t0:.0f}s)", flush=True)

    with open(RES / f"real_{test_tile}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0].keys()))
        w.writeheader(); w.writerows(out)
    print(f"wrote {len(out)} rows in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
