"""
L3 — transformer abundance regression (neighbourhood-attention transformer).

Every coarse pixel is a token (linear embedding of its 4-band spectrum).
Each transformer block lets a token attend to the 5x5 tokens around it
(circular, like the scenes); attention score = query·key + a learned bias per
relative offset and head. Two blocks -> 9x9 receptive field, the same view as
the L2 CNN, so L3 vs L2 compares attention with convolution on equal
information. Output: per-pixel softmax -> fractions >= 0 that sum to 1.

Training recipe identical to L2 (16x16 circular crops, batch 32, 3000 steps,
cosine LR). Same data, split, metrics, 3 training seeds.
Writes results/l3_scenes.csv.
"""
import csv
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

from run_l0 import RANGES, FACTORS, TRAIN_SEEDS, TEST_SEEDS, RES, load, to_px, metrics

WIN = 5
OFFSETS = [(dy, dx) for dy in range(-(WIN // 2), WIN // 2 + 1)
           for dx in range(-(WIN // 2), WIN // 2 + 1)]
TRAIN_RUNS = [0, 1, 2]


class NeighbourhoodAttention(torch.nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.h, self.dh = heads, d // heads
        self.qkv = torch.nn.Linear(d, 3 * d)
        self.proj = torch.nn.Linear(d, d)
        self.rel_bias = torch.nn.Parameter(torch.zeros(heads, len(OFFSETS)))

    def _neigh(self, t):
        """(B,H,W,h,dh) -> (B,h,dh,25,H*W): the 5x5 circular neighbours of every
        pixel, in OFFSETS order (unfold is row-major over the window: dy outer,
        dx inner), so neighbour j of (y, x) is pixel (y+dy_j, x+dx_j)."""
        B, H, W, h, dh = t.shape
        t = t.permute(0, 3, 4, 1, 2).reshape(B, h * dh, H, W)
        t = F.pad(t, (WIN // 2,) * 4, mode="circular")
        return F.unfold(t, WIN).view(B, h, dh, WIN * WIN, H * W)

    def _attn(self, x):
        B, H, W, d = x.shape
        q, k, v = self.qkv(x).reshape(B, H, W, 3, self.h, self.dh).unbind(3)
        q = q.permute(0, 3, 4, 1, 2).reshape(B, self.h, self.dh, 1, H * W)
        s = (q * self._neigh(k)).sum(2) / self.dh ** 0.5       # (B,h,25,HW)
        s = s + self.rel_bias[None, :, :, None]
        return s.softmax(2), v

    def forward(self, x):                               # x: (B, H, W, d)
        B, H, W, d = x.shape
        a, v = self._attn(x)
        o = (a.unsqueeze(2) * self._neigh(v)).sum(3)            # (B,h,dh,HW)
        o = o.reshape(B, d, H, W).permute(0, 2, 3, 1)
        return self.proj(o)

    def attention_map(self, x):
        """Mean attention over heads, (B,H,W,25) — for figures."""
        B, H, W, d = x.shape
        a, _ = self._attn(x)
        return a.mean(1).reshape(B, WIN * WIN, H, W).permute(0, 2, 3, 1)


class Block(torch.nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.n1, self.n2 = torch.nn.LayerNorm(d), torch.nn.LayerNorm(d)
        self.attn = NeighbourhoodAttention(d, heads)
        self.mlp = torch.nn.Sequential(torch.nn.Linear(d, 2 * d), torch.nn.GELU(),
                                       torch.nn.Linear(2 * d, d))

    def forward(self, x):
        x = x + self.attn(self.n1(x))
        return x + self.mlp(self.n2(x))


class NATransformer(torch.nn.Module):
    def __init__(self, b=4, k=4, d=48, heads=4, layers=2):
        super().__init__()
        self.embed = torch.nn.Linear(b, d)
        self.blocks = torch.nn.ModuleList([Block(d, heads) for _ in range(layers)])
        self.norm = torch.nn.LayerNorm(d)
        self.head = torch.nn.Linear(d, k)

    def forward(self, x):                               # x: (B, bands, H, W)
        h = self.embed(x.permute(0, 2, 3, 1))
        for blk in self.blocks:
            h = blk(h)
        return self.head(self.norm(h)).softmax(-1).permute(0, 3, 1, 2)


def train_transformer(seed, steps=3000, crop=16, batch=32):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    scenes = [load(r, f, s) for r in RANGES for f in FACTORS for s in TRAIN_SEEDS]
    allpx = np.concatenate([im.reshape(4, -1) for im, _ in scenes], 1)
    mu, sd = allpx.mean(1)[:, None, None], allpx.std(1)[:, None, None]
    scenes = [((im - mu) / sd, fr) for im, fr in scenes]
    model = NATransformer()
    opt = torch.optim.Adam(model.parameters(), 2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for step in range(steps):
        xs, ys = [], []
        for i in rng.integers(0, len(scenes), batch):
            im, fr = scenes[i]
            H = im.shape[1]
            y0, x0 = rng.integers(0, H, 2)
            rows = (np.arange(crop) + y0) % H
            cols = (np.arange(crop) + x0) % H
            xs.append(im[:, rows][:, :, cols]); ys.append(fr[:, rows][:, :, cols])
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
    """usage: python run_l3.py <threads> <train_seed>  -> results/l3_scenes_seed<k>.csv"""
    torch.set_num_threads(int(sys.argv[1]))
    run = int(sys.argv[2])
    t0 = time.time()
    out = []
    fn = train_transformer(run)
    torch.save({"state": fn.model.state_dict(), "mu": fn.mu, "sd": fn.sd},
               RES / f"l3_model_seed{run}.pt")
    print(f"L3 run {run} trained ({time.time()-t0:.0f}s)", flush=True)
    for r in RANGES:
        for f in FACTORS:
            for s in TEST_SEEDS:
                img, frac = load(r, f, s)
                _, y = to_px(img, frac)
                for row in metrics(fn(img), y):
                    out.append({"method": "L3 Transformer", "range": r, "factor": f,
                                "ratio": r / f, "seed": s, "train_seed": run, **row})
    with open(RES / f"l3_scenes_seed{run}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0].keys()))
        w.writeheader(); w.writerows(out)
    print(f"L3 run {run}: wrote {len(out)} rows in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
