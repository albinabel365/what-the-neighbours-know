"""
Confounder checks for the L2 CNN gain.

A. Same-recipe control: CNN with 1x1 kernels (no spatial context, identical
   model size/training). CNN-3x3 minus CNN-1x1 isolates the value of context.
B. PSF-free world: regenerate every scene with psf_scale=0 (pure box average,
   all other settings identical, same seeds). Train MLP, CNN-1x1 and CNN-3x3 there.
   If the context gain shrinks a lot without blur, it was mostly de-blurring;
   if it holds, it comes from patch shape / texture.

One training seed per model (training-seed sd was <= 0.002 in L1/L2).
Writes results/confound_scenes.csv with a 'world' column (psf / nopsf).
"""
import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch

import run_l0
from run_l0 import RANGES, FACTORS, SEEDS, TEST_SEEDS, RES, load, to_px, metrics, training_set, train_mlp
from run_l1_l2 import train_fcn
from generator import SceneParams, generate_scene, save_scene

HERE = Path(__file__).parent


def make_nopsf(data_dir):
    data_dir.mkdir(exist_ok=True)
    for r in RANGES:
        for f in FACTORS:
            for s in SEEDS:
                p = data_dir / f"r{r}_f{f}_s{s}.npz"
                if not p.exists():
                    seed = int(1_000_000 * r + 1000 * f + s)   # same seeds as main data
                    save_scene(generate_scene(SceneParams(factor=f, range_fine=r, seed=seed,
                                                          psf_scale=0.0)), p)


def evaluate(out, world, name, fn):
    for r in RANGES:
        for f in FACTORS:
            for s in TEST_SEEDS:
                img, frac = load(r, f, s)
                _, y = to_px(img, frac)
                for row in metrics(fn(img), y):
                    out.append({"world": world, "method": name, "range": r, "factor": f,
                                "ratio": r / f, "seed": s, "train_seed": 0, **row})


def main():
    torch.set_num_threads(int(sys.argv[1]) if len(sys.argv) > 1 else 6)
    t0 = time.time()
    out = []

    # A. default (PSF) world: 1x1 control only (MLP, CNN-3x3 already exist)
    evaluate(out, "psf", "CNN-1x1", train_fcn(0, kernel=1))
    print(f"A: CNN-1x1 (psf) done ({time.time()-t0:.0f}s)", flush=True)

    # B. PSF-free world
    run_l0.DATA = HERE / "data_nopsf"      # load() reads this module global
    make_nopsf(run_l0.DATA)
    print(f"B: no-PSF data ready ({time.time()-t0:.0f}s)", flush=True)
    X, Y = training_set(np.random.default_rng(0))
    mlp = train_mlp(X, Y)
    evaluate(out, "nopsf", "MLP", lambda img: mlp(to_px(img, img)[0]))
    print(f"B: MLP done ({time.time()-t0:.0f}s)", flush=True)
    evaluate(out, "nopsf", "CNN-1x1", train_fcn(0, kernel=1))
    print(f"B: CNN-1x1 done ({time.time()-t0:.0f}s)", flush=True)
    evaluate(out, "nopsf", "L2 CNN", train_fcn(0, kernel=3))
    print(f"B: CNN-3x3 done ({time.time()-t0:.0f}s)", flush=True)

    with open(RES / "confound_scenes.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0].keys()))
        w.writeheader(); w.writerows(out)
    print(f"wrote {len(out)} rows in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
