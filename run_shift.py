"""
Robustness: re-test models, unchanged, on scenes from a SHIFTED generator
(pre-registered in Amendment 2).

Shift (all at once):
  endmembers  x per-band sensor gain U(0.88, 1.12) shared by all classes,
              x per-class-per-band jitter U(0.95, 1.05)       (fixed rng 2026;
              tree and grass share one jitter row to keep their gap similar)
  illumination sd 0.08 -> 0.12, PSF scale 0.5 -> 0.7, SNR 100 -> 50
  class patch-size multipliers (0.5, 1.5, 1.0, 2.0) -> (0.8, 1.5, 1.0, 1.5)

Models: FCLS+shade (still given the ORIGINAL endmembers), RF, MLP, L1 RF+neigh,
L2 CNN (seed 0, retrained exactly as before), L3 Transformer (saved seeds 0-2).
In-distribution reference = the same seed-0 models on the original test scenes.

usage: python run_shift.py <threads>  -> results/shift_scenes.csv
"""
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.ensemble import RandomForestRegressor

import run_l0
from run_l0 import RANGES, FACTORS, TEST_SEEDS, RES, to_px, metrics, training_set, train_mlp, load
from run_l1_l2 import neigh_features, l1_training_set, train_fcn
from run_l3 import NATransformer
from generator import SceneParams, generate_scene, save_scene, ENDMEMBERS
from baselines import fcls_shade

HERE = Path(__file__).parent
SHIFT_DIR = HERE / "data_shift"


def shifted_endmembers():
    rng = np.random.default_rng(2026)
    gain = rng.uniform(0.88, 1.12, ENDMEMBERS.shape[1])
    jitter = rng.uniform(0.95, 1.05, ENDMEMBERS.shape)
    # tree and grass share one jitter row so their spectral gap stays similar
    # (pre-registered: "tree/grass gap kept similar"); without this the gap
    # shrank 41 %, which would test a harder problem, not robustness.
    jitter[1] = jitter[0]
    return ENDMEMBERS * gain[None, :] * jitter, gain, jitter


def make_shift_data():
    E, gain, jitter = shifted_endmembers()
    SHIFT_DIR.mkdir(exist_ok=True)
    (SHIFT_DIR / "shift.json").write_text(json.dumps(
        {"endmembers": E.tolist(), "band_gain": gain.tolist(), "class_jitter": jitter.tolist(),
         "illum_sd": 0.12, "psf_scale": 0.7, "snr": 50.0,
         "class_range_mult": [0.8, 1.5, 1.0, 1.5]}, indent=2))
    for r in RANGES:
        for f in FACTORS:
            for s in TEST_SEEDS:
                p = SHIFT_DIR / f"r{r}_f{f}_s{s}.npz"
                if not p.exists():
                    seed = int(7_000_000 + 10_000 * r + 100 * f + s)   # unseen seeds
                    save_scene(generate_scene(SceneParams(
                        factor=f, range_fine=r, seed=seed, endmembers=E.tolist(),
                        illum_sd=0.12, psf_scale=0.7, snr=50.0,
                        class_range_mult=(0.8, 1.5, 1.0, 1.5))), p)


def load_l3(seed):
    ck = torch.load(RES / f"l3_model_seed{seed}.pt", weights_only=False)
    m = NATransformer(); m.load_state_dict(ck["state"]); m.eval()
    mu, sd = ck["mu"], ck["sd"]

    def predict(img):
        with torch.no_grad():
            p = m(torch.tensor(((img - mu) / sd)[None], dtype=torch.float32))[0].numpy()
        return p.reshape(p.shape[0], -1).T
    return predict


def main():
    torch.set_num_threads(int(sys.argv[1]) if len(sys.argv) > 1 else 6)
    t0 = time.time()
    make_shift_data()
    print(f"shift data ready ({time.time()-t0:.0f}s)", flush=True)

    # --- train seed-0 models on ORIGINAL data (run_l0.DATA is the original folder)
    X, Y = training_set(np.random.default_rng(0))
    rf = RandomForestRegressor(n_estimators=200, min_samples_leaf=5, n_jobs=-1, random_state=0).fit(X, Y)
    mlp = train_mlp(X, Y)
    X1, Y1 = l1_training_set(np.random.default_rng(0))
    rf1 = RandomForestRegressor(n_estimators=100, min_samples_leaf=5, n_jobs=-1, random_state=0).fit(X1, Y1)
    cnn = train_fcn(0)
    print(f"models trained ({time.time()-t0:.0f}s)", flush=True)

    methods = [("FCLS+shade", 0, lambda img: to_px(fcls_shade(img, ENDMEMBERS), img)[0]),
               ("RF", 0, lambda img: rf.predict(to_px(img, img)[0])),
               ("MLP", 0, lambda img: mlp(to_px(img, img)[0])),
               ("L1 RF+neigh", 0, lambda img: rf1.predict(neigh_features(img))),
               ("L2 CNN", 0, cnn)]
    methods += [("L3 Transformer", k, load_l3(k)) for k in (0, 1, 2)]

    out = []
    for world, folder in [("original", run_l0.DATA), ("shift", SHIFT_DIR)]:
        for r in RANGES:
            for f in FACTORS:
                for s in TEST_SEEDS:
                    z = np.load(folder / f"r{r}_f{f}_s{s}.npz")
                    img, frac = z["image"], z["fractions"]
                    _, y = to_px(img, frac)
                    for name, k, fn in methods:
                        for row in metrics(fn(img), y):
                            out.append({"world": world, "method": name, "range": r, "factor": f,
                                        "ratio": r / f, "seed": s, "train_seed": k, **row})
        print(f"{world} evaluated ({time.time()-t0:.0f}s)", flush=True)

    with open(RES / "shift_scenes.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0].keys()))
        w.writeheader(); w.writerows(out)
    print(f"wrote {len(out)} rows in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
