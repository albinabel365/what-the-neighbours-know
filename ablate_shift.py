"""
Which part of the shift breaks the models? Apply each shift component alone,
evaluate FCLS+shade and the 3 saved L3 transformers. Also a trivial reference:
always predict the training-set mean fractions.
-> results/shift_ablation.txt
"""
import sys
from pathlib import Path

import numpy as np
import torch

from run_l0 import RANGES, FACTORS, TEST_SEEDS, RES, to_px, metrics, load, TRAIN_SEEDS
from run_shift import shifted_endmembers, load_l3
from generator import SceneParams, generate_scene, ENDMEMBERS
from baselines import fcls_shade

torch.set_num_threads(int(sys.argv[1]) if len(sys.argv) > 1 else 4)
E_shift = shifted_endmembers()[0].tolist()
COMPONENTS = {
    "none (new seeds only)": {},
    "endmembers only": dict(endmembers=E_shift),
    "illumination 0.12 only": dict(illum_sd=0.12),
    "PSF 0.7 only": dict(psf_scale=0.7),
    "SNR 50 only": dict(snr=50.0),
    "patch sizes only": dict(class_range_mult=(0.8, 1.5, 1.0, 1.5)),
    "all (as in shift test)": dict(endmembers=E_shift, illum_sd=0.12, psf_scale=0.7, snr=50.0,
                                   class_range_mult=(0.8, 1.5, 1.0, 1.5)),
}
l3 = [load_l3(k) for k in (0, 1, 2)]
# training-set mean fractions (trivial predictor)
mean_frac = np.mean([load(r, f, s)[1].reshape(4, -1).mean(1)
                     for r in RANGES for f in FACTORS for s in TRAIN_SEEDS], 0)


def headline(pred, y):
    rows = metrics(pred, y)
    return np.mean([r["rmse_mixed"] for r in rows if r["class"] in ("tree", "grass")])


lines = ["tree+grass RMSE on mixed pixels, mean over 16 cells x 3 scenes",
         f"{'component':26s} {'trivial':>8s} {'FCLS+sh':>8s} {'L3':>8s}   L3 by ratio (0.25 .. 16)"]
for name, kw in COMPONENTS.items():
    res = {"trivial": [], "FCLS": [], "L3": []}
    by_ratio = {}
    for r in RANGES:
        for f in FACTORS:
            for s in TEST_SEEDS:
                seed = int(9_000_000 + 10_000 * r + 100 * f + s)
                sc = generate_scene(SceneParams(factor=f, range_fine=r, seed=seed, **kw))
                img, frac = sc["image"], sc["fractions"]
                _, y = to_px(img, frac)
                res["trivial"].append(headline(np.tile(mean_frac, (len(y), 1)), y))
                res["FCLS"].append(headline(to_px(fcls_shade(img, ENDMEMBERS), img)[0], y))
                v = np.mean([headline(m(img), y) for m in l3])
                res["L3"].append(v)
                by_ratio.setdefault(r / f, []).append(v)
    br = " ".join(f"{np.mean(by_ratio[k]):.3f}" for k in sorted(by_ratio))
    lines.append(f"{name:26s} {np.mean(res['trivial']):8.3f} {np.mean(res['FCLS']):8.3f} {np.mean(res['L3']):8.3f}   {br}")
    print(lines[-1], flush=True)
(RES / "shift_ablation.txt").write_text("\n".join(lines), encoding="utf-8")
