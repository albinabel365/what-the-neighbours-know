"""
Capacity check: is L3's gain attention, or just more parameters?
CNN widened 32 -> 37 channels: 38,595 params vs L3's 38,652. Same recipe as L2.
usage: python run_capacity.py <threads> <train_seed> -> results/l2wide_scenes_seed<k>.csv
"""
import csv, sys, time
import torch
from run_l0 import RANGES, FACTORS, TEST_SEEDS, RES, load, to_px, metrics
from run_l1_l2 import train_fcn, FCN

WIDTH = 37

def main():
    torch.set_num_threads(int(sys.argv[1])); run = int(sys.argv[2])
    print("params", sum(p.numel() for p in FCN(h=WIDTH).parameters()), flush=True)
    t0 = time.time(); fn = train_fcn(run, width=WIDTH); out = []
    for r in RANGES:
        for f in FACTORS:
            for s in TEST_SEEDS:
                img, frac = load(r, f, s); _, y = to_px(img, frac)
                for row in metrics(fn(img), y):
                    out.append({"method": "L2 CNN-wide", "range": r, "factor": f, "ratio": r / f,
                                "seed": s, "train_seed": run, **row})
    with open(RES / f"l2wide_scenes_seed{run}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0].keys())); w.writeheader(); w.writerows(out)
    print(f"wrote {len(out)} rows in {time.time()-t0:.0f}s", flush=True)

if __name__ == "__main__":
    main()
