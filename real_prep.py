"""
Real-data prep (Chesapeake Land Cover, LILA; NAIP 1 m R,G,B,NIR + 1 m labels).

Standalone (no local imports) so it can run with `python -I`, since it reads
downloaded files. For each tile and pixel factor f, writes data_real/<tile>_f<f>.npz:
  image     (4, H, W) float32  bands reordered to B,G,R,NIR (as in the synthetic study),
                               DN/255, box-averaged + Gaussian PSF (sd 0.5 f), sampled at
                               coarse-pixel centres (same sensor model as generator.py)
  fractions (4, H, W) float32  tree, grass(low veg), soil(barren+impervious), water
  valid     (H, W) bool        False where the footprint touches no-data (15) or other codes

Label codes (LILA page): 1 water, 2 tree canopy/forest, 3 low vegetation/field,
4 barren, 5 impervious (other), 6 impervious (road), 15 no data.
usage: python -I real_prep.py <tile_dir> <out_dir>
"""
import sys
from pathlib import Path

import numpy as np
import tifffile
from scipy.ndimage import gaussian_filter, uniform_filter

FACTORS = [4, 8, 16, 32]
CLASS_MAP = {2: 0, 3: 1, 4: 2, 5: 2, 6: 2, 1: 3}   # -> tree, grass, soil, water
PSF_SCALE = 0.5


def block_mean(a, f):
    *lead, h, w = a.shape
    return a.reshape(*lead, h // f, f, w // f, f).mean(axis=(-3, -1))


def main(tile_dir, out_dir):
    tile_dir, out_dir = Path(tile_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for lc_path in sorted(tile_dir.glob("*_lc.tif")):
        tile = lc_path.name[:-len("_lc.tif")]
        naip = tifffile.imread(tile_dir / f"{tile}_naip-new.tif")
        lc = tifffile.imread(lc_path)
        H, W = (min(naip.shape[0], lc.shape[0]) // 32) * 32, (min(naip.shape[1], lc.shape[1]) // 32) * 32
        naip, lc = naip[:H, :W], lc[:H, :W]
        refl = naip[..., [2, 1, 0, 3]].transpose(2, 0, 1).astype(np.float32) / 255.0   # B,G,R,NIR
        onehot = np.zeros((4, H, W), np.float32)
        for code, k in CLASS_MAP.items():
            onehot[k][lc == code] = 1.0
        known = onehot.sum(0)                                                         # 0 where 15/other
        for f in FACTORS:
            blurred = np.stack([gaussian_filter(uniform_filter(b, size=f, mode="reflect"),
                                                PSF_SCALE * f, mode="reflect") for b in refl])
            image = blurred[:, f // 2::f, f // 2::f]
            frac = block_mean(onehot, f)
            valid = block_mean(known, f) > 0.999
            np.savez_compressed(out_dir / f"{tile}_f{f}.npz", image=image.astype(np.float32),
                                fractions=frac.astype(np.float32), valid=valid)
            print(f"{tile} f={f}: {image.shape[1:]}  valid {valid.mean():.1%}  "
                  f"mixed {(frac.max(0)[valid] < 0.95).mean():.1%}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
