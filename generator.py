"""
Synthetic mixed-pixel generator.

Pipeline (one scene):
  1. Fine-resolution categorical landscape from thresholded Gaussian random
     fields (one field per class, argmax). Each class has its own correlation
     range, so classes differ in patch size -- a spatial cue a model may learn.
  2. Fine-resolution reflectance: class endmember spectrum x smooth illumination
     field x per-pixel per-band jitter (endmember variability). Optional extra
     canopy-shadow texture for the "tree" class.
  3. Sensor: Gaussian point-spread function on the fine image, sampled at
     coarse pixel centres (factor f). psf_scale=0 gives a pure box average.
  4. Optional bilinear (nonlinear) mixing term at coarse level.
  5. Additive Gaussian sensor noise at a given SNR.
  6. Ground truth: area fraction of each class inside each coarse pixel
     footprint (block mean of the one-hot fine map). Sums to 1 exactly.

Key experimental axis: ratio  range / f  (feature scale over pixel size).

Spectra are illustrative 4-band (Blue, Green, Red, NIR) surface reflectances,
rounded generic values chosen so that "tree" and "grass" are spectrally close
(the hard pair). They are not measurements of any specific sensor or site.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field, asdict
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter, uniform_filter

BANDS = ["blue", "green", "red", "nir"]
CLASSES = ["tree", "grass", "soil", "water"]

# Illustrative mean endmember reflectances, rows = classes, cols = bands.
ENDMEMBERS = np.array([
    [0.030, 0.060, 0.040, 0.40],   # tree   (darker visible, high NIR)
    [0.040, 0.080, 0.055, 0.35],   # grass  (close to tree -> hard pair)
    [0.100, 0.140, 0.180, 0.25],   # soil
    [0.060, 0.050, 0.030, 0.01],   # water
], dtype=np.float64)

# Gaussian-filtered white noise with filter sd s has a Gaussian covariance with
# sd sqrt(2)*s; its practical range (95% of sill) is about sqrt(3)*sqrt(2)*s.
_RANGE_PER_SIGMA = np.sqrt(6.0)


@dataclass
class SceneParams:
    n_fine: int = 512                 # fine grid side, in fine pixels
    factor: int = 8                   # coarse pixel = factor x factor fine pixels
    range_fine: float = 32.0          # base correlation range, fine pixels
    class_range_mult: tuple = (0.5, 1.5, 1.0, 2.0)  # tree small clumps, water large
    class_bias: tuple = (0.0, 0.0, 0.0, 0.0)        # shifts class proportions
    illum_sd: float = 0.08            # smooth multiplicative brightness variation
    illum_range_fine: float = 64.0
    jitter_sd: float = 0.05           # per-pixel per-band relative variability
    tree_shadow_sd: float = 0.15      # extra canopy texture for tree pixels
    psf_scale: float = 0.5            # Gaussian PSF sd = psf_scale * factor; 0 = box
    bilinear_gamma: float = 0.0       # strength of bilinear mixing term
    snr: float = 100.0                # mean signal / noise sd, per band
    seed: int = 0
    endmembers: list = field(default_factory=lambda: ENDMEMBERS.tolist())


def _grf(rng, n, range_px):
    """Unit-variance periodic Gaussian random field with given practical range."""
    sigma = max(range_px / _RANGE_PER_SIGMA, 1e-6)
    z = gaussian_filter(rng.standard_normal((n, n)), sigma, mode="wrap")
    return (z - z.mean()) / (z.std() + 1e-12)


def _block_mean(a, f):
    """Mean over non-overlapping f x f blocks of the last two axes."""
    *lead, h, w = a.shape
    return a.reshape(*lead, h // f, f, w // f, f).mean(axis=(-3, -1))


def generate_scene(p: SceneParams) -> dict:
    assert p.n_fine % p.factor == 0, "n_fine must be divisible by factor"
    rng = np.random.default_rng(p.seed)
    E = np.asarray(p.endmembers, dtype=np.float64)
    k, b = E.shape
    n, f = p.n_fine, p.factor

    # 1. categorical landscape
    fields = np.stack([
        _grf(rng, n, p.range_fine * m) + bias
        for m, bias in zip(p.class_range_mult, p.class_bias)
    ])
    labels = fields.argmax(axis=0).astype(np.int8)          # (n, n)
    onehot = (labels[None] == np.arange(k)[:, None, None]).astype(np.float32)

    # 2. fine reflectance with endmember variability
    refl = np.einsum("khw,kb->bhw", onehot, E)             # (b, n, n)
    illum = 1.0 + p.illum_sd * _grf(rng, n, p.illum_range_fine)
    jitter = 1.0 + p.jitter_sd * rng.standard_normal((b, n, n))
    shadow = 1.0 + p.tree_shadow_sd * rng.standard_normal((n, n)) * onehot[0]
    refl = refl * illum[None] * jitter * shadow[None]
    refl = np.clip(refl, 0.0, None)

    # 3. sensor PSF + sampling at coarse pixel centres
    if p.psf_scale > 0:
        blurred = np.stack([
            gaussian_filter(uniform_filter(refl[i], size=f, mode="wrap"),
                            p.psf_scale * f, mode="wrap")
            for i in range(b)
        ])
        # uniform_filter (size f) centres each window on a pixel; sample at the
        # fine pixel nearest each coarse cell centre.
        c = f // 2
        coarse = blurred[:, c::f, c::f]
    else:
        coarse = _block_mean(refl, f)

    # 6. ground-truth area fractions
    frac = _block_mean(onehot, f)                            # (k, H, W)

    # 4. optional bilinear mixing
    if p.bilinear_gamma > 0:
        extra = np.zeros_like(coarse)
        for i in range(k):
            for j in range(i + 1, k):
                extra += (frac[i] * frac[j])[None] * (E[i] * E[j])[:, None, None]
        coarse = coarse + p.bilinear_gamma * extra

    # 5. sensor noise
    noise_sd = coarse.mean(axis=(1, 2), keepdims=True) / p.snr
    coarse = coarse + noise_sd * rng.standard_normal(coarse.shape)

    return {
        "labels_fine": labels,
        "refl_fine": refl.astype(np.float32),
        "image": coarse.astype(np.float32),        # (bands, H, W)
        "fractions": frac.astype(np.float32),      # (classes, H, W)
        "params": asdict(p),
    }


def save_scene(scene: dict, path: Path, keep_fine: bool = False):
    arrays = {"image": scene["image"], "fractions": scene["fractions"],
              "labels_fine": scene["labels_fine"]}
    if keep_fine:
        arrays["refl_fine"] = scene["refl_fine"]
    np.savez_compressed(path, params=json.dumps(scene["params"]), **arrays)


def main():
    ap = argparse.ArgumentParser(description="Generate a grid of mixed-pixel scenes.")
    ap.add_argument("--out", default="data")
    ap.add_argument("--n-fine", type=int, default=512)
    ap.add_argument("--ranges", type=float, nargs="+", default=[8, 16, 32, 64])
    ap.add_argument("--factors", type=int, nargs="+", default=[4, 8, 16, 32])
    ap.add_argument("--seeds", type=int, default=8, help="independent scenes per cell")
    ap.add_argument("--bilinear", type=float, default=0.0)
    ap.add_argument("--psf-scale", type=float, default=0.5)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for r in args.ranges:
        for f in args.factors:
            for s in range(args.seeds):
                # seed encodes the cell so every scene is distinct & reproducible
                seed = int(1_000_000 * r + 1000 * f + s)
                p = SceneParams(n_fine=args.n_fine, factor=f, range_fine=r,
                                psf_scale=args.psf_scale,
                                bilinear_gamma=args.bilinear, seed=seed)
                save_scene(generate_scene(p), out / f"r{int(r)}_f{f}_s{s}.npz")
    print(f"wrote {len(args.ranges)*len(args.factors)*args.seeds} scenes to {out}")


if __name__ == "__main__":
    main()
