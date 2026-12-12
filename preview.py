"""
Preview figures + sanity checks for the mixed-pixel generator.

  fig1_scales.png    one landscape seen at four pixel sizes
  fig2_fractions.png ground-truth class fractions at one pixel size
  fig3_mixing.png    share of mixed pixels across range x pixel-size grid
  sanity.json        FCLS check: idealised linear world vs realistic world
"""
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, LinearSegmentedColormap
from matplotlib.patches import Patch

from generator import SceneParams, generate_scene, CLASSES, ENDMEMBERS
from baselines import fcls, rmse_per_class

OUT = Path(__file__).parent / "preview"
OUT.mkdir(exist_ok=True)

# validated categorical palette (tree, grass, soil, water)
CLASS_COLORS = ["#008a17", "#f2a600", "#ee7fac", "#257de0"]
CLASS_CMAP = ListedColormap(CLASS_COLORS)
SEQ = LinearSegmentedColormap.from_list(
    "seq", ["#f7fbff", "#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#0f4a96", "#0e3d7e"])
TEXT, TEXT2 = "#1f1f1f", "#6b6b6b"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": "#c8c8c8", "axes.labelcolor": TEXT2,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.titlecolor": TEXT,
    "axes.titlesize": 10, "figure.dpi": 130,
})


def false_color(img):
    """NIR-R-G composite, per-band 2-98% stretch shared across scales."""
    rgb = np.stack([img[3], img[2], img[1]], -1)
    return rgb


def stretch(rgbs):
    allv = np.concatenate([r.reshape(-1, 3) for r in rgbs])
    lo, hi = np.percentile(allv, 2, 0), np.percentile(allv, 98, 0)
    return [np.clip((r - lo) / (hi - lo), 0, 1) for r in rgbs]


def legend_handles():
    return [Patch(facecolor=c, edgecolor="white", label=n) for c, n in zip(CLASS_COLORS, CLASSES)]


def main():
    # ---------------------------------------------------------------- figure 1
    base = SceneParams(n_fine=512, range_fine=32, seed=7)
    factors = [4, 8, 16, 32]
    scenes = {f: generate_scene(replace(base, factor=f)) for f in factors}
    fine = scenes[4]

    fig, axes = plt.subplots(1, 6, figsize=(15, 3.0))
    axes[0].imshow(fine["labels_fine"], cmap=CLASS_CMAP, vmin=-0.5, vmax=3.5, interpolation="nearest")
    axes[0].set_title("Ground truth (fine)")
    fine_rgb = false_color(fine["refl_fine"])
    imgs = stretch([fine_rgb] + [false_color(scenes[f]["image"]) for f in factors])
    axes[1].imshow(imgs[0], interpolation="nearest")
    axes[1].set_title("Fine image (NIR-R-G)")
    for ax, f, im in zip(axes[2:], factors, imgs[1:]):
        ax.imshow(im, interpolation="nearest")
        ax.set_title(f"Pixel = {f}×{f} fine  ({im.shape[0]}²)")
    for ax in axes:
        ax.set_xticks([]); ax.set_yticks([])
    fig.legend(handles=legend_handles(), loc="lower center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, -0.04))
    fig.suptitle("One landscape, four pixel sizes  (synthetic; base range = 32 fine px)",
                 color=TEXT, y=1.02)
    fig.savefig(OUT / "fig1_scales.png", bbox_inches="tight")
    plt.close(fig)

    # ---------------------------------------------------------------- figure 2
    s8 = scenes[8]
    fig, axes = plt.subplots(1, 5, figsize=(14, 3.0),
                             gridspec_kw={"width_ratios": [1, 1, 1, 1, 0.05]})
    for k, ax in enumerate(axes[:4]):
        m = ax.imshow(s8["fractions"][k], cmap=SEQ, vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(f"{CLASSES[k]} fraction")
        ax.set_xticks([]); ax.set_yticks([])
    fig.colorbar(m, cax=axes[4], label="area fraction")
    fig.suptitle("Ground-truth fractions the model must recover  (pixel = 8×8 fine; synthetic)",
                 color=TEXT, y=1.03)
    fig.savefig(OUT / "fig2_fractions.png", bbox_inches="tight")
    plt.close(fig)

    # ---------------------------------------------------------------- figure 3
    ranges = [8, 16, 32, 64]
    grid = np.zeros((len(ranges), len(factors)))
    for i, r in enumerate(ranges):
        for j, f in enumerate(factors):
            vals = []
            for s in range(3):
                fr = generate_scene(SceneParams(range_fine=r, factor=f, seed=100 * i + s))["fractions"]
                vals.append((fr.max(0) < 0.95).mean())
            grid[i, j] = np.mean(vals)

    fig, ax = plt.subplots(figsize=(5.2, 4.0))
    m = ax.imshow(grid, cmap=SEQ, vmin=0, vmax=1)
    for i in range(len(ranges)):
        for j in range(len(factors)):
            ax.text(j, i, f"{grid[i, j]:.0%}", ha="center", va="center",
                    color="white" if grid[i, j] > 0.55 else TEXT, fontsize=9)
    ax.set_xticks(range(len(factors)), [f"{f}×{f}" for f in factors])
    ax.set_yticks(range(len(ranges)), ranges)
    ax.set_xlabel("coarse pixel size (fine px)")
    ax.set_ylabel("base correlation range (fine px)")
    ax.set_title("Share of mixed pixels (max fraction < 95%)\nmean of 3 synthetic scenes per cell")
    fig.colorbar(m, ax=ax, fraction=0.046)
    fig.savefig(OUT / "fig3_mixing.png", bbox_inches="tight")
    plt.close(fig)


    # ---------------------------------------------------------------- sanity: FCLS
    worlds = {
        "idealised (box, no variability, no noise)": dict(
            psf_scale=0.0, illum_sd=0.0, jitter_sd=0.0, tree_shadow_sd=0.0, snr=1e9),
        "realistic default (PSF, variability, SNR 100)": dict(),
        "realistic + bilinear 0.5": dict(bilinear_gamma=0.5),
    }
    sanity = {}
    for name, kw in worlds.items():
        sc = generate_scene(replace(SceneParams(range_fine=32, factor=8, seed=11), **kw))
        sanity[name] = rmse_per_class(fcls(sc["image"], ENDMEMBERS), sc["fractions"])
    (OUT / "sanity.json").write_text(json.dumps(sanity, indent=2))
    for name, d in sanity.items():
        print(f"{name:48s}", "  ".join(f"{c}={v:.3f}" for c, v in d.items()))
    print("mixed-pixel share grid (rows=range 8..64, cols=factor 4..32):")
    print(np.round(grid, 2))


if __name__ == "__main__":
    main()
