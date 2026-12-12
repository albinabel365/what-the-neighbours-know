"""
Build every figure and table image used in the article, from the result CSVs.
-> article_figures/*.png
"""
import glob
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch, Rectangle, Patch

HERE = Path(__file__).parent
RES, OUT = HERE / "results", HERE / "article_figures"
OUT.mkdir(exist_ok=True)
TEXT, TEXT2, GRID, SURF = "#1f1f1f", "#6b6b6b", "#e6e6e6", "#ffffff"
ACCENT_BG = "#eaf3fd"
CLASS_COLORS = ["#008a17", "#f2a600", "#ee7fac", "#257de0"]   # tree, grass, soil, water (validated)
SEQ = LinearSegmentedColormap.from_list(
    "seq", ["#f7fbff", "#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#0f4a96", "#0e3d7e"])
plt.rcParams.update({"font.size": 10, "font.family": "DejaVu Sans", "axes.edgecolor": "#c8c8c8",
                     "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2})
RATIOS = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0]


# ------------------------------------------------------------------ helpers
def save(fig, name):
    fig.savefig(OUT / name, dpi=170, bbox_inches="tight", facecolor=SURF)
    plt.close(fig)
    print("wrote", name)


def table_png(name, title, header, rows, note=None, highlight=None, col_widths=None):
    """Clean table image. highlight: set of (row, col) to bold-and-tint."""
    highlight = highlight or set()
    n_rows, n_cols = len(rows), len(header)
    widths = col_widths or [1.0] * n_cols
    total_w = sum(widths)
    fig_w = max(6.0, 1.25 * total_w)
    fig_h = 0.42 * (n_rows + 1) + (0.55 if title else 0) + (0.45 if note else 0)
    fig = plt.figure(figsize=(fig_w, fig_h))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_axis_off()
    top = 1 - (0.55 / fig_h if title else 0.02)
    row_h = 0.42 / fig_h
    if title:
        ax.text(0.01, 1 - 0.18 / fig_h, title, ha="left", va="top", fontsize=11.5,
                fontweight="bold", color=TEXT, transform=ax.transAxes)
    xs = np.cumsum([0] + widths)[:-1] / total_w
    ws = np.array(widths) / total_w
    # header
    y = top - row_h
    ax.add_patch(Rectangle((0, y), 1, row_h, color="#f2f2f2", transform=ax.transAxes, lw=0))
    for j, h in enumerate(header):
        ax.text(xs[j] + (0.012 if j == 0 else ws[j] / 2), y + row_h / 2, h, ha="left" if j == 0 else "center",
                va="center", fontsize=9.5, fontweight="bold", color=TEXT, transform=ax.transAxes)
    for i, row in enumerate(rows):
        y = top - row_h * (i + 2)
        ax.plot([0, 1], [y + row_h, y + row_h], color=GRID, lw=0.8, transform=ax.transAxes)
        for j, v in enumerate(row):
            hl = (i, j) in highlight
            if hl:
                ax.add_patch(Rectangle((xs[j], y), ws[j], row_h, color=ACCENT_BG,
                                       transform=ax.transAxes, lw=0))
            ax.text(xs[j] + (0.012 if j == 0 else ws[j] / 2), y + row_h / 2, str(v),
                    ha="left" if j == 0 else "center", va="center", fontsize=9.5,
                    fontweight="bold" if hl else "normal", color=TEXT, transform=ax.transAxes)
    ax.plot([0, 1], [y, y], color="#c8c8c8", lw=1, transform=ax.transAxes)
    if note:
        ax.text(0.01, y - 0.1 / fig_h, note, ha="left", va="top", fontsize=8.5, color=TEXT2,
                transform=ax.transAxes, wrap=True)
    save(fig, name)


def headline(df, keys):
    h = df[df["class"].isin(["tree", "grass"])]
    cols = [c for c in ["train_seed"] if c in h]
    g = h.groupby(keys + ["seed"] + cols)["rmse_mixed"].mean()
    if cols:
        g = g.groupby(keys + ["seed"]).mean()
    return g.groupby(keys).mean()


def f3(x):
    return f"{x:.3f}"


def pct(x):
    if abs(x) < 0.005:
        return "0%"
    return f"{x:+.0%}".replace("-", "−")


# ------------------------------------------------------------------ data
l0 = pd.read_csv(RES / "l0_scenes.csv").assign(train_seed=0)
l12 = pd.read_csv(RES / "l12_scenes.csv")
l3 = pd.concat([pd.read_csv(p) for p in sorted(glob.glob(str(RES / "l3_scenes_seed*.csv")))])
wide = pd.concat([pd.read_csv(p) for p in sorted(glob.glob(str(RES / "l2wide_scenes_seed*.csv")))])
l4 = pd.concat([pd.read_csv(p) for p in sorted(glob.glob(str(RES / "l4_*_scenes_seed0.csv")))])
ladder = pd.concat([l0, l12, l3, wide, l4])
H = headline(ladder, ["method", "ratio"]).unstack("method")
H_seed0 = headline(pd.concat([l3[l3.train_seed == 0], l4]), ["method", "ratio"]).unstack("method")

# ------------------------------------------------------------------ copies of existing figures
for src, dst in [("preview/fig1_scales.png", "fig01_one_landscape_four_pixel_sizes.png"),
                 ("preview/fig3_mixing.png", "fig03_share_of_mixed_pixels.png"),
                 ("results/shift_headline.png", "fig10_shift_collapse.png"),
                 ("results/real_headline.png", "fig13_real_data.png")]:
    shutil.copy(HERE / src, OUT / dst); print("copied", dst)

# ------------------------------------------------------------------ fig00: what is a mixed pixel
from generator import SceneParams, generate_scene, CLASSES
sc = generate_scene(SceneParams(n_fine=128, factor=16, range_fine=24, seed=21))
lab, frac = sc["labels_fine"], sc["fractions"]
fig = plt.figure(figsize=(10.5, 3.9))
ax = fig.add_axes([0.02, 0.08, 0.42, 0.84])
ax.imshow(lab, cmap=ListedColormap(CLASS_COLORS), vmin=-0.5, vmax=3.5, interpolation="nearest")
for k in range(0, 129, 16):
    ax.axhline(k - 0.5, color="white", lw=1.2); ax.axvline(k - 0.5, color="white", lw=1.2)
fr = frac.reshape(4, -1)
mixedness = 1 - fr.max(0)
i = int(np.argmax(np.where(fr[:2].min(0) > 0.15, mixedness, 0)))
py, px = divmod(i, frac.shape[2])
ax.add_patch(Rectangle((px * 16 - 0.5, py * 16 - 0.5), 16, 16, fill=False, ec=TEXT, lw=3))
ax.set_xticks([]); ax.set_yticks([])
ax.set_title("The ground, in fine detail, with the sensor's pixel grid", color=TEXT, fontsize=10)
ax2 = fig.add_axes([0.47, 0.18, 0.2, 0.64])
true_rgb = np.clip(sc["image"][[2, 1, 0], py, px] / 0.16, 0, 1)        # R,G,B reflectance, gentle stretch
ax2.imshow(true_rgb.reshape(1, 1, 3))
ax2.set_xticks([]); ax2.set_yticks([])
ax2.set_title("What the sensor records:\none colour for the whole square\n(approx. true colour)", color=TEXT, fontsize=10)
ax3 = fig.add_axes([0.72, 0.12, 0.26, 0.76])
vals = frac[:, py, px]
keep = vals > 0.005
ax3.pie(vals[keep], colors=np.array(CLASS_COLORS)[keep], startangle=90,
        wedgeprops=dict(edgecolor="white", linewidth=2),
        labels=[f"{CLASSES[k]} {vals[k]:.0%}" for k in range(4) if keep[k]],
        textprops=dict(color=TEXT, fontsize=10))
ax3.set_title("What we want back: how much of each", color=TEXT, fontsize=10)
fig.legend(handles=[Patch(facecolor=c, label=n) for c, n in zip(CLASS_COLORS, CLASSES)],
           loc="lower left", ncol=4, frameon=False, bbox_to_anchor=(0.03, -0.04))
save(fig, "fig00_what_is_a_mixed_pixel.png")


# ------------------------------------------------------------------ fig02: generator pipeline
def box(ax, x, y, w, h, title, body, color):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.03",
                                fc=color, ec="#c8c8c8", lw=1))
    ax.text(x + w / 2, y + h - 0.07, title, ha="center", va="top", fontsize=10.5, fontweight="bold", color=TEXT)
    ax.text(x + w / 2, y + h - 0.2, body, ha="center", va="top", fontsize=8.8, color=TEXT, linespacing=1.35)


def arrow(ax, x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color=TEXT2, lw=1.6))


fig, ax = plt.subplots(figsize=(12, 3.3)); ax.set_xlim(0, 5.2); ax.set_ylim(0, 1); ax.axis("off")
steps = [("1. Landscape", "four classes from random\nfields; tree in small\nclumps, water in big\nbodies", "#eef7ee"),
         ("2. Colours", "4 bands (B, G, R, NIR);\ntree and grass nearly\nidentical; sunlight and\nshadow vary", "#fdf6e3"),
         ("3. Sensor", "blur (point-spread\nfunction), then one\nvalue per big pixel,\nplus noise", "#eaf3fd"),
         ("4. Answer key", "exact share of each\nclass inside every\nbig pixel (sums to 1)", "#fbeef4")]
for k, (t, b, c) in enumerate(steps):
    box(ax, 0.1 + k * 1.3, 0.2, 1.05, 0.66, t, b, c)
    if k < 3:
        arrow(ax, 1.17 + k * 1.3, 0.53, 1.38 + k * 1.3, 0.53)
ax.text(2.6, 0.02, "Key dial: feature size ÷ pixel size (r/f).  Small = everything blended.  Large = mostly pure pixels.",
        ha="center", va="bottom", fontsize=9.5, color=TEXT2)
save(fig, "fig02_how_the_fake_world_is_made.png")

# ------------------------------------------------------------------ fig04: the ladder
fig, ax = plt.subplots(figsize=(8.6, 4.6)); ax.set_xlim(0, 10); ax.set_ylim(0, 6.3); ax.axis("off")
rungs = [("L0", "Spectrum only", "FCLS + shade (physics), random forest, small neural net. Each pixel alone."),
         ("L1", "Neighbourhood numbers", "Random forest + average and spread of nearby pixels (3×3, 5×5)."),
         ("L2", "Convolution (CNN)", "Learns its own filters over a 9×9 window."),
         ("L3", "Attention (transformer)", "Each pixel weighs its 5×5 neighbours, twice over: a 9×9 view, like the CNN."),
         ("L4", "Geostatistics", "L3 + semivariogram features of the neighbourhood.")]
for k, (tag, name, desc) in enumerate(rungs):
    y = 0.35 + k * 1.18
    ax.add_patch(FancyBboxPatch((0.3, y), 9.4, 0.9, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=["#f7f7f7", "#eef5fc", "#e1eefb", "#d3e6fa", "#c5defa"][k], ec="#c8c8c8"))
    ax.text(0.6, y + 0.45, tag, va="center", fontsize=13, fontweight="bold", color="#0f4a96")
    ax.text(1.5, y + 0.6, name, va="center", fontsize=10.5, fontweight="bold", color=TEXT)
    ax.text(1.5, y + 0.27, desc, va="center", fontsize=9, color=TEXT)
ax.annotate("", xy=(9.85, 5.9), xytext=(9.85, 0.4), arrowprops=dict(arrowstyle="-|>", color=TEXT2, lw=1.5))
ax.text(9.95, 3.1, "more spatial clue", rotation=90, va="center", fontsize=9, color=TEXT2)
ax.text(0.3, 6.2, "Rule to climb a rung: ≥ 20 % lower error than the best rung below, on every test scene.",
        fontsize=9.5, color=TEXT, va="top")
save(fig, "fig04_the_ladder.png")

# ------------------------------------------------------------------ t05: L0 spectral wall
rows = [[f"{r:g}", f3(H.loc[r, "FCLS+shade"]), f3(H.loc[r, "RF"]), f3(H.loc[r, "MLP"])] for r in RATIOS]
hl = {(i, 1 + int(np.argmin([H.loc[r, m] for m in ["FCLS+shade", "RF", "MLP"]]))) for i, r in enumerate(RATIOS)}
table_png("fig05_table_spectrum_only.png", "Rung L0 — spectrum only: tree + grass error on mixed pixels",
          ["feature ÷ pixel", "FCLS + shade", "Random forest", "Neural net"], rows,
          note="RMSE in fraction units (0.10 = typically 10 percentage points off). Mean of 3 held-out scenes per cell. Best per row shaded.",
          highlight=hl, col_widths=[1.3, 1.2, 1.2, 1.2])

# ------------------------------------------------------------------ fig06 + t07: ladder
COL = {"FCLS+shade": "#257de0", "MLP": "#00b894", "L1 RF+neigh": "#f2a600", "L2 CNN": "#ee7fac",
       "L3 Transformer": "#008a17"}
NAMES = {"FCLS+shade": "L0 FCLS + shade", "MLP": "L0 neural net", "L1 RF+neigh": "L1 neighbourhood RF",
         "L2 CNN": "L2 CNN", "L3 Transformer": "L3 transformer"}
fig, ax = plt.subplots(figsize=(7.2, 4.3))
for m, c in COL.items():
    ax.plot(RATIOS, [H.loc[r, m] for r in RATIOS], color=c, lw=2.2, marker="o", ms=5.5,
            markeredgecolor="white", markeredgewidth=1.5, label=NAMES[m])
ax.set_xscale("log", base=2); ax.set_xticks(RATIOS); ax.set_xticklabels([f"{r:g}" for r in RATIOS])
ax.set_xlabel("feature size ÷ pixel size   (left = everything blended)")
ax.set_ylabel("tree + grass error, mixed pixels")
ax.set_ylim(0, None); ax.grid(axis="y", color=GRID)
for s in ["top", "right"]:
    ax.spines[s].set_visible(False)
ax.legend(frameon=False, loc="center right", bbox_to_anchor=(1.0, 0.62), fontsize=9)
ax.set_title("Climbing the ladder (synthetic, 4 bands, held-out scenes)", color=TEXT, fontsize=10.5)
save(fig, "fig06_climbing_the_ladder.png")

best_spec = H[["FCLS+shade", "RF", "MLP"]].min(axis=1)
rows = [[f"{r:g}", f3(best_spec[r]), f3(H.loc[r, "L1 RF+neigh"]), f3(H.loc[r, "L2 CNN"]),
         f3(H.loc[r, "L3 Transformer"]), pct(1 - H.loc[r, "L3 Transformer"] / best_spec[r])] for r in RATIOS]
table_png("fig07_table_ladder.png", "Each rung's error (tree + grass, mixed pixels)",
          ["feature ÷ pixel", "best L0", "L1 nbhd RF", "L2 CNN", "L3 transformer", "L3 vs best L0"], rows,
          note="L1–L3: mean of 3 training seeds × 3 held-out scenes (spread across seeds ≤ 0.002). "
               "Strict rule (≥ 20 % on every scene vs rung below): L1 0/16 cells, L2 6/16, L3 2/16.",
          highlight={(i, 4) for i in range(len(RATIOS))}, col_widths=[1.3, 1, 1.1, 1, 1.3, 1.3])

# ------------------------------------------------------------------ t08: confounder
cf = pd.read_csv(RES / "confound_scenes.csv")
psf = pd.concat([l0[l0.method == "MLP"], l12[(l12.method == "L2 CNN") & (l12.train_seed == 0)], cf[cf.world == "psf"]])
Cp = headline(psf, ["method", "ratio"]).unstack("method")
Cn = headline(cf[cf.world == "nopsf"], ["method", "ratio"]).unstack("method")
gp, gn = 1 - Cp["L2 CNN"] / Cp["CNN-1x1"], 1 - Cn["L2 CNN"] / Cn["CNN-1x1"]
rows = [[f"{r:g}", pct(1 - Cp.loc[r, "CNN-1x1"] / Cp.loc[r, "MLP"]), pct(gp[r]), pct(gn[r])] for r in RATIOS]
table_png("fig08_table_blur_or_shape.png", "Is the CNN reading shape, or just undoing blur?",
          ["feature ÷ pixel", "recipe only\n(1×1 CNN vs net)", "context gain\nwith blur", "context gain\nwithout blur"],
          rows, note="Context gain = error saved by a 9×9 CNN over the identical 1×1 CNN. Blur explains about half "
                     "the gain at ratios 1–2; shape and texture explain nearly all of it at 4 and above.",
          highlight={(i, 3) for i, r in enumerate(RATIOS) if r >= 4}, col_widths=[1.3, 1.5, 1.4, 1.4])

# ------------------------------------------------------------------ t09: capacity
rows = [[f"{r:g}", f3(H.loc[r, "L2 CNN"]), f3(H.loc[r, "L2 CNN-wide"]), f3(H.loc[r, "L3 Transformer"]),
         pct(1 - H.loc[r, "L3 Transformer"] / H.loc[r, "L2 CNN-wide"])] for r in RATIOS]
table_png("fig09_table_fair_fight.png", "A fair fight: same parameter count",
          ["feature ÷ pixel", "CNN (29k)", "wide CNN (38.6k)", "transformer (38.7k)", "transformer gain"], rows,
          note="All 3 training seeds. The transformer beats the wide CNN in all 16 cells and on every held-out scene.",
          highlight={(i, 4) for i, r in enumerate(RATIOS) if r >= 4}, col_widths=[1.3, 1.1, 1.4, 1.5, 1.4])

# ------------------------------------------------------------------ fig11: attention view
from run_l3 import NATransformer, OFFSETS
ck = torch.load(RES / "l3_model_seed0.pt", weights_only=False)
model = NATransformer(); model.load_state_dict(ck["state"]); model.eval()
z = np.load(HERE / "data" / "r32_f8_s5.npz")
img, frc = z["image"], z["fractions"]
with torch.no_grad():
    x = torch.tensor(((img - ck["mu"]) / ck["sd"])[None], dtype=torch.float32)
    h = model.embed(x.permute(0, 2, 3, 1))
    h = model.blocks[0](h)
    att = model.blocks[1].attn.attention_map(model.blocks[1].n1(h))[0].numpy()   # (H,W,25)
mix = frc.max(0)
cand_mixed = np.argwhere((frc[0] > 0.3) & (frc[1] > 0.3))
cand_pure = np.argwhere(mix > 0.999)
Hh, Ww = mix.shape
pure_grass = [p for p in cand_pure if frc[1][tuple(p)] > 0.999 and 6 <= p[0] < Hh - 6 and 6 <= p[1] < Ww - 6]
picks = [("pure grass interior", pure_grass[len(pure_grass) // 2]),
         ("tree / grass edge", cand_mixed[len(cand_mixed) // 2])]
fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.6), gridspec_kw={"width_ratios": [1.3, 1, 1]})
rgb = np.stack([img[3], img[2], img[1]], -1); lo, hi = np.percentile(rgb, 2, (0, 1)), np.percentile(rgb, 98, (0, 1))
axes[0].imshow(np.clip((rgb - lo) / (hi - lo), 0, 1), interpolation="nearest")
for (nm, (yy, xx)), mk in zip(picks, ["o", "s"]):
    axes[0].plot(xx, yy, mk, ms=11, mfc="none", mec="white", mew=2.2)
axes[0].set_title("Coarse image (false colour)", color=TEXT, fontsize=10)
for ax, (nm, (yy, xx)) in zip(axes[1:], picks):
    w = att[yy, xx].reshape(5, 5)
    m = ax.imshow(w, cmap=SEQ, vmin=0, vmax=att[[p[1][0] for p in picks], [p[1][1] for p in picks]].max())
    for (dy, dx), v in zip(OFFSETS, att[yy, xx]):
        ax.text(dx + 2, dy + 2, f"{v:.2f}", ha="center", va="center", fontsize=8,
                color="white" if v > 0.6 * w.max() else TEXT)
    ax.add_patch(Rectangle((1.5, 1.5), 1, 1, fill=False, ec=TEXT, lw=2))
    ax.set_title(f"{nm}\ntree {frc[0, yy, xx]:.0%}, grass {frc[1, yy, xx]:.0%}", color=TEXT, fontsize=9.5)
    ax.set_xticks([]); ax.set_yticks([])
for ax in axes[:1]:
    ax.set_xticks([]); ax.set_yticks([])
fig.suptitle("Where the transformer looks: attention weights over the 5×5 neighbourhood (2nd layer, mean of heads)",
             color=TEXT, fontsize=10, y=1.02)
save(fig, "fig11_where_attention_looks.png")

# ------------------------------------------------------------------ fig12 / t12: variogram
from run_l0 import load as load_scene
vals = {}
for r in [8, 16, 32, 64]:
    for f in [4, 8, 16, 32]:
        for s in range(8):
            b = load_scene(r, f, s)[0][3]
            g = lambda sh: np.mean([((b - np.roll(b, q, (0, 1))) ** 2).mean() for q in sh]) / 2
            vals.setdefault(r / f, []).append(g([(0, 1), (1, 0)]) / g([(0, 3), (3, 0)]))
fig, ax = plt.subplots(figsize=(5.6, 3.5))
ax.plot(RATIOS, [np.mean(vals[r]) for r in RATIOS], color="#2370cd", lw=2.2, marker="o", ms=6,
        markeredgecolor="white", markeredgewidth=1.5)
ax.fill_between(RATIOS, [np.min(vals[r]) for r in RATIOS], [np.max(vals[r]) for r in RATIOS], color="#2370cd", alpha=0.15, lw=0)
ax.set_xscale("log", base=2); ax.set_xticks(RATIOS); ax.set_xticklabels([f"{r:g}" for r in RATIOS])
ax.set_xlabel("feature size ÷ pixel size"); ax.set_ylabel("γ(1) / γ(3), near-infrared")
ax.set_ylim(0, None); ax.grid(axis="y", color=GRID)
for s in ["top", "right"]:
    ax.spines[s].set_visible(False)
ax.set_title("The semivariogram does know the scale\n(line = mean, band = min–max of scenes)", color=TEXT, fontsize=10)
save(fig, "fig12a_variogram_knows_the_scale.png")

L3s = H_seed0["L3 Transformer"]
rows = [[f"{r:g}", f3(L3s[r]),
         pct(1 - H_seed0.loc[r, "L4 Transformer+variogram"] / L3s[r]),
         pct(1 - H_seed0.loc[r, "L4L Transformer+local variogram"] / L3s[r]),
         pct(1 - H_seed0.loc[r, "L4c Transformer+window stats"] / L3s[r])] for r in RATIOS]
table_png("fig12b_table_variogram.png", "Rung L4 — adding the semivariogram to the transformer",
          ["feature ÷ pixel", "L3 error", "+ variogram\n(local + scene)", "+ variogram\n(local only)", "+ window stats\n(control)"],
          rows, note="Change in error vs L3 (same training seed); negative = worse. No version helps in any cell.",
          col_widths=[1.3, 1.0, 1.5, 1.5, 1.5])

# ------------------------------------------------------------------ t10b: shift ablation
abl = [l.split() for l in (RES / "shift_ablation.txt").read_text(encoding="utf-8").splitlines()[2:]]
names = ["none (new scenes only)", "endmember colours shifted", "brighter/darker light", "more blur",
         "more noise", "different patch sizes", "all of the above"]
rows = [[n, a[-10], a[-9], a[-8]] for n, a in zip(names, abl)]   # last 7 tokens are per-ratio values
table_png("fig10b_table_what_breaks.png", "What breaks the models? One change at a time",
          ["change (alone)", "guess the average", "FCLS + shade", "L3 transformer"], rows,
          note="Tree + grass error on mixed pixels, mean of 16 cells × 3 scenes. Colour shift: −9 % to +6 % per band, "
               "tree–grass gap kept.", highlight={(1, 3), (5, 3)}, col_widths=[2.3, 1.3, 1.2, 1.3])

# ------------------------------------------------------------------ t11: augmentation
sh = pd.read_csv(RES / "shift_scenes.csv")
aug = pd.concat([pd.read_csv(p) for p in sorted(glob.glob(str(RES / "aug_*_scenes.csv")))])
A = headline(pd.concat([sh[(sh.method != "L3 Transformer") | (sh.train_seed == 0)], aug]),
             ["world", "method", "ratio"]).unstack("method")
spec = ["FCLS+shade", "RF", "MLP", "MLP+aug"]
rows = []
for r in [0.25, 1.0, 2.0, 4.0, 16.0]:
    o, s = A.loc[("original", r)], A.loc[("shift", r)]
    rows.append([f"{r:g}", f3(s[spec].min()), f3(s["L2 CNN"]), f3(o["L2 CNN+aug8"]), f3(s["L2 CNN+aug8"]),
                 f3(o["L3 Transformer+aug"]), f3(s["L3 Transformer+aug"])])
table_png("fig11b_table_augmentation.png", "Training with random colour shifts (augmentation)",
          ["feature ÷ pixel", "best spectral\nshifted", "plain CNN\nshifted", "CNN+aug ±8 %\noriginal",
           "CNN+aug ±8 %\nshifted", "transf.+aug ±15 %\noriginal", "transf.+aug ±15 %\nshifted"], rows,
          note="Best spectral includes a neural net trained with the same augmentation. Single training seed.",
          highlight={(i, 6) for i in range(1, 5)}, col_widths=[1.2, 1.2, 1.1, 1.3, 1.3, 1.5, 1.5])

# ------------------------------------------------------------------ t13: real data
real = pd.concat([pd.read_csv(p) for p in sorted(glob.glob(str(RES / "real_m_*.csv")))])
real["fold"] = real.test_tile.map({"m_3807526_se_18_1": "A rural", "m_3907650_se_18_1": "B built-up"})
R = real[real["class"].isin(["tree", "grass"])].groupby(["fold", "factor", "method"])["rmse_mixed"].mean().unstack("method")
rows = []
for (fold, f), r in R.iterrows():
    bs = r[["FCLS+shade", "RF", "MLP"]].min()
    best_sp = r[["L2 CNN", "L2 CNN+aug8", "L3 Transformer", "L3 Transformer+aug8"]].idxmin()
    rows.append([fold, f"{f} m", f3(bs), f3(r["L2 CNN+aug8"]), f3(r["L3 Transformer"]),
                 f3(r["L3 Transformer+aug8"]), pct(1 - r[best_sp] / bs)])
table_png("fig14_table_real_data.png", "Real imagery (Maryland, 1 m aerial photos averaged to coarse pixels)",
          ["held-out tile", "pixel", "best spectral", "CNN+aug", "transformer", "transformer+aug", "best spatial gain"],
          rows, note="Tree canopy + low vegetation error on mixed pixels. Trained on 3 tiles, tested on the 4th. Single seed.",
          highlight={(i, 6) for i in range(len(rows))}, col_widths=[1.3, 0.8, 1.2, 1.0, 1.1, 1.4, 1.4])

# ------------------------------------------------------------------ t15: scorecard
rows = [["P1", "Learned models beat physics (FCLS)", "confirmed"],
        ["P2", "Error rises as mixing rises", "partly (flattens below ratio 1)"],
        ["P3", "Spectrum alone stalls ≥ 0.10 when blended", "confirmed"],
        ["rule", "CNN beats best rung below by ≥ 20 %", "6 / 16 cells (better in all 16)"],
        ["rule", "Transformer beats CNN by ≥ 20 %", "2 / 16 cells (better in all 16)"],
        ["P4–P5", "Variogram helps when blended; beats control", "no gain; beats control only"],
        ["P6", "Variogram won't clear the 20 % rule", "confirmed (0 / 16)"],
        ["A2", "Spatial gain survives a new generator", "no — until augmented"],
        ["R1", "Spatial beats spectral on real tiles", "partly: +4 % to +17 % (augmented)"],
        ["R3", "Augmentation helps on real tiles", "confirmed (15 of 16)"]]
table_png("fig15_scorecard.png", "Scorecard: what I predicted before running, and what happened",
          ["#", "prediction", "outcome"], rows, col_widths=[0.6, 3.2, 2.6])
print("done")
