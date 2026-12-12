"""
Combine L0 + L1/L2 results; apply the pre-registered success rule.

Rule: a rung "helps" in a cell if its headline (tree+grass RMSE on mixed pixels)
is >= 20 % lower than the best lower rung's, on every one of the 3 test scenes.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES = Path(__file__).parent / "results"
LADDER = ["FCLS+shade", "RF", "MLP", "L1 RF+neigh", "L2 CNN", "L3 Transformer",
          "L4 Transformer+variogram", "L4c Transformer+window stats"]
RUNG = {"FCLS+shade": 0, "RF": 0, "MLP": 0, "L1 RF+neigh": 1, "L2 CNN": 2, "L3 Transformer": 3,
        "L4 Transformer+variogram": 4, "L4c Transformer+window stats": 4}
COLORS = {"FCLS+shade": "#257de0", "RF": "#f47230", "MLP": "#00b894",
          "L1 RF+neigh": "#f2a600", "L2 CNN": "#ee7fac", "L3 Transformer": "#008a17",
          "L4 Transformer+variogram": "#6a4ce2", "L4c Transformer+window stats": "#ec4647"}
TEXT, TEXT2 = "#1f1f1f", "#6b6b6b"

frames = [pd.read_csv(RES / "l0_scenes.csv").assign(train_seed=0)]
if (RES / "l12_scenes.csv").exists():
    frames.append(pd.read_csv(RES / "l12_scenes.csv"))
frames += [pd.read_csv(p) for p in sorted(RES.glob("l3_scenes_seed*.csv"))]
frames += [pd.read_csv(p) for p in sorted(RES.glob("l4_*_scenes_seed*.csv"))]
df = pd.concat(frames)
methods = [m for m in LADDER if m in df.method.unique()]

hard = df[df["class"].isin(["tree", "grass"])]
# per (method, cell, test scene, train seed) headline
run = hard.groupby(["method", "range", "factor", "ratio", "seed", "train_seed"])["rmse_mixed"].mean().reset_index()
# precision over training seeds (per cell: sd across train seeds of the scene-mean headline)
train_sd = (run.groupby(["method", "range", "factor", "ratio", "train_seed"])["rmse_mixed"].mean()
            .groupby(["method", "range", "factor", "ratio"]).std().unstack("method"))
# per test scene: mean over train seeds
scene = run.groupby(["method", "range", "factor", "ratio", "seed"])["rmse_mixed"].mean().reset_index()
cell = scene.groupby(["method", "range", "factor", "ratio"])["rmse_mixed"].mean().unstack("method")[methods]

lines = ["Headline: tree+grass RMSE on mixed pixels (mean over 3 test scenes; L1/L2 also over 3 train seeds)",
         cell.round(3).to_string(), ""]

for rung_method in [m for m in methods if RUNG[m] > 0]:
    lower = [m for m in methods if RUNG[m] < RUNG[rung_method]]
    verdicts = []
    for idx, row in cell.iterrows():
        best = row[lower].idxmin()
        a = scene[(scene.method == rung_method) & (scene[["range", "factor", "ratio"]].apply(tuple, axis=1) == idx)]
        b = scene[(scene.method == best) & (scene[["range", "factor", "ratio"]].apply(tuple, axis=1) == idx)]
        m = a.merge(b, on="seed", suffixes=("_new", "_best"))
        gain = 1 - m.rmse_mixed_new / m.rmse_mixed_best
        verdicts.append({"range": idx[0], "factor": idx[1], "ratio": idx[2], "best_lower": best,
                         "best_lower_rmse": row[best], "rung_rmse": row[rung_method],
                         "gain_mean": gain.mean(), "gain_min": gain.min(),
                         "helps": bool((gain >= 0.20).all())})
    v = pd.DataFrame(verdicts)
    lines += [f"=== {rung_method} vs best lower rung ===",
              v.round(3).to_string(index=False),
              f"helps in {v.helps.sum()} / {len(v)} cells", ""]

if {"L4 Transformer+variogram", "L4c Transformer+window stats"} <= set(methods):
    a = scene[scene.method == "L4 Transformer+variogram"].set_index(["range", "factor", "ratio", "seed"]).rmse_mixed
    b = scene[scene.method == "L4c Transformer+window stats"].set_index(["range", "factor", "ratio", "seed"]).rmse_mixed
    g = (1 - a / b).groupby(["range", "factor", "ratio"]).agg(["mean", "min", "max"])
    lines += ["=== L4 (variogram) vs L4c (window stats): gain of variogram over control ===",
              g.round(3).to_string(), ""]

lines += ["Precision: sd of headline over training seeds", train_sd.round(4).to_string()]
txt = "\n".join(lines)
(RES / "ladder_summary.txt").write_text(txt)
print(txt)

# figure: headline vs ratio, RF omitted (overlaps MLP within 0.01)
by_ratio = scene.groupby(["method", "ratio"])["rmse_mixed"].agg(["mean", "min", "max"]).reset_index()
fig, ax = plt.subplots(figsize=(6.6, 4.2))
for m in [x for x in methods if x not in ("RF", "L4c Transformer+window stats")]:
    d = by_ratio[by_ratio.method == m].sort_values("ratio")
    ax.fill_between(d.ratio, d["min"], d["max"], color=COLORS[m], alpha=0.15, lw=0)
    ax.plot(d.ratio, d["mean"], color=COLORS[m], lw=2, marker="o", ms=5,
            markeredgecolor="white", markeredgewidth=1.5, label=m)
ax.set_xscale("log", base=2)
ticks = sorted(by_ratio.ratio.unique())
ax.set_xticks(ticks); ax.set_xticklabels([f"{t:g}" for t in ticks])
ax.set_xlabel("feature range ÷ pixel size   (small = heavy mixing)", color=TEXT2)
ax.set_ylabel("tree + grass RMSE, mixed pixels", color=TEXT2)
ax.set_ylim(0, None)
ax.grid(axis="y", color="#e6e6e6", lw=0.8)
for s in ["top", "right"]:
    ax.spines[s].set_visible(False)
ax.legend(frameon=False, loc="center right", bbox_to_anchor=(1.0, 0.62))
ax.set_title("Climbing the ladder: spectrum → neighbourhood → CNN → transformer\n"
             "synthetic 4-band scenes; band = min–max over test scenes (RF, L4 control omitted)",
             color=TEXT, fontsize=10)
fig.savefig(RES / "ladder_headline.png", dpi=150, bbox_inches="tight")
print("figure written")
