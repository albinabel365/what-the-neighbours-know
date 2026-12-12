"""Original vs shifted generator: degradation per method, and whether spatial gains survive."""
from pathlib import Path

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES = Path(__file__).parent / "results"
ORDER = ["FCLS+shade", "RF", "MLP", "L1 RF+neigh", "L2 CNN", "L3 Transformer"]
COLORS = {"FCLS+shade": "#257de0", "MLP": "#00b894", "L1 RF+neigh": "#f2a600",
          "L2 CNN": "#ee7fac", "L3 Transformer": "#008a17"}
TEXT, TEXT2 = "#1f1f1f", "#6b6b6b"
SPECTRAL = ["FCLS+shade", "RF", "MLP"]

df = pd.read_csv(RES / "shift_scenes.csv")
h = df[df["class"].isin(["tree", "grass"])]
scene = (h.groupby(["world", "method", "range", "factor", "ratio", "seed", "train_seed"])["rmse_mixed"].mean()
         .groupby(["world", "method", "range", "factor", "ratio", "seed"]).mean().reset_index())

by_ratio = scene.groupby(["world", "method", "ratio"])["rmse_mixed"].mean().unstack(["world"])
by_ratio["degradation"] = by_ratio["shift"] / by_ratio["original"] - 1
t1 = by_ratio["shift"].unstack("method")[ORDER]
t0 = by_ratio["original"].unstack("method")[ORDER]
deg = by_ratio["degradation"].unstack("method")[ORDER]

# spatial gain vs best spectral method, per scene, in each world
lines = ["Headline (tree+grass RMSE, mixed) — ORIGINAL test scenes", t0.round(3).to_string(), "",
         "Headline — SHIFTED generator", t1.round(3).to_string(), "",
         "Degradation (shift / original − 1)", deg.round(2).to_string(), ""]
wide = scene.pivot_table(index=["world", "range", "factor", "ratio", "seed"], columns="method", values="rmse_mixed")
best_spec = wide[SPECTRAL].min(axis=1)
for m in ["L1 RF+neigh", "L2 CNN", "L3 Transformer"]:
    g = (1 - wide[m] / best_spec).groupby(["world", "range", "factor", "ratio"]).agg(["mean", "min"])
    beats = (g["min"] > 0).groupby("world").sum()
    rule = (g["min"] >= 0.20).groupby("world").sum()
    gr = g["mean"].groupby(["world", "ratio"]).mean().unstack("world")
    lines += [f"=== {m} vs best spectral (per scene) ===",
              f"beats best spectral on every test scene: {dict(beats)} of 16 cells",
              f"passes 20 % rule: {dict(rule)} of 16 cells",
              "mean gain by ratio:", gr.round(3).to_string(), ""]
txt = "\n".join(lines)
(RES / "shift_summary.txt").write_text(txt, encoding="utf-8")
print(txt)

# figure: two panels, shared y
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0), sharey=True)
for ax, world, title in [(axes[0], "original", "Original generator"),
                         (axes[1], "shift", "Shifted generator (never seen in training)")]:
    for m, c in COLORS.items():
        d = by_ratio[world].unstack("method")[m]
        ax.plot(d.index, d.values, color=c, lw=2, marker="o", ms=5,
                markeredgecolor="white", markeredgewidth=1.5, label=m)
    ax.set_xscale("log", base=2)
    ticks = sorted(scene.ratio.unique())
    ax.set_xticks(ticks); ax.set_xticklabels([f"{t:g}" for t in ticks])
    ax.set_xlabel("feature range ÷ pixel size", color=TEXT2)
    ax.set_title(title, color=TEXT, fontsize=10)
    ax.grid(axis="y", color="#e6e6e6", lw=0.8)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
axes[0].set_ylabel("tree + grass RMSE, mixed pixels", color=TEXT2)
axes[0].set_ylim(0, None)
axes[0].legend(frameon=False, loc="upper left", fontsize=8.5)
fig.suptitle("Does the ladder survive a generator it never saw?  (synthetic; seed-0 models, L3 mean of 3)",
             color=TEXT, fontsize=10.5, y=1.02)
fig.savefig(RES / "shift_headline.png", dpi=150, bbox_inches="tight")
print("figure written")
