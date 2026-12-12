"""Summarise results/l0_scenes.csv: tables + figure."""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
RES = HERE / "results"
df = pd.read_csv(RES / "l0_scenes.csv")

METHOD_COLORS = {"FCLS+shade": "#257de0", "RF": "#f47230", "MLP": "#00b894"}
TEXT, TEXT2 = "#1f1f1f", "#6b6b6b"

# headline per scene: mean tree+grass RMSE on mixed pixels
hard = df[df["class"].isin(["tree", "grass"])]
scene = (hard.groupby(["method", "range", "factor", "ratio", "seed"])
         [["rmse_mixed", "rmse"]].mean().reset_index())

# --- table 1: overall per class (all test pixels, mean over scenes)
t1 = df.groupby(["method", "class"])[["rmse", "rmse_mixed", "rmse_pure", "bias"]].mean().unstack("class")
# --- table 2: headline per cell, mean ± sd over 3 test scenes
cell = scene.groupby(["method", "range", "factor", "ratio"])["rmse_mixed"].agg(["mean", "std"]).reset_index()
t2 = cell.pivot_table(index=["range", "factor", "ratio"], columns="method", values="mean")
t2["best"] = t2.idxmin(axis=1)
t2_sd = cell.pivot_table(index=["range", "factor", "ratio"], columns="method", values="std")

with open(RES / "l0_summary.txt", "w") as fh:
    pd.set_option("display.width", 200)
    fh.write("Per-class RMSE (mean over test scenes)\n")
    fh.write(t1["rmse"].round(3).to_string() + "\n\n")
    fh.write("Per-class RMSE, mixed pixels only\n")
    fh.write(t1["rmse_mixed"].round(3).to_string() + "\n\n")
    fh.write("Per-class bias\n")
    fh.write(t1["bias"].round(3).to_string() + "\n\n")
    fh.write("Headline: tree+grass RMSE on mixed pixels, mean over 3 test scenes\n")
    fh.write(t2.round(3).to_string() + "\n\n")
    fh.write("... sd over 3 test scenes\n")
    fh.write(t2_sd.round(3).to_string() + "\n")
print((RES / "l0_summary.txt").read_text())

# --- figure: headline vs r/f ratio (cells sharing a ratio are pooled)
by_ratio = scene.groupby(["method", "ratio"])["rmse_mixed"].agg(["mean", "min", "max"]).reset_index()
fig, ax = plt.subplots(figsize=(6.4, 4.0))
for m, c in METHOD_COLORS.items():
    d = by_ratio[by_ratio.method == m].sort_values("ratio")
    ax.fill_between(d.ratio, d["min"], d["max"], color=c, alpha=0.15, lw=0)
    ax.plot(d.ratio, d["mean"], color=c, lw=2, marker="o", ms=5,
            markeredgecolor="white", markeredgewidth=1.5, label=m)
ax.set_xscale("log", base=2)
ax.set_xticks(sorted(by_ratio.ratio.unique()))
ax.set_xticklabels([f"{v:g}" for v in sorted(by_ratio.ratio.unique())])
ax.set_xlabel("feature range ÷ pixel size   (small = heavy mixing)", color=TEXT2)
ax.set_ylabel("tree + grass RMSE, mixed pixels", color=TEXT2)
ax.set_ylim(0, None)
ax.grid(axis="y", color="#e6e6e6", lw=0.8)
for s in ["top", "right"]:
    ax.spines[s].set_visible(False)
ax.legend(frameon=False, loc="center right", bbox_to_anchor=(1.0, 0.6))
ax.set_title("L0 — spectrum only: the hard pair stays hard\n"
             "synthetic 4-band scenes; line = mean, band = min–max over test scenes",
             color=TEXT, fontsize=10)
fig.savefig(RES / "l0_headline.png", dpi=150, bbox_inches="tight")
print("figure written")
