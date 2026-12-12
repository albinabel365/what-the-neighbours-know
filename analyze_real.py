"""Summarise the real-data folds."""
from pathlib import Path

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES = Path(__file__).parent / "results"
df = pd.concat([pd.read_csv(p) for p in sorted(RES.glob("real_m_*.csv"))])
FOLD = {"m_3807526_se_18_1": "A rural", "m_3907650_se_18_1": "B built-up"}
df["fold"] = df.test_tile.map(FOLD)
ORDER = ["FCLS+shade", "RF", "MLP", "L2 CNN", "L2 CNN+aug8", "L3 Transformer", "L3 Transformer+aug8"]
SPECTRAL = ["FCLS+shade", "RF", "MLP"]

hard = df[df["class"].isin(["tree", "grass"])]
head = hard.groupby(["fold", "factor", "method"])["rmse_mixed"].mean().unstack("method")[ORDER]
allpx = hard.groupby(["fold", "factor", "method"])["rmse"].mean().unstack("method")[ORDER]
n_mixed = df.groupby(["fold", "factor"])["n_mixed"].first()

lines = ["Headline: tree+grass RMSE on MIXED pixels", head.round(3).to_string(), "",
         "tree+grass RMSE on ALL evaluated pixels", allpx.round(3).to_string(), "",
         "mixed pixels in evaluation sample", n_mixed.to_string(), ""]
best = head[SPECTRAL].min(axis=1)
for m in ORDER[3:]:
    lines.append(f"{m:22s} gain vs best spectral: " +
                 ", ".join(f"{k[0][0]} f{k[1]}: {v:+.0%}" for k, v in (1 - head[m] / best).items()))
lines += ["", "per-class RMSE on mixed pixels (mean over folds and f)",
          df.groupby(["method", "class"])["rmse_mixed"].mean().unstack("class").loc[ORDER].round(3).to_string()]
txt = "\n".join(lines)
(RES / "real_summary.txt").write_text(txt, encoding="utf-8")
print(txt)

COLORS = {"FCLS+shade": "#257de0", "MLP": "#00b894", "L2 CNN+aug8": "#f2a600",
          "L3 Transformer": "#008a17", "L3 Transformer+aug8": "#6a4ce2"}
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0), sharey=True)
for ax, fold in zip(axes, ["A rural", "B built-up"]):
    d = head.xs(fold)
    for m, c in COLORS.items():
        ax.plot(d.index, d[m], color=c, lw=2, marker="o", ms=5, markeredgecolor="white",
                markeredgewidth=1.5, label=m)
    ax.set_xscale("log", base=2); ax.set_xticks(d.index); ax.set_xticklabels([f"{f} m" for f in d.index])
    ax.set_xlabel("coarse pixel size (from 1 m imagery)", color="#6b6b6b")
    ax.set_title(f"Held-out tile {fold}", color="#1f1f1f", fontsize=10)
    ax.grid(axis="y", color="#e6e6e6", lw=0.8)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
axes[0].set_ylabel("tree + low-veg RMSE, mixed pixels", color="#6b6b6b")
axes[0].set_ylim(0, None)
axes[1].legend(frameon=False, fontsize=8.5, loc="lower left")
fig.suptitle("Real data: Chesapeake Land Cover, Maryland (NAIP 1 m aggregated; train on 3 tiles, test on the 4th)",
             color="#1f1f1f", fontsize=10.5, y=1.02)
fig.savefig(RES / "real_headline.png", dpi=150, bbox_inches="tight")
print("figure written")
