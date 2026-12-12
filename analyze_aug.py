"""Does radiometric augmentation restore robustness, and does spatial still beat spectral?"""
from pathlib import Path

import pandas as pd

RES = Path(__file__).parent / "results"
frames = [pd.read_csv(RES / "shift_scenes.csv")]
frames += [pd.read_csv(p) for p in sorted(RES.glob("aug_*_scenes.csv"))]
df = pd.concat(frames)
h = df[df["class"].isin(["tree", "grass"])]
scene = (h.groupby(["world", "method", "range", "factor", "ratio", "seed", "train_seed"])["rmse_mixed"].mean()
         .groupby(["world", "method", "range", "factor", "ratio", "seed"]).mean().reset_index())
methods = [m for m in ["FCLS+shade", "RF", "MLP", "MLP+aug", "L1 RF+neigh", "L2 CNN", "L2 CNN+aug", "L2 CNN+aug8",
                       "L3 Transformer", "L3 Transformer+aug"] if m in scene.method.unique()]
tab = scene.groupby(["world", "ratio", "method"])["rmse_mixed"].mean().unstack("method")[methods]

wide = scene.pivot_table(index=["world", "range", "factor", "ratio", "seed"], columns="method", values="rmse_mixed")
spectral = [m for m in ["FCLS+shade", "RF", "MLP", "MLP+aug"] if m in wide]
best_spec = wide[spectral].min(axis=1)
lines = ["Headline (tree+grass RMSE, mixed) by world and ratio", tab.round(3).to_string(), ""]
for m in [x for x in ["L2 CNN+aug", "L2 CNN+aug8", "L3 Transformer+aug"] if x in wide]:
    base = m.split("+aug")[0]
    cost = (wide[m] / wide[base] - 1).xs("original").groupby("ratio").mean()
    g = (1 - wide[m] / best_spec).groupby(["world", "range", "factor", "ratio"]).agg(["mean", "min"])
    lines += [f"=== {m} ===",
              "cost on original scenes vs un-augmented (positive = worse):",
              cost.round(3).to_string(),
              f"beats best spectral (incl. MLP+aug) on every scene: {dict((g['min'] > 0).groupby('world').sum())} / 16",
              f"passes 20 % rule: {dict((g['min'] >= 0.2).groupby('world').sum())} / 16",
              "mean gain vs best spectral by ratio:",
              g["mean"].groupby(["world", "ratio"]).mean().unstack("world").round(3).to_string(), ""]
txt = "\n".join(lines)
(RES / "aug_summary.txt").write_text(txt, encoding="utf-8")
print(txt)
