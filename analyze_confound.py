"""
Is the CNN's gain spatial context, or recipe / de-blurring?

  recipe gain  = 1 - CNN-1x1 / MLP        (same pixels, different training recipe)
  context gain = 1 - CNN-3x3 / CNN-1x1    (same recipe, 9x9 view vs 1 pixel)

Compared in the PSF world (main data) and the PSF-free world (box average only).
All CNN numbers here are training seed 0, so both worlds compare like with like.
"""
from pathlib import Path

import pandas as pd

RES = Path(__file__).parent / "results"

def headline(df):
    h = df[df["class"].isin(["tree", "grass"])]
    return h.groupby(["method", "ratio", "seed"])["rmse_mixed"].mean().groupby(["method", "ratio"]).mean()

psf = pd.concat([
    pd.read_csv(RES / "l0_scenes.csv").query("method == 'MLP'"),
    pd.read_csv(RES / "l12_scenes.csv").query("method == 'L2 CNN' and train_seed == 0"),
    pd.read_csv(RES / "confound_scenes.csv").query("world == 'psf'"),
])
nopsf = pd.read_csv(RES / "confound_scenes.csv").query("world == 'nopsf'")

rows = []
for world, df in [("PSF (main)", psf), ("no PSF", nopsf)]:
    t = headline(df).unstack("method")
    t["recipe gain"] = 1 - t["CNN-1x1"] / t["MLP"]
    t["context gain"] = 1 - t["L2 CNN"] / t["CNN-1x1"]
    t["world"] = world
    rows.append(t.reset_index())
out = pd.concat(rows)[["world", "ratio", "MLP", "CNN-1x1", "L2 CNN", "recipe gain", "context gain"]]
wide = out.pivot(index="ratio", columns="world", values="context gain")
wide["share kept without PSF"] = wide["no PSF"] / wide["PSF (main)"]

txt = ("Headline (tree+grass RMSE, mixed pixels) by ratio, seed-0 models\n"
       + out.round(3).to_string(index=False)
       + "\n\nContext gain (CNN-3x3 vs CNN-1x1): with vs without PSF\n"
       + wide.round(3).to_string())
(RES / "confound_summary.txt").write_text(txt)
print(txt)
