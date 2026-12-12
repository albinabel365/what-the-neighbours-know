# Pre-registration — When do spatial clues help unmixing?

Written 2026-12-12, before any L0 model was trained. Edits after results are
appended as dated amendments, never silently changed.

## Question
When do spatial clues actually help unmixing, as a function of feature scale
relative to pixel size — in a low-cost, 4-band (B, G, R, NIR) setting?

## Data
Synthetic scenes from `generator.py` (defaults: PSF 0.5·f, illumination sd 0.08,
jitter 0.05, tree shadow 0.15, SNR 100, no bilinear term).
Grid: base range r ∈ {8, 16, 32, 64} fine px × pixel factor f ∈ {4, 8, 16, 32},
8 independent scenes per cell.
**Split by scene:** seeds 0–4 train, 5–7 test. No pixel of a test scene is ever
seen in training. One model per method is trained on the pooled training cells.

## Methods (ladder)
- L0 spectral only: FCLS + shade endmember (given true mean endmembers — a
  generous advantage), random forest regression, small MLP with softmax output.
- L1 neighbourhood statistics, L2 CNN, L3 transformer abundance regression,
  L4 semivariogram clue, L5 graph attention (optional). Each must beat the
  best rung below it.

## Metrics
- Accuracy: per-class RMSE, MAE and bias of fractions, per (r, f) cell.
- Precision: spread (sd) of per-scene RMSE over the 3 test scenes; later rungs
  also over ≥3 training seeds.
- Stratified: pure pixels (max fraction ≥ 0.95) vs mixed pixels.
- Headline: mean tree+grass RMSE on mixed pixels (the hard pair).

## Predictions (L0)
P1. RF and MLP beat FCLS+shade on tree and grass overall, because they learn
    the brightness-confounded mapping from data.
P2. For every L0 method, error rises as r/f falls (more mixing).
P3. Even the best L0 method keeps tree+grass RMSE ≥ 0.10 where r/f ≤ 2 —
    i.e. there is headroom that only non-spectral information can close.

## Success / stop rules for spatial rungs
- A rung "helps" in a cell if it lowers headline RMSE by ≥ 20 % relative to the
  best lower rung, and does so on all 3 test scenes.
- If no spatial rung helps in any cell, that is the result; we re-analyse
  (endmember variability too strong? clue absent from generator?) and report
  it as a negative finding.
- If P3 fails (spectral already good enough everywhere), the generator is too
  easy for the question and we report that before going further.

---
## Amendment 1 — L0 outcomes (2026-12-12; appended after results, predictions above unchanged)
Source: `results/l0_summary.txt`, `results/l0_headline.png`.

- **P1 confirmed.** Tree+grass RMSE over all test pixels: FCLS+shade 0.19–0.22,
  RF ≈ 0.09, MLP ≈ 0.09. MLP and RF are within 0.01 of each other in every cell.
- **P2 partly confirmed.** For RF/MLP, error rises as r/f falls from 16 to about 1
  (0.071 → 0.12), then flattens and dips at r/f = 0.25 (0.10–0.11): when almost
  every pixel is a blend, fractions cluster near the landscape average and are
  easier to guess. FCLS+shade does not follow the prediction: it is flat (~0.20)
  for r/f ≥ 2 and improves at heavy mixing.
- **P3 confirmed, narrowly at the extreme.** Best L0 headline at r/f ≤ 2 ranges
  0.103–0.123, all ≥ 0.10. Headroom exists for spatial rungs.
- Observation: cells with the same r/f give similar headline errors
  (r/f = 2: 0.112–0.123 across four cells), supporting r/f as the right axis.
- Caveats: RF/MLP are trained on the same generator as the test scenes
  (in-distribution); FCLS needs no training but is given true mean endmembers.
  MLP was trained with one seed; spread over training seeds is still to do.

---
## Amendment 2 — planned robustness test (2026-12-12; added before L1/L2 were run)
To answer "the models just learned your generator", the final step re-tests every
trained model, unchanged, on scenes from a **shifted generator** it never saw:
- endmember spectra perturbed (each band ±10–15 %, tree/grass gap kept similar),
- illumination sd 0.08 → 0.12, PSF scale 0.5 → 0.7, SNR 100 → 50,
- different class patch-size multipliers (e.g. tree 0.5 → 0.8, water 2.0 → 1.5).
Report the drop for every rung. A spatial rung's gain only counts as robust if it
still beats the best spectral rung on the shifted scenes. Spectral rungs (FCLS+shade
included, still given the *original* endmembers) face the same shift, so the
comparison stays fair. A small real-data check (degraded high-resolution imagery or
a benchmark scene with reference abundances) remains planned after this.

---
## Amendment 3 — L1 / L2 outcomes (2026-12-12; appended after results, rule unchanged)
Source: `results/ladder_summary.txt`, `results/ladder_headline.png`.
3 training seeds × 3 test scenes per cell; training-seed sd of headline ≤ 0.002 everywhere.

- **L1 (RF + 3×3/5×5 mean/sd): helps in 0 / 16 cells.** Gains −8 % to +15 %.
  Small gains at r/f ≥ 4 and at r/f = 0.25; slightly *worse* than MLP at r/f 1–2.
  Hand-made neighbourhood statistics add little beyond the spectrum.
- **L2 (4-layer CNN, 9×9 receptive field): helps in 6 / 16 cells**, all at
  r/f = 2 or 4 (r ≥ 16). It improves on the best lower rung in every cell
  (mean gain 5–28 %), but passes the strict rule only in that middle band.
  Near misses: r8/f4 (r/f = 2, gain 19.4–19.8 %), r/f = 8 cells (16–18 %).
  Smallest gains at r/f ≤ 1 (5–15 %) and at r/f = 0.25 (5 %).
- Reading: spatial context pays most when features are about 2–4 pixels across.
  When features are much bigger than pixels, few pixels are mixed and the
  spectrum is enough. When they are smaller, the neighbours are blends too and
  carry little extra information.
- Open confound: part of L2's gain may come from undoing the PSF blur
  (neighbour spill-over) rather than from patch shape. Diagnostic planned:
  rerun L0/L2 with psf_scale = 0.
- The 20 % threshold sits close to several cells' gains; report both the strict
  verdicts and the continuous gains, never only one.

---
## Amendment 4 — confounder checks for the L2 gain (2026-12-13; after results)
Source: `results/confound_summary.txt`. One training seed per model (seed 0).

- **Training recipe is not the source.** CNN-1x1 (same network and training, no
  context) is no better than MLP: −9 % to +3 % for r/f ≥ 0.5, +12 % only at r/f = 0.25.
  Gains of the 9×9 CNN therefore come from what it sees, not how it is trained.
- **Blur is a big part of all errors.** Without PSF, MLP headline error falls from
  0.10–0.12 to 0.05–0.08.
- **Context gain (CNN-3x3 vs CNN-1x1) with PSF → without PSF, by r/f:**
  0.25: 16 %→14 % · 0.5: 12 %→9 % · 1: 17 %→7 % · 2: 25 %→14 % ·
  4: 32 %→27 % · 8: 32 %→33 % · 16: 31 %→35 %.
- Reading: two separate spatial clues.
  1. *De-blurring* (correcting light spilled from neighbours) explains roughly
     half the context gain at r/f 1–2.
  2. *Shape / texture* explains essentially all of it at r/f ≥ 4, and it grows
     with r/f once blur is removed.
  The "sweet spot at r/f 2–4" in Amendment 3 is partly a blur effect: without
  blur, context helps most when features are ≥ 4 pixels across.
- Caveat: in the no-PSF world CNN-1x1 is 12–19 % worse than MLP at r/f ≥ 2,
  which inflates context gain measured against CNN-1x1. Against MLP the
  no-PSF gain is smaller (r/f 4: 13 %, 8: 20 %, 16: 26 %). Report both.

---
## Amendment 5 — L3 outcomes (2026-12-13; after results, rule unchanged)
Source: `results/ladder_summary.txt`, `results/ladder_headline.png`.
Neighbourhood-attention transformer (5×5 attention, 2 blocks → 9×9 view, 39k params;
CNN has 29k), same training recipe as L2, 3 training seeds (sd ≤ 0.002).
Design change before any L3 result: the first per-patch transformer was ~100× the
CNN's compute per step; it was replaced by neighbourhood attention, which gives
the same view as the CNN.

- **Pre-registered rule (vs best lower rung, the CNN): helps in 2 / 16 cells**
  (r64/f4, r64/f8; r/f = 8–16). But L3 beats the CNN in **all 16 cells and on every
  test scene**. Mean gain over the CNN grows with r/f: ≤ 1: 2–5 % · 2: 6–8 % ·
  4: 13–14 % · 8: 19–21 % · 16: 22 %.
- **Exploratory, not pre-registered — vs best spectral method per scene:**
  L2 passes the 20 % rule in 10/16 cells, L3 in 12/16. Mean L3 gain by r/f:
  0.25: 22 % · 0.5: 16 % · 1: 19 % · 2: 28 % · 4: 39 % · 8: 42 % · 16: 41 %.
- Reading: attention helps most where shape and texture matter (r/f ≥ 4), the same
  regime where Amendment 4 found the blur-free context gain. In heavy mixing
  (r/f ≤ 1) attention adds little over convolution.
- Caveat (capacity): L3 has 33 % more parameters and ~6× the compute per step.
  Planned check: a capacity-matched comparison (CNN widened to ~39k params) before
  claiming the gain is due to attention itself.

---
## Amendment 6 — capacity check (2026-12-13; after results)
Source: `results/capacity_summary.txt`. CNN widened 32 → 37 channels
(38,595 params vs L3's 38,652), same recipe, 3 training seeds.

- Widening the CNN changes its headline by −1 % to +4 % (largest at r/f 8–16).
- L3 still beats the capacity-matched CNN in **all 16 cells and on every test
  scene**. Mean gain by r/f: 0.25: 3 % · 0.5: 2 % · 1: 5 % · 2: 7 % · 4: 13 % ·
  8: 17 % · 16: 20 %. Strict 20 % rule vs the wide CNN: 0 / 16 cells (closest:
  r64/f4, min 17.9 %).
- Reading: the transformer's edge is not parameter count. It remains larger
  compute per step (~6×), which is a property of attention itself.

## L4 predictions (written before any L4 run)
L4 = L3 + 32 variogram channels (local 15×15 and scene-wide log γ at lags 1, √2,
2, 3 per band). Control L4c = L3 + 32 window-statistics channels (mean, sd, min,
max; local 15×15 and scene-wide). Sanity check done before training: scene-wide
γ(1)/γ(3) of NIR falls steadily with r/f (0.46 at 0.25 → 0.18 at 16).
P4. L4's gain over L3 is largest at r/f ≤ 2, where L3 gains least and the
    variogram separates scales best.
P5. L4 beats L4c (the gain is the variogram, not just a wider window), by at
    least 3 % in the r/f ≤ 2 cells.
P6. L4 does not pass the 20 % rule vs L3 in most cells: the transformer
    already infers much local structure from its 9×9 view.
Deviation (agreed 2026-12-13, before running): L4 and L4c use 1 training seed each,
not 3, because training-seed sd has been ≤ 0.002 for every rung so far. If any L4
verdict is within 3 points of a threshold, seeds 1–2 are added before concluding.

---
## Amendment 7 — L4 outcomes (2026-12-13; after results) — negative
Source: `results/ladder_summary.txt`. 1 training seed each (see deviation above).

- **L4 (L3 + variogram) helps in 0 / 16 cells.** Versus L3 it is roughly level at
  r/f ≤ 2 (−4.9 % to +1.8 %; 8 of 10 cells within ±2 %) and clearly *worse* at
  r/f ≥ 4 (−3.5 % to −18 %; worst at r/f 16: −18 %).
- **L4c control (L3 + window stats) is worse still:** −1 % to −42 %, unstable in
  one cell (r64/f16: −42 % mean, −75 % worst scene).
- **L4 vs L4c:** the variogram version is better in 15 / 16 cells (mean 0.5 %–22 %).
  So the variogram carries more useful information than plain window statistics,
  but adding either to the transformer makes it worse.
- P4 not supported in any useful sense: there is no gain anywhere. L4 merely does
  the least harm at r/f ≤ 2 (−5 % to +2 %).
  P5 partly: L4 beats L4c by ≥ 3 % in 5 of the 10 cells with r/f ≤ 2.
  P6 confirmed (0 / 16).
- Not near any threshold, so the extra seeds are not needed for the verdict.

### Re-analysis — what may be lacking (hypotheses, not yet tested)
H1. *Scene-level shortcut.* Half of the new channels are scene-wide constants. With
    only 80 training scenes, those take only 80 distinct values, and the model can
    use them to recognise a training scene rather than learn a general rule. The harm
    is largest at r/f ≥ 4 (r = 64 scenes), where scene-wide statistics vary most from
    scene to scene. Test: L4 with the 16 local channels only.
H2. *Redundancy.* The 9×9 attention already sees the local structure that a 15×15
    variogram summarises, so the clue adds noise rather than information. Test: if
    local-only L4 is still ≤ L3, the clue is redundant for this model.
H3. *Wrong place for the clue.* Geostatistics may help more as a prior than as an
    input, e.g. variogram-informed attention bias. That is a different model.

---
## Amendment 8 — shifted-generator settings as run (2026-12-13; before results)
Implements Amendment 2. Endmembers × per-band sensor gain U(0.88, 1.12)
(drawn: 0.923, 1.034, 0.992, 0.969) × per-class jitter U(0.95, 1.05), rng 2026.
Tree and grass share one jitter row: with independent rows the tree–grass gap
shrank 41 % (0.057 → 0.034), which breaks the pre-registered "gap kept similar".
With the shared row the gap is 0.0545 (−4 %). Resulting changes per band: −9 % to
+6 %. Illumination sd 0.12, PSF 0.7, SNR 50, patch multipliers (0.8, 1.5, 1.0, 1.5).
New scene seeds (never used before). FCLS+shade keeps the original endmembers.
Models: seed-0 FCLS+shade, RF, MLP, L1, L2 retrained exactly as before, and the
three saved L3 models. Settings in `data_shift/shift.json`.

---
## Amendment 9 — shifted-generator outcomes (2026-12-13; after results) — models not robust
Sources: `results/shift_summary.txt`, `results/shift_headline.png`, `results/shift_ablation.txt`.

**Pre-registered criterion: a spatial rung's gain is robust only if it still beats
the best spectral rung on shifted scenes. Result: it does not.** On shifted
scenes the CNN loses to the best spectral method in 16/16 cells (−25 % to −56 %),
L3 in 16/16 cells (−5 % to −26 %). All models degrade badly: tree+grass error
rises from 0.04–0.21 to 0.29–0.47 (FCLS+shade ×1.4–2.4, RF ×2.8–4.2,
MLP ×3.4–5.0, L1 ×2.1–4.5, CNN ×4.3–8.6, L3 ×3.5–8.8). L1 (RF + neighbourhood)
is the most robust learned model; random forests cannot extrapolate beyond
their training range, which limits damage.

**Ablation (each shift component alone; FCLS+shade and the 3 saved L3 models;
mean over 16 cells; trivial = always predict the training mean fractions, 0.273):**
| component              | FCLS+shade | L3    |
|------------------------|-----------:|------:|
| none (new seeds only)  | 0.188      | 0.078 |
| endmembers only        | 0.320      | **0.381** (worse than trivial) |
| illumination 0.12 only | 0.208      | 0.079 |
| PSF 0.7 only           | 0.203      | 0.116 |
| SNR 50 only            | 0.206      | 0.116 |
| patch sizes only       | 0.180      | 0.074 |
| all                    | 0.334      | 0.384 |

Reading:
- The break is **spectral calibration**: per-band changes of −9 % to +6 %, with the
  tree–grass gap kept, push the learned models below a trivial predictor. With
  4 bands the tree–grass gap is ~0.05 reflectance, so a few-percent gain shift
  moves a pixel half-way across it.
- The **spatial clue generalises**: new patch sizes leave L3 unharmed (0.074 vs
  0.078). Stronger blur and noise cost about 50 % each, but L3 stays far below FCLS.
- So the critique "the models only learned the generator" is half right: they
  learned the generator's *calibration*, not its *spatial structure*.
- Remedy to test (not yet run): radiometric augmentation in training (random
  per-band gains), and/or per-scene band normalisation of inputs.

---
## Amendment 10 — remedy test plan (2026-12-13; before results)
Radiometric augmentation: in training, raw reflectance × random per-band gain
U(0.85, 1.15) (per sample for MLP, per crop for CNN/L3), deliberately wider than
and independent of the shift test's U(0.88, 1.12). Quick test: MLP and CNN (seed 0),
then L3 if they recover. Success = spatial model beats best spectral model on
shifted scenes again, while losing ≤ 10 % on original scenes.

---
## Amendment 11 — L4 diagnostic: local-only variogram (2026-12-13; after results)
L4L = L3 + the 16 local variogram channels only (no scene-wide channels), seed 0,
compared with L3 seed 0 (like with like). Mean change vs L3 by r/f:
0.25: 0 % · 0.5: −1 % · 1: 0 % · 2: +0.3 % · 4: −1 % · 8: −9 % · 16: −14 %.
(Full L4 on the same basis: −1 to −2 % at r/f ≤ 2, −7 %, −14 %, −20 %.)
Helps (20 % rule): 0/16.

- **H1 partly supported:** removing the scene-wide channels removes the harm at
  r/f ≤ 4 and reduces it at r/f 8–16. The scene-wide constants were a liability.
- **H2 supported:** even local-only, the variogram adds nothing for the
  transformer. Its 9×9 attention already captures the local structure that a
  15×15 variogram summarises. At r/f 8–16 the extra inputs still cost 9–14 %.
- Conclusion for the ladder: as an *input feature to an attention model*, the
  semivariogram is redundant. H3 (variogram as a prior inside attention) remains
  untested. An open, cheaper question: whether variogram features help models that
  cannot learn spatial structure themselves (e.g. the RF in L1).

---
## Amendment 12 — remedy outcomes: radiometric augmentation ±15 % (2026-12-13; after results)
Source: `results/aug_summary.txt`. Seed 0.

| r/f | MLP orig | MLP+aug orig | MLP+aug shift | CNN orig | CNN+aug orig | CNN+aug shift | best spectral shift* |
|-----|---------:|-------------:|--------------:|---------:|-------------:|--------------:|---------------------:|
| 0.25 | 0.113 | 0.099 | 0.116 | 0.083 | 0.085 | 0.128 | 0.116 |
| 1    | 0.120 | 0.216 | 0.254 | 0.100 | 0.111 | 0.194 | 0.254 |
| 2    | 0.117 | 0.247 | 0.277 | 0.090 | 0.111 | 0.176 | 0.277 |
| 4    | 0.098 | 0.229 | 0.254 | 0.068 | 0.092 | 0.159 | 0.254 |
| 16   | 0.071 | 0.214 | 0.231 | 0.053 | 0.074 | 0.167 | 0.231 |
*min over FCLS+shade, RF, MLP, MLP+aug (MLP+aug is best on shift).

- **Pixel-only model + augmentation:** robust to the shift, but loses most of its
  skill on original scenes at r/f ≥ 1 (0.07–0.12 → 0.21–0.25). With gains of
  ±15 %, a tree pixel can look like a grass pixel; the spectrum alone can no
  longer separate them.
- **CNN + augmentation:** shift error falls from 0.42–0.47 to 0.13–0.19. It beats
  the best spectral method (MLP+aug included) on every shifted scene in 15/16
  cells, and by ≥ 20 % in 13/16 (mean gain 24–37 % at r/f ≥ 1). It still loses
  at r/f = 0.25 (−11 %).
- **Price on original scenes:** +2 % (r/f 0.25) to +40 % (r/f 16). That fails the
  "≤ 10 % cost" part of the Amendment 10 criterion at r/f ≥ 1.
  → **Partial success.**
- Reading: **when calibration cannot be trusted, spatial context carries the
  unmixing.** Spectral-only models either trust calibration (fragile) or give it
  up (inaccurate); the CNN gives it up and recovers most of the accuracy from
  neighbourhood shape. This strengthens the case for spatial clues in low-cost
  4-band unmixing.
- Next: L3 + augmentation; a milder augmentation (±8 %) to map the trade-off.
Plan (2026-12-13, before results): L3 + augmentation ±15 % (seed 0), and CNN with
milder augmentation ±8 % (seed 0) to map the robustness/accuracy trade-off.

### Amendment 12b — CNN with milder augmentation ±8 % (2026-12-13; after results)
- Shift robustness almost the same as ±15 %: shifted error 0.13–0.20 (±15 %: 0.13–0.19).
- Cost on original scenes about halved: +2 % to +24 % (±15 %: +2 % to +40 %).
  Still above the ≤ 10 % criterion at r/f ≥ 2 (+16 % to +24 %); within it at r/f ≤ 1.
- Beats the best spectral method on every scene in 16/16 cells on original scenes
  and 15/16 on shifted scenes (≥ 20 % in 12/16 shifted); loses only at r/f 0.25.
- Reading: most of the robustness comes from mild augmentation; the larger range
  mostly costs accuracy. The remaining price at r/f ≥ 2 is the information that
  absolute calibration carries when it *can* be trusted.

---
## Amendment 13 — L3 + augmentation ±15 % (2026-12-13; after results)
Seed 0; compared with L3 seed 0 and CNN+aug seed 0 (like with like).

| r/f | CNN orig | L3 orig | L3+aug orig | CNN+aug shift | L3+aug shift | best spectral shift |
|-----|---------:|--------:|------------:|--------------:|-------------:|--------------------:|
| 0.25 | 0.083 | 0.080 | 0.084 | 0.128 | 0.125 | 0.116 |
| 1    | 0.100 | 0.096 | 0.105 | 0.194 | 0.196 | 0.254 |
| 2    | 0.090 | 0.084 | 0.096 | 0.176 | 0.172 | 0.277 |
| 4    | 0.068 | 0.059 | 0.073 | 0.159 | 0.150 | 0.254 |
| 16   | 0.053 | 0.041 | 0.052 | 0.167 | 0.134 | 0.231 |

- **L3+aug on original scenes ≈ the un-augmented CNN** (0.052–0.105 vs 0.053–0.101):
  the robust transformer costs about what attention gained. Its cost against
  un-augmented L3 is +4 % to +28 %.
- **On shifted scenes** it beats the best spectral method on every scene in
  15/16 cells (≥ 20 % in 12/16; mean gain 23–43 % at r/f ≥ 1); loses at r/f 0.25.
- **L3+aug vs CNN+aug:** level at r/f ≤ 2 on shifted scenes (−2 % to +2 %);
  better at r/f 4–16 (6 %, 17 %, 19 %). On original scenes better at every r/f
  (1 % to 31 %; ≥ 20 % in 3/16 cells). Attention's edge again concentrates where
  features span ≥ 4 pixels.
- Caveat: augmented models are single-seed.

---
## Amendment 14 — real-data check: design and predictions (2026-12-13; before results)
Data: Chesapeake Land Cover (LILA), 4 Maryland validation tiles, NAIP 1 m
(R,G,B,NIR → reordered B,G,R,NIR, DN/255) + 1 m labels. Licence as read on the
LILA page: NAIP public domain; labels require credit and citation of Robinson et
al., CVPR 2019. Conservancy's own terms not yet confirmed (page 404) — must be
checked before publication.
Classes: tree = canopy (2), grass = low vegetation (3), soil = barren + impervious
(4, 5, 6), water (1). Coarse pixels f ∈ {4, 8, 16, 32} m, same sensor model as the
synthetic study (box + Gaussian PSF 0.5 f). Fractions from 1 m labels.
Folds (geographic hold-out): A test m_3807526_se (rural, ~38.9°N), B test
m_3907650_se (most built-up); train on the other 3 tiles each time. Tiles were
flown separately, so calibration differs between them for real.
Models (seed 0): FCLS+shade (endmembers = mean of pure f=4 training pixels), RF,
MLP, CNN, CNN+aug (±8 %), L3, L3+aug (±8 %). Same recipe as synthetic.
Evaluation: the same random 40,000 valid pixels per test image (all if fewer),
excluding a 4-pixel border. Headline = tree+grass RMSE on mixed pixels.
Predictions:
R1. CNN and L3 beat the best spectral method on held-out tiles at f ≥ 8.
R2. L3 ≤ CNN error at most f.
R3. Augmented models beat their un-augmented versions on held-out tiles
    (real calibration differs between flights).
R4. Mixed pixels are fewer than in the synthetic grid (4–57 % vs 10–100 %).
    Real features are mostly large relative to the pixels.

---
## Amendment 15 — real-data outcomes (2026-12-13; after results)
Sources: `results/real_summary.txt`, `results/real_headline.png`. Seed 0, 2 folds.
Mixed pixels in evaluation samples: fold A 1,659–4,982 per f; fold B 7,075–16,965.

Headline (tree + low-veg RMSE, mixed pixels):
| fold | f | best spectral | CNN | CNN+aug8 | L3 | L3+aug8 |
|------|---|---:|---:|---:|---:|---:|
| A rural | 4 | 0.361 | 0.347 | **0.337** | 0.362 | 0.348 |
| A rural | 32 | 0.289 | **0.254** | 0.266 | 0.368 | 0.270 |
| B built-up | 4 | 0.331 | 0.309 | 0.305 | 0.311 | **0.303** |
| B built-up | 32 | 0.241 | 0.225 | 0.220 | 0.216 | **0.207** |

- **Real data is much harder.** Errors are 0.21–0.37 on mixed pixels, against
  0.04–0.12 synthetic. Tree canopy looks like darker low vegetation, with nearly
  the same spectral shape (pure-pixel means: tree ≈ 0.73–0.91 × low-veg per band, i.e. 9–27 % darker).
  Brightness confounds them, and 1 m labels, shadows and flight differences add noise.
- **R1 partly confirmed.** At f ≥ 8 the CNN beats the best spectral method in
  both folds (+5 % to +13 %). L3 does in fold B (+10 % to +14 %) but not in fold A
  (−5 % to −27 %). Every augmented spatial model beats spectral at every f and fold
  (+4 % to +17 %). None reaches the 20 % rule; spatial gains on real data are
  about half the synthetic ones.
- **R2 mixed.** In fold B, L3 ≈ CNN and L3+aug8 is the best model at every f
  (1–6 % better than CNN+aug8). In fold A, CNN+aug8 is best at f 4–16 by 1–3 %,
  and plain CNN at f 32.
- **R3 confirmed (15 of 16 comparisons).** Augmentation helps L3 in 8/8 and the
  CNN in 7/8. Fold A shows the real calibration effect: plain L3 has 0.37–0.45 error
  over all pixels, L3+aug8 0.18–0.26. This is the synthetic "shift" finding
  reappearing in real flights.
- **R4 confirmed.** 4–57 % mixed, against 10–100 % in the synthetic grid.
- Reading: the direction of every synthetic finding holds on real data, but the
  size shrinks. Spatial clues help (+4 % to +17 %) and calibration robustness is
  essential (un-augmented L3 fails on one tile). Attention's edge over convolution
  is small and depends on the tile.
- Limits: 4 tiles from one state, 1 seed, 2 folds; NAIP DN (not reflectance);
  1 m labels are themselves model outputs with errors. Not a benchmark; a sanity check.
