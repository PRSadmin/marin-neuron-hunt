# Does the logit lens predict the next token better in deeper layers? A depth sweep over random Marin 32B neurons

Task: marin-neuron-atlas #63 (copy of #34, "Use Existing Lenses"). Pre-registered in [DESIGN.md](DESIGN.md)
(Experimentation Wizard session `ds_nexlr52IVVeKROv3vU0kqC`); changes after finalize are under its Deviations.

## Question

Take MLP neurons at random across all 64 layers. Look at the positions where a neuron fires strongly. The neuron's
logit lens ranks every token in the 128,256-token vocabulary. Ask where in that ranking the token that actually comes
next falls. Does that ranking rise with depth? The answer is meant to show which layers a fitted lens (task #35) is
most needed for.

## Result

**A positive association with depth is found in every analysis. Whether it amounts to at least 1 percentile point,
our pre-registered minimum, is unresolved, because the high-recovery check has too few deep-layer poles.** By the
design's rule, the verdict is therefore inconclusive. Stage 2 is the final stage, so the investigation is complete.

Task #63 is open-ended (it asks contributors to pick a lens and a question). The question, the 1-point minimum and
the verdict rule are ours, fixed in DESIGN.md before any data was read. "Inconclusive" refers to that pre-registered
claim: for random neurons, excess over shuffled positions is positively rank-correlated with layer across layers
16–63, **and** its fitted median rises by at least 1 point from layer 16 to layer 60, on all kept poles and on both
sensitivity subsets.

- **Established:** the positive rank correlation, in all three analyses (table below), and, on all kept poles, a
  rise of 1.85 points [1.49, 2.29].
- **Unresolved:** only the size condition, and only on the high-recovery subset. The check exists because the sparse
  tier loses more firings in the deepest layers. In layers 60–63 the subset keeps 5–20 poles per layer, too few to
  settle whether the ≥ 1-point rise survives (−4.77 [−6.86, 3.27]).

| Stage 2, excess over shuffled positions | Rise, layer 60 − 16 (pp) [95% CI] | Rank correlation [95% CI] | Verdict |
|---|---|---|---|
| All kept poles (6,132) | 1.85 [1.49, 2.29] | 0.131 [0.110, 0.151] | holds |
| High recovery only (recovery ≥ 0.617) | −4.77 [−6.86, 3.27] | 0.107 [0.073, 0.137] | inconclusive |
| Document-concentrated poles left out | 1.85 [1.49, 2.28] | 0.131 [0.110, 0.151] | holds |

The curve is not a steady climb: it dips in the 20s and recovers after about layer 38 (see Shape). Before the run,
there was no rule for a sensitivity subset this small (see Limitations).

![Stage 2 chart](results/stage2/chart.png)

*Per-layer median excess over shuffled positions with 95% intervals (teal), excess over random neurons (red,
descriptive) and informative share (grey bars, right axis). The tested layers, 16–63, are shaded. The dotted line
is the 1-point minimum.*

## Terms

- **Pole:** one side of a neuron. The + pole ranks tokens by the lens vector v = W_U · (W_down[:, i] ⊙
  final_norm.weight). The − pole ranks them by −v.
- **Firing:** a position where the pole's activation is at or above its 99.9th percentile (`pos_q999` /
  `neg_q999`). At most 500 are sampled per pole. Poles with fewer than 30 firings are excluded.
- **Percentile:** the share of the vocabulary that the pole's lens ranks below the actual next token, × 100. 50 is
  chance.
- **Shuffled positions (control 3, the primary baseline):** the pole's own lens, scored at positions where it did
  *not* fire, in the same documents. These positions are matched to the firings' positions within the document in
  16 bins of 128 tokens (Deviation 1). Nothing is permuted; the name comes from the original plan. Excess over
  shuffled positions therefore isolates the moment of firing from the documents the neuron fires in.
- **Excess:** a pole's mean percentile at its firings minus its mean percentile at the baseline positions. **ex_S**
  is over shuffled positions and decides the verdict. **ex_R** is over the lenses of 10 random same-layer neurons at
  the same firings; it is descriptive. **ex_U** is over a uniform draw of non-firing positions without position
  matching; it is descriptive.
- **Informative pole:** ex_S ≥ 5 points.
- **Recovery:** recorded firings ÷ expected firings (0.001 × positions × the share on that pole's side, about 5,000
  per pole). It is below 1 because the atlas's sparse tier keeps only the top 64 neurons per token.
- **Rise:** fitted value at layer 60 minus fitted value at layer 16. The fit is a continuous two-piece line through
  the per-layer medians, with the breakpoint chosen by least squares from layers 20 to 56. Intervals come from 1,000
  bootstrap resamples of neurons within each layer.
- **Verdict:**
  - Holds: the rise's lower bound is ≥ 1 point and the rank correlation's interval is above 0, and both sensitivity
    checks agree.
  - Refuted: the rise's upper bound is < 1 point.
  - Inconclusive: anything else.

  The Wizard's round 3 answer (q3) said "if both fail, the claim is refuted". The rule above, from DESIGN.md, is the
  one applied.

## Checks before the verdict

- **Positive control** (run before stage 1; all three needed ex_S ≥ 5): passed.

  | Pole | Firings scored | Percentile at firings | Shuffled | ex_S | ex_R |
  |---|---:|---:|---:|---:|---:|
  | L43-N22771+ | 500 | 85.61 | 21.16 | 64.45 | 41.87 |
  | L44-N12797− | 500 | 70.46 | 48.02 | 22.44 | 15.17 |
  | L49-N22962+ | 286 | 64.61 | 42.49 | 22.12 | 19.48 |

- **Lens agreement with the atlas table:** of 3,072 stage 2 neurons, 2,504 match the atlas's top 10 exactly and 2,499
  its bottom 10. 22 are below 9 of 10 on one side, all at 8. They are listed under Deviations 3 and kept in the
  analysis.
- **Retention:** 6,132 of 6,144 poles kept (12 had fewer than 30 firings, at most 2 in any layer). All 48 tested
  layers meet the retention floor, so the stage is not uninformative. No pole has a thin baseline. 12 poles are
  document-concentrated (effective documents < 10).
- **Position matching:** the matched draw follows the firings: the median position within the document is about
  890–950 for both, and about 8% of each falls in the first 128 tokens. The uniform draw sits later, at about 1,020,
  with 6% in the first 128 tokens. ex_U is within about 0.2 points of ex_S in every band of 16 layers. The matching
  changed little.

## Shape

The curve has four phases:

- **Layers 0–15 (not tested):** median ex_S is 1.4, varying from 0.6 to 2.0 by layer.
- **Layers 16–31:** ex_S falls to about 0, with a median of 0.33. At layers 18–29 the median is between −0.35 and
  0.53, and the informative share is at its lowest, about 10–15%.
- **Layers 32–47:** ex_S rises from about 1 to between 2 and 2.9. The informative share peaks at 34–38% (layers
  38–39). The two-piece fit puts its breakpoint at layer 47 [43, 50]. Layer 39 is the first tested layer whose
  interval lies above 1 point.
- **Layers 48–63:** ex_S stays around 1–2.9, with a median of 1.86. The share of informative poles is 15–32%.

Described by eye, and not part of the verdict: much of the positive rise between layers 16 and 60 looks like a
recovery from a dip in the 20s rather than a steady climb from early to late layers, and the dip makes layer 16 a low
starting point. No pre-registered test separates these shapes. The pre-registered onset layer (the first sampled
layer whose interval lies above 1) is layer 1, because layers 0–15 already sit at about 1–2 points. It is not a
useful summary of this curve.

Across poles the effect is small relative to the spread. The per-pole ex_S has an SD of 5.6 points, and 63% of kept
poles have ex_S above 0.

### Descriptive numbers (stage 2, all kept poles)

| | ex_S (primary) | ex_R |
|---|---|---|
| Rise, layer 60 − 16 | 1.85 [1.49, 2.29] | 0.98 [0.21, 2.06] |
| Rank correlation with layer | 0.131 [0.110, 0.151] | 0.040 [0.026, 0.054] |
| Breakpoint | 47 [43, 50] | 44 [39, 48] |
| Straight-line slope, per layer | 0.045 [0.038, 0.053] | 0.023 [0.009, 0.043] |
| Median, layers 16–31 / 48–63 (ratio) | 0.33 / 1.86 (5.6) | 1.11 / 1.91 (1.7) |

Medians by band of 16 layers. The percentile columns are medians over poles of the per-pole mean percentiles.

| Layers | ex_S | ex_U | ex_R | Shuffled positions pct | Base rate pct | t+0 pct | t+1 pct (firings) | t+2 pct | Median recovery | Informative share |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0–15 | 1.44 | 1.64 | 1.46 | 50.04 | 50.00 | 51.86 | 51.69 | 50.69 | 0.54 | 0.17 |
| 16–31 | 0.27 | 0.44 | 1.45 | 50.06 | 50.00 | 50.26 | 50.81 | 50.29 | 0.64 | 0.14 |
| 32–47 | 2.06 | 1.88 | 3.05 | 50.11 | 50.00 | 50.69 | 52.68 | 51.05 | 0.70 | 0.27 |
| 48–63 | 1.95 | 2.02 | 1.69 | 49.71 | 50.00 | 50.11 | 51.84 | 50.44 | 0.61 | 0.20 |

(This table takes the median across the layers in each band of the per-layer medians, so it differs slightly from the
pooled medians above.)

- **Moment of firing or documents?** The design's warning sign for a document-level effect was excess over random
  neurons rising with depth while excess over shuffled positions did not. That pattern is not seen. ex_R's rank
  correlation with layer (0.040 [0.026, 0.054]) is lower than ex_S's (0.131 [0.110, 0.151]). Its rise, 0.98
  [0.21, 2.06], has an interval that overlaps ex_S's [1.49, 2.29]; the two rises were not compared formally.
  The shuffled-positions percentile also matches the base rate pole by pole: shuffled minus base rate has a median
  of 0.02 points (SD 1.35, no pole beyond ±7) over the 6,132 kept poles, and a median between −0.03 and 0.09 in
  every band of 16 layers. So the lens scores the documents a pole fires in no better than text in general. The
  depth dependence that is seen is not explained by topic.
- **t+0 and t+2:** the lens barely ranks the token at the firing position (t+0) or two tokens ahead (t+2) above
  chance at any depth (about 50.1–51.9). On average, the "names the token after next" pattern from PR #240 is rare
  among random neurons.
- **Recovery:** recovery falls with depth (rank correlation with layer −0.25), most steeply after layer 57 (0.53 at
  58, 0.31–0.48 at 59–63). Within a layer, poles with higher recovery have *higher* ex_S (+0.27 averaged over
  layers). The pattern the design flagged as a way to fake a rise (low-recovery poles having higher excess) is the
  opposite of what is seen. Missing firings therefore do not look like the source of the rise.

## Why the high-recovery check disagrees (exploratory, not pre-registered)

This section describes the subset; it does not change the verdict. The check keeps poles at or above the median
recovery of all kept poles (0.617). Because recovery falls in the last layers, that subset nearly empties there:

| Layer | 56 | 57 | 58 | 59 | 60 | 61 | 62 | 63 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Poles in subset (of ~96) | 50 | 47 | 25 | 22 | 10 | 20 | 5 | 5 |
| Subset median ex_S | 2.71 | 0.06 | 1.08 | −0.61 | 0.77 | −2.23 | 5.32 | −25.23 |

With 5 poles, layer 63's median is −25.2. The two-piece fit runs through the per-layer medians, so it bends its
second piece to reach that value, and the fitted value at layer 60 drops below the one at 16. The breakpoint moves
to 56. The rank correlation, which uses every pole rather than per-layer medians, stays at 0.107 [0.073, 0.137].
The design set no minimum number of poles per layer for a sensitivity subset, so this verdict stands as
pre-registered.

## Stage 1 and stability

Stage 1 used 12 neurons in every 4th layer (seed 63). 383 of 384 poles were kept, and all 12 tested layers met the
floor. The verdict was inconclusive: the rise was 0.59 [−0.42, 2.22] and the rank correlation 0.109 [0.038, 0.177].
The high-recovery check (−4.79 [−19.49, 1.18]) already showed the same small-subset problem at layer 60, which had
only 3 poles in the subset. Inconclusive triggers stage 2 by design. Stage 1 results are in `results/stage1/`; its
neurons were not reused in stage 2.

Stability check, with an independent sample of 12 neurons (seed 6363) at layers 8, 24, 40 and 56:

| Layer | Main median [95% CI] | Stability median [95% CI] | Within each other's intervals |
|---|---|---|---|
| 8 | 1.27 [0.22, 2.85] | 2.39 [0.16, 4.92] | yes |
| 24 | 1.20 [−1.15, 2.85] | 0.70 [−0.06, 1.20] | no (by 0.004) |
| 40 | 2.01 [1.08, 2.84] | 2.62 [−0.87, 3.39] | yes |
| 56 | 1.04 [−0.06, 3.23] | 1.62 [0.05, 2.21] | yes |

## Limitations

- **The 1-point minimum is a judgment call.** It is not derived from what a fitted lens would need. Per-pole
  results are included so that readers can apply another threshold.
- **The high-recovery check has no minimum subset size.** Its verdict here is driven by 5–10 poles in the last
  layers (see above). Before the run, there was no rule for that case.
- **The stability check shares documents.** Both samples are scored on the same 4,883 documents, so it cannot
  separate a bias shared through those documents from genuine stability.
- **Sparse-tier leak:** firings the sparse tier did not keep cannot be excluded from the shuffled positions. This
  can only raise the baseline, so it makes the excess smaller.
- **Position matching works only to within 128 tokens.**
- **The effect is small.** Even in layers 39–50 the median excess is about 2–3 percentile points on a 0–100 scale,
  and about two thirds of random poles are not informative at any depth.

## Conclusion for task #35

Next-token agreement of the logit lens at strong firings is weakest in layers about 18–29, near zero there. It is
highest in layers about 39–50 and moderate in the last layers. For random neurons, the lens is a weak predictor
everywhere: the median excess never exceeds 3 points. So layers about 18–29 are where a fitted lens has the most
room to improve on the logit lens. This study measured only the logit lens, so it does not show how much a fitted
lens would gain there, and it does not establish the pre-registered rise with depth.

## Files

- `DESIGN.md`: the pre-registered design and its Deviations.
- `results/stage2/`: `poles.csv` (per-pole results for all 6,144 poles), `table.csv` (per layer), `verdict.json`,
  `chart.png`, `lens_match.csv`, `sample.json`.
- `results/stage1/`: the same files for stage 1. `results/stability/` and `results/positive_control/`: per-pole
  results, samples, and the comparison and pass files.
- `scripts/`: the pipeline (`sample.py`, `fetch.py`, `lens.py`, `score.py`, `report.py`, `run_layers.py`,
  `common.py`) and the pre-run feasibility checks.

Columns in `poles.csv`: `recorded` / `usable` / `scored` count the firings after each filter, and `excluded` marks
poles with fewer than 30. `pct_fire` is the t+1 percentile at firings. `pct_shuffled`, `pct_uniform` and
`pct_random` are the baselines, and `ex_S` / `ex_U` / `ex_R` the excesses. `eff_docs` and `concentrated` give
document concentration, `shuffled_n` and `thin_baseline` the baseline size, and `pos_*` / `first128_*` the position
checks.

## Reproduce

CPU only, Python 3.11 with DuckDB, NumPy, pandas, PyArrow and Matplotlib. Data: `Station-house/marin-32b-neuron-atlas`
at `6402b9eb747e285b2809d0c51a1b1b8bc2da27a8` (`pilot/fineweb-10m-sparse`). Weights:
`marin-community/marin-32b-base@f19b346615212ff9a6d92c10861a9cdb100cbf97`, read by HTTP range request. The
unembedding (2.6 GB) is cached in `out/weights/`. From this directory:

```bash
# positive control
python scripts/sample.py --seed 63 --poles 43:22771:+,44:12797:-,49:22962:+ -o out/positive/sample.json
python scripts/fetch.py  out/positive/sample.json -o out/positive/firings/
python scripts/lens.py   out/positive/sample.json -o out/positive/lens/
python scripts/score.py  out/positive/sample.json out/positive/firings/ out/positive/lens/ -o out/positive/results.parquet
python scripts/report.py out/positive/results.parquet -o out/positive/ --positive-control

# stage 1 (run_layers.py gives the same results as running fetch, lens and score over the whole sample)
python scripts/sample.py --seed 63 --per-layer 12 --layers 0:64:4 -o out/sample.json
python scripts/run_layers.py out/sample.json out
python scripts/report.py out/results.parquet -o out/ --sample out/sample.json --lens-match out/lens/match.csv

# stability sample, compared with stage 1
python scripts/sample.py --seed 6363 --per-layer 12 --layers 8,24,40,56 -o out/stability/sample.json
python scripts/run_layers.py out/stability/sample.json out/stability
python scripts/report.py out/results.parquet -o out/ --sample out/sample.json --compare out/stability/results.parquet

# stage 2: about 36 GB read, one layer at a time; rerunning resumes from the last scored layer
python scripts/sample.py --seed 6364 --per-layer 48 --layers 0:64:1 -o out/stage2/sample.json
python scripts/run_layers.py out/stage2/sample.json out/stage2
python scripts/report.py out/stage2/results.parquet -o out/stage2/ --sample out/stage2/sample.json \
  --lens-match out/stage2/lens/match.csv
```

Analysis code and write-up prepared with Claude Code (Claude Opus 5.5) assistance.
