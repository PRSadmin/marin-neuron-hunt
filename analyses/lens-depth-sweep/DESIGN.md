# Where does the logit lens start to speak? A depth sweep over random Marin 32B neurons

Task: marin-neuron-atlas #63 (copy of #34, "Use Existing Lenses"). Lens: the logit lens, the only lens for Marin 32B
so far, used over the full vocabulary (recomputed from the weights; the atlas table stores only its top and bottom
10). Extends PR #240, #256 and #267, which all used neurons chosen because they already had explanations or
lens-picked steering targets.

## Claim

For randomly sampled MLP neurons, how highly the logit lens ranks the token that comes right after a strong firing
rises with depth across layers 16–63. Measured as excess over shuffled positions (below), which holds the pole's lens
and documents fixed so that topic and token frequency cancel: per-pole excess is positively rank-correlated with
layer, and the rise in the median from layer 16 to layer 60 is at least 1 percentile point. If this holds, we would
know which layers a fitted lens (task #35) is most needed for, instead of guessing from one neuron (L38-N6175 in PR
#240).

The question is whether the lens depends on depth globally, at the moment of firing. Excess over random neurons is
also reported, as description: it mixes that timing with which documents a neuron fires in. If it rises with depth
while excess over shuffled positions does not, the depth dependence is at the level of documents (the lens tokens are
common in the documents deep neurons fire in), not at the moment of firing. The corpus base rate then says whether
that is topic (shuffled-position percentile well above the base rate) or plain token frequency (close to it).

**Why layers 16–63.** The test sweeps every sampled layer from 16 to the last, so it uses the whole curve and makes
no assumption about where a change happens. Layers 0–15 are sampled and shown but not counted: they are furthest from
the output, the lens is expected to score near 0 there, and including them would make the trend look steeper than it
is in the rest of the model.

**Why the full ranking.** The first version scored a hit when the next token was in the lens's stored top 10. A
pre-run check on off-sample neurons (Data) found that most random poles never hit at all, so the median was 0 at
every layer and the test could only come out refuted, whatever the lens did. Scoring where the lens ranks the actual
next token among all 128,256 tokens gives every firing a value.

**Expected size.** No earlier PR reports a figure on this scale. The pre-run check (Data) gives its scale on
off-sample layers. A rise below 1 percentile point would not be worth a fitted-lens decision either way; the number
was chosen with that check in view, as calibration, and is fixed here.

## Stages

- **Stage 1 (this PR):** 12 neurons in every 4th layer (0, 4, 8, …, 60): 16 layers × 12 neurons × 2 poles = 384
  poles. The test uses the 12 sampled layers from 16 to 60 (up to 288 poles). Everything below (metric, controls,
  filters, verdict rule) applies as written.
- **After stage 1:**
  - **Refuted:** the investigation ends and the verdict is refuted. A sweep with 16× the neurons would only narrow
    an interval that already sits entirely below 1 point.
  - **Pass or inconclusive:** stage 2 runs and gives the final verdict, with the same rules. A stage 1 pass is
    reported but is not the final verdict.
  - **Uninformative** (too few poles kept; see Noise): stage 1 neither decides the verdict nor triggers stage 2 by
    itself. The cause is investigated and written under Deviations before anything else runs.
- **Stage 2 (follow-up task):** the full sweep, 48 neurons in each of the 64 layers (6,144 poles), drawn fresh with
  seed 6364 so it is an independent sample; stage 1 neurons are not reused or pooled. Anything learned in stage 1 that
  changes the stage 2 plan (other than bugs) goes under Deviations before stage 2 starts.

## Unit and metric

- **Unit:** one neuron-pole (a neuron's positive or negative side). Stage 1: 12 neurons per layer in layers 0, 4, …,
  60, 384 poles, sampled uniformly without replacement per layer with NumPy seed 63, fixed before any data is read.
- **Firings:** token positions where `s · a ≥` the pole's q999 threshold (`pos_q999` / `neg_q999` from
  `pole_stats`), with `a = gate · sigmoid(gate) · up` and `s = ±1`. At most 500 firings per pole, sampled with seed
  63. Poles with fewer than 30 recorded firings are excluded from the headline numbers and counted separately.
  `pos_q999` is the 99.9th percentile of the neuron's positive values over all ~10M tokens, and `neg_q999` the same
  for the magnitude of its negative values (atlas dataset card, `pole_stats.parquet`).
- **Lens:** for neuron i, the vector v_i = W_U · (W_down[:, i] ⊙ final_norm.weight) over all 128,256 tokens, the
  atlas's own definition, recomputed from the model weights. The + pole ranks tokens by v_i (high = promoted), the −
  pole by −v_i. Its top and bottom 10 are compared with the atlas `logit_lens` table for every sampled neuron and
  reported; a neuron with fewer than 9 of 10 in common on either side is listed under Deviations.
- **Percentile:** for a firing, the lens percentile of the token that actually came next (`token_idx + 1`, same
  document): the share of the vocabulary the pole's lens ranks below it, × 100. 100 = the lens's top token, about 50 =
  the middle. A pole's **score** is the mean percentile over its scored positions.
- **Excess**, per pole, in percentile points, measured two ways on the same firings:
  - **Excess over shuffled positions** = mean percentile at firings − mean percentile at control 3's positions.
    **This is the primary measure**: the verdict uses it alone.
  - **Excess over random neurons** = mean percentile at firings − mean percentile of the same next tokens under the
    lenses of control 1's 10 neurons. Reported as description (see Claim).

  Per layer, for both: the median over poles with its interquartile range, and the share of poles that are
  **informative** (excess ≥ 5 percentile points). The informative share is descriptive only: it does not enter the
  verdict, and a disagreement between it and the median is described, not used to override the verdict. It is
  reported whatever it shows, including when the median rises by more than 1 point and the share stays flat; it
  shows whether the lens works for more neurons in later layers.
- **Secondary (descriptive, same firings):** the mean percentile of the token at the firing position (t+0) and two
  tokens ahead (t+2), to measure how common the "names the token after next" pattern from PR #240 is. t+0 measures
  whether the lens promotes the token the neuron fires on; it carries no information about position in the document
  and is not used as evidence about the control 3 position limitation or to change the verdict.

## Controls

1. **Random same-layer neurons:** for each pole, the lenses of 10 neurons drawn at random from **all 27,648 neurons
   in the same layer** (not only the sampled ones), with the same sign, seed 63, scored at *this* pole's firing
   positions. The pole's own neuron is excluded, leaving a pool of 27,647 in every layer. `score.py` asserts the
   exclusion before scoring. This is CONTRIBUTING's random-neuron control and the one PR #240 used. It is
   descriptive only: no pattern in it, including disagreement with control 3, changes the verdict.
2. **Corpus base rate:** the pole's mean lens percentile over all next tokens in the 10M-token corpus, i.e. what its
   lens scores at positions drawn from anywhere. Not subtracted; reported per layer next to control 3 to tell topic
   from plain token frequency.
3. **Shuffled positions (primary baseline):** the pole's own lens scored at 500 random non-firing positions in the
   same documents as its firings. It differs from the treatment only in position, so it separates "the neuron
   fires in documents about X" from "the neuron fires right before X".
   - **Non-firing position:** one where the pole's activation is below its threshold. All recorded firings above
     threshold in those documents are excluded, not only the up-to-500 sampled ones, and so is each document's last
     token (it has no next token).
   - **Fewer than 500 usable positions:** all available positions are used, and the pole is flagged as having a thin
     baseline. The count and the flag are reported per pole and per layer; the flag does not affect the verdict.
     With 2,048-token documents this needs a pole to fire on over three-quarters of its documents' tokens, and such
     poles are already covered by the document-concentration check below.
   - **Known leak:** firings the sparse tier did not keep cannot be excluded, so a few true firings can enter the
     baseline. This can only raise the baseline and shrink the excess, so it makes a pass harder, not easier.
   - **Known limitation, position within the document:** the 500 positions are drawn uniformly over the documents'
     non-firing tokens. Nothing in the sampling matches them to where firings fall (e.g. near a document's start or
     after punctuation), so a pole that fires at particular places can get excess from position as well as from its
     lens, and a depth trend in that preference would show up in the trend. This is not corrected.

If the lens carried no information about the moment of firing, excess over shuffled positions would be about 0 at
every layer.

**Document concentration.** Control 3 draws from the documents a pole fires in, so a pole whose firings sit in a few
documents gets a baseline dominated by those documents' vocabulary. For every pole, the **effective number of
documents** over its sampled firings is computed as 1 / Σ p_d², where p_d is the share of the pole's sampled firings
in document d (3 documents with equal shares give 3; 100 documents with one holding 90% give about 1.2). A pole is
**document-concentrated** if this is below 10; the threshold is fixed here, before any activation is read. The share
of concentrated poles is reported per layer, and the verdict is reported with and without them (see Readout).

## Data

- `Station-house/marin-32b-neuron-atlas` at revision `6402b9eb747e285b2809d0c51a1b1b8bc2da27a8`, prefix
  `pilot/fineweb-10m-sparse`. Model `marin-community/marin-32b-base@f19b346615212ff9a6d92c10861a9cdb100cbf97`
  (activations computed in bf16; weights stored as float32), 4,883 FineWeb documents of 2,048 tokens each,
  10,000,384 tokens.
- **Model weights for the lens:** `lm_head.weight` [128,256 × 5,120], `model.norm.weight` and each sampled layer's
  `mlp.down_proj.weight` [5,120 × 27,648], read from the model's safetensors shards by HTTP range request. The
  unembedding (2.6 GB) is cached in `out/weights/`; each `down_proj` (566 MB) is streamed, the needed columns kept,
  and the rest discarded.
- Local copies: `summaries/logit_lens.parquet` (118,835,713 bytes, the same file PR #267 checksummed),
  `pole_stats`, `neuron_scale`, `tokens`, `docs`. Activations are read remotely from `sparse/layer=XX/` with DuckDB,
  one query per sampled layer (16 in stage 1), only for the sampled neurons and controls.
- **Known bias:** the sparse tier keeps only the 64 largest neurons per token (by `|act| / scale`), so a firing set is
  a lower bound and weakly firing neurons can lose positions. This loss may differ by depth and could create a depth
  trend on its own, so it is measured:
  - **Recovery rate** per pole = recorded firings above threshold ÷ expected firings. `pole_stats` is computed over all
    tokens (`n` ≈ 10M per neuron), and `pos_q999` / `neg_q999` are the 99.9th percentiles of that side's values, so
    expected = 0.001 × `n` × `frac_pos` (+) or × (1 − `frac_pos`) (−). The percentiles are upper edges of 256-bin log
    histogram bins (≈ 8% resolution), so expected is an overestimate and the recovery rate is a lower bound. Read it
    for comparing layers, not as an absolute share.
  - Per layer, the median recovery rate is reported.
  - **Sensitivity check:** the verdict is re-run using only poles at or above the median recovery rate of all poles
    in the stage. If it gives a different verdict, both are reported and the result is inconclusive.
  - **When recovery could explain the trend:** losing weak firings leaves a pole's strongest ones, which can raise
    its excess, so a recovery gradient could fake a rise only if recovery falls with depth **and** poles with lower
    recovery have higher excess within the same layer. Both rank correlations are reported (recovery vs layer;
    excess vs recovery within layer, averaged over layers). No recovery-rate threshold is set: whether recovery
    explains the trend is decided by the sensitivity check above, not by the size of the gradient.
- **Pre-run check (not part of the test):** recorded vs expected firings for 6 random neurons (seed 2026) in each of
  layers 18, 30, 42 and 54, none of which is a stage 1, stability or pilot layer; only firing counts were read, no
  lens scores (`scripts/feasibility_recovery.py`). Expected firings above q999 are about 5,000 per pole at every depth
  (5th–95th percentile about 4,200–5,800 over all poles in `pole_stats`). 47 of 48 poles kept 204–4,931 firings; one
  (L54-N9366−, a neuron negative 97% of the time) kept 0. Median recovery was about 64%, 65%, 75% and 60% by layer,
  with most variation between poles, not layers; too few neurons to rule out a modest depth trend.
- **Pre-run check of the first metric (not part of the test):** 12 random neurons (seed 2027) in each of layers 18, 30,
  42 and 54, scored with the stored top-10 hit rule (`scripts/feasibility_excess_spread.py`). 76 of 96 poles never
  hit; the median excess was 0.0 pp at every layer, and 1 pole of 96 was informative. This is why the metric changed.
- **Pre-run check of the full ranking (not part of the test):** the same neurons, firings and draws, scored with the
  full ranking (`scripts/feasibility_lens_rank.py`). The recomputed lens matched the atlas table in 38 of 48 neurons
  exactly on the top 10 (9 of 10 for the rest) and 33 of 48 on the bottom 10 (9 of 10 for the rest). Median excess over
  shuffled positions was 0.9, 2.9, 2.5 and 2.3 percentile points at layers 18, 30, 42 and 54, with per-pole SD 3.9–8.6
  and 54–79% of poles above 0. These layers are outside the test, but the curve's rough scale has been seen; the 1
  point minimum was set with it in view.
- **Filters, in order:** (1) firings must have a next token in the same document (drops the last token of each
  document); (2) firings above the pole's q999 threshold only; (3) at most 500 per pole; (4) poles with fewer than 30
  firings left out of the headline numbers. The count after each filter is reported per layer. No other cleaning.
- No model is trained, so there is no train/test split; the lens is computed from fixed weights, and the only fits
  are the summary curves under Readout. The
  neuron sample and all thresholds are fixed by seed before any activation is read.

## Noise

- 1,000 bootstrap resamples over neurons within each layer (a neuron's two poles move together). Each resample
  recomputes the per-layer medians and informative shares, the rank correlation, and the two-piece fit (its rise and
  breakpoint), giving 95% intervals for all of them. Same resamples for both excess measures and both sensitivity
  checks.
- Stability check: a second, independent sample of 12 neurons (seed 6363) for layers 8, 24, 40 and 56 (all in the
  stage 1 set); the two medians should fall within each other's intervals. **Limitation:** both samples are scored on
  the same 4,883 documents, so the check shows the result does not depend on which neurons were drawn, but nothing in
  the design separates a bias shared through the same documents from genuine stability. This is reported as a
  limitation.
- The smallest effect treated as real: a 1 percentile point difference in median excess.
- **Retention floor:** a tested layer (16, 20, …, 60) is **thin** if fewer than 12 of its 24 poles pass the
  30-firing filter. Thin layers stay in the analysis and are marked in the table and chart. Stage 1 is
  **uninformative** if fewer than 10 of the 12 tested layers meet the floor (at most N − 2 thin layers allowed, with N
  = 12). Stage 2 uses the same rule with its own counts: half of each layer's poles, in at least N − 2 of its 48
  tested layers. The pre-run check above suggests about 2% of poles will drop.
- **Expected precision (simulated before the run):** with the per-pole SD seen off-sample (about 4–9 points), a
  straight-line truth, and the per-layer medians, two-piece fit and bootstrap above, the stage 1 interval on the rise
  is about ±2.5 to ±5 points. Stage 1 therefore gives a lower bound above 1 point reliably only if the true rise is
  roughly 5 points (low SD) to 9 points (high SD), and rarely refutes; in practice it mostly decides whether stage 2
  runs. Stage 2 (48 layers × 96 poles) narrows the interval to about ±0.7 to ±1.6 points.
- Each sampled layer has at most 24 poles in stage 1, so per-layer intervals are wide. The verdict rests on all poles
  in layers 16–60 together (up to 288); per-layer numbers, the breakpoint and the onset layer are descriptive.
- **Pilot (does not count):** 8 neurons in layers 8, 40 and 60 (all in the stage 1 set), run end-to-end to check
  joins, thresholds, document boundaries and timing. Its numbers are not reported and do not change the plan except
  for bugs, which go under Deviations.
- **Positive control (runs with the pilot, before stage 1):** three poles that earlier PRs showed reliably predict
  the next token at their firings, run through the same pipeline (q999 firings, lens, percentile, control 3):
  L43-N22771+ (`" so"`), L44-N12797− (`" least"`) and L49-N22962+ (`" alone"`). In PR #240 the next token was in their
  lens top 10 at 82.4%, 36.7% and 20.6% of firings, against 0.2%, 0.1% and 0.0% for random same-layer neurons, and in
  PR #256 the excess survived matching the two preceding tokens in both document splits. L44-N12797− also checks the
  − pole ranking (by −v_i).
  - **Pass:** each of the three has excess over shuffled positions of at least 5 percentile points (informative).
    All three must pass before stage 1 runs. With 500 firings and 500 shuffled positions, chance alone moves one
    pole's excess by about ±2 points, and the earlier hit rates imply excess well above 5.
  - **Fail:** any failure is investigated before stage 1 runs (a bug, or the q999 threshold differing from the
    earlier PRs' thresholds); what is found and fixed goes under Deviations, and the control is rerun. The three
    poles' results are reported in the write-up whether or not they pass. They are not part of the sample or the
    verdict; if one is drawn by the random sample anyway, it is scored there as usual.

## Readout

Everything below is reported whatever the result. Only the rank correlation and the rise of excess over shuffled
positions decide the verdict; the rest is description.

1. A chart of per-layer median excess over shuffled positions (with 95% intervals) against layer, with excess over
   random neurons and informative share drawn on the same axes.
2. A table per sampled layer (16 rows in stage 1): poles kept, poles dropped (< 30 firings), median firings, median
   recovery rate, share of document-concentrated poles, share of poles with a thin baseline, whether the layer is
   thin, lens agreement with the atlas table, median excess over shuffled positions and over random neurons (each
   with interquartile range), the control 3 mean percentile next to the corpus base rate, informative share, and the
   t+0 / t+1 / t+2 mean percentiles.
3. **Verdict numbers**, for excess over shuffled positions, on all kept poles and again for each sensitivity check
   (high-recovery poles only; document-concentrated poles left out):
   - **Rank correlation:** Spearman correlation between layer and per-pole excess over all kept poles in layers
     16–60, with its 95% interval.
   - **Rise:** from a continuous two-piece linear fit to the per-layer median excess at layers 16–60. The breakpoint is
     chosen by least squares over every integer layer from 20 to 56, as part of the fit, not by eye. Rise = fitted
     value at layer 60 − fitted value at layer 16, with its 95% interval.
4. **Descriptive numbers:** the same two numbers for excess over random neurons; the breakpoint and its interval; a
   straight-line fit (slope per layer); the median excess in layers 16–31 and 48–63 and their ratio; and the t+0 /
   t+2 pattern by layer.
5. The first sampled layer where the lower bound of the median-excess interval exceeds 1 point ("onset layer"). This is
   approximate: in stage 1 it is known only to within 4 layers (the onset lies between that layer and the sampled
   layer before it), and it rests on at most 24 poles per layer. It is not part of the verdict.
6. A plain-language description of the curve's shape: flat, a steady climb, or a jump, where any change happens,
   whether the two excess measures and the sensitivity checks tell the same story, and, if the measures disagree,
   whether the base rate points to topic or token frequency.

Anything tried after seeing the results (other fits, other splits, other subsets) goes in a section of the write-up
titled "Exploratory (not pre-registered)".

**Verdict** (on excess over shuffled positions):
- **Holds:** the lower bound of the 95% interval on the rise is at least 1 percentile point, and the 95% interval on
  the rank correlation lies above 0. Both sensitivity checks must give the same verdict.
- **Refuted:** the upper bound of the interval on the rise is below 1 percentile point.
- **Inconclusive:** anything else, including the interval on the rise containing 1 point, or a sensitivity check
  giving a different verdict. A final inconclusive result whose point estimate of the rise is below 1 point is
  described as evidence against the effect being large enough to matter, not as a refutation.

Both conditions for holds are required; neither overrides the other. If the interval on the rise clears 1 point but
the interval on the rank correlation includes 0 (even by a small margin, e.g. a lower bound of −0.01), the result is
inconclusive. This covers a non-monotone curve where one step between layers produces a large fitted rise but the
poles show no overall ordering with depth: the write-up then says the data do not establish that lens agreement
rises with depth.

An interval on the rise that contains 1 point (e.g. [0.3, 1.8]) in stage 2 is a final inconclusive result: the
investigation ends there, and the write-up reports the interval and the point estimate as they are. This applies
whether the point estimate is below or above 1 point (e.g. 2.4 with interval [0.2, 4.6]): the verdict is inconclusive,
and no further conclusion is drawn from the point estimate.

Sensitivity checks: the final verdict is inconclusive if either check gives a verdict different from the main
analysis's, including the main analysis holding and a check coming back inconclusive.

Stage 1 refuted ends the investigation; stage 1 pass or inconclusive triggers stage 2, whose verdict is final (see
Stages). There is no stage 3: if stage 2 is inconclusive, the write-up says the investigation is complete and states
the conclusion above (evidence against a practically meaningful rise if the point estimate is below 1 point).
Further work on the question would be a new, separately pre-registered study.

**Publication:** every outcome, refuted at stage 1 included, is published as a PR to Station-House/marin-neuron-hunt
under `analyses/`, with this design, the write-up and the stage's results; a Station House maintainer reviews and
merges it. Per-pole results (excess, firings, recovery, flags) are included so others can reanalyse them with other
metrics or thresholds.

**Limitation of the verdict rule:** the 1 percentile point minimum is a judgment call, not derived from what a
downstream use (such as a fitted lens) would need. The write-up states this, and the per-pole results above let
readers apply a different threshold.

## How to run

CPU only, on a laptop (17 GB RAM); no GPU. The lens needs the model's unembedding (2.6 GB, cached) and one
`down_proj` per sampled layer (566 MB each, streamed): about 9 GB read in stage 1 and 36 GB in stage 2, about 3 GB on
disk. Python 3.11 in `.venv` with DuckDB, NumPy, pandas, PyArrow, Matplotlib.

Stage 1:

```bash
.venv/bin/python scripts/sample.py   --seed 63 --per-layer 12 --layers 0:64:4 -o out/sample.json
.venv/bin/python scripts/fetch.py    out/sample.json -o out/firings/        # one remote query per sampled layer
.venv/bin/python scripts/lens.py     out/sample.json -o out/lens/           # lens vectors for sampled + control neurons
.venv/bin/python scripts/score.py    out/sample.json out/firings/ out/lens/ -o out/results.parquet
.venv/bin/python scripts/report.py   out/results.parquet -o out/             # table, chart, verdict numbers
```

Stage 2 (unless stage 1 is refuted): the same commands with `--seed 6364 --per-layer 48 --layers 0:64:1` and output
under `out/stage2/`.

Saved: the sample, every pole's firing positions, per-pole scores, the bootstrap draws and the chart.

## Deviations

<!-- After the run: anything changed from the plan above, and why. -->

1. **Control 3 is matched on position within the document (2026-12-22, after finalize, before any data was read).**
   The Wizard's closing review left one controls blocker open: the uniform draw of control 3 does not match where in
   a document firings fall (see "Known limitation, position within the document" under Controls). The rule there is
   replaced as follows; nothing else in the plan changes.
   - **Bins:** position within the document (`pos`, 0–2,047) is split into 16 bins of 128 tokens.
   - **Draw:** for each pole, the 500 shuffled positions are split across bins in proportion to the share of the
     pole's sampled firings in each bin (largest-remainder rounding, so the counts sum to 500). In each bin they are
     drawn uniformly, with seed 63, from the non-firing positions in that bin across the pole's documents. The
     definition of a non-firing position is unchanged (below threshold, recorded firings and each document's last
     token excluded).
   - **Shortfall:** if a bin has fewer usable positions than its share, all of them are used and the pole is flagged
     as having a thin baseline (the existing flag; report-only, as before).
   - **Primary measure:** excess over shuffled positions, and so the verdict, uses the position-matched draw. The
     uniform draw from the original plan is also scored and reported per layer as description, so readers can see
     whether matching changed anything; it does not enter the verdict.
   - **Reported check:** per layer, the median `pos` and the share in the first 128 tokens, for firings and for each
     draw.
   - The "Known limitation, position within the document" item now applies only to position differences within a
     128-token bin.
2. **Implementation details the plan left open (recorded after the run; none changes a rule).**
   - **Pilot seed:** the plan gives no seed for the pilot's 8 neurons; 6362 was used.
   - **Random draws per pole:** firings, the position-matched draw and the uniform draw each come from their own NumPy
     stream seeded with (stage seed, layer, neuron, sign, purpose), so a pole's draws do not depend on which other
     poles are in the run. The stage seed is 63 in stage 1, 6363 for the stability sample and 6364 in stage 2. The
     bootstrap uses seed 63 in every stage.
   - **Stage 2 tested layers:** layers 16–63 (48 layers). The rank correlation uses all kept poles in 16–63 and the
     two-piece fit uses the medians at 16–63; the rise is still fitted value at 60 − fitted value at 16.
   - **Stage 2 run one layer at a time** (`scripts/run_layers.py`): fetch, lens and score are the same scripts, run
     layer by layer so each layer's lens file can be deleted after scoring (all of them would need about 17 GB). The
     run was interrupted by network drops many times and resumed from the last scored layer; a layer is written only
     once scored, so nothing was scored twice or partly.
3. **Lens agreement below 9 of 10** (Unit and metric asks for these to be listed). They stay in the analysis.
   - Stage 1: L24-N13203 (top 8, bottom 9).
   - Stage 2 (22 of 3,072 neurons; the lower of top/bottom is 8 in each): L0-N10112, L10-N26540, L11-N21451,
     L18-N22444, L19-N5936, L19-N11410, L22-N3450, L25-N22444, L27-N4032, L27-N4207, L29-N22686, L32-N4207,
     L32-N23078, L36-N16357, L37-N24669, L41-N13428, L43-N12013, L44-N5126, L47-N5944, L49-N10750, L52-N2749,
     L54-N5781.
   - Stability sample and positive control: none.
