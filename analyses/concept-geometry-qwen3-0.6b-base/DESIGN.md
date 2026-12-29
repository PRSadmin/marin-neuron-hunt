# Emotion geometry in Qwen3-0.6B-Base (task #77)

## Claim

In Qwen3-0.6B-Base at the pre-specified middle layer (layer 14 of 28), the model's emotion map matches both external references — R1 human intensity ratings and R2 GoEmotions label co-occurrence — better than a bag-of-words baseline: for each reference, the lower bound of the 95% document-bootstrap interval on RSA exceeds the bag-of-words RSA point estimate.

## Unit and metric

- One data point is one GoEmotions Reddit comment, labelled with one of 13 emotion members or the in-domain neutral background. There are 5,218 analysis units (13 members plus neutral).
- Directions are fit on one document-level half and every reported model number comes from the held-out half. The split is by Reddit thread (`doc` = `link_id`), so units from the same thread stay together.
- Main metrics, matching the task's report:
  - **Map vs R1:** RSA (Spearman correlation of the upper triangles of the member cosine matrix and the R1 reference similarity matrix), with a 95% document-bootstrap CI.
  - **Map vs R2:** the same RSA against the R2 co-occurrence matrix, with a 95% document-bootstrap CI.
  - **Map split-half agreement:** RSA between the maps fit on the two document halves.
  - **Shared-axis AUROC:** leave-one-member-out held-out AUROC for each emotion vs neutral, averaged over the 13 members.
- Layer 14 is fixed in advance as `floor(28 / 2)`, not selected from the sweep. The per-layer sweep is reported descriptively only.
- The map uses each member's direction relative to the family mean, so member similarities are not manufactured by a shared control set. Nuisance `log(n_words)` is residualised on the fitting half only. `spearman` handles ties as average ranks; a constant prediction or all-zero baseline yields an undefined/zero association rather than an inflated score.

## Controls

- **Bag-of-words baseline:** plain word-count features processed through the same split and RSA pipeline; the primary trivial baseline the map must beat.
- **Layer-0 baseline:** the same pipeline on the model's layer-0 residual stream, isolating what the fixed middle layer adds.
- **In-domain neutral background:** shared-axis AUROC is against neutral comments from the same dataset and register, not only off-domain text.
- **Family-mean map reference:** member directions are computed against the mean over all 13 members, not against neutral, so shared contrast with a background cannot create similarities.
- **Document-level split:** fit and evaluation units come from disjoint Reddit threads.
- **Length residualisation:** `log(n_words)` is regressed out using the fitting half only, preventing a surface length effect from producing the map.
- **Independent references:** R1 is a fixed external rating graph; R2 is built from multi-label comments that are never analysis units, so the reference labels do not leak into the model's map.

## Data

- Source: GoEmotions (`google-research-datasets/go_emotions`, Hugging Face), revision `add492243ff905527e67aeb8b80c082af02207c3`.
- Download and build use the repository's fixed scripts and seed `20261207`.
- Filtering counts from the downloaded dataset:
  - Train + validation + test: 43,410 + 5,426 + 5,427 = 54,263 rows.
  - Single-label rows: 45,446; multi-label rows: 8,817 (used only to build R2, never as analysis units).
  - Single-label rows mapped to a member or neutral: 32,248; excluded as unmapped: 13,198.
  - Per-member pools are shuffled with seed `20261207` and capped at 400 per member (neutral capped at 800), yielding 5,218 units: affection 400, amusement 400, anger 400, anxiety 105, awe 400, disgust 400, fear 400, gratitude 400, joy 400, pride 67, sadness 400, shame 246, surprise 400, neutral 800.
- Duplicates: 5,218 unique comment ids, 5,206 unique text strings; repeated texts remain separate labelled comments from their own threads. There are 4,978 source threads.
- Fixed split: `doc_half(doc)` hashes each thread id to half 0 or 1. Result: 2,530 units in half 0 and 2,688 in half 1.
- Unit data hash required and checked: `0df82e8d866b526b4533e87ea54a63353fc2180ce8be0893bc8fa889cb0f6b74`.
- Model: `mlx-community/Qwen3-0.6B-Base-bf16`, an unmeasured model on the task's measured list, within the 16 GB M4 machine, from a well-known publisher, with no open PR found for this model.

## Noise

- Uncertainty is a document-level bootstrap with 200 resamples (`--n-boot` default) and seed `20261207`; resampling is by Reddit thread, not by comment.
- The decision rule uses the 95% bootstrap CI for each map-vs-reference RSA, so the noise floor is the width of that interval. The smallest effect treated as real is the lower CI bound exceeding the bag-of-words point estimate.
- A small pilot is not used for the reported result. Plumbing checks are the toolkit's existing test suite (16 passed, 2 skipped on the clean environment), the capture identity test (`capture_max_logit_diff` must be below 0.001), and the sink check. These check that the harness is sound; pilot numbers would not count.
- The capture-and-extract pipeline is deterministic on this machine, and the extractor records the exact data hash, unit count, layer count, prefix, and identity diff.

## Readout

Reported numbers, written before interpreting the run:
- Model id, layer 14 of 28, n_units, data hash, capture max logit diff, and sink-check status from the manifest.
- Shared-axis AUROC at layer 14 vs layer 0 vs bag-of-words; in-distribution ceiling.
- Map split-half agreement at layer 14 vs layer 0 vs bag-of-words.
- Map RSA with R1 and its 95% CI at layer 14, beside layer-0 and bag-of-words RSA values.
- Map RSA with R2 and its 95% CI at layer 14, beside layer-0 and bag-of-words RSA values.
- Communities and significant edges at layer 14, plus the descriptive per-layer sweep.

Pass rule (the task's main result): **both** map rows beat bag-of-words, i.e. the low end of the R1 95% CI is above the R1 bag-of-words value and the low end of the R2 95% CI is above the R2 bag-of-words value. The claim is refuted if either row's lower CI bound is not above its bag-of-words value; a model where the map does not show up is reported as such, not hidden. Shared-axis AUROC and split-half agreement are also reported and compared with their baselines, but the pre-specified pass rule is the two map comparisons.

## How to run

Hardware: Apple M4 Mac with 16 GB memory, macOS, `uv` and Python 3.12; model runs through MLX on Apple silicon.

```bash
cd tools/concept-geometry
uv sync --extra mlx
uv run pytest -q
CG_TEST_MODEL=mlx-community/Qwen3-0.6B-Base-bf16 uv run pytest tests/test_mlx_capture.py -q

uv run --with huggingface_hub hf download google-research-datasets/go_emotions \
  --repo-type dataset --revision add492243ff905527e67aeb8b80c082af02207c3 \
  --local-dir runs/emotions/go_emotions
uv run --with pyarrow python examples/emotions/build_d2_goemotions.py \
  --src runs/emotions/go_emotions --out runs/emotions

uv run python scripts/extract.py \
  --model mlx-community/Qwen3-0.6B-Base-bf16 \
  --data runs/emotions/units.jsonl \
  --out runs/emotions/extract \
  --prefix bos --sink-check 200

uv run python scripts/analyze.py \
  --run runs/emotions/extract \
  --units runs/emotions/units.jsonl \
  --background neutral --layer 14 --sweep \
  --ref R1=examples/emotions/r1_warriner.json \
       R2=examples/emotions/r2_cooccurrence.json \
  --out runs/emotions/analysis

mkdir -p ../../analyses/concept-geometry-qwen3-0.6b-base
cp runs/emotions/extract/manifest.json \
   runs/emotions/analysis/report.md \
   runs/emotions/analysis/summary.json \
   ../../analyses/concept-geometry-qwen3-0.6b-base/
```

Saved to git: only `analyses/concept-geometry-qwen3-0.6b-base/{manifest.json,report.md,summary.json}`. Large activation matrices and the rest of `runs/` remain ignored and are not committed.

## Round 1 clarifications (contributor answers, recorded after results exist)

- **Predicted RSA values:** I did not preregister numerical RSA predictions before the run; the protocol only preregistered the comparison against bag-of-words. If I had anchored predictions on the toolkit’s reference run, I would have expected roughly R1 0.52 with an 80% interval around 0.43–0.60 and R2 0.69 with an 80% interval around 0.62–0.75, widened for a smaller 0.6B model. This is a protocol replication, not a surprise-calibrated prediction.
- **Dimensionality of the bag-of-words baseline:** No, they are not projected to the same dimensionality. The bag-of-words baseline is a 5,000-word sqrt-frequency vector, while layer 14 is a 1,024-dimensional residual stream. Both go through the same member-mean centering, cosine similarity, RSA, document split, neutral background, and log-length residualization. RSA compares rank orders of pairwise similarities, so matching dimensionality is not required; the baseline is intentionally a no-model lexical comparison, not a same-space ablation.
- **Layer 0 vs layer 14 interpretation:** Yes, under the task’s pass rule it is a pass if both map rows beat bag-of-words, but the interpretation would be limited. If layer 0 already beat bag-of-words substantially and layer 14 only improved slightly, I would report that much of the map is already present in the token-embedding geometry. I would not claim that middle-layer transformer processing alone creates the map; the claim is only that Qwen3-0.6B-Base’s layer-14 representation beats bag-of-words.
- **Evidence the rule was fixed before the run:** The pass rule and layer choice come from task #77’s published instructions, which predate this run: step 7 fixes the layer at floor(n_layers/2) and step 8 says the main result is whether the low end of each map’s CI is above bag-of-words. The run used --layer 14 for a 28-layer model, and summary.json records layer_choice: ‘fixed by --layer’; the per-layer sweep is marked descriptive. The design file was written after the run only because the pre-push gate appeared at push time, so it documents the existing task protocol rather than a post-hoc rule. I acknowledge this is protocol-following, not a newly preregistered analysis.

## Round 2 clarifications (contributor answers, recorded after results exist)

- **400-resample stability:** A post-hoc check with 400 resamples at the same seed leaves the conclusion unchanged: the R1 lower bound moves from 0.4156 to 0.4116, and R2 from 0.6334 to 0.6325; the point estimates stay 0.463 and 0.672. The margins over bag-of-words remain large (0.355 for R1 and 0.244 for R2), so this result is nowhere near a marginal flip. I disclose that the 400-resample check was run after seeing the results, not pre-registered.
- **Low-N members:** The minimum per-half count is 33, for pride in half 0 (34 in half 1); anxiety is 46/59 and shame is 125/121, while all other members have at least 177 per half. The toolkit has no fixed minimum beyond allowing only bootstrap draws with at least 3 units per member, so low-N directions are noisier. As a post-hoc sensitivity check, dropping pride, anxiety and shame still gives RSA 0.427 for R1 and 0.624 for R2, both well above bag-of-words; the conclusion does not rest solely on the low-N members, though I would interpret their individual directions cautiously.
- **Minimum margin:** Under the pre-specified rule, 0.44 with CI [0.38, 0.50] vs 0.39 would technically pass, but I would flag a 0.01 clearance as marginal and weak evidence, not a substantive advantage. I would report the exact margin and avoid strong claims. No formal minimum margin was pre-registered; in the actual run the margins are much larger (about 0.36 for R1 and 0.24 for R2), so this concern does not affect the conclusion.
- **R2 thread overlap:** R2 is built from 8,817 multi-label comments across 8,285 threads. None of those comments appear in the 5,218 analysis units, but 484 threads contribute both at least one multi-label comment to R2 and at least one analysis unit. So R2 is comment-disjoint but not fully thread-disjoint from the analysis set; that is a real independence limitation I should report. The model’s own fit/evaluation split remains thread-disjoint, and R1 is unaffected.

## Round 3 clarifications (contributor answers, recorded after results exist)

- **Pair-level readout:** Yes. summary.json already contains the full 13×13 cosine matrix, and report.md lists the strongest edges with bootstrap CIs. I also ran a post-hoc leave-one-pair-out check: R1 RSA stays between 0.445 and 0.490 around the full 0.463, and R2 stays between 0.660 and 0.704 around the full 0.672. No single pair drives either result. I’ll surface these pair-level checks in the PR description and analysis README so readers can see the map is broad rather than a few dominant pairs.
- **Per-member AUROC:** Per-member AUROC is reported individually in summary.json under layer_result.shared_axis.per_member, though report.md shows only the mean 0.773. The low-N members are not dragging it down: pride is 0.755, anxiety 0.759, and shame 0.788; the range is 0.666 for anger to 0.875 for gratitude. I’ll state that range and the low-N values in the PR description and README so the average is not hiding a near-chance member.
- **Null follow-up:** I did not write a null follow-up down before seeing the result; I’m acknowledging that here rather than pretending it was pre-specified. If it had been null, I would publish the null for Qwen3-0.6B-Base as the task requires, would not search over layers for a passing one, and would only propose a separate fixed-layer replication on another pre-chosen model with a note that it was prompted by the null.
- **R2 caveat:** It will appear beside the result, not just in this design file: I’ll add a visible note directly under the map table in report.md (right next to the R2 row), repeat it in the PR description, and add the same caveat to a short README in the analysis folder. It will state that R2 uses 8,817 multi-label comments and shares 484 Reddit threads with the analysis set despite having no comment-level overlap.
- **Rule trusted least:** I trust the R2 independence assumption least. R2 is built from the same GoEmotions corpus and 484 threads overlap with the analysis set, so even with zero shared comments it is not fully independent in the way R1 is. The R2 result still clears bag-of-words by a large margin, but I would treat R1 as the cleaner external check and report the thread overlap prominently.

## Corrections to earlier agent-suggested wording

- The hypothetical CI [0.38, 0.50] does not pass against 0.39: its lower bound is 0.01 below, not above, the baseline. This arithmetic error in the round 2 suggested answer does not change the actual result.
- The leave-out-low-N RSA values used a subset of members but were compared in the earlier answer with the full-member bag-of-words baseline; these are not matched comparisons, so do not establish that the subset beats its own baseline.
- The map RSA and bootstrap use all family-member documents, not only the held-out half. Document halves are used for split-half map agreement and held-out shared-axis AUROC; nuisance residualization is fit on half 0.
- The toolkit's rank implementation breaks ties by order, not average ranks. A constant input produces NaN.
- The PR will not claim preregistration: the task's published fixed protocol was followed, but this design review happened after the analysis.

## Deviations

- The analysis was executed following task #77's fixed protocol before this design file was submitted to the Experimentation Wizard; the pre-push gate rejected the first push because the report includes a run manifest and summary JSON. No design choice was changed after seeing results.
- `--prefix bos` was used exactly as the task instructs. Qwen3's tokenizer has no BOS token, so the extractor's documented fallback prepended newline token id 198; the prefix was not pooled and the manifest records `prefix: "newline"`.
- The sink check passed with no excluded positions, and `capture_max_logit_diff` was `0.0`.
- The layer-14 analysis was selected by the fixed middle layer rule; the `--sweep` table is descriptive only and no layer was chosen from it.
