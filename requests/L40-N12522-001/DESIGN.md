## Neuron(s)

L40-N12522

## In plain English

The positive side may respond to an earlier cue that the current stem will take s or es. A plural noun and a verb with a third-person singular subject both take that ending, even though the number cues point in opposite directions. The negative side is unclear.

## Design

### Claim

L40-N12522 positive activation at a fixed stem will be higher when the preceding grammar favors a separately tokenized s or es, for both nouns and verbs.

### Unit and metric

24 paired contrasts (48 prompts) use 12 stems once as nouns and once as verbs. Measure signed post-gating MLP activation at the marked stem, high minus low. Report the pooled mean and fraction strictly above zero, plus each role and each stem separately.

### Controls

Keep all 24 original pairs. Each changes one earlier token while holding the stem ID, preceding token and target position fixed. Compare noun gaps for two/one, several/one and these/this separately (four pairs each). Repeat each cue contrast with sheep, deer, fish and aircraft in “The guide spotted [cue] wild[[ sheep]] nearby” (small for aircraft). These nouns allow unchanged plurals. Fish also permits fishes. If invariant nouns show similar gaps, a cue-word response remains plausible. Report regular minus invariant means by cue family. A nonpositive pooled difference undermines a suffix-specific reading.

For wash, toss, restart and harvest, compare she versus I (both singular), then third-person singular versus plural noun subjects (player/players for the first two, technician/technicians and farmer/farmers). Predict positive gaps for both contrasts. Compare she versus they before will plus the same bare stems. A modal gap as large as the corresponding primary verb gap or no effect with noun subjects weakens the agreement interpretation. Check four future-only pairs for identical prefix IDs and equal activation within numerical precision. Investigate any mismatch before interpretation. Four malformed-prefix pairs probe surprise qualitatively. These 32 diagnostics do not enter the official score.

For the random-neuron baseline use the same 48 primary prompts and 100 distinct Layer 40 neurons drawn uniformly without replacement excluding 12522 (Python random.Random(12522).sample on ascending eligible IDs). For all 101 neurons, including L40-N12522, divide each mean signed gap by that neuron's own 10M atlas activation standard deviation before comparing percentiles. Compare the positive fraction separately without scaling. Only the raw target gap enters the official magnitude test. Report both empirical percentiles, counting ties conservatively. Require both metrics to exceed at least 95 of 100 baselines for a claim of unusual selectivity. A common layer response weakens specificity. The standard contrast runner scores only the 24 primary pairs. Diagnostics and random neurons need a separate instrumented run. Withhold claims requiring those checks until measured.

### Data

Discovery used pilot/fineweb-10m-sparse. Replication used 136 held-out pilot/fineweb-1m documents after excluding matching source IDs, URLs or text. The new prompts were filtered for single-token targets and stable target positions. The official Marin tokenizer verified identical absolute stem positions and target IDs in all 24 pairs, with exactly one earlier cue token changed. Repeat those checks before execution if any prompt changes. The endings are separate tokens in the high condition. No exact prefix through the target matched either pilot after BOS removal. All 48 primary prefixes also had zero matches in the two pilots' document text under verbatim search, normalized search and a one-word substitution before the same stem. Paraphrases and exposure during pretraining remain possible. No activations have been inspected for these prompts. Use direct Marin-32B activations, never sparse absence as evidence of silence.

Before scoring any primary prompt, replay two known 10M atlas examples from their original token prefixes, including BOS. Use token index 3379857 (document 1650, position 657, positive) and 2664480 (document 1301, position 32, negative). Independently capture gate and up projections at zero-based layer 40, neuron 12522. Compare signed SiLU(gate) × up against the runner's down_proj input and the atlas reference at each target. Require matching signs and agreement within numerical tolerance. Document the tolerance before the pilot. Stop and debug any mismatch before proceeding. Exclude both examples from scoring.

### Noise

Before any run, my subjective prior interval for the primary mean difference is +1.0 to +3.0 activation units, centered on +2.0. The observational gap was 2.02 across 217 matched suffix positions in 86 target documents under zero-mean missingness. Its 95% document bootstrap interval with fixed controls was 1.28–2.86. I rounded outward for sparse uncertainty and transfer to constructed prompts. The prior is not a confidence interval. A positive result below the official magnitude cutoff is plausible. Report ties and leave-one-stem-out means because 12 stems each appear twice.

Use the first standard run alone for every official pair sign, the 20/24 count and the raw mean, even if both repeats disagree. Zero counts as a non-win. Report every sign disagreement without majority voting or run selection. Plan three identical evaluation-mode passes in total on the same 48 prompts, with checkpoint, precision, hardware and order fixed and no text sampling. Report the sample standard deviation of the three mean gaps, each win count and the range. If supported, also vary batch size and shuffle order separately. Flag numerical instability if runs disagree on either cutoff. Report unavailable checks explicitly if the runner cannot execute repeats.

Remove both pairs of each stem in turn. Recompute the mean and 80% sign criterion on the remaining 22 pairs (at least 18 wins). Report all 12 signed shifts from the full mean. The 0.5-unit flag is the least certain rule because it lacks empirical calibration. If any absolute shift exceeds 0.5 units, label the effect stem-sensitive and limit the conclusion to the tested set. If any omission flips the verdict, explicitly withhold a generalization claim. Neither diagnostic changes the original verdict.

### Readout

Confirm only if at least 20 of 24 signed differences are strictly positive AND the mean is at least half the positive atlas q99 (6.320934 / 2 = 3.160467). The 24 differences must sum to at least 75.851208. With four ties the other 20 must average at least 3.7925604. The pooled cutoff exceeds both ends of the prior, so I expect a positive effect that may miss confirmation. Keep the threshold and sample size fixed. If either criterion fails, record refuted, including 20 or more wins with a smaller mean. Report both measurements even if refuted. Do not add stems after observing results. Any further test requires separate preregistration. Withhold a cross-role interpretation if either role has a nonpositive mean. A pass alone cannot show a causal effect on next-token probabilities.

For a directional pass with an insufficient mean, report the following with observed values substituted.

> The contrast was refuted. Although [wins] of 24 differences were positive, the raw mean gap of [mean] fell below 3.160467. The result does not establish the proposed suffix-prediction effect at the required magnitude. Directional consistency alone does not constitute partial confirmation.

## Proposed scored pairs

pairs:
- high: The painter applied two thin[[ wash]]es of blue.
  low: The painter applied one thin[[ wash]] of blue.
- high: After practice she always[[ wash]]es the uniforms.
  low: After practice they always[[ wash]] the uniforms.
- high: I heard several short[[ buzz]]es from the phone.
  low: I heard one short[[ buzz]] from the phone.
- high: At the gate he usually[[ buzz]]es the front desk.
  low: At the gate I usually[[ buzz]] the front desk.
- high: The referee recorded these coin[[ toss]]es before kickoff.
  low: The referee recorded this coin[[ toss]] before kickoff.
- high: Before each game she usually[[ toss]]es a coin.
  low: Before each game we usually[[ toss]] a coin.
- high: The trail passes two scenic[[ overlook]]s near the summit.
  low: The trail passes one scenic[[ overlook]] near the summit.
- high: During inspections he often[[ overlook]]s small cracks.
  low: During inspections they often[[ overlook]] small cracks.
- high: I heard several deep[[ sigh]]s behind me.
  low: I heard one deep[[ sigh]] behind me.
- high: In the final scene she always[[ sigh]]s with relief.
  low: In the final scene I always[[ sigh]] with relief.
- high: The dispatcher scheduled these long[[ haul]]s in April.
  low: The dispatcher scheduled this long[[ haul]] in April.
- high: Before dawn he often[[ haul]]s timber.
  low: Before dawn we often[[ haul]] timber.
- high: The update required two full[[ restart]]s overnight.
  low: The update required one full[[ restart]] overnight.
- high: After lunch she always[[ restart]]s the server.
  low: After lunch they always[[ restart]] the server.
- high: The book describes several major[[ triumph]]s in court.
  low: The book describes one major[[ triumph]] in court.
- high: In the last chapter he finally[[ triumph]]s over fear.
  low: In the last chapter I finally[[ triumph]] over fear.
- high: The trainer demonstrated these abdominal[[ crunch]]es on the mat.
  low: The trainer demonstrated this abdominal[[ crunch]] on the mat.
- high: During movies she often[[ crunch]]es ice.
  low: During movies we often[[ crunch]] ice.
- high: The hikers crossed two deep[[ drift]]s of snow.
  low: The hikers crossed one deep[[ drift]] of snow.
- high: After lunch he sometimes[[ drift]]s off to sleep.
  low: After lunch they sometimes[[ drift]] off to sleep.
- high: The nurse heard several dry[[ cough]]s from the hallway.
  low: The nurse heard one dry[[ cough]] from the hallway.
- high: In cold weather she often[[ cough]]s after running.
  low: In cold weather I often[[ cough]] after running.
- high: The farmer remembered these early[[ harvest]]s with pride.
  low: The farmer remembered this early[[ harvest]] with pride.
- high: Every September he personally[[ harvest]]s the grapes.
  low: Every September we personally[[ harvest]] the grapes.
