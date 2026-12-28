# L40-N12522 and the next token

Does the positive side track a grammatical cue that a stem will take a separate `s` or `es`? The atlas motivates a contrast. It cannot distinguish agreement from lexical associations, spelling, or predictability.

## What we saw

In the 10M FineWeb pilot, 15 of the 32 highest positive examples precede those exact tokens. Both tokens also lead the positive logit lens. The strongest example, singular *pouch*, is a counterexample. The negative side includes 11 occurrences of *Damn* and three of *absentee* before *ism* among its top 32. Neither cluster accounts for the remaining examples.

Of 489 documents in FineWeb 1M, 136 survived exclusion by source ID, URL or exact text against FineWeb 10M. This leaves 278,256 eligible positions after removing BOS and the last token. Different documents can share templates. The next token is an observational label and is invisible at the stem.

| Positive cutoff from 10M | Before s/es | Below cutoff | Unknown | Matched before s/es | Same ID elsewhere |
|---|---:|---:|---:|---:|---:|
| q99, 6.320934 | 93/285 observed | 68 | 124 | 28.57–74.65% | 13.57–72.12% |
| q99.9, 13.097472 | 27/285 observed | 258 | 0 | 9.68% | 3.33–5.23% |

The q99 comparison is inconclusive. At q99.9, 21 of 217 matched positions passed. For each position, average all occurrences of the same token ID in other retained documents with a different continuation, then weight each position equally. Controls can recur. The remaining 68 positions lacked a match.

**Bounds.** The sparse table keeps 64 neurons per position. For an absent neuron, multiply the weakest retained absolute activation divided by its own scale by the target scale. Below threshold this rules out a pass under exact normalized ranking. Otherwise count the position as unresolved. Reconstruction from gate and up can differ slightly from bfloat16. These ranges reflect missing records, not sampling uncertainty.

**Prior.** Assuming omitted activations average zero in each group gives a gap of 2.02. A 50,000-draw bootstrap over 86 target documents with controls fixed gives 1.28–2.86 (central 95%). This assumption is unverified. The interval does not forecast the 24 constructed contrasts.

## Reproduce the atlas counts

Run from this folder with Python 3.13, DuckDB 2.0.0 with httpfs and NumPy. Use an empty cache dedicated to the revision in analyze.py. The first run requires network access and several hundred MB of disk.

```sh
python analyze.py /tmp/marin-12522-6402b9e > /tmp/12522.json
diff -u results.json /tmp/12522.json
```

## Requested experiment

The [contrast](../../requests/L40-N12522-001.yaml) scores 24 pairs. Compare *two full restarts* with *one full restart*, and *she always restarts* with *they always restart*. Read the same stem token before the ending. The sign criterion requires at least 20 wins. The raw mean must also reach half the positive q99. A directionally consistent result below that bar is refuted.

**Before execution**, coordinate the two atlas reference checks in the PR design with the runner maintainer. The ordinary contrast job provides a single pass. Repeats, the 32 unscored pairs in diagnostics.csv and the 100 reference neuron IDs in baseline.txt require separate instrumentation. The diagnostic columns give presentation order, not a universal prediction that the first value is higher. Do not infer neuron specificity or causality from the standard score. No confirmatory runs are reported here.
