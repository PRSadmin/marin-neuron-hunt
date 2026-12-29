# Qwen3-0.6B-Base emotion map

Task #77 follows the concept-geometry emotion protocol on `mlx-community/Qwen3-0.6B-Base-bf16`. At the fixed middle layer (14 of 28), both reference-map RSA confidence intervals clear the corresponding bag-of-words point estimates; see [report.md](report.md) and [summary.json](summary.json).

## Limitations and checks

- **R2 independence:** Its 8,817 multi-label reference comments share no comments with the analysis units, but 484 Reddit threads occur in both sets. R2 is not fully thread-independent. R1 uses an external rating reference.
- The task's fixed middle-layer and readout rules were followed, but the design wizard review took place after the run. No numerical prediction or null follow-up was preregistered.
- Per-member held-out shared-axis AUROC ranges from 0.666 (anger) to 0.875 (gratitude). The lower-count members are pride 0.755 (33/34 comments by half), anxiety 0.759 (46/59), and shame 0.788 (125/121); all per-member values are in `summary.json` under `layer_result.shared_axis.per_member`.
- Post-hoc leave-one-pair-out checks give R1 RSA 0.445–0.490 and R2 RSA 0.660–0.704, versus full-map values 0.463 and 0.672. This tests individual pairs, not all possible combinations; the full cosine matrix is in `summary.json`.
- A post-hoc repeat with 400 rather than 200 bootstrap resamples at the same seed changed the R1 lower bound from 0.4156 to 0.4116 and R2 from 0.6334 to 0.6325; both remain above their respective full-map bag-of-words point estimates of 0.0569 and 0.3887. These checks were not prespecified.
- The 95% intervals are for model RSA, not paired intervals for the difference from bag-of-words. The map uses all family-member documents; the shared-axis AUROC is held out by thread and the map's split-half agreement compares the two halves.
