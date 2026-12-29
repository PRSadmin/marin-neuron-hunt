# Family analysis: extract

13 members: affection, amusement, anger, anxiety, awe, disgust, fear, gratitude, joy, pride, sadness, shame, surprise. Background: neutral (in-domain control: neutral). 5218 units. Intensity: none.

Layer **14** of 28 (fixed by --layer). Directions are fit on one half of the documents; numbers are from the other half.

| | layer 14 | layer 0 | bag-of-words |
|---|---|---|---|
| Shared axis: AUROC, held-out member vs neutral | 0.773 | 0.754 | 0.645 |
| Shared axis: in-distribution ceiling vs neutral | 0.797 | | |
| Map: split-half agreement | 0.952 | 0.868 | 0.791 |
| Map: match with R1 [95% CI] | 0.463 [0.42, 0.52] | 0.387 | 0.057 |
| Map: match with R2 [95% CI] | 0.672 [0.63, 0.69] | 0.535 | 0.389 |

**R2 independence limitation:** Its 8,817 multi-label reference comments do not overlap the analysis comments, but 484 Reddit threads appear in both sets. R2 is therefore not fully thread-independent.

The map RSA and its bootstrap use all family-member documents; the shared-axis AUROC uses a held-out document half, and map split-half agreement compares the two halves. See [README.md](README.md) for per-member AUROC and post-hoc sensitivity checks.

Map communities at layer 14: {affection, awe, joy, pride}; {amusement, surprise}; {anger, anxiety, disgust, fear, sadness, shame}; {gratitude}

Edges whose 95% interval is above 0 (strongest first): anxiety–fear 0.63, disgust–fear 0.52, affection–joy 0.46, fear–sadness 0.45, anger–disgust 0.43, anxiety–sadness 0.43, disgust–shame 0.41, anxiety–shame 0.41, fear–shame 0.41, sadness–shame 0.39, affection–pride 0.34, joy–pride 0.31

## Every layer (descriptive)

| layer | shared axis vs neutral | map split-half | map vs R1 | map vs R2 |
|---|---|---|---|---|
| 0 | 0.754 | 0.868 | 0.387 | 0.535 |
| 1 | 0.768 | 0.885 | 0.392 | 0.570 |
| 2 | 0.758 | 0.865 | 0.370 | 0.557 |
| 3 | 0.766 | 0.897 | 0.373 | 0.588 |
| 4 | 0.784 | 0.926 | 0.326 | 0.561 |
| 5 | 0.787 | 0.927 | 0.396 | 0.613 |
| 6 | 0.798 | 0.945 | 0.437 | 0.644 |
| 7 | 0.790 | 0.937 | 0.425 | 0.655 |
| 8 | 0.784 | 0.931 | 0.454 | 0.674 |
| 9 | 0.776 | 0.942 | 0.469 | 0.671 |
| 10 | 0.774 | 0.950 | 0.494 | 0.678 |
| 11 | 0.783 | 0.944 | 0.465 | 0.673 |
| 12 | 0.778 | 0.954 | 0.477 | 0.682 |
| 13 | 0.774 | 0.954 | 0.487 | 0.681 |
| 14 | 0.773 | 0.952 | 0.463 | 0.672 |
| 15 | 0.769 | 0.954 | 0.483 | 0.685 |
| 16 | 0.768 | 0.946 | 0.449 | 0.668 |
| 17 | 0.766 | 0.950 | 0.451 | 0.656 |
| 18 | 0.766 | 0.950 | 0.471 | 0.658 |
| 19 | 0.763 | 0.944 | 0.459 | 0.648 |
| 20 | 0.757 | 0.939 | 0.450 | 0.642 |
| 21 | 0.752 | 0.937 | 0.481 | 0.661 |
| 22 | 0.746 | 0.941 | 0.488 | 0.664 |
| 23 | 0.741 | 0.945 | 0.481 | 0.648 |
| 24 | 0.738 | 0.949 | 0.490 | 0.672 |
| 25 | 0.738 | 0.938 | 0.507 | 0.681 |
| 26 | 0.731 | 0.939 | 0.524 | 0.682 |
| 27 | 0.714 | 0.922 | 0.512 | 0.673 |
