"""Draw the neuron sample and each pole's control-1 neurons (DESIGN.md: Unit, Controls 1).

All draws come from one NumPy generator seeded with --seed, in this order: the sampled neurons for every layer
(uniformly without replacement, sorted), then for every layer, neuron and pole (+ then -) its 10 control neurons
from the other 27,647 neurons of that layer. --poles names explicit poles instead (positive control).
"""
import argparse, json
import numpy as np
from common import NEURONS, layers_arg

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, required=True)
ap.add_argument("--per-layer", type=int)
ap.add_argument("--layers", type=layers_arg)
ap.add_argument("--poles", help="explicit poles, e.g. 43:22771:+,44:12797:-")
ap.add_argument("--controls", type=int, default=10)
ap.add_argument("-o", required=True)
a = ap.parse_args()

rng = np.random.default_rng(a.seed)
picks = {}                                          # layer -> list of (neuron, [signs])
if a.poles:
    for p in a.poles.split(","):
        l, n, s = p.split(":")
        picks.setdefault(int(l), []).append((int(n), [1 if s == "+" else -1]))
else:
    for layer in a.layers:
        ns = sorted(int(x) for x in rng.choice(NEURONS, a.per_layer, replace=False))
        picks[layer] = [(n, [1, -1]) for n in ns]

out = dict(seed=a.seed, controls=a.controls, layers={})
for layer in sorted(picks):
    poles = []
    for n, signs in picks[layer]:
        for s in signs:
            others = rng.choice(np.setdiff1d(np.arange(NEURONS), [n]), a.controls, replace=False)
            assert n not in others and len(set(others.tolist())) == a.controls
            poles.append(dict(neuron=n, sign=s, controls=sorted(int(x) for x in others)))
    out["layers"][str(layer)] = dict(neurons=sorted({n for n, _ in picks[layer]}), poles=poles)

with open(a.o, "w") as f:
    json.dump(out, f, indent=1)
print(f"{a.o}: {sum(len(v['neurons']) for v in out['layers'].values())} neurons, "
      f"{sum(len(v['poles']) for v in out['layers'].values())} poles in {len(out['layers'])} layers")
