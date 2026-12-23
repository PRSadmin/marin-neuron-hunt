"""Lens percentiles for every sampled pole and its control neurons (DESIGN.md: Lens, Percentile).

v_i = W_U @ (W_down[:, i] * final_norm.weight). The + pole ranks tokens by v_i, the - pole by -v_i. For each pole
needed (sampled poles and their controls, same sign) this stores every token's percentile, the share of the
vocabulary ranked strictly below it, as uint16 (x 65535) in lens/layer=LL.npz under keys "<neuron><+|->".
Also writes lens/match.csv: top/bottom-10 overlap with the atlas logit_lens table for each sampled neuron.
"""
import argparse, os, time
import duckdb, numpy as np, pandas as pd
from common import ATLAS, V, HIDDEN, NEURONS, cached, tensor, percentiles, pole_name, load_sample

ap = argparse.ArgumentParser()
ap.add_argument("sample")
ap.add_argument("-o", required=True)
a = ap.parse_args()
os.makedirs(a.o, exist_ok=True)
S = load_sample(a.sample)

W_U = np.ascontiguousarray(cached("lm_head.weight"))
g = np.asarray(cached("model.norm.weight"))
assert W_U.shape == (V, HIDDEN) and g.shape == (HIDDEN,)
ll = duckdb.sql(f"select * from '{ATLAS}/logit_lens.parquet'").df().set_index(["layer", "neuron"])

match_path = f"{a.o}/match.csv"
match = pd.read_csv(match_path).to_dict("records") if os.path.exists(match_path) else []
done = {(m["layer"], m["neuron"]) for m in match}
for layer, d in S["layers"].items():
    layer = int(layer)
    p = f"{a.o}/layer={layer:02d}.npz"
    need = {}                                           # neuron -> set of signs
    for q in d["poles"]:
        need.setdefault(q["neuron"], set()).add(q["sign"])
        for o in q["controls"]:
            need.setdefault(o, set()).add(q["sign"])
    if os.path.exists(p):
        have = set(np.load(p).files)
        if all(f"{n}{pole_name(s)}" in have for n, ss in need.items() for s in ss):
            print(f"layer {layer}: cached"); continue
    t = time.time()
    W_down = tensor(f"model.layers.{layer}.mlp.down_proj.weight")     # [5120, 27648], streamed
    assert W_down.shape == (HIDDEN, NEURONS)
    ids = sorted(need)
    M = W_U @ (W_down[:, ids] * g[:, None])                            # [V, len(ids)]
    del W_down
    arrs = {}
    for j, n in enumerate(ids):
        v = M[:, j]
        for s in need[n]:
            arrs[f"{n}{pole_name(s)}"] = percentiles(s * v)
        if n in d["neurons"] and (layer, n) not in done:
            top, bot = np.argsort(-v)[:10], np.argsort(v)[:10]
            row = ll.loc[(layer, n)]
            match.append(dict(layer=layer, neuron=n, top=len(set(top) & set(row.top_ids)),
                              bottom=len(set(bot) & set(row.bottom_ids))))
    np.savez(p, **arrs)
    pd.DataFrame(match).to_csv(match_path, index=False)
    print(f"layer {layer}: {len(arrs)} lens percentile arrays for {len(ids)} neurons, {time.time() - t:.0f}s",
          flush=True)
