"""Pre-run check: spread of per-pole excess for off-sample neurons.

Layers 18, 30, 42, 54 are not used by stage 1, the stability check or the pilot.
Seed 2027 is not one of the study's seeds (63, 6363, 6364). Scoring follows DESIGN.md.
"""
import duckdb, numpy as np, pandas as pd

BASE = ("hf://datasets/Station-house/marin-32b-neuron-atlas@6402b9eb747e285b2809d0c51a1b1b8bc2da27a8"
        "/pilot/fineweb-10m-sparse")
DOC = 2048
c = duckdb.connect()
c.sql("INSTALL httpfs; LOAD httpfs;")
tok = c.sql("select token_idx, doc_id, pos, token_id from 'data/atlas/tokens.parquet' order by token_idx").df()
assert (tok.token_idx.values == np.arange(len(tok))).all()
assert (tok.doc_id.values * DOC + tok.pos.values == tok.token_idx.values).all()
tid = tok.token_id.values
ll = c.sql("select * from 'data/atlas/logit_lens.parquet'").df().set_index(["layer", "neuron"])
ps = c.sql("select * from 'data/atlas/pole_stats.parquet'").df().set_index(["layer", "neuron"])

rng = np.random.default_rng(2027)
rows = []
for layer in [18, 30, 42, 54]:
    ns = sorted(int(x) for x in rng.choice(27648, 12, replace=False))
    sp = c.sql(f"""select neuron, token_idx, gate / (1 + exp(-gate)) * up as a
                   from '{BASE}/sparse/layer={layer:02d}/sorted-00000.parquet'
                   where neuron in ({','.join(map(str, ns))})""").df()
    for n in ns:
        for sign, thr_col, tail_col in [(1, "pos_q999", "top_ids"), (-1, "neg_q999", "bottom_ids")]:
            a = sp[sp.neuron == n]
            fire = np.sort(a.token_idx.values[sign * a.a.values >= ps.loc[(layer, n), thr_col]])
            usable = fire[(fire % DOC) < DOC - 1]            # needs a next token in the same doc
            rec = dict(layer=layer, neuron=n, pole="+" if sign > 0 else "-", firings=len(usable))
            if len(usable) < 30:
                rows.append(rec); continue
            samp = rng.choice(usable, min(500, len(usable)), replace=False)
            own = set(ll.loc[(layer, n), tail_col])
            H = np.isin(tid[samp + 1], list(own)).mean()
            # control 1: 10 other neurons' same-sign tails at these firing positions
            others = rng.choice(np.setdiff1d(np.arange(27648), [n]), 10, replace=False)
            R = np.mean([np.isin(tid[samp + 1], list(ll.loc[(layer, int(o)), tail_col])).mean() for o in others])
            # control 3: non-firing positions in the same documents
            docs = np.unique(samp // DOC)
            pool = (docs[:, None] * DOC + np.arange(DOC - 1)[None, :]).ravel()
            pool = np.setdiff1d(pool, fire)                     # exclude all recorded firings
            shuf = rng.choice(pool, min(500, len(pool)), replace=False)
            S = np.isin(tid[shuf + 1], list(own)).mean()
            rec.update(H=100 * H, R=100 * R, S=100 * S, ex_S=100 * (H - S), ex_R=100 * (H - R),
                       docs=len(docs))
            rows.append(rec)
    print(f"layer {layer} done", flush=True)

df = pd.DataFrame(rows)
df.to_csv("out/feasibility_excess_spread.csv", index=False)
k = df.dropna(subset=["ex_S"])
def summ(g):
    return pd.Series(dict(
        poles=len(g),
        median_ex_S=g.ex_S.median(), mean_ex_S=g.ex_S.mean(),
        near0_S=(g.ex_S.abs() < 0.5).mean(), ge1_S=(g.ex_S >= 1).mean(),
        inform_S=((g.ex_S >= 5) & (g.H >= 2 * g.S)).mean(),
        median_ex_R=g.ex_R.median(), mean_ex_R=g.ex_R.mean(),
        median_H=g.H.median()))
pd.set_option("display.width", 200); pd.set_option("display.precision", 2)
print(k.groupby("layer").apply(summ))
print("all:", summ(k).round(2).to_dict())
print("ex_S deciles:", np.percentile(k.ex_S, np.arange(0, 101, 10)).round(2))
print("dropped (<30 firings):", int(df.ex_S.isna().sum()))
