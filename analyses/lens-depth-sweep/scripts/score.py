"""Score every sampled pole (DESIGN.md: Unit and metric, Controls, Data; Deviation 1).

Per pole: firings (s * a >= q999 threshold, next token in the same document), recovery rate, up to 500 sampled
firings, the mean lens percentile of the next token (t+1) and of t+0 / t+2, control 3 at position-matched
non-firing positions (primary) and at uniformly drawn ones (descriptive), control 1 (10 random same-layer neurons'
lenses), control 2 (corpus base rate), effective number of documents and the position check.
Percentiles are in points (0-100). Poles with fewer than 30 usable firings are kept as rows with excluded=True.
"""
import argparse
import duckdb, numpy as np, pandas as pd
from common import (ATLAS, DOC, BIN, Q, V, FIRINGS, MATCHED, UNIFORM, pole_rng, pole_name, load_sample)

ap = argparse.ArgumentParser()
ap.add_argument("sample")
ap.add_argument("firings")
ap.add_argument("lens")
ap.add_argument("-o", required=True)
ap.add_argument("--max-firings", type=int, default=500)
ap.add_argument("--shuffled", type=int, default=500)
ap.add_argument("--min-firings", type=int, default=30)
ap.add_argument("--conc", type=float, default=10.0)
a = ap.parse_args()
S = load_sample(a.sample)
seed = S["seed"]

tok = duckdb.sql(f"select token_idx, doc_id, pos, token_id from '{ATLAS}/tokens.parquet' order by token_idx").df()
assert (tok.token_idx.values == np.arange(len(tok))).all()
assert (tok.doc_id.values * DOC + tok.pos.values == tok.token_idx.values).all()
tid = tok.token_id.values.astype(np.int64)
N = len(tid)
has_next = (np.arange(N) % DOC) < DOC - 1
nxt_counts = np.bincount(tid[np.flatnonzero(has_next) + 1], minlength=V).astype(np.float64)
ps = duckdb.sql(f"select * from '{ATLAS}/pole_stats.parquet'").df().set_index(["layer", "neuron"])


def pct(P, tokens):
    return P[tokens].astype(np.float64) * (100.0 / Q)


def alloc(shares, total):
    """Largest-remainder split of `total` draws over bins in proportion to `shares`."""
    raw = shares / shares.sum() * total
    k = np.floor(raw).astype(int)
    rest = total - k.sum()
    k[np.argsort(-(raw - k), kind="stable")[:rest]] += 1
    return k


rows = []
for layer, d in S["layers"].items():
    layer = int(layer)
    fr = pd.read_parquet(f"{a.firings}/layer={layer:02d}.parquet")
    L = np.load(f"{a.lens}/layer={layer:02d}.npz")
    for q in d["poles"]:
        n, s = q["neuron"], q["sign"]
        st = ps.loc[(layer, n)]
        thr = float(st.pos_q999 if s > 0 else st.neg_q999)
        x = fr[fr.neuron == n]
        rec_all = np.sort(x.token_idx.values[s * x.a.values >= thr]).astype(np.int64)   # all recorded firings
        expected = 0.001 * st.n * (st.frac_pos if s > 0 else 1 - st.frac_pos)
        usable = rec_all[(rec_all % DOC) < DOC - 1]
        r = dict(layer=layer, neuron=n, pole=pole_name(s), threshold=thr, recorded=len(rec_all),
                 usable=len(usable), expected=expected, recovery=len(rec_all) / expected if expected else np.nan,
                 excluded=len(usable) < a.min_firings)
        if r["excluded"]:
            rows.append(r); continue
        P = L[f"{n}{pole_name(s)}"]
        samp = np.sort(pole_rng(seed, layer, n, s, FIRINGS).choice(usable, min(a.max_firings, len(usable)),
                                                                     replace=False))
        docs, cnt = np.unique(samp // DOC, return_counts=True)
        sh = cnt / cnt.sum()
        # control 3 pool: same documents, has a next token, not a recorded firing of this pole
        pool = (docs[:, None] * DOC + np.arange(DOC - 1)[None, :]).ravel()
        pool = np.setdiff1d(pool, rec_all, assume_unique=False)
        # Deviation 1: position-matched draw over 16 bins of 128 tokens
        rng = pole_rng(seed, layer, n, s, MATCHED)
        fbin = (samp % DOC) // BIN
        pbin = (pool % DOC) // BIN
        want = alloc(np.bincount(fbin, minlength=DOC // BIN).astype(float), a.shuffled)
        matched, short = [], False
        for b in range(DOC // BIN):
            cand = pool[pbin == b]
            if want[b] == 0:
                continue
            if len(cand) < want[b]:
                short = True
                matched.append(cand)
            else:
                matched.append(rng.choice(cand, want[b], replace=False))
        matched = np.sort(np.concatenate(matched))
        uniform = np.sort(pole_rng(seed, layer, n, s, UNIFORM).choice(pool, min(a.shuffled, len(pool)),
                                                                       replace=False))
        PF = pct(P, tid[samp + 1]).mean()
        PM = pct(P, tid[matched + 1]).mean()
        PU = pct(P, tid[uniform + 1]).mean()
        PR = np.mean([pct(L[f"{o}{pole_name(s)}"], tid[samp + 1]).mean() for o in q["controls"]])
        t2 = samp[(samp % DOC) < DOC - 2]
        base = float((nxt_counts * P.astype(np.float64)).sum() / nxt_counts.sum() * (100.0 / Q))
        eff = 1.0 / np.sum(sh ** 2)
        r.update(scored=len(samp), docs=len(docs), eff_docs=eff, concentrated=eff < a.conc,
                 shuffled_n=len(matched), thin_baseline=short or len(matched) < a.shuffled,
                 pct_fire=PF, pct_shuffled=PM, pct_uniform=PU, pct_random=PR, base_rate=base,
                 ex_S=PF - PM, ex_R=PF - PR, ex_U=PF - PU,
                 pct_t0=pct(P, tid[samp]).mean(), pct_t2=pct(P, tid[t2 + 2]).mean() if len(t2) else np.nan,
                 pos_fire_median=float(np.median(samp % DOC)), pos_shuf_median=float(np.median(matched % DOC)),
                 pos_unif_median=float(np.median(uniform % DOC)),
                 first128_fire=float(np.mean(samp % DOC < BIN)), first128_shuf=float(np.mean(matched % DOC < BIN)),
                 first128_unif=float(np.mean(uniform % DOC < BIN)))
        # sanity: no scored or baseline position is the last token of a document; baselines avoid firings
        assert not np.any(samp % DOC == DOC - 1) and not np.any(matched % DOC == DOC - 1)
        assert not np.isin(matched, rec_all).any() and not np.isin(uniform, rec_all).any()
        assert set(np.unique(matched // DOC)) <= set(docs)
        rows.append(r)
    print(f"layer {layer}: {sum(1 for r in rows if r['layer'] == layer and not r['excluded'])}/"
          f"{len(d['poles'])} poles scored", flush=True)

pd.DataFrame(rows).to_parquet(a.o, index=False)
print(f"{a.o}: {len(rows)} poles")
