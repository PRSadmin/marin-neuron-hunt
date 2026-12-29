"""Pre-run check for the full-ranking metric, on the same off-sample poles as feasibility_excess_spread.py.

1. Rebuild the logit lens from the weights: v_i = W_U @ (W_down[:, i] * final_norm.weight).
2. Check its top/bottom 10 against the atlas logit_lens table.
3. Score each pole by the lens percentile of the token that actually came next (1 = the lens's top token),
   at firings vs at non-firing positions in the same documents, and vs 10 random same-layer neurons.
Same seed (2027), layers (18, 30, 42, 54) and draw order as feasibility_excess_spread.py.
"""
import json, os, struct, urllib.request
import duckdb, numpy as np, pandas as pd

REPO = "https://huggingface.co/marin-community/marin-32b-base/resolve/f19b346615212ff9a6d92c10861a9cdb100cbf97/"
BASE = ("hf://datasets/Station-house/marin-32b-neuron-atlas@6402b9eb747e285b2809d0c51a1b1b8bc2da27a8"
        "/pilot/fineweb-10m-sparse")
DOC, V, CACHE = 2048, 128256, "out/weights"
os.makedirs(CACHE, exist_ok=True)
index = json.load(urllib.request.urlopen(REPO + "model.safetensors.index.json"))["weight_map"]

def get(url, start, end):
    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end - 1}"})
    with urllib.request.urlopen(req) as r:
        buf = bytearray()
        while chunk := r.read(1 << 24):
            buf += chunk
    assert len(buf) == end - start
    return bytes(buf)

headers = {}
def tensor(name):
    """Read one tensor from its shard by HTTP range request; return a float32 array."""
    url = REPO + index[name]
    if url not in headers:
        n = struct.unpack("<Q", get(url, 0, 8))[0]
        headers[url] = (8 + n, json.loads(get(url, 8, 8 + n)))
    off, h = headers[url]
    meta = h[name]
    a, b = meta["data_offsets"]
    buf = get(url, off + a, off + b)
    if meta["dtype"] == "F32":
        return np.frombuffer(buf, dtype="<f4").reshape(meta["shape"])
    assert meta["dtype"] == "BF16", meta["dtype"]
    raw = np.frombuffer(buf, dtype="<u2")
    return (raw.astype(np.uint32) << 16).view(np.float32).reshape(meta["shape"])

def cached(name):
    p = f"{CACHE}/{name}.npy"
    if not os.path.exists(p):
        np.save(p, tensor(name))
    return np.load(p, mmap_mode="r")

W_U = np.ascontiguousarray(cached("lm_head.weight"))          # [V, 5120]
g = np.asarray(cached("model.norm.weight"))                    # [5120]
assert W_U.shape == (V, 5120)

c = duckdb.connect(); c.sql("INSTALL httpfs; LOAD httpfs;")
tid = c.sql("select token_id from 'data/atlas/tokens.parquet' order by token_idx").df().token_id.values
ll = c.sql("select * from 'data/atlas/logit_lens.parquet'").df().set_index(["layer", "neuron"])
ps = c.sql("select * from 'data/atlas/pole_stats.parquet'").df().set_index(["layer", "neuron"])

def pct(v, tokens):
    """Percentile of each token's lens value among all V tokens (1 = highest)."""
    s = np.sort(v)
    return np.searchsorted(s, v[tokens], side="left") / (V - 1)

rng = np.random.default_rng(2027)
rows, match = [], []
for layer in [18, 30, 42, 54]:
    ns = sorted(int(x) for x in rng.choice(27648, 12, replace=False))
    W_down = tensor(f"model.layers.{layer}.mlp.down_proj.weight")   # [5120, 27648], streamed, not cached
    vec = {}
    def lens(n):
        if n not in vec:
            vec[n] = W_U @ (W_down[:, n] * g)
        return vec[n]
    sp = c.sql(f"""select neuron, token_idx, gate / (1 + exp(-gate)) * up as a
                   from '{BASE}/sparse/layer={layer:02d}/sorted-00000.parquet'
                   where neuron in ({','.join(map(str, ns))})""").df()
    for n in ns:
        v = lens(n)
        top, bot = np.argsort(-v)[:10], np.argsort(v)[:10]
        match.append(dict(layer=layer, neuron=n,
                          top=len(set(top) & set(ll.loc[(layer, n), "top_ids"])),
                          bottom=len(set(bot) & set(ll.loc[(layer, n), "bottom_ids"]))))
        for sign, thr_col, tail_col in [(1, "pos_q999", "top_ids"), (-1, "neg_q999", "bottom_ids")]:
            a = sp[sp.neuron == n]
            fire = np.sort(a.token_idx.values[sign * a.a.values >= ps.loc[(layer, n), thr_col]])
            usable = fire[(fire % DOC) < DOC - 1]
            rec = dict(layer=layer, neuron=n, pole="+" if sign > 0 else "-", firings=len(usable))
            if len(usable) < 30:
                rows.append(rec); continue
            samp = rng.choice(usable, min(500, len(usable)), replace=False)
            others = rng.choice(np.setdiff1d(np.arange(27648), [n]), 10, replace=False)
            docs = np.unique(samp // DOC)
            pool = np.setdiff1d((docs[:, None] * DOC + np.arange(DOC - 1)[None, :]).ravel(), fire)
            shuf = rng.choice(pool, min(500, len(pool)), replace=False)
            own = sign * v
            PF = pct(own, tid[samp + 1]).mean()
            PS = pct(own, tid[shuf + 1]).mean()
            PR = np.mean([pct(sign * lens(int(o)), tid[samp + 1]).mean() for o in others])
            rec.update(PF=100 * PF, PS=100 * PS, PR=100 * PR,
                       exS=100 * (PF - PS), exR=100 * (PF - PR))
            rows.append(rec)
    del W_down
    print(f"layer {layer} done ({len(vec)} lens vectors)", flush=True)

pd.DataFrame(match).to_csv("out/feasibility_lens_match.csv", index=False)
df = pd.DataFrame(rows); df.to_csv("out/feasibility_lens_rank.csv", index=False)
m = pd.DataFrame(match)
print("top-10 overlap with atlas table:", m.top.value_counts().to_dict(), "bottom:", m.bottom.value_counts().to_dict())
k = df.dropna(subset=["exS"])
pd.set_option("display.width", 200); pd.set_option("display.precision", 2)
print(k.groupby("layer")[["PF", "PS", "PR", "exS", "exR"]].median().rename(columns=lambda s: "median_" + s))
print(k.groupby("layer")[["exS", "exR"]].agg(["mean", "std"]))
print(k.groupby("layer").apply(lambda x: pd.Series(dict(
    frac_exS_pos=(x.exS > 0).mean(), frac_exS_gt1=(x.exS > 1).mean(), frac_exS_gt5=(x.exS > 5).mean()))))
print("exS deciles:", np.percentile(k.exS, np.arange(0, 101, 10)).round(2))
