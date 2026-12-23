"""Read the sampled neurons' recorded activations from the sparse tier, one remote query per layer.

Writes firings/layer=LL.parquet with (neuron, token_idx, a), a = gate * sigmoid(gate) * up, for every recorded
position of the sampled neurons (thresholds are applied in score.py).
"""
import argparse, os, time
import duckdb
from common import BASE, load_sample

ap = argparse.ArgumentParser()
ap.add_argument("sample")
ap.add_argument("-o", required=True)
a = ap.parse_args()
os.makedirs(a.o, exist_ok=True)
S = load_sample(a.sample)
c = duckdb.connect()
c.sql("INSTALL httpfs; LOAD httpfs; SET enable_progress_bar=false;")
for layer, d in S["layers"].items():
    p = f"{a.o}/layer={int(layer):02d}.parquet"
    if os.path.exists(p):
        print(f"layer {layer}: cached"); continue
    t = time.time()
    c.sql(f"""copy (select neuron, token_idx, (gate / (1 + exp(-gate)) * up)::float as a
                    from '{BASE}/sparse/layer={int(layer):02d}/sorted-00000.parquet'
                    where neuron in ({','.join(map(str, d['neurons']))})
                    order by neuron, token_idx) to '{p}.tmp' (format parquet)""")
    os.replace(f"{p}.tmp", p)
    n = c.sql(f"select count(*), count(distinct neuron) from '{p}'").fetchall()[0]
    print(f"layer {layer}: {n[0]} rows for {n[1]}/{len(d['neurons'])} neurons, {time.time() - t:.0f}s", flush=True)
