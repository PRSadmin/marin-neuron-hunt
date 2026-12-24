"""Run fetch, lens and score one layer at a time, deleting each layer's lens file once it is scored.

Same scripts and same results as running them over the whole sample; only disk use differs (stage 2's lens files
would need about 17 GB). Per-layer results go to OUT/results/layer=LL.parquet and are joined into OUT/results.parquet.
  run_layers.py SAMPLE OUT
"""
import json, os, subprocess, sys
import pandas as pd

sample, out = sys.argv[1], sys.argv[2]
py, here = sys.executable, os.path.dirname(os.path.abspath(__file__))
S = json.load(open(sample))
for sub in ("firings", "lens", "results", "samples"):
    os.makedirs(f"{out}/{sub}", exist_ok=True)


def run(*args):
    subprocess.run([py, f"{here}/{args[0]}", *args[1:]], check=True)


run("fetch.py", sample, "-o", f"{out}/firings")
for layer, d in S["layers"].items():
    res = f"{out}/results/layer={int(layer):02d}.parquet"
    if os.path.exists(res):
        print(f"layer {layer}: scored already", flush=True); continue
    one = f"{out}/samples/layer={int(layer):02d}.json"
    json.dump(dict(S, layers={layer: d}), open(one, "w"))
    run("lens.py", one, "-o", f"{out}/lens")
    run("score.py", one, f"{out}/firings", f"{out}/lens", "-o", res)
    os.remove(f"{out}/lens/layer={int(layer):02d}.npz")
pd.concat([pd.read_parquet(f"{out}/results/layer={int(l):02d}.parquet") for l in S["layers"]],
          ignore_index=True).to_parquet(f"{out}/results.parquet", index=False)
print(f"{out}/results.parquet written", flush=True)
