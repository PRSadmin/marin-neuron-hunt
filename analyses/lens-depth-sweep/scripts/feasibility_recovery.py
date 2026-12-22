import duckdb, numpy as np, sys, time
c = duckdb.connect()
c.sql("INSTALL httpfs; LOAD httpfs;")
base = "hf://datasets/Station-house/marin-32b-neuron-atlas@6402b9eb747e285b2809d0c51a1b1b8bc2da27a8/pilot/fineweb-10m-sparse"
ps = "data/atlas/pole_stats.parquet"
rng = np.random.default_rng(2026)          # not the study's seeds (63, 6363, 6364)
for layer in [18, 30, 42, 54]:             # no stage 1, stability or pilot layer
    ns = sorted(int(x) for x in rng.choice(27648, 6, replace=False))
    t = time.time()
    rows = c.sql(f"""
      with s as (
        select neuron, gate / (1 + exp(-gate)) * up as a
        from '{base}/sparse/layer={layer:02d}/sorted-00000.parquet'
        where neuron in ({','.join(map(str, ns))}))
      select p.neuron,
        round(0.001*p.n*p.frac_pos) exp_pos, count(*) filter (where s.a >= p.pos_q999) rec_pos,
        round(0.001*p.n*(1-p.frac_pos)) exp_neg, count(*) filter (where -s.a >= p.neg_q999) rec_neg
      from '{ps}' p left join s using (neuron)
      where p.layer = {layer} and p.neuron in ({','.join(map(str, ns))})
      group by all order by p.neuron""").fetchall()
    for r in rows:
        print(layer, *r, f"pos {r[2]/r[1]:.0%}", f"neg {r[4]/r[3]:.0%}", flush=True)
    print(f"# layer {layer}: {time.time()-t:.0f}s", flush=True)
