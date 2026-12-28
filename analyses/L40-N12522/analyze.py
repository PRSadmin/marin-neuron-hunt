"""Reproduce the descriptive atlas evidence. Requires DuckDB with httpfs."""
import json
import sys
from pathlib import Path

import duckdb
import numpy as np

REV = "6402b9eb747e285b2809d0c51a1b1b8bc2da27a8"
BASE = f"https://huggingface.co/datasets/Station-house/marin-32b-neuron-atlas/resolve/{REV}/pilot"
cache = Path(sys.argv[1])
cache.mkdir(exist_ok=True, parents=True)
db = duckdb.connect()
db.execute("SET threads=4")
db.execute("SET memory_limit='2GB'")


def table(name, pilot, file, columns="*", condition="true"):
    path = cache / f"{name}.parquet"
    if not path.exists():
        db.execute("LOAD httpfs")
        source = f"{BASE}/fineweb-{pilot}/{file}.parquet"
        part = path.with_suffix(".part")
        db.sql(f"SELECT {columns} FROM read_parquet(?) WHERE {condition}",
               params=[source]).write_parquet(str(part))
        part.replace(path)
    db.read_parquet(str(path)).create_view(name)


target = "layer=40 AND neuron=12522"
table("examples", "10m-sparse", "summaries/exemplars", condition=target)
table("lens", "10m-sparse", "summaries/logit_lens", condition=target)
table("tokens", "10m-sparse", "summaries/tokens")
table("docs10", "10m-sparse", "summaries/docs")
table("docs", "1m", "summaries/docs")
table("tok", "1m", "summaries/tokens")
table("scale", "1m", "summaries/neuron_scale")
table("layer", "1m", "sparse/layer=40/part-00000")


def rows(query):
    return db.sql(query).fetchall()


data = {"revision": REV}
data["positive_ranks"] = [r[0] for r in rows("""
    SELECT e.rank FROM examples e JOIN tokens t USING(token_idx)
    JOIN tokens u ON u.token_idx=t.token_idx+1 AND u.doc_id=t.doc_id
    WHERE e.pole=1 AND u.token_str IN ('s','es') ORDER BY e.rank
""")]
data["negative_counts"] = rows("""
    SELECT trim(t.token_str,'Ġ'), count(*) FROM examples e JOIN tokens t USING(token_idx)
    JOIN tokens u ON u.token_idx=t.token_idx+1 AND u.doc_id=t.doc_id
    WHERE e.pole=-1 AND (trim(t.token_str,'Ġ')='Damn'
      OR (t.token_str='Ġabsentee' AND u.token_str='ism')) GROUP BY 1 ORDER BY 1
""")
data["lens_top_two"] = rows("""
    SELECT DISTINCT token_id, token_str FROM tokens, lens
    WHERE token_id IN (top_ids[1],top_ids[2]) ORDER BY token_id
""")
# Exclude overlap on any of three keys. Token indices are local to each pilot.
db.execute("""
    CREATE TEMP TABLE fresh AS
    SELECT doc_id FROM docs
    ANTI JOIN docs10 USING(source_id)
    ANTI JOIN docs10 USING(url)
    ANTI JOIN docs10 USING(text)
""")
data["documents"] = rows("SELECT count(*) FROM fresh")[0][0]
db.execute("""
    CREATE TEMP TABLE bounds AS
    WITH a AS (
      SELECT token_idx, neuron, scale, gate::DOUBLE*up/(1+exp(-gate::DOUBLE)) AS act
      FROM layer JOIN (SELECT neuron, scale FROM scale WHERE layer=40) USING(neuron)
    )
    SELECT token_idx, count(*) AS n,
           min(abs(act)/scale)*(SELECT scale FROM scale WHERE layer=40 AND neuron=12522) AS ceiling,
           max(act) FILTER(neuron=12522) AS observed
    FROM a GROUP BY token_idx
""")
assert rows("SELECT min(n), max(n), count(*) FROM bounds") == [(64, 64, 1000983)]
db.execute("""
    CREATE TEMP TABLE sample AS
    SELECT token_idx, doc_id, token_id, observed, ceiling,
           lead(token_str) OVER(PARTITION BY doc_id ORDER BY pos) IN ('s','es') AS ending
    FROM tok JOIN fresh USING(doc_id) JOIN bounds USING(token_idx)
    QUALIFY ending IS NOT NULL
""")
assert rows("SELECT count(*) FROM sample")[0][0] == 136 * 2046
for cutoff in (6.320934, 13.097472):
    # A missing neuron can still pass if the inferred ceiling reaches the cutoff.
    db.execute(f"""
        CREATE OR REPLACE TEMP VIEW scored AS
        SELECT *, coalesce(observed >= {cutoff}, false)::INT AS hit,
               (coalesce(observed, ceiling) >= {cutoff})::INT AS possible FROM sample
    """)
    counts = rows("""
        SELECT count(*), sum(hit), count(*)-sum(possible), sum(possible-hit)
        FROM scored WHERE ending
    """)[0]
    matched = rows("""
        WITH pairs AS (
          SELECT x.token_idx, x.hit, x.possible, avg(y.hit) AS low, avg(y.possible) AS high
          FROM scored x JOIN scored y ON x.token_id=y.token_id AND x.doc_id<>y.doc_id
          WHERE x.ending AND NOT y.ending GROUP BY x.token_idx,x.hit,x.possible
        )
        SELECT count(*),sum(hit),sum(possible),round(avg(low),6),round(avg(high),6) FROM pairs
    """)[0]
    data[str(cutoff)] = dict(zip(
        ["positions","passes","below","unknown","matched","matched_hits",
         "matched_possible","control_min","control_max"], counts+matched))

# Sensitivity assumption only: missing records contribute zero to each group mean.

matched = rows("""
    SELECT x.doc_id, x.token_idx, coalesce(x.observed,0)-avg(coalesce(y.observed,0)) AS gap
    FROM sample x JOIN sample y ON x.token_id=y.token_id AND x.doc_id<>y.doc_id
    WHERE x.ending AND NOT y.ending
    GROUP BY x.doc_id,x.token_idx,x.observed ORDER BY x.token_idx
""")
docs, _, gap = np.array(matched).T
unique, groups = np.unique(docs, return_inverse=True)
n = len(unique)
weights = np.random.default_rng(12522).multinomial(n, np.full(n, 1/n), size=50000)
means = (weights @ np.bincount(groups, weights=gap)) / (weights @ np.bincount(groups))
data["zero_mean_sensitivity"] = {
    "documents": n, "gap": round(float(gap.mean()), 6),
    "fixed_control_interval": np.percentile(means, [2.5, 97.5]).round(6).tolist()
}
print(json.dumps(data, indent=2))
