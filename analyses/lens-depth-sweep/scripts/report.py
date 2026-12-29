"""Per-layer table, chart and verdict numbers (DESIGN.md: Noise, Readout, Verdict).

  report.py results.parquet -o OUT [--sample sample.json] [--lens-match lens/match.csv]
  report.py results.parquet -o OUT --positive-control         # pass rule for the three positive-control poles
  report.py results.parquet -o OUT --compare other.parquet     # stability check: per-layer medians vs intervals
"""
import argparse, json, os
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("results")
ap.add_argument("-o", required=True)
ap.add_argument("--sample")
ap.add_argument("--lens-match")
ap.add_argument("--positive-control", action="store_true")
ap.add_argument("--compare")
ap.add_argument("--boot", type=int, default=1000)
ap.add_argument("--seed", type=int, default=63)
ap.add_argument("--test-from", type=int, default=16)
ap.add_argument("--minimum", type=float, default=1.0)       # smallest rise treated as real, percentile points
ap.add_argument("--informative", type=float, default=5.0)
a = ap.parse_args()
os.makedirs(a.o, exist_ok=True)
R = pd.read_parquet(a.results)
R["excluded"] = R.excluded.astype(bool)
K = R[~R.excluded].copy()
for col in ("concentrated", "thin_baseline"):          # object dtype when excluded poles leave NaN
    if col in K:
        K[col] = K[col].astype(bool)

if a.positive_control:
    out = K[["layer", "neuron", "pole", "recorded", "usable", "scored", "pct_fire", "pct_shuffled", "ex_S",
             "ex_R", "ex_U"]].copy()
    out["pass"] = out.ex_S >= a.informative
    missing = R[R.excluded][["layer", "neuron", "pole", "usable"]]
    ok = len(missing) == 0 and bool(out["pass"].all())
    txt = out.round(2).to_string(index=False)
    txt += f"\n\nexcluded (< 30 firings): {len(missing)}\npositive control: {'PASS' if ok else 'FAIL'}\n"
    open(f"{a.o}/positive_control.txt", "w").write(txt)
    print(txt); raise SystemExit(0 if ok else 1)


def ranks(x):
    return pd.Series(x).rank(method="average").values


def spearman(x, y):
    if len(x) < 3:
        return np.nan
    return float(np.corrcoef(ranks(x), ranks(y))[0, 1])


def two_piece(x, y):
    """Continuous two-piece linear fit, breakpoint by least squares over integer layers 20..56."""
    best = None
    for b in range(20, 57):
        X = np.column_stack([np.ones_like(x), x, np.maximum(x - b, 0)])
        c, *_ = np.linalg.lstsq(X, y, rcond=None)
        sse = float(((X @ c - y) ** 2).sum())
        if best is None or sse < best[0]:
            best = (sse, c, b)
    _, c, b = best
    f = lambda t: c[0] + c[1] * t + c[2] * max(t - b, 0)
    return f(60) - f(16), b


def slope(x, y):
    return float(np.polyfit(x, y, 1)[0])


def stats(df, col, tested):
    """Verdict and descriptive numbers for one measure on one set of poles."""
    med = df.groupby("layer")[col].median()
    T = df[df.layer.isin(tested)]
    mt = med[med.index.isin(tested)]
    x, y = mt.index.values.astype(float), mt.values
    rise, bp = two_piece(x, y) if len(x) >= 4 else (np.nan, np.nan)
    early = T[T.layer.between(16, 31)][col].median()
    late = T[T.layer.between(48, 63)][col].median()
    return dict(rho=spearman(T.layer.values, T[col].values), rise=rise, breakpoint=bp,
                slope=slope(x, y) if len(x) >= 2 else np.nan, early=early, late=late,
                ratio=late / early if early else np.nan, medians=med)


layers = sorted(K.layer.unique().tolist())
if a.sample:
    S = json.load(open(a.sample))
    neurons = {int(l): d["neurons"] for l, d in S["layers"].items()}
    n_poles = {int(l): len(d["poles"]) for l, d in S["layers"].items()}
    layers = sorted(neurons)
else:
    neurons = {l: sorted(R[R.layer == l].neuron.unique().tolist()) for l in layers}
    n_poles = R.groupby("layer").size().to_dict()
tested = [l for l in layers if l >= a.test_from]

# subsets for the sensitivity checks, fixed on the original data
rec_median = K.recovery.median()
subsets = {"all": lambda d: d,
           "high_recovery": lambda d: d[d.recovery >= rec_median],
           "no_concentrated": lambda d: d[~d.concentrated]}

point = {(s, m): stats(f(K), m, tested) for s, f in subsets.items() for m in ("ex_S", "ex_R")}
rng = np.random.default_rng(a.seed)
by = {l: K[K.layer == l] for l in layers}
keys = ["rho", "rise", "breakpoint", "slope"]
boot = {k: {kk: [] for kk in keys} for k in point}
boot_med = {(s, m): {l: [] for l in layers} for s in subsets for m in ("ex_S", "ex_R")}
boot_inf = {l: [] for l in layers}
for i in range(a.boot):
    parts = []
    for l in layers:
        pick = rng.choice(neurons[l], len(neurons[l]), replace=True)
        g = by[l].set_index("neuron")
        parts.append(g.loc[[n for n in pick if n in g.index]].reset_index())
    B = pd.concat(parts, ignore_index=True)
    for (s, m) in point:
        st = stats(subsets[s](B), m, tested)
        for kk in keys:
            boot[(s, m)][kk].append(st[kk])
        for l, v in st["medians"].items():
            boot_med[(s, m)][l].append(v)
    for l, g in B.groupby("layer"):
        boot_inf[l].append(float((g.ex_S >= a.informative).mean()))


def ci(v):
    v = np.asarray(v, float); v = v[~np.isnan(v)]
    return (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) if len(v) else (np.nan, np.nan)


def verdict(s):
    rlo, rhi = ci(boot[(s, "ex_S")]["rise"]); clo, _ = ci(boot[(s, "ex_S")]["rho"])
    if rlo >= a.minimum and clo > 0:
        return "holds"
    if rhi < a.minimum:
        return "refuted"
    return "inconclusive"


# retention floor
kept = K.groupby("layer").size().reindex(layers, fill_value=0)
thin = {l: kept[l] < n_poles[l] / 2 for l in layers}
meet = sum(not thin[l] for l in tested)
uninformative = meet < len(tested) - 2
v = {s: verdict(s) for s in subsets}
final = "uninformative" if uninformative else (v["all"] if v["high_recovery"] == v["all"] == v["no_concentrated"]
                                              else "inconclusive")

# per-layer table
match = pd.read_csv(a.lens_match) if a.lens_match and os.path.exists(a.lens_match) else None
rows = []
for l in layers:
    g, r = by[l], R[R.layer == l]
    lo, hi = ci(boot_med[("all", "ex_S")][l])
    row = dict(layer=l, poles=int(n_poles[l]), kept=len(g), dropped=int(r.excluded.sum()), thin=thin[l],
               median_firings=float(r.usable.median()), median_recovery=float(r.recovery.median()),
               share_concentrated=float(g.concentrated.mean()) if len(g) else np.nan,
               share_thin_baseline=float(g.thin_baseline.mean()) if len(g) else np.nan,
               ex_S=g.ex_S.median(), ex_S_lo=lo, ex_S_hi=hi,
               ex_S_q25=g.ex_S.quantile(.25), ex_S_q75=g.ex_S.quantile(.75),
               ex_R=g.ex_R.median(), ex_R_q25=g.ex_R.quantile(.25), ex_R_q75=g.ex_R.quantile(.75),
               ex_U=g.ex_U.median(), pct_shuffled=g.pct_shuffled.median(), base_rate=g.base_rate.median(),
               informative_S=float((g.ex_S >= a.informative).mean()),
               informative_R=float((g.ex_R >= a.informative).mean()),
               pct_t0=g.pct_t0.median(), pct_t1=g.pct_fire.median(), pct_t2=g.pct_t2.median(),
               pos_fire=g.pos_fire_median.median(), pos_shuf=g.pos_shuf_median.median(),
               pos_unif=g.pos_unif_median.median(), first128_fire=g.first128_fire.median(),
               first128_shuf=g.first128_shuf.median(), first128_unif=g.first128_unif.median())
    if match is not None:
        mm = match[match.layer == l]
        row.update(lens_top_exact=int((mm.top == 10).sum()), lens_bottom_exact=int((mm.bottom == 10).sum()),
                   lens_below9=int(((mm.top < 9) | (mm.bottom < 9)).sum()), lens_neurons=len(mm))
    rows.append(row)
table = pd.DataFrame(rows)
table.to_csv(f"{a.o}/table.csv", index=False)
onset = next((r["layer"] for r in rows if r["ex_S_lo"] > a.minimum), None)

# recovery checks
T = K[K.layer.isin(tested)]
within = [spearman(g.recovery.values, g.ex_S.values) for _, g in T.groupby("layer") if len(g) >= 3]
recov = dict(recovery_vs_layer=spearman(T.layer.values, T.recovery.values),
             exS_vs_recovery_within_layer=float(np.nanmean(within)) if within else np.nan,
             median_recovery=float(rec_median))

res = dict(final=final, uninformative=uninformative, layers_meeting_floor=int(meet), tested_layers=tested,
           verdicts=v, onset_layer=onset, recovery=recov, poles_kept=int(len(K)), poles_total=int(len(R)))
for (s, m), p in point.items():
    res[f"{s}/{m}"] = {k: dict(point=p[k], ci=ci(boot[(s, m)][k])) for k in keys} | dict(
        early_16_31=p["early"], late_48_63=p["late"], ratio=p["ratio"])
with open(f"{a.o}/verdict.json", "w") as f:
    json.dump(res, f, indent=1, default=float)

# chart
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(9, 4.8))
ax.axvspan(a.test_from - 1, max(layers) + 2, color="#0d7680", alpha=.07, lw=0)
ax.axhline(0, color="#888", lw=.8)
ax.axhline(a.minimum, color="#888", lw=.8, ls=":")
x = table.layer.values
ax.errorbar(x, table.ex_S, yerr=[table.ex_S - table.ex_S_lo, table.ex_S_hi - table.ex_S], fmt="o-",
            color="#0d7680", capsize=3, label="excess over shuffled positions (median, 95% CI)")
ax.plot(x, table.ex_R, "s--", color="#990f3d", ms=4, label="excess over random neurons (median)")
for l, t in thin.items():
    if t:
        ax.plot([l], [table.set_index("layer").ex_S[l]], "o", mfc="white", mec="#0d7680")
ax.set_xlabel("layer"); ax.set_ylabel("excess, percentile points")
ax2 = ax.twinx()
ax2.bar(x, table.informative_S, width=1.6, color="#5b4f4a", alpha=.18, label="informative share (ex_S ≥ 5)")
ax2.set_ylim(0, 1); ax2.set_ylabel("informative share")
h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8, frameon=False)
ax.set_zorder(ax2.get_zorder() + 1); ax.patch.set_visible(False)
fig.tight_layout(); fig.savefig(f"{a.o}/chart.png", dpi=150)

# stability comparison
if a.compare:
    C = pd.read_parquet(a.compare); C = C[~C.excluded]
    crng = np.random.default_rng(a.seed + 1)
    lines = []
    for l in sorted(C.layer.unique()):
        g = C[C.layer == l]; ns = g.neuron.unique()
        bs = []
        for _ in range(a.boot):
            pick = crng.choice(ns, len(ns), replace=True)
            gg = g.set_index("neuron").loc[pick]
            bs.append(gg.ex_S.median())
        clo, chi = ci(bs); cm = g.ex_S.median()
        mm = table.set_index("layer").loc[l]
        ok = (clo <= mm.ex_S <= chi) and (mm.ex_S_lo <= cm <= mm.ex_S_hi)
        lines.append(dict(layer=l, main=mm.ex_S, main_lo=mm.ex_S_lo, main_hi=mm.ex_S_hi, stability=cm,
                          stab_lo=clo, stab_hi=chi, within_each_other=ok))
    pd.DataFrame(lines).to_csv(f"{a.o}/stability.csv", index=False)

pd.set_option("display.width", 220)
print(table[["layer", "kept", "dropped", "thin", "median_recovery", "ex_S", "ex_S_lo", "ex_S_hi", "ex_R",
             "ex_U", "informative_S"]].round(2).to_string(index=False))
print(json.dumps({k: res[k] for k in ["final", "verdicts", "uninformative", "layers_meeting_floor", "onset_layer",
                                      "recovery"]}, default=float, indent=1))
for s in subsets:
    r = res[f"{s}/ex_S"]
    print(f"{s:16s} rise {r['rise']['point']:.2f} {np.round(r['rise']['ci'], 2)}  "
          f"rho {r['rho']['point']:.3f} {np.round(r['rho']['ci'], 3)}")
