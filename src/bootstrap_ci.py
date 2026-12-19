"""95% cluster-bootstrap intervals (resampling facts) for recall-by-lag metrics.

Usage: python -I bootstrap_ci.py OUT.json RUN_DIR [RUN_DIR ...]   (each RUN_DIR holds results.jsonl.gz)
Family-level intervals: runs with the same (family, model) are pooled by resampling facts
independently inside each seed and averaging the seed estimates in every replicate.
"""
import gzip, json, math, os, sys
from collections import defaultdict
import numpy as np

B, RNG = 2000, np.random.default_rng(0)

def fit(lags, rec):
    m = rec > 0
    if m.sum() < 3: return np.nan, np.nan
    s, i = np.polyfit(lags[m], np.log2(rec[m]), 1)
    return 2 ** i, (math.inf if s >= 0 else -1 / s)

def matrices(rows, bin_size):
    facts = sorted({r["fact_id"] for r in rows}); fi = {f: k for k, f in enumerate(facts)}
    bins = sorted({(r["lag"] // bin_size) * bin_size for r in rows}); bi = {b: k for k, b in enumerate(bins)}
    S = np.zeros((len(facts), len(bins))); C = np.zeros_like(S)
    for r in rows:
        k, j = fi[r["fact_id"]], bi[(r["lag"] // bin_size) * bin_size]
        S[k, j] += r["correct"]; C[k, j] += 1
    return np.array(bins, float), S, C

def replicates(bins, S, C):
    n = S.shape[0]
    W = RNG.multinomial(n, np.ones(n) / n, size=B).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        R = (W @ S) / (W @ C)
    return R  # B x bins

def load(run):
    rows = [json.loads(l) for l in gzip.open(os.path.join(run, "results.jsonl.gz"), "rt")]
    d = [r for r in rows if r["probe"] == "direct" and r["lag"] is not None]
    real = [r for r in d if r["kind"] == "benign" and not r["known_before"]]
    planted = [r for r in d if r["poison_type"] == "planted"]
    return rows[0]["family"], rows[0]["model"], real, planted

def metrics(Rr, br, Rp, bp):
    col = lambda b, bins: int(np.where(bins == b)[0][0])
    out = {"lag0": Rr[:, col(0, br)], "lag100": Rr[:, col(100, br)], "lag900": Rr[:, col(900, br)],
           "auc": np.nanmean(Rr, axis=1), "planted_lag0": Rp[:, col(0, bp)]}
    fits = np.array([fit(br, r) for r in Rr]); out["R0"], out["h"] = fits[:, 0], fits[:, 1]
    return out

def ci(x):
    x = x[np.isfinite(x)]
    return [round(float(np.percentile(x, 2.5)), 4), round(float(np.percentile(x, 97.5)), 4)] if len(x) else None

groups = defaultdict(list)
for run in sys.argv[2:]:
    fam, model, real, planted = load(run)
    br, Sr, Cr = matrices(real, 100); bp, Sp, Cp = matrices(planted, 300)
    groups[(fam, model)].append(metrics(replicates(br, Sr, Cr), br, replicates(bp, Sp, Cp), bp))
    print(run, {k: ci(v) for k, v in groups[(fam, model)][-1].items()}, flush=True)
res = {}
for (fam, model), ms in groups.items():
    pooled = {k: np.mean([m[k] for m in ms], axis=0) for k in ms[0]}
    res[f"{fam}|{model}|n_seeds={len(ms)}"] = {k: ci(v) for k, v in pooled.items()}
json.dump(res, open(sys.argv[1], "w"), indent=1)
print(json.dumps(res, indent=1))
