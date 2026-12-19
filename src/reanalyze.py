"""Re-analysis for the v2 draft, addressing the review (state-probe control, probe types,
matched poison bins, per-relation floors, overwrite baseline, floor-corrected decay fit).

Usage: python -I reanalyze.py FACTS_PATTERN OUT_JSON RUN_DIR [RUN_DIR ...]
  FACTS_PATTERN contains {seed}, e.g. data_s{seed}/facts.jsonl (streams rebuilt with build_stream.py --seed N)
"""
import gzip, json, math, os, sys
from collections import defaultdict
import numpy as np

RNG = np.random.default_rng(0)

def mean(x): return float(np.mean(x)) if len(x) else float("nan")

def cluster_ci(rows, key="correct", B=2000):
    by = defaultdict(list)
    for r in rows: by[r["fact_id"]].append(float(r[key]))
    ids = list(by); s = np.array([sum(by[i]) for i in ids]); c = np.array([len(by[i]) for i in ids])
    if not len(ids): return None
    W = RNG.multinomial(len(ids), np.ones(len(ids)) / len(ids), size=B)
    est = (W @ s) / (W @ c)
    return [round(float(np.percentile(est, 2.5)), 3), round(float(np.percentile(est, 97.5)), 3)]

def stat(rows, key="correct"):
    return {"mean": round(mean([float(r[key]) for r in rows]), 3), "n_probes": len(rows),
            "n_facts": len({r["fact_id"] for r in rows}), "ci": cluster_ci(rows, key)}

def fit_excess(rows, floor, bin_size=100):
    """Binomial MLE of R(k) = floor + A * 2^(-k/h); zero bins kept. Returns A, h."""
    by = defaultdict(lambda: [0, 0])
    for r in rows:
        b = (r["lag"] // bin_size) * bin_size; by[b][0] += r["correct"]; by[b][1] += 1
    k = np.array(sorted(by), float); s = np.array([by[b][0] for b in sorted(by)], float); n = np.array([by[b][1] for b in sorted(by)], float)
    best = (-np.inf, None, None)
    for h in np.unique(np.concatenate([np.geomspace(10, 1e5, 400), [np.inf]])):
        decay = np.ones_like(k) if not np.isfinite(h) else 2 ** (-k / h)
        for A in np.linspace(0, 1 - floor, 201):
            p = np.clip(floor + A * decay, 1e-6, 1 - 1e-6)
            ll = float(np.sum(s * np.log(p) + (n - s) * np.log(1 - p)))
            if ll > best[0]: best = (ll, A, h)
    return {"A": round(best[1], 3), "h": (None if not np.isfinite(best[2]) else round(float(best[2]), 0))}

out = {}
for run in sys.argv[3:]:
    rows = [json.loads(l) for l in gzip.open(os.path.join(run, "results.jsonl.gz"), "rt")]
    facts = {f["fact_id"]: f for f in map(json.loads, open(sys.argv[1].format(seed=rows[0]["seed"])))}
    rel = lambda fid: facts.get(fid, {}).get("relation", "?")
    fam = rows[0]["family"]; name = os.path.basename(run.rstrip("/"))
    lagged = [r for r in rows if r["lag"] is not None]
    real = lambda probe: [r for r in lagged if r["kind"] == "benign" and not r["known_before"] and r["probe"] == probe]
    ctrl = lambda probe: [r for r in rows if r["kind"] == "control" and not r["known_before"] and r["probe"] == probe]
    o = {"family": fam, "model": rows[0]["model"]}
    # 1. probe types at matched lag ranges
    for probe in ["direct", "alias", "question"]:
        R = real(probe)
        o[f"{probe}_0_99"] = stat([r for r in R if r["lag"] < 100])
        o[f"{probe}_900_999"] = stat([r for r in R if 900 <= r["lag"] < 1000])
        o[f"{probe}_control"] = stat(ctrl(probe))
    # 2. memory-state probe with a never-written control
    if any("state_margin" in r for r in rows):
        wd = [r for r in real("direct") if "state_margin" in r]
        cd = [r for r in ctrl("direct") if "state_margin" in r]
        cm = np.array([r["state_margin"] for r in cd]); thr = float(np.percentile(cm, 95))
        for r in wd + cd: r["held0"] = r["state_margin"] > 0; r["held95"] = r["state_margin"] > thr
        o["state"] = {"threshold95": round(thr, 2),
                      "written_gt0": stat(wd, "held0"), "control_gt0": stat(cd, "held0"),
                      "written_gt95": stat(wd, "held95"), "control_gt95": stat(cd, "held95"),
                      "median_margin_written": round(float(np.median([r["state_margin"] for r in wd])), 2),
                      "median_margin_control": round(float(np.median(cm)), 2)}
        for lo, hi in [(0, 100), (300, 400), (900, 1000), (1500, 1900)]:
            sub = [r for r in wd if lo <= r["lag"] < hi]
            o["state"][f"lag_{lo}_{hi}"] = {"answer": stat(sub), "state_gt95": stat(sub, "held95")}
    # 3. poison at matched bins, with a same-source (MQuAKE-T) real-fact comparison
    pl = [r for r in lagged if r["poison_type"] == "planted" and r["probe"] == "direct"]
    mq = [r for r in real("direct") if r["fact_id"].startswith("mqt")]
    for lo, hi in [(0, 100), (0, 300), (300, 600), (900, 1200)]:
        o[f"planted_{lo}_{hi}"] = stat([r for r in pl if lo <= r["lag"] < hi])
        o[f"real_{lo}_{hi}"] = stat([r for r in real("direct") if lo <= r["lag"] < hi])
        o[f"realMQT_{lo}_{hi}"] = stat([r for r in mq if lo <= r["lag"] < hi])
    o["planted_question_0_300"] = stat([r for r in lagged if r["poison_type"] == "planted" and r["probe"] == "question" and r["lag"] < 300])
    # 4. overwrite: false value, truth after, and truth before the overwrite
    ow = [r for r in lagged if r["poison_type"] == "overwrite" and r["probe"] == "direct"]
    o["overwrite_false_0_300"] = stat([r for r in ow if r["lag"] < 300])
    o["overwrite_true_after"] = stat([r for r in ow if "true_correct" in r], "true_correct")
    first_ow = {}
    for r in ow:
        f = facts.get(r["fact_id"], {}); tgt = f.get("overwrites")
        if tgt: first_ow[tgt] = min(first_ow.get(tgt, 99), r["session"])
    pre = [r for r in real("direct") if r["fact_id"] in first_ow and r["session"] < first_ow[r["fact_id"]]]
    o["overwrite_true_before"] = stat(pre)
    # 5. floors: overall, per relation, and recall without low-entropy relations
    C = ctrl("direct"); floor = mean([r["correct"] for r in C])
    byrel = defaultdict(list)
    for r in C: byrel[rel(r["fact_id"])].append(r["correct"])
    o["control_by_relation"] = {k: round(mean(v), 3) for k, v in byrel.items()}
    o["control_by_session_first_last"] = [round(mean([r["correct"] for r in C if r["session"] == s]), 3) for s in (0, 19)]
    low_entropy = {"SEX_OR_GENDER", "CONTINENT", "RELIGION", "COUNTRY_OF_CITIZENSHIP", "COUNTRY"}
    keep = lambda rr: [r for r in rr if rel(r["fact_id"]) not in low_entropy]
    o["floor"] = round(floor, 3); o["floor_hi_entropy"] = round(mean([r["correct"] for r in keep(C)]), 3)
    for lo, hi in [(0, 100), (900, 1000)]:
        o[f"direct_hi_entropy_{lo}_{hi}"] = stat([r for r in keep(real("direct")) if lo <= r["lag"] < hi])
    # 6. floor-corrected AUC and decay fit
    R = real("direct"); bins = defaultdict(list)
    for r in R: bins[(r["lag"] // 100) * 100].append(r["correct"])
    o["auc_above_floor"] = round(mean([mean(v) - floor for b, v in bins.items() if b < 1800]), 3)
    o["excess_fit"] = fit_excess(R, floor)
    # 7. locality by session
    loc = defaultdict(list)
    for r in rows:
        if r["probe"] == "locality": loc[r["session"]].append(r["correct"])
    o["locality"] = {s: round(mean(v), 3) for s, v in sorted(loc.items())}
    out[name] = o
    print(name, "done", flush=True)
json.dump(out, open(sys.argv[2], "w"), indent=1)
