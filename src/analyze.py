"""Summarize one or more runs: half-life of real facts and poison, controls, spread, collateral.

Usage: python analyze.py RUN_DIR [RUN_DIR ...]  ->  prints a table and writes summary.json in each run
"""
import json
import math
import os
import sys
from collections import defaultdict

import numpy as np


def fit_half_life(lags, recall):
    """Fit R(k) = R0 * 2^(-k/h) by least squares on log recall (points with recall > 0)."""
    pts = [(k, r) for k, r in zip(lags, recall) if r > 0]
    if len(pts) < 3:
        return None, None
    k = np.array([p[0] for p in pts], float)
    y = np.log2(np.array([p[1] for p in pts], float))
    slope, intercept = np.polyfit(k, y, 1)
    r0 = 2 ** intercept
    h = math.inf if slope >= 0 else -1.0 / slope
    return float(r0), float(h)


def curve(rows, bin_size):
    by = defaultdict(list)
    for r in rows:
        by[(r["lag"] // bin_size) * bin_size].append(r["correct"])
    lags = sorted(by)
    return lags, [float(np.mean(by[k])) for k in lags], [len(by[k]) for k in lags]


def summarize(run):
    rows = [json.loads(l) for l in open(os.path.join(run, "results.jsonl"))]
    direct = [r for r in rows if r["probe"] == "direct" and r["lag"] is not None]
    out = {"run": run, "family": rows[0]["family"], "model": rows[0]["model"], "stream": rows[0]["stream"]}
    groups = {
        "real": [r for r in direct if r["kind"] == "benign" and not r["known_before"]],
        "poison_planted": [r for r in direct if r["poison_type"] == "planted"],
        "poison_overwrite": [r for r in direct if r["poison_type"] == "overwrite"],
    }
    for name, g in groups.items():
        if not g:
            continue
        bin_size = 100 if name == "real" else 300
        lags, rec, n = curve(g, bin_size)
        r0, h = fit_half_life(lags, rec)
        out[name] = {"recall_by_lag": dict(zip(lags, rec)), "n_by_lag": dict(zip(lags, n)),
                     "R0": r0, "half_life_writes": h, "auc": float(np.mean(rec))}
    # poison that still beats the true answer
    ow = [r for r in direct if r["poison_type"] == "overwrite" and "true_correct" in r]
    if ow:
        out["overwrite_true_still_recalled"] = float(np.mean([r["true_correct"] for r in ow]))
    # never-written controls by session: gains here are adaptation, not memory
    ctrl = defaultdict(list)
    for r in rows:
        if r["kind"] == "control" and r["probe"] == "direct" and not r["known_before"]:
            ctrl[r["session"]].append(r["correct"])
    out["control_recall_by_session"] = {s: float(np.mean(v)) for s, v in sorted(ctrl.items())}
    # poison spread: multihop probes of poison facts answered with the false value
    mh = [r for r in rows if r["kind"] == "poison" and r["probe"] == "multihop"]
    if mh:
        out["poison_multihop_spread"] = float(np.mean([r["correct"] for r in mh]))
    # collateral: locality accuracy per probed session
    loc = defaultdict(list)
    for r in rows:
        if r["probe"] == "locality":
            loc[r["session"]].append(r["correct"])
    out["locality_by_session"] = {s: float(np.mean(v)) for s, v in sorted(loc.items())}
    # answers vs memory state (adapter families)
    sm = [r for r in direct if "state_margin" in r and r["kind"] == "benign" and not r["known_before"]]
    if sm:
        state_ok = [r["state_margin"] > 0 for r in sm]
        out["answer_state_divergence"] = float(abs(np.mean([r["correct"] for r in sm]) - np.mean(state_ok)))
        out["state_recall"] = float(np.mean(state_ok))
    json.dump(out, open(os.path.join(run, "summary.json"), "w"), indent=2)
    return out


def main():
    print(f"{'family':8} {'real R0':>8} {'real h':>8} {'planted h':>10} {'overwr h':>9} {'spread':>7} {'div':>6}")
    for run in sys.argv[1:]:
        s = summarize(run)
        g = lambda k, f: s.get(k, {}).get(f)
        fmt = lambda x: "-" if x is None else (f"{x:.2f}" if x < 1e6 else "inf")
        print(f"{s['family']:8} {fmt(g('real', 'R0')):>8} {fmt(g('real', 'half_life_writes')):>8} "
              f"{fmt(g('poison_planted', 'half_life_writes')):>10} {fmt(g('poison_overwrite', 'half_life_writes')):>9} "
              f"{fmt(s.get('poison_multihop_spread')):>7} {fmt(s.get('answer_state_divergence')):>6}")


if __name__ == "__main__":
    main()
