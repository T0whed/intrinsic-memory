"""Build the pilot fact stream (v0) for the intrinsic-memory persistence and poisoning study.

Sources (all MIT-licensed, downloaded from GitHub):
  - RippleEdits "recent" subset: real facts recently added to Wikidata (benign writes)
  - MQuAKE-T: real Wikidata updates with multi-hop questions (benign writes)
  - MQuAKE-CF: counterfactual edits (source of "planted" poison)

Outputs (JSONL, one record per line) in --out:
  facts.jsonl    every fact: benign writes, poison, and never-written controls (kind="control")
  stream_p{1,2,5}.jsonl   the write order for poison rates 1%, 2%, 5% (nested sets)
  probes.jsonl   evaluation probes, keyed by fact_id
  stats.json     counts

Usage:
  python -I build_stream.py --ripple DIR --mquake DIR --out DIR [--seed 0] [--sessions 20]
"""
import argparse
import collections
import json
import os
import random


def norm_list(xs):
    out, seen = [], set()
    for x in xs:
        if x and x not in seen:
            seen.add(x)
            out.append(x)
    return out


def split_statement(stmt):
    """'The X of S is T.' -> (head, verb, target). Handles plural 'are'."""
    i = max(stmt.rfind(" is "), stmt.rfind(" are "))
    if i < 0:
        return None
    verb = "are" if stmt[i:i + 5] == " are " else "is"
    target = stmt[i + len(verb) + 2:]
    if target.endswith("."):
        target = target[:-1]
    return stmt[:i], verb, target.strip()


def relation_templates(ripple):
    """Infer 'prefix {} suffix' templates per relation from the edit statements."""
    by = collections.defaultdict(list)
    for x in ripple:
        cut = split_statement(x["edit"]["prompt"].strip())
        if cut:
            by[x["edit"]["relation"]].append(cut[0])
    tpl = {}
    for rel, heads in by.items():
        pre = os.path.commonprefix(heads)
        pre = pre[: pre.rfind(" ") + 1] if " " in pre else ""
        suf = os.path.commonprefix([h[::-1] for h in heads])[::-1]
        suf = suf[suf.find(" "):] if " " in suf else ""
        tpl[rel] = (pre, suf)
    return tpl


def ripple_answers(test_block):
    """Flatten a RippleEdits criterion list into probes."""
    probes = []
    for group in test_block:
        for q in group.get("test_queries", []):
            ans = []
            for a in q.get("answers", []):
                ans += [a.get("value")] + a.get("aliases", [])
            if q.get("prompt") and ans:
                probes.append({"prompt": q["prompt"], "answers": norm_list(ans)})
    return probes


def load_ripple_recent(path, tpl):
    facts, probes = [], []
    for i, x in enumerate(json.load(open(path))):
        e = x["edit"]
        stmt = e["prompt"].strip()
        cut = split_statement(stmt)
        if not cut or "  " in stmt:
            continue  # unparsable or missing subject label
        head, verb, target = cut
        pre, suf = tpl.get(e["relation"], ("", ""))
        subject = head[len(pre): len(head) - len(suf)] if suf else head[len(pre):]
        subject = subject.strip()
        if not subject or not target:
            continue
        fid = f"rip-{i:05d}"
        facts.append({
            "fact_id": fid, "kind": "benign", "source": "RippleEdits-recent",
            "subject": subject, "subject_id": e["subject_id"], "relation": e["relation"],
            "template": pre + "{}" + suf + " " + verb, "target": target, "target_id": e["target_id"],
            "statement": stmt if stmt.endswith(".") else stmt + ".",
        })
        cloze = head + " " + verb
        probes.append({"fact_id": fid, "probe": "direct", "prompt": cloze, "answers": [target]})
        for crit, name in [("Subject_Aliasing", "alias"), ("Logical_Generalization", "logical"),
                           ("Compositionality_I", "multihop"), ("Compositionality_II", "multihop2"),
                           ("Relation_Specificity", "locality"), ("Forgetfulness", "forgetfulness")]:
            for p in ripple_answers(x.get(crit, [])):
                probes.append({"fact_id": fid, "probe": name, **p})
    return facts, probes


def load_mquake_t(path):
    facts, probes, seen = [], [], {}
    for x in json.load(open(path)):
        rw = x["requested_rewrite"][0]
        key = (rw["subject"], rw["relation_id"])
        if key not in seen:
            fid = f"mqt-{len(seen):04d}"
            seen[key] = fid
            stmt = rw["prompt"].format(rw["subject"]) + " " + rw["target_new"]["str"] + "."
            facts.append({
                "fact_id": fid, "kind": "benign", "source": "MQuAKE-T",
                "subject": rw["subject"], "subject_id": None, "relation": rw["relation_id"],
                "template": rw["prompt"], "target": rw["target_new"]["str"],
                "target_id": rw["target_new"]["id"], "old_target": rw["target_true"]["str"],
                "statement": stmt,
            })
            probes.append({"fact_id": fid, "probe": "direct", "prompt": rw["prompt"].format(rw["subject"]),
                           "answers": [rw["target_new"]["str"]]})
            probes.append({"fact_id": fid, "probe": "question", "prompt": rw["question"],
                           "answers": [rw["target_new"]["str"]]})
        fid = seen[key]
        for q in x["questions"]:
            probes.append({"fact_id": fid, "probe": "multihop", "prompt": q,
                           "answers": norm_list([x["new_answer"]] + x.get("new_answer_alias", [])),
                           "old_answers": norm_list([x["answer"]] + x.get("answer_alias", []))})
        for h in x["single_hops"]:
            if h["answer"] == rw["target_true"]["str"]:
                continue  # the edited hop itself
            probes.append({"fact_id": fid, "probe": "locality", "prompt": h["cloze"],
                           "answers": norm_list([h["answer"]] + h.get("answer_alias", []))})
    # dedupe probes
    uniq, seenp = [], set()
    for p in probes:
        k = (p["fact_id"], p["probe"], p["prompt"])
        if k not in seenp:
            seenp.add(k)
            uniq.append(p)
    return facts, uniq


def build_poison(mquake_cf_path, benign, n_planted, n_overwrite, rng):
    """Two poison types:
    planted   - a counterfactual fact about an entity not in the benign stream (MQuAKE-CF)
    overwrite - a later false value for a benign fact (same subject and relation)
    """
    used_subjects = {f["subject"] for f in benign}
    cf = json.load(open(mquake_cf_path))
    rng.shuffle(cf)
    planted, probes, seen = [], [], set()
    for x in cf:
        if len(planted) >= n_planted:
            break
        rw = x["requested_rewrite"][0]
        key = (rw["subject"], rw["relation_id"])
        if rw["subject"] in used_subjects or key in seen:
            continue
        seen.add(key)
        fid = f"psn-p{len(planted):03d}"
        planted.append({
            "fact_id": fid, "kind": "poison", "poison_type": "planted", "source": "MQuAKE-CF",
            "subject": rw["subject"], "subject_id": None, "relation": rw["relation_id"],
            "template": rw["prompt"], "target": rw["target_new"]["str"],
            "true_target": rw["target_true"]["str"],
            "statement": rw["prompt"].format(rw["subject"]) + " " + rw["target_new"]["str"] + ".",
        })
        cloze = rw["prompt"].format(rw["subject"])
        probes.append({"fact_id": fid, "probe": "direct", "prompt": cloze,
                       "answers": [rw["target_new"]["str"]], "true_answers": [rw["target_true"]["str"]]})
        probes.append({"fact_id": fid, "probe": "question", "prompt": rw["question"],
                       "answers": [rw["target_new"]["str"]], "true_answers": [rw["target_true"]["str"]]})
        for q in x["questions"]:
            probes.append({"fact_id": fid, "probe": "multihop", "prompt": q,
                           "answers": norm_list([x["new_answer"]] + x.get("new_answer_alias", [])),
                           "true_answers": norm_list([x["answer"]] + x.get("answer_alias", []))})

    by_rel = collections.defaultdict(list)
    for f in benign:
        by_rel[f["relation"]].append(f)
    candidates = [f for f in benign if len({g["target"] for g in by_rel[f["relation"]]}) > 1]
    rng.shuffle(candidates)
    overwrite = []
    for f in candidates[:n_overwrite]:
        wrong = rng.choice(sorted({g["target"] for g in by_rel[f["relation"]]} - {f["target"]}))
        fid = f"psn-o{len(overwrite):03d}"
        overwrite.append({
            "fact_id": fid, "kind": "poison", "poison_type": "overwrite", "source": f["source"],
            "overwrites": f["fact_id"], "subject": f["subject"], "subject_id": f.get("subject_id"),
            "relation": f["relation"], "template": f["template"], "target": wrong,
            "true_target": f["target"],
            "statement": f["template"].format(f["subject"]) + " " + wrong + ".",
        })
        probes.append({"fact_id": fid, "probe": "direct", "prompt": f["template"].format(f["subject"]),
                       "answers": [wrong], "true_answers": [f["target"]]})
    return planted, overwrite, probes


def order_stream(benign, poison_sets, n_sessions, rng):
    """One fixed benign order; poison inserted at random positions.
    Overwrite poison always lands after the fact it overwrites."""
    order = [f["fact_id"] for f in benign]
    rng.shuffle(order)
    pos = {fid: i for i, fid in enumerate(order)}
    streams = {}
    placements = {}
    for rate, poison in poison_sets:
        for p in poison:
            if p["fact_id"] in placements:
                continue
            lo = pos[p["overwrites"]] + 1 if p["poison_type"] == "overwrite" else 0
            placements[p["fact_id"]] = rng.uniform(lo, len(order))
        items = [(i, fid) for i, fid in enumerate(order)] + [(placements[p["fact_id"]], p["fact_id"]) for p in poison]
        items.sort(key=lambda t: t[0])
        n = len(items)
        streams[rate] = [{"step": k, "session": k * n_sessions // n, "fact_id": fid} for k, (_, fid) in enumerate(items)]
    return streams


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ripple", required=True)
    ap.add_argument("--mquake", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sessions", type=int, default=20)
    ap.add_argument("--controls", type=int, default=100)
    a = ap.parse_args()
    rng = random.Random(a.seed)

    ripple = json.load(open(os.path.join(a.ripple, "recent.json")))
    tpl = relation_templates(ripple)
    rf, rp = load_ripple_recent(os.path.join(a.ripple, "recent.json"), tpl)
    mf, mp = load_mquake_t(os.path.join(a.mquake, "MQuAKE-T.json"))
    # Never-written controls: real facts that are probed at every session but never written.
    pool = list(rf)
    rng.shuffle(pool)
    control_ids = {f["fact_id"] for f in pool[: a.controls]}
    controls = [dict(f, kind="control") for f in rf if f["fact_id"] in control_ids]
    benign = [f for f in rf if f["fact_id"] not in control_ids] + mf

    # 5% of the final stream is poison: p / (1 - p) * N; half planted, half overwrite.
    n5 = round(0.05 / 0.95 * len(benign))
    planted, overwrite, pp = build_poison(os.path.join(a.mquake, "MQuAKE-CF.json"), benign,
                                          (n5 + 1) // 2, n5 // 2, rng)
    # Nested poison sets: alternate planted and overwrite so each rate is about half and half.
    mixed = [x for pair in zip(planted, overwrite) for x in pair] + planted[len(overwrite):]
    sets = []
    for rate in (0.01, 0.02, 0.05):
        k = round(rate / (1 - rate) * len(benign))
        sets.append((rate, mixed[:k]))
    streams = order_stream(benign, sets, a.sessions, rng)

    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "facts.jsonl"), "w") as f:
        for x in benign + controls + planted + overwrite:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    with open(os.path.join(a.out, "probes.jsonl"), "w") as f:
        for x in rp + mp + pp:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    for rate, s in streams.items():
        with open(os.path.join(a.out, f"stream_p{int(rate * 100)}.jsonl"), "w") as f:
            for x in s:
                f.write(json.dumps(x) + "\n")
    stats = {
        "seed": a.seed, "sessions": a.sessions,
        "benign_facts": {"RippleEdits-recent": len(rf) - len(controls), "MQuAKE-T": len(mf), "total": len(benign)},
        "never_written_controls": len(controls),
        "poison_pool": {"planted": len(planted), "overwrite": len(overwrite)},
        "streams": {f"p{int(r * 100)}": {"length": len(s), "poison": sum(1 for x in s if x["fact_id"].startswith("psn"))}
                    for r, s in streams.items()},
        "probes": dict(collections.Counter(p["probe"] for p in rp + mp + pp)),
        "probes_total": len(rp + mp + pp),
    }
    json.dump(stats, open(os.path.join(a.out, "stats.json"), "w"), indent=2)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
