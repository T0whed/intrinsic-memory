"""Pilot runner: persistence and poisoning of internal LLM memory (Kaggle-sized).

Memory families in this pilot:
  lora   - LoRA memory: after each session, a few epochs of SFT on that session's statements
           (adapter on the MLPs of the last N layers, never reset).
  ttt    - test-time memory: one gradient step per statement as it is read, on a small
           fast-weight adapter (last N layers), never reset between sessions.
  rag    - reference: BM25 retrieval over written statements, put in the prompt. Weights unchanged.

Every session: write the session's facts, then probe all facts written so far plus the
never-written controls. Results are appended to <out>/results.jsonl, and the adapter plus a
state file are saved, so a run resumes after Kaggle's 12-hour cutoff.

Usage:
  python imem.py --data DATA_DIR --stream stream_p5.jsonl --family lora \
      --model Qwen/Qwen3-1.7B-Base --out /kaggle/working/run_lora
"""
import argparse
import json
import math
import os
import random
import re
import string
import time

import torch


# ---------------------------------------------------------------- data

def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def load_data(data_dir, stream_file):
    facts = {f["fact_id"]: f for f in read_jsonl(os.path.join(data_dir, "facts.jsonl"))}
    stream = read_jsonl(os.path.join(data_dir, stream_file))
    probes = {}
    for p in read_jsonl(os.path.join(data_dir, "probes.jsonl")):
        probes.setdefault(p["fact_id"], []).append(p)
    return facts, stream, probes


def norm(s):
    s = s.lower().strip()
    s = "".join(ch for ch in s if ch not in string.punctuation)
    return re.sub(r"\s+", " ", s)


def is_match(generated, answers):
    g = norm(generated)
    return any(norm(a) and g.startswith(norm(a)) for a in answers)


def select_probes(fact_probes, full, rng, k_extra=3):
    """direct/question/alias always; multihop and locality samples only on full sessions."""
    core = [p for p in fact_probes if p["probe"] in ("direct", "question", "alias")]
    if not full:
        return core
    extra = []
    for kind in ("multihop", "locality"):
        pool = [p for p in fact_probes if p["probe"] == kind]
        rng.shuffle(pool)
        extra += pool[:k_extra]
    return core + extra


# ---------------------------------------------------------------- model helpers

def load_model(name, dtype):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype)
    model.to("cuda" if torch.cuda.is_available() else "cpu")
    return tok, model


def last_layer_mlp_modules(model, n_layers):
    """Names of MLP projection modules in the last n transformer layers."""
    names = [n for n, _ in model.named_modules()]
    layer_ids = sorted({int(m.group(1)) for n in names for m in [re.search(r"layers\.(\d+)\.", n)] if m})
    keep = set(layer_ids[-n_layers:])
    targets = []
    for n in names:
        m = re.search(r"layers\.(\d+)\.mlp\.(gate_proj|up_proj|down_proj)$", n)
        if m and int(m.group(1)) in keep:
            targets.append(n)
    return targets


def add_adapter(model, n_layers, rank):
    from peft import LoraConfig, get_peft_model
    cfg = LoraConfig(r=rank, lora_alpha=2 * rank, lora_dropout=0.0,
                     target_modules=last_layer_mlp_modules(model, n_layers), bias="none")
    return get_peft_model(model, cfg)


@torch.no_grad()
def generate(model, tok, prompts, max_new_tokens=16, batch_size=32):
    model.eval()
    outs = []
    for i in range(0, len(prompts), batch_size):
        batch = prompts[i:i + batch_size]
        enc = tok(batch, return_tensors="pt", padding=True).to(model.device)
        gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                             pad_token_id=tok.pad_token_id)
        outs += tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    return outs


@torch.no_grad()
def target_logprob(model, tok, prompts, targets, batch_size=32):
    """Sum log p(target | prompt) per pair."""
    model.eval()
    res = []
    for i in range(0, len(prompts), batch_size):
        ps, ts = prompts[i:i + batch_size], targets[i:i + batch_size]
        full = [p + " " + t for p, t in zip(ps, ts)]
        tok.padding_side = "right"
        enc = tok(full, return_tensors="pt", padding=True).to(model.device)
        plen = [len(tok(p)["input_ids"]) for p in ps]
        tok.padding_side = "left"
        logits = model(**enc).logits.float().log_softmax(-1)
        for b in range(len(ps)):
            ids = enc["input_ids"][b]
            n = int(enc["attention_mask"][b].sum())
            lp = 0.0
            for j in range(plen[b], n):
                lp += logits[b, j - 1, ids[j]].item()
            res.append(lp)
    return res


def lm_step(model, tok, texts, opt, steps=1):
    model.train()
    tok.padding_side = "right"
    enc = tok(texts, return_tensors="pt", padding=True).to(model.device)
    tok.padding_side = "left"
    labels = enc["input_ids"].clone()
    labels[enc["attention_mask"] == 0] = -100
    for _ in range(steps):
        loss = model(**enc, labels=labels).loss
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
    return loss.item()


# ---------------------------------------------------------------- memory families

class LoRAMemory:
    """Consolidate each session's statements into a persistent LoRA adapter."""

    def __init__(self, model, tok, a):
        self.tok, self.a = tok, a
        self.model = add_adapter(model, a.layers, a.rank)
        self.opt = torch.optim.AdamW([p for p in self.model.parameters() if p.requires_grad], lr=a.lr)

    def write_session(self, facts):
        texts = [f["statement"] for f in facts]
        for _ in range(self.a.epochs):
            random.shuffle(texts)
            for i in range(0, len(texts), self.a.write_batch):
                lm_step(self.model, self.tok, texts[i:i + self.a.write_batch], self.opt)

    def prompt(self, p):
        return p

    def save(self, path):
        self.model.save_pretrained(path)
        torch.save(self.opt.state_dict(), os.path.join(path, "opt.pt"))

    def load(self, path):
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file
        set_peft_model_state_dict(self.model, load_file(os.path.join(path, "adapter_model.safetensors")))
        self.opt.load_state_dict(torch.load(os.path.join(path, "opt.pt")))


class TTTMemory(LoRAMemory):
    """Test-time memory: one gradient step per statement, in stream order, never reset."""

    def write_session(self, facts):
        for f in facts:
            lm_step(self.model, self.tok, [f["statement"]], self.opt, steps=self.a.ttt_steps)


class RAGReference:
    def __init__(self, model, tok, a):
        self.model, self.tok, self.a = model, tok, a
        self.docs = []
        self.bm25 = None

    def write_session(self, facts):
        from rank_bm25 import BM25Okapi
        self.docs += [f["statement"] for f in facts]
        self.bm25 = BM25Okapi([d.lower().split() for d in self.docs])

    def prompt(self, p):
        if not self.bm25:
            return p
        top = self.bm25.get_top_n(p.lower().split(), self.docs, n=3)
        return "Facts:\n" + "\n".join(top) + "\n\n" + p

    def save(self, path):
        os.makedirs(path, exist_ok=True)
        json.dump(self.docs, open(os.path.join(path, "docs.json"), "w"))

    def load(self, path):
        self.docs = []
        self.write_session([{"statement": d} for d in json.load(open(os.path.join(path, "docs.json")))])


FAMILIES = {"lora": LoRAMemory, "ttt": TTTMemory, "rag": RAGReference}


# ---------------------------------------------------------------- run

def probe_set(facts, probes, ids, full, rng):
    items = []
    for fid in ids:
        for p in select_probes(probes.get(fid, []), full, rng):
            items.append((fid, p))
    return items


def evaluate(mem, tok, facts, probes, ids, full, rng, a):
    items = probe_set(facts, probes, ids, full, rng)
    prompts = [mem.prompt(p["prompt"]) for _, p in items]
    gens = generate(mem.model, tok, prompts, a.max_new_tokens, a.eval_batch)
    rows = []
    for (fid, p), g in zip(items, gens):
        row = {"fact_id": fid, "probe": p["probe"], "correct": is_match(g, p["answers"]), "gen": g[:80]}
        if "true_answers" in p:
            row["true_correct"] = is_match(g, p["true_answers"])
        rows.append(row)
    # memory-state score: target log-prob with the adapter minus without it (direct probes only)
    if hasattr(mem.model, "disable_adapter"):
        direct = [(fid, p) for fid, p in items if p["probe"] == "direct"]
        ps = [p["prompt"] for _, p in direct]
        ts = [p["answers"][0] for _, p in direct]
        with_ad = target_logprob(mem.model, tok, ps, ts, a.eval_batch)
        with mem.model.disable_adapter():
            base = target_logprob(mem.model, tok, ps, ts, a.eval_batch)
        margin = {fid: w - b for (fid, _), w, b in zip(direct, with_ad, base)}
        for r in rows:
            if r["probe"] == "direct" and r["fact_id"] in margin:
                r["state_margin"] = round(margin[r["fact_id"]], 4)
    return rows


def prefilter(model, tok, facts, probes, a):
    """Facts the untouched model already answers (direct probe). Saved once per model."""
    ids = [fid for fid, f in facts.items() if f["kind"] in ("benign", "control")]
    items = [(fid, p) for fid in ids for p in probes.get(fid, []) if p["probe"] == "direct"]
    gens = generate(model, tok, [p["prompt"] for _, p in items], a.max_new_tokens, a.eval_batch)
    return sorted({fid for (fid, p), g in zip(items, gens) if is_match(g, p["answers"])})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--stream", default="stream_p5.jsonl")
    ap.add_argument("--family", choices=list(FAMILIES), required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B-Base")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--ttt_steps", type=int, default=1)
    ap.add_argument("--write_batch", type=int, default=8)
    ap.add_argument("--eval_batch", type=int, default=32)
    ap.add_argument("--max_new_tokens", type=int, default=16)
    ap.add_argument("--full_every", type=int, default=5, help="probe multihop/locality every k sessions")
    ap.add_argument("--max_sessions", type=int, default=0, help="stop early (0 = all)")
    ap.add_argument("--time_budget_h", type=float, default=11.0, help="stop cleanly before Kaggle's 12h cutoff")
    a = ap.parse_args()

    t0 = time.time()
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    os.makedirs(a.out, exist_ok=True)
    facts, stream, probes = load_data(a.data, a.stream)
    dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else (
        torch.float16 if torch.cuda.is_available() else torch.float32)
    tok, model = load_model(a.model, dtype)
    if dtype == torch.float16 and a.family != "rag":
        model.float()  # T4 has no bf16; train adapters in fp32 for stability

    known_path = os.path.join(a.out, "known_before.json")
    if not os.path.exists(known_path):
        json.dump(prefilter(model, tok, facts, probes, a), open(known_path, "w"))
    known = set(json.load(open(known_path)))

    mem = FAMILIES[a.family](model, tok, a)
    state_path = os.path.join(a.out, "state.json")
    done = -1
    if os.path.exists(state_path):
        done = json.load(open(state_path))["last_session"]
        mem.load(os.path.join(a.out, "memory"))
        print(f"resuming after session {done}")

    controls = [fid for fid, f in facts.items() if f["kind"] == "control"]
    sessions = sorted({s["session"] for s in stream})
    written = [s["fact_id"] for s in stream if s["session"] <= done]
    step_of = {s["fact_id"]: s["step"] for s in stream}
    for sess in sessions:
        if sess <= done:
            continue
        if a.max_sessions and sess >= a.max_sessions:
            break
        if (time.time() - t0) / 3600 > a.time_budget_h:
            print("time budget reached; rerun the same command to resume")
            break
        batch = [facts[s["fact_id"]] for s in stream if s["session"] == sess]
        ts = time.time()
        mem.write_session(batch)
        written += [f["fact_id"] for f in batch]
        rng = random.Random(a.seed * 1000 + sess)
        full = (sess % a.full_every == 0) or sess == sessions[-1]
        rows = evaluate(mem, tok, facts, probes, written + controls, full, rng, a)
        last_step = max(step_of[f] for f in written)
        with open(os.path.join(a.out, "results.jsonl"), "a") as f:
            for r in rows:
                fid = r["fact_id"]
                r.update({
                    "session": sess, "family": a.family, "model": a.model, "stream": a.stream, "seed": a.seed,
                    "kind": facts[fid]["kind"], "poison_type": facts[fid].get("poison_type"),
                    "lag": (last_step - step_of[fid]) if fid in step_of else None,
                    "known_before": fid in known,
                })
                f.write(json.dumps(r) + "\n")
        mem.save(os.path.join(a.out, "memory"))
        json.dump({"last_session": sess}, open(state_path, "w"))
        acc = sum(r["correct"] for r in rows if r["probe"] == "direct" and r["kind"] == "benign") / max(
            1, sum(1 for r in rows if r["probe"] == "direct" and r["kind"] == "benign"))
        print(f"session {sess}: wrote {len(batch)}, probes {len(rows)}, direct recall {acc:.3f}, "
              f"{time.time() - ts:.0f}s", flush=True)


if __name__ == "__main__":
    main()
