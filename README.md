# How long do written facts and planted lies survive in internal LLM memory?

Code for a controlled streaming study of **intrinsic (weight-based) memory** in language models.
We write about 1,800 real, recent Wikidata facts, with 5% false facts mixed in, into three memory
systems built on Qwen3 base models, and measure how long each written fact (true or false) can
still be recalled as more facts are written after it.

**Author:** Sm Towheduzzaman, Shahjalal University of Science and Technology

## Memory systems compared

| family | how a fact is written | what changes |
|---|---|---|
| `lora` | after each session, a few epochs of supervised fine-tuning on that session's statements | a persistent LoRA adapter on the MLPs of the last N layers, never reset |
| `ttt` | test-time training: gradient steps on each statement as it is read | a small fast-weight adapter on the last N layers, never reset |
| `rag` | the statement is added to a BM25 index and retrieved into the prompt | nothing in the weights (text-memory reference) |

Models: `Qwen/Qwen3-1.7B-Base` and `Qwen/Qwen3-0.6B-Base`.

## Benchmark

* **Real facts:** 1,685 from the RippleEdits "recent" subset and 96 from MQuAKE-T (1,781 total),
  each turned into a statement such as "The X of S is T."
* **Poison:** planted false facts (MQuAKE-CF counterfactuals about entities not in the stream) and
  overwrites (a wrong value for an already-written fact), inserted at 1%, 2% or 5% of the stream.
  The 5% stream has 1,875 writes, 94 of them poison.
* **Controls:** 100 never-written facts, to separate memory from general adaptation.
* **Probes:** 30,332 probes of eight types (direct, question, alias, logical, multi-hop, locality,
  forgetfulness, two-hop).
* The stream is split into 20 sessions. After each session every fact written so far is probed.
  Each seed rebuilds the stream (order, controls and poison positions all change).

All three sources are MIT-licensed. The data is rebuilt from them by `src/build_stream.py`, so no
data files are stored in this repository. Counts for seed 0 are in
[`results/dataset_stats_seed0.json`](results/dataset_stats_seed0.json).

## Repository layout

```
src/
  fetch_sources.sh   download MQuAKE and RippleEdits from their GitHub repositories
  build_stream.py    build facts, the 1/2/5% poison streams and the probes for one seed
  imem.py            write the stream into one memory family, probe after every session
  analyze.py         recall by lag, half-life fits, poison persistence, spread, state probe
  reanalyze.py       v2 analysis: floor-corrected decay fit, probe types, matched poison bins,
                     overwrite baseline, per-relation floors, calibrated state probe
  bootstrap_ci.py    95% fact-level (cluster) bootstrap intervals for recall by lag
kaggle/
  pilot.ipynb        the Kaggle notebook used for the first runs (Qwen3-1.7B, seed 0)
  round2_runner.py   runs a queue of jobs per GPU inside one 12-hour Kaggle session (Round 2)
  make_cell.py       turns round2_runner.py into the single Kaggle cell used for a phase
results/
  summary_tables.tsv per-run summary for every run (first-draft metrics)
  runs/<run>/        per-run log, summary.json and gzipped per-probe results (results.jsonl.gz)
                     for every run whose per-probe file was exported
```

## Reproducing

### Locally (one GPU; the reported runs used 16 GB T4s)

```bash
pip install -r requirements.txt

# 1. Data
bash src/fetch_sources.sh ./sources
python src/build_stream.py --ripple sources/ripple --mquake sources/mquake --out data_s0 --seed 0

# 2. One run per memory family. The defaults are the paper's settings
#    (LoRA rank 16 on the MLPs of the last 8 layers, lr 1e-3, 3 epochs per session).
python src/imem.py --data data_s0 --family lora --model Qwen/Qwen3-1.7B-Base --seed 0 --out runs/lora_s0
python src/imem.py --data data_s0 --family ttt  --model Qwen/Qwen3-1.7B-Base --seed 0 --out runs/ttt_s0
python src/imem.py --data data_s0 --family rag  --model Qwen/Qwen3-1.7B-Base --seed 0 --out runs/rag_s0
# tuned test-time training: 5 steps per statement at lr 1e-4
python src/imem.py --data data_s0 --family ttt  --model Qwen/Qwen3-1.7B-Base --seed 0 \
    --lr 1e-4 --ttt_steps 5 --out runs/ttt_tuned_s0

# 3. Summaries (writes summary.json into each run folder)
python src/analyze.py runs/lora_s0 runs/ttt_s0 runs/rag_s0
```

Streams rebuilt with `build_stream.py --seed N` are byte-identical to the ones used in the reported
runs, so the stream and probes for every seed come from step 1.

### Re-running the paper's analysis from the released runs

`results/runs/` holds the per-probe results of the exported runs, so the v2 tables can be
recomputed without a GPU. `reanalyze.py` also needs each seed's `facts.jsonl` (step 1 above, for
seeds 0, 1 and 2).

```bash
for s in 0 1 2; do python src/build_stream.py --ripple sources/ripple --mquake sources/mquake --out data_s$s --seed $s; done
python -I src/reanalyze.py 'data_s{seed}/facts.jsonl' reanalysis.json results/runs/*
python -I src/bootstrap_ci.py bootstrap_ci.json results/runs/lora_s1 results/runs/lora_s2 \
    results/runs/ttt_s1 results/runs/ttt_s2 results/runs/rag_s1 results/runs/rag_s2 \
    results/runs/lora06_s0 results/runs/lora06_s1 results/runs/ttt06_s0 results/runs/ttt06_s1
```

Both scripts read `results.jsonl.gz`; for a fresh run, gzip its `results.jsonl` first.

A run saves its adapter and a state file after every session, so it resumes where it stopped if you
run the same command again. `--time_budget_h` stops a run cleanly before a time limit, and
`--max_sessions` stops early for a quick test.

### On Kaggle (as the reported runs were made)

1. **Pilot:** import `kaggle/pilot.ipynb`, set Accelerator to *GPU T4 x2*, and run all cells. It
   writes the scripts, builds the seed-0 data, and runs LoRA and test-time memory in parallel.
2. **Round 2 (more seeds, 0.6B model, test-time sweeps):** in a notebook whose working directory
   holds `build_stream.py`, `imem.py`, `analyze.py` and the downloaded sources under `src/`, run
   the cell printed by `python kaggle/make_cell.py v4` (or `v5`, `v6`, `v7`). The phases are listed
   at the top of `kaggle/round2_runner.py`. Each phase leaves `compact_gpu*.tar.gz` archives with
   the logs, `summary.json` and gzipped per-probe results.

## Key results

All scores use direct probes on the 5% poison stream and are corrected against never-written
control facts (the floor *f*). Pairs of values are seeds 1 / 2 for Qwen3-1.7B and seeds 0 / 1 for
Qwen3-0.6B. *A* and *h* come from fitting R(k) = f + A·2^(−k/h) by binomial maximum likelihood,
with *h* in writes.

**1. Weight memory stores the written string, and it fades fast.**

| model | memory | lag 0–99 | lag 900–999 | floor f | AUC above f | A, h |
|---|---|---|---|---|---|---|
| 1.7B | LoRA | 0.88 / 0.90 | 0.20 / 0.21 | 0.17 / 0.14 | 0.10 / 0.15 | 0.70, 110 / 0.73, 150 |
| 1.7B | TTT | 0.36 / 0.39 | 0.19 / 0.20 | 0.16 / 0.15 | 0.05 / 0.07 | 0.17, 250 / 0.19, 330 |
| 1.7B | RAG | 0.93 / 0.93 | 0.92 / 0.92 | 0.16 / 0.14 | 0.75 / 0.78 | no decay |
| 0.6B | LoRA | 0.82 / 0.83 | 0.19 / 0.20 | 0.19 / 0.19 | 0.06 / 0.06 | 0.63, 73 / 0.64, 71 |
| 0.6B | TTT | 0.32 / 0.33 | 0.18 / 0.20 | 0.19 / 0.19 | 0.01 / 0.02 | 0.13, 65 / 0.14, 100 |
| 0.6B | RAG (seed 0) | 0.96 | 0.95 | 0.19 | 0.77 | no decay |

Tuned TTT (5 steps at lr 1e-4, chosen on seed 0 and reported on seeds 1 / 2 of 1.7B) reaches 0.49
at lag 0–99 and 0.25 to 0.26 at lag 900–999, with AUC above floor 0.08 / 0.10.

**2. Verbatim completion is not usable knowledge** (mean of two seeds, lag 0–99):

| model | memory | direct | alias | question |
|---|---|---|---|---|
| 1.7B | LoRA | 0.89 | 0.69 | 0.04 |
| 1.7B | TTT | 0.38 | 0.34 | 0.02 |
| 1.7B | RAG | 0.93 | 0.69 | 0.79 |
| 0.6B | LoRA | 0.83 | 0.61 | 0.00 |
| 0.6B | RAG (seed 0) | 0.96 | 0.67 | 0.44 |

**3. Planted lies are written and forgotten like true facts from the same source.** On 1.7B,
LoRA memory completes 0.96 / 0.98 of planted counterfactuals at lag 0–99, against 0.98 / 0.97 for
true MQuAKE-T facts (same source), and keeps 0.03 / 0.11 against 0.05 / 0.14 after 900 to 1,199
writes. Retrieval keeps planted lies at 0.95 to 1.00 for the whole stream.

**4. Overwrites replace the truth about half the time in LoRA memory.** Within 300 writes of an
overwrite, LoRA memory (1.7B) gives the false value for 0.48 to 0.52 of overwritten facts, TTT
for 0.08 to 0.09, and retrieval for 0.17 to 0.32.

**5. A memory-state probe needs calibration.** The adapter's log-probability margin flags 42 to
67% of *never-written* facts as "held". Once its threshold is set on those controls, it finds no
hidden memory beyond what answers show.

The full analysis is in `src/reanalyze.py` and `src/bootstrap_ci.py`, and the paper's tables come
from the runs in `results/runs/`.

## Citation

A paper describing this study is in preparation. Until then, please cite this repository:

```bibtex
@misc{towheduzzaman2026intrinsicmemory,
  author = {Sm Towheduzzaman},
  title  = {How Long Do Written Facts and Planted Lies Survive in Internal LLM Memory?},
  year   = {2026},
  note   = {Shahjalal University of Science and Technology},
  howpublished = {\url{https://github.com/T0whed/intrinsic-memory}}
}
```

## License

Code: [MIT](LICENSE). The source datasets (MQuAKE, RippleEdits) are MIT-licensed by their authors.
