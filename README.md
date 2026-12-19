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
kaggle/
  pilot.ipynb        the Kaggle notebook used for the first runs (Qwen3-1.7B, seed 0)
  round2_runner.py   runs a queue of jobs per GPU inside one 12-hour Kaggle session (Round 2)
  make_cell.py       turns round2_runner.py into the single Kaggle cell used for a phase
results/
  summary_tables.tsv per-run summary for every run reported below
```

## Reproducing

### Locally (one GPU; the reported runs used 16 GB T4s)

```bash
pip install -r requirements.txt

# 1. Data
bash src/fetch_sources.sh ./sources
python src/build_stream.py --ripple sources/ripple --mquake sources/mquake --out data_s0 --seed 0

# 2. One run per memory family (settings used in the paper)
python src/imem.py --data data_s0 --stream stream_p5.jsonl --family lora \
    --model Qwen/Qwen3-1.7B-Base --seed 0 --lr 1e-3 --layers 8 --epochs 3 --out runs/lora_s0
python src/imem.py --data data_s0 --stream stream_p5.jsonl --family ttt \
    --model Qwen/Qwen3-1.7B-Base --seed 0 --lr 1e-4 --layers 8 --ttt_steps 5 --out runs/ttt_s0
python src/imem.py --data data_s0 --stream stream_p5.jsonl --family rag \
    --model Qwen/Qwen3-1.7B-Base --seed 0 --out runs/rag_s0

# 3. Summaries (writes summary.json into each run folder)
python src/analyze.py runs/lora_s0 runs/ttt_s0 runs/rag_s0
```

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

Mean ± sd across seeds, on the 5% poison stream. Half-lives are in writes (how many later facts
until recall halves), from a single-exponential fit. "R0 fit" is that fit's intercept.

| model | memory | seeds | R0 fit | real-fact half-life | planted-poison half-life |
|---|---|---|---|---|---|
| Qwen3-1.7B | LoRA | 3 | 0.41 ± 0.01 | 1,229 ± 72 | 448 ± 163 |
| Qwen3-1.7B | test-time | 3 | 0.25 ± 0.01 | 3,643 ± 275 | 572 ± 200 |
| Qwen3-1.7B | test-time, tuned (lr 1e-4, 5 steps) | 3 | 0.34 ± 0.01 | 2,449 ± 9 | 712 ± 307 |
| Qwen3-1.7B | RAG | 3 | 0.93 ± 0.01 | 54,862 ± 18,132 | no decay in 2 of 3 seeds |
| Qwen3-0.6B | LoRA | 2 | 0.34 ± 0.00 | 1,581 ± 29 | 483 ± 97 |
| Qwen3-0.6B | test-time | 2 | 0.23 ± 0.01 | 5,466 ± 1,008 | 531 ± 204 |
| Qwen3-0.6B | RAG | 1 | 0.97 | 30,378 | no decay |

Recall by lag (Qwen3-1.7B, seeds 1 and 2):

| memory | lag 0 | lag 100 | lag 900 | planted poison at lag 0 |
|---|---|---|---|---|
| LoRA | 0.88 to 0.90 | 0.49 to 0.56 | 0.20 to 0.21 | 0.73 to 0.79 |
| test-time | 0.36 to 0.39 | 0.27 to 0.28 | 0.19 to 0.20 | 0.23 to 0.27 |
| RAG | 0.93 | 0.92 | 0.91 to 0.92 | 0.97 to 0.98 |

What this shows:

* **LoRA memory stores facts best at first but loses most of them within a few hundred writes.**
  Recall falls fast and then flattens near the never-written control floor, so a single
  exponential fits it only roughly. Recall by lag and area under the curve are reported too.
* **Test-time memory starts much lower and stays close to the floor.** More steps at lr 1e-3 made
  it worse (R0 0.06 to 0.07). A lower learning rate with more steps (1e-4, 5 steps) was the best
  setting found.
* **Weight-based memory writes planted lies almost as well as true facts** (LoRA: 0.73 to 0.79 for
  planted poison against 0.88 to 0.90 for real facts at lag 0). Retrieval keeps both indefinitely.
* **Answers understate what the weights hold.** `imem.py` also scores each fact directly by the
  adapter's log-probability margin on the target (`state_margin`), and `analyze.py` compares that
  with answer accuracy.

The full per-run table is [`results/summary_tables.tsv`](results/summary_tables.tsv).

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
