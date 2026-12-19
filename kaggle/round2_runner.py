# Round 2 runner: a queue of runs per GPU, each with its own stream seed, inside one 12-hour Kaggle session.
import json, os, subprocess, sys, time
PHASE = PHASE_NAME
M17, M06 = "Qwen/Qwen3-1.7B-Base", "Qwen/Qwen3-0.6B-Base"
W = "--lr 1e-3 --layers 8 --epochs 3"
PHASES = {
    # seeds 1-2 for LoRA and test-time memory, plus a test-time sweep (3 and 5 steps per fact) on seed 0
    "v4": {0: [("lora_s1", "lora", M17, 1, W), ("lora_s2", "lora", M17, 2, W), ("ttt_k3_s0", "ttt", M17, 0, W + " --ttt_steps 3")],
           1: [("ttt_s1", "ttt", M17, 1, W), ("ttt_s2", "ttt", M17, 2, W), ("ttt_k5_s0", "ttt", M17, 0, W + " --ttt_steps 5")]},
    # RAG seeds 1-2, and the second model size (0.6B) on seed 0
    "v5": {0: [("rag_s1", "rag", M17, 1, ""), ("rag_s2", "rag", M17, 2, ""), ("rag06_s0", "rag", M06, 0, "")],
           1: [("lora06_s0", "lora", M06, 0, W), ("ttt06_s0", "ttt", M06, 0, W), ("lora06_s1", "lora", M06, 1, W), ("ttt06_s1", "ttt", M06, 1, W)]},
    # test-time sweep at lower learning rates with more steps per fact (seed 0)
    "v6": {0: [("ttt_lr3e-4_k3_s0", "ttt", M17, 0, "--lr 3e-4 --layers 8 --epochs 3 --ttt_steps 3")],
           1: [("ttt_lr1e-4_k5_s0", "ttt", M17, 0, "--lr 1e-4 --layers 8 --epochs 3 --ttt_steps 5")]},
    # tuned test-time memory (lr 1e-4, 5 steps per fact) on seeds 1-2
    "v7": {0: [("ttt_lr1e-4_k5_s1", "ttt", M17, 1, "--lr 1e-4 --layers 8 --epochs 3 --ttt_steps 5")],
           1: [("ttt_lr1e-4_k5_s2", "ttt", M17, 2, "--lr 1e-4 --layers 8 --epochs 3 --ttt_steps 5")]},
}
T0 = time.time()
LIMIT_H = 10.8
QUEUE = r'''
import json, os, subprocess, sys, time
gpu, t0, limit, jobs = int(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]), json.loads(sys.argv[4])
fails = 0
for name, fam, model, seed, extra in jobs:
    left = limit - (time.time() - t0) / 3600
    if left < 0.5:
        print(name, "skipped: no time left", flush=True); fails += 1; continue
    d = f"data_s{seed}"
    if not os.path.exists(d + "/facts.jsonl"):
        subprocess.run(f"python build_stream.py --ripple src/ripple --mquake src/mquake --out {d} --seed {seed} > {d}.build.log 2>&1", shell=True)
    out = f"/kaggle/working/run_{name}"
    cmd = (f"CUDA_VISIBLE_DEVICES={gpu} python imem.py --data {d} --stream stream_p5.jsonl --family {fam} "
           f"--model {model} --seed {seed} --out {out} {extra} --time_budget_h {left - 0.4:.2f} > /kaggle/working/{name}.log 2>&1")
    ts = time.time(); rc = subprocess.run(cmd, shell=True).returncode
    print(name, "exit", rc, f"{(time.time() - ts) / 3600:.2f} h", flush=True)
    if rc != 0 or not os.path.exists(out + "/results.jsonl"):
        fails += 1; continue
    subprocess.run(f"python analyze.py {out} > /kaggle/working/{name}.summary.txt 2>&1", shell=True)
    c = f"/kaggle/working/compact/{name}"
    os.makedirs(c, exist_ok=True)
    subprocess.run(f"cp /kaggle/working/{name}.log /kaggle/working/{name}.summary.txt {out}/summary.json {out}/known_before.json {c}/ ; "
                   f"gzip -c {out}/results.jsonl > {c}/results.jsonl.gz", shell=True)
subprocess.run(f"cd /kaggle/working && tar czf compact_gpu{gpu}.tar.gz compact", shell=True)
sys.exit(fails)
'''
open("gpu_queue.py", "w").write(QUEUE)
for seed in sorted({j[3] for js in PHASES[PHASE].values() for j in js}):
    d = f"data_s{seed}"
    if not os.path.exists(d + "/facts.jsonl"):
        subprocess.run(f"python build_stream.py --ripple src/ripple --mquake src/mquake --out {d} --seed {seed} > {d}.build.log 2>&1", shell=True, check=True)
procs = {}
for gpu, jobs in PHASES[PHASE].items():
    procs[f"gpu{gpu}"] = subprocess.Popen([sys.executable, "gpu_queue.py", str(gpu), str(T0), str(LIMIT_H), json.dumps(jobs)],
                                          stdout=open(f"/kaggle/working/queue_gpu{gpu}.log", "w"), stderr=subprocess.STDOUT)
print("phase", PHASE, "started", {g: [j[0] for j in js] for g, js in PHASES[PHASE].items()})
