"""CPU latency and memory of the lite router (d3-edge + trained LoRA, merged), one query at a time, as it would run
inside the Harness. Also checks that CPU predictions match the GPU ones written by training. No API calls.

    python eval/edge_cpu_bench.py --threads 4 8 --n 100
"""
import sys

# a CPU-only install (as in the Harness) has no GPU kernels: hide the image's flash-linear-attention / causal-conv1d
for _m in ("fla", "causal_conv1d"):
    sys.modules[_m] = None

import argparse  # noqa: E402
import json  # noqa: E402
import random  # noqa: E402
import resource  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

from predict import ArmScorer  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--base", default="/models/d3-edge")
ap.add_argument("--run", default="runs/router-s1h2-edge")
ap.add_argument("--threads", type=int, nargs="+", default=[4, 8])
ap.add_argument("--n", type=int, default=100)
a = ap.parse_args()

rows = [json.loads(l) for l in open("data/router_s1h2_4arms.jsonl")]
held = [r for r in rows if r["part"] == "heldout"]
random.Random(0).shuffle(held)
held = held[:a.n]
gpu = {json.loads(l)["id"]: json.loads(l)["p"] for l in open(f"{a.run}/preds.jsonl")}

t0 = time.time()
sc = ArmScorer(a.base, a.run, device="cpu", batch_size=1)
print(f"load {time.time() - t0:.1f}s, peak RSS after load {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024:.0f} MB")
ntok = [len(sc.d3.tokenizer(r["text"], add_special_tokens=False)["input_ids"]) for r in held]
print(f"queries {len(held)}, tokens median {int(np.median(ntok))}, p90 {int(np.percentile(ntok, 90))}")
for th in a.threads:
    torch.set_num_threads(th)
    sc.predict([held[0]["text"]])  # warm-up
    lat, diff = [], []
    for r in held:
        t = time.perf_counter()
        p = sc.predict([r["text"]])[0]
        lat.append((time.perf_counter() - t) * 1000)
        if r["id"] in gpu:
            diff.append(np.abs(p - np.array([gpu[r["id"]][x] for x in sc.arms])).max())
    lat = np.array(lat)
    print(f"threads {th:2d}: per query (4 arm questions) median {np.median(lat):.0f} ms, p90 {np.percentile(lat, 90):.0f} ms,"
          f" max {lat.max():.0f} ms | max |p_cpu - p_gpu| {max(diff):.3f}")
print(f"peak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024:.0f} MB")
