"""CPU latency and peak memory of lite-router ONNX files, one query at a time: each file in a fresh process (so peak
RSS is that file's), at 1, 2 and 4 threads, on 200 held-out queries (tokenised with the package's tokenizer).
No API calls.

    python eval/lite_bench.py hf/prakani-lite-router-0.1/router_fp32.onnx hf/prakani-lite-router-0.1/router_int8.onnx
"""
import argparse
import json
import random
import resource
import subprocess
import sys
import time

ap = argparse.ArgumentParser()
ap.add_argument("files", nargs="+")
ap.add_argument("--tokenizer", default="hf/prakani-lite-router-0.1/tokenizer.json")
ap.add_argument("--n", type=int, default=200)
ap.add_argument("--one", action="store_true", help=argparse.SUPPRESS)
a = ap.parse_args()

if not a.one:
    for f in a.files:
        subprocess.run([sys.executable, __file__, f, "--tokenizer", a.tokenizer, "--n", str(a.n), "--one"], check=True)
    sys.exit()

import numpy as np  # noqa: E402
import onnxruntime as ort  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402

from baseline import query_text  # noqa: E402

rows = [json.loads(l) for l in open("data/router_s1h2_4arms.jsonl") if json.loads(l)["part"] == "heldout"]
random.Random(0).shuffle(rows)
items = {json.loads(l)["id"]: json.loads(l) for l in open("data/items_all.jsonl")}
tok = Tokenizer.from_file(a.tokenizer)
tok.enable_truncation(1024)
ids = [tok.encode(query_text(items[r["id"]])).ids for r in rows[:a.n]]
line = []
for th in (1, 2, 4):
    o = ort.SessionOptions()
    o.intra_op_num_threads, o.inter_op_num_threads = th, 1
    t0 = time.time()
    s = ort.InferenceSession(a.files[0], o, providers=["CPUExecutionProvider"])
    load = time.time() - t0
    lat = []
    for k, t in enumerate(ids[:3] + ids):
        x = np.array([t], dtype=np.int64)
        t1 = time.perf_counter()
        s.run(None, {"input_ids": x, "attention_mask": np.ones_like(x)})
        if k >= 3:
            lat.append((time.perf_counter() - t1) * 1000)
    line.append(f"{th} thr {np.median(lat):.0f} / {np.percentile(lat, 90):.0f} ms")
    del s
print(f"{a.files[0]}: load {load:.1f}s | median / p90: " + ", ".join(line)
      + f" | peak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024:.0f} MB "
      f"({len(ids)} held-out queries, median {int(np.median([len(t) for t in ids]))} tokens)", flush=True)
