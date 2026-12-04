"""CPU latency of the vela3.1-pico-150m lite router: one encoder pass per query (mean pool) + 8 linear heads (score
and cost per arm), one query at a time, fp32 PyTorch and the package's int8 ONNX encoder. No API calls.

    python eval/vela_cpu_bench.py --threads 2 4 --n 100
"""
import argparse
import json
import random
import resource
import sys
import time

import numpy as np
import torch

from baseline import query_text

ap = argparse.ArgumentParser()
ap.add_argument("--base", default="/models/vela3.1-pico-150m")
ap.add_argument("--threads", type=int, nargs="+", default=[2, 4])
ap.add_argument("--n", type=int, default=100)
ap.add_argument("--max-len", type=int, default=1024)
a = ap.parse_args()
sys.path.insert(0, a.base)
from vela3_encoder import DecisionEncoder  # noqa: E402

rows = [json.loads(l) for l in open("data/router_s1h2_4arms.jsonl") if json.loads(l)["part"] == "heldout"]
random.Random(0).shuffle(rows)
items = {json.loads(l)["id"]: json.loads(l) for l in open("data/items_all.jsonl")}
texts = [query_text(items[r["id"]]) for r in rows[:a.n]]
m = DecisionEncoder.load(a.base, device="cpu")
W = np.random.default_rng(0).standard_normal((768, 8)).astype(np.float32)  # stands in for the 8 ridge heads
ntok = [len(m.tok(t, truncation=True, max_length=a.max_len)["input_ids"]) for t in texts]
print(f"queries {len(texts)}, tokens median {int(np.median(ntok))}, p90 {int(np.percentile(ntok, 90))}, max {max(ntok)}")


def torch_enc(enc):
    with torch.no_grad():
        return m.encoder(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]).last_hidden_state.numpy()


sess = {}
try:
    import onnxruntime as ort
except ImportError:
    ort = None


def onnx_enc(th):
    if th not in sess:
        o = ort.SessionOptions()
        o.intra_op_num_threads, o.inter_op_num_threads = th, 1
        sess[th] = ort.InferenceSession(f"{a.base}/onnx/encoder_q8_xdown.onnx", o, providers=["CPUExecutionProvider"])
    s = sess[th]
    return lambda enc: s.run(None, {"input_ids": enc["input_ids"].numpy().astype(np.int64),
                                    "attention_mask": enc["attention_mask"].numpy().astype(np.int64)})[0]


for th in a.threads:
    torch.set_num_threads(th)
    for name, f in (("fp32 torch", torch_enc), ("int8 onnx", onnx_enc(th) if ort else None)):
        if f is None:
            print("int8 onnx: onnxruntime not installed")
            continue
        lat = []
        for k, t in enumerate([texts[0]] * 2 + texts):
            t0 = time.perf_counter()
            enc = m.tok([t], truncation=True, max_length=a.max_len, return_tensors="pt")
            h = f(enc)
            v = h[0].mean(0)
            _ = (v / np.linalg.norm(v)) @ W
            if k >= 2:
                lat.append((time.perf_counter() - t0) * 1000)
        lat = np.array(lat)
        print(f"threads {th}: {name:10s} median {np.median(lat):6.1f} ms, p90 {np.percentile(lat, 90):6.1f} ms, "
              f"max {lat.max():6.1f} ms")
print(f"peak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024:.0f} MB")
