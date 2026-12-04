"""Prakani Lite Router 0.1, int8 (smaller and faster): pick one model for a query on CPU.

    pip install onnxruntime tokenizers numpy
    python infer_int8.py "Which planet has the most moons?"            # one query
    python infer_int8.py --preset cheap --file queries.txt              # one query per line
    echo "What is 17 * 23?" | python infer_int8.py                      # from stdin

Prints one JSON line per query: the chosen model, the OpenRouter request fields to send with it (provider routing and
reasoning settings), and every model's P(correct) and predicted cost. Needs router_int8.onnx, tokenizer.json and
router.json from this folder.

int8 against fp32: about 1.5x faster and 40% of the memory; it makes fp32's choice wherever one model is clearly
ahead, and may pick the other side of a near-tie (no change in accuracy or spend on our held-out set). Use
infer_fp32.py when you need the exact reference.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
ONNX_FILE = "router_int8.onnx"
PRECISION = "int8"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("query", nargs="?", help="the query text (default: read --file or stdin)")
    ap.add_argument("--file", help="a text file with one query per line")
    ap.add_argument("--preset", default="balanced", choices=("quality", "balanced", "cheap"))
    ap.add_argument("--lam", type=float, help="cost weight; overrides --preset (0 = always the likeliest correct)")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--dir", default=HERE, help="folder holding the model files")
    a = ap.parse_args()

    cfg = json.load(open(os.path.join(a.dir, "router.json")))
    arms = cfg["arms"]
    lam = a.lam if a.lam is not None else cfg["presets"][PRECISION][a.preset]["lam"]
    tok = Tokenizer.from_file(os.path.join(a.dir, cfg["tokenizer"]))
    tok.enable_truncation(cfg["max_tokens"])
    opt = ort.SessionOptions()
    opt.intra_op_num_threads, opt.inter_op_num_threads = a.threads, 1
    sess = ort.InferenceSession(os.path.join(a.dir, ONNX_FILE), opt, providers=["CPUExecutionProvider"])

    if a.query is not None:
        queries = [a.query]
    elif a.file:
        queries = [l.rstrip("\n").replace("\\n", "\n") for l in open(a.file) if l.strip()]
    else:
        queries = [sys.stdin.read()]

    for q in queries:
        t0 = time.perf_counter()
        ids = np.array([tok.encode(q).ids], dtype=np.int64)
        p, c = sess.run(None, {"input_ids": ids, "attention_mask": np.ones_like(ids)})
        p, c = p[0], c[0]
        k = int(np.argmax(p - lam * c - 1e-12 * c))  # ties go to the cheaper model
        arm = arms[k]
        call = cfg["openrouter"][arm]
        print(json.dumps({
            "model": call["model"],
            "openrouter_request": {"model": call["model"], "provider": call["provider"], **call["extra"]},
            "p_correct": {x: round(float(v), 4) for x, v in zip(arms, p)},
            "cost_usd": {x: float(f"{v:.3g}") for x, v in zip(arms, c)},
            "lam": lam, "precision": PRECISION, "tokens": int(ids.shape[1]),
            "ms": round((time.perf_counter() - t0) * 1000, 1)}), flush=True)


if __name__ == "__main__":
    main()
