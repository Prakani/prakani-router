"""Prakani lite router: picks one model from a 4-model OpenRouter pool per query, on CPU, in one encoder pass.

    pip install onnxruntime tokenizers numpy
    from router import LiteRouter
    r = LiteRouter("path/to/prakani-lite-router-0.1", preset="balanced", precision="int8")  # or "fp32" (exact)
    d = r.route("Which planet has the most moons?\\n\\nA. Mars\\nB. Saturn\\nC. Venus\\nD. Mercury")
    d["model"], d["provider"], d["extra"]   # OpenRouter model id, pinned provider endpoints, request settings

Rule: argmax over models of P(correct) - lam * predicted cost (USD per query). lam comes from a preset in
router.json or is passed directly; lam 0 always takes the most likely correct model. precision "fp32" runs the exact
graph; "int8" is smaller and faster and picks the same model on most queries (see the README).
"""
import json
import os
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer


class LiteRouter:
    def __init__(self, path=None, preset="balanced", lam=None, precision="int8", threads=4):
        path = Path(path or os.path.dirname(os.path.abspath(__file__)))
        self.cfg = json.load(open(path / "router.json"))
        self.arms = self.cfg["arms"]
        self.lam = float(lam if lam is not None else self.cfg["presets"][precision][preset]["lam"])
        self.tok = Tokenizer.from_file(str(path / "tokenizer.json"))
        self.tok.enable_truncation(self.cfg["max_tokens"])
        o = ort.SessionOptions()
        o.intra_op_num_threads, o.inter_op_num_threads = threads, 1
        self.sess = ort.InferenceSession(str(path / self.cfg["onnx"][precision]), o, providers=["CPUExecutionProvider"])

    def scores(self, text):
        """P(correct) and predicted cost (USD per query) for each model."""
        ids = np.array([self.tok.encode(text).ids], dtype=np.int64)
        p, c = self.sess.run(None, {"input_ids": ids, "attention_mask": np.ones_like(ids)})
        return p[0], c[0]

    def route(self, text, lam=None):
        p, c = self.scores(text)
        lam = self.lam if lam is None else float(lam)
        k = int(np.argmax(p - lam * c - 1e-12 * c))
        arm = self.arms[k]
        call = self.cfg["openrouter"][arm]
        return {"arm": arm, "model": call["model"], "provider": call["provider"], "extra": call["extra"],
                "p_correct": dict(zip(self.arms, map(float, p))), "cost_usd": dict(zip(self.arms, map(float, c))),
                "lam": lam}


if __name__ == "__main__":
    import sys
    import time
    r = LiteRouter(preset=sys.argv[1] if len(sys.argv) > 1 else "balanced",
                   precision=sys.argv[2] if len(sys.argv) > 2 else "int8")
    for q in ("What is 17 * 23?",
              "Prove that there are infinitely many primes p such that p + 2 is also prime, or explain why this is open.",
              "Which planet has the most moons?\n\nA. Mars\nB. Saturn\nC. Venus\nD. Mercury"):
        t = time.perf_counter()
        d = r.route(q)
        print(f"{(time.perf_counter() - t) * 1000:5.0f} ms  {d['arm']:30s} "
              + " ".join(f"{a.split('/')[1]}={d['p_correct'][a]:.2f}" for a in r.arms))
