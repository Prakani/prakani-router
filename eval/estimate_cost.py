"""Labelling cost estimate before any API call: input tokens counted with d3-mini's tokenizer (Qwen3.5 family; other
providers' tokenizers differ by roughly +-20%), output tokens assumed per task type until a pilot measures them.
Prices from RouterArena's model_cost.json (the table the evaluator charges)."""

import argparse
import json
from collections import defaultdict

from transformers import AutoTokenizer

PROMPT_OVERHEAD = 60  # our instruction and answer-format lines
# assumed output tokens per task (no reasoning mode): brief working, then the final answer
OUT = {"mcq": 200, "label": 80, "short": 40, "math": 400, "translate": None, "chess": 60}
AIME_OUT = 900
POOL = ["deepseek/deepseek-v4-flash", "google/gemma-4-31b-it", "qwen/qwen3-235b-a22b-2507",
        "google/gemini-3-flash-preview"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", default="data/items.jsonl")
    ap.add_argument("--prices", default="/routerarena/model_cost/model_cost.json")
    ap.add_argument("--tokenizer", default="/models/d3-mini")
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    prices = json.load(open(a.prices))
    tin, tout, n = defaultdict(int), defaultdict(int), defaultdict(int)
    for line in open(a.items):
        it = json.loads(line)
        text = "\n".join([it["context"], it["question"], *it.get("options", [])])
        k = len(tok(text)["input_ids"]) + PROMPT_OVERHEAD
        o = OUT[it["task"]]
        o = int(1.3 * (k - PROMPT_OVERHEAD)) if o is None else (AIME_OUT if it["source"] == "aime" else o)
        tin[it["task"]] += k
        tout[it["task"]] += o
        n[it["task"]] += 1
    I, O = sum(tin.values()), sum(tout.values())
    print(f"items {sum(n.values())}: input {I/1e6:.2f}M tokens, output {O/1e6:.2f}M tokens (assumed)")
    for t in n:
        print(f"  {t:10s} n={n[t]:6d} in/item={tin[t]/n[t]:6.0f} out/item={tout[t]/n[t]:5.0f}")
    total = 0
    for m in POOL:
        p = prices[m]
        c = I / 1e6 * p["input_token_price_per_million"] + O / 1e6 * p["output_token_price_per_million"]
        total += c
        print(f"  {m:32s} ${c:7.2f}   (x2 output: ${I/1e6*p['input_token_price_per_million'] + 2*O/1e6*p['output_token_price_per_million']:.2f})")
    print(f"  pool total ${total:.2f}")


if __name__ == "__main__":
    main()
