"""Paired comparison of two runs of the same model on the same items: accuracy, output tokens, RouterArena-priced
cost, by item set (first set / hard set). python eval/concise_compare.py --ids runs/s1h2_val_ids.txt"""
import argparse
import json

import numpy as np

from pool import EXTRA_PRICES
from pool_report import load

ap = argparse.ArgumentParser()
ap.add_argument("--ids", required=True)
ap.add_argument("--items", default="data/items_all.jsonl")
ap.add_argument("--a", default="google/gemini-3.8-flash")
ap.add_argument("--b", default="google/gemini-3.8-flash@concise")
a = ap.parse_args()
items = {json.loads(l)["id"]: json.loads(l) for l in open(a.items)}
ids = {l.strip() for l in open(a.ids)}
hard_src = {json.loads(l)["source"] for l in open("data/items_hard.jsonl")}
prices = {**EXTRA_PRICES, **json.load(open("/routerarena/model_cost/model_cost.json"))}
p = prices["google/gemini-3.8-flash"]
A, B = load(a.a, ids, items), load(a.b, ids, items)
both = sorted(set(A) & set(B))
print(f"{len(ids)} ids; graded: {a.a} {len(A)}, {a.b} {len(B)}, both {len(both)}")


def cost(r):
    return (r["input_tokens"] * p["input_token_price_per_million"] + r["output_tokens"] *
            p["output_token_price_per_million"]) / 1e6


for lab, sel in (("all", both), ("first set", [i for i in both if items[i]["source"] not in hard_src]),
                 ("hard set", [i for i in both if items[i]["source"] in hard_src])):
    if not sel:
        continue
    sa, sb = np.array([A[i]["score"] for i in sel]), np.array([B[i]["score"] for i in sel])
    d = sb - sa
    se = d.std(ddof=1) / np.sqrt(len(d))
    ca, cb = np.mean([cost(A[i]) for i in sel]) * 1000, np.mean([cost(B[i]) for i in sel]) * 1000
    oa, ob = np.mean([A[i]["output_tokens"] for i in sel]), np.mean([B[i]["output_tokens"] for i in sel])
    print(f"{lab:9s} n={len(sel):4d} acc {sa.mean():.3f} -> {sb.mean():.3f} (diff {d.mean():+.3f} +- {1.96 * se:.3f})  "
          f"out tokens {oa:.0f} -> {ob:.0f}  $/1K {ca:.2f} -> {cb:.2f} ({cb / ca - 1:+.0%})")
by = {}
for i in both:
    t = items[i]["task"]
    by.setdefault(t, []).append(B[i]["score"] - A[i]["score"])
print("by task (diff, n):", {t: (round(float(np.mean(v)), 3), len(v)) for t, v in by.items()})
