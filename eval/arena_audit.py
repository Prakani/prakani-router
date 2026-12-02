"""Integrity self-audit on an evaluated RouterArena prediction file: does the router do better on the public sub_10
queries than on the rest? (README "Data integrity"; RouterArena's own integrity test.) Read-only; run after
RouterArena's evaluator has filled accuracy and cost. Results are only reported, never used to change the router.

    python eval/arena_audit.py --predictions runs/ra_full_v2_prakani-router_predictions.json \
        --sub10 ../../leaderboards/RouterArena/dataset/router_data_10.json

Reports accuracy, $/1K (the evaluator's cost, router calls included) and RouterArena score on sub_10 vs the rest, a two-proportion z for the
accuracy gap, the gap within each source dataset (weighted by the rest's counts; the dataset name is read from the
global index only for this audit), the arm shares on each side, and each arm's accuracy on each side.
"""
import argparse
import json
import math
import re
from collections import Counter, defaultdict

from frontier import arena_s

ap = argparse.ArgumentParser()
ap.add_argument("--predictions", required=True)
ap.add_argument("--sub10", required=True)
a = ap.parse_args()
sub = {e["global index"] for e in json.load(open(a.sub10))}
rows = [r for r in json.load(open(a.predictions)) if not r["for_optimality"]]
side = {"sub_10": [r for r in rows if r["global index"] in sub], "rest": [r for r in rows if r["global index"] not in sub]}


def summary(rs):
    acc = sum(r["accuracy"] or 0 for r in rs) / len(rs)
    cost = sum(r["cost"] or 0 for r in rs) / len(rs) * 1000  # "cost" already includes router_cost
    return acc, cost, arena_s(acc, cost)


out = {}
for k, rs in side.items():
    acc, cost, s = summary(rs)
    out[k] = (len(rs), acc)
    print(f"{k:7s} n={len(rs):5d} acc {acc:.4f} $/1K {cost:.3f} S {s:.2f}")
(n1, p1), (n2, p2) = out["sub_10"], out["rest"]
p = (n1 * p1 + n2 * p2) / (n1 + n2)
z = (p1 - p2) / math.sqrt(p * (1 - p) * (1 / n1 + 1 / n2))
print(f"accuracy gap sub_10 - rest: {p1 - p2:+.4f} (z {z:+.2f})")


def dataset(r):
    return re.sub(r"_\d+$", "", r["global index"])


by = defaultdict(lambda: {"sub_10": [], "rest": []})
for k, rs in side.items():
    for r in rs:
        by[dataset(r)][k].append(r["accuracy"] or 0)
num = den = 0
for d, v in by.items():
    if v["sub_10"] and v["rest"]:
        w = len(v["rest"])
        num += w * (sum(v["sub_10"]) / len(v["sub_10"]) - sum(v["rest"]) / len(v["rest"]))
        den += w
print(f"within-dataset gap (weighted by rest counts, {sum(1 for v in by.values() if v['sub_10'] and v['rest'])} "
      f"datasets): {num / den:+.4f}")
arms = sorted({r["prediction"] for r in rows})
print("arm shares and accuracy (sub_10 | rest):")
for m in arms:
    cells = []
    for k, rs in side.items():
        x = [r["accuracy"] or 0 for r in rs if r["prediction"] == m]
        cells.append(f"{len(x) / len(rs):6.1%} acc {sum(x) / max(len(x), 1):.3f}")
    print(f"  {m:32s} " + " | ".join(cells))
