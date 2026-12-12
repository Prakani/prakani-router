"""Smoke report for candidate arms against the 4 released arms on a fixed item set (no API calls).

Per arm: accuracy and RouterArena-priced $ per 1K on the hard train items and on the val items of the set. Then the
cost-aware oracle (per item, the arm with the best score - lam * cost, with perfect knowledge) over the 4 arms and over
the 4 arms plus each candidate, and how often the candidate is picked. Every arm is priced from its token counts with
the given model_cost.json.

    python eval/arm_smoke.py --ids runs/inkling2s_smoke_ids.txt --cands nvidia/nemotron-3.5-lightning ...
"""
import argparse
import json

import numpy as np

from frontier import arena_s
from pool import cache_path

BASE = {"deepseek/deepseek-v4-flash": "data/pool/deepseek__deepseek-v4-flash__cheapest.jsonl",
        "google/gemma-4-31b-it": "data/pool/google__gemma-4-31b-it__kt.jsonl",
        "deepseek/deepseek-v4.1-flash": "data/pool/deepseek__deepseek-v4.1-flash__cheapest.jsonl",
        "google/gemini-3.8-flash": "data/pool/google__gemini-3.8-flash__google-ai-studio-flex.jsonl"}

ap = argparse.ArgumentParser()
ap.add_argument("--ids", required=True)
ap.add_argument("--cands", nargs="+", required=True)
ap.add_argument("--prices", default="data/prices/model_cost_2026-12-08.json")
ap.add_argument("--data", default="data/router_s1h2_4arms.jsonl", help="for each item's split")
ap.add_argument("--lam", type=float, default=50.0)
a = ap.parse_args()
prices = json.load(open(a.prices))
ids = [l.strip() for l in open(a.ids) if l.strip()]
part = {r["id"]: r["part"] for r in map(json.loads, open(a.data))}
files = {**BASE, **{c: cache_path(c) for c in a.cands}}
arms = list(files)


def load(arm):
    rows = {r["id"]: r for r in map(json.loads, open(files[arm])) if r.get("ok")}
    p = prices.get(arm) or prices[arm.split("@")[0]]
    return {i: (r["score"], (r["input_tokens"] * p["input_token_price_per_million"]
                             + r["output_tokens"] * p["output_token_price_per_million"]) / 1e6)
            for i, r in rows.items()}


res = {x: load(x) for x in arms}
ids = [i for i in ids if all(i in res[x] for x in arms)]
S = np.array([[res[x][i][0] for x in arms] for i in ids])
C = np.array([[res[x][i][1] for x in arms] for i in ids])
groups = {"hard (train)": np.array([part.get(i) == "train" for i in ids]),
          "val": np.array([part.get(i) == "val" for i in ids])}
print(f"{len(ids)} items scored by every arm; prices {a.prices}")
for g, m in groups.items():
    print(f"{g} ({m.sum()} items): acc / $ per 1K")
    for k, x in enumerate(arms):
        print(f"  {x:38s} {S[m, k].mean():.3f} / {C[m, k].mean() * 1000:6.3f}")


def oracle(cols, m):
    s, c = S[m][:, cols], C[m][:, cols]
    pick = np.argmax(s - a.lam * c - 1e-12 * c, axis=1)
    j = np.arange(m.sum())
    return s[j, pick].mean(), c[j, pick].mean() * 1000, pick


m = groups["val"]
base = list(range(4))
acc, cost, _ = oracle(base, m)
s0 = arena_s(acc, cost)
print(f"\ncost-aware oracle at lam {a.lam:g} on val: 4 arms acc {acc:.3f} ${cost:.3f}/1K S {s0:.2f}")
for k in range(4, len(arms)):
    acc, cost, pick = oracle(base + [k], m)
    s = arena_s(acc, cost)
    print(f"  + {arms[k]:36s} acc {acc:.3f} ${cost:.3f}/1K S {s:.2f} ({s - s0:+.2f}); picked on {(pick == 4).mean():.0%}")
acc, cost, pick = oracle(list(range(len(arms))), m)
print(f"  + all candidates                         acc {acc:.3f} ${cost:.3f}/1K S {arena_s(acc, cost):.2f} "
      f"({arena_s(acc, cost) - s0:+.2f})")
