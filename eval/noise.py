"""Run-to-run variation: the same prompt asked twice of the same arm (callers/pool.py --repeat 1).

If an arm often disagrees with itself, part of the gap between models (and of the frontier) is sampling luck that
no router can predict. Reported on binary tasks: each arm's flip rate between its two runs, the disagreement rate
between two different arms on the same items, and the frontier S with each arm's two runs treated as two arms
(an upper bound made of noise alone)."""

import argparse
import json

import numpy as np

from frontier import best
from pool import cache_path, prompt_hash
from prompts import render
from grade import grade


def load(path, ids, items):
    rows = {}
    for l in open(path):
        r = json.loads(l)
        if r.get("ok") and r["id"] in ids and r.get("prompt_sha") == prompt_hash(render(items[r["id"]])):
            r.update(grade(items[r["id"]], r["response"]))
            rows[r["id"]] = r
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", required=True)
    ap.add_argument("--items", default="data/items.jsonl")
    ap.add_argument("--arms", nargs="+", required=True)
    a = ap.parse_args()
    items = {json.loads(l)["id"]: json.loads(l) for l in open(a.items)}
    ids = {l.strip() for l in open(a.ids) if l.strip()}
    one = {m: load(cache_path(m), ids, items) for m in a.arms}
    two = {m: load(cache_path(m, repeat=1), ids, items) for m in a.arms}
    common = sorted(set.intersection(*(set(one[m]) & set(two[m]) for m in a.arms)))
    binary = [i for i in common if items[i]["task"] != "translate"]
    print(f"items with both runs of every arm: {len(common)} ({len(binary)} binary)\n")
    for m in a.arms:
        x = np.array([one[m][i]["score"] for i in binary])
        y = np.array([two[m][i]["score"] for i in binary])
        print(f"  {m.split('/')[-1]:24s} run1 {x.mean():.3f}  run2 {y.mean():.3f}  flips between runs {np.mean(x != y):.1%}")
    for p, q in zip(a.arms, a.arms[1:]):
        x = np.array([one[p][i]["score"] for i in binary])
        y = np.array([one[q][i]["score"] for i in binary])
        print(f"  {p.split('/')[-1]} vs {q.split('/')[-1]}: disagree on {np.mean(x != y):.1%}")
    print()
    for m in a.arms:
        S = np.array([[one[m][i]["score"], two[m][i]["score"]] for i in common])
        C = np.array([[one[m][i]["routerarena_usd"], two[m][i]["routerarena_usd"]] for i in common])
        _, acc, cost, s = best(S, C)
        print(f"  frontier of {m.split('/')[-1]} with itself (noise only): score {acc:.3f} vs {S.mean():.3f} single")
    S = np.array([[one[m][i]["score"] for m in a.arms] for i in common])
    print(f"  frontier across the arms: score {S.max(1).mean():.3f}")


if __name__ == "__main__":
    main()
