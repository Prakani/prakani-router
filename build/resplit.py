"""Re-assign train / held-out in data/items.jsonl with the grouped split of build_items.py, keeping items and ids
(so cached pool answers stay valid). Reports passages shared across the split before and after."""

import argparse
import json
from collections import defaultdict

from build_items import group_key, held_out


def shared(items):
    sides = defaultdict(set)
    for it in items:
        if it.get("context"):
            sides[(it["source"], " ".join(it["context"].split()))].add(it["split"])
    n = defaultdict(int)
    for it in items:
        if it.get("context") and len(sides[(it["source"], " ".join(it["context"].split()))]) > 1 \
                and it["split"] == "heldout":
            n[it["source"]] += 1
    return dict(n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", default="data/items.jsonl")
    ap.add_argument("--heldout", type=float, default=0.15)
    a = ap.parse_args()
    items = [json.loads(l) for l in open(a.items)]
    print("held-out items sharing a passage with training, before:", shared(items))
    for it in items:
        it["split"] = "heldout" if held_out(group_key(it), a.heldout) else "train"
    print("after:", shared(items))
    q = defaultdict(set)
    for it in items:
        if not it.get("context"):
            q[group_key(it)].add(it["split"])
    print("passage-free questions on both sides:", sum(len(v) > 1 for v in q.values()))
    print("train", sum(it["split"] == "train" for it in items), "heldout", sum(it["split"] == "heldout" for it in items))
    with open(a.items, "w") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
