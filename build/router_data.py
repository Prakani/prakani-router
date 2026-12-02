"""Router training data from the pool caches: one row per item answered by every arm, with each arm's graded score
(continuous for translation) and RouterArena-priced cost. The text is the query content only (context, question,
options): never our answer-format line, the source or the task.

part: "heldout" items keep the item split (never used for training or tuning); training items are divided into
"train" and "val" (checkpoint and lam selection) by passage group.
"""

import argparse
import hashlib
import json

from baseline import query_text
from build_items import group_key
from pool_report import load


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", required=True)
    ap.add_argument("--items", default="data/items.jsonl")
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--val", type=float, default=0.12)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    items = {json.loads(l)["id"]: json.loads(l) for l in open(a.items)}
    want = {l.strip() for l in open(a.ids) if l.strip()}
    runs = {r: load(r, want, items) for r in a.runs}
    ids = sorted(set.intersection(*(set(v) for v in runs.values())))
    # item sets split with different held-out shares (0.15, 0.30) can put one group on both sides: a group with any
    # held-out item is held out, and its other items are dropped (the held-out set stays as built)
    held_groups = {group_key(items[i]) for i in ids if items[i]["split"] == "heldout"}
    n = {"train": 0, "val": 0, "heldout": 0, "dropped (group held out)": 0}
    with open(a.out, "w") as f:
        for i in ids:
            it = items[i]
            if it["split"] != "heldout" and group_key(it) in held_groups:
                n["dropped (group held out)"] += 1
                continue
            if it["split"] == "heldout":
                part = "heldout"
            else:
                h = int(hashlib.sha1(("val:" + group_key(it)).encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
                part = "val" if h < a.val else "train"
            n[part] += 1
            f.write(json.dumps({"id": i, "part": part, "task": it["task"], "group": group_key(it)[:80],
                                "text": query_text(it),
                                "scores": {r: runs[r][i]["score"] for r in a.runs},
                                "costs": {r: runs[r][i]["routerarena_usd"] for r in a.runs}}, ensure_ascii=False) + "\n")
    print(f"{len(ids)} rows: {n}")


if __name__ == "__main__":
    main()
