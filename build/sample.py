"""Draw a labelling sample: whole passage groups (build_items.group_key), each source in proportion to its share of
the item set, keeping the existing train / held-out split. Ids listed in --include come first (already labelled)."""

import argparse
import json
import random
from collections import defaultdict

from build_items import group_key


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", default="data/items.jsonl")
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--include", help="file of ids to keep first")
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    items = [json.loads(l) for l in open(a.items)]
    keep = {l.strip() for l in open(a.include) if l.strip()} if a.include else set()
    by_src = defaultdict(lambda: defaultdict(list))
    for it in items:
        by_src[it["source"]][group_key(it)].append(it["id"])
    rng = random.Random(a.seed)
    out = []
    for src, groups in sorted(by_src.items()):
        quota = round(a.n * sum(map(len, groups.values())) / len(items))
        keys = sorted(groups)
        rng.shuffle(keys)
        keys.sort(key=lambda k: not any(i in keep for i in groups[k]))  # stable: groups with included ids first
        got = []
        for k in keys:
            if len(got) >= quota:
                break
            got += groups[k]
        out += got
    split = {it["id"]: it["split"] for it in items}
    with open(a.out, "w") as f:
        f.write("\n".join(out) + "\n")
    print(f"{len(out)} ids ({sum(split[i] == 'train' for i in out)} train, {sum(split[i] == 'heldout' for i in out)} "
          f"held-out), {len(keep & set(out))} of {len(keep)} included ids")


if __name__ == "__main__":
    main()
