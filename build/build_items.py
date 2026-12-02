"""Build the external item set: draw items from each source (sources.py), drop every item overlapping a RouterArena
prompt (overlap.py), and split train / held-out by group: items sharing a passage (same source and context) land on
the same side, so held-out items never reuse a training passage.

Writes data/items.jsonl (one item per line, with split), data/overlap_dropped.jsonl and data/items_report.json.
Sampling is seeded and stable: the same arguments give the same items.
"""

import argparse
import hashlib
import re
import json
import os
import random
from collections import Counter

from datasets import load_dataset

from overlap import RouterArenaIndex
from sources import SOURCES, clean


def item_id(source, question, context):
    return source + ":" + hashlib.sha1(f"{question}\n{context}".encode()).hexdigest()[:16]


def _norm(s):
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", (s or "").lower()).split())


def group_key(item):
    """Items about the same passage share a group; items without a passage are grouped by their normalised question,
    so a problem repeated in two sources (MMLU / MMLU-Pro, MATH / AIME) cannot sit on both sides."""
    ctx = _norm(item.get("context"))
    return "ctx:" + ctx if ctx else "q:" + _norm(item["question"])


def held_out(key, frac):
    return int(hashlib.sha1(key.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF < frac


def load_rows(args):
    name, cfg, split = args
    if name == "parquet":
        return load_dataset("parquet", data_files=cfg, split=split)
    try:
        return load_dataset(name, cfg, split=split)
    except RuntimeError as e:  # script-based dataset: read the Hub's parquet conversion instead
        if "scripts are no longer supported" not in str(e):
            raise
        files = f"hf://datasets/{name}@refs%2Fconvert%2Fparquet/{cfg or 'default'}/{split}/*.parquet"
        return load_dataset("parquet", data_files=files, split="train")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--routerarena", default="data/routerarena", help="RouterArena parquet files (overlap check only)")
    ap.add_argument("--out", default="data/items.jsonl")
    ap.add_argument("--heldout", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--only", nargs="*", help="build only these sources (for testing)")
    a = ap.parse_args()

    index = RouterArenaIndex(a.routerarena)
    report, items, dropped = {}, [], []
    for name, load_args, convert, n in SOURCES:
        if a.only and name not in a.only:
            continue
        rows = load_rows(load_args)
        order = list(range(len(rows)))
        random.Random(f"{a.seed}:{name}").shuffle(order)
        kept, seen, stats = 0, set(), Counter()
        for i in order:
            if kept >= n:
                break
            it = convert(rows[i])
            if it is None:
                stats["unusable"] += 1
                continue
            it["question"], it["context"] = clean(it["question"]), clean(it.get("context", ""))
            iid = item_id(name, it["question"], it["context"])
            if iid in seen:
                stats["duplicate"] += 1
                continue
            seen.add(iid)
            parts = [it["question"], it["context"]] + ([it["answer"]] if it["task"] == "translate" else [])
            ov = index.check(*parts)
            if ov["overlap"]:
                stats["overlap"] += 1
                dropped.append({"id": iid, "source": name, "how": ov["how"], "question": it["question"][:300]})
                continue
            it.update(id=iid, source=name)
            it["split"] = "heldout" if held_out(group_key(it), a.heldout) else "train"
            items.append(it)
            kept += 1
        stats.update(kept=kept, rows=len(rows), target=n)
        report[name] = dict(stats)
        print(name, dict(stats), flush=True)

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    with open(a.out.replace("items.jsonl", "overlap_dropped.jsonl"), "w") as f:
        for d in dropped:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    summary = {
        "items": len(items),
        "train": sum(it["split"] == "train" for it in items),
        "heldout": sum(it["split"] == "heldout" for it in items),
        "overlap_dropped": len(dropped),
        "by_task": dict(Counter(it["task"] for it in items)),
        "sources": report,
    }
    json.dump(summary, open(a.out.replace("items.jsonl", "items_report.json"), "w"), indent=2)
    print(json.dumps({k: v for k, v in summary.items() if k != "sources"}, indent=2))


if __name__ == "__main__":
    main()
