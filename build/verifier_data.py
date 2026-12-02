"""Answer-checker (verifier) training data: one row per (item, arm) answer from the pool caches, the text being the
query content followed by that arm's answer, the target its graded score (continuous for translation).

    python build/verifier_data.py --ids runs/stage1_ids.txt --runs <arm> ... --out data/verifier_v1.jsonl

The query is query_text (context, question, options: never our answer-format line, source or task). Long queries keep
their start and long answers their end (where the final answer is), so the row stays within the trainer's token
limit. Parts as in router_data.py: "heldout" keeps the item split; training items go to "train" or "val" by passage
group, so all answers to one item share a part. Only --val-arms answers are kept in "val" (checkpoint selection on a
smaller set); the other val answers are dropped.
"""

import argparse
import hashlib
import json
from collections import Counter

from baseline import query_text
from build_items import group_key
from pool_report import load

Q_CHARS, A_CHARS = 3000, 3000


def text_of(it, answer):
    q = query_text(it)
    if len(q) > Q_CHARS:
        q = q[:Q_CHARS] + " ..."
    a = (answer or "").strip()
    if len(a) > A_CHARS:
        a = "... " + a[-A_CHARS:]
    return f"{q}\n\nProposed answer:\n{a}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", required=True)
    ap.add_argument("--items", default="data/items.jsonl")
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--val", type=float, default=0.12)
    ap.add_argument("--val-arms", nargs="+", default=["deepseek/deepseek-v4.1-flash", "z-ai/glm-5.3-flash"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    items = {json.loads(l)["id"]: json.loads(l) for l in open(a.items)}
    want = {l.strip() for l in open(a.ids) if l.strip()}
    n = Counter()
    with open(a.out, "w") as f:
        for run in a.runs:
            for i, r in sorted(load(run, want, items).items()):
                it = items[i]
                if it["split"] == "heldout":
                    part = "heldout"
                else:
                    h = int(hashlib.sha1(("val:" + group_key(it)).encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
                    part = "val" if h < a.val else "train"
                    if part == "val" and run not in a.val_arms:
                        n["val dropped"] += 1
                        continue
                n[part] += 1
                f.write(json.dumps({"id": f"{i}|{run}", "item": i, "arm": run, "part": part, "task": it["task"],
                                    "text": text_of(it, r["response"]), "scores": {"answer": float(r["score"])},
                                    "costs": {"answer": r["routerarena_usd"]}}, ensure_ascii=False) + "\n")
    print(dict(n))


if __name__ == "__main__":
    main()
