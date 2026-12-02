"""Hard item set: public benchmarks built to be difficult, so that the pool's strong and cheap models differ on them.
Our first item set (build_items.py) is too easy to tell the arms apart (v4.1-flash 0.878 on held-out).

    python build/build_hard.py --out data/items_hard.jsonl

Sources were picked for being hard in general (competition math, expert multiple choice, BIG-Bench Extra Hard, rated
chess puzzles), not from any RouterArena result. Every item goes through the same RouterArena overlap check as
build_items.py, and the same group split (held-out share 0.30 here, so the held-out comparison has enough hard items).
Math answers are kept only when they are plain numbers, so grading is exact.
"""

import argparse
import json
import random
import re
from collections import Counter

import pandas as pd
from datasets import load_dataset

from build_items import group_key, held_out, item_id
from overlap import RouterArenaIndex
from sources import clean

HF = "https://huggingface.co/datasets"
NUM = re.compile(r"^-?\d+(\.\d+)?$")


def numeric(s):
    s = str(s).strip().replace(",", "").strip("$")
    return s if NUM.match(s) else None


def omni_math(min_difficulty=6):
    for r in load_dataset("json", data_files=f"{HF}/KbsdJames/Omni-MATH/resolve/main/test.jsonl", split="train"):
        a = numeric(r["answer"])
        if a is not None and r["difficulty"] >= min_difficulty:
            yield dict(question=r["problem"], answer=a, domain="math/olympiad", task="math",
                       meta={"difficulty": r["difficulty"]})


def matharena(name):
    def f():
        for r in pd.read_parquet(f"{HF}/MathArena/{name}/resolve/main/data/train-00000-of-00001.parquet").to_dict(
                "records"):
            a = numeric(r["answer"])
            if a is not None:
                yield dict(question=r["problem"], answer=a, domain="math/competition", task="math")
    return f


def theoremqa():
    d = pd.read_parquet(f"{HF}/TIGER-Lab/TheoremQA/resolve/main/data/test-00000-of-00001.parquet")
    for r in d.to_dict("records"):
        a = numeric(r["Answer"])
        if r["Answer_type"] in ("integer", "float") and str(r["Picture"]) == "None" and a is not None:
            yield dict(question=r["Question"], answer=a, domain="math/theorem", task="math")


def supergpqa():
    for r in load_dataset("json", data_files=f"{HF}/m-a-p/SuperGPQA/resolve/main/SuperGPQA-all.jsonl", split="train"):
        if r["difficulty"] == "hard":
            yield dict(question=r["question"], options=list(r["options"]), answer=r["answer_letter"],
                       domain=f"expert/{r['discipline'].lower()}", task="mcq")


def bbeh():
    rows = load_dataset("json", data_files=f"{HF}/BBEH/bbeh/resolve/main/bbeh_data.json", split="train")
    for r in rows:
        # the input carries its own question and answer format; the task name is only kept in meta
        yield dict(question=r["input"], answer=[str(r["target"])], domain="reasoning/bbeh", task="short",
                   meta={"bbeh_task": r["task"]})


def lichess():
    d = pd.read_parquet(f"{HF}/Lichess/chess-puzzles/resolve/main/data/train-00000-of-00003.parquet",
                        columns=["PuzzleId", "FEN", "Moves", "Rating", "RatingDeviation", "NbPlays"])
    d = d[(d.Rating >= 1800) & (d.RatingDeviation <= 80) & (d.NbPlays >= 1000)]
    for r in d.to_dict("records"):
        moves = r["Moves"].split()
        side = "white" if r["FEN"].split()[1] == "b" else "black"  # the side that replies to the first move
        yield dict(question=f"Chess position (FEN): {r['FEN']}\nThe side to move plays {moves[0]} (UCI notation). "
                            f"Find the best reply for {side}.", answer=moves[1], domain="games/chess_puzzle",
                   task="chess", meta={"rating": int(r["Rating"]), "puzzle": r["PuzzleId"]})


# (name, generator, items to draw, per-group cap within the source: BBEH is spread evenly over its sub-tasks)
SOURCES = [
    ("omni_math", omni_math, 120, None),
    ("hmmt_feb_2025", matharena("hmmt_feb_2025"), 30, None),
    ("aime_2025", matharena("aime_2025"), 30, None),
    ("theoremqa", theoremqa, 60, None),
    ("supergpqa_hard", supergpqa, 120, None),
    ("bbeh", bbeh, 115, ("bbeh_task", 5)),
    ("lichess_puzzles", lichess, 80, None),
]

# --extra: more training items from the same sources (Omni-MATH from difficulty 5, as >= 6 is nearly used up). Only
# items whose group falls on the train side are kept, so the held-out part of the first build is unchanged.
EXTRA = [
    ("omni_math", lambda: omni_math(5), 220, None),
    ("theoremqa", theoremqa, 130, None),
    ("supergpqa_hard", supergpqa, 180, None),
    ("bbeh", bbeh, 184, ("bbeh_task", 8)),
    ("lichess_puzzles", lichess, 140, None),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--routerarena", default="data/routerarena")
    ap.add_argument("--out", default="data/items_hard.jsonl")
    ap.add_argument("--heldout", type=float, default=0.30)
    ap.add_argument("--seed", type=int, default=29)
    ap.add_argument("--extra", action="store_true", help="draw EXTRA train-only items, skipping --exclude ids")
    ap.add_argument("--exclude", default="data/items_hard.jsonl")
    a = ap.parse_args()
    skip = {json.loads(l)["id"] for l in open(a.exclude)} if a.extra else set()
    index = RouterArenaIndex(a.routerarena)
    items, report = [], {}
    for name, gen, n, cap in (EXTRA if a.extra else SOURCES):
        rows = list(gen())
        random.Random(f"{a.seed}:{name}").shuffle(rows)
        kept, seen, per, stats = 0, set(), Counter(), Counter()
        for it in rows:
            if kept >= n:
                break
            if cap and per[it["meta"][cap[0]]] >= cap[1]:
                continue
            it["question"], it["context"] = clean(it["question"]), clean(it.get("context", ""))
            iid = item_id(name, it["question"], it["context"])
            if iid in seen or iid in skip:
                stats["duplicate"] += 1
                continue
            seen.add(iid)
            if index.check(it["question"], it["context"])["overlap"]:
                stats["overlap"] += 1
                continue
            it.update(id=iid, source=name)
            it["split"] = "heldout" if held_out(group_key(it), a.heldout) else "train"
            if a.extra and it["split"] == "heldout":
                stats["held-out group"] += 1
                continue
            items.append(it)
            kept += 1
            if cap:
                per[it["meta"][cap[0]]] += 1
        stats.update(kept=kept, rows=len(rows))
        report[name] = dict(stats)
        print(name, dict(stats), flush=True)
    with open(a.out, "w") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    print(len(items), "items;", dict(Counter(it["split"] for it in items)), dict(Counter(it["task"] for it in items)))


if __name__ == "__main__":
    main()
