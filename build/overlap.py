"""Overlap check against RouterArena's prompts: an item overlaps when its text equals a RouterArena text, or when half
or more of its 8-word shingles occur in RouterArena (which also catches shared templates and near copies).

RouterArena's prompts (Question, Context, Options of all three splits) are read only to drop overlapping items;
nothing else of RouterArena is used.
"""

import re

import pandas as pd

N = 8
THRESHOLD = 0.5
SPLITS = ["full", "sub_10", "robustness"]


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", (s or "").lower())).strip()


def shingles(s: str, n: int = N) -> set:
    w = norm(s).split()
    return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}


class RouterArenaIndex:
    def __init__(self, parquet_dir: str):
        texts = []
        for split in SPLITS:
            d = pd.read_parquet(f"{parquet_dir}/{split}.parquet")
            for col in ["Question", "Context"]:
                texts += [t for t in d[col].fillna("") if t]
            texts += [str(o) for opts in d["Options"] for o in (opts if opts is not None else [])]
        self.exact = {norm(t) for t in texts if norm(t)}
        self.shingles = set().union(*(shingles(t) for t in texts))

    def check(self, *parts: str) -> dict:
        """parts: the item's own texts (question, context, answer for translations). Returns why it overlaps, if it does."""
        for p in parts:
            n = norm(p)
            if n and n in self.exact:
                return {"overlap": True, "how": "exact"}
        for p in parts:
            sh = shingles(p)
            if sh:
                frac = len(sh & self.shingles) / len(sh)
                if frac >= THRESHOLD:
                    return {"overlap": True, "how": f"shingles {frac:.2f}"}
        return {"overlap": False}
