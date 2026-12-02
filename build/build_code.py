"""Code items from LiveCodeBench (livecodebench/code_generation_lite, all releases), appended to data/items.jsonl.

    python build/build_code.py --lcb data/raw/lcb --max-tests 30

An item is {id, source: "lcb", domain: "code", task: "code", question, context: "", starter_code, kind, func_name}:
kind "stdin" (a program reading stdin) or "functional" (a LeetCode-style method, called with JSON arguments). Tests go
to data/code_tests/<id>.json.gz (public tests first, then private ones up to --max-tests); callers/run_code.py runs them
in the sandbox service.

Problems that overlap a RouterArena prompt are dropped (overlap.py), as for every other source; RouterArena's own
LiveCodeBench queries are never used. Private tests are stored by LiveCodeBench as base64(zlib(pickle(json))); they
are unpickled with an unpickler that refuses every class, so only plain strings can come out.
"""

import argparse
import base64
import glob
import gzip
import io
import json
import os
import pickle
import random
import zlib
from collections import Counter

from build_items import group_key, held_out, item_id
from overlap import RouterArenaIndex


class _PlainOnly(pickle.Unpickler):
    def find_class(self, module, name):
        raise pickle.UnpicklingError(f"refusing {module}.{name}")


def private_tests(s):
    try:
        raw = json.loads(s)
    except (json.JSONDecodeError, TypeError):
        raw = _PlainOnly(io.BytesIO(zlib.decompress(base64.b64decode(s.encode())))).load()
        raw = json.loads(raw)
    return raw


def convert(r, max_tests):
    public = json.loads(r["public_test_cases"])
    try:
        private = private_tests(r["private_test_cases"])
    except Exception:
        private = []
    tests = (public + private)[:max_tests]
    if not tests:
        return None, None
    kinds = {t["testtype"] for t in tests}
    if len(kinds) != 1:
        return None, None
    kind = kinds.pop()
    meta = json.loads(r.get("metadata") or "{}")
    if kind == "functional" and not meta.get("func_name"):
        return None, None
    it = dict(question=r["question_content"].strip(), context="", starter_code=r.get("starter_code") or "",
              kind=kind, func_name=meta.get("func_name"), domain="code", task="code",
              platform=r["platform"], difficulty=r["difficulty"], contest_date=r["contest_date"])
    return it, [{"input": t["input"], "output": t["output"]} for t in tests]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lcb", default="data/raw/lcb")
    ap.add_argument("--routerarena", default="data/routerarena")
    ap.add_argument("--items", default="data/items.jsonl")
    ap.add_argument("--tests-dir", default="data/code_tests")
    ap.add_argument("--max-tests", type=int, default=30)
    ap.add_argument("--max-test-mb", type=float, default=20.0, help="drop problems whose kept tests exceed this")
    ap.add_argument("--heldout", type=float, default=0.15)
    a = ap.parse_args()

    index = RouterArenaIndex(a.routerarena)
    existing = {json.loads(l)["id"] for l in open(a.items)}
    os.makedirs(a.tests_dir, exist_ok=True)
    stats, new, dropped = Counter(), [], []
    for path in sorted(glob.glob(f"{a.lcb}/test*.jsonl")):
        for line in open(path):
            r = json.loads(line)
            stats["rows"] += 1
            it, tests = convert(r, a.max_tests)
            if it is None:
                stats["unusable"] += 1
                continue
            iid = item_id("lcb", it["question"], "")
            if iid in existing:
                stats["duplicate"] += 1
                continue
            ov = index.check(it["question"])
            if ov["overlap"]:
                stats["overlap"] += 1
                dropped.append({"id": iid, "source": "lcb", "how": ov["how"], "question": it["question"][:300]})
                continue
            blob = json.dumps(tests).encode()
            if len(blob) > a.max_test_mb * 1e6:
                stats["tests too large"] += 1
                continue
            with gzip.open(f"{a.tests_dir}/{iid.replace(':', '_')}.json.gz", "wb") as f:
                f.write(blob)
            it.update(id=iid, source="lcb")
            it["split"] = "heldout" if held_out(group_key(it), a.heldout) else "train"
            existing.add(iid)
            new.append(it)
            stats[f"kept {it['kind']}"] += 1
    with open(a.items, "a") as f:
        for it in new:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    with open(a.items.replace("items.jsonl", "overlap_dropped_code.jsonl"), "w") as f:
        for d in dropped:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    print(dict(stats))
    print(f"appended {len(new)} code items ({sum(i['split'] == 'heldout' for i in new)} held-out) to {a.items}")
    print("by platform/difficulty:", dict(Counter((i["platform"], i["difficulty"]) for i in new)))


if __name__ == "__main__":
    main()
