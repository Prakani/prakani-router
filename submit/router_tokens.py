"""Input tokens of every router call, for router_usage and for counting router cost when choosing the router.

    python submit/router_tokens.py --out data/arena/router_tokens.jsonl

For each text (our val and held-out items as the router saw them in evaluation, and every RouterArena query as
routed): the embedding model's input tokens (its "Classification" prompt included, cut at 1024 as in use), and for each
d3 model the token count of each arm's sequence (d3 scores one sequence per arm; there is no generated token). Keys:
our item id, or the RouterArena query's SHA-1.
"""

import argparse
import hashlib
import json
import os
import sys

from baseline import query_text
from train_router import arm_questions

ROUTER_DATA = "data/router_s1h2_4arms.jsonl"
D3 = {"d3-mini": "/models/d3-mini", "d3-flash": "/models/d3-flash"}
RA = {"full": "router_data.json", "robustness": "router_robustness.json"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--items", default="data/items_all.jsonl")
    ap.add_argument("--routerarena", default="/routerarena")
    ap.add_argument("--max-tokens", type=int, default=1536)
    ap.add_argument("--data", default=ROUTER_DATA)
    ap.add_argument("--d3", nargs="+", default=list(D3), help="which d3 models to count")
    ap.add_argument("--task", help="only our items of this task (e.g. code), and no RouterArena queries")
    a = ap.parse_args()
    items = {json.loads(l)["id"]: json.loads(l) for l in open(a.items)}
    rows = [json.loads(l) for l in open(a.data)]
    arms = list(rows[0]["scores"])
    texts = {r["id"]: query_text(items[r["id"]]) for r in rows
             if r["part"] in ("val", "heldout") and (a.task is None or r["task"] == a.task)}
    for split, f in ({} if a.task else RA).items():
        for e in json.load(open(f"{a.routerarena}/dataset/{f}")):
            q = e.get("prompt_formatted") or e.get("prompt")
            if q:
                texts[hashlib.sha1(q.encode()).hexdigest()] = q
    keys = list(texts)
    out = {k: {"key": k} for k in keys}

    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer("/models/embeddinggemma-2", device="cpu")
    prefix = m.prompts["Classification"]
    tok = m.tokenizer
    for k in keys:
        out[k]["embeddinggemma-2"] = min(1024, len(tok(prefix + texts[k])["input_ids"]))
    del m

    os.environ["D3_FAST"] = "0"
    qs = arm_questions(arms)
    for name, base in ((n, D3[n]) for n in a.d3):
        for mod in [x for x in sys.modules if x.startswith(("d3_", "modeling_d3", "pipeline_d3"))]:
            del sys.modules[mod]
        sys.path[:] = [p for p in sys.path if not p.startswith("/models/d3-")]
        sys.path.insert(0, base)
        from d3_runtime import D3 as D3cls
        d3 = D3cls.from_pretrained(base, device="cuda:0", verify="fast")
        for k in keys:
            text = texts[k]
            ids = d3.tokenizer(text, add_special_tokens=False)["input_ids"]
            if len(ids) > a.max_tokens:
                text = d3.tokenizer.decode(ids[:a.max_tokens])
            prep = d3.prepare(text, qs)
            out[k][name] = {arm: len(prep.sequences[f"m{i}"]) for i, arm in enumerate(arms)}
        del d3
        print(name, "done", flush=True)
    with open(a.out, "w") as f:
        for k in keys:
            f.write(json.dumps(out[k]) + "\n")
    print(len(keys), "texts")


if __name__ == "__main__":
    main()
