"""Turn the router's jev decision cache into RouterArena rows (run after generate_prediction_file.py):

    python submit/jev_rows.py answers --predictions <ra>/router_inference/predictions/prakani-router.json \
        --decisions <ra>/router_inference/cache/prakani_jev_decisions.jsonl --out data/ra_cache
    python submit/jev_rows.py usage   --predictions ... --decisions ...

answers: every prediction row (regular or optimality) that selects jev gets a cache row in RouterArena's format,
  generated_answer "\\boxed{<letter>}" with jev's reported token usage (input priced $0.042/M, output free). A row
  whose query has no lettered options (an optimality row: jev is never chosen for those) is written as failed.
usage: every regular row answered by another model whose query was decided by jev gets jev's call in router_usage
  (purpose "routing: jev unsure"), so its cost is added to the row. Rows answered by jev carry jev's cost in their
  own token_usage, so they get no router_usage (no double count). Rewrites the predictions file in place.

No API calls; reads only the cache the router wrote.
"""

import argparse
import hashlib
import json
import os

JEV = "typesafe/jev-1.14"


def key(q):
    return hashlib.sha1(q.encode()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["answers", "usage"])
    ap.add_argument("--predictions", required=True)
    ap.add_argument("--decisions", required=True)
    ap.add_argument("--out", default="data/ra_cache")
    a = ap.parse_args()
    dec = {}
    for l in open(a.decisions):
        r = json.loads(l)
        if r.get("choice"):
            dec[r["key"]] = r
    preds = json.load(open(a.predictions))

    if a.mode == "answers":
        os.makedirs(a.out, exist_ok=True)
        path = f"{a.out}/{JEV.replace('/', '_')}.jsonl"
        have = set()
        if os.path.exists(path):
            have = {json.loads(l)["global_index"] for l in open(path)}  # one row per query, failed ones included
        n = bad = 0
        with open(path, "a") as fh:
            for p in preds:
                if p["prediction"] != JEV or p["global index"] in have:
                    continue
                d = dec.get(key(p["prompt"]))
                row = {"global_index": p["global index"], "question": p["prompt"], "llm_selected": JEV,
                       "provider": "openrouter:decisions", "finish_reason": "stop"}
                if d:
                    row.update(generated_answer=f"\\boxed{{{d['choice']}}}", success=True, error=None,
                               token_usage={"input_tokens": d["input_tokens"], "output_tokens": d["output_tokens"],
                                            "total_tokens": d["input_tokens"] + d["output_tokens"]},
                               charged_usd=d.get("charged_usd"))
                else:
                    row.update(generated_answer="", success=False, charged_usd=0.0,
                               error="jev answers only queries with lettered options",
                               token_usage={"input_tokens": 0, "output_tokens": 0, "total_tokens": 0})
                    bad += 1
                have.add(p["global index"])
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                n += 1
        print(f"wrote {n} jev rows to {path} ({bad} failed: no lettered options)")
        return

    added = 0
    for p in preds:
        p.pop("router_usage", None)
        if p.get("for_optimality") or p["prediction"] == JEV:
            continue
        d = dec.get(key(p["prompt"]))
        if d:
            p["router_usage"] = [{"model": JEV, "input_tokens": d["input_tokens"], "output_tokens": d["output_tokens"],
                                  "purpose": "routing: jev unsure"}]
            added += 1
    json.dump(preds, open(a.predictions, "w"), indent=2, ensure_ascii=False)
    print(f"router_usage on {added} rows")


if __name__ == "__main__":
    main()
