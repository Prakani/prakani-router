"""Turn the router's decision-model caches into RouterArena rows (run after generate_prediction_file.py):

    python submit/jev_rows.py answers --predictions <ra>/router_inference/predictions/prakani-router.json \
        --decisions typesafe/jev-1.14=<ra>/router_inference/cache/prakani_jev_decisions.jsonl \
                    liquid/d1.3-ultra=<ra>/router_inference/cache/prakani_d13_decisions.jsonl --out <ra>/cached_results
    python submit/jev_rows.py usage   --predictions ... --decisions ...

answers: every prediction row (regular or optimality) that selects a decision model gets a cache row in RouterArena's
  format, generated_answer "\\boxed{<letter>}" (that model's own choice) with its reported token usage (RouterArena
  prices input only; output is free). A row whose query has no lettered options (an optimality row: decision models
  are never chosen for those) is written as failed.
usage: every regular row gets, in router_usage, the call of every decision model that decided its query except the
  row's own answering model (that one's cost is in the row's token_usage, so it is not counted twice): on a row
  answered by jev, d1.3-ultra's call; on a row answered by another model, both calls ("not confident").
  Rewrites the predictions file in place; entries this script wrote before are replaced, others are kept.

No API calls; reads only the caches the router wrote.
"""

import argparse
import hashlib
import json
import os

PURPOSE = "routing: decision models"


def key(q):
    return hashlib.sha1(q.encode()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["answers", "usage"])
    ap.add_argument("--predictions", required=True)
    ap.add_argument("--decisions", nargs="+", required=True, help="model=cache.jsonl, in the router's order")
    ap.add_argument("--out", default="data/ra_cache")
    a = ap.parse_args()
    dec = {}
    for spec in a.decisions:
        model, path = spec.split("=", 1)
        dec[model] = {}
        for l in open(path):
            r = json.loads(l)
            if r.get("choice"):
                dec[model][r["key"]] = r
    preds = json.load(open(a.predictions))

    if a.mode == "answers":
        os.makedirs(a.out, exist_ok=True)
        for model, cache in dec.items():
            path = f"{a.out}/{model.replace('/', '_')}.jsonl"
            have = set()
            if os.path.exists(path):
                # queries already answered; a failed row (e.g. an earlier version's optimality row for a query that
                # had no options then) does not block a real answer now
                have = {r["global_index"] for r in map(json.loads, open(path)) if r.get("success")}
            n = bad = 0
            with open(path, "a") as fh:
                for p in preds:
                    if p["prediction"] != model or p["global index"] in have:
                        continue
                    d = cache.get(key(p["prompt"]))
                    row = {"global_index": p["global index"], "question": p["prompt"], "llm_selected": model,
                           "provider": "openrouter:decisions", "finish_reason": "stop"}
                    if d:
                        row.update(generated_answer=f"\\boxed{{{d['choice']}}}", success=True, error=None,
                                   token_usage={"input_tokens": d["input_tokens"], "output_tokens": d["output_tokens"],
                                                "total_tokens": d["input_tokens"] + d["output_tokens"]},
                                   charged_usd=d.get("charged_usd"))
                    else:
                        row.update(generated_answer="", success=False, charged_usd=0.0,
                                   error="decision models answer only queries with lettered options",
                                   token_usage={"input_tokens": 0, "output_tokens": 0, "total_tokens": 0})
                        bad += 1
                    have.add(p["global index"])
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                    n += 1
            print(f"{model}: wrote {n} rows to {path} ({bad} failed: no lettered options)")
        return

    added = 0
    for p in preds:
        usage = [u for u in (p.get("router_usage") or []) if u["model"] not in dec]
        if not p.get("for_optimality"):
            k = key(p["prompt"])
            calls = [{"model": m, "input_tokens": c[k]["input_tokens"], "output_tokens": c[k]["output_tokens"],
                      "purpose": PURPOSE + (" (other model answered)" if p["prediction"] in dec else
                                            " (not confident)")}
                     for m, c in dec.items() if k in c and m != p["prediction"]]
            added += bool(calls)
            usage = calls + usage
        if usage:
            p["router_usage"] = usage
        else:
            p.pop("router_usage", None)
    json.dump(preds, open(a.predictions, "w"), indent=2, ensure_ascii=False)
    print(f"decision-model calls in router_usage on {added} rows")


if __name__ == "__main__":
    main()
