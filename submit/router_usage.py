"""Record the router's own model calls in RouterArena's router_usage (run after `jev_rows.py usage`):

    python submit/router_usage.py --predictions <ra>/router_inference/predictions/prakani-router.json \
        --tokens data/arena/router_tokens.jsonl --release runs/release-1.0

Every regular row the router routed (any row not answered by a decision model) gets two calls, priced by RouterArena as local
models (model_profiles.yaml, local_pricing.yaml):
  google/embeddinggemma-2: the query embedding (its input tokens, prompt included), used for the cost estimates and
    the ridge's P(correct)
  vllm-sr/d3-mini: one sequence per arm (sum of the sequences' tokens; one output position per arm counted as an
    output token although nothing is generated)
Rows answered by a decision model made no router call. Entries this script wrote before are replaced, others (the
decision models', from jev_rows.py) are kept.
Rewrites the predictions file in place. No API calls.
"""

import argparse
import hashlib
import json

D3_MODEL = {"/models/d3-mini": "vllm-sr/d3-mini"}
EMB = "google/embeddinggemma-2"
DECIDERS = {"typesafe/jev-1.14", "liquid/d1.3-ultra"}  # their rows answer through the Decisions API: no router call


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions", required=True)
    ap.add_argument("--tokens", default="data/arena/router_tokens.jsonl")
    ap.add_argument("--release", default="runs/release-1.0")
    a = ap.parse_args()
    cfg = json.load(open(f"{a.release}/router.json"))
    d3 = [(D3_MODEL[base], "d3-" + base.split("d3-")[1]) for base, _ in cfg["d3"]]
    arms = cfg["arms"]
    tok = {json.loads(l)["key"]: json.loads(l) for l in open(a.tokens)}
    preds = json.load(open(a.predictions))
    ours = {EMB} | {m for m, _ in d3}
    n = 0
    for p in preds:
        if p.get("for_optimality") or p["prediction"] in DECIDERS:
            continue
        t = tok[hashlib.sha1(p["prompt"].encode()).hexdigest()]
        usage = [u for u in (p.get("router_usage") or []) if u["model"] not in ours]
        usage.append({"model": EMB, "input_tokens": t["embeddinggemma-2"], "output_tokens": 0,
                      "purpose": "routing: query embedding (cost and accuracy estimates)"})
        for model, key in d3:
            usage.append({"model": model, "input_tokens": sum(t[key][x] for x in arms), "output_tokens": len(arms),
                          "purpose": f"routing: P(correct) for each of {len(arms)} models"})
        p["router_usage"] = usage
        n += 1
    json.dump(preds, open(a.predictions, "w"), indent=2, ensure_ascii=False)
    print(f"router calls recorded on {n} rows")


if __name__ == "__main__":
    main()
