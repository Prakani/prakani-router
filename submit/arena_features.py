"""pplx-decider-v1.3 question features for every query of a RouterArena split (1.3's step-2 router input).

    python submit/arena_features.py --split full --max-usd 0.2

The state is the query exactly as RouterArena passes it (prompt_formatted, or prompt), keyed by its SHA-1, as for
the embedding. Rows: data/arena/pplx_features.jsonl (all splits, resumable). Only the router's outputs are stored.
"""
import argparse
import hashlib
import json

from decider_features import run_states

OUT = "data/arena/pplx_features.jsonl"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, choices=["sub_10", "full", "robustness"])
    ap.add_argument("--routerarena", default="/routerarena")
    ap.add_argument("--model", default="perplexity/pplx-decider-v1.3:free")
    ap.add_argument("--max-usd", type=float, required=True)
    a = ap.parse_args()
    path = {"sub_10": "router_data_10.json", "full": "router_data.json", "robustness": "router_robustness.json"}
    data = json.load(open(f"{a.routerarena}/dataset/{path[a.split]}"))
    queries = sorted({e.get("prompt_formatted") or e.get("prompt") for e in data if e.get("global index")})
    run_states([(hashlib.sha1(q.encode()).hexdigest(), q) for q in queries], OUT, a.model, max_usd=a.max_usd)


if __name__ == "__main__":
    main()
