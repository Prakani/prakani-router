"""Phase D: data/router_s1h2_6arms.jsonl = data/router_s1h2_4arms.jsonl with gemini-3.1-flash-lite and
deepseek-v4-pro added, every arm's cost recomputed from its labelled tokens at RouterArena's 2026-12-08 prices."""
import json
import sys

sys.path[:0] = ["callers", "build", "lib"]
from pool import cache_path  # noqa: E402

PRICES = json.load(open("data/prices/model_cost_2026-12-08.json"))
FILES = {"deepseek/deepseek-v4-flash": "data/pool/deepseek__deepseek-v4-flash__cheapest.jsonl",
         "google/gemma-4-31b-it": "data/pool/google__gemma-4-31b-it__kt.jsonl",
         "deepseek/deepseek-v4.1-flash": "data/pool/deepseek__deepseek-v4.1-flash__cheapest.jsonl",
         "google/gemini-3.8-flash": "data/pool/google__gemini-3.8-flash__google-ai-studio-flex.jsonl",
         "google/gemini-3.1-flash-lite": cache_path("google/gemini-3.1-flash-lite"),
         "deepseek/deepseek-v4-pro": cache_path("deepseek/deepseek-v4-pro")}
pool = {a: {r["id"]: r for r in map(json.loads, open(f)) if r.get("ok")} for a, f in FILES.items()}
n = 0
with open("data/router_s1h2_6arms.jsonl", "w") as out:
    for line in open("data/router_s1h2_4arms.jsonl"):
        row = json.loads(line)
        for a in FILES:
            r, p = pool[a][row["id"]], PRICES[a]
            if a not in row["scores"]:
                row["scores"][a] = r["score"]
            row["costs"][a] = (r["input_tokens"] * p["input_token_price_per_million"]
                               + r["output_tokens"] * p["output_token_price_per_million"]) / 1e6
        out.write(json.dumps(row) + "\n")
        n += 1
print(f"wrote {n} rows, arms {list(FILES)}")
