"""Run pool models on items through OpenRouter, grade each answer, and cache everything (append-only, resumable).

The same caller and settings are used for labelling and for the final RouterArena answers, so the router learns
from answers like the ones it is scored on. Each model is pinned to one provider, without fallbacks (providers
differ in quantisation), with reasoning off and one user message.

Cache: data/pool/<model>.jsonl, one row per item: response, token usage, cost, grade. Rows that failed are retried
on the next run. Spend is reported with RouterArena's prices (what the evaluator charges) and OpenRouter's actual
charge (`usage.cost`); --max-usd stops the run when the actual charge reaches it.
"""

import argparse
import hashlib
import json
import os
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests

from grade import grade
from prompts import render
from resume import write_row

URL = "https://openrouter.ai/api/v1/chat/completions"
# arm name (as priced in RouterArena's model_cost.json; "@high" etc. are reasoning settings) ->
#   OpenRouter model, provider endpoint tag pinned with "only" and no fallbacks (cheapest endpoint), request settings
OFF = {"reasoning": {"enabled": False}}
DS_V4 = ["baidu/fp8", "deepinfra/fp8/flex", "streamlake/fp8", "deepinfra/fp8"]
DS_V41 = ["baidu/fp8", "deepinfra/fp8/flex", "deepinfra/fp8"]
CONCISE = ("Reply with only the final answer, in exactly the format the question asks for. Do not explain or show "
           "your working.")
POOL = {
    # "provider": one endpoint tag, or a list tried cheapest first (OpenRouter falls back only within the list)
    "deepseek/deepseek-v4-flash": {"model": "deepseek/deepseek-v4-flash", "provider": DS_V4, "extra": OFF},
    "deepseek/deepseek-v4.1-flash": {"model": "deepseek/deepseek-v4.1-flash", "provider": DS_V41, "extra": OFF},
    "deepseek/deepseek-v4.1-flash@high": {"model": "deepseek/deepseek-v4.1-flash", "provider": DS_V41,
                                          "extra": {"reasoning": {"effort": "high"}}},
    # reasoning is mandatory on every glm-5.3-flash endpoint
    "z-ai/glm-5.3-flash": {"model": "z-ai/glm-5.3-flash", "provider": "relace/fp4",
                           "extra": {"reasoning": {"enabled": True}}},
    "google/gemma-4-31b-it": {"model": "google/gemma-4-31b-it", "provider": "kt", "extra": OFF},
    "google/gemini-3-flash-preview": {"model": "google/gemini-3-flash-preview", "provider": "google-ai-studio/flex",
                                      "extra": OFF},
    "qwen/qwen3-235b-a22b-2507": {"model": "qwen/qwen3-235b-a22b-2507", "provider": "deepinfra/fp8", "extra": {}},
    # flex endpoint = half list price, same model
    "google/gemini-3.8-flash": {"model": "google/gemini-3.8-flash", "provider": "google-ai-studio/flex",
                                "extra": {"reasoning": {"effort": "minimal"}}},  # reasoning can't be disabled
    # hard-set screening (2026-11-24): cheapest endpoint of each, reasoning off where the model allows it
    # same model and endpoint, with a system prompt asking for the final answer only (fewer output tokens)
    "google/gemini-3.8-flash@low": {"model": "google/gemini-3.8-flash", "provider": "google-ai-studio/flex",
                                    "extra": {"reasoning": {"effort": "low"}}},  # escalation test (2026-12-03)
    "google/gemini-3.8-flash@medium": {"model": "google/gemini-3.8-flash", "provider": "google-ai-studio/flex",
                                       "extra": {"reasoning": {"effort": "medium"}}},  # escalation test (2026-12-03)
    "google/gemini-3.8-flash@concise": {"model": "google/gemini-3.8-flash", "provider": "google-ai-studio/flex",
                                        "extra": {"reasoning": {"effort": "minimal"}}, "system": CONCISE},
    # new on OpenRouter after the pool screen (2026-12-02 smoke screen); reasoning off
    "tencent/hy4-flash": {"model": "tencent/hy4-flash", "provider": "tencent/fp8", "extra": OFF},
    "upstage/solar-pro-4-contributor": {"model": "upstage/solar-pro-4-contributor", "provider": "upstage", "extra": OFF},
    "upstage/solar-mini-4-5": {"model": "upstage/solar-mini-4-5", "provider": "upstage", "extra": OFF},
    "inclusionai/lingsante-3.1-air-vl": {"model": "inclusionai/lingsante-3.1-air-vl", "provider": "deepinfra/fp4", "extra": OFF},
    "inclusionai/ling-3.2-air": {"model": "inclusionai/ling-3.2-air", "provider": "featherless/fp8", "extra": OFF},
    "xiaomi/mimo-v2.6-flash-mopd": {"model": "xiaomi/mimo-v2.6-flash-mopd", "provider": "featherless/fp8", "extra": OFF},
    "stepfun/step-5": {"model": "stepfun/step-5", "provider": "stepfun/fp8", "extra": OFF},
    "amazon/ergo-1.0": {"model": "amazon/ergo-1.0", "provider": "amazon-bedrock/global", "extra": OFF},
    "anthropic/claude-haiku-5.5": {"model": "anthropic/claude-haiku-5.5", "provider": "anthropic", "extra": OFF},
    "openai/gpt-6-luna": {"model": "openai/gpt-6-luna", "provider": "openai/flex", "extra": OFF},
    "openai/gpt-5-nano": {"model": "openai/gpt-5-nano", "provider": "openai/flex",
                          "extra": {"reasoning": {"effort": "minimal"}}},
    "openai/gpt-5.6-luna": {"model": "openai/gpt-5.6-luna", "provider": "openai/flex", "extra": OFF},
    "openai/gpt-oss-120b": {"model": "openai/gpt-oss-120b", "provider": "deepinfra/bf16",
                            "extra": {"reasoning": {"effort": "low"}}},
    "qwen/qwen3.5-flash-02-23": {"model": "qwen/qwen3.5-flash-02-23", "provider": "alibaba", "extra": OFF},
    "google/gemini-3.5-flash-lite": {"model": "google/gemini-3.5-flash-lite", "provider": "google-ai-studio/flex",
                                     "extra": {"reasoning": {"effort": "minimal"}}},
    "openai/gpt-6-luna@low": {"model": "openai/gpt-6-luna", "provider": "openai/flex",
                              "extra": {"reasoning": {"effort": "low"}}},
    "openai/gpt-5.6-luna@low": {"model": "openai/gpt-5.6-luna", "provider": "openai/flex",
                                "extra": {"reasoning": {"effort": "low"}}},
    "google/gemini-4-hydrogen": {"model": "google/gemini-4-hydrogen", "provider": "google-ai-studio/flex",
                                 "extra": {"reasoning": {"effort": "minimal"}}},
    "google/gemini-4-neon": {"model": "google/gemini-4-neon", "provider": "google-ai-studio/flex",
                             "extra": {"reasoning": {"effort": "minimal"}}},  # hard-item smoke (2026-12-04)
    # 1.2 phase 1 (2026-12-10): v4.1-1017 and nemotron-3.5 are new in RouterArena's 2026-12-08 table;
    # ling-3.0-flash was already priced on 2026-11-16. Reasoning off where allowed
    "deepseek/deepseek-v4.1-flash-1017": {"model": "deepseek/deepseek-v4.1-flash-1017",
                                          "provider": ["deepinfra/fp8/flex", "baidu/fp8", "deepinfra/fp8"], "extra": OFF},
    "nvidia/nemotron-3.5-lightning": {"model": "nvidia/nemotron-3.5-lightning", "provider": "deepinfra/bf16", "extra": OFF},
    "inclusionai/ling-3.0-flash": {"model": "inclusionai/ling-3.0-flash", "provider": "antdigital/fp8", "extra": OFF},
    # 1.2 cheap reasoning arms (2026-12-11 smoke); priced at the base model's RouterArena price
    "deepseek/deepseek-v4-flash@high": {"model": "deepseek/deepseek-v4-flash", "provider": DS_V4,
                                        "extra": {"reasoning": {"effort": "high"}}},
    "deepseek/deepseek-v4.1-flash-1017@high": {"model": "deepseek/deepseek-v4.1-flash-1017",
                                               "provider": ["deepinfra/fp8/flex", "baidu/fp8", "deepinfra/fp8"],
                                               "extra": {"reasoning": {"effort": "high"}}},
    "google/gemma-4-31b-it@think": {"model": "google/gemma-4-31b-it", "provider": "kt",
                                    "extra": {"reasoning": {"enabled": True}}},
    # 1.3 phase B1 (2026-12-11): mid-tier models priced in the 2026-12-08 table; cheapest endpoints, reasoning off or
    # lowest where it cannot be disabled
    "google/gemini-3.1-flash-lite": {"model": "google/gemini-3.1-flash-lite", "provider": "google-ai-studio/flex",
                                     "extra": OFF},
    "openai/gpt-5-mini": {"model": "openai/gpt-5-mini", "provider": "azure",
                          "extra": {"reasoning": {"effort": "minimal"}}},
    "deepseek/deepseek-v4-pro": {"model": "deepseek/deepseek-v4-pro",
                                 "provider": ["baidu/fp8", "streamlake/fp8", "deepinfra/fp8"], "extra": OFF},
    "qwen/qwen3-coder-next": {"model": "qwen/qwen3-coder-next", "provider": "parasail/bf16", "extra": {}},
    # frontier smoke (2026-12-12): the strongest models in the 2026-12-08 table, for hard queries only
    "anthropic/claude-sonnet-5.5": {"model": "anthropic/claude-sonnet-5.5", "provider": "anthropic",
                                    "extra": {"reasoning": {"effort": "minimal"}}},  # reasoning is mandatory
    "openai/gpt-6.1-sol": {"model": "openai/gpt-6.1-sol", "provider": "openai",
                           "extra": {"reasoning": {"effort": "minimal"}}},
    # not yet in RouterArena's price table: priced from EXTRA_PRICES (OpenRouter list price, what a PR would add)
    "thinkingmachines/inkling-2-mini": {"model": "thinkingmachines/inkling-2-mini",
                                        "provider": ["primeintellect/flex", "primeintellect/fp4"], "extra": OFF},
    # 2026-12-03 smoke test; reasoning cannot be disabled ("mandatory"), so the base arm uses effort minimal
    "thinkingmachines/inkling-2-small": {"model": "thinkingmachines/inkling-2-small",
                                         "provider": ["primeintellect/flex", "primeintellect/fp4"],
                                         "extra": {"reasoning": {"effort": "minimal"}}},
    "thinkingmachines/inkling-2-small@low": {"model": "thinkingmachines/inkling-2-small",
                                             "provider": ["primeintellect/flex", "primeintellect/fp4"],
                                             "extra": {"reasoning": {"effort": "low"}}},
}

# models missing from RouterArena's model_cost.json, at the OpenRouter list price (USD per million tokens)
EXTRA_PRICES = {
    "tencent/hy4-flash": {"input_token_price_per_million": 0.07, "output_token_price_per_million": 0.281},
    "upstage/solar-pro-4-contributor": {"input_token_price_per_million": 0.09, "output_token_price_per_million": 0.36},
    "upstage/solar-mini-4-5": {"input_token_price_per_million": 0.01, "output_token_price_per_million": 0.04},
    "inclusionai/lingsante-3.1-air-vl": {"input_token_price_per_million": 0.06, "output_token_price_per_million": 0.18},
    "inclusionai/ling-3.2-air": {"input_token_price_per_million": 0.5, "output_token_price_per_million": 1.0},
    "xiaomi/mimo-v2.6-flash-mopd": {"input_token_price_per_million": 0.5, "output_token_price_per_million": 1.0},
    "stepfun/step-5": {"input_token_price_per_million": 1.0, "output_token_price_per_million": 2.7},
    "amazon/ergo-1.0": {"input_token_price_per_million": 1.0, "output_token_price_per_million": 3.0},
    "google/gemini-4-hydrogen": {"input_token_price_per_million": 1.5, "output_token_price_per_million": 7.5},
    "google/gemini-4-neon": {"input_token_price_per_million": 3.0, "output_token_price_per_million": 15.0},
    "thinkingmachines/inkling-2-mini": {"input_token_price_per_million": 0.075, "output_token_price_per_million": 0.3},
    "thinkingmachines/inkling-2-small": {"input_token_price_per_million": 0.15, "output_token_price_per_million": 0.5},
}
# retired upstream: kept in POOL only so their caches stay readable; never called again or used in a submission
RETIRED = {"google/gemini-3-flash-preview"}
MAX_TOKENS = 8192  # RouterArena sets no cap; 4096 cut off 19 of 215 qwen3-235b answers in the pilot
MAX_TOKENS_REASONING = 32768


def cache_path(arm, provider=None, repeat=0):
    """repeat > 0: a separate cache for re-asking the same prompts (measures run-to-run variation)."""
    provider = provider or POOL[arm]["provider"]
    if isinstance(provider, list):
        provider = "cheapest"
    rep = f"__repeat{repeat}" if repeat else ""
    return f"data/pool/{arm.replace('/', '__')}__{provider.replace('/', '-')}{rep}.jsonl"


def prompt_hash(prompt):
    return hashlib.sha1(prompt.encode()).hexdigest()[:12]


def load_done(path, want):
    """ids already answered successfully with the current prompt (want: id -> prompt hash); a torn last line from a
    crash is dropped. A row whose prompt has changed since is run again."""
    done, good = set(), []
    if os.path.exists(path):
        for line in open(path):
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                break
            good.append(line if line.endswith("\n") else line + "\n")
            if row.get("ok") and want.get(row["id"]) == row.get("prompt_sha"):
                done.add(row["id"])
        with open(path, "w") as f:
            f.writelines(good)
    return done


def provider_prefs(p):
    if isinstance(p, list):
        return {"order": p, "only": p, "allow_fallbacks": True}
    return {"only": [p], "allow_fallbacks": False}


def call(arm, prompt, key, retries=4):
    cfg = POOL[arm]
    reasoning = cfg["extra"].get("reasoning", {}).get("enabled", "reasoning" in cfg["extra"])
    messages = ([{"role": "system", "content": cfg["system"]}] if cfg.get("system") else []) + [
        {"role": "user", "content": prompt}]
    body = {"model": cfg["model"], "messages": messages,
            "max_tokens": MAX_TOKENS_REASONING if reasoning else MAX_TOKENS,
            "provider": provider_prefs(cfg["provider"]), "usage": {"include": True},
            **cfg["extra"]}
    err = None
    for attempt in range(retries):
        try:
            t0 = time.time()
            r = requests.post(URL, json=body, headers={"Authorization": f"Bearer {key}"}, timeout=900)
            j = r.json()
            if r.status_code != 200 or "choices" not in j:
                raise RuntimeError(f"HTTP {r.status_code}: {str(j)[:300]}")
            u = j.get("usage", {})
            return {
                "ok": True,
                "response": j["choices"][0]["message"].get("content") or "",
                "finish_reason": j["choices"][0].get("finish_reason"),
                "provider": j.get("provider"),
                "input_tokens": u.get("prompt_tokens", 0),
                "output_tokens": u.get("completion_tokens", 0),  # includes reasoning tokens
                "reasoning_tokens": (u.get("completion_tokens_details") or {}).get("reasoning_tokens", 0),
                "charged_usd": u.get("cost"),
                "latency_s": round(time.time() - t0, 2),
            }
        except Exception as e:  # network errors, rate limits, provider errors
            err = str(e)
            time.sleep(2 ** attempt + random.random())
    return {"ok": False, "error": err}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", default="data/items.jsonl")
    ap.add_argument("--ids", help="file of item ids to run (default: all items)")
    ap.add_argument("--models", nargs="*", required=True, help="arm names from POOL")
    ap.add_argument("--prices", default="/routerarena/model_cost/model_cost.json")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--repeat", type=int, default=0, help="write to a separate repeat cache (noise check)")
    ap.add_argument("--max-usd", type=float, required=True, help="stop when OpenRouter's actual charge reaches this")
    a = ap.parse_args()

    key = os.environ["OPENROUTER_API_KEY"]
    prices = {**EXTRA_PRICES, **json.load(open(a.prices))}
    items = {json.loads(l)["id"]: json.loads(l) for l in open(a.items)}
    ids = [l.strip() for l in open(a.ids)] if a.ids else list(items)
    os.makedirs("data/pool", exist_ok=True)

    spent, lock, stop = [0.0], threading.Lock(), threading.Event()
    for model in a.models:
        if model in RETIRED:
            raise SystemExit(f"{model} is retired")
        path = cache_path(model, repeat=a.repeat)
        done = load_done(path, {i: prompt_hash(render(items[i])) for i in ids})
        todo = [i for i in ids if i not in done]
        p = prices.get(model) or prices[model.split("@")[0]]  # "@low" etc. are settings of the same model
        print(f"{model}: {len(todo)} to run ({len(done)} cached)", flush=True)
        fh = open(path, "a")

        def work(iid):
            if stop.is_set():
                return None
            it = items[iid]
            prompt = render(it)
            res = call(model, prompt, key)
            row = {"id": iid, "model": model, "source": it["source"], "task": it["task"],
                   "prompt_sha": prompt_hash(prompt), **res}
            if res["ok"]:
                row["routerarena_usd"] = (res["input_tokens"] * p["input_token_price_per_million"]
                                          + res["output_tokens"] * p["output_token_price_per_million"]) / 1e6
                row.update(grade(it, res["response"]))
            with lock:
                write_row(fh, row)
                if res.get("ok") and res.get("charged_usd") is None:
                    print("stopped: successful response has no reported charge", flush=True)
                    stop.set()
                spent[0] += res.get("charged_usd") or 0.0
                if spent[0] >= a.max_usd:
                    stop.set()
            return row

        n_ok = n_err = 0
        with ThreadPoolExecutor(a.workers) as ex:
            for f in as_completed([ex.submit(work, i) for i in todo]):
                r = f.result()
                if r is None:
                    continue
                n_ok += r["ok"]
                n_err += not r["ok"]
        fh.close()
        print(f"  ok {n_ok}, failed {n_err}, actual spend so far ${spent[0]:.4f}", flush=True)
        if stop.is_set():
            print(f"stopped: spend reached --max-usd {a.max_usd}")
            break


if __name__ == "__main__":
    main()
