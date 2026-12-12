"""1.2 phase 0: Prakani Router 1.1 on our items at RouterArena's 2026-12-08 prices (no API calls).

The 4 arms' costs are recomputed from their labelled token counts with a given model_cost.json (the stored costs
are the 2026-11-16 table, checked exactly), the embedding cost ridges are refitted on train, and the released
router (decision step jev-1.14~~d1.3-ultra, emb + d3-mini, router cost counted) is reported:
  as released (t 0.60, lam 45), at the old prices and at the new;
  with t and lam re-chosen on val at the new prices (held-out reported).
d3-mini's P(correct) does not depend on prices; decision-model and local router prices are unchanged.

    python eval/reprice_check.py --prices data/prices/model_cost_2026-12-08.json
    python eval/reprice_check.py --price-as deepseek/deepseek-v4.1-flash=deepseek/deepseek-v4.1-flash-1017
"""
import json
import sys

ARGS = sys.argv[1:]
import os  # noqa: E402
# ROUTER_DATA_ARGS: extra decision_select arguments, e.g. "--data ... --preds ... --tokens ..." (code-inclusive data)
sys.argv = [sys.argv[0], "--models", "liquid/d1.3-ultra"] + os.environ.get("ROUTER_DATA_ARGS", "").split()
import numpy as np  # noqa: E402

import decision_select as d  # noqa: E402
from baseline import fit_predict  # noqa: E402
from frontier import arena_s  # noqa: E402

POOL = {"deepseek/deepseek-v4-flash": "deepseek__deepseek-v4-flash__cheapest",
        "google/gemma-4-31b-it": "google__gemma-4-31b-it__kt",
        "deepseek/deepseek-v4.1-flash": "deepseek__deepseek-v4.1-flash__cheapest",
        "google/gemini-3.8-flash": "google__gemini-3.8-flash__google-ai-studio-flex"}
prices_path = ARGS[ARGS.index("--prices") + 1] if "--prices" in ARGS else "data/prices/model_cost_2026-12-08.json"
prices = json.load(open(prices_path))
# --price-as ARM=OTHER: bill ARM's labelled tokens at OTHER's price (a cheaper listing of the same model)
for spec in [ARGS[k + 1] for k, x in enumerate(ARGS) if x == "--price-as"]:
    arm, other = spec.split("=")
    prices = {**prices, arm: prices[other]}
    print(f"pricing {arm} at {other}'s price {prices[other]}")


def tokens(f):
    return {r["id"]: r for r in map(json.loads, open(f"data/pool/{f}.jsonl")) if r.get("ok")}


def repriced():
    C = np.zeros_like(d.C)
    for k, arm in enumerate(d.arms):
        p, rows = prices[arm], tokens(POOL[arm])
        C[:, k] = [(rows[i]["input_tokens"] * p["input_token_price_per_million"]
                    + rows[i]["output_tokens"] * p["output_token_price_per_million"]) / 1e6 for i in d.ids]
    return C


src = d.step1("jev-1.14~~d1.3-ultra")
C_old, H_old = d.C, d.cost_hat
C_new = repriced()
_, H_new = fit_predict(d.X[d.tr], d.S[d.tr], C_new[d.tr], d.X)
names = [a.split("/")[-1][:10] for a in d.arms]


def line(label, t, lam, val_s=None):
    acc, cost, take = d.outcome(d.te, t, lam, src)
    ah, ch, _ = d.outcome(d.te & d.hard, t, lam, src)
    from baseline import route
    sh = np.bincount(route(d.P[d.te], d.cost_hat[d.te], lam), minlength=len(d.arms)) / d.te.sum()
    v = f"val S {val_s:.2f} " if val_s is not None else ""
    print(f"  {label:34s} {v}t {t:.2f} lam {lam:6.1f} | held-out acc {acc:.4f} ${cost:.3f}/1K S {arena_s(acc, cost):.2f}"
          f" | hard {ah:.3f} ${ch:.3f} | step 1 {take:.0%} | arms " + " ".join(f"{n} {s:.0%}" for n, s in zip(names, sh)))


def best_on_val():
    return max(((arena_s(*d.outcome(d.va, t, l, src)[:2]), t, l) for t in d.THRS if t is not None for l in d.LAMS),
               key=lambda x: x[0])


print(f"prices: {prices_path}")
print("arm cost per 1K on held-out, old -> new: " + ", ".join(
    f"{n} {C_old[d.te, k].mean() * 1000:.3f} -> {C_new[d.te, k].mean() * 1000:.3f}" for k, n in enumerate(names)))
d.C, d.cost_hat = C_old, H_old
line("1.1 as released, old prices", 0.60, 45.0, arena_s(*d.outcome(d.va, 0.60, 45.0, src)[:2]))
s, t, l = best_on_val()
line("1.1 re-chosen on val, old prices", t, l, s)
d.C, d.cost_hat = C_new, H_new
line("1.1 as released, new prices", 0.60, 45.0, arena_s(*d.outcome(d.va, 0.60, 45.0, src)[:2]))
s, t, l = best_on_val()
line("1.1 re-chosen on val, new prices", t, l, s)
