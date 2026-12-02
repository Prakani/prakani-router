"""Summarise pool runs on a set of items: accuracy and output tokens per model and task, unparsed answers, cost
(RouterArena's prices and the actual charge), the extrapolation to the full item set, and routing headroom
(the score-cost frontier of per-item choice, frontier.py)."""

import argparse
import itertools
import json
from collections import defaultdict

from frontier import best, frontier
from grade import grade
from pool import cache_path, prompt_hash
from prompts import render


def load(run, ids, items):
    """Latest successful row per item with the current prompt, regraded with the current graders.
    run: "arm" (its current provider) or "arm:provider"."""
    arm, _, provider = run.partition(":")
    rows = {}
    for l in open(cache_path(arm, provider or None)):
        r = json.loads(l)
        if r.get("ok") and r["id"] in ids and r.get("prompt_sha") == prompt_hash(render(items[r["id"]])):
            r.update(grade(items[r["id"]], r["response"]))
            if r["score"] is not None:  # None: code not yet run in the sandbox
                rows[r["id"]] = r
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", required=True)
    ap.add_argument("--items", default="data/items.jsonl")
    ap.add_argument("--runs", nargs="+", required=True, help='"arm" or "arm:provider", e.g. google/gemma-4-31b-it:Novita')
    ap.add_argument("--subsets", action="store_true", help="best frontier S for every pool subset of size 1-4")
    a = ap.parse_args()
    POOL = a.runs
    ids = {l.strip() for l in open(a.ids) if l.strip()}
    items = {json.loads(l)["id"]: json.loads(l) for l in open(a.items)}
    n_task_all = defaultdict(int)
    for it in items.values():
        n_task_all[it["task"]] += 1
    runs = {m: load(m, ids, items) for m in POOL}
    common = set.intersection(*(set(r) for r in runs.values()))
    print(f"items answered by all models: {len(common)} of {len(ids)}\n")

    tasks = sorted({runs[POOL[0]][i]["task"] for i in common})
    print("accuracy by task (n)            " + "  ".join(f"{m.split('/')[1].replace('-it','').replace('preview','')[:16]:>16s}" for m in POOL))
    for t in tasks:
        sel = [i for i in common if runs[POOL[0]][i]["task"] == t]
        print(f"  {t:10s} n={len(sel):4d}            " + "  ".join(
            f"{sum(runs[m][i]['score'] for i in sel) / len(sel):16.3f}" for m in POOL))
    print("  all                            " + "  ".join(
        f"{sum(runs[m][i]['score'] for i in common) / len(common):16.3f}" for m in POOL))

    print("\nunparsed answers (extracted is None, translation excluded)")
    for m in POOL:
        rs = [runs[m][i] for i in common if runs[m][i]["task"] != "translate"]
        bad = [r for r in rs if r.get("extracted") is None]
        cut = sum(r.get("finish_reason") == "length" for r in runs[m].values())
        print(f"  {m:32s} {len(bad):3d} of {len(rs)}   truncated at max_tokens: {cut}")

    print("\noutput tokens per item by task, and extrapolated cost for the full item set at RouterArena prices")
    total_ra = total_actual = 0.0
    for m in POOL:
        out_by_task, cost_ra_task, cost_act_task, n_t = (defaultdict(float) for _ in range(4))
        for i in common:
            r = runs[m][i]
            out_by_task[r["task"]] += r["output_tokens"]
            cost_ra_task[r["task"]] += r["routerarena_usd"]
            cost_act_task[r["task"]] += r.get("charged_usd") or 0.0
            n_t[r["task"]] += 1
        ra = sum(cost_ra_task[t] / n_t[t] * n_task_all[t] for t in n_t)
        act = sum(cost_act_task[t] / n_t[t] * n_task_all[t] for t in n_t)
        total_ra += ra
        total_actual += act
        print(f"  {m:32s} " + " ".join(f"{t}={out_by_task[t] / n_t[t]:.0f}" for t in sorted(n_t))
              + f"   full set: RouterArena ${ra:.2f}, actual ${act:.2f}")
    print(f"  pool total: RouterArena prices ${total_ra:.2f}, actual charge ${total_actual:.2f}")

    print("\nsingle arms (cost per 1K queries at RouterArena prices)")
    for m in POOL:
        acc = sum(runs[m][i]["score"] for i in common) / len(common)
        cost = sum(runs[m][i]["routerarena_usd"] for i in common) / len(common) * 1000
        print(f"  only {m:32s} acc {acc:.3f}  ${cost:.3f}")
    ids_c = sorted(common)
    sc = [[runs[m][i]["score"] for m in POOL] for i in ids_c]
    co = [[runs[m][i]["routerarena_usd"] for m in POOL] for i in ids_c]
    print("\nscore-cost frontier of per-item choice (actual per-item scores and costs; optimistic reference)")
    hull = frontier(sc, co)
    seen = set()
    for lam, acc, cost, s in hull:
        if (round(acc, 4), round(cost, 4)) in seen:
            continue
        seen.add((round(acc, 4), round(cost, 4)))
        if len(seen) % 3 == 1 or (lam, acc, cost, s) == max(hull, key=lambda r: r[3]):
            print(f"  lam {lam:10.0f}  score {acc:.3f}  ${cost:.3f}  S {s:.1f}")
    lam, acc, cost, s = max(hull, key=lambda r: r[3])
    print(f"  best S on the frontier: {s:.1f} (score {acc:.3f}, ${cost:.3f}, lam {lam:.0f})")
    if a.subsets:
        print("\nbest frontier S by pool subset (sizes 1-4)")
        res = []
        for r in range(1, min(4, len(POOL)) + 1):
            for sub in itertools.combinations(range(len(POOL)), r):
                lam, acc, cost, s = best([[row[j] for j in sub] for row in sc], [[row[j] for j in sub] for row in co])
                res.append((s, acc, cost, "+".join(POOL[j].split("/")[1] for j in sub)))
        for s, acc, cost, name in sorted(res, reverse=True)[:15]:
            print(f"  S {s:5.1f}  score {acc:.3f}  ${cost:.3f}  {name}")

if __name__ == "__main__":
    main()
