"""Which decision model answers step 1 (lettered multiple choice)? Every model of the decision-model screen
(callers/jev_answer.py --model ...) replaces jev-1.14 inside the released router (emb + d3-mini, 4 arms, router cost
counted as in eval/router_cost_select.py), and so does an agreement rule (jev and the model pick the same option).

Part 1, the decision step alone, on all screened multiple-choice / label items that every model answered: accuracy,
and for confidence thresholds the share of items taken and their accuracy.
Part 2, the whole router: threshold and cost weight chosen on val, held-out reported (all, not hard, hard).

    python eval/decision_select.py --models perplexity/pplx-decider-v1.3:free openai/gpt-6-luna-decisions ...
"""
import argparse
import json

import numpy as np

from baseline import LAMS, embed, fit_predict, route
from frontier import arena_s
from full_cascade import JEV, THRS
from jev_answer import out_path

SIZE_B = {"embeddinggemma-2": 0.74, "d3-mini": 4.54}  # as eval/router_cost_select.py (local_pricing.yaml, 16 bits)


def price(b):
    return 0.0669 * b ** 0.325, 0.2153 * b ** 0.316


ap = argparse.ArgumentParser()
ap.add_argument("--models", nargs="+", required=True)
ap.add_argument("--data", default="data/router_s1h2_4arms.jsonl")
ap.add_argument("--preds", default="runs/router-s1h2-mini/preds.jsonl")
ap.add_argument("--items", default="data/items_all.jsonl")
ap.add_argument("--tokens", default="data/arena/router_tokens.jsonl")
ap.add_argument("--lam", type=float, help="fix the cost weight (default: chosen on val with the threshold)")
a = ap.parse_args()


def load(path):
    return {r["id"]: r for r in map(json.loads, open(path)) if r.get("ok")}


dec = {"jev-1.14": load(JEV)}
for m in a.models:
    dec[m.split("/")[-1]] = load(out_path(m))
items = {json.loads(l)["id"]: json.loads(l) for l in open(a.items)}

# part 1: the decision step alone, on items every model answered
common = sorted(set.intersection(*(set(d) for d in dec.values())))
print(f"part 1: {len(common)} items answered by every model (multiple choice and label)")
print(f"  {'model':34s} {'acc':>6s} {'$/1K':>7s}   share taken / accuracy at confidence >= 0.70, 0.85, 0.95")
for n, d in dec.items():
    conf = np.array([max(d[i]["probabilities"].values()) for i in common])
    sc = np.array([d[i]["score"] for i in common])
    cost = np.mean([d[i]["routerarena_usd"] for i in common]) * 1000
    cols = "  ".join(f"{(conf >= t).mean():5.1%} {sc[conf >= t].mean():.3f}" for t in (0.7, 0.85, 0.95))
    print(f"  {n:34s} {sc.mean():6.3f} {cost:7.4f}   {cols}")

# part 2: inside the router
tok = {json.loads(l)["key"]: json.loads(l) for l in open(a.tokens)}
hard_src = {json.loads(l)["source"] for l in open("data/items_hard.jsonl")}
rows = [json.loads(l) for l in open(a.data)]
arms = list(rows[0]["scores"])
ids = [r["id"] for r in rows]
part = np.array([r["part"] for r in rows])
S = np.array([[r["scores"][x] for x in arms] for r in rows])
C = np.array([[r["costs"][x] for x in arms] for r in rows])
hard = np.array([items[i]["source"] in hard_src for i in ids])
X = embed(None, ids, None, "data/emb/embeddinggemma-2.npz")
tr, va, te = part == "train", part == "val", part == "heldout"
ev = va | te
base_s, cost_hat = fit_predict(X[tr], S[tr], C[tr], X)
p3 = {json.loads(l)["id"]: json.loads(l)["p"] for l in open(a.preds)}
P = np.mean([base_s, np.array([[p3[i][x] if i in p3 else np.nan for x in arms] for i in ids])], axis=0)
pe_in, _ = price(SIZE_B["embeddinggemma-2"])
pd_in, pd_out = price(SIZE_B["d3-mini"])
rc = np.array([(tok[i]["embeddinggemma-2"] * pe_in + sum(tok[i]["d3-mini"][x] * pd_in + pd_out for x in arms)) / 1e6
               if e else 0.0 for i, e in zip(ids, ev)])
mcq = np.array([items[i]["task"] == "mcq" for i in ids])
print(f"\npart 2: whole router (emb + d3-mini), multiple-choice items val {int((mcq & va).sum())}, "
      f"held-out {int((mcq & te).sum())}; t and lam chosen on val")


def step1(n):
    """(has an answer, confidence, score, cost) per router item for decision source n."""
    if "~" in n:  # ensemble: average the two models' option probabilities; both calls paid
        # "a~b": the averaged best option answers; "a~~b": only when it is a's own choice (a answers, b only votes)
        own = "~~" in n
        x, y = (step1(k) for k in n.split("~~" if own else "~"))
        da, db = (dec[k] for k in n.split("~~" if own else "~"))
        conf, sc = np.zeros(len(ids)), np.zeros(len(ids))
        for k, i in enumerate(ids):
            if x[0][k] and y[0][k]:
                pa, pb = da[i]["probabilities"], db[i]["probabilities"]
                avg = {o: (pa.get(o, 0) + pb.get(o, 0)) / 2 for o in set(pa) | set(pb)}
                best = max(avg, key=avg.get)
                ok = not own or best == da[i]["extracted"]
                conf[k], sc[k] = (avg[best] if ok else 0.0), float(best == items[i]["answer"])
        return x[0] & y[0], conf, sc, x[3] + y[3]
    if "+" in n:  # agreement: both pick the same option; confidence = the lower of the two; both calls paid
        x, y = (step1(k) for k in n.split("+"))
        same = np.array([x[0][k] and y[0][k] and dec[n.split("+")[0]][i]["extracted"] ==
                         dec[n.split("+")[1]][i]["extracted"] for k, i in enumerate(ids)])
        return x[0] & y[0], np.where(same, np.minimum(x[1], y[1]), 0.0), x[2], x[3] + y[3]
    d = dec[n]
    has = mcq & np.array([i in d for i in ids])
    g = lambda f, z=0.0: np.array([f(d[i]) if h else z for i, h in zip(ids, has)])
    return has, g(lambda r: max(r["probabilities"].values())), g(lambda r: r["score"]), g(lambda r: r["routerarena_usd"])


def outcome(m, t, lam, src):
    has, conf, js, jc = src
    pick = route(P[m], cost_hat[m], lam)
    j = np.arange(m.sum())
    s, c = S[m][j, pick], C[m][j, pick] + rc[m]
    take = has[m] & (conf[m] >= t)
    return np.where(take, js[m], s).mean(), np.where(take, jc[m], c + jc[m]).mean() * 1000, take.mean()


names = list(dec) + [f"jev-1.14{op}{m.split('/')[-1]}" for op in ("+", "~", "~~") for m in a.models]
for n in names:
    src = step1(n)
    missing = int((mcq & ev & ~src[0]).sum())
    best = max(((arena_s(*outcome(va, t, l, src)[:2]), t, l) for t in THRS if t is not None for l in ([a.lam] if a.lam else LAMS)),
               key=lambda x: x[0])
    s, t, l = best
    cols = []
    for m in (te, te & ~hard, te & hard):
        acc, cost, take = outcome(m, t, l, src)
        cols.append(f"{acc:.3f} {cost:.3f} {arena_s(acc, cost):.2f}")
    take = outcome(te, t, l, src)[2]
    print(f"  [val S {s:.2f}] {n:42s} t {t:.2f} lam {l:.0f}  held-out {cols[0]} (step 1 takes {take:.0%})"
          f"  | not hard {cols[1]} | hard {cols[2]}" + (f"  [{missing} eval MC items unanswered]" if missing else ""))
