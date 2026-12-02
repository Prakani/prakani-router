"""Choose the router mix with the router's own cost counted (RouterArena's local-model price rule), on val.

Candidates: the embedding ridge alone or with d3-mini and/or d3-flash (mean of P(correct)), over all four arms or
without v4-flash (one d3 sequence fewer per model). The embedding model runs on every routed query (it gives the cost
estimate); a d3 model runs one sequence per arm. Router calls are paid only when jev does not answer. t and lam are
chosen on val per candidate; held-out is reported for all.

    python eval/router_cost_select.py --preds mini=runs/router-s1h2-mini/preds.jsonl flash=runs/router-s1h2-flash/preds.jsonl
"""
import argparse
import itertools
import json

import numpy as np

from baseline import LAMS, embed, fit_predict, route
from frontier import arena_s
from full_cascade import JEV, THRS

# USD per 1M tokens: local_pricing.yaml size curve at 16 bits, listed parameter counts
SIZE_B = {"embeddinggemma-2": 0.74, "d3-mini": 4.54, "d3-flash": 8.39}


def price(b):
    return 0.0669 * b ** 0.325, 0.2153 * b ** 0.316


ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data/router_s1h2_4arms.jsonl")
ap.add_argument("--preds", nargs="+", required=True, help="name=preds.jsonl, name the d3 model (d3-mini -> mini)")
ap.add_argument("--items", default="data/items_all.jsonl")
ap.add_argument("--tokens", default="data/arena/router_tokens.jsonl")
a = ap.parse_args()
items = {json.loads(l)["id"]: json.loads(l) for l in open(a.items)}
hard_src = {json.loads(l)["source"] for l in open("data/items_hard.jsonl")}
jev = {r["id"]: r for r in map(json.loads, open(JEV)) if r.get("ok")}
tok = {json.loads(l)["key"]: json.loads(l) for l in open(a.tokens)}
rows = [json.loads(l) for l in open(a.data)]
arms = list(rows[0]["scores"])
ids = [r["id"] for r in rows]
part = np.array([r["part"] for r in rows])
S = np.array([[r["scores"][x] for x in arms] for r in rows])
C = np.array([[r["costs"][x] for x in arms] for r in rows])
mc = np.array([items[i]["task"] == "mcq" and i in jev for i in ids])
conf = np.array([max(jev[i]["probabilities"].values()) if m else 0.0 for i, m in zip(ids, mc)])
js = np.array([jev[i]["score"] if m else 0.0 for i, m in zip(ids, mc)])
jc = np.array([jev[i]["routerarena_usd"] if m else 0.0 for i, m in zip(ids, mc)])
hard = np.array([items[i]["source"] in hard_src for i in ids])
X = embed(None, ids, None, "data/emb/embeddinggemma-2.npz")
tr, va, te = part == "train", part == "val", part == "heldout"
base_s, cost_hat = fit_predict(X[tr], S[tr], C[tr], X)
preds = {}
for spec in a.preds:
    n, path = spec.split("=")
    p = {json.loads(l)["id"]: json.loads(l)["p"] for l in open(path)}
    preds[n] = np.array([[p[i][x] if i in p else np.nan for x in arms] for i in ids])
ev = va | te
pe_in, _ = price(SIZE_B["embeddinggemma-2"])
emb_cost = np.array([tok[i]["embeddinggemma-2"] * pe_in / 1e6 if e else 0.0 for i, e in zip(ids, ev)])


def d3_cost(model, use):
    pin, pout = price(SIZE_B["d3-" + model.split("-")[0]])
    key = "d3-" + model.split("-")[0]
    return np.array([sum(tok[i][key][arms[k]] * pin + pout for k in use) / 1e6 if e else 0.0
                     for i, e in zip(ids, ev)])


def outcome(m, t, pick, rc):
    j = np.arange(m.sum())
    s, c = S[m][j, pick], C[m][j, pick] + rc[m]
    if t is not None:
        take = mc[m] & (conf[m] >= t)
        s = np.where(take, js[m], s)
        c = np.where(take, jc[m], c + np.where(mc[m], jc[m], 0))
    return s.mean(), c.mean() * 1000


print(f"router prices $/M in: " + ", ".join(f"{k} {price(v)[0]:.3f}" for k, v in SIZE_B.items()))
res = []
for use_name, use in (("4 arms", list(range(len(arms)))), ("no v4-flash", [k for k, x in enumerate(arms) if "v4-flash" not in x])):
    for r in range(0, len(preds) + 1):
        for combo in itertools.combinations(preds, r):
            P = np.mean([base_s] + [preds[n] for n in combo], axis=0)[:, use]
            ch = cost_hat[:, use]
            rc = emb_cost + sum((d3_cost(n, use) for n in combo), np.zeros(len(ids)))
            Su, Cu = S, C
            idx = np.array(use)

            def pick_fn(m, lam):
                return idx[route(P[m], ch[m], lam)]

            best = max(((arena_s(*outcome(va, t, pick_fn(va, l), rc)), t, l) for t in THRS for l in LAMS),
                       key=lambda x: x[0])
            s, t, l = best
            cols = []
            for m in (te, te & ~hard, te & hard):
                acc, cost = outcome(m, t, pick_fn(m, l), rc)
                cols.append(f"{acc:.3f} {cost:.3f} {arena_s(acc, cost):.1f}")
            routed = te & ~(mc & (conf >= (t if t is not None else 2)))
            name = "+".join(["emb"] + list(combo)) + f" ({use_name})"
            print(f"  [val S {s:.2f}] {name:38s} t {t} lam {l:.0f}  held-out {' | '.join(cols)}  "
                  f"router $/1K per routed held-out query {rc[routed].mean() * 1000:.3f}")
            res.append((s, name))
print("best on val:", max(res))
