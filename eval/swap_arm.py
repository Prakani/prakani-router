"""Full-cascade val (and held-out, when labelled) S with one arm's answers replaced by another setting of the same
model, e.g. gemini-3.8 with the concise system prompt. Router predictions are unchanged (they score the model, not the
setting); the arm's predicted cost is scaled by the cost ratio measured on val; t and lam are re-chosen on val.

    python eval/swap_arm.py --preds runs/router-s1h2-mini/preds.jsonl runs/router-s1h2-flash/preds.jsonl
"""
import argparse
import json

import numpy as np

from baseline import LAMS, embed, fit_predict, route
from frontier import arena_s
from full_cascade import JEV, THRS
from pool import EXTRA_PRICES
from pool_report import load

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data/router_s1h2_4arms.jsonl")
ap.add_argument("--preds", nargs="+", required=True)
ap.add_argument("--items", default="data/items_all.jsonl")
ap.add_argument("--arm", default="google/gemini-3.8-flash")
ap.add_argument("--new", default="google/gemini-3.8-flash@concise")
a = ap.parse_args()
items = {json.loads(l)["id"]: json.loads(l) for l in open(a.items)}
hard_src = {json.loads(l)["source"] for l in open("data/items_hard.jsonl")}
jev = {r["id"]: r for r in map(json.loads, open(JEV)) if r.get("ok")}
rows = [json.loads(l) for l in open(a.data)]
arms = list(rows[0]["scores"])
g = arms.index(a.arm)
ids = [r["id"] for r in rows]
part = np.array([r["part"] for r in rows])
S = np.array([[r["scores"][x] for x in arms] for r in rows])
C = np.array([[r["costs"][x] for x in arms] for r in rows])
price = {**EXTRA_PRICES, **json.load(open("/routerarena/model_cost/model_cost.json"))}[a.arm]
new = load(a.new, set(ids), items)
S2, C2 = S.copy(), C.copy()
have = np.array([i in new for i in ids])
for k, i in enumerate(ids):
    if i in new:
        r = new[i]
        S2[k, g] = r["score"]
        C2[k, g] = (r["input_tokens"] * price["input_token_price_per_million"] +
                    r["output_tokens"] * price["output_token_price_per_million"]) / 1e6
va, te = part == "val", part == "heldout"
assert have[va].all(), "val not fully labelled with the new setting"
ratio = C2[va, g].sum() / C[va, g].sum()
print(f"{a.new}: labelled val {have[va].sum()}/{va.sum()}, held-out {have[te].sum()}/{te.sum()}; val cost ratio {ratio:.3f}")
mc = np.array([items[i]["task"] == "mcq" and i in jev for i in ids])
conf = np.array([max(jev[i]["probabilities"].values()) if m else 0.0 for i, m in zip(ids, mc)])
js = np.array([jev[i]["score"] if m else 0.0 for i, m in zip(ids, mc)])
jc = np.array([jev[i]["routerarena_usd"] if m else 0.0 for i, m in zip(ids, mc)])
hard = np.array([items[i]["source"] in hard_src for i in ids])
X = embed(None, ids, None, "data/emb/embeddinggemma-2.npz")
tr = part == "train"
base_s, cost_hat = fit_predict(X[tr], S[tr], C[tr], X)
P = [base_s]
for path in a.preds:
    p = {json.loads(l)["id"]: json.loads(l)["p"] for l in open(path)}
    P.append(np.array([[p[i][x] if i in p else np.nan for x in arms] for i in ids]))
P = np.mean(P, axis=0)


def outcome(Sx, Cx, m, t, pick):
    j = np.arange(m.sum())
    s, c = Sx[m][j, pick], Cx[m][j, pick]
    if t is not None:
        take = mc[m] & (conf[m] >= t)
        s = np.where(take, js[m], s)
        c = np.where(take, jc[m], c + np.where(mc[m], jc[m], 0))
    return s.mean(), c.mean() * 1000


for lab, Sx, Cx, ch in (("current", S, C, cost_hat), ("swapped", S2, C2, cost_hat * np.where(np.arange(len(arms)) == g, ratio, 1.0))):
    best = max(((arena_s(*outcome(Sx, Cx, va, t, route(P[va], ch[va], l))), t, l) for t in THRS for l in LAMS),
               key=lambda x: x[0])
    _, t, l = best
    line = f"{lab:8s} val S {best[0]:.2f} (t {t}, lam {l:.0f})"
    if lab == "current" or have[te].all():
        cols = []
        for m in (te, te & ~hard, te & hard):
            acc, cost = outcome(Sx, Cx, m, t, route(P[m], ch[m], l))
            cols.append(f"{acc:.3f} {cost:.3f} {arena_s(acc, cost):.1f}")
        pick = route(P[te], ch[te], l)
        line += "  held-out " + " | ".join(cols) + "  arms " + " ".join(
            f"{s:.0%}" for s in np.bincount(pick, minlength=len(arms)) / te.sum())
    print(line)
