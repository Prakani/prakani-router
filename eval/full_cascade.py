"""The whole router as it would run, simulated on our items: lettered multiple choice goes to jev first; jev answers
when its top probability is >= t, otherwise (and for every other item) a router picks the arm.

    python eval/full_cascade.py --data data/router_s1h_4arms.jsonl --preds runs/router-s1h-4arms/preds.jsonl

Only mcq items have lettered options (label items carry no option list, so the RouterArena router sends them to the
router like open items). An mcq item that escalates pays jev's call plus the arm's answer. Policies:
  fixed:  the submitted rule (gemma when jev is unsure, v4.1 for the rest) and simple variants
  d3 / embedding baseline: the arm with the best predicted score minus lam * predicted cost
t and lam are chosen jointly on val (S); held-out is reported overall and per item set (first set / hard set).
"""

import argparse
import json

import numpy as np

from baseline import LAMS, embed, fit_predict, route
from frontier import arena_s

JEV = "data/pool/typesafe__jev-1.14__decisions.jsonl"
THRS = [None] + [round(x, 2) for x in np.arange(0.5, 0.96, 0.05)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--preds", nargs="*", default=[])
    ap.add_argument("--items", default="data/items_all.jsonl")
    ap.add_argument("--emb-cache", default="data/emb/embeddinggemma-2.npz")
    a = ap.parse_args()
    items = {json.loads(l)["id"]: json.loads(l) for l in open(a.items)}
    hard_src = {json.loads(l)["source"] for l in open("data/items_hard.jsonl")}
    jev = {r["id"]: r for r in map(json.loads, open(JEV)) if r.get("ok")}
    rows = [json.loads(l) for l in open(a.data)]
    arms = list(rows[0]["scores"])
    names = [x.split("/")[-1] for x in arms]
    ids = [r["id"] for r in rows]
    part = np.array([r["part"] for r in rows])
    S = np.array([[r["scores"][x] for x in arms] for r in rows])
    C = np.array([[r["costs"][x] for x in arms] for r in rows])
    mc = np.array([items[i]["task"] == "mcq" and i in jev for i in ids])
    print(f"mcq items without a jev answer (treated as non-mcq): "
          f"{sum(items[i]['task'] == 'mcq' and i not in jev for i in ids)}")
    conf = np.array([max(jev[i]["probabilities"].values()) if m else 0.0 for i, m in zip(ids, mc)])
    js = np.array([jev[i]["score"] if m else 0.0 for i, m in zip(ids, mc)])
    jc = np.array([jev[i]["routerarena_usd"] if m else 0.0 for i, m in zip(ids, mc)])
    hard = np.array([items[i]["source"] in hard_src for i in ids])

    X = embed(None, ids, None, a.emb_cache)
    tr, va, te = part == "train", part == "val", part == "heldout"
    base_s, cost_hat = fit_predict(X[tr], S[tr], C[tr], X)
    routers = {"embedding baseline": base_s}
    for path in a.preds:
        p = {json.loads(l)["id"]: json.loads(l)["p"] for l in open(path)}
        routers[f"d3 {path.split('/')[-2]}"] = np.array([[p[i][x] if i in p else np.nan for x in arms] for i in ids])  # train rows are not predicted

    def outcome(mask, t, pick):
        """accuracy, $/1K on mask for jev threshold t (None: no jev) and arm pick (array over mask)."""
        j = np.arange(mask.sum())
        s, c = S[mask][j, pick], C[mask][j, pick]
        if t is not None:
            m, take = mc[mask], mc[mask] & (conf[mask] >= t)
            s = np.where(take, js[mask], s)
            c = np.where(take, jc[mask], c + np.where(m, jc[mask], 0))
        return s.mean(), c.mean() * 1000

    def report(name, t, pick_fn, extra=""):
        out = []
        for lab, m in (("all", te), ("first set", te & ~hard), ("hard set", te & hard)):
            acc, cost = outcome(m, t, pick_fn(m))
            out.append(f"{acc:.3f} {cost:6.3f} {arena_s(acc, cost):5.1f}")
        print(f"  {name:44s} " + " | ".join(out) + f"  {extra}")

    k = {n: i for i, n in enumerate(names)}
    print(f"held-out: {te.sum()} items ({(te & ~hard).sum()} first set, {(te & hard).sum()} hard); "
          f"columns acc $/1K S for all | first set | hard set")
    for arm in names:
        report(f"only {arm}", None, lambda m, a=arm: np.full(m.sum(), k[a]))

    def fixed(fb, op):
        return lambda m: np.where(mc[m], k[fb], k[op])

    for fb, op in [("gemma-4-31b-it", "deepseek-v4.1-flash"), ("gemini-3.8-flash", "deepseek-v4.1-flash"),
                   ("gemma-4-31b-it", "gemini-3.8-flash"), ("gemini-3.8-flash", "gemini-3.8-flash")]:
        for t in (0.70,):
            report(f"jev>={t} else {fb[:10]}, open {op[:12]}", t, fixed(fb, op))
    if len(routers) > 1:  # mean of every router's predicted scores (an ensemble), chosen like the others
        routers["mean of routers"] = np.mean(list(routers.values()), axis=0)
    for fb, op in [("gemma-4-31b-it", "deepseek-v4.1-flash"), ("gemini-3.8-flash", "deepseek-v4.1-flash"),
                   ("gemma-4-31b-it", "gemini-3.8-flash"), ("gemini-3.8-flash", "gemini-3.8-flash")]:
        acc, cost = outcome(va, 0.70, fixed(fb, op)(va))
        print(f"  [val S {arena_s(acc, cost):.2f}] jev>=0.7 else {fb[:10]}, open {op[:12]}")
    for name, P in routers.items():
        best = None
        for t in THRS:
            for lam in LAMS:
                acc, cost = outcome(va, t, route(P[va], cost_hat[va], lam))
                s = arena_s(acc, cost)
                if best is None or s > best[0]:
                    best = (s, t, lam)
        _, t, lam = best
        pick = lambda m, P=P, lam=lam: route(P[m], cost_hat[m], lam)
        shares = np.bincount(pick(te), minlength=len(arms)) / te.sum()
        print(f"  [val S {best[0]:.2f}]")
        report(f"{name} + jev (t {t}, lam {lam:.0f})", t, pick,
               "arms " + ", ".join(f"{n[:8]} {s:.0%}" for n, s in zip(names, shares)))
        for t2 in (None, 0.7):
            if t2 == t:
                continue
            best2 = max(LAMS, key=lambda l: arena_s(*outcome(va, t2, route(P[va], cost_hat[va], l))))
            report(f"{name} + jev (t {t2}, lam {best2:.0f})", t2, lambda m, P=P, l=best2: route(P[m], cost_hat[m], l))


if __name__ == "__main__":
    main()
