"""Phase D, first check (no d3-mini retrain yet): gemini-3.1-flash-lite and deepseek-v4-pro as arms with ridges fitted
on the TRAIN split (fully labelled, unlike the val-fitted staged checks). No API calls.

Routers compared like for like, 4 arms vs 6 arms vs 5 arms (each new arm alone):
  emb ridge            P and cost from embedding ridges (router cost: embedding)
  emb + pplx ridge     embedding + pplx-decider features (router cost: embedding + pplx call)
  emb + pplx, d3 mix   P = mean(emb+pplx ridge, d3-mini) for the 4 old arms, ridge alone for new arms
                       (router cost: embedding + pplx + d3-mini with one sequence per arm)
Step 1 = R1; 2026-12-08 prices; t and lam chosen on val, held-out reported.
"""
import contextlib
import io
import json
import sys

sys.argv = [sys.argv[0], "--prices", "data/prices/model_cost_2026-12-08.json"]
with contextlib.redirect_stdout(io.StringIO()):
    import reprice_check as r  # noqa: E402
import numpy as np  # noqa: E402

from baseline import fit_predict, route  # noqa: E402
from frontier import arena_s  # noqa: E402

sys.path.insert(0, "callers")
from decider_features import QUESTIONS  # noqa: E402

d = r.d
task = np.array([d.items[i]["task"] for i in d.ids])
d.mcq = np.isin(task, ["mcq", "label"])
src = d.step1("jev-1.14~~d1.3-ultra")
ev = d.va | d.te

rows6 = {x["id"]: x for x in map(json.loads, open("data/router_s1h2_6arms.jsonl"))}
ARMS = list(next(iter(rows6.values()))["scores"])
S6 = np.array([[rows6[i]["scores"][a] for a in ARMS] for i in d.ids])
C6 = np.array([[rows6[i]["costs"][a] for a in ARMS] for i in d.ids])
assert np.allclose(C6[:, :4], r.C_new), "4-arm costs differ from reprice_check"

feat = {x["id"]: x for x in map(json.loads, open("data/pool/perplexity__pplx-decider-v1.3:free__features.jsonl"))
        if x.get("ok")}
cols = [(q, c) for q, spec in QUESTIONS.items() for c in spec["criteria"]]
F = np.array([[feat[i]["probabilities"][q].get(c, 0.0) for q, c in cols] for i in d.ids])
emb_usd = np.array([d.tok[i]["embeddinggemma-2"] * d.pe_in / 1e6 if e else 0.0 for i, e in zip(d.ids, ev)])
pplx_usd = np.array([feat[i]["routerarena_usd"] for i in d.ids]) * ev
d3_usd4 = d.rc - emb_usd  # d3-mini, one sequence per arm for the 4 arms
d3_4 = (2 * d.P - d.base_s)  # d3-mini P for the 4 old arms

R_emb = fit_predict(d.X[d.tr], S6[d.tr], C6[d.tr], d.X)
Xa = np.c_[d.X, 3 * F]
R_pplx = fit_predict(Xa[d.tr], S6[d.tr], C6[d.tr], Xa)

print("mean on held-out (acc / $ per 1K): " + ", ".join(
    f"{a.split('/')[-1]} {S6[d.te, k].mean():.3f}/{C6[d.te, k].mean() * 1000:.2f}" for k, a in enumerate(ARMS)))


def evaluate(label, cols_, P, H, rc):
    d.S, d.C, d.P, d.cost_hat, d.rc = S6[:, cols_], C6[:, cols_], P[:, cols_], H[:, cols_], rc
    s, t, l = max(((arena_s(*d.outcome(d.va, t, l, src)[:2]), t, l) for t in d.THRS if t is not None
                   for l in d.LAMS), key=lambda x: x[0])
    a, c, _ = d.outcome(d.te, t, l, src)
    m = d.te & ~(src[0] & (src[1] >= t))
    pick = route(d.P[m], d.cost_hat[m], l)
    share = " ".join(f"{ARMS[k].split('/')[-1][:12]} {(pick == j).mean():.0%}" for j, k in enumerate(cols_))
    print(f"  {label:34s} val S {s:6.2f} (t {t}, lam {l:5.1f}) | held-out acc {a:.4f} ${c:.3f}/1K "
          f"S {arena_s(a, c):6.2f} | {share}")


SETS = {"4 arms": [0, 1, 2, 3], "+ flash-lite": [0, 1, 2, 3, 4], "+ v4-pro": [0, 1, 2, 3, 5],
        "6 arms": [0, 1, 2, 3, 4, 5]}
print("emb ridge (fitted on train):")
for n, cs in SETS.items():
    evaluate(n, cs, R_emb[0], R_emb[1], emb_usd)
print("emb + pplx ridge (fitted on train):")
for n, cs in SETS.items():
    evaluate(n, cs, R_pplx[0], R_pplx[1], emb_usd + pplx_usd)
print("emb + pplx ridge, mixed with d3-mini on the 4 old arms:")
for n, cs in SETS.items():
    P = R_pplx[0].copy()
    P[:, :4] = (P[:, :4] + d3_4) / 2
    evaluate(n, cs, P, R_pplx[1], emb_usd + pplx_usd + d3_usd4 * len(cs) / 4)
