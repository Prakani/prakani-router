"""Phase C: a fine-tuned embeddinggemma-2 router (train/train_vela.py --st) in the 1.2 candidate. No API calls.

    python eval/embft_router.py runs/router-embft [runs/router-embft-fz ...]

For each run's preds.jsonl (P(correct) per arm, fitted on train, best val loss kept):
  ft alone              P = fine-tuned; router cost = two embeddinggemma passes (frozen for the
                        cost ridges, fine-tuned for P); d3-mini dropped
  ft + pplx ridge       P = mean(fine-tuned, ridge on embedding + pplx features); cost = embedding + pplx call
  ft + d3-mini          P = mean(fine-tuned, d3-mini); cost = embedding + d3-mini (as 1.1)
Costs from the embedding cost ridges at the 2026-12-08 prices; step 1 = R1; t and lam on val, held-out reported.
"""
import contextlib
import io
import json
import sys

RUNS = sys.argv[1:]
sys.argv = [sys.argv[0], "--prices", "data/prices/model_cost_2026-12-08.json"]
with contextlib.redirect_stdout(io.StringIO()):
    import reprice_check as r  # noqa: E402
import numpy as np  # noqa: E402

from baseline import fit_predict  # noqa: E402
from frontier import arena_s  # noqa: E402

sys.path.insert(0, "callers")
from decider_features import QUESTIONS  # noqa: E402

d = r.d
d.C, d.cost_hat = r.C_new, r.H_new
task = np.array([d.items[i]["task"] for i in d.ids])
d.mcq = np.isin(task, ["mcq", "label"])
src = d.step1("jev-1.14~~d1.3-ultra")
ev = d.va | d.te
emb_usd = np.array([d.tok[i]["embeddinggemma-2"] * d.pe_in / 1e6 if e else 0.0 for i, e in zip(d.ids, ev)])
rows = {x["id"]: x for x in map(json.loads, open("data/pool/perplexity__pplx-decider-v1.3:free__features.jsonl"))
        if x.get("ok")}
cols = [(q, c) for q, spec in QUESTIONS.items() for c in spec["criteria"]]
F = np.array([[rows[i]["probabilities"][q].get(c, 0.0) for q, c in cols] for i in d.ids])
pplx_usd = np.array([rows[i]["routerarena_usd"] for i in d.ids]) * ev
Xa = np.c_[d.X, 3 * F]
ridge_f, _ = fit_predict(Xa[d.tr], d.S[d.tr], d.C[d.tr], Xa)
d3 = 2 * d.P - d.base_s


def best(P, rc):
    d.P, d.rc = P, rc
    s, t, l = max(((arena_s(*d.outcome(d.va, t, l, src)[:2]), t, l) for t in d.THRS if t is not None
                   for l in d.LAMS), key=lambda x: x[0])
    a, c, _ = d.outcome(d.te, t, l, src)
    return f"val S {s:6.2f} (t {t}, lam {l:5.1f}) | held-out acc {a:.4f} ${c:.3f}/1K S {arena_s(a, c):6.2f}"


rc0 = d.rc.copy()
print(f"  {'1.2 candidate (emb ridge + d3-mini)':40s} " + best((d.base_s + d3) / 2, rc0))
print(f"  {'B2 (b): emb + pplx ridge, no d3-mini':40s} " + best(ridge_f, emb_usd + pplx_usd))
for run in RUNS:
    p = {x["id"]: x["p"] for x in map(json.loads, open(f"{run}/preds.jsonl"))}
    ft = np.array([[p[i][a] for a in d.arms] for i in d.ids])
    name = run.split("/")[-1]
    print(f"{name}:")
    # the cost ridges read the frozen embedding, so a fine-tuned model is a second embedding pass
    print(f"  {'ft alone':40s} " + best(ft, 2 * emb_usd))
    print(f"  {'ft + pplx ridge':40s} " + best((ft + ridge_f) / 2, 2 * emb_usd + pplx_usd))
    print(f"  {'ft + emb ridge':40s} " + best((ft + d.base_s) / 2, 2 * emb_usd))
    print(f"  {'ft + d3-mini':40s} " + best((ft + d3) / 2, rc0 + emb_usd))
